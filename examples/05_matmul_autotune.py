"""
05_matmul_autotune.py - 矩阵乘法 + autotune

学习目标：
- 2D tile/block 配置
- tl.dot 指令（硬件加速的 dot product）
- triton.autotune 自动搜索最佳 block 参数
- num_warps / num_stages 的影响
- FP16 输入 + FP32 accumulation

GEMM: C = A @ B
  A: (M, K)
  B: (K, N)
  C: (M, N)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import triton
import triton.language as tl
from examples._common import (
    assert_close, bench_cuda, env_note, maybe_compile, 
    print_bench, require_cuda, set_seed
)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 256, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=5, num_warps=2),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_kernel(
    # 指针
    a_ptr, b_ptr, c_ptr,
    # 形状
    M, N, K,
    # stride（支持非连续）
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    # meta-parameters
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """
    2D tile matmul kernel:
    - 每个 program 负责计算 C 的一个 (BLOCK_M, BLOCK_N) tile
    - 沿 K 轴循环累加
    - 使用 tl.dot 做硬件加速的矩阵乘
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 当前 tile 在 C 中的起始位置（移除模运算，使用 mask 处理边界）
    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # 初始化 A/B 的指针
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # accumulator（使用 FP32）
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 沿 K 轴循环
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # 加载当前 K tile（添加 M/N 维度的边界检查）
        mask_a = (offs_am[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_K)
        mask_b = (offs_k[:, None] < K - k * BLOCK_K) & (offs_bn[None, :] < N)
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)
        # 累加：dot product
        accumulator += tl.dot(a, b)
        # 移动指针到下一个 K tile
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 可选激活（这里示例 relu）
    if ACTIVATION == "leaky_relu":
        accumulator = tl.where(accumulator >= 0, accumulator, 0.01 * accumulator)

    c = accumulator.to(tl.float16)

    # 写回 C
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def matmul_triton(a: torch.Tensor, b: torch.Tensor, activation: str = "") -> torch.Tensor:
    """
    a: (M, K)
    b: (K, N)
    返回: (M, N)
    """
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    assert a.is_contiguous(), "A 必须连续"
    assert b.is_contiguous(), "B 必须连续"
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    # grid: 每个 program 负责一个 (BLOCK_M, BLOCK_N) tile
    def grid(META):
        return (
            triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']),
        )

    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        ACTIVATION=activation,
    )
    return c


def matmul_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PyTorch eager 参考实现"""
    return torch.matmul(a, b)


def main():
    require_cuda()
    env_note()
    import triton
    print(f"triton: {triton.__version__}")
    set_seed(42)
    
    # 测试形状（适中，autotune 第一次会慢一些）
    M, N, K = 2048, 2048, 2048
    a = torch.randn((M, K), device='cuda', dtype=torch.float16)
    b = torch.randn((K, N), device='cuda', dtype=torch.float16)
    
    # ========== Correctness ==========
    ref = matmul_torch(a, b)
    out_triton = matmul_triton(a, b)
    assert_close(out_triton, ref, rtol=1e-2, atol=1e-2, name="correctness")
    
    # ========== Benchmark ==========
    # 1. eager
    t_eager = bench_cuda(lambda: matmul_torch(a, b), warmup=10, iters=100)
    
    # 2. compiled (可选)
    fn_compiled, compile_msg = maybe_compile(matmul_torch, (a, b))
    if fn_compiled is not None:
        t_compiled = bench_cuda(lambda: fn_compiled(a, b), warmup=10, iters=100)
    else:
        t_compiled = None
    
    # 3. triton（autotune 第一次会慢，这里已预热过）
    t_triton = bench_cuda(lambda: matmul_triton(a, b), warmup=10, iters=100)
    
    print_bench(
        "eager(torch.matmul)",
        "triton(autotune)",
        t_eager,
        t_triton,
        t_compiled,
        compile_msg,
    )


if __name__ == "__main__":
    main()

