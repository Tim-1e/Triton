"""
03 - Batch 融合算子：bias + ReLU（fuse elementwise）

学习点：
- 为什么 fuse：减少 kernel launch、减少中间张量写回显存
- broadcast：bias 在 batch 和 M 维度上广播
- 3D 数据处理：batch 维度并行化

输入：X[batch, M, N], bias[N]
输出：Y[batch, M, N] = ReLU(X + bias)
"""

import os
import sys

import torch
import triton
import triton.language as tl

_ROOT = os.path.dirname(os.path.dirname(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from examples._common import assert_close, bench_cuda, env_note, maybe_compile, print_bench, require_cuda, set_seed


@triton.jit
def bias_relu_kernel(
    x_ptr,
    b_ptr,
    y_ptr,
    B,
    M,
    N,
    stride_x0,
    stride_x1,
    stride_x2,
    stride_y0,
    stride_y1,
    stride_y2,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """
    每个 program 处理 batch 中某个样本的一个 (BM, BN) tile
    """
    pid = tl.program_id(axis=0)
    
    # 计算当前 program 负责哪个 batch、哪个 tile
    num_tiles_n = tl.cdiv(N, BN)
    num_tiles_m = tl.cdiv(M, BM)
    num_tiles_per_batch = num_tiles_m * num_tiles_n
    
    batch_idx = pid // num_tiles_per_batch
    tile_idx = pid % num_tiles_per_batch
    tile_m = tile_idx // num_tiles_n
    tile_n = tile_idx % num_tiles_n

    offs_m = tile_m * BM + tl.arange(0, BM)[:, None]
    offs_n = tile_n * BN + tl.arange(0, BN)[None, :]
    mask = (batch_idx < B) & (offs_m < M) & (offs_n < N)

    # 加载 x[batch_idx, m, n]
    x = tl.load(x_ptr + batch_idx * stride_x0 + offs_m * stride_x1 + offs_n * stride_x2, mask=mask, other=0.0)
    
    # 加载 bias[n]，broadcast 到 [BM, BN]
    # offs_n 已经是 [1, BN] 形状，直接用作索引
    b = tl.load(b_ptr + offs_n, mask=(offs_n < N), other=0.0)

    y = tl.maximum(x + b, 0.0)
    tl.store(y_ptr + batch_idx * stride_y0 + offs_m * stride_y1 + offs_n * stride_y2, y, mask=mask)


def triton_bias_relu(x: torch.Tensor, bias: torch.Tensor, *, BM: int = 64, BN: int = 256) -> torch.Tensor:
    """
    x: shape (B, M, N)
    bias: shape (N,)
    返回: shape (B, M, N)
    """
    if x.device.type != "cuda" or bias.device.type != "cuda":
        raise ValueError("x/bias 必须在 CUDA 上")
    if x.ndim != 3 or bias.ndim != 1:
        raise ValueError("x 必须是 [B,M,N]，bias 必须是 [N]")
    B, M, N = x.shape
    if bias.numel() != N:
        raise ValueError("bias 长度必须等于 N")

    y = torch.empty_like(x)
    
    # 总 program 数 = batch * tiles_per_batch
    num_tiles_m = triton.cdiv(M, BM)
    num_tiles_n = triton.cdiv(N, BN)
    grid = (B * num_tiles_m * num_tiles_n,)
    
    bias_relu_kernel[grid](
        x,
        bias,
        y,
        B,
        M,
        N,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        y.stride(0),
        y.stride(1),
        y.stride(2),
        BM=BM,
        BN=BN,
        num_warps=4,
    )
    return y


def torch_bias_relu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.relu(x + bias)


def main() -> None:
    require_cuda()
    set_seed(0)
    env_note()
    print(f"triton: {triton.__version__}")

    batch = 256
    M, N = 1024, 2048
    print(f"shape: ({batch}, {M}, {N}) = {batch*M*N:,} 个元素\n")
    
    x = torch.randn((batch, M, N), device="cuda", dtype=torch.float16)
    bias = torch.randn((N,), device="cuda", dtype=torch.float16)

    # ========== Correctness ==========
    ref = torch_bias_relu(x, bias)
    out = triton_bias_relu(x, bias)
    assert_close(out, ref, rtol=1e-3, atol=1e-3, name="correctness")

    # ========== Benchmark ==========
    # 1. eager
    t_eager = bench_cuda(lambda: torch_bias_relu(x, bias), warmup=10, iters=100)
    
    # 2. compiled (可选)
    fn_compiled, compile_msg = maybe_compile(torch_bias_relu, (x, bias))
    if fn_compiled is not None:
        t_compiled = bench_cuda(lambda: fn_compiled(x, bias), warmup=10, iters=100)
    else:
        t_compiled = None
    
    # 3. triton
    t_triton = bench_cuda(lambda: triton_bias_relu(x, bias), warmup=10, iters=100)
    
    print_bench(
        "eager(torch.relu(x+b))",
        "triton(handwritten)",
        t_eager,
        t_triton,
        t_compiled,
        compile_msg,
    )


if __name__ == "__main__":
    main()


