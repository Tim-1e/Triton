"""
06_layernorm_forward.py - LayerNorm Forward

学习目标：
- 综合运用 reduction（mean/var）与 elementwise
- 数值稳定技巧（epsilon）
- 对比 torch.nn.functional.layer_norm
- 性能对比（fused kernel 的优势）

LayerNorm 公式（沿最后一维）：
  mean = sum(x) / N
  var = sum((x - mean)^2) / N
  x_norm = (x - mean) / sqrt(var + eps)
  output = gamma * x_norm + beta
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


@triton.jit
def layernorm_kernel(
    x_ptr,
    y_ptr,
    gamma_ptr,
    beta_ptr,
    mean_ptr,
    rstd_ptr,
    stride,
    N,
    eps,
    SAVE_STATS: tl.constexpr,  # 是否保存 mean/rstd（用布尔标志代替指针检查）
    BLOCK_SIZE: tl.constexpr,
):
    """
    每个 program 处理一行（一个 instance）：
    1. 第一轮 load：计算 mean
    2. 第二轮 load：计算 var
    3. 第三轮 load：normalize + scale + shift
    
    注：SAVE_STATS 使用 constexpr 布尔标志而非指针检查，
         确保编译时能正确优化掉未使用的存储操作
    """
    row = tl.program_id(0)
    row_start = x_ptr + row * stride
    
    # 列偏移
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    # ========== 第一步：计算 mean ==========
    x = tl.load(row_start + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    
    # ========== 第二步：计算 var ==========
    # 重新 load（也可以缓存，但为了教学清晰分步写）
    x = tl.load(row_start + cols, mask=mask, other=0.0).to(tl.float32)
    x_minus_mean = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_minus_mean * x_minus_mean, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    
    # ========== 第三步：normalize + affine ==========
    # 再次 load
    x = tl.load(row_start + cols, mask=mask, other=0.0).to(tl.float32)
    x_hat = (x - mean) * rstd
    
    # load gamma, beta
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    beta = tl.load(beta_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    
    y = gamma * x_hat + beta
    
    # 写回
    y_row_start = y_ptr + row * stride
    tl.store(y_row_start + cols, y, mask=mask)
    
    # 可选：保存 mean/rstd（backward 会用到）
    # 使用 constexpr 布尔标志确保编译时优化
    if SAVE_STATS:
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)


def layernorm_triton(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    x: (M, N)
    gamma, beta: (N,)
    返回: (M, N)
    """
    M, N = x.shape
    y = torch.empty_like(x)
    
    assert gamma.shape[0] == N
    assert beta.shape[0] == N
    
    # 每行一个 program
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    
    # 创建占位张量（即使不使用也需要传入有效指针）
    mean_dummy = torch.empty((M,), device=x.device, dtype=torch.float32)
    rstd_dummy = torch.empty((M,), device=x.device, dtype=torch.float32)
    
    layernorm_kernel[grid](
        x, y, gamma, beta,
        mean_dummy, rstd_dummy,  # 传入有效指针，但不会被写入（SAVE_STATS=False）
        x.stride(0),
        N,
        eps,
        SAVE_STATS=False,  # 不保存统计信息
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y


def layernorm_torch(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """PyTorch eager 参考实现"""
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), gamma, beta, eps)


def main():
    require_cuda()
    env_note()
    import triton
    print(f"triton: {triton.__version__}")
    set_seed(42)
    
    # 测试形状
    M, N = 4096, 768
    x = torch.randn((M, N), device='cuda', dtype=torch.float32)
    gamma = torch.ones((N,), device='cuda', dtype=torch.float32)
    beta = torch.zeros((N,), device='cuda', dtype=torch.float32)
    eps = 1e-5
    
    # ========== Correctness ==========
    ref = layernorm_torch(x, gamma, beta, eps)
    out_triton = layernorm_triton(x, gamma, beta, eps)
    assert_close(out_triton, ref, rtol=1e-5, atol=1e-5, name="correctness")
    
    # ========== Benchmark ==========
    # 1. eager
    t_eager = bench_cuda(lambda: layernorm_torch(x, gamma, beta, eps), warmup=10, iters=100)
    
    # 2. compiled (可选)
    fn_compiled, compile_msg = maybe_compile(
        lambda x, g, b: layernorm_torch(x, g, b, eps), 
        (x, gamma, beta)
    )
    if fn_compiled is not None:
        t_compiled = bench_cuda(lambda: fn_compiled(x, gamma, beta), warmup=10, iters=100)
    else:
        t_compiled = None
    
    # 3. triton
    t_triton = bench_cuda(lambda: layernorm_triton(x, gamma, beta, eps), warmup=10, iters=100)
    
    print_bench(
        "eager(F.layer_norm)",
        "triton(handwritten)",
        t_eager,
        t_triton,
        t_compiled,
        compile_msg,
    )


if __name__ == "__main__":
    main()

