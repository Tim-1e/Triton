"""
03 - 融合算子：bias + ReLU（fuse elementwise）

学习点：
- 为什么 fuse：减少 kernel launch、减少中间张量写回显存
- broadcast：bias 只按列索引（N 维）
- 2D grid：沿 (M, N) 两个维度切块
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
    M,
    N,
    stride_x0,
    stride_x1,
    stride_y0,
    stride_y1,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BM + tl.arange(0, BM)[:, None]
    offs_n = pid_n * BN + tl.arange(0, BN)[None, :]
    mask = (offs_m < M) & (offs_n < N)

    x = tl.load(x_ptr + offs_m * stride_x0 + offs_n * stride_x1, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs_n, mask=(offs_n < N), other=0.0)  # broadcast to [BM, BN]

    y = tl.maximum(x + b, 0.0)
    tl.store(y_ptr + offs_m * stride_y0 + offs_n * stride_y1, y, mask=mask)


def triton_bias_relu(x: torch.Tensor, bias: torch.Tensor, *, BM: int = 64, BN: int = 256) -> torch.Tensor:
    if x.device.type != "cuda" or bias.device.type != "cuda":
        raise ValueError("x/bias 必须在 CUDA 上")
    if x.ndim != 2 or bias.ndim != 1:
        raise ValueError("x 必须是 [M,N]，bias 必须是 [N]")
    M, N = x.shape
    if bias.numel() != N:
        raise ValueError("bias 长度必须等于 N")

    y = torch.empty_like(x)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    bias_relu_kernel[grid](
        x,
        bias,
        y,
        M,
        N,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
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

    M, N = 4096, 4096
    x = torch.randn((M, N), device="cuda", dtype=torch.float16)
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


