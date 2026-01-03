"""
02 - stride / 非连续张量（进阶一点）

学习点：
- Triton kernel 并不要求输入必须 contiguous
- 通过显式传入 stride，用 `in_ptr + i*stride0 + j*stride1` 做寻址
- 2D grid：`tl.program_id(axis=0/1)` 分别对应行/列方向的 block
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
def copy_strided_2d_kernel(
    in_ptr,
    out_ptr,
    M,
    N,
    stride_in0,
    stride_in1,
    stride_out0,
    stride_out1,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BM + tl.arange(0, BM)[:, None]
    offs_n = pid_n * BN + tl.arange(0, BN)[None, :]

    mask = (offs_m < M) & (offs_n < N)

    in_offsets = offs_m * stride_in0 + offs_n * stride_in1
    out_offsets = offs_m * stride_out0 + offs_n * stride_out1

    x = tl.load(in_ptr + in_offsets, mask=mask, other=0.0)
    tl.store(out_ptr + out_offsets, x, mask=mask)


def triton_copy_strided(x: torch.Tensor, *, BM: int = 64, BN: int = 128) -> torch.Tensor:
    if x.device.type != "cuda":
        raise ValueError("x 必须在 CUDA 上")
    if x.ndim != 2:
        raise ValueError("x 必须是 2D 张量")

    M, N = x.shape
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

    copy_strided_2d_kernel[grid](
        x,
        out,
        M,
        N,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        BM=BM,
        BN=BN,
        num_warps=4,
    )
    return out


def torch_copy(x: torch.Tensor) -> torch.Tensor:
    # eager 下，非连续张量的 clone/contiguous 会触发内部拷贝
    return x.clone()


def main() -> None:
    require_cuda()
    set_seed(0)
    env_note()
    print(f"triton: {triton.__version__}")

    # 构造一个典型的非连续张量：先生成连续的 A，再转置得到 A_t（非 contiguous）
    A = torch.randn((4096, 2048), device="cuda", dtype=torch.float16)
    x = A.t()  # shape: [2048, 4096]，通常是 non-contiguous
    print(f"x.is_contiguous(): {x.is_contiguous()}  (stride={x.stride()})")

    # ========== Correctness ==========
    ref = torch_copy(x)
    out = triton_copy_strided(x)
    assert_close(out, ref, rtol=1e-3, atol=1e-3, name="correctness")

    # ========== Benchmark ==========
    # 1. eager
    t_eager = bench_cuda(lambda: torch_copy(x), warmup=10, iters=100)
    
    # 2. compiled (可选)
    fn_compiled, compile_msg = maybe_compile(torch_copy, (x,))
    if fn_compiled is not None:
        t_compiled = bench_cuda(lambda: fn_compiled(x), warmup=10, iters=100)
    else:
        t_compiled = None
    
    # 3. triton
    t_triton = bench_cuda(lambda: triton_copy_strided(x), warmup=10, iters=100)
    
    print_bench(
        "eager(torch.clone)",
        "triton(handwritten)",
        t_eager,
        t_triton,
        t_compiled,
        compile_msg,
    )


if __name__ == "__main__":
    main()


