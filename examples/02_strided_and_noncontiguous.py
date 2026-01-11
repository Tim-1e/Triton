"""
02 - Batch stride / 非连续张量（进阶一点）

学习点：
- Triton kernel 并不要求输入必须 contiguous
- 通过显式传入 stride，用 `in_ptr + b*stride0 + i*stride1 + j*stride2` 做寻址
- 3D grid：处理 batch 数据，每个 program 负责 batch 中的一部分
- 展示如何处理转置/切片等非连续内存布局

输入：X[batch, M, N] (可能是非连续的，如转置后)
输出：Y[batch, M, N] (连续的)
"""

import os
import sys

import torch
import triton
import triton.language as tl

_ROOT = os.path.dirname(os.path.dirname(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from examples._common import (
    assert_close,
    bench_cuda,
    env_note,
    maybe_compile,
    print_bench,
    require_cuda,
    set_seed,
)


@triton.jit
def copy_strided_3d_kernel(
    in_ptr,
    out_ptr,
    B,
    M,
    N,
    stride_in0,
    stride_in1,
    stride_in2,
    stride_out0,
    stride_out1,
    stride_out2,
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

    # 3D 寻址：batch_idx * stride0 + m * stride1 + n * stride2
    in_offsets = batch_idx * stride_in0 + offs_m * stride_in1 + offs_n * stride_in2
    out_offsets = batch_idx * stride_out0 + offs_m * stride_out1 + offs_n * stride_out2

    x = tl.load(in_ptr + in_offsets, mask=mask, other=0.0)
    tl.store(out_ptr + out_offsets, x, mask=mask)


def triton_copy_strided(
    x: torch.Tensor, *, BM: int = 64, BN: int = 128
) -> torch.Tensor:
    """
    x: shape (B, M, N)，可以是非连续的
    返回: shape (B, M, N)，连续的
    """
    if x.device.type != "cuda":
        raise ValueError("x 必须在 CUDA 上")
    if x.ndim != 3:
        raise ValueError("x 必须是 3D 张量 (batch, M, N)")

    B, M, N = x.shape
    out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

    # 总 program 数 = batch * tiles_per_batch
    num_tiles_m = triton.cdiv(M, BM)
    num_tiles_n = triton.cdiv(N, BN)
    grid = (B * num_tiles_m * num_tiles_n,)

    copy_strided_3d_kernel[grid](
        x,
        out,
        B,
        M,
        N,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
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

    # 构造 batch 的非连续张量：先生成连续的 A，再在最后两维转置
    batch = 256
    M, N = 512, 1024
    print(f"shape: ({batch}, {M}, {N}) = {batch * M * N:,} 个元素")

    A = torch.randn((batch, M, N), device="cuda", dtype=torch.float16)
    x = A.transpose(1, 2)  # shape: [batch, N, M]，非连续
    print(f"x.is_contiguous(): {x.is_contiguous()}  (stride={x.stride()})\n")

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
