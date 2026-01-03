"""
04_softmax_rowwise.py - Row-wise Softmax（数值稳定版）

学习目标：
- 2D indexing 与 grid 配置
- reduction 操作（max/sum）
- 数值稳定技巧（减去 max）
- block 内多轮 load/store
- mask 处理变长行

Softmax 公式（数值稳定版）：
  max_val = max(x)
  numerator = exp(x - max_val)
  denom = sum(numerator)
  softmax(x) = numerator / denom
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import triton
import triton.language as tl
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
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """
    每个 program 处理一行：
    1. 第一轮 load：找 max
    2. 第二轮 load：计算 exp(x - max) 并累加 sum
    3. 第三轮 load：再算 exp(x - max) / sum，写回

    注：可以优化成只 load 一次并缓存，但为了教学清晰，这里分三轮。
    """
    # 每个 program 负责一行
    row_idx = tl.program_id(0)

    # 这一行的起始指针
    row_start_ptr = input_ptr + row_idx * input_row_stride

    # 列偏移
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets

    # mask：只处理有效列
    mask = col_offsets < n_cols

    # ==== 第一步：找 max ====
    row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
    row_max = tl.max(row, axis=0)  # 在整个 block 内做 reduction

    # ==== 第二步：计算 exp(x - max) 并求和 ====
    row_minus_max = row - row_max
    numerator = tl.exp(row_minus_max)  # 注意：这里 mask 外的地方是 -inf，exp(-inf)=0
    # 但为了更稳健，重新 load 并只对 mask 内做 exp
    numerator = tl.where(mask, numerator, 0.0)
    denom = tl.sum(numerator, axis=0)

    # ==== 第三步：计算最终结果并写回 ====
    softmax_output = numerator / denom

    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    """
    x: shape (n_rows, n_cols)
    返回 row-wise softmax
    """
    n_rows, n_cols = x.shape
    output = torch.empty_like(x)

    # 每行一个 program
    grid = (n_rows,)

    # BLOCK_SIZE 要能覆盖整行；这里简单取 2 的幂次
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    softmax_kernel[grid](
        output,
        x,
        x.stride(0),
        output.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output


def softmax_torch(x: torch.Tensor) -> torch.Tensor:
    """PyTorch eager 参考实现"""
    return torch.softmax(x, dim=-1)


def main():
    require_cuda()
    env_note()
    set_seed(42)

    # 测试用小矩阵
    M, N = 512, 1024
    x = torch.randn(M, N, device="cuda", dtype=torch.float32)

    # ========== Correctness ==========
    ref = softmax_torch(x)
    out_triton = softmax_triton(x)
    assert_close(out_triton, ref, rtol=1e-5, atol=1e-5, name="correctness")

    # ========== Benchmark ==========
    # 1. eager
    t_eager = bench_cuda(lambda: softmax_torch(x), warmup=10, iters=100)

    # 2. compiled (可选)
    fn_compiled, compile_msg = maybe_compile(softmax_torch, (x,))
    if fn_compiled is not None:
        t_compiled = bench_cuda(lambda: fn_compiled(x), warmup=10, iters=100)
    else:
        t_compiled = None

    # 3. triton
    t_triton = bench_cuda(lambda: softmax_triton(x), warmup=10, iters=100)

    print_bench(
        "eager(torch.softmax)",
        "triton(handwritten)",
        t_eager,
        t_triton,
        t_compiled,
        compile_msg,
    )


if __name__ == "__main__":
    main()
