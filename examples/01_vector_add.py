"""
01 - Batch 向量加法（入门）

学习点：
- 1D grid：`tl.program_id(axis=0)` 决定当前 program（block）编号
- block 内用 `tl.arange` 生成 offsets
- 越界用 `mask` 保护 `tl.load/tl.store`
- batch 处理：多个样本并行计算

本例做三方对比：
- eager: 直接 torch 运算（基线）
- compiled: torch.compile（若可用则测）
- triton: 手写 Triton kernel

输入：X[batch, n], Y[batch, n]
输出：Z[batch, n] = X + Y (逐元素)
"""

import os
import sys

import torch
import triton
import triton.language as tl

# 允许直接运行：`python examples/01_vector_add.py`
_ROOT = os.path.dirname(os.path.dirname(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from examples._common import assert_close, bench_cuda, env_note, maybe_compile, print_bench, require_cuda, set_seed


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    batch_size,
    n_elements,
    BLOCK: tl.constexpr,
):
    """
    每个 program 处理整个 batch 中的一个 BLOCK 大小的数据块
    grid 会沿着整个 batch*n_elements 展开
    """
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK
    offsets = block_start + tl.arange(0, BLOCK)
    total_elements = batch_size * n_elements
    mask = offsets < total_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def triton_add(x: torch.Tensor, y: torch.Tensor, *, block: int = 1024) -> torch.Tensor:
    """
    x, y: shape (batch, n) 或任意形状
    返回: shape 与输入相同
    """
    if x.device.type != "cuda" or y.device.type != "cuda":
        raise ValueError("x/y 必须在 CUDA 上")
    if x.shape != y.shape:
        raise ValueError("x/y 形状必须一致")
    
    out = torch.empty_like(x)
    total_elements = out.numel()
    
    # 对于 batch 数据，batch_size 用于传入 kernel（虽然在简单 1D 展开时不强制需要）
    if x.dim() >= 2:
        batch_size = x.shape[0]
        n_per_batch = x.shape[1:].numel()
    else:
        batch_size = 1
        n_per_batch = total_elements

    def grid(meta):
        return (triton.cdiv(total_elements, meta["BLOCK"]),)

    add_kernel[grid](x, y, out, batch_size, n_per_batch, BLOCK=block)
    return out


def torch_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + y


def main() -> None:
    require_cuda()
    set_seed(0)
    env_note()
    print(f"triton: {triton.__version__}")

    # Batch 数据：更大的计算量，更容易看出性能差异
    batch = 1<<10
    n = 1<< 16  # 每个样本的元素数
    print(f"shape: ({batch}, {n}) = {batch*n:,} 个元素\n")
    
    x = torch.randn((batch, n), device="cuda", dtype=torch.float16)
    y = torch.randn((batch, n), device="cuda", dtype=torch.float16)

    # ========== Correctness ==========
    ref = torch_add(x, y)
    out = triton_add(x, y)
    assert_close(out, ref, rtol=1e-3, atol=1e-3, name="correctness")

    # ========== Benchmark ==========
    # 1. eager
    t_eager = bench_cuda(lambda: torch_add(x, y), warmup=10, iters=100)
    
    # 2. compiled (可选)
    fn_compiled, compile_msg = maybe_compile(torch_add, (x, y))
    if fn_compiled is not None:
        t_compiled = bench_cuda(lambda: fn_compiled(x, y), warmup=10, iters=100)
    else:
        t_compiled = None
    
    # 3. triton
    t_triton = bench_cuda(lambda: triton_add(x, y), warmup=10, iters=100)
    
    print_bench(
        "eager(torch)",
        "triton(handwritten)",
        t_eager,
        t_triton,
        t_compiled,
        compile_msg,
    )


if __name__ == "__main__":
    main()


