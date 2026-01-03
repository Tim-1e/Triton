"""
01 - 向量加法（入门）

学习点：
- 1D grid：`tl.program_id(axis=0)` 决定当前 program（block）编号
- block 内用 `tl.arange` 生成 offsets
- 越界用 `mask` 保护 `tl.load/tl.store`

本例做三方对比：
- eager: 直接 torch 运算（基线）
- compiled: torch.compile（若可用则测）
- triton: 手写 Triton kernel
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
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK
    offsets = block_start + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def triton_add(x: torch.Tensor, y: torch.Tensor, *, block: int = 1024) -> torch.Tensor:
    if x.device.type != "cuda" or y.device.type != "cuda":
        raise ValueError("x/y 必须在 CUDA 上")
    if x.shape != y.shape:
        raise ValueError("x/y 形状必须一致")
    out = torch.empty_like(x)
    n = out.numel()

    def grid(meta):
        return (triton.cdiv(n, meta["BLOCK"]),)

    add_kernel[grid](x, y, out, n, BLOCK=block)
    return out


def torch_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + y


def main() -> None:
    require_cuda()
    set_seed(0)
    env_note()
    print(f"triton: {triton.__version__}")

    n = 1 << 24  # 大一点更容易看出性能差异
    x = torch.randn((n,), device="cuda", dtype=torch.float16)
    y = torch.randn((n,), device="cuda", dtype=torch.float16)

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


