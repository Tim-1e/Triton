import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import torch


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA：请确认安装了支持 CUDA 的 PyTorch，且当前机器可用 NVIDIA GPU。")
    return torch.device("cuda")


def set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_close(a: torch.Tensor, b: torch.Tensor, *, rtol: float = 1e-3, atol: float = 1e-3, name: str = "") -> None:
    a_ = a.detach()
    b_ = b.detach()
    if a_.dtype != b_.dtype:
        b_ = b_.to(a_.dtype)
    try:
        torch.testing.assert_close(a_, b_, rtol=rtol, atol=atol)
        print(f"{name or 'correctness'}: OK")
    except AssertionError as e:
        print(f"{name or 'correctness'}: FAIL")
        raise


def bench_cuda(fn: Callable[[], Any], *, warmup: int = 20, iters: int = 100) -> float:
    """返回平均每次调用的时间（ms）"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / float(iters)


def pretty_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    idx = torch.cuda.current_device()
    return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"


def maybe_compile(fn: Callable[..., Any], example_inputs: Sequence[Any]) -> Tuple[Optional[Callable[..., Any]], str]:
    """
    尝试 torch.compile；若不可用或失败，则返回 (None, reason) 并自动跳过。
    """
    if not hasattr(torch, "compile"):
        return None, "torch.compile 不可用（需要 PyTorch 2.x）"
    try:
        compiled = torch.compile(fn)  # type: ignore[attr-defined]
        # 预热一次，触发编译（首次会很慢）
        compiled(*example_inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return compiled, "ok"
    except Exception as e:  # noqa: BLE001
        return None, f"torch.compile 失败：{type(e).__name__}: {e}"


def print_bench(
    eager_label: str,
    triton_label: str,
    eager_ms: float,
    triton_ms: float,
    compiled_ms: Optional[float] = None,
    compile_msg: Optional[str] = None,
) -> None:
    """统一打印 benchmark 结果：eager / compiled(可选) / triton"""
    if compile_msg and compile_msg != "ok":
        print(f"compiled: SKIP ({compile_msg})")
    width = max(len(eager_label), len(triton_label), 20)
    print(f"{eager_label:<{width}} : {eager_ms:8.4f} ms")
    if compiled_ms is not None:
        print(f"{'compiled':<{width}} : {compiled_ms:8.4f} ms")
    print(f"{triton_label:<{width}} : {triton_ms:8.4f} ms")


def env_note() -> None:
    # 只打印最常见、对学习有帮助的环境信息
    print(f"device: {pretty_device()}")
    print(f"torch: {torch.__version__}")
    # triton-windows 里通常也能 import triton，但版本字符串位置不固定，示例脚本里单独打印更直观


