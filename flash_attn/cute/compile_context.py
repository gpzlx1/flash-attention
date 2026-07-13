"""Compile-only execution context shared by tests and AOT tooling."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Iterator

from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import FakeTensorMode


_compile_only_depth: ContextVar[int] = ContextVar("fa4_compile_only_depth", default=0)


def is_compile_only() -> bool:
    """Return whether kernels should compile without being launched."""

    return _compile_only_depth.get() > 0 or active_fake_mode() is not None


@contextmanager
def compile_only(*, fake_tensor_mode: bool = True) -> Iterator[None]:
    """Compile kernels without launching them or allocating real CUDA tensors."""

    token = _compile_only_depth.set(_compile_only_depth.get() + 1)
    try:
        with FakeTensorMode() if fake_tensor_mode else nullcontext():
            yield
    finally:
        _compile_only_depth.reset(token)
