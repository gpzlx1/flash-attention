"""Flash Attention CUTE (CUDA Template Engine) implementation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fa4")
except PackageNotFoundError:
    __version__ = "0.0.0"

from .interface import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_chunk_attn_varlen_func,
)
from .aot import load_aot_bundle

__all__ = [
    "flash_attn_func",
    "flash_attn_varlen_func",
    "flash_chunk_attn_varlen_func",
    "load_aot_bundle",
]
