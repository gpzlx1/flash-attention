"""Raw compile-key representation for AOT kernel artifacts."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Literal

from flash_attn.cute.cache_utils import CompileKeyType


TargetArch = Literal["sm_90", "sm_100"]
KernelFamily = Literal["fwd", "bwd", "bwd_pre", "bwd_post", "fwd_combine"]
_SUPPORTED_KERNEL_FAMILIES = {"fwd", "bwd", "bwd_pre", "bwd_post", "fwd_combine"}


_CUTE_DTYPE_NAMES = {"Float16", "BFloat16", "Float32", "Int32"}


def _format_key_value(value: Any) -> str:
    type_name = getattr(value, "__name__", None)
    if type_name in _CUTE_DTYPE_NAMES:
        return type_name
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, tuple):
        suffix = "," if len(value) == 1 else ""
        return "(" + ", ".join(_format_key_value(item) for item in value) + suffix + ")"
    raise ValueError(f"Unsupported value in AOT compile key: {value!r}")


def _parse_key_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if node.value is None or isinstance(node.value, (bool, int, float, str)):
            return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return node.operand.value if isinstance(node.op, ast.UAdd) else -node.operand.value
    if isinstance(node, ast.Name) and node.id in _CUTE_DTYPE_NAMES:
        import cutlass

        return getattr(cutlass, node.id)
    if isinstance(node, ast.Tuple):
        return tuple(_parse_key_node(item) for item in node.elts)
    raise ValueError("Compile keys may only contain literals, tuples, and CuTe dtype names")


@dataclass(frozen=True, order=True)
class AOTKernelKey:
    """One exact AOT artifact request represented by its raw compile key."""

    target_arch: TargetArch
    family: KernelFamily
    compile_key: CompileKeyType

    @classmethod
    def from_compile_key(
        cls,
        *,
        target_arch: str,
        family: str,
        compile_key: CompileKeyType,
    ) -> "AOTKernelKey":
        if target_arch not in {"sm_90", "sm_100"}:
            raise ValueError(f"Unsupported AOT target architecture: {target_arch!r}")
        if family not in _SUPPORTED_KERNEL_FAMILIES:
            raise ValueError(f"Unsupported AOT kernel family: {family!r}")
        return cls(
            target_arch=target_arch,
            family=family,
            compile_key=compile_key,
        )

    @classmethod
    def parse_literal(
        cls,
        *,
        target_arch: str,
        family: str,
        value: str,
    ) -> "AOTKernelKey":
        try:
            compile_key = _parse_key_node(ast.parse(value, mode="eval").body)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid AOT compile key: {value!r}") from exc
        if not isinstance(compile_key, tuple):
            raise ValueError("AOT compile key must be a tuple")
        return cls.from_compile_key(
            target_arch=target_arch,
            family=family,
            compile_key=compile_key,
        )

    @property
    def literal(self) -> str:
        return _format_key_value(self.compile_key)
