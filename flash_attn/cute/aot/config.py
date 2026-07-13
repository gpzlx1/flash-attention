"""Raw compile-key configuration for FA4 CuTe AOT bundles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

from .spec import AOTKernelKey


_TOP_LEVEL_KEYS = {"schema_version", "kernels", "output"}
_KERNEL_TABLE_KEYS = {"compile_keys"}
_OUTPUT_KEYS = {"directory"}
_SUPPORTED_ARCHS = {"sm_90", "sm_100"}


def _expect_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a TOML table")
    return value


def _reject_unknown(mapping: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"Unknown {name} fields: {', '.join(unknown)}")


@dataclass(frozen=True)
class AOTConfig:
    target_archs: tuple[str, ...]
    kernel_keys: tuple[AOTKernelKey, ...]
    output_directory: Path
    source_path: Path


def _parse_kernel_tables(raw: Any) -> tuple[AOTKernelKey, ...]:
    kernels = _expect_mapping(raw, "kernels")
    if not kernels:
        raise ValueError("kernels must contain at least one target architecture")

    parsed: set[AOTKernelKey] = set()
    for target_arch, family_tables in kernels.items():
        if target_arch not in _SUPPORTED_ARCHS:
            raise ValueError(f"Unsupported target architecture: {target_arch!r}")
        families = _expect_mapping(family_tables, f"kernels.{target_arch}")
        if not families:
            raise ValueError(f"kernels.{target_arch} must contain at least one kernel family")
        for family, raw_table in families.items():
            table_name = f"kernels.{target_arch}.{family}"
            table = _expect_mapping(raw_table, table_name)
            _reject_unknown(table, _KERNEL_TABLE_KEYS, table_name)
            if set(table) != _KERNEL_TABLE_KEYS:
                raise ValueError(f"{table_name} must contain only compile_keys")
            compile_keys = table["compile_keys"]
            if not isinstance(compile_keys, list) or not compile_keys:
                raise ValueError(f"{table_name}.compile_keys must be a non-empty array")
            if not all(isinstance(value, str) for value in compile_keys):
                raise ValueError(f"{table_name}.compile_keys must contain strings")
            for value in compile_keys:
                kernel_key = AOTKernelKey.parse_literal(
                    target_arch=target_arch,
                    family=family,
                    value=value,
                )
                if kernel_key in parsed:
                    raise ValueError(f"Duplicate compile key in {table_name}: {kernel_key.literal}")
                parsed.add(kernel_key)
    return tuple(sorted(parsed))


def load_config(path: str | Path) -> AOTConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    _reject_unknown(raw, _TOP_LEVEL_KEYS, "top-level")

    missing = sorted(_TOP_LEVEL_KEYS - set(raw))
    if missing:
        raise ValueError(f"Missing top-level fields: {', '.join(missing)}")
    if raw["schema_version"] != 1:
        raise ValueError(f"Unsupported schema_version: {raw['schema_version']!r}")
    kernel_keys = _parse_kernel_tables(raw["kernels"])
    output = _expect_mapping(raw["output"], "output")
    _reject_unknown(output, _OUTPUT_KEYS, "output")
    if set(output) != _OUTPUT_KEYS or not isinstance(output["directory"], str):
        raise ValueError("output.directory must be specified as a string")
    output_directory = Path(output["directory"]).expanduser()
    if not output_directory.is_absolute():
        output_directory = config_path.parent / output_directory

    return AOTConfig(
        target_archs=tuple(sorted({kernel_key.target_arch for kernel_key in kernel_keys})),
        kernel_keys=kernel_keys,
        output_directory=output_directory.resolve(),
        source_path=config_path,
    )
