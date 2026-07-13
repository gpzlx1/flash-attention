"""Versioned manifest and integrity checks for FA4 AOT bundles."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cutlass
import torch
import tvm_ffi

from flash_attn.cute.cache_utils import (
    COMPILE_KEY_ENCODING,
    ArtifactIdentity,
    _compute_source_fingerprint,
)
from flash_attn.cute.fa_logging import get_fa_device_log_level

MANIFEST_FILE_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 4
_CODEGEN_SETTING_NAMES = {"fa_clc", "fa_device_log_level", "fa_disable_2cta"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution_version() -> str:
    try:
        return importlib.metadata.version("flash-attn-4")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


@dataclass(frozen=True)
class ArtifactRecord:
    target_arch: str
    family: str
    compile_key: str
    compile_key_digest: str
    relative_path: str
    symbol: str
    size_bytes: int
    sha256: str

    @property
    def identity(self) -> ArtifactIdentity:
        return ArtifactIdentity(
            family=self.family,
            compile_key_digest=self.compile_key_digest,
            target_arch=self.target_arch,
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ArtifactRecord":
        return cls(
            target_arch=str(raw["target_arch"]),
            family=str(raw["family"]),
            compile_key=str(raw["compile_key"]),
            compile_key_digest=str(raw["compile_key_digest"]),
            relative_path=str(raw["relative_path"]),
            symbol=str(raw["symbol"]),
            size_bytes=int(raw["size_bytes"]),
            sha256=str(raw["sha256"]),
        )


@dataclass(frozen=True)
class BundleManifest:
    schema_version: int
    operator: str
    target_archs: tuple[str, ...]
    compile_targets: dict[str, str]
    flash_attn_version: str
    source_fingerprint: str
    python_abi: str
    host_machine: str
    cuda_toolkit: str
    cutlass_version: str
    tvm_ffi_version: str
    codegen_settings: dict[str, str]
    compile_key_encoding: str
    artifacts: tuple[ArtifactRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["target_archs"] = list(self.target_archs)
        result["artifacts"] = [asdict(artifact) for artifact in self.artifacts]
        return result

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BundleManifest":
        required = {
            "schema_version",
            "operator",
            "target_archs",
            "compile_targets",
            "flash_attn_version",
            "source_fingerprint",
            "python_abi",
            "host_machine",
            "cuda_toolkit",
            "cutlass_version",
            "tvm_ffi_version",
            "codegen_settings",
            "compile_key_encoding",
            "artifacts",
        }
        unknown = sorted(set(raw) - required)
        missing = sorted(required - set(raw))
        if unknown or missing:
            detail = []
            if unknown:
                detail.append(f"unknown fields: {', '.join(unknown)}")
            if missing:
                detail.append(f"missing fields: {', '.join(missing)}")
            raise ValueError("Invalid AOT manifest: " + "; ".join(detail))
        codegen_settings = raw["codegen_settings"]
        if not isinstance(codegen_settings, dict):
            raise ValueError("Invalid AOT manifest: codegen_settings must be an object")
        if set(codegen_settings) != _CODEGEN_SETTING_NAMES:
            raise ValueError(
                "Invalid AOT manifest: codegen_settings must contain "
                + ", ".join(sorted(_CODEGEN_SETTING_NAMES))
            )
        if not all(isinstance(value, str) for value in codegen_settings.values()):
            raise ValueError("Invalid AOT manifest: codegen_settings values must be strings")
        return cls(
            schema_version=int(raw["schema_version"]),
            operator=str(raw["operator"]),
            target_archs=tuple(str(item) for item in raw["target_archs"]),
            compile_targets={
                str(arch): str(target) for arch, target in raw["compile_targets"].items()
            },
            flash_attn_version=str(raw["flash_attn_version"]),
            source_fingerprint=str(raw["source_fingerprint"]),
            python_abi=str(raw["python_abi"]),
            host_machine=str(raw["host_machine"]),
            cuda_toolkit=str(raw["cuda_toolkit"]),
            cutlass_version=str(raw["cutlass_version"]),
            tvm_ffi_version=str(raw["tvm_ffi_version"]),
            codegen_settings=dict(codegen_settings),
            compile_key_encoding=str(raw["compile_key_encoding"]),
            artifacts=tuple(ArtifactRecord.from_dict(item) for item in raw["artifacts"]),
        )


def current_environment() -> dict[str, str | dict[str, str]]:
    return {
        "flash_attn_version": _distribution_version(),
        "source_fingerprint": _compute_source_fingerprint(),
        "python_abi": f"cp{sys.version_info.major}{sys.version_info.minor}",
        "host_machine": platform.machine(),
        "cuda_toolkit": str(torch.version.cuda or "unknown"),
        "cutlass_version": str(cutlass.__version__),
        "tvm_ffi_version": str(tvm_ffi.__version__),
        "codegen_settings": {
            "fa_clc": str(os.environ.get("FA_CLC", "0") == "1"),
            "fa_disable_2cta": str(os.environ.get("FA_DISABLE_2CTA", "0") == "1"),
            "fa_device_log_level": str(get_fa_device_log_level()),
        },
    }


def create_manifest(
    *,
    target_archs: tuple[str, ...],
    artifacts: tuple[ArtifactRecord, ...],
) -> BundleManifest:
    environment = current_environment()
    return BundleManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        operator="flash_attn_cute",
        target_archs=target_archs,
        compile_targets={
            arch: {"sm_90": "sm_90a", "sm_100": "sm_100a"}[arch] for arch in target_archs
        },
        compile_key_encoding=COMPILE_KEY_ENCODING,
        artifacts=artifacts,
        **environment,
    )


def write_manifest_atomic(manifest: BundleManifest, bundle_dir: Path) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    destination = bundle_dir / MANIFEST_FILE_NAME
    temporary = bundle_dir / f".{MANIFEST_FILE_NAME}.{os.getpid()}.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    return destination


def load_manifest(bundle_dir: str | Path) -> BundleManifest:
    path = Path(bundle_dir).expanduser().resolve() / MANIFEST_FILE_NAME
    with path.open(encoding="utf-8") as handle:
        manifest = BundleManifest.from_dict(json.load(handle))
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported AOT manifest schema: {manifest.schema_version}")
    if manifest.operator != "flash_attn_cute":
        raise ValueError(f"Unsupported AOT operator: {manifest.operator}")
    if manifest.compile_key_encoding != COMPILE_KEY_ENCODING:
        raise ValueError(f"Unsupported AOT compile key encoding: {manifest.compile_key_encoding!r}")
    return manifest
