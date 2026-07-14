"""Runtime loading and policy enforcement for FA4 AOT bundles."""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cutlass.cute as cute
import torch

from flash_attn.cute.cache_utils import (
    ArtifactIdentity,
    CallableFunction,
    CompileKeyType,
    set_aot_runtime_state,
)

from .manifest import (
    COMPILE_KEY_ENCODING,
    ArtifactRecord,
    BundleManifest,
    MANIFEST_FILE_NAME,
    current_environment,
    load_manifest,
    sha256_file,
)
from .spec import AOTKernelKey


AOTMode = Literal["off", "prefer", "require"]
_VALID_MODES = {"off", "prefer", "require"}
_DEFAULT_BUNDLE_PATH = Path(__file__).with_name("bundle-artifacts")


def _normalize_mode(mode: str) -> AOTMode:
    if mode not in _VALID_MODES:
        raise ValueError(f"Invalid AOT mode {mode!r}; expected off, prefer, or require")
    return mode  # type: ignore[return-value]


def _current_arch() -> str | None:
    override = os.environ.get("FLASH_ATTENTION_ARCH")
    if override:
        match = re.fullmatch(r"(?:sm_?)?(\d+)(\d)[af]?", override, re.IGNORECASE)
        if match:
            return f"sm_{match.group(1)}{match.group(2)}"
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


@dataclass
class AOTBundle:
    path: Path
    manifest: BundleManifest
    _records: dict[ArtifactIdentity, ArtifactRecord] = field(init=False)
    _functions: dict[ArtifactIdentity, CallableFunction] = field(default_factory=dict)
    _function_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self._records = {record.identity: record for record in self.manifest.artifacts}
        if len(self._records) != len(self.manifest.artifacts):
            raise ValueError("AOT manifest contains duplicate family/compile-key entries")

    def validate(self, *, check_current_arch: bool = True) -> None:
        expected = current_environment()
        mismatches = []
        for field_name in (
            "flash_attn_version",
            "source_fingerprint",
            "python_abi",
            "host_machine",
            "cuda_toolkit",
            "cutlass_version",
            "tvm_ffi_version",
        ):
            actual = getattr(self.manifest, field_name)
            if actual != expected[field_name]:
                mismatches.append(
                    f"{field_name}: bundle={actual!r}, runtime={expected[field_name]!r}"
                )
        if self.manifest.codegen_settings != expected["codegen_settings"]:
            mismatches.append(
                "codegen_settings: "
                f"bundle={self.manifest.codegen_settings!r}, "
                f"runtime={expected['codegen_settings']!r}"
            )
        if self.manifest.compile_key_encoding != COMPILE_KEY_ENCODING:
            mismatches.append(
                "compile_key_encoding: "
                f"bundle={self.manifest.compile_key_encoding!r}, "
                f"runtime={COMPILE_KEY_ENCODING!r}"
            )
        current_arch = _current_arch()
        expected_targets = {"sm_90": "sm_90a", "sm_100": "sm_100a"}
        for arch in self.manifest.target_archs:
            if self.manifest.compile_targets.get(arch) != expected_targets.get(arch):
                mismatches.append(
                    f"compile_target[{arch}]: bundle="
                    f"{self.manifest.compile_targets.get(arch)!r}, "
                    f"expected={expected_targets.get(arch)!r}"
                )
        if (
            check_current_arch
            and current_arch is not None
            and current_arch not in self.manifest.target_archs
        ):
            mismatches.append(
                f"target_arch: bundle={self.manifest.target_archs!r}, runtime={current_arch!r}"
            )
        if mismatches:
            raise RuntimeError("Incompatible FA4 AOT bundle: " + "; ".join(mismatches))

        root = self.path.resolve()
        for record in self.manifest.artifacts:
            if record.target_arch not in self.manifest.target_archs:
                raise RuntimeError(
                    f"AOT artifact has unsupported target architecture: {record.target_arch}"
                )
            artifact_path = (root / record.relative_path).resolve()
            try:
                artifact_path.relative_to(root)
            except ValueError as exc:
                raise RuntimeError(
                    f"AOT artifact escapes bundle directory: {record.relative_path}"
                ) from exc
            if artifact_path.relative_to(root).parts[0] != record.target_arch:
                raise RuntimeError(
                    "AOT artifact target architecture does not match its path: "
                    f"{record.relative_path}"
                )
            if not artifact_path.is_file():
                raise RuntimeError(f"Missing AOT artifact: {record.relative_path}")
            if artifact_path.stat().st_size != record.size_bytes:
                raise RuntimeError(f"AOT artifact size mismatch: {record.relative_path}")
            if sha256_file(artifact_path) != record.sha256:
                raise RuntimeError(f"AOT artifact checksum mismatch: {record.relative_path}")

    def lookup(self, family: str, key: CompileKeyType) -> CallableFunction | None:
        target_arch = _current_arch()
        if target_arch is None:
            return None
        identity = ArtifactIdentity.from_compile_key(
            family,
            key,
            target_arch=target_arch,
        )
        with self._function_lock:
            if identity in self._functions:
                return self._functions[identity]
            record = self._records.get(identity)
            if record is None:
                return None
            module = cute.runtime.load_module(
                str(self.path / record.relative_path), enable_tvm_ffi=True
            )
            function = getattr(module, record.symbol)
            self._functions[identity] = function
            _log_aot(
                logging.INFO,
                "FA4 AOT hit "
                f"family={family} arch={target_arch} artifact={record.relative_path} "
                f"compile_key={_compile_key_literal(family, key, target_arch)}",
            )
            return function

    def miss_message(self, family: str, key: CompileKeyType) -> str:
        return _require_miss_message(
            "Required FA4 AOT artifact is missing",
            family,
            key,
        )


_bundle: AOTBundle | None = None
_mode: AOTMode = "prefer"
_generation = 0
_environment_checked = False
_jit_fallback_logged_keys: set[ArtifactIdentity] = set()
_jit_fallback_lock = threading.Lock()
_AOT_LOGGER_NAME = "flash_attn_aot"
_aot_logger = logging.getLogger(_AOT_LOGGER_NAME)
_aot_log_handler: logging.Handler | None = None


def _configure_aot_logging() -> None:
    global _aot_log_handler

    if _mode == "off":
        if _aot_log_handler is not None:
            _aot_logger.removeHandler(_aot_log_handler)
            _aot_log_handler = None
        return
    if _aot_log_handler is None:
        _aot_log_handler = logging.StreamHandler(sys.stdout)
        _aot_log_handler.setFormatter(logging.Formatter("[FA AOT] %(message)s"))
        _aot_logger.addHandler(_aot_log_handler)
    _aot_logger.setLevel(logging.DEBUG)


def _log_aot(level: int, message: str) -> None:
    if _mode == "off":
        return
    _configure_aot_logging()
    _aot_logger.log(level, message)


def _publish_state() -> None:
    _configure_aot_logging()
    set_aot_runtime_state(_mode, _generation)


def load_aot_bundle(path: str | Path, mode: AOTMode = "prefer") -> AOTBundle:
    """Validate and activate an AOT bundle for subsequent FA4 calls."""

    global _bundle, _mode, _generation, _environment_checked
    bundle_path = Path(path).expanduser().resolve()
    bundle = AOTBundle(bundle_path, load_manifest(bundle_path))
    bundle.validate()
    _bundle = bundle
    _mode = _normalize_mode(mode)
    _generation += 1
    _publish_state()
    _environment_checked = True
    return bundle


def configure_aot(*, mode: AOTMode = "prefer", bundle: AOTBundle | None = None) -> None:
    """Configure AOT state programmatically, primarily for tests and embedding."""

    global _bundle, _mode, _generation, _environment_checked
    _bundle = bundle
    _mode = _normalize_mode(mode)
    _generation += 1
    _publish_state()
    _environment_checked = True


def _load_from_environment_once() -> None:
    global _mode, _generation, _environment_checked
    if _environment_checked:
        return
    _environment_checked = True
    mode = _normalize_mode(os.environ.get("FLASH_ATTENTION_AOT_MODE", "prefer"))
    if mode == "off":
        _mode = mode
        _generation += 1
        _publish_state()
        return
    path = os.environ.get("FLASH_ATTENTION_AOT_BUNDLE")
    if path:
        load_aot_bundle(path, mode=mode)
    elif (_DEFAULT_BUNDLE_PATH / MANIFEST_FILE_NAME).is_file():
        load_aot_bundle(_DEFAULT_BUNDLE_PATH, mode=mode)
    else:
        _mode = mode
        _generation += 1
        _publish_state()


def lookup_aot(family: str, key: CompileKeyType) -> CallableFunction | None:
    _load_from_environment_once()
    if _mode == "off" or _bundle is None:
        return None
    return _bundle.lookup(family, key)


def aot_mode_generation() -> tuple[AOTMode, int]:
    """Return the current lookup policy without constructing an artifact key."""

    _load_from_environment_once()
    return _mode, _generation


def require_aot() -> bool:
    _load_from_environment_once()
    return _mode == "require"


def aot_miss_error(family: str, key: CompileKeyType) -> RuntimeError:
    _load_from_environment_once()
    if _bundle is None:
        message = _require_miss_message(
            "FLASH_ATTENTION_AOT_MODE=require but no AOT bundle is configured; "
            "set FLASH_ATTENTION_AOT_BUNDLE or call load_aot_bundle",
            family,
            key,
        )
    else:
        message = _bundle.miss_message(family, key)
    _log_aot(logging.WARNING, f"FA4 AOT miss {message}")
    return RuntimeError(message)


def _target_arch_for_kernel_key(family: str, key: CompileKeyType) -> str | None:
    if family == "fwd" and len(key) > 28:
        arch = key[28]
    elif family == "bwd" and key:
        arch = key[0]
    elif family == "bwd_post" and key:
        arch = key[-1]
    else:
        return _current_arch()
    return f"sm_{arch}" if arch in (90, 100) else None


def _compile_key_literal(
    family: str,
    key: CompileKeyType,
    target_arch: str | None = None,
) -> str:
    target_arch = target_arch or _target_arch_for_kernel_key(family, key)
    if target_arch is None:
        return repr(key)
    try:
        return AOTKernelKey.from_compile_key(
            target_arch=target_arch,
            family=family,
            compile_key=key,
        ).literal
    except ValueError:
        return repr(key)


def _require_miss_message(prefix: str, family: str, key: CompileKeyType) -> str:
    target_arch = _target_arch_for_kernel_key(family, key)
    compile_key = _compile_key_literal(family, key, target_arch)
    if target_arch is None:
        return f"{prefix}: family={family!r}, arch=unknown, compile_key={compile_key}"
    return (
        f"{prefix}: family={family!r}, arch={target_arch}, compile_key={compile_key}, "
        f"toml_table=kernels.{target_arch}.{family}.compile_keys"
    )


def log_jit_fallback_once(family: str, key: CompileKeyType) -> None:
    """Log one replayable warning for each JIT fallback in prefer mode."""

    _load_from_environment_once()
    if _mode != "prefer":
        return
    identity = ArtifactIdentity.from_compile_key(family, key)
    with _jit_fallback_lock:
        if identity in _jit_fallback_logged_keys:
            return
        _jit_fallback_logged_keys.add(identity)
        target_arch = _target_arch_for_kernel_key(family, key)
        if target_arch is None:
            _log_aot(
                logging.WARNING,
                "FA4 AOT miss "
                f"family={family} arch=unknown compile_key={_compile_key_literal(family, key)}",
            )
        else:
            _log_aot(
                logging.WARNING,
                "FA4 AOT miss "
                f"family={family} arch={target_arch} "
                f"compile_key={_compile_key_literal(family, key, target_arch)} "
                f"toml_table=kernels.{target_arch}.{family}.compile_keys",
            )
