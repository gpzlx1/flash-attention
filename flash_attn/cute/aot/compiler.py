"""Exact raw-key AOT compilation for FA4 CuTe kernels."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flash_attn.cute.cache_utils import ArtifactIdentity, CapturedArtifact

from .config import AOTConfig
from .manifest import (
    ArtifactRecord,
    BundleManifest,
    create_manifest,
    sha256_file,
    write_manifest_atomic,
)
from .spec import AOTKernelKey


_CUTE_TARGETS = {"sm_90": "sm_90a", "sm_100": "sm_100a"}


def _torch_dtype(name: str):
    import torch

    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[name]


@dataclass(frozen=True)
class _ReplayRequest:
    target_arch: str
    dtype: str
    head_dim: int
    head_dim_v: int
    qhead_per_kvhead: int
    pack_gqa: bool
    training: bool
    deterministic: bool = False
    needs_lse: bool = False
    is_varlen: bool = True
    chunk_attention: bool = False
    causal: bool = False
    has_window_left: bool = False
    has_window_right: bool = False


def _compile_replay_request(request: _ReplayRequest):
    import torch

    from flash_attn.cute.cache_utils import capture_compiled_artifacts
    from flash_attn.cute.compile_context import compile_only
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

    batch = 2
    max_seqlen_q = 256
    max_seqlen_k = 320
    total_q = batch * max_seqlen_q
    total_k = batch * max_seqlen_k
    num_head_kv = 2
    num_head = num_head_kv * request.qhead_per_kvhead
    dtype = _torch_dtype(request.dtype)

    with capture_compiled_artifacts() as artifacts, compile_only():
        q_shape = (
            (total_q, num_head, request.head_dim)
            if request.is_varlen
            else (batch, max_seqlen_q, num_head, request.head_dim)
        )
        k_shape = (
            (total_k, num_head_kv, request.head_dim)
            if request.is_varlen
            else (batch, max_seqlen_k, num_head_kv, request.head_dim)
        )
        v_shape = (
            (total_k, num_head_kv, request.head_dim_v)
            if request.is_varlen
            else (batch, max_seqlen_k, num_head_kv, request.head_dim_v)
        )
        q = torch.empty(
            q_shape,
            device="cuda",
            dtype=dtype,
            requires_grad=request.training,
        )
        k = torch.empty(
            k_shape,
            device="cuda",
            dtype=dtype,
            requires_grad=request.training,
        )
        v = torch.empty(
            v_shape,
            device="cuda",
            dtype=dtype,
            requires_grad=request.training,
        )
        cu_seqlens_q = (
            torch.empty((batch + 1,), device="cuda", dtype=torch.int32)
            if request.is_varlen
            else None
        )
        cu_seqlens_k = (
            torch.empty((batch + 1,), device="cuda", dtype=torch.int32)
            if request.is_varlen
            else None
        )
        chunk_size = (
            torch.empty((batch,), device="cuda", dtype=torch.int32)
            if request.chunk_attention
            else None
        )

        out, lse = _flash_attn_fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            causal=request.causal,
            window_size_left=128 if request.has_window_left else None,
            window_size_right=128 if request.has_window_right else None,
            pack_gqa=request.pack_gqa,
            return_lse=request.needs_lse,
            chunk_size=chunk_size,
        )
        if request.training:
            if lse is None:
                raise RuntimeError("Training AOT compile did not produce LSE")
            _flash_attn_bwd(
                q,
                k,
                v,
                out,
                torch.empty_like(out),
                lse,
                causal=request.causal,
                window_size_left=128 if request.has_window_left else None,
                window_size_right=128 if request.has_window_right else None,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                deterministic=request.deterministic,
                chunk_size=chunk_size,
            )
    return artifacts


def _dtype_name(value: object) -> str | None:
    return {
        "Float16": "float16",
        "BFloat16": "bfloat16",
    }.get(getattr(value, "__name__", ""))


def _replay_request_for_kernel_key(
    kernel_key: AOTKernelKey,
) -> _ReplayRequest | None:
    """Reconstruct a standard dense, varlen, or chunk-attention invocation."""

    key = kernel_key.compile_key
    if kernel_key.family == "fwd":
        if len(key) != 43:
            return None
        dtype = _dtype_name(key[0])
        if dtype is None or key[28] != int(kernel_key.target_arch.removeprefix("sm_")):
            return None
        if not (
            isinstance(key[4], bool)
            and key[5] is False
            and key[6] is False
            and key[7] is False
            and key[8] is None
            and key[9] is None
            and key[13] is True
            and key[14] is True
            and key[15] is False
            and key[18] is False
            and key[19] is False
            and key[20] is False
            and key[21] is False
            and key[26] is False
            and key[29] is False
            and key[33] is True
            and key[34] is True
            and key[38] is False
            and key[39] is None
            and key[40] is None
            and key[41] is None
        ):
            return None
        if not all(isinstance(key[index], int) for index in (1, 2, 3)):
            return None
        if (
            not isinstance(key[27], bool)
            or not isinstance(key[10], bool)
            or not isinstance(key[11], bool)
            or key[11] != key[12]
            or not isinstance(key[16], bool)
            or not isinstance(key[17], bool)
            or not isinstance(key[32], bool)
        ):
            return None
        return _ReplayRequest(
            target_arch=kernel_key.target_arch,
            dtype=dtype,
            head_dim=key[1],
            head_dim_v=key[2],
            qhead_per_kvhead=key[3],
            pack_gqa=key[27],
            training=False,
            needs_lse=not key[10],
            is_varlen=not key[11],
            chunk_attention=not key[32],
            causal=key[4],
            has_window_left=key[16],
            has_window_right=key[17],
        )

    if kernel_key.family != "bwd" or len(key) < 30:
        return None
    if key[0] != int(kernel_key.target_arch.removeprefix("sm_")):
        return None
    dtype = _dtype_name(key[1])
    if dtype is None:
        return None
    if kernel_key.target_arch == "sm_90":
        deterministic_index = 22
        chunk_index = 33
        cu_seqlens_q_index = 23
        cu_seqlens_k_index = 24
        seqused_q_index = 25
        seqused_k_index = 26
        score_indexes = (27, 28, 29)
        feature_indexes = (30, 31, 32)
        absent_bi_indexes = (34, 35, 36)
    else:
        deterministic_index = 14
        chunk_index = 26
        cu_seqlens_q_index = 22
        cu_seqlens_k_index = 23
        seqused_q_index = 24
        seqused_k_index = 25
        score_indexes = (16, 17, 18)
        feature_indexes = (19, 20, 21)
        absent_bi_indexes = (27, 28, 29)
    if not (
        key[cu_seqlens_q_index] == key[cu_seqlens_k_index]
        and key[seqused_q_index] is True
        and key[seqused_k_index] is True
        and all(key[index] is False for index in score_indexes)
        and all(key[index] in (False, None) for index in feature_indexes)
        and all(key[index] is True for index in absent_bi_indexes)
    ):
        return None
    if not all(isinstance(key[index], int) for index in (2, 3, 4)):
        return None
    if (
        not isinstance(key[11], bool)
        or not isinstance(key[deterministic_index], bool)
        or not isinstance(key[6], bool)
        or not isinstance(key[7], bool)
        or not isinstance(key[chunk_index], bool)
    ):
        return None
    return _ReplayRequest(
        target_arch=kernel_key.target_arch,
        dtype=dtype,
        head_dim=key[2],
        head_dim_v=key[3],
        qhead_per_kvhead=key[4],
        pack_gqa=key[11],
        training=True,
        deterministic=key[deterministic_index],
        needs_lse=True,
        is_varlen=not key[cu_seqlens_q_index],
        chunk_attention=not key[chunk_index],
        causal=key[5],
        has_window_left=key[6],
        has_window_right=key[7],
    )


def _compile_kernel_key(kernel_key: AOTKernelKey) -> list[CapturedArtifact]:
    """Compile exactly one requested artifact, validating its raw compile key."""

    identity = ArtifactIdentity.from_compile_key(
        kernel_key.family,
        kernel_key.compile_key,
        target_arch=kernel_key.target_arch,
    )
    if kernel_key.family in {"fwd", "bwd"}:
        replay_request = _replay_request_for_kernel_key(kernel_key)
        if replay_request is None:
            raise RuntimeError(
                "Cannot replay this AOT kernel key through the standard attention dispatcher: "
                f"family={kernel_key.family}, compile_key={kernel_key.literal}"
            )
        captured = _compile_replay_request(replay_request)
    elif kernel_key.family == "bwd_pre":
        from flash_attn.cute.interface import _compile_bwd_preprocess

        captured = [
            CapturedArtifact(
                family=kernel_key.family,
                key=kernel_key.compile_key,
                function=_compile_bwd_preprocess(*kernel_key.compile_key),
            )
        ]
    elif kernel_key.family == "bwd_post":
        from flash_attn.cute.interface import _compile_bwd_postprocess

        captured = [
            CapturedArtifact(
                family=kernel_key.family,
                key=kernel_key.compile_key,
                function=_compile_bwd_postprocess(*kernel_key.compile_key),
            )
        ]
    elif kernel_key.family == "fwd_combine":
        from flash_attn.cute.interface import _compile_fwd_combine

        captured = [
            CapturedArtifact(
                family=kernel_key.family,
                key=kernel_key.compile_key,
                function=_compile_fwd_combine(*kernel_key.compile_key),
            )
        ]
    else:  # pragma: no cover - parsed keys already validate this
        raise AssertionError(f"Unsupported AOT kernel family: {kernel_key.family}")

    matches = [
        artifact
        for artifact in captured
        if ArtifactIdentity.from_compile_key(
            artifact.family,
            artifact.key,
            target_arch=kernel_key.target_arch,
        )
        == identity
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "AOT kernel key did not reproduce exactly one artifact: "
            f"family={identity.family}, compile_key_digest={identity.compile_key_digest}"
        )
    return matches


def _export_arch(
    arch: str,
    kernel_keys: tuple[AOTKernelKey, ...],
    staging_dir: Path,
) -> list[dict[str, Any]]:
    os.environ["FLASH_ATTENTION_ARCH"] = arch
    os.environ["CUTE_DSL_ARCH"] = _CUTE_TARGETS[arch]
    os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] = "0"
    os.environ["FLASH_ATTENTION_AOT_MODE"] = "off"
    os.environ.pop("FLASH_ATTENTION_AOT_BUNDLE", None)

    dependencies: dict[ArtifactIdentity, Any] = {}
    compile_keys: dict[ArtifactIdentity, str] = {}
    for kernel_key in kernel_keys:
        for artifact in _compile_kernel_key(kernel_key):
            identity = ArtifactIdentity.from_compile_key(
                artifact.family,
                artifact.key,
                target_arch=arch,
            )
            dependencies[identity] = artifact.function
            compile_keys[identity] = kernel_key.literal

    records: list[dict[str, Any]] = []
    for identity, function in sorted(dependencies.items()):
        family = identity.family
        digest = identity.compile_key_digest
        if not hasattr(function, "export_to_c"):
            raise RuntimeError(
                f"Cannot export loaded function for {family}/{digest}; "
                "AOT builds must run with persistent cache disabled"
            )
        symbol = f"fa4_chunk_{family.replace('.', '_')}_{digest[:20]}"
        relative_path = Path(arch) / family / f"{digest}.o"
        destination = staging_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.stem}.{os.getpid()}.tmp.o")
        function.export_to_c(
            object_file_path=str(temporary),
            function_name=symbol,
        )
        os.replace(temporary, destination)
        records.append(
            {
                "target_arch": arch,
                "family": family,
                "compile_key": compile_keys[identity],
                "compile_key_digest": digest,
                "relative_path": relative_path.as_posix(),
                "symbol": symbol,
                "size_bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        )
    return records


def _build_arch_in_subprocess(
    arch: str,
    kernel_keys: tuple[AOTKernelKey, ...],
    staging_dir: Path,
) -> list[ArtifactRecord]:
    plan_path = staging_dir / f".{arch}.plan.json"
    result_path = staging_dir / f".{arch}.records.json"
    plan_path.write_text(
        json.dumps(
            {
                "kernel_keys": [
                    {
                        "compile_key": kernel_key.literal,
                        "family": kernel_key.family,
                        "target_arch": kernel_key.target_arch,
                    }
                    for kernel_key in kernel_keys
                ],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "FLASH_ATTENTION_ARCH": arch,
        "CUTE_DSL_ARCH": _CUTE_TARGETS[arch],
        "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "0",
        "FLASH_ATTENTION_AOT_MODE": "off",
    }
    env.pop("FLASH_ATTENTION_AOT_BUNDLE", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flash_attn.cute.aot.worker",
            "--arch",
            arch,
            "--plan",
            str(plan_path),
            "--staging-dir",
            str(staging_dir),
            "--result",
            str(result_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30 * 60,
    )
    plan_path.unlink(missing_ok=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"AOT worker for {arch} failed with code {result.returncode}:\n"
            f"{result.stdout}{result.stderr}"
        )
    if not result_path.is_file():
        raise RuntimeError(f"AOT worker for {arch} did not produce {result_path}")
    records = json.loads(result_path.read_text(encoding="utf-8"))
    result_path.unlink()
    return [ArtifactRecord.from_dict(record) for record in records]


def build_bundle(config: AOTConfig) -> BundleManifest:
    """Compile every configured architecture and atomically publish the bundle."""

    output_dir = config.output_directory
    if output_dir.exists():
        raise FileExistsError(
            f"AOT output already exists: {output_dir}; remove it or choose another directory"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}.{os.getpid()}.staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    artifacts: list[ArtifactRecord] = []
    try:
        for arch in config.target_archs:
            arch_kernel_keys = tuple(
                kernel_key for kernel_key in config.kernel_keys if kernel_key.target_arch == arch
            )
            artifacts.extend(
                _build_arch_in_subprocess(
                    arch,
                    arch_kernel_keys,
                    staging_dir,
                )
            )
        manifest = create_manifest(
            target_archs=config.target_archs,
            artifacts=tuple(
                sorted(artifacts, key=lambda item: (item.family, item.compile_key_digest))
            ),
        )
        write_manifest_atomic(manifest, staging_dir)
        os.replace(staging_dir, output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
