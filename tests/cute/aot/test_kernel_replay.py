import os

import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute.aot.compiler import (
    _ReplayRequest,
    _compile_replay_request,
    _replay_request_for_kernel_key,
    build_bundle,
)
from flash_attn.cute.aot.config import load_config
from flash_attn.cute.aot.runtime import configure_aot, load_aot_bundle
from flash_attn.cute.aot.spec import AOTKernelKey
from flash_attn.cute.cache_utils import JITCache
from flash_attn.cute.interface import (
    _bwd_postprocess_convert,
    _bwd_preprocess,
    _flash_attn_bwd,
    _flash_attn_fwd,
    flash_attn_func,
    flash_attn_varlen_func,
    flash_chunk_attn_varlen_func,
)


CUDA_AVAILABLE = torch.cuda.is_available()
COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0] if CUDA_AVAILABLE else 0
pytestmark = pytest.mark.skipif(
    COMPUTE_CAPABILITY not in (9, 10),
    reason="SM90 or SM100 GPU is required for AOT integration tests",
)


@pytest.fixture(scope="module")
def aot_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("aot")
    output = root / "bundle"
    config = root / "config.toml"
    target_arch = f"sm_{COMPUTE_CAPABILITY}0"
    os.environ["FLASH_ATTENTION_ARCH"] = target_arch
    os.environ["CUTE_DSL_ARCH"] = {"sm_90": "sm_90a", "sm_100": "sm_100a"}[target_arch]
    configure_aot(mode="off")
    for function, family in (
        (_flash_attn_fwd, "fwd"),
        (_bwd_preprocess, "bwd_pre"),
        (_flash_attn_bwd, "bwd"),
        (_bwd_postprocess_convert, "bwd_post"),
    ):
        function.compile_cache = JITCache(name=family)

    requests = (
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            False,
            is_varlen=True,
            chunk_attention=True,
            causal=True,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            False,
            is_varlen=False,
            causal=False,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            False,
            is_varlen=False,
            causal=True,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            False,
            is_varlen=True,
            causal=True,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            True,
            deterministic=False,
            needs_lse=True,
            is_varlen=False,
            causal=True,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            True,
            deterministic=False,
            needs_lse=True,
            is_varlen=True,
            causal=True,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            False,
            needs_lse=True,
            is_varlen=True,
            chunk_attention=True,
            causal=True,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            True,
            deterministic=False,
            needs_lse=True,
            is_varlen=True,
            chunk_attention=True,
            causal=True,
        ),
        _ReplayRequest(
            target_arch,
            "float16",
            64,
            64,
            4,
            True,
            True,
            deterministic=True,
            needs_lse=True,
            is_varlen=True,
            chunk_attention=True,
            causal=True,
        ),
    )
    original_compile = cute.compile
    try:
        cute.compile = lambda *_args, **_kwargs: object()
        kernel_keys = {
            AOTKernelKey.from_compile_key(
                target_arch=target_arch,
                family=artifact.family,
                compile_key=artifact.key,
            )
            for request in requests
            for artifact in _compile_replay_request(request)
        }
    finally:
        cute.compile = original_compile

    config_lines = [
        "schema_version = 1",
        "",
    ]
    for family in sorted({kernel_key.family for kernel_key in kernel_keys}):
        config_lines.extend(
            [
                f"[kernels.{target_arch}.{family}]",
                "compile_keys = [",
                *[
                    f"  {kernel_key.literal!r},"
                    for kernel_key in sorted(
                        key for key in kernel_keys if key.family == family
                    )
                ],
                "]",
                "",
            ]
        )
    config_lines.extend(
        [
            "[output]",
            f'directory = "{output}"',
            "",
        ]
    )
    config.write_text("\n".join(config_lines))
    build_bundle(load_config(config))
    return output


def _fresh_compile_caches(monkeypatch):
    for function, family in (
        (_flash_attn_fwd, "fwd"),
        (_bwd_preprocess, "bwd_pre"),
        (_flash_attn_bwd, "bwd"),
        (_bwd_postprocess_convert, "bwd_post"),
    ):
        monkeypatch.setattr(function, "compile_cache", JITCache(name=family))


def _inputs(*, requires_grad):
    torch.manual_seed(2026)
    q = torch.randn(
        39, 8, 64, device="cuda", dtype=torch.float16, requires_grad=requires_grad
    )
    k = torch.randn(
        49, 2, 64, device="cuda", dtype=torch.float16, requires_grad=requires_grad
    )
    v = torch.randn(
        49, 2, 64, device="cuda", dtype=torch.float16, requires_grad=requires_grad
    )
    cu_q = torch.tensor([0, 16, 39], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 20, 49], device="cuda", dtype=torch.int32)
    chunks = torch.tensor([4, 7], device="cuda", dtype=torch.int32)
    return q, k, v, cu_q, cu_k, chunks


def _run_training(deterministic):
    q, k, v, cu_q, cu_k, chunks = _inputs(requires_grad=True)
    out, _ = flash_chunk_attn_varlen_func(
        q,
        k,
        v,
        chunks,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=23,
        max_seqlen_k=29,
        causal=True,
        deterministic=deterministic,
    )
    torch.manual_seed(99)
    grad = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad)
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


@pytest.mark.parametrize("deterministic", [False, True])
def test_aot_matches_jit_without_compilation(aot_bundle, monkeypatch, deterministic):
    configure_aot(mode="off")
    _fresh_compile_caches(monkeypatch)
    jit_results = _run_training(deterministic)

    _fresh_compile_caches(monkeypatch)
    load_aot_bundle(aot_bundle, mode="require")

    def fail_compile(*_args, **_kwargs):
        raise AssertionError("JIT compilation is forbidden in strict AOT mode")

    monkeypatch.setattr(cute, "compile", fail_compile)
    try:
        aot_results = _run_training(deterministic)
        repeated_results = _run_training(deterministic) if deterministic else None
    finally:
        configure_aot(mode="off")

    for actual, expected in zip(aot_results, jit_results):
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)
    if repeated_results is not None:
        for actual, repeated in zip(aot_results, repeated_results):
            assert torch.equal(actual, repeated)


def test_one_aot_forward_handles_dynamic_lengths_and_chunk_values(
    aot_bundle, monkeypatch
):
    _fresh_compile_caches(monkeypatch)
    load_aot_bundle(aot_bundle, mode="require")
    monkeypatch.setattr(
        cute,
        "compile",
        lambda *_args, **_kwargs: pytest.fail("strict AOT unexpectedly compiled"),
    )
    try:
        q, k, v, cu_q, cu_k, chunks = _inputs(requires_grad=False)
        first, _ = flash_chunk_attn_varlen_func(
            q,
            k,
            v,
            chunks,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=23,
            max_seqlen_k=29,
            causal=True,
        )
        second_chunks = torch.tensor([3, 11], device="cuda", dtype=torch.int32)
        second, _ = flash_chunk_attn_varlen_func(
            q,
            k,
            v,
            second_chunks,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=23,
            max_seqlen_k=29,
            causal=True,
        )
    finally:
        configure_aot(mode="off")

    assert first.shape == second.shape == q.shape
    assert not torch.equal(first, second)


def test_aot_replays_dense_and_varlen_attention(aot_bundle, monkeypatch):
    _fresh_compile_caches(monkeypatch)
    load_aot_bundle(aot_bundle, mode="require")
    monkeypatch.setattr(
        cute,
        "compile",
        lambda *_args, **_kwargs: pytest.fail("strict AOT unexpectedly compiled"),
    )
    try:
        q = torch.randn(
            2,
            17,
            8,
            64,
            device="cuda",
            dtype=torch.float16,
            requires_grad=True,
        )
        k = torch.randn(
            2,
            19,
            2,
            64,
            device="cuda",
            dtype=torch.float16,
            requires_grad=True,
        )
        v = torch.randn_like(k)
        v.requires_grad_(True)
        dense, _ = flash_attn_func(q, k, v, causal=True)
        torch.autograd.grad(dense, (q, k, v), torch.randn_like(dense))
        dense_noncausal, _ = flash_attn_func(
            q.detach(), k.detach(), v.detach(), causal=False
        )

        q_varlen, k_varlen, v_varlen, cu_q, cu_k, _ = _inputs(requires_grad=True)
        varlen, _ = flash_attn_varlen_func(
            q_varlen,
            k_varlen,
            v_varlen,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=23,
            max_seqlen_k=29,
            causal=True,
        )
        torch.autograd.grad(
            varlen,
            (q_varlen, k_varlen, v_varlen),
            torch.randn_like(varlen),
        )
    finally:
        configure_aot(mode="off")

    assert dense.shape == q.shape
    assert dense_noncausal.shape == q.shape
    assert varlen.shape == q_varlen.shape


def test_noncausal_forward_key_is_replayable(monkeypatch):
    target_arch = f"sm_{COMPUTE_CAPABILITY}0"
    _flash_attn_fwd.compile_cache = JITCache(name="fwd")
    original_compile = cute.compile
    try:
        monkeypatch.setattr(cute, "compile", lambda *_args, **_kwargs: object())
        artifact = next(
            item
            for item in _compile_replay_request(
                _ReplayRequest(
                    target_arch,
                    "float16",
                    64,
                    64,
                    4,
                    True,
                    False,
                    is_varlen=False,
                    causal=False,
                )
            )
            if item.family == "fwd"
        )
    finally:
        monkeypatch.setattr(cute, "compile", original_compile)

    replay = _replay_request_for_kernel_key(
        AOTKernelKey.from_compile_key(
            target_arch=target_arch,
            family="fwd",
            compile_key=artifact.key,
        )
    )
    assert replay is not None
    assert not replay.causal
    assert not replay.is_varlen


def test_aot_inference_with_lse_requires_no_compilation(aot_bundle, monkeypatch):
    _fresh_compile_caches(monkeypatch)
    load_aot_bundle(aot_bundle, mode="require")
    monkeypatch.setattr(
        cute,
        "compile",
        lambda *_args, **_kwargs: pytest.fail("strict AOT unexpectedly compiled"),
    )
    try:
        q, k, v, cu_q, cu_k, chunks = _inputs(requires_grad=False)
        out, lse = flash_chunk_attn_varlen_func(
            q,
            k,
            v,
            chunks,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=23,
            max_seqlen_k=29,
            causal=True,
            return_lse=True,
        )
    finally:
        configure_aot(mode="off")

    assert out.shape == q.shape
    assert lse is not None
    assert lse.shape == (q.shape[1], q.shape[0])


def test_require_mode_reports_unconfigured_variant(aot_bundle, monkeypatch):
    _fresh_compile_caches(monkeypatch)
    load_aot_bundle(aot_bundle, mode="require")
    try:
        q, _, _, cu_q, cu_k, chunks = _inputs(requires_grad=False)
        k = torch.randn(49, 1, 64, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        with pytest.raises(
            RuntimeError,
            match="Required FA4 AOT artifact is missing",
        ) as error:
            flash_chunk_attn_varlen_func(
                q,
                k,
                v,
                chunks,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=23,
                max_seqlen_k=29,
                causal=True,
            )
        assert "compile_key=" in str(error.value)
        assert "toml_table=kernels." in str(error.value)
    finally:
        configure_aot(mode="off")
