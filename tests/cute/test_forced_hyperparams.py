import pytest
import torch

from flash_attn.cute.interface import flash_attn_func, _flash_attn_fwd, _flash_attn_bwd
from flash_attn.cute.testing import attention_ref


CUDA_AVAILABLE = torch.cuda.is_available()
COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0] if CUDA_AVAILABLE else 0

FWD_Q_STAGE_IDX = 24
FWD_IS_SPLIT_KV_IDX = 26
FWD_USE_2CTA_IDX = 30


pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required")


def _clear_compile_caches():
    for fn in (_flash_attn_fwd, _flash_attn_bwd):
        if hasattr(fn, "compile_cache"):
            fn.compile_cache.clear()


def _compile_cache_keys(fn):
    cache = fn.compile_cache
    if hasattr(cache, "cache"):
        cache = cache.cache
    return list(cache.keys())


def _randn_qkv(batch_size, seqlen_q, seqlen_k, nheads, headdim, dtype):
    q_ref = torch.randn(
        batch_size, seqlen_q, nheads, headdim, device="cuda", dtype=dtype, requires_grad=True
    )
    k_ref = torch.randn(
        batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype, requires_grad=True
    )
    v_ref = torch.randn(
        batch_size, seqlen_k, nheads, headdim, device="cuda", dtype=dtype, requires_grad=True
    )
    q = q_ref.detach().clone().requires_grad_(True)
    k = k_ref.detach().clone().requires_grad_(True)
    v = v_ref.detach().clone().requires_grad_(True)
    return (q, k, v), (q_ref, k_ref, v_ref)


def _check_flash_against_ref(*, seqlen_q, seqlen_k, headdim, causal, num_splits=1):
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    dtype = torch.bfloat16
    batch_size = 1
    nheads = 2

    (q, k, v), (q_ref, k_ref, v_ref) = _randn_qkv(
        batch_size, seqlen_q, seqlen_k, nheads, headdim, dtype
    )
    out, _ = flash_attn_func(q, k, v, causal=causal, num_splits=num_splits)
    out_ref, _ = attention_ref(q_ref, k_ref, v_ref, None, None, causal=causal)
    torch.testing.assert_close(out, out_ref, atol=3e-2, rtol=3e-2)

    grad = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), grad)
    torch.testing.assert_close(dq, dq_ref, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(dk, dk_ref, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(dv, dv_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason="q_stage is SM100-specific")
def test_forced_sm100_q_stage_and_bwd_single_block_are_correct():
    _clear_compile_caches()

    # Before forcing:
    # - fwd q_stage would be 1 because seqlen_q <= tile_m.
    # - bwd single-block compile-key flags would be True because each rounded
    #   sequence length covers one block.
    _check_flash_against_ref(seqlen_q=64, seqlen_k=64, headdim=128, causal=True)

    fwd_keys = _compile_cache_keys(_flash_attn_fwd)
    bwd_keys = _compile_cache_keys(_flash_attn_bwd)
    assert fwd_keys
    assert bwd_keys
    assert all(key[FWD_Q_STAGE_IDX] == 2 for key in fwd_keys)
    assert all(key[-2:] == (False, False) for key in bwd_keys)


@pytest.mark.skipif(
    COMPUTE_CAPABILITY not in (10, 11),
    reason="forward 2CTA is only available on SM100/SM110",
)
def test_forced_disable_2cta_forward_is_correct():
    _clear_compile_caches()

    # Before forcing, this dense non-causal shape satisfies the seqlen/head-dim
    # portion of the forward 2CTA gate.
    _check_flash_against_ref(seqlen_q=384, seqlen_k=384, headdim=128, causal=False)

    fwd_keys = _compile_cache_keys(_flash_attn_fwd)
    assert fwd_keys
    assert all(key[FWD_USE_2CTA_IDX] is False for key in fwd_keys)


@pytest.mark.skipif(
    COMPUTE_CAPABILITY not in (9, 10, 11),
    reason="tested forced SplitKV behavior targets SM90/SM100/SM110",
)
def test_forced_num_splits_one_is_correct_for_auto_split_shape():
    _clear_compile_caches()

    # Before forcing, num_splits=-1 on this small-Q long-K shape would let the
    # SplitKV heuristic choose multiple splits.
    _check_flash_against_ref(
        seqlen_q=1, seqlen_k=1024, headdim=64, causal=False, num_splits=-1
    )

    fwd_keys = _compile_cache_keys(_flash_attn_fwd)
    assert fwd_keys
    assert all(key[FWD_IS_SPLIT_KV_IDX] is False for key in fwd_keys)
