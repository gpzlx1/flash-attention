import pytest
import torch

from flash_attn.cute import utils
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd, flash_attn_func
from flash_attn.cute.testing import attention_ref


CUDA_AVAILABLE = torch.cuda.is_available()
COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0] if CUDA_AVAILABLE else 0
FWD_Q_STAGE_IDX, FWD_IS_SPLIT_KV_IDX, FWD_USE_2CTA_IDX = 24, 26, 30

pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required")


def _clear_compile_caches():
    _flash_attn_fwd.compile_cache.clear()
    _flash_attn_bwd.compile_cache.clear()


def _compile_cache_keys(fn):
    cache = getattr(fn.compile_cache, "cache", fn.compile_cache)
    return list(cache.keys())


@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,headdim,causal,num_splits,archs,checks",
    [
        (64, 64, 128, True, 1, (10,), {"q_stage", "bwd_single_block"}),
        (128, 128, 128, False, 1, (10, 11), {"force_2cta_length_gate"}),
        (1, 1024, 64, False, -1, (9, 10, 11), {"no_splitkv"}),
    ],
)
def test_forced_hyperparams_are_correct(
    seqlen_q, seqlen_k, headdim, causal, num_splits, archs, checks
):
    if COMPUTE_CAPABILITY not in archs:
        pytest.skip(f"requires compute capability in {archs}")
    if "force_2cta_length_gate" in checks and utils._get_disable_2cta_default():
        pytest.skip("2CTA disabled by environment or CUDA version")
    _clear_compile_caches()
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)

    shape_q = (1, seqlen_q, 2, headdim)
    shape_kv = (1, seqlen_k, 2, headdim)
    q_ref = torch.randn(shape_q, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_ref = torch.randn(shape_kv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_ref = torch.randn(shape_kv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v = [x.detach().clone().requires_grad_(True) for x in (q_ref, k_ref, v_ref)]

    out, _ = flash_attn_func(q, k, v, causal=causal, num_splits=num_splits)
    out_ref, _ = attention_ref(q_ref, k_ref, v_ref, None, None, causal=causal)
    torch.testing.assert_close(out, out_ref, atol=3e-2, rtol=3e-2)

    grad = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad)
    grads_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), grad)
    for grad_actual, grad_ref in zip(grads, grads_ref):
        torch.testing.assert_close(grad_actual, grad_ref, atol=5e-2, rtol=5e-2)

    fwd_keys = _compile_cache_keys(_flash_attn_fwd)
    assert fwd_keys
    if "q_stage" in checks:
        assert all(key[FWD_Q_STAGE_IDX] == 2 for key in fwd_keys)
    if "force_2cta_length_gate" in checks:
        assert all(key[FWD_USE_2CTA_IDX] is True for key in fwd_keys)
    if "no_splitkv" in checks:
        assert all(key[FWD_IS_SPLIT_KV_IDX] is False for key in fwd_keys)
    if "bwd_single_block" in checks:
        assert all(key[-2:] == (False, False) for key in _compile_cache_keys(_flash_attn_bwd))
