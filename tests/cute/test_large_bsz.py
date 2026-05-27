"""Test flash attention with batch size > 65535 to exercise the grid dimension overflow fix.

Uses minimal sequence lengths and head counts to keep memory usage low (~200MB total).
"""
import pytest
import torch

from flash_attn.cute import flash_attn_func


def attention_ref(q, k, v, causal=False):
    """Simple reference attention for correctness check."""
    scale = q.shape[-1] ** -0.5
    # q, k, v: (batch, seqlen, heads, headdim)
    q = q.transpose(1, 2)  # (batch, heads, seqlen, headdim)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        seqlen_q, seqlen_k = scores.shape[-2], scores.shape[-1]
        row_idx = torch.arange(seqlen_q, device=scores.device).unsqueeze(1)
        col_idx = torch.arange(seqlen_k, device=scores.device).unsqueeze(0)
        causal_mask = col_idx > row_idx + (seqlen_k - seqlen_q)
        scores.masked_fill_(causal_mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    return out.transpose(1, 2)  # (batch, seqlen, heads, headdim)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_large_batch_fwd(causal, dtype):
    """Forward-only test with batch > 65535."""
    batch_size = 70000
    seqlen = 2
    num_heads = 2
    head_dim = 64

    torch.manual_seed(42)
    q = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal)

    out_ref = attention_ref(q, k, v, causal=causal)
    atol = 1e-2 if dtype == torch.float16 else 2e-2
    assert torch.allclose(out, out_ref, atol=atol, rtol=1e-2), (
        f"Max diff: {(out - out_ref).abs().max().item()}"
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_large_batch_bwd(causal, dtype):
    """Forward + backward test with batch > 65535."""
    batch_size = 70000
    seqlen = 2
    num_heads = 2
    head_dim = 64

    torch.manual_seed(42)
    q = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    out, lse = flash_attn_func(q, k, v, causal=causal)
    dout = torch.randn_like(out)
    out.backward(dout)

    dq, dk, dv = q.grad, k.grad, v.grad
    assert dq is not None and dk is not None and dv is not None

    # Reference backward
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    out_ref = attention_ref(q_ref, k_ref, v_ref, causal=causal)
    out_ref.backward(dout)

    atol = 1e-2 if dtype == torch.float16 else 2e-2
    assert torch.allclose(dq, q_ref.grad, atol=atol, rtol=1e-2), (
        f"dQ max diff: {(dq - q_ref.grad).abs().max().item()}"
    )
    assert torch.allclose(dk, k_ref.grad, atol=atol, rtol=1e-2), (
        f"dK max diff: {(dk - k_ref.grad).abs().max().item()}"
    )
    assert torch.allclose(dv, v_ref.grad, atol=atol, rtol=1e-2), (
        f"dV max diff: {(dv - v_ref.grad).abs().max().item()}"
    )


@pytest.mark.parametrize("dtype", [torch.float16])
def test_flash_attn_large_batch_boundary(dtype):
    """Test at exact boundary: batch = 65536 (one above 65535 limit)."""
    batch_size = 65536
    seqlen = 1
    num_heads = 4
    head_dim = 64

    torch.manual_seed(123)
    q = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(batch_size, seqlen, num_heads, head_dim, device="cuda", dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=False)

    # With seqlen=1, output should equal v (softmax of single element = 1.0)
    assert torch.allclose(out, v, atol=1e-3, rtol=1e-3), (
        f"Max diff: {(out - v).abs().max().item()}"
    )


if __name__ == "__main__":
    print("Testing forward with batch=70000, causal=False, fp16...")
    test_flash_attn_large_batch_fwd(causal=False, dtype=torch.float16)
    print("PASSED")

    print("Testing forward with batch=70000, causal=True, fp16...")
    test_flash_attn_large_batch_fwd(causal=True, dtype=torch.float16)
    print("PASSED")

    print("Testing backward with batch=70000, causal=False, fp16...")
    test_flash_attn_large_batch_bwd(causal=False, dtype=torch.float16)
    print("PASSED")

    print("Testing backward with batch=70000, causal=True, fp16...")
    test_flash_attn_large_batch_bwd(causal=True, dtype=torch.float16)
    print("PASSED")

    print("Testing boundary batch=65536...")
    test_flash_attn_large_batch_boundary(dtype=torch.float16)
    print("PASSED")

    print("\nAll large batch tests passed!")
