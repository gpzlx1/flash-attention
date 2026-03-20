import time
import pytest
import torch
from hopper.flash_attn_interface import flash_attn_varlen_func, flash_chunk_attn_varlen_func
from hopper.padding import unpad_input


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, slen, num_key_value_heads, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states

    hidden_states = hidden_states[:, :, :, None, :].expand(batch, slen, num_key_value_heads, n_rep, head_dim)
    return hidden_states.reshape(batch, slen, num_key_value_heads * n_rep, head_dim)


def chunk_attn_native(q, k, v, chunk_size, valid_mask):
    dtype = q.dtype
    bsz, max_seqlen, q_head, head_dim = q.shape
    kv_head = k.shape[2]
    assert q_head % kv_head == 0
    n_repeats = q_head // kv_head
    k = _repeat_kv(k, n_repeats)
    v = _repeat_kv(v, n_repeats)
    q_range = torch.arange(max_seqlen).cuda()
    k_range = torch.arange(max_seqlen).cuda()
    
    # Handle per-batch chunk_size
    if isinstance(chunk_size, int):
        chunk_size_per_batch = torch.full((bsz,), chunk_size, device=q.device, dtype=torch.int64)
    else:
        chunk_size_per_batch = chunk_size.to(device=q.device, dtype=torch.int64)
        assert len(chunk_size_per_batch) == bsz, f"chunk_size length {len(chunk_size_per_batch)} must match batch size {bsz}"
    
    # Create chunk mask for each batch: (bsz, max_seqlen, max_seqlen)
    # For each batch b, chunk_size = chunk_size_per_batch[b]
    # chunk_mask[b, i, j] = True if (i // chunk_size + 1) * chunk_size > j
    q_range_expanded = q_range.unsqueeze(0).unsqueeze(2)  # (1, max_seqlen, 1)
    k_range_expanded = k_range.unsqueeze(0).unsqueeze(1)  # (1, 1, max_seqlen)
    chunk_size_expanded = chunk_size_per_batch.view(bsz, 1, 1)  # (bsz, 1, 1)
    
    chunk_mask = (q_range_expanded // chunk_size_expanded + 1) * chunk_size_expanded > k_range_expanded
    
    scale = head_dim ** (-0.5)
    qk = q.transpose(1, 2) @ k.permute(0, 2, 3, 1)
    qk = qk.float() * scale
    mask = chunk_mask.unsqueeze(1) & valid_mask.view(bsz, 1, 1, max_seqlen)
    qk.masked_fill_(~mask, float("-inf"))
    score = torch.softmax(qk, dim=-1)
    out_base = score.to(dtype) @ v.transpose(1, 2)
    out_base = out_base.transpose(1, 2)
    return out_base


@pytest.mark.parametrize("bsz", [1, 4, 7])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("chunk_size", [8, 40, 60, 128, 300, 500])
@pytest.mark.parametrize("max_seqlen", [41, 1024, 8192])
def test_chunk_attn(bsz, head_dim, chunk_size, max_seqlen):
    torch.cuda.empty_cache()
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    lengths = torch.arange(max_seqlen).expand(bsz, -1)
    batch_max_lens = torch.randint(8, max_seqlen, [bsz])
    valid_mask = (lengths < batch_max_lens.unsqueeze(1)).cuda()
    # bsz = 1
    # cu_seqlens = torch.tensor([0, max_seqlen], device="cuda", dtype=torch.int32)
    # valid_mask = torch.ones(bsz, max_seqlen, dtype=torch.bool, device="cuda")
    chunk_size_tensor = torch.tensor([chunk_size] * bsz, device="cuda", dtype=torch.int32)
    num_q_head = 8
    num_kv_head = 2
    dtype = torch.float16

    q = torch.randn(bsz, max_seqlen, num_q_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    # native
    out_base = chunk_attn_native(q, k, v, chunk_size, valid_mask)
    out_base_rmpad = unpad_input(out_base, valid_mask)[0]

    q_fa4 = q.detach().clone().requires_grad_(True)
    k_fa4 = k.detach().clone().requires_grad_(True)
    v_fa4 = v.detach().clone().requires_grad_(True)
    q_rmpad, _, cu_seqlens, max_seqlen_rmpad = unpad_input(q_fa4, valid_mask)[:4]
    k_rmpad = unpad_input(k_fa4, valid_mask)[0]
    v_rmpad = unpad_input(v_fa4, valid_mask)[0]

    # chunk-attention
    out_chunk = flash_chunk_attn_varlen_func(
        q_rmpad,
        k_rmpad,
        v_rmpad,
        chunk_size_tensor,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen_rmpad,
        max_seqlen_k=max_seqlen_rmpad,
        causal=True,
    )[0]
    torch.testing.assert_close(out_base_rmpad, out_chunk, atol=2e-3, rtol=2e-3)

    grad = torch.randn_like(out_base_rmpad)
    out_base_rmpad.backward(grad)
    out_chunk.backward(grad)

    torch.testing.assert_close(q.grad, q_fa4.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(k.grad, k_fa4.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(v.grad, v_fa4.grad, atol=3e-3, rtol=3e-3)


test_chunk_attn(bsz=1, head_dim=64, chunk_size=3, max_seqlen=256)


@pytest.mark.parametrize("bsz", [1, 4, 7])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("max_seqlen", [41, 1024, 8192])
def test_chunk_attn_per_batch_chunk_size(bsz, head_dim, max_seqlen):
    """Test chunk attention with per-batch chunk sizes."""
    torch.cuda.empty_cache()
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    lengths = torch.arange(max_seqlen).expand(bsz, -1)
    batch_max_lens = torch.randint(8, max_seqlen, [bsz])
    valid_mask = (lengths < batch_max_lens.unsqueeze(1)).cuda()
    
    # Generate different chunk sizes for each batch
    chunk_sizes = torch.randint(1, 200, [bsz]).tolist()
    chunk_size_tensor = torch.tensor(chunk_sizes, device="cuda", dtype=torch.int32)
    # chunk_size_tensor = torch.exp2(chunk_size_tensor).to(torch.int32)

    num_q_head = 8
    num_kv_head = 2
    dtype = torch.float16

    q = torch.randn(bsz, max_seqlen, num_q_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    # native with per-batch chunk_size
    out_base = chunk_attn_native(q, k, v, chunk_size_tensor, valid_mask)
    out_base_rmpad = unpad_input(out_base, valid_mask)[0]

    q_fa4 = q.detach().clone().requires_grad_(True)
    k_fa4 = k.detach().clone().requires_grad_(True)
    v_fa4 = v.detach().clone().requires_grad_(True)
    q_rmpad, _, cu_seqlens, max_seqlen_rmpad = unpad_input(q_fa4, valid_mask)[:4]
    k_rmpad = unpad_input(k_fa4, valid_mask)[0]
    v_rmpad = unpad_input(v_fa4, valid_mask)[0]

    # chunk-attention with per-batch chunk_size
    out_chunk = flash_chunk_attn_varlen_func(
        q_rmpad,
        k_rmpad,
        v_rmpad,
        chunk_size_tensor,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen_rmpad,
        max_seqlen_k=max_seqlen_rmpad,
        causal=True,
    )[0]
    torch.testing.assert_close(out_base_rmpad, out_chunk, atol=2e-3, rtol=2e-3)

    grad = torch.randn_like(out_base_rmpad)
    out_base_rmpad.backward(grad)
    out_chunk.backward(grad)

    torch.testing.assert_close(q.grad, q_fa4.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(k.grad, k_fa4.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(v.grad, v_fa4.grad, atol=3e-3, rtol=3e-3)


test_chunk_attn_per_batch_chunk_size(bsz=1, head_dim=64, max_seqlen=256)


@pytest.mark.parametrize("n_head", [32])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("chunk_size", [32])
def test_chunk_attn_perf(n_head, head_dim, chunk_size):
    torch.cuda.empty_cache()
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    seqlens = 8192
    dtype = torch.bfloat16
    causal = True
    cu_seqlens = torch.tensor([0, seqlens], dtype=torch.int32, device='cuda')

    q = torch.randn(seqlens, n_head, head_dim, dtype=dtype, device='cuda')
    k = torch.randn(seqlens, n_head, head_dim, dtype=dtype, device='cuda')
    v = torch.randn(seqlens, n_head, head_dim, dtype=dtype, device='cuda')

    warmup = 100
    repeat = 1000
    scale = 0.5 if causal else 1
    tflops = 2 * 2 * scale * seqlens * seqlens * n_head * head_dim / 1e12

    for _ in range(warmup):
        flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen_q=seqlens, max_seqlen_k=seqlens, causal=causal)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeat):
        flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen_q=seqlens, max_seqlen_k=seqlens, causal=causal)
    torch.cuda.synchronize()
    t = (time.time() - start) / repeat
    print(f'flash_attn_varlen_func time: {t*1000:.4f} ms, TFLOPS: {tflops / t:.4f}')

    chunk_size_tensor = torch.tensor([chunk_size], dtype=torch.int32, device='cuda')
    tflops_chunk = 2 * 2 * 0.5 * n_head * head_dim * (seqlens * seqlens + chunk_size * seqlens) / 1e12
    for _ in range(warmup):
        flash_chunk_attn_varlen_func(q, k, v, chunk_size_tensor, cu_seqlens, cu_seqlens, max_seqlen_q=seqlens, max_seqlen_k=seqlens, causal=True)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeat):
        flash_chunk_attn_varlen_func(q, k, v, chunk_size_tensor, cu_seqlens, cu_seqlens, max_seqlen_q=seqlens, max_seqlen_k=seqlens, causal=True)
    torch.cuda.synchronize()
    t = (time.time() - start) / repeat
    print(f'flash_chunk_attn_varlen_func time: {t*1000:.4f} ms, TFLOPS: {tflops_chunk / t:.4f}')


test_chunk_attn_perf(n_head=32, head_dim=128, chunk_size=8)