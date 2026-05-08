import time
import pytest
import torch
from flash_attn.cute.interface import flash_attn_varlen_func, flash_chunk_attn_varlen_func
from flash_attn.bert_padding import unpad_input

COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
SM90_OR_SM100_OR_SM110 = COMPUTE_CAPABILITY in (9, 10, 11)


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

test_chunk_attn(bsz=2, head_dim=64, chunk_size=16, max_seqlen=128)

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


def chunk_attn_native_diff_seqlen(q, k, v, cu_seqlens_q, cu_seqlens_k, chunk_size_tensor):
    dtype = q.dtype
    head_dim = q.shape[-1]
    num_q_head = q.shape[1]
    num_kv_head = k.shape[1]
    n_rep = num_q_head // num_kv_head
    bsz = len(cu_seqlens_q) - 1
    outputs = []
    for b in range(bsz):
        sq = (cu_seqlens_q[b + 1] - cu_seqlens_q[b]).item()
        sk = (cu_seqlens_k[b + 1] - cu_seqlens_k[b]).item()
        kq_diff = sk - sq
        cs = chunk_size_tensor[b].item()

        q_b = q[cu_seqlens_q[b]:cu_seqlens_q[b + 1]]
        k_b = k[cu_seqlens_k[b]:cu_seqlens_k[b + 1]]
        v_b = v[cu_seqlens_k[b]:cu_seqlens_k[b + 1]]

        k_b = torch.repeat_interleave(k_b, n_rep, dim=1)
        v_b = torch.repeat_interleave(v_b, n_rep, dim=1)

        scale = head_dim ** (-0.5)
        qk = torch.bmm(
            q_b.permute(1, 0, 2),
            k_b.permute(1, 2, 0),
        ).float() * scale

        q_range = torch.arange(sq, device=q.device).unsqueeze(1)
        k_range = torch.arange(sk, device=q.device).unsqueeze(0)
        chunk_mask = ((q_range + kq_diff) // cs + 1) * cs > k_range

        qk.masked_fill_(~chunk_mask.unsqueeze(0), float("-inf"))
        score = torch.softmax(qk, dim=-1).to(dtype)
        out_b = torch.bmm(score, v_b.permute(1, 0, 2)).permute(1, 0, 2)
        outputs.append(out_b)

    return torch.cat(outputs, dim=0)


@pytest.mark.parametrize("bsz", [1, 3])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("chunk_size", [3, 8, 49, 64, 128])
def test_chunk_attn_diff_seqlen(bsz, head_dim, chunk_size):
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    num_q_head = 8
    num_kv_head = 2
    dtype = torch.float16

    torch.manual_seed(42 + bsz)
    seqlens_q = torch.randint(16, 256, (bsz,)).tolist()
    seqlens_k = [sq + torch.randint(1, 64, (1,)).item() for sq in seqlens_q]

    cu_seqlens_q_list = [0]
    cu_seqlens_k_list = [0]
    for sq in seqlens_q:
        cu_seqlens_q_list.append(cu_seqlens_q_list[-1] + sq)
    for sk in seqlens_k:
        cu_seqlens_k_list.append(cu_seqlens_k_list[-1] + sk)

    cu_seqlens_q = torch.tensor(cu_seqlens_q_list, device="cuda", dtype=torch.int32)
    cu_seqlens_k = torch.tensor(cu_seqlens_k_list, device="cuda", dtype=torch.int32)

    total_q = sum(seqlens_q)
    total_k = sum(seqlens_k)
    max_seqlen_q = max(seqlens_q)
    max_seqlen_k = max(seqlens_k)

    chunk_size_tensor = torch.tensor([chunk_size] * bsz, device="cuda", dtype=torch.int32)

    q = torch.randn(total_q, num_q_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(total_k, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(total_k, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    out_ref = chunk_attn_native_diff_seqlen(q, k, v, cu_seqlens_q, cu_seqlens_k, chunk_size_tensor)

    q_fa = q.detach().clone().requires_grad_(True)
    k_fa = k.detach().clone().requires_grad_(True)
    v_fa = v.detach().clone().requires_grad_(True)

    out_chunk = flash_chunk_attn_varlen_func(
        q_fa, k_fa, v_fa,
        chunk_size_tensor,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=True,
    )[0]

    print(f"bsz={bsz}, head_dim={head_dim}, chunk_size={chunk_size}")
    for b in range(bsz):
        print(f"  batch {b}: seqlen_q={seqlens_q[b]}, seqlen_k={seqlens_k[b]}, kq_diff={seqlens_k[b] - seqlens_q[b]}")
    torch.testing.assert_close(out_ref, out_chunk, atol=2e-3, rtol=2e-3)

    grad = torch.randn_like(out_chunk)
    out_ref.backward(grad)
    out_chunk.backward(grad)

    torch.testing.assert_close(q.grad, q_fa.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(k.grad, k_fa.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(v.grad, v_fa.grad, atol=3e-3, rtol=3e-3)

test_chunk_attn_diff_seqlen(bsz=2, head_dim=64, chunk_size=4)

@pytest.mark.skip(reason="performance benchmark is skipped in pytest runs")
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
        flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            causal=causal,
        )

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeat):
        flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            causal=causal,
        )
    torch.cuda.synchronize()
    t = (time.time() - start) / repeat
    print(f'flash_attn_varlen_func time: {t*1000:.4f} ms, TFLOPS: {tflops / t:.4f}')

    chunk_size_tensor = torch.tensor([chunk_size], dtype=torch.int32, device='cuda')
    tflops_chunk = 2 * 2 * 0.5 * n_head * head_dim * (seqlens * seqlens + chunk_size * seqlens) / 1e12
    for _ in range(warmup):
        flash_chunk_attn_varlen_func(q, k, v, chunk_size_tensor, cu_seqlens, cu_seqlens, causal=True)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeat):
        flash_chunk_attn_varlen_func(q, k, v, chunk_size_tensor, cu_seqlens, cu_seqlens, causal=True)
    torch.cuda.synchronize()
    t = (time.time() - start) / repeat
    print(f'flash_chunk_attn_varlen_func time: {t*1000:.4f} ms, TFLOPS: {tflops_chunk / t:.4f}')

    bwd_warmup = max(1, warmup // 10)
    bwd_repeat = max(1, repeat // 10)
    tflops_chunk_bwd = 2.5 * tflops_chunk

    def benchmark_chunk_backward(deterministic: bool):
        q_bwd = q.detach().clone().requires_grad_(True)
        k_bwd = k.detach().clone().requires_grad_(True)
        v_bwd = v.detach().clone().requires_grad_(True)
        out = flash_chunk_attn_varlen_func(
            q_bwd,
            k_bwd,
            v_bwd,
            chunk_size_tensor,
            cu_seqlens,
            cu_seqlens,
            causal=True,
            deterministic=deterministic,
        )[0]
        grad = torch.ones_like(out)

        def backward_once():
            q_bwd.grad = None
            k_bwd.grad = None
            v_bwd.grad = None
            out.backward(grad, retain_graph=True)

        for _ in range(bwd_warmup):
            backward_once()
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(bwd_repeat):
            backward_once()
        torch.cuda.synchronize()
        t_bwd = (time.time() - start) / bwd_repeat
        print(
            f'flash_chunk_attn_varlen_func bwd deterministic={deterministic} '
            f'time: {t_bwd*1000:.4f} ms, TFLOPS: {tflops_chunk_bwd / t_bwd:.4f}'
        )

    benchmark_chunk_backward(deterministic=False)
    if SM90_OR_SM100_OR_SM110:
        benchmark_chunk_backward(deterministic=True)


# ---------------------------------------------------------------------------
# Deterministic backward tests (SM90/SM100/SM110 only)
#
# These exercise the chunk-attention + causal + deterministic path in the
# CuTe bwd kernel. In that path, the initial semaphore value is
# `lock_value = n_block_max_for_m_block - 1 - n_block`, where
# `n_block_max_for_m_block` must be bumped up to the next chunk boundary
# (mirroring the fwd `get_n_block_min_max` logic). Without that bump,
# `lock_value` can become negative for m_blocks near the tail of a chunk and
# `wait_eq` would hang.
#
# We run correctness (vs. native) and bit-exact reproducibility checks to
# catch regressions in this path.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SM90_OR_SM100_OR_SM110,
    reason="bwd deterministic only supported for sm90/sm100/sm110 for now",
)
@pytest.mark.parametrize("bsz", [1, 4])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("chunk_size", [8, 40, 60, 128, 300])
@pytest.mark.parametrize("max_seqlen", [41, 1024, 4096])
def test_chunk_attn_deterministic(bsz, head_dim, chunk_size, max_seqlen):
    """Correctness of chunk attention bwd with deterministic=True."""
    torch.cuda.empty_cache()
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    lengths = torch.arange(max_seqlen).expand(bsz, -1)
    batch_max_lens = torch.randint(8, max_seqlen, [bsz])
    valid_mask = (lengths < batch_max_lens.unsqueeze(1)).cuda()
    chunk_size_tensor = torch.tensor([chunk_size] * bsz, device="cuda", dtype=torch.int32)
    num_q_head = 8
    num_kv_head = 2
    dtype = torch.float16

    q = torch.randn(bsz, max_seqlen, num_q_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    out_base = chunk_attn_native(q, k, v, chunk_size, valid_mask)
    out_base_rmpad = unpad_input(out_base, valid_mask)[0]

    q_fa4 = q.detach().clone().requires_grad_(True)
    k_fa4 = k.detach().clone().requires_grad_(True)
    v_fa4 = v.detach().clone().requires_grad_(True)
    q_rmpad, _, cu_seqlens, max_seqlen_rmpad = unpad_input(q_fa4, valid_mask)[:4]
    k_rmpad = unpad_input(k_fa4, valid_mask)[0]
    v_rmpad = unpad_input(v_fa4, valid_mask)[0]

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
        deterministic=True,
    )[0]
    torch.testing.assert_close(out_base_rmpad, out_chunk, atol=2e-3, rtol=2e-3)

    grad = torch.randn_like(out_base_rmpad)
    out_base_rmpad.backward(grad)
    out_chunk.backward(grad)

    torch.testing.assert_close(q.grad, q_fa4.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(k.grad, k_fa4.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(v.grad, v_fa4.grad, atol=3e-3, rtol=3e-3)

    # Re-run the kernel on the same inputs and grad; under deterministic=True
    # the fwd output and dq/dk/dv must be bit-identical across runs.
    q_fa4_2 = q.detach().clone().requires_grad_(True)
    k_fa4_2 = k.detach().clone().requires_grad_(True)
    v_fa4_2 = v.detach().clone().requires_grad_(True)
    q_rmpad_2 = unpad_input(q_fa4_2, valid_mask)[0]
    k_rmpad_2 = unpad_input(k_fa4_2, valid_mask)[0]
    v_rmpad_2 = unpad_input(v_fa4_2, valid_mask)[0]
    out_chunk_2 = flash_chunk_attn_varlen_func(
        q_rmpad_2,
        k_rmpad_2,
        v_rmpad_2,
        chunk_size_tensor,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen_rmpad,
        max_seqlen_k=max_seqlen_rmpad,
        causal=True,
        deterministic=True,
    )[0]
    assert torch.equal(out_chunk, out_chunk_2), "fwd output not bit-identical on re-run"
    out_chunk_2.backward(grad)
    assert torch.equal(q_fa4.grad, q_fa4_2.grad), "dq not bit-identical under deterministic=True"
    assert torch.equal(k_fa4.grad, k_fa4_2.grad), "dk not bit-identical under deterministic=True"
    assert torch.equal(v_fa4.grad, v_fa4_2.grad), "dv not bit-identical under deterministic=True"


@pytest.mark.skipif(
    not SM90_OR_SM100_OR_SM110,
    reason="bwd deterministic only supported for sm90/sm100/sm110 for now",
)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("chunk_size", [8, 60, 128])
@pytest.mark.parametrize("max_seqlen", [1024, 4096])
def test_chunk_attn_deterministic_reproducibility(head_dim, chunk_size, max_seqlen):
    """Repeated runs with deterministic=True must produce bit-identical gradients."""
    torch.cuda.empty_cache()
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    bsz = 2
    lengths = torch.arange(max_seqlen).expand(bsz, -1)
    batch_max_lens = torch.randint(8, max_seqlen, [bsz])
    valid_mask = (lengths < batch_max_lens.unsqueeze(1)).cuda()
    chunk_size_tensor = torch.tensor([chunk_size] * bsz, device="cuda", dtype=torch.int32)
    num_q_head = 8
    num_kv_head = 2
    dtype = torch.float16

    q = torch.randn(bsz, max_seqlen, num_q_head, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(bsz, max_seqlen, num_kv_head, head_dim, device="cuda", dtype=dtype)

    q_rmpad, _, cu_seqlens, max_seqlen_rmpad = unpad_input(q, valid_mask)[:4]
    k_rmpad = unpad_input(k, valid_mask)[0]
    v_rmpad = unpad_input(v, valid_mask)[0]

    def run_once():
        qr = q_rmpad.detach().clone().requires_grad_(True)
        kr = k_rmpad.detach().clone().requires_grad_(True)
        vr = v_rmpad.detach().clone().requires_grad_(True)
        out = flash_chunk_attn_varlen_func(
            qr, kr, vr, chunk_size_tensor,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen_rmpad,
            max_seqlen_k=max_seqlen_rmpad,
            causal=True,
            deterministic=True,
        )[0]
        # Fixed grad so only kernel nondeterminism can perturb results.
        grad = torch.ones_like(out)
        out.backward(grad)
        return out.detach(), qr.grad.detach(), kr.grad.detach(), vr.grad.detach()

    # Warmup to rule out first-run init effects, then compare subsequent runs.
    run_once()
    out_ref, dq_ref, dk_ref, dv_ref = run_once()
    for _ in range(3):
        out_i, dq_i, dk_i, dv_i = run_once()
        # fwd is expected bit-exact regardless of determinism
        assert torch.equal(out_ref, out_i), "fwd output not bit-identical across runs"
        # bwd under deterministic=True must be bit-identical
        assert torch.equal(dq_ref, dq_i), "dq not bit-identical under deterministic=True"
        assert torch.equal(dk_ref, dk_i), "dk not bit-identical under deterministic=True"
        assert torch.equal(dv_ref, dv_i), "dv not bit-identical under deterministic=True"


@pytest.mark.skipif(
    not SM90_OR_SM100_OR_SM110,
    reason="bwd deterministic only supported for sm90/sm100/sm110 for now",
)
@pytest.mark.parametrize("bsz", [1, 3])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("chunk_size", [3, 8, 49, 64, 128])
def test_chunk_attn_diff_seqlen_deterministic(bsz, head_dim, chunk_size):
    """Chunk attention bwd with deterministic=True and kq_diff != 0.

    Exercises the chunk + causal + deterministic path with seqlen_q != seqlen_k
    and kq_diff % chunk_size != 0, plus a bitwise re-run stability check.
    """
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    num_q_head = 8
    num_kv_head = 2
    dtype = torch.float16

    torch.manual_seed(42 + bsz)
    seqlens_q = torch.randint(16, 256, (bsz,)).tolist()
    seqlens_k = [sq + torch.randint(1, 64, (1,)).item() for sq in seqlens_q]

    cu_seqlens_q_list = [0]
    cu_seqlens_k_list = [0]
    for sq in seqlens_q:
        cu_seqlens_q_list.append(cu_seqlens_q_list[-1] + sq)
    for sk in seqlens_k:
        cu_seqlens_k_list.append(cu_seqlens_k_list[-1] + sk)

    cu_seqlens_q = torch.tensor(cu_seqlens_q_list, device="cuda", dtype=torch.int32)
    cu_seqlens_k = torch.tensor(cu_seqlens_k_list, device="cuda", dtype=torch.int32)

    total_q = sum(seqlens_q)
    total_k = sum(seqlens_k)
    max_seqlen_q = max(seqlens_q)
    max_seqlen_k = max(seqlens_k)

    chunk_size_tensor = torch.tensor([chunk_size] * bsz, device="cuda", dtype=torch.int32)

    q = torch.randn(total_q, num_q_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(total_k, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(total_k, num_kv_head, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    out_ref = chunk_attn_native_diff_seqlen(q, k, v, cu_seqlens_q, cu_seqlens_k, chunk_size_tensor)

    q_fa = q.detach().clone().requires_grad_(True)
    k_fa = k.detach().clone().requires_grad_(True)
    v_fa = v.detach().clone().requires_grad_(True)

    out_chunk = flash_chunk_attn_varlen_func(
        q_fa, k_fa, v_fa,
        chunk_size_tensor,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=True,
        deterministic=True,
    )[0]
    torch.testing.assert_close(out_ref, out_chunk, atol=2e-3, rtol=2e-3)

    grad = torch.randn_like(out_chunk)
    out_ref.backward(grad)
    out_chunk.backward(grad)

    torch.testing.assert_close(q.grad, q_fa.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(k.grad, k_fa.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(v.grad, v_fa.grad, atol=3e-3, rtol=3e-3)

    # Bitwise re-run check: same inputs + grad -> identical outputs/gradients.
    q_fa2 = q.detach().clone().requires_grad_(True)
    k_fa2 = k.detach().clone().requires_grad_(True)
    v_fa2 = v.detach().clone().requires_grad_(True)
    out_chunk_2 = flash_chunk_attn_varlen_func(
        q_fa2, k_fa2, v_fa2,
        chunk_size_tensor,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=True,
        deterministic=True,
    )[0]
    assert torch.equal(out_chunk, out_chunk_2), "fwd output not bit-identical on re-run"
    out_chunk_2.backward(grad)
    assert torch.equal(q_fa.grad, q_fa2.grad), "dq not bit-identical under deterministic=True"
    assert torch.equal(k_fa.grad, k_fa2.grad), "dk not bit-identical under deterministic=True"
    assert torch.equal(v_fa.grad, v_fa2.grad), "dv not bit-identical under deterministic=True"


if SM90_OR_SM100_OR_SM110:
    # Smoke call (matches the pattern of the existing module-level invocations
    # above). Exercises the specific configuration where the `edca2ec` fix's
    # chunk-boundary bump for `n_block_max_for_m_block` is required.
    test_chunk_attn_deterministic(bsz=2, head_dim=64, chunk_size=60, max_seqlen=256)


if __name__ == "__main__":
    test_chunk_attn_perf(n_head=32, head_dim=128, chunk_size=8)