"""Tests and benchmarks for chunk bidirectional attention.

Causal attention + bidirectional within specified chunks.
Tests both torch reference and FA4 kernel (flash_chunk_bidir_attn_varlen_func).
"""

import random

import pytest
import torch


# ── Torch reference implementation ──────────────────────────────────────────


def build_chunk_causal_mask(seqlen_q, seqlen_k, start_pos, chunk_size, device):
    """Build (seqlen_q, seqlen_k) bool mask: causal + bidirectional in each chunk."""
    row = torch.arange(seqlen_q, device=device)
    col = torch.arange(seqlen_k, device=device)
    offset = seqlen_k - seqlen_q
    mask = col.unsqueeze(0) <= (row.unsqueeze(1) + offset)

    starts = start_pos.tolist()
    sizes = chunk_size.tolist() if isinstance(chunk_size, torch.Tensor) else [chunk_size] * len(starts)
    for sp, cs in zip(starts, sizes):
        end = min(sp + cs, seqlen_k)
        sp_q = max(sp - offset, 0)
        end_q = min(sp + cs - offset, seqlen_q)
        if sp_q < end_q and sp < end:
            mask[sp_q:end_q, sp:end] = True
    return mask


def chunk_causal_ref_varlen(q, k, v, cu_q, cu_k, start_pos, chunk_sizes):
    """Torch reference: varlen causal + bidirectional chunks. Supports sq != sk."""
    dtype = q.dtype
    B = len(cu_q) - 1
    qh, D = q.shape[1], q.shape[2]
    kvh = k.shape[1]
    outs = []
    for b in range(B):
        sq = (cu_q[b + 1] - cu_q[b]).item()
        sk = (cu_k[b + 1] - cu_k[b]).item()
        kq = sk - sq
        qb = q[cu_q[b]:cu_q[b + 1]].float()
        kb = k[cu_k[b]:cu_k[b + 1]].float()
        vb = v[cu_k[b]:cu_k[b + 1]].float()
        if qh != kvh:
            kb = kb.repeat_interleave(qh // kvh, dim=1)
            vb = vb.repeat_interleave(qh // kvh, dim=1)
        qk = torch.einsum("qhd,khd->hqk", qb, kb) * (D ** -0.5)
        q_r = torch.arange(sq, device=q.device)
        k_r = torch.arange(sk, device=q.device)
        mask = k_r.unsqueeze(0) <= (q_r.unsqueeze(1) + kq)
        for i in range(start_pos.shape[1]):
            sp = start_pos[b, i].item()
            cs = chunk_sizes[b, i].item()
            if sp < 0 or cs <= 0:
                continue
            end = min(sp + cs, sk)
            sp_q = max(sp - kq, 0)
            end_q = min(end - kq, sq)
            if sp_q < end_q and sp < end:
                mask[sp_q:end_q, sp:end] = True
        qk.masked_fill_(~mask.unsqueeze(0), float("-inf"))
        o = torch.einsum("hqk,khd->qhd", torch.softmax(qk, dim=-1), vb).to(dtype)
        outs.append(o)
    return torch.cat(outs)


# ── Tests: torch reference (CPU) ────────────────────────────────────────────


def test_build_mask_pure_causal():
    mask = build_chunk_causal_mask(
        8, 8, torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long), "cpu"
    )
    assert torch.equal(mask, torch.tril(torch.ones(8, 8, dtype=torch.bool)))


def test_build_mask_single_chunk():
    mask = build_chunk_causal_mask(8, 8, torch.tensor([2]), torch.tensor([3]), "cpu")
    assert mask[2, 4] and mask[3, 4]
    assert not mask[1, 2] and not mask[5, 6]


def test_build_mask_two_chunks_different_sizes():
    mask = build_chunk_causal_mask(16, 16, torch.tensor([2, 10]), torch.tensor([2, 5]), "cpu")
    assert mask[2, 3] and not mask[2, 4]
    assert mask[10, 14] and not mask[10, 15]


def test_build_mask_chunk_at_end():
    mask = build_chunk_causal_mask(8, 8, torch.tensor([6]), torch.tensor([4]), "cpu")
    assert mask[6, 7] and mask[7, 6]


def test_build_mask_diff_seqlen():
    """seqlen_q < seqlen_k: cross-attention-like scenario."""
    mask = build_chunk_causal_mask(4, 8, torch.tensor([2]), torch.tensor([4]), "cpu")
    assert mask[0, 4]
    assert mask[0, 5]
    assert not mask[0, 6]
    assert mask[0, 2]
    assert mask[1, 5]
    assert mask[2, 5]
    assert mask[2, 6]
    assert not mask[2, 7]
    assert mask[3, 7]


MASK_CORNER_CASES = [
    ("tiny_no_chunk", 1, 1, [], []),
    ("tiny_full", 1, 1, [0], [1]),
    ("two_tokens_first", 2, 2, [0], [1]),
    ("two_tokens_last", 2, 2, [1], [1]),
    ("single_at_zero", 8, 8, [0], [1]),
    ("single_at_end", 8, 8, [7], [1]),
    ("full_seq", 8, 8, [0], [8]),
    ("oversized_at_end", 8, 8, [6], [8]),
    ("adjacent", 16, 16, [2, 6], [4, 3]),
    ("gapped", 16, 16, [1, 10], [3, 5]),
    ("many_singletons", 16, 16, [0, 3, 7, 15], [1, 1, 1, 1]),
    ("large_middle", 64, 64, [8], [48]),
    ("large_near_full", 64, 64, [1], [62]),
    ("non_power_two", 37, 37, [5, 19], [7, 11]),
    ("block_minus_one", 127, 127, [0, 63], [32, 64]),
    ("block_boundary", 128, 128, [0, 64], [64, 64]),
    ("block_plus_one", 129, 129, [1, 65], [63, 64]),
    ("diff_basic", 4, 8, [2], [4]),
    ("diff_chunk_before_q_window", 4, 8, [0], [2]),
    ("diff_chunk_after_q_window", 4, 8, [6], [2]),
    ("diff_full_kv", 4, 8, [0], [8]),
    ("diff_many", 7, 13, [0, 5, 10], [3, 2, 3]),
    ("diff_non_power_two", 31, 47, [3, 17, 40], [5, 11, 7]),
    ("diff_blockish", 96, 128, [0, 32, 96], [16, 32, 32]),
    ("invalid_slot_only", 16, 16, [-1], [1]),
    ("invalid_slots_mixed", 16, 16, [-1, 4, -1], [1, 5, 1]),
    ("zero_size_ignored", 16, 16, [4, 10], [0, 3]),
    ("negative_size_ignored", 16, 16, [4, 10], [-3, 3]),
    ("oversized_from_zero", 16, 16, [0], [99]),
    ("oversized_middle", 16, 16, [5], [99]),
    ("last_two", 17, 17, [15], [2]),
    ("last_oversize", 17, 17, [15], [9]),
    ("prime_lengths", 53, 53, [7, 29], [13, 17]),
    ("diff_prime_lengths", 41, 59, [5, 23, 50], [9, 12, 20]),
    ("small_diff_all_causal", 3, 5, [], []),
    ("small_diff_tail", 3, 5, [3], [2]),
    ("q_equals_k_large_tail", 256, 256, [192], [64]),
    ("q_equals_k_large_head", 256, 256, [0], [128]),
    ("q_less_k_large_tail", 128, 256, [192], [64]),
    ("q_less_k_large_middle", 128, 256, [96], [96]),
]


@pytest.mark.parametrize(
    "name,seqlen_q,seqlen_k,starts,sizes",
    MASK_CORNER_CASES,
    ids=[case[0] for case in MASK_CORNER_CASES],
)
def test_build_mask_corner_cases(name, seqlen_q, seqlen_k, starts, sizes):
    del name
    start_pos = torch.tensor(starts, dtype=torch.long)
    chunk_size = torch.tensor(sizes, dtype=torch.long)
    mask = build_chunk_causal_mask(seqlen_q, seqlen_k, start_pos, chunk_size, "cpu")

    row = torch.arange(seqlen_q)
    col = torch.arange(seqlen_k)
    offset = seqlen_k - seqlen_q
    expected = col.unsqueeze(0) <= (row.unsqueeze(1) + offset)
    for sp, cs in zip(starts, sizes):
        if sp < 0 or cs <= 0:
            continue
        end = min(sp + cs, seqlen_k)
        sp_q = max(sp - offset, 0)
        end_q = min(end - offset, seqlen_q)
        if sp_q < end_q and sp < end:
            expected[sp_q:end_q, sp:end] = True
    assert torch.equal(mask, expected)


# ── Tests: FA4 kernel (GPU) ─────────────────────────────────────────────────


try:
    from flash_attn.cute.bi_attn_utils import precompute_bi_attn_boundaries
    from flash_attn.cute.interface import flash_chunk_bidir_attn_varlen_func

    HAS_FA4 = True
except ImportError:
    HAS_FA4 = False

NEED_GPU = pytest.mark.skipif(
    not HAS_FA4 or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Requires FA4 + SM90+ GPU",
)


PRECOMPUTE_CORNER_CASES = [
    ("single_seq_no_chunk", [0, 8], [[-1]], [[1]]),
    ("single_seq_full", [0, 8], [[0]], [[8]]),
    ("single_seq_tail_oversize", [0, 8], [[6]], [[9]]),
    ("single_seq_adjacent", [0, 16], [[0, 4, 8]], [[4, 4, 8]]),
    ("single_seq_gapped", [0, 16], [[1, 10, -1]], [[3, 5, 1]]),
    ("multi_seq_mixed", [0, 8, 20], [[0, -1], [3, 8]], [[8, 1], [4, 4]]),
    ("multi_seq_all_causal", [0, 5, 11, 17], [[-1], [-1], [-1]], [[1], [1], [1]]),
    ("multi_seq_zero_size", [0, 7, 13], [[2, 5], [0, 3]], [[0, 2], [3, 0]]),
    ("prime_lengths", [0, 17, 36], [[3, 11], [0, 13]], [[5, 4], [7, 20]]),
    ("large_single", [0, 256], [[0, 64, 192]], [[32, 64, 64]]),
    ("large_mixed", [0, 128, 384], [[0, 96], [32, 200]], [[64, 32], [128, 48]]),
    ("starts_at_last", [0, 9, 18], [[8], [8]], [[4], [1]]),
    ("invalid_slots", [0, 10], [[-1, 2, -1]], [[1, 4, 1]]),
    ("block_boundary", [0, 128, 256], [[0, 64], [32, 96]], [[64, 64], [32, 32]]),
    ("non_power_two", [0, 37, 84], [[5, 19], [3, 29]], [[7, 11], [13, 17]]),
]

PRECOMPUTE_FLAG_CASES = [
    (
        "all_causal_equal",
        [0, 256, 512],
        [0, 256, 512],
        [[-1, -1], [-1, -1]],
        [[1, 1], [1, 1]],
        None,
        None,
    ),
    (
        "block_boundary_equal",
        [0, 256],
        [0, 256],
        [[0, 1, 127, 128, 255]],
        [[1, 2, 3, 64, 1]],
        None,
        None,
    ),
    (
        "mixed_batch_diff_qk",
        [0, 256, 640],
        [0, 128, 640],
        [[0, 95, 96, 191, -1], [0, 127, 128, 255, 383]],
        [[1, 2, 97, 2, 1], [64, 3, 128, 96, 1]],
        None,
        None,
    ),
    (
        "seqused_truncates_flags",
        [0, 512, 1024],
        [0, 512, 1024],
        [[32, 260, -1], [0, 384, -1]],
        [[220, 128, 1], [256, 96, 1]],
        [300, 420],
        [280, 400],
    ),
]

FWD_FLAG_MODES = ("no_flags", "q_flags")
BWD_FLAG_MODES = ("no_flags", "q_flags", "k_flags", "qk_flags")


@pytest.mark.skipif(not HAS_FA4, reason="Requires FA4 import")
@pytest.mark.parametrize(
    "name,cu_seqlens,starts,sizes",
    PRECOMPUTE_CORNER_CASES,
    ids=[case[0] for case in PRECOMPUTE_CORNER_CASES],
)
def test_precompute_biattn_boundaries_cpu(name, cu_seqlens, starts, sizes):
    del name
    cu = torch.tensor(cu_seqlens, dtype=torch.int32)
    sp = torch.tensor(starts, dtype=torch.int32)
    cs = torch.tensor(sizes, dtype=torch.int32)
    ends, begins, _, _, _, _ = precompute_bi_attn_boundaries(cu, cu, sp, cs)

    total_k = cu[-1].item()
    expected_ends = torch.arange(total_k, dtype=torch.int32) + 1
    expected_begins = torch.arange(total_k, dtype=torch.int32)
    for b in range(len(cu_seqlens) - 1):
        offset = cu_seqlens[b]
        seqlen_k = cu_seqlens[b + 1] - offset
        for sp_b, cs_b in zip(starts[b], sizes[b]):
            if sp_b < 0 or cs_b <= 0:
                continue
            end = min(sp_b + cs_b, seqlen_k)
            if sp_b < end:
                expected_ends[offset + sp_b : offset + end] = offset + end
                expected_begins[offset + sp_b : offset + end] = offset + sp_b

    assert torch.equal(ends.cpu(), expected_ends)
    assert torch.equal(begins.cpu(), expected_begins)


def _expected_block_flags(
    ends,
    begins,
    cu_k,
    cu_q,
    k_block_size,
    q_block_size,
    num_k_blocks,
    num_q_blocks,
    seqused_k=None,
    seqused_q=None,
):
    batch = len(cu_k) - 1
    k_flags = torch.zeros((batch, num_k_blocks), dtype=torch.int32)
    q_flags = torch.zeros((batch, num_q_blocks), dtype=torch.int32)
    positions = torch.arange(cu_k[-1], dtype=torch.int32)
    for b in range(batch):
        offset_k = cu_k[b]
        seqlen_k = cu_k[b + 1] - offset_k
        used_k = min(seqlen_k, seqused_k[b]) if seqused_k is not None else seqlen_k
        if used_k > 0:
            bidir_k = begins[offset_k : offset_k + used_k] != positions[offset_k : offset_k + used_k]
            num_blocks_b = (used_k + k_block_size - 1) // k_block_size
            padded = torch.zeros(num_blocks_b * k_block_size, dtype=torch.bool)
            padded[:used_k] = bidir_k
            k_flags[b, :num_blocks_b] = padded.view(num_blocks_b, k_block_size).any(dim=1).to(torch.int32)

        seqlen_q = cu_q[b + 1] - cu_q[b]
        used_q = min(seqlen_q, seqused_q[b]) if seqused_q is not None else seqlen_q
        for q_pos in range(used_q):
            k_pos = q_pos + seqlen_k - seqlen_q
            if 0 <= k_pos < seqlen_k:
                pos = offset_k + k_pos
                if ends[pos] != pos + 1:
                    q_flags[b, q_pos // q_block_size] = 1
    return k_flags, q_flags


@NEED_GPU
@pytest.mark.parametrize(
    "name,cu_seqlens_k,cu_seqlens_q,starts,sizes,seqused_k,seqused_q",
    PRECOMPUTE_FLAG_CASES,
    ids=[case[0] for case in PRECOMPUTE_FLAG_CASES],
)
@pytest.mark.parametrize("headdim", [64, 128, 192, 256])
def test_precompute_biattn_block_flags_gpu(
    name, cu_seqlens_k, cu_seqlens_q, starts, sizes, seqused_k, seqused_q, headdim
):
    del name
    cu_k = torch.tensor(cu_seqlens_k, device="cuda", dtype=torch.int32)
    cu_q = torch.tensor(cu_seqlens_q, device="cuda", dtype=torch.int32)
    sp = torch.tensor(starts, device="cuda", dtype=torch.int32)
    cs = torch.tensor(sizes, device="cuda", dtype=torch.int32)
    sk = torch.tensor(seqused_k, device="cuda", dtype=torch.int32) if seqused_k is not None else None
    sq = torch.tensor(seqused_q, device="cuda", dtype=torch.int32) if seqused_q is not None else None

    ends, begins, k_flags, k_block_size, q_flags, q_block_size = precompute_bi_attn_boundaries(
        cu_q,
        cu_k,
        sp,
        cs,
        seqused_q=sq,
        seqused_k=sk,
        max_seqlen_q=max(cu_seqlens_q[i + 1] - cu_seqlens_q[i] for i in range(len(cu_seqlens_q) - 1)),
        max_seqlen_k=max(cu_seqlens_k[i + 1] - cu_seqlens_k[i] for i in range(len(cu_seqlens_k) - 1)),
        head_dim=headdim,
        total_k=cu_seqlens_k[-1],
    )
    expected_k, expected_q = _expected_block_flags(
        ends.cpu(),
        begins.cpu(),
        cu_seqlens_k,
        cu_seqlens_q,
        k_block_size,
        q_block_size,
        k_flags.shape[1],
        q_flags.shape[1],
        seqused_k,
        seqused_q,
    )
    assert torch.equal(k_flags.cpu(), expected_k)
    assert torch.equal(q_flags.cpu(), expected_q)


FWD_CORNER_CASES = [
    ("tiny_single", [1], [1], 4, 4, 64, [[0]], [[1]]),
    ("small_no_chunk", [17], [17], 4, 4, 64, [[-1]], [[1]]),
    ("small_tail", [17], [17], 4, 4, 64, [[15]], [[2]]),
    ("small_full", [17], [17], 4, 4, 64, [[0]], [[17]]),
    ("block_minus_one", [127], [127], 8, 8, 64, [[0, 63]], [[32, 64]]),
    ("block_boundary", [128], [128], 8, 8, 64, [[0, 64]], [[64, 64]]),
    ("block_plus_one", [129], [129], 8, 8, 64, [[1, 65]], [[63, 64]]),
    ("diff_small", [33], [65], 4, 4, 64, [[0, 48]], [[16, 17]]),
    ("diff_tail", [64], [128], 4, 4, 64, [[96]], [[32]]),
    ("diff_many", [96, 128], [128, 192], 8, 8, 64, [[0, 64], [32, 128]], [[32, 32], [64, 32]]),
    ("mixed_batch", [64, 96, 128], [64, 128, 160], 8, 8, 64, [[-1, -1], [32, -1], [0, 96]], [[1, 1], [48, 1], [64, 32]]),
    ("gqa_small", [257], [257], 8, 2, 64, [[0, 128]], [[64, 129]]),
    ("gqa_diff", [256], [384], 8, 2, 64, [[64, 256]], [[64, 96]]),
    ("hdim128", [256], [256], 8, 8, 128, [[0, 128]], [[128, 64]]),
    ("hdim128_diff", [256], [512], 8, 8, 128, [[128, 384]], [[128, 64]]),
    ("large_range", [1024], [1024], 8, 8, 128, [[64]], [[900]]),
    ("many_chunks", [1024], [1024], 8, 8, 128, [[0, 128, 384, 768]], [[64, 128, 192, 128]]),
    ("four_batch", [256, 256, 256, 256], [256, 256, 256, 256], 8, 8, 64, [[-1, -1], [0, 128], [64, -1], [192, -1]], [[1, 1], [64, 64], [96, 1], [64, 1]]),
]


BWD_CORNER_CASES = [
    ("tiny_single", [33], [33], 4, 4, 64, [[0]], [[33]], False),
    ("small_tail", [65], [65], 4, 4, 64, [[48]], [[17]], False),
    ("block_boundary", [128], [128], 8, 8, 64, [[0, 64]], [[64, 64]], False),
    ("diff_small", [64], [128], 4, 4, 64, [[32, 96]], [[32, 32]], False),
    ("mixed_batch", [64, 128], [96, 160], 8, 8, 64, [[-1, -1], [32, 96]], [[1, 1], [64, 32]], False),
    ("gqa", [256], [256], 8, 2, 64, [[0, 128]], [[64, 64]], False),
    ("det_single", [128], [128], 8, 8, 64, [[0, 64]], [[64, 64]], True),
    ("det_diff", [128], [256], 8, 8, 64, [[64, 192]], [[64, 32]], True),
    ("det_large_range", [512], [512], 8, 8, 128, [[32]], [[420]], True),
    ("det_many_chunks", [512], [512], 8, 8, 128, [[0, 128, 384]], [[64, 128, 96]], True),
]


def _precompute_for_flag_mode(
    cu_k,
    cu_q,
    sp,
    cs,
    seqlens_q,
    seqlens_k,
    headdim,
    flag_mode,
    total_k,
):
    want_q_flags = flag_mode in {"q_flags", "qk_flags"}
    want_k_flags = flag_mode in {"k_flags", "qk_flags"}
    assert flag_mode == "no_flags" or want_q_flags or want_k_flags

    precompute_kwargs = {"total_k": total_k}
    if want_q_flags or want_k_flags:
        precompute_kwargs["head_dim"] = headdim
    if want_k_flags:
        precompute_kwargs["max_seqlen_k"] = max(seqlens_k)
    if want_q_flags:
        precompute_kwargs["max_seqlen_q"] = max(seqlens_q)

    ce, cb, k_flags, k_block_size, q_flags, q_block_size = precompute_bi_attn_boundaries(
        cu_q, cu_k, sp, cs, **precompute_kwargs
    )
    flag_kwargs = {}
    if flag_mode == "q_flags":
        flag_kwargs.update(
            bi_attn_q_block_flags=q_flags,
            bi_attn_q_block_size=q_block_size,
        )
    elif flag_mode == "k_flags":
        flag_kwargs.update(
            bi_attn_k_block_flags=k_flags,
            bi_attn_k_block_size=k_block_size,
        )
    elif flag_mode == "qk_flags":
        flag_kwargs.update(
            bi_attn_k_block_flags=k_flags,
            bi_attn_k_block_size=k_block_size,
            bi_attn_q_block_flags=q_flags,
            bi_attn_q_block_size=q_block_size,
        )
    return ce, cb, flag_kwargs


def _run_fwd(
    seqlens_q,
    seqlens_k,
    nheads,
    nheads_kv,
    headdim,
    sp,
    cs,
    dtype=torch.float16,
    flag_mode="no_flags",
):
    """Run FA4 and torch ref with per-sample seqlens. Returns max diff."""
    torch.manual_seed(42)
    total_q = sum(seqlens_q)
    total_k = sum(seqlens_k)
    q = torch.randn(total_q, nheads, headdim, device="cuda", dtype=dtype)
    k = torch.randn(total_k, nheads_kv, headdim, device="cuda", dtype=dtype)
    v = torch.randn(total_k, nheads_kv, headdim, device="cuda", dtype=dtype)
    cu_q = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seqlens_q), 0)), device="cuda", dtype=torch.int32
    )
    cu_k = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seqlens_k), 0)), device="cuda", dtype=torch.int32
    )

    ref = chunk_causal_ref_varlen(q, k, v, cu_q, cu_k, sp, cs)
    ce, cb, flag_kwargs = _precompute_for_flag_mode(
        cu_k,
        cu_q,
        sp,
        cs,
        seqlens_q,
        seqlens_k,
        headdim,
        flag_mode,
        total_k,
    )
    out, _ = flash_chunk_bidir_attn_varlen_func(
        q,
        k,
        v,
        ce,
        cb,
        cu_q,
        cu_k,
        max_seqlen_q=max(seqlens_q),
        max_seqlen_k=max(seqlens_k),
        **flag_kwargs,
    )
    return (ref - out).abs().max().item()


def _run_fwd_equal(
    batch,
    seqlen,
    nheads,
    nheads_kv,
    headdim,
    sp,
    cs,
    dtype=torch.float16,
    flag_mode="no_flags",
):
    return _run_fwd(
        [seqlen] * batch,
        [seqlen] * batch,
        nheads,
        nheads_kv,
        headdim,
        sp,
        cs,
        dtype,
        flag_mode,
    )


def _grad_rounding_atol(ref_grad):
    return (2 * (ref_grad + 0.3 - 0.3 - ref_grad).abs().max()).item()


def _run_bwd_details(
    seqlens_q,
    seqlens_k,
    nheads,
    nheads_kv,
    headdim,
    sp,
    cs,
    dtype=torch.float16,
    deterministic=False,
    flag_mode="qk_flags",
):
    """Run FA4 fwd+bwd and torch ref fwd+bwd. Returns max diff across dq, dk, dv."""
    torch.manual_seed(42)
    total_q = sum(seqlens_q)
    total_k = sum(seqlens_k)

    q = torch.randn(total_q, nheads, headdim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(total_k, nheads_kv, headdim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(total_k, nheads_kv, headdim, device="cuda", dtype=dtype, requires_grad=True)
    cu_q = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seqlens_q), 0)), device="cuda", dtype=torch.int32
    )
    cu_k = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seqlens_k), 0)), device="cuda", dtype=torch.int32
    )
    g = torch.randn(total_q, nheads, headdim, device="cuda", dtype=dtype)

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    out_ref = chunk_causal_ref_varlen(q_ref, k_ref, v_ref, cu_q, cu_k, sp, cs)
    out_ref.backward(g)

    ce, cb, flag_kwargs = _precompute_for_flag_mode(
        cu_k,
        cu_q,
        sp,
        cs,
        seqlens_q,
        seqlens_k,
        headdim,
        flag_mode,
        total_k,
    )
    out_fa4, _ = flash_chunk_bidir_attn_varlen_func(
        q,
        k,
        v,
        ce,
        cb,
        cu_q,
        cu_k,
        max_seqlen_q=max(seqlens_q),
        max_seqlen_k=max(seqlens_k),
        deterministic=deterministic,
        **flag_kwargs,
    )
    out_fa4.backward(g)

    dq_diff = (q.grad - q_ref.grad).abs().max().item()
    dk_diff = (k.grad - k_ref.grad).abs().max().item()
    dv_diff = (v.grad - v_ref.grad).abs().max().item()
    grad_diffs = {"dq": dq_diff, "dk": dk_diff, "dv": dv_diff}
    rounding_atols = {
        "dq": _grad_rounding_atol(q_ref.grad),
        "dk": _grad_rounding_atol(k_ref.grad),
        "dv": _grad_rounding_atol(v_ref.grad),
    }
    return grad_diffs, rounding_atols


def _run_bwd(
    seqlens_q,
    seqlens_k,
    nheads,
    nheads_kv,
    headdim,
    sp,
    cs,
    dtype=torch.float16,
    deterministic=False,
    flag_mode="qk_flags",
):
    """Run FA4 fwd+bwd and torch ref fwd+bwd. Returns max diff across dq, dk, dv."""
    grad_diffs, _ = _run_bwd_details(
        seqlens_q,
        seqlens_k,
        nheads,
        nheads_kv,
        headdim,
        sp,
        cs,
        dtype,
        deterministic,
        flag_mode,
    )
    return max(grad_diffs.values())


def _run_bwd_equal(
    batch,
    seqlen,
    nheads,
    nheads_kv,
    headdim,
    sp,
    cs,
    dtype=torch.float16,
    deterministic=False,
    flag_mode="qk_flags",
):
    return _run_bwd(
        [seqlen] * batch,
        [seqlen] * batch,
        nheads,
        nheads_kv,
        headdim,
        sp,
        cs,
        dtype,
        deterministic,
        flag_mode,
    )


def _bench(fn, warmup=50, rep=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rep):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def _causal_score_count(seqlens_q, seqlens_k):
    total = 0
    for seqlen_q, seqlen_k in zip(seqlens_q, seqlens_k):
        offset = seqlen_k - seqlen_q
        for row in range(seqlen_q):
            total += min(seqlen_k, max(row + offset + 1, 0))
    return total


def _bidir_score_count(seqlens_q, seqlens_k, start_pos, chunk_sizes):
    """Count visible attention scores, including extra bi-attn chunk scores."""
    causal_scores = _causal_score_count(seqlens_q, seqlens_k)
    extra_scores = 0
    for b, (seqlen_q, seqlen_k) in enumerate(zip(seqlens_q, seqlens_k)):
        offset = seqlen_k - seqlen_q
        for sp, cs in zip(start_pos[b], chunk_sizes[b]):
            if sp < 0 or cs <= 0:
                continue
            end = min(sp + cs, seqlen_k)
            sp_q = max(sp - offset, 0)
            end_q = min(end - offset, seqlen_q)
            if sp_q >= end_q or sp >= end:
                continue
            for row in range(sp_q, end_q):
                causal_end = min(seqlen_k, max(row + offset + 1, 0))
                extra_scores += max(0, end - max(sp, causal_end))
    return causal_scores + extra_scores, extra_scores


def _fwd_flops(score_count, nheads, headdim):
    # QK and PV each cost 2 * headdim FLOPs per visible score.
    return 4 * score_count * nheads * headdim


def _bwd_flops(score_count, nheads, headdim):
    # Standard FlashAttention benchmark convention: backward is ~2.5x forward FLOPs.
    return 2.5 * _fwd_flops(score_count, nheads, headdim)


def _tflops(flops, ms):
    return flops / (ms * 1e9)


def _fmt_ms_tflops(ms, tflops):
    return f"{ms:7.2f}ms/{tflops:6.1f}T"


@NEED_GPU
@pytest.mark.parametrize("flag_mode", FWD_FLAG_MODES)
@pytest.mark.parametrize(
    "name,seqlens_q,seqlens_k,nheads,nheads_kv,headdim,starts,sizes",
    FWD_CORNER_CASES,
    ids=[case[0] for case in FWD_CORNER_CASES],
)
def test_fwd_corner_cases(
    flag_mode, name, seqlens_q, seqlens_k, nheads, nheads_kv, headdim, starts, sizes
):
    del name
    sp = torch.tensor(starts, device="cuda", dtype=torch.int32)
    cs = torch.tensor(sizes, device="cuda", dtype=torch.int32)
    d = _run_fwd(seqlens_q, seqlens_k, nheads, nheads_kv, headdim, sp, cs, flag_mode=flag_mode)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
@pytest.mark.parametrize("flag_mode", BWD_FLAG_MODES)
@pytest.mark.parametrize(
    "name,seqlens_q,seqlens_k,nheads,nheads_kv,headdim,starts,sizes,deterministic",
    BWD_CORNER_CASES,
    ids=[case[0] for case in BWD_CORNER_CASES],
)
def test_bwd_corner_cases(
    flag_mode, name, seqlens_q, seqlens_k, nheads, nheads_kv, headdim, starts, sizes, deterministic
):
    del name
    sp = torch.tensor(starts, device="cuda", dtype=torch.int32)
    cs = torch.tensor(sizes, device="cuda", dtype=torch.int32)
    d = _run_bwd(
        seqlens_q,
        seqlens_k,
        nheads,
        nheads_kv,
        headdim,
        sp,
        cs,
        deterministic=deterministic,
        flag_mode=flag_mode,
    )
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_no_chunks():
    sp = torch.full((2, 1), -1, device="cuda", dtype=torch.int32)
    cs = torch.ones(2, 1, device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(2, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_single_chunk():
    sp = torch.tensor([[100, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[128, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(1, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_multiple_chunks():
    sp = torch.tensor([[50, 200, -1], [30, 250, 400]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 100, 1], [80, 50, 60]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(2, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_many_chunks():
    sp = torch.tensor([[i * 256 for i in range(8)]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64 + i * 10 for i in range(8)]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(1, 2048, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_gqa():
    sp = torch.tensor([[500, 2000, -1], [1000, 3000, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[256, 512, 1], [128, 256, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(2, 4096, 8, 2, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_large_chunks():
    sp = torch.tensor([[100, -1], [500, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[400, 1], [300, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(2, 1024, 16, 16, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_large_biattn_range_near_full_sequence():
    """A single large bidirectional range exercises long right-bound extensions."""
    sp = torch.tensor([[128, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[1792, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(1, 2048, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_forward_bitwise_repeat():
    """Same inputs and bi-attn boundaries should produce bitwise-identical outputs."""
    torch.manual_seed(123)
    batch, seqlen, nheads, nheads_kv, headdim = 2, 512, 8, 8, 128
    q = torch.randn(batch * seqlen, nheads, headdim, device="cuda", dtype=torch.float16)
    k = torch.randn(batch * seqlen, nheads_kv, headdim, device="cuda", dtype=torch.float16)
    v = torch.randn(batch * seqlen, nheads_kv, headdim, device="cuda", dtype=torch.float16)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seqlen
    sp = torch.tensor([[32, 260], [0, 384]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[220, 128], [256, 96]], device="cuda", dtype=torch.int32)
    ce, cb, _, _, _, _ = precompute_bi_attn_boundaries(
        cu, cu, sp, cs, total_k=batch * seqlen
    )

    out1, _ = flash_chunk_bidir_attn_varlen_func(
        q, k, v, ce, cb, cu, cu, max_seqlen_q=seqlen, max_seqlen_k=seqlen
    )
    out2, _ = flash_chunk_bidir_attn_varlen_func(
        q, k, v, ce, cb, cu, cu, max_seqlen_q=seqlen, max_seqlen_k=seqlen
    )
    assert torch.equal(out1, out2)


@NEED_GPU
@pytest.mark.parametrize("batch,seqlen", [(1, 256), (2, 512), (4, 1024)])
def test_various_shapes(batch, seqlen):
    num_chunks = 4
    spacing = seqlen // (num_chunks + 1)
    sp = torch.tensor(
        [[spacing * (i + 1) for i in range(num_chunks)]] * batch,
        device="cuda",
        dtype=torch.int32,
    )
    cs = torch.tensor([[64] * num_chunks] * batch, device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(batch, seqlen, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_mixed_causal_and_bidir():
    """Batch where sample 0 is pure causal, sample 1 has chunks."""
    sp = torch.tensor([[-1, -1, -1], [50, 200, 400]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[1, 1, 1], [64, 100, 60]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(2, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_mixed_causal_and_bidir_4_samples():
    """4 samples: 0,2 pure causal; 1,3 have chunks."""
    sp = torch.tensor([[-1, -1], [100, 300], [-1, -1], [50, 400]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[1, 1], [128, 64], [1, 1], [200, 80]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(4, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_all_causal_via_bidir_api():
    """All samples pure causal, but called through bidir API."""
    batch = 4
    sp = torch.full((batch, 3), -1, device="cuda", dtype=torch.int32)
    cs = torch.ones(batch, 3, device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(batch, 1024, 16, 16, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_chunk_at_position_zero():
    """Chunk starting at position 0."""
    sp = torch.tensor([[0, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[128, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(1, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_chunk_at_end_of_sequence():
    """Chunk at the very end of the sequence."""
    sp = torch.tensor([[400, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[200, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(1, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_adjacent_chunks():
    """Two chunks immediately adjacent: [100,200) and [200,350)."""
    sp = torch.tensor([[100, 200, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[100, 150, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(1, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_full_sequence_bidir():
    """Entire sequence is one bidirectional chunk = non-causal."""
    sp = torch.tensor([[0, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[512, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd_equal(1, 512, 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_diff_seqlen_basic():
    """seqlen_q < seqlen_k per sample."""
    sp = torch.tensor([[50, -1], [100, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 1], [128, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd([256, 300], [512, 512], 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_diff_seqlen_multi_chunk():
    """Multiple chunks with seqlen_q != seqlen_k."""
    sp = torch.tensor([[30, 200, -1], [50, 300, 500]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 100, 1], [80, 50, 60]], device="cuda", dtype=torch.int32)
    d = _run_fwd([400, 512], [600, 700], 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_diff_seqlen_per_sample():
    """Each sample has different seqlen_q and seqlen_k."""
    sp = torch.tensor(
        [[20, 100, -1, -1], [50, 200, 400, -1], [10, -1, -1, -1]],
        device="cuda",
        dtype=torch.int32,
    )
    cs = torch.tensor(
        [[32, 64, 1, 1], [48, 80, 60, 1], [128, 1, 1, 1]],
        device="cuda",
        dtype=torch.int32,
    )
    d = _run_fwd([128, 256, 512], [256, 512, 512], 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_diff_seqlen_gqa():
    """GQA with seqlen_q != seqlen_k."""
    sp = torch.tensor([[100, 500, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[200, 128, 1]], device="cuda", dtype=torch.int32)
    d = _run_fwd([512], [1024], 8, 2, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_diff_seqlen_no_chunks():
    """Pure causal with seqlen_q != seqlen_k."""
    sp = torch.full((2, 1), -1, device="cuda", dtype=torch.int32)
    cs = torch.ones(2, 1, device="cuda", dtype=torch.int32)
    d = _run_fwd([256, 128], [512, 512], 8, 8, 128, sp, cs)
    assert d < 2e-3, f"max_diff={d}"


@NEED_GPU
def test_bwd_no_chunks():
    sp = torch.full((2, 1), -1, device="cuda", dtype=torch.int32)
    cs = torch.ones(2, 1, device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(2, 512, 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_single_chunk():
    sp = torch.tensor([[100, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[128, 1]], device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(1, 512, 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_multiple_chunks():
    sp = torch.tensor([[50, 200, -1], [30, 250, 400]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 100, 1], [80, 50, 60]], device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(2, 512, 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_deterministic_multiple_chunks():
    sp = torch.tensor([[50, 200, -1], [30, 250, 400]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 100, 1], [80, 50, 60]], device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(2, 512, 8, 8, 128, sp, cs, deterministic=True)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_deterministic_large_biattn_range():
    sp = torch.tensor([[64, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[900, 1]], device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(1, 1024, 8, 8, 128, sp, cs, deterministic=True)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_deterministic_bitwise_repeat():
    """Deterministic backward should be bitwise-stable for repeated runs."""
    torch.manual_seed(123)
    batch, seqlen, nheads, nheads_kv, headdim = 1, 512, 8, 8, 128
    q0 = torch.randn(batch * seqlen, nheads, headdim, device="cuda", dtype=torch.float16)
    k0 = torch.randn(batch * seqlen, nheads_kv, headdim, device="cuda", dtype=torch.float16)
    v0 = torch.randn(batch * seqlen, nheads_kv, headdim, device="cuda", dtype=torch.float16)
    g = torch.randn(batch * seqlen, nheads, headdim, device="cuda", dtype=torch.float16)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seqlen
    sp = torch.tensor([[32, 260]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[220, 128]], device="cuda", dtype=torch.int32)
    ce, cb, kbf, k_block_size, qbf, q_block_size = precompute_bi_attn_boundaries(
        cu,
        cu,
        sp,
        cs,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        head_dim=headdim,
        total_k=seqlen,
    )

    def run_once():
        q = q0.detach().clone().requires_grad_(True)
        k = k0.detach().clone().requires_grad_(True)
        v = v0.detach().clone().requires_grad_(True)
        out, _ = flash_chunk_bidir_attn_varlen_func(
            q,
            k,
            v,
            ce,
            cb,
            cu,
            cu,
            max_seqlen_q=seqlen,
            max_seqlen_k=seqlen,
            deterministic=True,
            bi_attn_k_block_flags=kbf,
            bi_attn_k_block_size=k_block_size,
            bi_attn_q_block_flags=qbf,
            bi_attn_q_block_size=q_block_size,
        )
        out.backward(g)
        return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

    for lhs, rhs in zip(run_once(), run_once()):
        assert torch.equal(lhs, rhs)


@NEED_GPU
def test_bwd_many_chunks():
    sp = torch.tensor([[i * 256 for i in range(8)]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64 + i * 10 for i in range(8)]], device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(1, 2048, 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_gqa():
    sp = torch.tensor([[500, 2000, -1], [1000, 3000, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[256, 512, 1], [128, 256, 1]], device="cuda", dtype=torch.int32)
    diffs, rounding_atols = _run_bwd_details(
        [4096] * 2, [4096] * 2, 8, 2, 128, sp, cs
    )
    for name, diff in diffs.items():
        tol = max(5e-3, rounding_atols[name])
        assert diff <= tol, f"{name}_diff={diff}, tol={tol}"


@NEED_GPU
def test_bwd_diff_seqlen():
    sp = torch.tensor([[50, -1], [100, -1]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 1], [128, 1]], device="cuda", dtype=torch.int32)
    d = _run_bwd([256, 300], [512, 512], 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_diff_seqlen_multi_chunk():
    sp = torch.tensor([[30, 200, -1], [50, 300, 500]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 100, 1], [80, 50, 60]], device="cuda", dtype=torch.int32)
    d = _run_bwd([400, 512], [600, 700], 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_mixed_causal_and_bidir():
    """Backward: sample 0 pure causal, sample 1 has chunks."""
    sp = torch.tensor([[-1, -1], [100, 300]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[1, 1], [128, 64]], device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(2, 512, 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_all_causal():
    """Backward: all samples pure causal via bidir API."""
    sp = torch.full((4, 2), -1, device="cuda", dtype=torch.int32)
    cs = torch.ones(4, 2, device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(4, 512, 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_chunk_at_boundaries():
    """Backward: chunks at position 0 and end of sequence."""
    sp = torch.tensor([[0, 400]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[64, 112]], device="cuda", dtype=torch.int32)
    d = _run_bwd_equal(1, 512, 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@NEED_GPU
def test_bwd_diff_seqlen_mixed_causal():
    """Backward: diff seqlen, sample 0 pure causal, sample 1 has chunks."""
    sp = torch.tensor([[-1, -1], [50, 200]], device="cuda", dtype=torch.int32)
    cs = torch.tensor([[1, 1], [128, 64]], device="cuda", dtype=torch.int32)
    d = _run_bwd([256, 512], [512, 512], 8, 8, 128, sp, cs)
    assert d < 5e-3, f"max_grad_diff={d}"


@pytest.mark.skip(reason="Performance benchmark; run this file directly to execute.")
@NEED_GPU
def test_perf_sweep():
    """Benchmark flash_chunk_bidir_attn_varlen_func vs causal."""
    from flash_attn.cute.interface import flash_attn_func

    headdim, nheads, nheads_kv = 128, 16, 16
    dtype = torch.bfloat16
    configs = [(8, 4096, 8, 256), (4, 8192, 16, 256), (2, 16384, 16, 400), (1, 32768, 16, 512)]

    print(
        f"\n{'B':>4} {'S':>6} {'#chk':>5} {'cs':>4} {'extra':>7} | "
        f"{'causal fwd':>17} | {'bidir fwd':>17} | {'overhead':>8}"
    )
    print("-" * 88)

    for batch, seqlen, num_chunks, avg_chunk_size in configs:
        torch.manual_seed(0)
        random.seed(0)
        spacing = seqlen // (num_chunks + 1)
        sp_list = [[spacing * (i + 1) for i in range(num_chunks)] for _ in range(batch)]
        cs_list = [
            [random.randint(max(1, avg_chunk_size - 50), avg_chunk_size + 50) for _ in range(num_chunks)]
            for _ in range(batch)
        ]
        causal_scores = _causal_score_count([seqlen] * batch, [seqlen] * batch)
        bidir_scores, extra_scores = _bidir_score_count(
            [seqlen] * batch, [seqlen] * batch, sp_list, cs_list
        )
        causal_flops = _fwd_flops(causal_scores, nheads, headdim)
        bidir_flops = _fwd_flops(bidir_scores, nheads, headdim)
        extra_pct = extra_scores / causal_scores * 100

        q = torch.randn(batch, seqlen, nheads, headdim, device="cuda", dtype=dtype)
        k = torch.randn(batch, seqlen, nheads_kv, headdim, device="cuda", dtype=dtype)
        v = torch.randn(batch, seqlen, nheads_kv, headdim, device="cuda", dtype=dtype)
        tc = _bench(lambda: flash_attn_func(q, k, v, causal=True))

        sp = torch.tensor(sp_list, device="cuda", dtype=torch.int32)
        cs = torch.tensor(cs_list, device="cuda", dtype=torch.int32)
        cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seqlen
        ce, cb, _, _, qbf, q_block_size = precompute_bi_attn_boundaries(
            cu, cu, sp, cs, max_seqlen_q=seqlen, head_dim=headdim, total_k=batch * seqlen
        )
        qf = q.reshape(-1, nheads, headdim)
        kf = k.reshape(-1, nheads_kv, headdim)
        vf = v.reshape(-1, nheads_kv, headdim)

        tb = _bench(
            lambda: flash_chunk_bidir_attn_varlen_func(
                qf,
                kf,
                vf,
                ce,
                cb,
                cu,
                cu,
                max_seqlen_q=seqlen,
                max_seqlen_k=seqlen,
                bi_attn_q_block_flags=qbf,
                bi_attn_q_block_size=q_block_size,
            )
        )
        print(
            f"{batch:4d} {seqlen:6d} {num_chunks:5d} {avg_chunk_size:4d} {extra_pct:6.1f}% | "
            f"{_fmt_ms_tflops(tc, _tflops(causal_flops, tc)):>17} | "
            f"{_fmt_ms_tflops(tb, _tflops(bidir_flops, tb)):>17} | {tb/tc:7.2f}x"
        )


@pytest.mark.skip(reason="Performance benchmark; run this file directly to execute.")
@NEED_GPU
def test_fwd_bwd_perf():
    """Benchmark chunk bidir fwd+bwd vs causal fwd+bwd."""
    from flash_attn.cute.interface import flash_attn_func

    headdim, nheads, nheads_kv = 128, 16, 16
    dtype = torch.bfloat16
    configs = [(8, 4096, 8, 256), (4, 8192, 16, 256), (2, 16384, 16, 400), (1, 32768, 16, 512)]

    print(
        f"\n{'B':>4} {'S':>6} {'#chk':>5} {'cs':>4} {'extra':>7} | "
        f"{'causal fwd':>17} {'causal bwd':>17} {'causal det':>17} | "
        f"{'bidir fwd':>17} {'bidir bwd':>17} {'bidir det':>17} | "
        f"{'fwd oh':>7} {'bwd oh':>7} {'det oh':>7}"
    )
    print("-" * 168)

    for batch, seqlen, num_chunks, avg_chunk_size in configs:
        torch.manual_seed(0)
        random.seed(0)
        spacing = seqlen // (num_chunks + 1)
        sp_list = [[spacing * (i + 1) for i in range(num_chunks)] for _ in range(batch)]
        cs_list = [
            [random.randint(max(1, avg_chunk_size - 50), avg_chunk_size + 50) for _ in range(num_chunks)]
            for _ in range(batch)
        ]
        causal_scores = _causal_score_count([seqlen] * batch, [seqlen] * batch)
        bidir_scores, extra_scores = _bidir_score_count(
            [seqlen] * batch, [seqlen] * batch, sp_list, cs_list
        )
        causal_fwd_flops = _fwd_flops(causal_scores, nheads, headdim)
        bidir_fwd_flops = _fwd_flops(bidir_scores, nheads, headdim)
        causal_bwd_flops = _bwd_flops(causal_scores, nheads, headdim)
        bidir_bwd_flops = _bwd_flops(bidir_scores, nheads, headdim)
        extra_pct = extra_scores / causal_scores * 100

        q = torch.randn(batch, seqlen, nheads, headdim, device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn(batch, seqlen, nheads_kv, headdim, device="cuda", dtype=dtype, requires_grad=True)
        v = torch.randn(batch, seqlen, nheads_kv, headdim, device="cuda", dtype=dtype, requires_grad=True)
        g = torch.randn(batch, seqlen, nheads, headdim, device="cuda", dtype=dtype)
        tc_fwd = _bench(lambda: flash_attn_func(q, k, v, causal=True))
        out_c, _ = flash_attn_func(q, k, v, causal=True)
        out_c_det, _ = flash_attn_func(q, k, v, causal=True, deterministic=True)

        def causal_bwd():
            q.grad = k.grad = v.grad = None
            out_c.backward(g, retain_graph=True)

        def causal_bwd_det():
            q.grad = k.grad = v.grad = None
            out_c_det.backward(g, retain_graph=True)

        tc_bwd = _bench(causal_bwd)
        tc_bwd_det = _bench(causal_bwd_det)

        sp = torch.tensor(sp_list, device="cuda", dtype=torch.int32)
        cs = torch.tensor(cs_list, device="cuda", dtype=torch.int32)
        cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * seqlen
        ce, cb, kbf, k_block_size, qbf, q_block_size = precompute_bi_attn_boundaries(
            cu,
            cu,
            sp,
            cs,
            max_seqlen_q=seqlen,
            max_seqlen_k=seqlen,
            head_dim=headdim,
            total_k=batch * seqlen,
        )
        qf = q.detach().reshape(-1, nheads, headdim).requires_grad_(True)
        kf = k.detach().reshape(-1, nheads_kv, headdim).requires_grad_(True)
        vf = v.detach().reshape(-1, nheads_kv, headdim).requires_grad_(True)
        gf = g.reshape(-1, nheads, headdim)
        tb_fwd = _bench(
            lambda: flash_chunk_bidir_attn_varlen_func(
                qf,
                kf,
                vf,
                ce,
                cb,
                cu,
                cu,
                max_seqlen_q=seqlen,
                max_seqlen_k=seqlen,
                bi_attn_k_block_flags=kbf,
                bi_attn_k_block_size=k_block_size,
                bi_attn_q_block_flags=qbf,
                bi_attn_q_block_size=q_block_size,
            )
        )
        out_b, _ = flash_chunk_bidir_attn_varlen_func(
            qf,
            kf,
            vf,
            ce,
            cb,
            cu,
            cu,
            max_seqlen_q=seqlen,
            max_seqlen_k=seqlen,
            bi_attn_k_block_flags=kbf,
            bi_attn_k_block_size=k_block_size,
            bi_attn_q_block_flags=qbf,
            bi_attn_q_block_size=q_block_size,
        )
        out_b_det, _ = flash_chunk_bidir_attn_varlen_func(
            qf,
            kf,
            vf,
            ce,
            cb,
            cu,
            cu,
            max_seqlen_q=seqlen,
            max_seqlen_k=seqlen,
            deterministic=True,
            bi_attn_k_block_flags=kbf,
            bi_attn_k_block_size=k_block_size,
            bi_attn_q_block_flags=qbf,
            bi_attn_q_block_size=q_block_size,
        )

        def bidir_bwd():
            qf.grad = kf.grad = vf.grad = None
            out_b.backward(gf, retain_graph=True)

        def bidir_bwd_det():
            qf.grad = kf.grad = vf.grad = None
            out_b_det.backward(gf, retain_graph=True)

        tb_bwd = _bench(bidir_bwd)
        tb_bwd_det = _bench(bidir_bwd_det)
        print(
            f"{batch:4d} {seqlen:6d} {num_chunks:5d} {avg_chunk_size:4d} {extra_pct:6.1f}% | "
            f"{_fmt_ms_tflops(tc_fwd, _tflops(causal_fwd_flops, tc_fwd)):>17} "
            f"{_fmt_ms_tflops(tc_bwd, _tflops(causal_bwd_flops, tc_bwd)):>17} "
            f"{_fmt_ms_tflops(tc_bwd_det, _tflops(causal_bwd_flops, tc_bwd_det)):>17} | "
            f"{_fmt_ms_tflops(tb_fwd, _tflops(bidir_fwd_flops, tb_fwd)):>17} "
            f"{_fmt_ms_tflops(tb_bwd, _tflops(bidir_bwd_flops, tb_bwd)):>17} "
            f"{_fmt_ms_tflops(tb_bwd_det, _tflops(bidir_bwd_flops, tb_bwd_det)):>17} | "
            f"{tb_fwd/tc_fwd:6.2f}x {tb_bwd/tc_bwd:6.2f}x {tb_bwd_det/tc_bwd_det:6.2f}x"
        )


if __name__ == "__main__":
    test_perf_sweep()
    test_fwd_bwd_perf()
