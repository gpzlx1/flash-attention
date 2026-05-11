# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.

import os
import re
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _precompute_bi_attn_kernel(
        bi_attn_ends_ptr,
        bi_attn_begins_ptr,
        bi_attn_k_block_flags_ptr,
        bi_attn_q_block_flags_ptr,
        cu_seqlens_k_ptr,
        cu_seqlens_q_ptr,
        seqused_k_ptr,
        seqused_q_ptr,
        start_pos_ptr,
        chunk_sizes_ptr,
        max_chunks: tl.constexpr,
        n_block_size: tl.constexpr,
        m_block_size: tl.constexpr,
        num_blocks: tl.constexpr,
        num_q_blocks: tl.constexpr,
        HAS_BLOCK_FLAGS: tl.constexpr,
        HAS_Q_BLOCK_FLAGS: tl.constexpr,
        HAS_CU_Q: tl.constexpr,
        HAS_SEQUSED_K: tl.constexpr,
        HAS_SEQUSED_Q: tl.constexpr,
        DIRECT_K_BLOCK_FLAGS: tl.constexpr,
        DIRECT_Q_BLOCK_FLAGS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        block = tl.program_id(1)
        lane = tl.arange(0, BLOCK)
        local_pos = block * BLOCK + lane

        offset_k = tl.load(cu_seqlens_k_ptr + b)
        seqlen_k = tl.load(cu_seqlens_k_ptr + b + 1) - offset_k
        offs = offset_k + local_pos
        mask = local_pos < seqlen_k

        ends = offs + 1
        begins = offs

        for ci in range(max_chunks):
            sp = tl.load(start_pos_ptr + b * max_chunks + ci)
            cs = tl.load(chunk_sizes_ptr + b * max_chunks + ci)
            valid = (sp >= 0) & (cs > 0) & mask
            chunk_end_local = tl.minimum(sp + cs, seqlen_k)
            in_chunk = valid & (local_pos >= sp) & (local_pos < chunk_end_local)
            ends = tl.where(in_chunk, offset_k + chunk_end_local, ends)
            begins = tl.where(in_chunk, offset_k + sp, begins)

        tl.store(bi_attn_ends_ptr + offs, ends, mask=mask)
        tl.store(bi_attn_begins_ptr + offs, begins, mask=mask)

        if HAS_BLOCK_FLAGS:
            used_seqlen_k = seqlen_k
            if HAS_SEQUSED_K:
                used_seqlen_k = tl.minimum(used_seqlen_k, tl.load(seqused_k_ptr + b))
            is_bidir = (begins != offs) & (local_pos < used_seqlen_k) & mask
            if DIRECT_K_BLOCK_FLAGS:
                for fi in range(BLOCK // n_block_size):
                    flag_idx = block * (BLOCK // n_block_size) + fi
                    flag_mask = (lane >= fi * n_block_size) & (
                        lane < (fi + 1) * n_block_size
                    )
                    flag = tl.max(tl.where(is_bidir & flag_mask, 1, 0), axis=0)
                    tl.store(
                        bi_attn_k_block_flags_ptr + b * num_blocks + flag_idx,
                        flag,
                        mask=flag_idx < num_blocks,
                    )
            else:
                block_idx = local_pos // n_block_size
                flag_offsets = b * num_blocks + block_idx
                tl.atomic_or(
                    bi_attn_k_block_flags_ptr + flag_offsets,
                    1,
                    sem="relaxed",
                    mask=is_bidir,
                )

        if HAS_Q_BLOCK_FLAGS:
            seqlen_q = seqlen_k
            if HAS_CU_Q:
                seqlen_q = tl.load(cu_seqlens_q_ptr + b + 1) - tl.load(cu_seqlens_q_ptr + b)
            used_seqlen_q = seqlen_q
            if HAS_SEQUSED_Q:
                used_seqlen_q = tl.minimum(used_seqlen_q, tl.load(seqused_q_ptr + b))
            q_pos = local_pos - seqlen_k + seqlen_q
            q_is_bidir = (ends != offs + 1) & (q_pos >= 0) & (q_pos < used_seqlen_q) & mask
            if DIRECT_Q_BLOCK_FLAGS:
                for fi in range(BLOCK // m_block_size):
                    flag_idx = block * (BLOCK // m_block_size) + fi
                    flag_mask = (lane >= fi * m_block_size) & (
                        lane < (fi + 1) * m_block_size
                    )
                    flag = tl.max(tl.where(q_is_bidir & flag_mask, 1, 0), axis=0)
                    tl.store(
                        bi_attn_q_block_flags_ptr + b * num_q_blocks + flag_idx,
                        flag,
                        mask=flag_idx < num_q_blocks,
                    )
            else:
                q_block_idx = q_pos // m_block_size
                q_flag_offsets = b * num_q_blocks + q_block_idx
                tl.atomic_or(
                    bi_attn_q_block_flags_ptr + q_flag_offsets,
                    1,
                    sem="relaxed",
                    mask=q_is_bidir,
                )

    _HAS_TRITON_PRECOMPUTE = True
except ImportError:
    _HAS_TRITON_PRECOMPUTE = False


def _parse_arch_str(arch_str: str) -> int:
    match = re.match(r"^(?:sm_?|SM_?)?(\d+)(\d)([af]?)$", arch_str)
    if not match:
        raise ValueError(f"Invalid arch format: {arch_str}")
    major, minor, _ = match.groups()
    return int(major) * 10 + int(minor)


def _get_current_device_arch(device: torch.device) -> Optional[int]:
    arch_override = os.environ.get("FLASH_ATTENTION_ARCH", None)
    if arch_override is not None:
        return _parse_arch_str(arch_override)
    if device.type == "cuda" and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(device)
        return major * 10 + minor
    return None


def _disable_sm100_2cta_default() -> bool:
    if os.environ.get("FA_DISABLE_2CTA", "0") == "1":
        return True
    cuda_version = torch.version.cuda
    if cuda_version is None:
        return False
    try:
        return int(cuda_version.split(".")[0]) == 12
    except (ValueError, IndexError):
        return False


def _bi_attn_q_block_size_fwd(
    arch: int,
    head_dim: int,
    _head_dim_v: int,
    _causal: bool,
) -> int:
    if arch // 10 == 9:
        return 192 if head_dim <= 96 else 128
    if arch // 10 in [10, 11]:
        return 128
    raise NotImplementedError("bi_attn_q_block_flags are only used by SM90/SM100/SM110 forward")


def _bi_attn_k_block_size_bwd(
    arch: int,
    head_dim: int,
    _head_dim_v: int,
    _causal: bool,
) -> int:
    if arch // 10 == 9:
        return 128 if head_dim <= 128 else 96 if head_dim <= 192 else 64
    if arch // 10 in [10, 11]:
        cluster_size = 2 if head_dim >= 128 and not _disable_sm100_2cta_default() else 1
        return 128 * cluster_size
    raise NotImplementedError("bi_attn_k_block_flags are only used by SM90/SM100/SM110 backward")


def _infer_bi_attn_block_sizes(head_dim: int, arch: Optional[int]) -> Tuple[int, int]:
    arch = 90 if arch is None else arch
    if arch // 10 in [9, 10, 11]:
        return (
            _bi_attn_k_block_size_bwd(arch, head_dim, head_dim, True),
            _bi_attn_q_block_size_fwd(arch, head_dim, head_dim, True),
        )
    k_block_size = 128 if head_dim <= 128 else 96 if head_dim <= 192 else 64
    q_block_size = 192 if head_dim <= 96 else 128
    return k_block_size, q_block_size


def precompute_bi_attn_boundaries(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    start_pos: torch.Tensor,
    chunk_sizes: torch.Tensor,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    head_dim: Optional[int] = None,
    total_k: Optional[int] = None,
) -> (
    Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[int],
        Optional[torch.Tensor],
        Optional[int],
    ]
):
    """Precompute biattn boundaries and optional per-block flags.

    Args:
        cu_seqlens_q: (batch+1,) int32 cumulative Q sequence lengths.
        cu_seqlens_k: (batch+1,) int32 cumulative sequence lengths.
        start_pos: (batch, max_chunks) int32. -1 means unused slot.
        chunk_sizes: (batch, max_chunks) int32. Per-chunk sizes aligned with start_pos.
        seqused_q: optional (batch,) int32 effective Q lengths used for Q block flags.
        seqused_k: optional (batch,) int32 effective K lengths used for K block flags.
        max_seqlen_q: maximum Q sequence length. When set, also returns bi_attn_q_block_flags.
        max_seqlen_k: maximum K sequence length. When set, also returns bi_attn_k_block_flags.
        head_dim: QK head dimension. Required when max_seqlen_k or max_seqlen_q is set,
            used to infer architecture-specific K/Q block flag sizes.
        total_k: optional total K length. Passing this avoids synchronizing on
            cu_seqlens_k[-1].item() when cu_seqlens_k is a CUDA tensor.

    Returns:
        bi_attn_ends: (total_k,) int32. For each KV position, the right boundary (exclusive) of its
            bidirectional chunk. Positions not in any chunk get bi_attn_ends = pos + 1 (causal).
        bi_attn_begins: (total_k,) int32. For each KV position, the left boundary (inclusive) of its
            bidirectional chunk. Positions not in any chunk get bi_attn_begins = pos (causal).
        bi_attn_k_block_flags: optional int32 block flags. 1 means the K block contains at least one
            bidirectional token and needs the general biattn mask path.
        k_block_size: optional K block size used to build bi_attn_k_block_flags.
        bi_attn_q_block_flags: optional int32 block flags. 1 means the Q block contains at least one
            bidirectional row and needs the general biattn mask path in forward.
        q_block_size: optional Q block size used to build bi_attn_q_block_flags.
        Flag tensors and block sizes are None when the corresponding max_seqlen is not requested.
    """
    assert cu_seqlens_q.dtype == torch.int32, "cu_seqlens_q must be int32"
    assert cu_seqlens_k.dtype == torch.int32, "cu_seqlens_k must be int32"
    assert start_pos.dtype == torch.int32 and chunk_sizes.dtype == torch.int32, (
        "start_pos and chunk_sizes must be int32"
    )
    assert start_pos.ndim == 2 and chunk_sizes.shape == start_pos.shape, (
        "start_pos and chunk_sizes must have the same 2D shape"
    )
    assert (
        start_pos.device == cu_seqlens_k.device
        and chunk_sizes.device == cu_seqlens_k.device
        and cu_seqlens_q.device == cu_seqlens_k.device
    ), (
        "start_pos, chunk_sizes, cu_seqlens_q, and cu_seqlens_k must be on the same device"
    )
    assert cu_seqlens_q.shape == cu_seqlens_k.shape, (
        "cu_seqlens_q and cu_seqlens_k must have the same batch shape"
    )
    if seqused_q is not None:
        assert seqused_q.dtype == torch.int32, "seqused_q must be int32"
        assert seqused_q.device == cu_seqlens_k.device, (
            "seqused_q and cu_seqlens_k must be on the same device"
        )
    if seqused_k is not None:
        assert seqused_k.dtype == torch.int32, "seqused_k must be int32"
        assert seqused_k.device == cu_seqlens_k.device, (
            "seqused_k and cu_seqlens_k must be on the same device"
        )
    has_block_flags = max_seqlen_k is not None
    has_q_block_flags = max_seqlen_q is not None
    if has_block_flags or has_q_block_flags:
        assert head_dim is not None, "head_dim is required when block flags are requested"
        arch = _get_current_device_arch(cu_seqlens_k.device)
        inferred_k_block_size, inferred_q_block_size = _infer_bi_attn_block_sizes(
            head_dim, arch
        )
    k_block_size = inferred_k_block_size if has_block_flags else None
    q_block_size = inferred_q_block_size if has_q_block_flags else None
    total_k = cu_seqlens_k[-1].item() if total_k is None else total_k
    assert total_k >= 0, "total_k must be non-negative"
    device = cu_seqlens_k.device
    max_chunks = start_pos.shape[1]

    batch = cu_seqlens_k.shape[0] - 1
    num_blocks = (max_seqlen_k + k_block_size - 1) // k_block_size if has_block_flags else 0
    num_q_blocks = (
        (max_seqlen_q + q_block_size - 1) // q_block_size if has_q_block_flags else 0
    )
    use_triton_precompute = _HAS_TRITON_PRECOMPUTE and device.type == "cuda"
    BLOCK = 512 if has_q_block_flags and not has_block_flags and q_block_size == 128 else 1024
    direct_k_block_flags = use_triton_precompute and has_block_flags and BLOCK % k_block_size == 0
    direct_q_block_flags = (
        use_triton_precompute
        and has_q_block_flags
        and cu_seqlens_q is None
        and BLOCK % q_block_size == 0
    )

    bi_attn_ends = torch.empty(total_k, device=device, dtype=torch.int32)
    bi_attn_begins = torch.empty(total_k, device=device, dtype=torch.int32)
    bi_attn_k_block_flags = None
    if has_block_flags:
        bi_attn_k_block_flags = (
            torch.empty((batch, num_blocks), device=device, dtype=torch.int32)
            if direct_k_block_flags
            else torch.zeros((batch, num_blocks), device=device, dtype=torch.int32)
        )
    bi_attn_q_block_flags = None
    if has_q_block_flags:
        bi_attn_q_block_flags = (
            torch.empty((batch, num_q_blocks), device=device, dtype=torch.int32)
            if direct_q_block_flags
            else torch.zeros((batch, num_q_blocks), device=device, dtype=torch.int32)
        )

    if use_triton_precompute:
        launch_max_seqlen_k = (
            max_seqlen_k
            if max_seqlen_k is not None
            else max_seqlen_q
            if max_seqlen_q is not None and cu_seqlens_q is None
            else total_k
        )
        grid = (batch, triton.cdiv(launch_max_seqlen_k, BLOCK))
        _precompute_bi_attn_kernel[grid](
            bi_attn_ends,
            bi_attn_begins,
            bi_attn_k_block_flags if has_block_flags else bi_attn_begins,
            bi_attn_q_block_flags if has_q_block_flags else bi_attn_begins,
            cu_seqlens_k,
            cu_seqlens_q,
            seqused_k if seqused_k is not None else cu_seqlens_k,
            seqused_q if seqused_q is not None else cu_seqlens_k,
            start_pos,
            chunk_sizes,
            max_chunks=max_chunks,
            n_block_size=k_block_size if has_block_flags else 1,
            m_block_size=q_block_size if has_q_block_flags else 1,
            num_blocks=num_blocks,
            num_q_blocks=num_q_blocks,
            HAS_BLOCK_FLAGS=has_block_flags,
            HAS_Q_BLOCK_FLAGS=has_q_block_flags,
            HAS_CU_Q=cu_seqlens_q is not cu_seqlens_k,
            HAS_SEQUSED_K=seqused_k is not None,
            HAS_SEQUSED_Q=seqused_q is not None,
            DIRECT_K_BLOCK_FLAGS=direct_k_block_flags,
            DIRECT_Q_BLOCK_FLAGS=direct_q_block_flags,
            BLOCK=BLOCK,
        )
    else:
        positions = torch.arange(total_k, device=device, dtype=torch.int32)
        bi_attn_ends.copy_(positions + 1)
        bi_attn_begins.copy_(positions)
        for b in range(batch):
            offset = cu_seqlens_k[b].item()
            sk = (cu_seqlens_k[b + 1] - cu_seqlens_k[b]).item()
            for i in range(max_chunks):
                sp = start_pos[b, i].item()
                cs = chunk_sizes[b, i].item()
                if sp < 0 or cs <= 0:
                    continue
                end = min(sp + cs, sk)
                if sp < end:
                    bi_attn_ends[offset + sp : offset + end] = offset + end
                    bi_attn_begins[offset + sp : offset + end] = offset + sp
        if has_block_flags:
            for b in range(batch):
                offset = cu_seqlens_k[b].item()
                if seqused_k is not None:
                    seqlen = min(
                        (cu_seqlens_k[b + 1] - cu_seqlens_k[b]).item(),
                        seqused_k[b].item(),
                    )
                else:
                    seqlen = (cu_seqlens_k[b + 1] - cu_seqlens_k[b]).item()
                if seqlen <= 0:
                    continue
                num_blocks_b = (seqlen + k_block_size - 1) // k_block_size
                bidir = bi_attn_begins[offset : offset + seqlen] != positions[offset : offset + seqlen]
                padded = torch.zeros(num_blocks_b * k_block_size, device=device, dtype=torch.bool)
                padded[:seqlen] = bidir
                bi_attn_k_block_flags[b, :num_blocks_b] = (
                    padded.view(num_blocks_b, k_block_size).any(dim=1).to(torch.int32)
                )
        if has_q_block_flags:
            for b in range(batch):
                offset_k = cu_seqlens_k[b].item()
                seqlen_k = (cu_seqlens_k[b + 1] - cu_seqlens_k[b]).item()
                seqlen_q = (cu_seqlens_q[b + 1] - cu_seqlens_q[b]).item()
                if seqused_q is not None:
                    seqlen_q = min(seqlen_q, seqused_q[b].item())
                if seqlen_q <= 0:
                    continue
                q_positions = torch.arange(seqlen_q, device=device, dtype=torch.int32)
                aligned_k = q_positions + seqlen_k - seqlen_q
                valid_k = (aligned_k >= 0) & (aligned_k < seqlen_k)
                safe_k = torch.clamp(aligned_k, 0, max(seqlen_k - 1, 0))
                bidir = (
                    valid_k
                    & (
                        bi_attn_ends[offset_k + safe_k]
                        != positions[offset_k + safe_k] + 1
                    )
                )
                num_blocks_b = (seqlen_q + q_block_size - 1) // q_block_size
                padded = torch.zeros(num_blocks_b * q_block_size, device=device, dtype=torch.bool)
                padded[:seqlen_q] = bidir
                bi_attn_q_block_flags[b, :num_blocks_b] = (
                    padded.view(num_blocks_b, q_block_size).any(dim=1).to(torch.int32)
                )

    return (
        bi_attn_ends,
        bi_attn_begins,
        bi_attn_k_block_flags,
        k_block_size,
        bi_attn_q_block_flags,
        q_block_size,
    )
