import cutlass

from flash_attn.cute.aot.compiler import (
    _BWD_KEY_LAYOUTS,
    _replay_request_for_kernel_key,
)
from flash_attn.cute.aot.spec import AOTKernelKey


def _sm100_backward_key() -> tuple[object, ...]:
    layout = _BWD_KEY_LAYOUTS["sm_100"]
    values = {field: False for field in layout.fields}
    values.update(
        arch=100,
        dtype=cutlass.Float16,
        head_dim=64,
        head_dim_v=64,
        qhead_per_kvhead=4,
        causal=True,
        has_window_left=False,
        has_window_right=False,
        m_block_size=128,
        n_block_size=128,
        num_threads=256,
        pack_gqa=True,
        deterministic=False,
        cu_seqlens_q_is_none=True,
        cu_seqlens_k_is_none=True,
        seqused_q_is_none=True,
        seqused_k_is_none=True,
        score_mod_hash=False,
        score_mod_bwd_hash=False,
        mask_mod_hash=False,
        num_aux_tensors=False,
        use_block_sparsity=False,
        block_sparse_broadcast_pattern=None,
        chunk_size_is_none=True,
        bi_attn_ends_is_none=True,
        bi_attn_begins_is_none=True,
        bi_attn_k_block_flags_is_none=True,
    )
    return tuple(values[field] for field in layout.fields)


def test_backward_replay_rejects_compile_key_layout_drift():
    key = _sm100_backward_key()
    kernel_key = AOTKernelKey.from_compile_key(
        target_arch="sm_100",
        family="bwd",
        compile_key=key,
    )

    assert _replay_request_for_kernel_key(kernel_key) is not None

    changed_layout = AOTKernelKey.from_compile_key(
        target_arch="sm_100",
        family="bwd",
        compile_key=key + ("new_compile_key_field",),
    )
    assert _replay_request_for_kernel_key(changed_layout) is None
