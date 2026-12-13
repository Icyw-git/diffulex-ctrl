"""Consume C++ ``StepBatch`` views in Diffulex model-runner preparation."""

from __future__ import annotations

from typing import Any

import numpy as np


def _copy_1d(runner, buffers, name, values, dtype):
    import torch

    length = int(values.shape[0])
    dst = buffers[name][:length]
    if length:
        host = runner._get_runtime_host_buffer(name, (length,), dtype)
        host.copy_(torch.from_numpy(np.ascontiguousarray(values)).to(dtype))
        dst.copy_(host)
    return dst


def _copy_2d(runner, buffers, name, values, dtype):
    import torch

    rows, cols = (int(dim) for dim in values.shape)
    dst = buffers[name][:rows, :cols]
    if rows and cols:
        host = runner._get_runtime_host_buffer(name, (rows, cols), dtype)
        host.copy_(torch.from_numpy(np.ascontiguousarray(values)).to(dtype))
        dst.copy_(host)
    return dst


def prepare_from_step_batch(runner: Any, step_batch: Any):
    """Fill a Diffulex model runner's static inputs from a C++ ``StepBatch``.

    This mirrors ``prepare_chunked_prefill_multi_block`` after its Python list
    construction: the C++ side owns the flattened metadata, while the runner
    still owns the static buffers and attention metadata objects.
    """
    import torch

    num_tokens = int(step_batch.input_ids.shape[0])
    num_reqs = int(step_batch.context_lens.shape[0])
    page_cols = int(step_batch.page_table_cols)
    buffers = runner._ensure_runtime_static_buffers(
        token_capacity=max(1, num_tokens),
        req_capacity=max(1, num_reqs),
        page_capacity=max(1, page_cols),
    )

    input_ids = _copy_1d(runner, buffers, "input_ids", step_batch.input_ids, torch.int64)
    positions = _copy_1d(runner, buffers, "positions", step_batch.positions, torch.int64)
    context_lens = _copy_1d(
        runner, buffers, "context_lens", step_batch.context_lens, torch.int32
    )
    cu_seqlens_q = _copy_1d(
        runner, buffers, "cu_seqlens_q", step_batch.cu_seqlens_q, torch.int32
    )
    cu_seqlens_k = _copy_1d(
        runner, buffers, "cu_seqlens_k", step_batch.cu_seqlens_k, torch.int32
    )
    valid_slices = _copy_1d(
        runner, buffers, "valid_slices", step_batch.valid_slices, torch.int32
    )
    status_table = _copy_1d(
        runner, buffers, "status_table", step_batch.status_table, torch.int32
    )
    prefix_lens = _copy_1d(
        runner, buffers, "prefix_lens", step_batch.prefix_lens, torch.int32
    )
    padded_prefix_lens = _copy_1d(
        runner, buffers, "padded_prefix_lens", step_batch.padded_prefix_lens, torch.int32
    )
    slot_mapping = _copy_1d(
        runner, buffers, "slot_mapping", step_batch.slot_mapping, torch.int32
    )
    page_tables = _copy_2d(
        runner, buffers, "page_tables", step_batch.page_tables, torch.int32
    )
    is_prefill = [bool(flag) for flag in step_batch.is_prefill]

    runner.set_attn_metadata(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=int(step_batch.max_seqlen_q),
        max_seqlen_k=int(step_batch.max_seqlen_k),
        slot_mapping=slot_mapping,
        need_kv_cache_store=bool(step_batch.need_kv_cache_store),
        context_lens=context_lens,
        page_tables=page_tables,
        page_size=runner.page_size,
        block_size=runner.block_size,
        kv_cache_layout=runner.config.kv_cache_layout,
    )
    attn_metadata = runner.fetch_attn_metadata()
    attn_metadata.init_multi_block(
        valid_slices=valid_slices,
        buffer_size=runner.config.buffer_size,
        is_prefix_full=runner.is_prefix_full,
        status_table=status_table,
        prefix_lens=prefix_lens,
        padded_prefix_lens=padded_prefix_lens,
        mask_prefix_hole=bool(getattr(runner, "mask_prefix_hole", False)),
        prefix_causal=bool(getattr(runner, "prefix_causal", False)),
    )
    return input_ids, positions
