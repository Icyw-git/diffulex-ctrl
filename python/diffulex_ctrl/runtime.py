"""KV transfer execution for plans produced by the C++ control plane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass
class _CopySpan:
    src_page: int
    dst_page: int
    pages: int = 1
    begin: int = 0
    end: int = 0


def _coalesce(segments: np.ndarray, page_size: int) -> list[_CopySpan]:
    """Merge page-consecutive segments so one DMA covers multiple full pages."""
    if segments.size == 0:
        return []
    if segments.shape[1] != 4:
        raise ValueError("KV segments must have shape [N, 4]")

    merged: list[_CopySpan] = []
    for src, begin, end, dst in segments.tolist():
        full_page = begin == 0 and end == page_size
        if full_page and merged and merged[-1].end == page_size * merged[-1].pages:
            prev = merged[-1]
            if (
                prev.begin == 0
                and prev.src_page + prev.pages == src
                and prev.dst_page + prev.pages == dst
            ):
                prev.pages += 1
                prev.end += page_size
                continue
        merged.append(_CopySpan(src, dst, 1, begin, end))
    return merged


def _copy_spans(
    spans: Sequence[_CopySpan],
    src,
    dst,
    non_blocking: bool = False,
) -> None:
    for span in spans:
        if span.pages > 1:
            dst[span.dst_page : span.dst_page + span.pages].copy_(
                src[span.src_page : span.src_page + span.pages],
                non_blocking=non_blocking,
            )
            continue
        dst[span.dst_page, span.begin : span.end].copy_(
            src[span.src_page, span.begin : span.end],
            non_blocking=non_blocking,
        )


def _group_unified_segments(
    segments: np.ndarray,
    page_size: int,
    chunk_pages: int,
    *,
    d2h: bool,
) -> tuple[list[tuple[int, list[int]]], list[tuple[int, int, int, int]]]:
    """Group full-page segments by contiguous host slot runs up to ``chunk_pages``."""
    if segments.size == 0:
        return [], []
    if segments.shape[1] != 4:
        raise ValueError("KV segments must have shape [N, 4]")

    chunks: list[tuple[int, list[int]]] = []
    partials: list[tuple[int, int, int, int]] = []
    for src, begin, end, dst in segments.tolist():
        gpu_page = src if d2h else dst
        host_slot = dst if d2h else src
        if begin == 0 and end == page_size:
            if (
                chunks
                and chunks[-1][0] + len(chunks[-1][1]) == host_slot
                and len(chunks[-1][1]) < chunk_pages
            ):
                chunks[-1][1].append(gpu_page)
            else:
                chunks.append((host_slot, [gpu_page]))
        else:
            partials.append((gpu_page, begin, end, host_slot))
    return chunks, partials


class KvCopyStream:
    """Runs writeback/prefetch and B2 swap transfers on a dedicated CUDA stream."""

    def __init__(self, device: int | str | None = None):
        self._torch = None
        self._stream = None
        self._prefetch_event = None
        self._writeback_event = None
        self._compute_ready_event = None
        self._swap_out_event = None
        self._has_submit = False
        self._has_prefetch = False
        self._pending_callbacks: list[Callable[[], None]] = []

        try:
            import torch
        except ImportError:
            return
        self._torch = torch
        if torch.cuda.is_available():
            self._stream = torch.cuda.Stream(device=device)
            self._prefetch_event = torch.cuda.Event()
            self._writeback_event = torch.cuda.Event()
            self._compute_ready_event = torch.cuda.Event()
            self._swap_out_event = torch.cuda.Event()

    @property
    def is_async(self) -> bool:
        return self._stream is not None

    def submit(
        self,
        plan,
        gpu_kv,
        host_kv,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        self.submit_layers(plan, [(gpu_kv, host_kv)], on_complete=on_complete)

    def submit_layers(
        self,
        plan,
        layers,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        if self._torch is None:
            raise RuntimeError("KvCopyStream requires PyTorch")
        pairs = list(layers)
        writeback = plan.writeback_segments
        prefetch = plan.prefetch_segments
        if (writeback.size == 0 and prefetch.size == 0) or not pairs:
            if on_complete is not None:
                on_complete()
            return

        page_size = int(pairs[0][0].shape[1])
        wb_spans = _coalesce(writeback, page_size)
        pf_spans = _coalesce(prefetch, page_size)
        if not wb_spans and not pf_spans:
            if on_complete is not None:
                on_complete()
            return

        if self._stream is None:
            for gpu_kv, host_kv in pairs:
                if wb_spans:
                    _copy_spans(wb_spans, gpu_kv, host_kv)
                if pf_spans:
                    _copy_spans(pf_spans, host_kv, gpu_kv)
            if on_complete is not None:
                on_complete()
            return

        with self._torch.cuda.stream(self._stream):
            if pf_spans:
                for gpu_kv, host_kv in pairs:
                    _copy_spans(pf_spans, host_kv, gpu_kv, non_blocking=True)
                self._prefetch_event.record(self._stream)
                self._has_prefetch = True
            if wb_spans:
                for gpu_kv, host_kv in pairs:
                    _copy_spans(wb_spans, gpu_kv, host_kv, non_blocking=True)
            self._writeback_event.record(self._stream)
        if on_complete is not None:
            self._pending_callbacks.append(on_complete)
        self._has_submit = True

    def submit_d2h(
        self,
        segments: np.ndarray,
        layers,
        *,
        wait_compute_first: bool = True,
        block_compute_after: bool = False,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        """Copy GPU KV segments to pinned host memory."""
        if self._torch is None:
            raise RuntimeError("KvCopyStream requires PyTorch")
        pairs = list(layers)
        if segments.size == 0 or not pairs:
            if on_complete is not None:
                on_complete()
            return

        page_size = int(pairs[0][0].shape[1])
        spans = _coalesce(segments, page_size)
        if not spans:
            if on_complete is not None:
                on_complete()
            return

        if self._stream is None:
            for gpu_kv, host_kv in pairs:
                _copy_spans(spans, gpu_kv, host_kv)
            if on_complete is not None:
                on_complete()
            return

        current = self._torch.cuda.current_stream()
        if wait_compute_first:
            self._compute_ready_event.record(current)
            self._stream.wait_event(self._compute_ready_event)
        with self._torch.cuda.stream(self._stream):
            for gpu_kv, host_kv in pairs:
                _copy_spans(spans, gpu_kv, host_kv, non_blocking=True)
            self._writeback_event.record(self._stream)
            if block_compute_after:
                self._swap_out_event.record(self._stream)
        if block_compute_after:
            current.wait_event(self._swap_out_event)
        if on_complete is not None:
            self._pending_callbacks.append(on_complete)
        self._has_submit = True

    def submit_h2d(
        self,
        segments: np.ndarray,
        layers,
        *,
        block_compute_after: bool = True,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        """Copy pinned host KV segments back into GPU KV cache pages."""
        if self._torch is None:
            raise RuntimeError("KvCopyStream requires PyTorch")
        pairs = list(layers)
        if segments.size == 0 or not pairs:
            if on_complete is not None:
                on_complete()
            return

        page_size = int(pairs[0][0].shape[1])
        spans = _coalesce(segments, page_size)
        if not spans:
            if on_complete is not None:
                on_complete()
            return

        if self._stream is None:
            for gpu_kv, host_kv in pairs:
                _copy_spans(spans, host_kv, gpu_kv)
            if on_complete is not None:
                on_complete()
            return

        with self._torch.cuda.stream(self._stream):
            for gpu_kv, host_kv in pairs:
                _copy_spans(spans, host_kv, gpu_kv, non_blocking=True)
            self._prefetch_event.record(self._stream)
            self._writeback_event.record(self._stream)
        self._has_prefetch = True
        if block_compute_after:
            self._torch.cuda.current_stream().wait_event(self._prefetch_event)
        if on_complete is not None:
            self._pending_callbacks.append(on_complete)
        self._has_submit = True

    def wait_compute(self) -> None:
        """Make the current compute stream wait for prefetched KV."""
        if self._stream is not None and self._has_prefetch:
            self._torch.cuda.current_stream().wait_event(self._prefetch_event)

    def submit_unified_d2h(
        self,
        segments: np.ndarray,
        gpu_kv,
        host_kv,
        staging,
        *,
        wait_compute_first: bool = True,
        block_compute_after: bool = False,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        """Gather scattered GPU pages into contiguous staging and DMA to host."""
        if self._torch is None:
            raise RuntimeError("KvCopyStream requires PyTorch")
        if segments.size == 0:
            if on_complete is not None:
                on_complete()
            return

        page_size = int(gpu_kv.shape[3])
        chunk_pages = max(1, int(staging.shape[0]))
        chunks, partials = _group_unified_segments(segments, page_size, chunk_pages, d2h=True)
        if not chunks and not partials:
            if on_complete is not None:
                on_complete()
            return

        if self._stream is None:
            for host_start, gpu_ids in chunks:
                k = len(gpu_ids)
                idx = self._torch.tensor(gpu_ids, dtype=self._torch.int64, device=gpu_kv.device)
                host_kv[host_start : host_start + k].copy_(
                    gpu_kv.index_select(2, idx).movedim(2, 0)
                )
            for gpu_page, begin, end, host_slot in partials:
                host_kv[host_slot, :, :, begin:end].copy_(gpu_kv[:, :, gpu_page, begin:end])
            if on_complete is not None:
                on_complete()
            return

        current = self._torch.cuda.current_stream()
        if wait_compute_first:
            self._compute_ready_event.record(current)
            self._stream.wait_event(self._compute_ready_event)
        with self._torch.cuda.stream(self._stream):
            for host_start, gpu_ids in chunks:
                k = len(gpu_ids)
                idx = self._torch.tensor(gpu_ids, dtype=self._torch.int64, device=gpu_kv.device)
                staging[:k].copy_(gpu_kv.index_select(2, idx).movedim(2, 0))
                host_kv[host_start : host_start + k].copy_(staging[:k], non_blocking=True)
            for gpu_page, begin, end, host_slot in partials:
                part = staging[0, :, :, begin:end]
                part.copy_(gpu_kv[:, :, gpu_page, begin:end])
                host_kv[host_slot, :, :, begin:end].copy_(part, non_blocking=True)
            self._writeback_event.record(self._stream)
            if block_compute_after:
                self._swap_out_event.record(self._stream)
        if block_compute_after:
            current.wait_event(self._swap_out_event)
        if on_complete is not None:
            self._pending_callbacks.append(on_complete)
        self._has_submit = True

    def submit_unified_h2d(
        self,
        segments: np.ndarray,
        gpu_kv,
        host_kv,
        staging,
        *,
        block_compute_after: bool = True,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        """DMA contiguous host KV chunks to staging and scatter into GPU pages."""
        if self._torch is None:
            raise RuntimeError("KvCopyStream requires PyTorch")
        if segments.size == 0:
            if on_complete is not None:
                on_complete()
            return

        page_size = int(gpu_kv.shape[3])
        chunk_pages = max(1, int(staging.shape[0]))
        chunks, partials = _group_unified_segments(segments, page_size, chunk_pages, d2h=False)
        if not chunks and not partials:
            if on_complete is not None:
                on_complete()
            return

        if self._stream is None:
            for host_start, gpu_ids in chunks:
                k = len(gpu_ids)
                idx = self._torch.tensor(gpu_ids, dtype=self._torch.int64, device=gpu_kv.device)
                gpu_kv.index_copy_(2, idx, host_kv[host_start : host_start + k].movedim(0, 2))
            for gpu_page, begin, end, host_slot in partials:
                gpu_kv[:, :, gpu_page, begin:end].copy_(host_kv[host_slot, :, :, begin:end])
            if on_complete is not None:
                on_complete()
            return

        with self._torch.cuda.stream(self._stream):
            for host_start, gpu_ids in chunks:
                k = len(gpu_ids)
                staging[:k].copy_(host_kv[host_start : host_start + k], non_blocking=True)
                idx = self._torch.tensor(gpu_ids, dtype=self._torch.int64, device=gpu_kv.device)
                gpu_kv.index_copy_(2, idx, staging[:k].movedim(0, 2))
            for gpu_page, begin, end, host_slot in partials:
                part = staging[0, :, :, begin:end]
                part.copy_(host_kv[host_slot, :, :, begin:end], non_blocking=True)
                gpu_kv[:, :, gpu_page, begin:end].copy_(part)
            self._prefetch_event.record(self._stream)
            self._writeback_event.record(self._stream)
        self._has_prefetch = True
        if block_compute_after:
            self._torch.cuda.current_stream().wait_event(self._prefetch_event)
        if on_complete is not None:
            self._pending_callbacks.append(on_complete)
        self._has_submit = True

    def synchronize(self) -> None:
        if self._stream is not None and self._has_submit:
            self._writeback_event.synchronize()
            self._has_submit = False
            self._has_prefetch = False
        if self._pending_callbacks:
            callbacks = self._pending_callbacks
            self._pending_callbacks = []
            for callback in callbacks:
                callback()

    def _copy(self, segments, src, dst, non_blocking: bool = False) -> None:
        page_size = int(src.shape[1])
        _copy_spans(_coalesce(segments, page_size), src, dst, non_blocking=non_blocking)
