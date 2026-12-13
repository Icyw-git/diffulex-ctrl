"""KV transfer execution for plans produced by the C++ control plane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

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


class KvCopyStream:
    """Runs writeback/prefetch on a dedicated CUDA stream when available."""

    def __init__(self, device: int | str | None = None):
        self._torch = None
        self._stream = None
        self._prefetch_event = None
        self._writeback_event = None
        self._has_submit = False
        self._pending_completion: Callable[[], None] | None = None

        try:
            import torch
        except ImportError:
            return
        self._torch = torch
        if torch.cuda.is_available():
            self._stream = torch.cuda.Stream(device=device)
            self._prefetch_event = torch.cuda.Event()
            self._writeback_event = torch.cuda.Event()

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
        if self._stream is None:
            for gpu_kv, host_kv in pairs:
                self._copy(writeback, gpu_kv, host_kv)
                self._copy(prefetch, host_kv, gpu_kv)
            if on_complete is not None:
                on_complete()
            return

        with self._torch.cuda.stream(self._stream):
            for gpu_kv, host_kv in pairs:
                self._copy(prefetch, host_kv, gpu_kv, non_blocking=True)
            self._prefetch_event.record(self._stream)
            for gpu_kv, host_kv in pairs:
                self._copy(writeback, gpu_kv, host_kv, non_blocking=True)
            self._writeback_event.record(self._stream)
        self._pending_completion = on_complete
        self._has_submit = True

    def wait_compute(self) -> None:
        """Make the current compute stream wait for prefetched KV."""
        if self._stream is not None and self._has_submit:
            self._torch.cuda.current_stream().wait_event(self._prefetch_event)

    def synchronize(self) -> None:
        if self._stream is None or not self._has_submit:
            return
        self._writeback_event.synchronize()
        self._has_submit = False
        if self._pending_completion is not None:
            callback = self._pending_completion
            self._pending_completion = None
            callback()

    def _copy(self, segments, src, dst, non_blocking: bool = False) -> None:
        page_size = int(src.shape[1])
        for span in _coalesce(segments, page_size):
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
