"""KV offload and preempt-to-DRAM swap sidecars for Python-managed Diffulex."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Any, Callable, Sequence

import numpy as np

import diffulex_ctrl_core as core


def _fast_contiguous_in_cache_blocks(req: Any) -> int | None:
    blocks = req.dllm_blocks
    if not blocks or getattr(req, "_resume_prefill_until", 0) != 0:
        return None
    buf = getattr(req, "dllm_block_buffer", None)
    buf_blocks = getattr(buf, "dllm_blocks", None) if buf is not None else None
    if not buf_blocks:
        return None
    first_buf_id = int(getattr(buf_blocks[0], "block_id", 0))
    if (
        0 < first_buf_id <= len(blocks)
        and blocks[0].is_in_cache
        and blocks[first_buf_id - 1].is_in_cache
        and int(getattr(blocks[first_buf_id - 1], "block_id", first_buf_id - 1)) == first_buf_id - 1
    ):
        return first_buf_id
    return None


def request_view(req: Any, demanded: bool = True) -> core.KvRequestView:
    """Build the lightweight C++ planner view from a Diffulex-like request."""
    view = core.KvRequestView()
    view.block_size = int(req.block_size)
    view.cache_len = int(req.cache_len)
    view.page_table = [int(page) for page in req.page_table]
    blocks = req.dllm_blocks
    fast_prefix = _fast_contiguous_in_cache_blocks(req)
    if fast_prefix is not None:
        view.block_in_cache = [1] * fast_prefix + [
            1 if block.is_in_cache else 0 for block in blocks[fast_prefix:]
        ]
    else:
        view.block_in_cache = [1 if block.is_in_cache else 0 for block in blocks]
    view.demanded = demanded
    return view


class DiffulexKvOffload:
    """Plans and tracks host/GPU residency for an existing Diffulex engine."""

    def __init__(
        self,
        *,
        num_pages: int,
        page_size: int,
        host_slots: int,
        bytes_per_token: int,
    ):
        plan_config = core.KvPlanConfig()
        plan_config.page_size = page_size
        plan_config.bytes_per_token = bytes_per_token
        self._planner = core.KvPlanner(num_pages, host_slots, plan_config)

    def plan(
        self,
        reqs: Sequence[Any],
        vram_budget_pages: int,
        idle: Sequence[Any] = (),
    ) -> core.KvPlan:
        """Plan transfers; ``idle`` requests are resident but not scheduled."""
        views = [request_view(req) for req in reqs]
        views.extend(request_view(req, demanded=False) for req in idle)
        return self._planner.plan(views, vram_budget_pages)

    def complete(self) -> None:
        self._planner.complete()

    def release_unseen(self, page_ids: Sequence[int]) -> None:
        """Drop host state for pages that no live request references."""
        self._planner.release_unseen(page_ids)

    def invalidate(self, page_ids: Sequence[int]) -> None:
        """Drop host state for pages returned to the backing allocator."""
        self._planner.invalidate(page_ids)

    @property
    def num_free_host_slots(self) -> int:
        return self._planner.num_free_host_slots()


def canonical_kv_layers(model_runner: Any) -> list[tuple[Any, Any]]:
    """Return per-layer KV views shaped [pages, page_size, ...]."""
    kv_cache = getattr(model_runner, "kv_cache", None)
    if kv_cache is not None:
        return [(kv_cache[0, layer], kv_cache[1, layer]) for layer in range(kv_cache.shape[1])]

    k_cache = getattr(model_runner, "k_cache", None)
    v_cache = getattr(model_runner, "v_cache", None)
    if k_cache is None or v_cache is None:
        raise ValueError("model runner exposes neither kv_cache nor k_cache/v_cache")
    return [
        (
            k_cache[layer].permute(0, 3, 1, 2, 4),
            v_cache[layer].permute(0, 3, 1, 2),
        )
        for layer in range(k_cache.shape[0])
    ]


def allocate_host_layers(
    gpu_layers: Sequence[tuple[Any, Any]], host_slots: int
) -> list[tuple[Any, Any]]:
    import torch

    pin_memory = torch.cuda.is_available()

    def empty_like(gpu):
        shape = (host_slots, *gpu.shape[1:])
        return torch.empty(shape, dtype=gpu.dtype, pin_memory=pin_memory)

    return [(empty_like(k), empty_like(v)) for k, v in gpu_layers]


def allocate_unified_host_kv(gpu_kv: Any, host_slots: int) -> Any:
    """Allocate contiguous pinned host storage matching a [2, L, P, ...] unified KV tensor."""
    import torch

    pin_memory = torch.cuda.is_available()
    shape = (host_slots, gpu_kv.shape[0], gpu_kv.shape[1], *gpu_kv.shape[3:])
    return torch.empty(shape, dtype=gpu_kv.dtype, pin_memory=pin_memory)


class DiffulexKvOffloadHook:
    """Plans transfers between ``scheduler.schedule`` and model execution.

    Install also invalidates host state when Diffulex returns a physical page
    to its allocator.
    """

    def __init__(
        self,
        engine: Any,
        offload: DiffulexKvOffload,
        *,
        vram_budget_pages: int,
        gpu_layers: Sequence[tuple[Any, Any]],
        host_layers: Sequence[tuple[Any, Any]],
        copy_stream: Any | None = None,
        trace: Callable[[dict[str, object]], None] | None = None,
    ):
        if len(gpu_layers) != len(host_layers):
            raise ValueError("gpu_layers and host_layers must have the same length")
        self.engine = engine
        self._scheduler = engine.scheduler
        self._engine_schedule = self._scheduler.schedule
        self.offload = offload
        self.vram_budget_pages = vram_budget_pages
        self.gpu_layers = list(gpu_layers)
        self.host_layers = list(host_layers)
        self._layer_pairs = [
            (gpu_tensor, host_tensor)
            for gpu_pair, host_pair in zip(self.gpu_layers, self.host_layers)
            for gpu_tensor, host_tensor in zip(gpu_pair, host_pair)
        ]
        self.last_plan = None
        self.trace = trace
        self._step = 0
        self._incremental_free = False
        if copy_stream is None and self.gpu_layers:
            from .runtime import KvCopyStream

            copy_stream = KvCopyStream()
        self.copy_stream = copy_stream

    def schedule(self):
        trace = self.trace
        started = time.perf_counter() if trace is not None else 0.0
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        synced = time.perf_counter() if trace is not None else 0.0
        reqs, is_prefill = self._engine_schedule()
        scheduled = time.perf_counter() if trace is not None else 0.0
        release_started = time.perf_counter() if trace is not None else 0.0
        if not self._incremental_free:
            self.offload.release_unseen(self._live_page_ids())
        released = time.perf_counter() if trace is not None else 0.0
        idle = self._idle_reqs(reqs)
        plan = self.offload.plan(reqs, self.vram_budget_pages, idle)
        self.last_plan = plan
        planned = time.perf_counter() if trace is not None else 0.0
        if self.copy_stream is None:
            self.offload.complete()
        else:
            self.copy_stream.submit_layers(
                plan,
                self._layer_pairs,
                on_complete=self.offload.complete,
            )
            self.copy_stream.wait_compute()
        if trace is not None:
            finished = time.perf_counter()
            trace(
                {
                    "step": self._step,
                    "scheduled": len(reqs),
                    "idle_requests": len(idle),
                    "is_prefill": is_prefill,
                    "sync_us": (synced - started) * 1e6,
                    "schedule_us": (scheduled - synced) * 1e6,
                    "release_us": (released - release_started) * 1e6,
                    "plan_us": (planned - released) * 1e6,
                    "incremental_liveness": self._incremental_free,
                    "copy_us": (finished - planned) * 1e6,
                    "total_us": (finished - started) * 1e6,
                    "writeback_segments": plan.writeback_segments.shape[0],
                    "prefetch_segments": plan.prefetch_segments.shape[0],
                    "evict_pages": plan.evict_pages.shape[0],
                    "writeback_bytes": plan.writeback_bytes,
                    "prefetch_bytes": plan.prefetch_bytes,
                    "evict_bytes": plan.evict_bytes,
                    "demand_pages": plan.demand_pages,
                    "shortfall_pages": plan.shortfall_pages,
                    "host_slots_free": self.offload.num_free_host_slots,
                }
            )
            self._step += 1
        return reqs, is_prefill

    def _live_page_ids(self) -> list[int]:
        pages: list[int] = []
        for attr in ("running_reqs", "waiting_reqs"):
            for req in getattr(self._scheduler, attr, ()):
                pages.extend(getattr(req, "page_table", ()))
        return pages

    def _idle_reqs(self, scheduled: Sequence[Any]) -> list[Any]:
        """Requests that hold pages but are not executed in this step."""
        scheduled_ids = {id(req) for req in scheduled}
        idle = []
        for attr in ("running_reqs", "waiting_reqs"):
            for req in getattr(self._scheduler, attr, ()):
                if id(req) not in scheduled_ids and req.page_table:
                    idle.append(req)
        return idle

    def install(self):
        self._scheduler.schedule = self.schedule
        manager = getattr(self._scheduler, "kv_cache_manager", None)
        free = getattr(manager, "free", None)
        if free is not None:
            manager_pages = getattr(manager, "pages", None)

            def free_and_invalidate(req):
                pages = list(req.page_table)
                result = free(req)
                if pages:
                    freed = (
                        pages
                        if manager_pages is None
                        else [page for page in pages if manager_pages[page].ref_count == 0]
                    )
                    if freed:
                        self.offload.invalidate(freed)
                return result

            manager.free = free_and_invalidate
            self._incremental_free = True
        return self.engine

    def __getattr__(self, name: str):
        return getattr(self.engine, name)


@dataclass
class _SwappedReqRecord:
    req_id: int
    in_cache_len: int
    page_valid_lens: list[int]
    block_statuses: list[Any]
    status_history: list[Any]
    decoding_status: Any
    resume_prefill_until: int


class DiffulexKvSwapHook:
    """B2 KV swapper: swaps preempted requests to host DRAM and restores KV on re-admission."""

    def __init__(
        self,
        engine: Any,
        *,
        host_slots: int,
        page_size: int,
        page_bytes: int,
        gpu_layers: Sequence[tuple[Any, Any]],
        host_layers: Sequence[tuple[Any, Any]],
        copy_stream: Any | None = None,
        writeback_watermark: float = 0.0,
        unified_gpu_kv: Any | None = None,
        unified_host_kv: Any | None = None,
        staging_pages: int = 32,
        proactive_max_victims: int = 1,
        trace: Callable[[dict[str, object]], None] | None = None,
    ):
        if len(gpu_layers) != len(host_layers):
            raise ValueError("gpu_layers and host_layers must have the same length")
        if (unified_gpu_kv is None) != (unified_host_kv is None):
            raise ValueError("unified_gpu_kv and unified_host_kv must both be set or both None")
        if host_slots < 0:
            raise ValueError("host_slots must be non-negative")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.engine = engine
        self._scheduler = engine.scheduler
        self._engine_schedule = self._scheduler.schedule
        self._orig_preempt = self._scheduler.preempt
        self.host_slots = int(host_slots)
        self.page_size = int(page_size)
        self.page_bytes = int(page_bytes)
        self.bytes_per_token = int(page_bytes) // int(page_size)
        self.gpu_layers = list(gpu_layers)
        self.host_layers = list(host_layers)
        self._layer_pairs = [
            (gpu_tensor, host_tensor)
            for gpu_pair, host_pair in zip(self.gpu_layers, self.host_layers)
            for gpu_tensor, host_tensor in zip(gpu_pair, host_pair)
        ]
        self._unified_gpu_kv = unified_gpu_kv
        self._unified_host_kv = unified_host_kv
        self._staging = None
        if unified_gpu_kv is not None:
            import torch

            cap = min(max(1, int(staging_pages)), max(1, self.host_slots))
            staging_shape = (cap, unified_gpu_kv.shape[0], unified_gpu_kv.shape[1], *unified_gpu_kv.shape[3:])
            self._staging = torch.empty(
                staging_shape,
                dtype=unified_gpu_kv.dtype,
                device=unified_gpu_kv.device,
            )
        self.writeback_watermark = float(writeback_watermark)
        self.proactive_max_victims = max(1, int(proactive_max_victims))
        self.trace = trace
        self._step = 0
        self._incremental_free = False
        if copy_stream is None and (self.gpu_layers or self._unified_gpu_kv is not None):
            from .runtime import KvCopyStream

            copy_stream = KvCopyStream()
        self.copy_stream = copy_stream

        self._free_host_slots: deque[int] = deque(range(self.host_slots))
        self._req_host_pages: dict[int, dict[int, tuple[int, int]]] = {}
        self._swapped: dict[int, _SwappedReqRecord] = {}
        self._swapping_req_ids: set[int] = set()

        self._step_swap_out_count = 0
        self._step_swap_out_bytes = 0
        self._step_swap_out_saved_bytes = 0

    @property
    def num_free_host_slots(self) -> int:
        return len(self._free_host_slots)

    def _return_slots(self, pages: dict[int, tuple[int, int]] | None) -> None:
        if pages:
            for slot, _ in sorted(pages.values(), key=lambda item: item[0]):
                self._free_host_slots.append(slot)

    def _release_req_slots(self, req_id: int) -> None:
        self._return_slots(self._req_host_pages.pop(req_id, None))
        self._swapped.pop(req_id, None)

    def _release_req_slots_if_not_swapped(self, req_id: int) -> None:
        if req_id in self._swapped or req_id in self._swapping_req_ids:
            return
        self._return_slots(self._req_host_pages.pop(req_id, None))

    def _reclaim_proactive_slots(self, needed: int, *, exclude_req_id: int) -> None:
        if len(self._free_host_slots) >= needed:
            return
        for rid in list(self._req_host_pages):
            if rid == exclude_req_id or rid in self._swapped or rid in self._swapping_req_ids:
                continue
            self._return_slots(self._req_host_pages.pop(rid))
            if len(self._free_host_slots) >= needed:
                break

    def _submit_d2h(
        self,
        segments: np.ndarray,
        *,
        wait_compute_first: bool,
        block_compute_after: bool,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        if self._unified_gpu_kv is not None:
            self.copy_stream.submit_unified_d2h(
                segments,
                self._unified_gpu_kv,
                self._unified_host_kv,
                self._staging,
                wait_compute_first=wait_compute_first,
                block_compute_after=block_compute_after,
                on_complete=on_complete,
            )
            return
        self.copy_stream.submit_d2h(
            segments,
            self._layer_pairs,
            wait_compute_first=wait_compute_first,
            block_compute_after=block_compute_after,
            on_complete=on_complete,
        )

    def _submit_h2d(
        self,
        segments: np.ndarray,
        *,
        block_compute_after: bool,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        if self._unified_gpu_kv is not None:
            self.copy_stream.submit_unified_h2d(
                segments,
                self._unified_gpu_kv,
                self._unified_host_kv,
                self._staging,
                block_compute_after=block_compute_after,
                on_complete=on_complete,
            )
            return
        self.copy_stream.submit_h2d(
            segments,
            self._layer_pairs,
            block_compute_after=block_compute_after,
            on_complete=on_complete,
        )

    def _in_cache_prefix_len(self, req: Any) -> int:
        fast_blocks = _fast_contiguous_in_cache_blocks(req)
        if fast_blocks is not None:
            return fast_blocks * int(req.block_size)
        return int(getattr(req, "contiguous_in_cache_prefix_len", 0))

    @staticmethod
    def _segments_array(rows: list[tuple[int, int, int, int]]) -> np.ndarray:
        if not rows:
            return np.empty((0, 4), dtype=np.int32)
        return np.asarray(rows, dtype=np.int32)

    def _preempt(self, req: Any) -> Any:
        in_cache_len = self._in_cache_prefix_len(req)
        n_pages = (in_cache_len + self.page_size - 1) // self.page_size
        page_table = getattr(req, "page_table", ())
        if in_cache_len <= 0 or len(page_table) < n_pages or self.copy_stream is None:
            self._release_req_slots(req.req_id)
            return self._orig_preempt(req)

        existing = self._req_host_pages.get(req.req_id, {})
        needed_new = sum(1 for idx in range(n_pages) if idx not in existing)
        if needed_new > len(self._free_host_slots):
            self._reclaim_proactive_slots(needed_new, exclude_req_id=req.req_id)
        if needed_new > len(self._free_host_slots):
            self._release_req_slots(req.req_id)
            return self._orig_preempt(req)

        existing = self._req_host_pages.setdefault(req.req_id, {})
        for idx in range(n_pages):
            if idx not in existing:
                existing[idx] = (self._free_host_slots.popleft(), 0)

        d2h_rows: list[tuple[int, int, int, int]] = []
        d2h_bytes = 0
        saved_bytes = 0
        page_valid_lens: list[int] = []
        for idx in range(n_pages):
            valid = min(self.page_size, in_cache_len - idx * self.page_size)
            page_valid_lens.append(valid)
            slot, synced = existing[idx]
            if synced < valid:
                d2h_rows.append((int(page_table[idx]), synced, valid, slot))
                d2h_bytes += (valid - synced) * self.bytes_per_token
                if synced > 0:
                    saved_bytes += synced * self.bytes_per_token
                existing[idx] = (slot, valid)
            else:
                saved_bytes += valid * self.bytes_per_token

        if d2h_rows:
            self._submit_d2h(
                self._segments_array(d2h_rows),
                wait_compute_first=True,
                block_compute_after=True,
            )

        status_cls = type(req.status)
        decoding_status = getattr(status_cls, "DECODING", req.status)
        history = list(getattr(req, "status_history", ()))
        if decoding_status not in history:
            history.append(decoding_status)
        self._swapped[req.req_id] = _SwappedReqRecord(
            req_id=int(req.req_id),
            in_cache_len=in_cache_len,
            page_valid_lens=page_valid_lens,
            block_statuses=[block.status for block in req.dllm_blocks],
            status_history=history,
            decoding_status=decoding_status,
            resume_prefill_until=0,
        )

        self._step_swap_out_count += 1
        self._step_swap_out_bytes += d2h_bytes
        self._step_swap_out_saved_bytes += saved_bytes

        self._swapping_req_ids.add(req.req_id)
        try:
            return self._orig_preempt(req)
        finally:
            self._swapping_req_ids.discard(req.req_id)

    def _proactive_writeback(self) -> int:
        if self.writeback_watermark <= 0.0 or self.copy_stream is None:
            return 0
        manager = getattr(self._scheduler, "kv_cache_manager", None)
        free_pages = len(getattr(manager, "free_page_ids", ()))
        total_pages = int(getattr(getattr(self.engine, "config", None), "num_pages", 0))
        if total_pages <= 0 and manager is not None:
            total_pages = len(getattr(manager, "pages", ()))
        if total_pages <= 0 or (free_pages / total_pages) > self.writeback_watermark:
            return 0

        running = getattr(self._scheduler, "running_reqs", ())
        wb_rows: list[tuple[int, int, int, int]] = []
        wb_bytes = 0
        for idx_from_tail, victim in enumerate(reversed(running)):
            if idx_from_tail >= self.proactive_max_victims:
                break
            in_cache_len = self._in_cache_prefix_len(victim)
            if in_cache_len <= 0:
                continue
            page_table = getattr(victim, "page_table", ())
            full_only = idx_from_tail > 0
            n_pages = (
                in_cache_len // self.page_size
                if full_only
                else (in_cache_len + self.page_size - 1) // self.page_size
            )
            if n_pages <= 0 or len(page_table) < n_pages:
                continue
            existing = self._req_host_pages.setdefault(victim.req_id, {})
            for page_idx in range(n_pages):
                valid = min(self.page_size, in_cache_len - page_idx * self.page_size)
                if page_idx not in existing:
                    if not self._free_host_slots:
                        break
                    existing[page_idx] = (self._free_host_slots.popleft(), 0)
                slot, synced = existing[page_idx]
                if synced < valid:
                    wb_rows.append((int(page_table[page_idx]), synced, valid, slot))
                    wb_bytes += (valid - synced) * self.bytes_per_token
                    existing[page_idx] = (slot, valid)

        if wb_rows:
            self._submit_d2h(
                self._segments_array(wb_rows),
                wait_compute_first=True,
                block_compute_after=False,
            )
        return wb_bytes

    def schedule(self):
        trace = self.trace
        started = time.perf_counter() if trace is not None else 0.0
        self._step_swap_out_count = 0
        self._step_swap_out_bytes = 0
        self._step_swap_out_saved_bytes = 0

        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        synced = time.perf_counter() if trace is not None else 0.0

        reqs, is_prefill = self._engine_schedule()
        scheduled = time.perf_counter() if trace is not None else 0.0

        swap_in_count = 0
        swap_in_bytes = 0
        swap_in_segments = 0
        if self._swapped and reqs:
            h2d_rows: list[tuple[int, int, int, int]] = []
            restored_req_ids: list[int] = []
            for req in reqs:
                rec = self._swapped.pop(req.req_id, None)
                if rec is None:
                    continue
                existing = self._req_host_pages.get(req.req_id, {})
                for page_idx, valid in enumerate(rec.page_valid_lens):
                    slot, _ = existing[page_idx]
                    h2d_rows.append((slot, 0, valid, int(req.page_table[page_idx])))
                    swap_in_bytes += valid * self.bytes_per_token
                for block, status in zip(req.dllm_blocks, rec.block_statuses):
                    block.status = status
                req._resume_prefill_until = rec.resume_prefill_until
                req.num_cached_tokens = rec.in_cache_len
                req.status = rec.decoding_status
                req.status_history = list(rec.status_history)
                if req.status_history[-1] != rec.decoding_status:
                    req.status_history.append(rec.decoding_status)
                swap_in_count += 1
                restored_req_ids.append(req.req_id)

            if h2d_rows and self.copy_stream is not None:
                swap_in_segments = len(h2d_rows)
                keep_proactive = self.writeback_watermark > 0.0

                def release_after_h2d(ids=restored_req_ids, keep=keep_proactive):
                    if keep:
                        return
                    for rid in ids:
                        self._release_req_slots_if_not_swapped(rid)

                self._submit_h2d(
                    self._segments_array(h2d_rows),
                    block_compute_after=True,
                    on_complete=release_after_h2d,
                )
            elif restored_req_ids and self.writeback_watermark <= 0.0:
                for rid in restored_req_ids:
                    self._release_req_slots_if_not_swapped(rid)

            if is_prefill and all(
                getattr(req.status, "name", "") not in ("PENDING", "PREFILLING", "WAITING")
                and int(getattr(req, "_resume_prefill_until", 0)) == 0
                for req in reqs
            ):
                is_prefill = False

        planned = time.perf_counter() if trace is not None else 0.0
        proactive_wb_bytes = self._proactive_writeback()
        if trace is not None:
            finished = time.perf_counter()
            running_pages = sum(len(getattr(r, "page_table", ())) for r in getattr(self._scheduler, "running_reqs", ()))
            scheduled_ids = {id(r) for r in reqs}
            idle_count = sum(
                1
                for attr in ("running_reqs", "waiting_reqs")
                for r in getattr(self._scheduler, attr, ())
                if id(r) not in scheduled_ids and getattr(r, "page_table", ())
            )
            trace(
                {
                    "step": self._step,
                    "scheduled": len(reqs),
                    "idle_requests": idle_count,
                    "is_prefill": is_prefill,
                    "sync_us": (synced - started) * 1e6,
                    "schedule_us": (scheduled - synced) * 1e6,
                    "release_us": 0.0,
                    "plan_us": (planned - scheduled) * 1e6,
                    "incremental_liveness": self._incremental_free,
                    "copy_us": (finished - planned) * 1e6,
                    "total_us": (finished - started) * 1e6,
                    "writeback_segments": 0,
                    "prefetch_segments": swap_in_segments,
                    "evict_pages": 0,
                    "writeback_bytes": self._step_swap_out_bytes + proactive_wb_bytes,
                    "prefetch_bytes": swap_in_bytes,
                    "evict_bytes": 0,
                    "demand_pages": running_pages,
                    "shortfall_pages": 0,
                    "host_slots_free": self.num_free_host_slots,
                    "swap_out_count": self._step_swap_out_count,
                    "swap_in_count": swap_in_count,
                    "swap_out_bytes": self._step_swap_out_bytes,
                    "swap_in_bytes": swap_in_bytes,
                    "swap_out_saved_bytes": self._step_swap_out_saved_bytes,
                    "proactive_wb_bytes": proactive_wb_bytes,
                }
            )
            self._step += 1
        return reqs, is_prefill

    def install(self):
        self._scheduler.schedule = self.schedule
        self._scheduler.preempt = self._preempt

        abort = getattr(self._scheduler, "abort_request", None)
        if callable(abort):

            def abort_and_release(req_id: int):
                result = abort(req_id)
                if result:
                    self._release_req_slots(req_id)
                return result

            self._scheduler.abort_request = abort_and_release

        manager = getattr(self._scheduler, "kv_cache_manager", None)
        free = getattr(manager, "free", None)
        if free is not None:

            def free_and_release(req):
                result = free(req)
                if req.req_id not in self._swapping_req_ids and req.req_id not in self._swapped:
                    self._release_req_slots(req.req_id)
                elif getattr(getattr(req, "status", None), "name", "") in ("FINISHED", "COMPLETED", "ABORTED"):
                    self._release_req_slots(req.req_id)
                return result

            manager.free = free_and_release
            self._incremental_free = True
        return self.engine

    def __getattr__(self, name: str):
        return getattr(self.engine, name)
