"""B3 Tiered GPU<->DRAM KV cache with C++ L2PrefixStore, fast allocate, and MultiBD lookahead."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence

import numpy as np

import diffulex_ctrl_core as core
from .diffulex_offload import _fast_contiguous_in_cache_blocks


@dataclass
class _PrefetchedReq:
    req_id: int
    page_map: dict[int, int]  # relative page index -> pre-allocated GPU physical page id
    hashes: dict[int, int]
    gpu_pages: list[int] = field(default_factory=list)


class DiffulexTieredKvHook:
    """Extends Diffulex L1 GPU prefix cache with Host DRAM L2 storage and lookahead prefetch."""

    def __init__(
        self,
        engine: Any,
        *,
        host_slots: int,
        page_size: int,
        page_bytes: int,
        gpu_layers: Sequence[tuple[Any, Any]] = (),
        host_layers: Sequence[tuple[Any, Any]] = (),
        copy_stream: Any | None = None,
        unified_gpu_kv: Any | None = None,
        unified_host_kv: Any | None = None,
        staging_pages: int = 32,
        enable_lookahead: bool = False,
        lookahead_headroom_pages: int | None = None,
        enable_fast_allocate: bool = True,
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
        self.host_slots = int(host_slots)
        self.page_size = int(page_size)
        self.page_bytes = int(page_bytes)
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
            staging_shape = (
                cap,
                unified_gpu_kv.shape[0],
                unified_gpu_kv.shape[1],
                *unified_gpu_kv.shape[3:],
            )
            self._staging = torch.empty(
                staging_shape,
                dtype=unified_gpu_kv.dtype,
                device=unified_gpu_kv.device,
            )

        if copy_stream is None and (self.gpu_layers or self._unified_gpu_kv is not None):
            from .runtime import KvCopyStream

            copy_stream = KvCopyStream()
        self.copy_stream = copy_stream

        self.l2_store = core.L2PrefixStore(self.host_slots, self.page_size)
        self.enable_lookahead = bool(enable_lookahead)
        self.lookahead_headroom_pages = (
            int(lookahead_headroom_pages) if lookahead_headroom_pages is not None else None
        )
        self.enable_fast_allocate = bool(enable_fast_allocate)
        self.trace = trace
        self._step = 0

        self._prefetched: dict[int, _PrefetchedReq] = {}
        self._admitted_in_step: set[int] = set()
        self._admitted_l1_pages: dict[int, int] = {}
        self._admitted_lookahead_pages: dict[int, int] = {}

        self._step_allocate_us = 0.0
        self._step_l1_hit_pages = 0
        self._step_l2_wb_bytes = 0
        self._step_lookahead_hit_pages = 0
        self._step_lookahead_reclaimed_pages = 0

        self._orig_can_allocate = None
        self._orig_allocate = None
        self._orig_can_append = None
        self._orig_free = None
        self._orig_preempt = None

    @staticmethod
    def _segments_array(rows: list[tuple[int, int, int, int]]) -> np.ndarray:
        if not rows:
            return np.empty((0, 4), dtype=np.int32)
        return np.asarray(rows, dtype=np.int32)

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

    @staticmethod
    def _in_cache_prefix_len(req: Any) -> int:
        fast_blocks = _fast_contiguous_in_cache_blocks(req)
        if fast_blocks is not None:
            return fast_blocks * int(req.block_size)
        return int(getattr(req, "contiguous_in_cache_prefix_len", 0))

    def synchronize(self) -> None:
        if self.copy_stream is not None:
            self.copy_stream.synchronize()

    def _claim_free_page(self, manager: Any, page_id: int) -> Any:
        """Allocate a known-free physical page in O(1) when it is the queue head."""
        page = manager.pages[page_id]
        assert page.ref_count == 0
        if page.hash != -1 and manager.hash_to_page_id.get(page.hash) == page_id:
            del manager.hash_to_page_id[page.hash]
        page.reset()
        free_ids = manager.free_page_ids
        if free_ids and free_ids[0] == page_id:
            free_ids.popleft()
        else:
            free_ids.remove(page_id)
        manager.used_page_ids.add(page_id)
        return page

    def _drop_prefetched_req(self, req_id: int) -> None:
        manager = getattr(self._scheduler, "kv_cache_manager", None)
        pref = self._prefetched.pop(req_id, None)
        if manager is None or pref is None:
            return
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        for pid in pref.gpu_pages:
            page = manager.pages[pid]
            page.ref_count = 0
            if page.hash != -1 and manager.hash_to_page_id.get(page.hash) == pid:
                del manager.hash_to_page_id[page.hash]
            page.hash = -1
            page.token_ids = []
            manager.used_page_ids.discard(pid)
            manager.free_page_ids.append(pid)
        self._step_lookahead_reclaimed_pages += len(pref.gpu_pages)

    def _reclaim_prefetched(
        self,
        needed_free: int,
        *,
        exclude_req_id: int | None = None,
    ) -> None:
        manager = getattr(self._scheduler, "kv_cache_manager", None)
        if manager is None or not self._prefetched:
            return
        if len(manager.free_page_ids) >= needed_free:
            return
        candidates = [rid for rid in self._prefetched if rid != exclude_req_id]
        if not candidates:
            return
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        for rid in candidates:
            pref = self._prefetched.pop(rid, None)
            if pref is None:
                continue
            for pid in pref.gpu_pages:
                page = manager.pages[pid]
                page.ref_count = 0
                if page.hash != -1 and manager.hash_to_page_id.get(page.hash) == pid:
                    del manager.hash_to_page_id[page.hash]
                page.hash = -1
                page.token_ids = []
                manager.used_page_ids.discard(pid)
                manager.free_page_ids.append(pid)
            self._step_lookahead_reclaimed_pages += len(pref.gpu_pages)
            if len(manager.free_page_ids) >= needed_free:
                break

    def _fast_can_allocate(self, req: Any) -> bool:
        manager = self._scheduler.kv_cache_manager
        pref = self._prefetched.get(req.req_id)
        held = len(pref.gpu_pages) if pref is not None else 0
        needed = max(0, int(req.num_pages) - held)
        if len(manager.free_page_ids) < needed and self._prefetched:
            self._reclaim_prefetched(needed, exclude_req_id=req.req_id)
        return len(manager.free_page_ids) >= needed

    def _fast_allocate(self, req: Any) -> None:
        manager = self._scheduler.kv_cache_manager
        assert not req.page_table
        started = time.perf_counter()
        pref = self._prefetched.pop(req.req_id, None)
        page_size = manager.page_size
        enable_prefix = bool(manager.enable_prefix_caching)
        pages = manager.pages
        hash_to_page = manager.hash_to_page_id
        free_ids = manager.free_page_ids
        used_ids = manager.used_page_ids

        # Recompute exact L1/Lookahead delta accounting: reclaiming other prefetched
        # entries before grabbing free pages guarantees sufficient physical pages.
        needed_new = int(req.num_pages) - (len(pref.gpu_pages) if pref is not None else 0)
        if needed_new > len(free_ids):
            self._reclaim_prefetched(needed_new)

        req.page_cache_missed.clear()
        req.num_cached_tokens = 0
        hashes = self.l2_store.hash_token_pages(req.token_ids) if (enable_prefix or pref is not None) else []
        cache_miss = False
        l1_hit_pages = 0
        lookahead_hit_pages = 0

        for i in range(int(req.num_pages)):
            token_ids = req.token_ids[i * page_size : (i + 1) * page_size]
            h = int(hashes[i]) if i < len(hashes) else -1

            if pref is not None and i in pref.page_map and not cache_miss:
                page_id = pref.page_map[i]
                page = pages[page_id]
                req.page_cache_missed.append(False)
                req.num_cached_tokens += page_size
                lookahead_hit_pages += 1
                if h != -1:
                    page.update(h, token_ids)
                    if enable_prefix:
                        hash_to_page[h] = page_id
                req.page_table.append(page_id)
                continue

            page_id = hash_to_page.get(h, -1) if (enable_prefix and h != -1 and not cache_miss) else -1
            if (
                page_id == -1
                or pages[page_id].hash != h
                or pages[page_id].token_ids != token_ids
            ):
                cache_miss = True
            req.page_cache_missed.append(cache_miss)

            if cache_miss:
                if pref is not None and i in pref.page_map:
                    # A prior L1 hole prevented contiguous prefix reuse; keep physical page.
                    page_id = pref.page_map[i]
                    page = pages[page_id]
                    page.reset()
                else:
                    page_id = free_ids[0]
                    page = self._claim_free_page(manager, page_id)
            else:
                req.num_cached_tokens += page_size
                l1_hit_pages += 1
                if page_id in used_ids:
                    page = pages[page_id]
                    page.ref_count += 1
                else:
                    page = self._claim_free_page(manager, page_id)

            if h != -1:
                page.update(h, token_ids)
            if enable_prefix and h != -1:
                hash_to_page[h] = page_id
            req.page_table.append(page_id)

        self._admitted_in_step.add(req.req_id)
        self._admitted_l1_pages[req.req_id] = l1_hit_pages
        if lookahead_hit_pages > 0:
            self._admitted_lookahead_pages[req.req_id] = lookahead_hit_pages
        self._step_l1_hit_pages += l1_hit_pages
        self._step_lookahead_hit_pages += lookahead_hit_pages
        self._step_allocate_us += (time.perf_counter() - started) * 1e6

    def _wrapped_allocate(self, req: Any) -> Any:
        if self.enable_fast_allocate:
            return self._fast_allocate(req)
        started = time.perf_counter()
        result = self._orig_allocate(req)
        l1_hit_pages = int(getattr(req, "num_cached_tokens", 0)) // self.page_size
        self._admitted_in_step.add(req.req_id)
        self._admitted_l1_pages[req.req_id] = l1_hit_pages
        self._step_l1_hit_pages += l1_hit_pages
        self._step_allocate_us += (time.perf_counter() - started) * 1e6
        return result

    def _wrapped_can_append(self, req: Any) -> bool:
        if not self._orig_can_append(req):
            manager = self._scheduler.kv_cache_manager
            needed = max(0, req.num_pages_with_seq_len(req.cache_len) - len(req.page_table))
            self._reclaim_prefetched(needed)
            return self._orig_can_append(req)
        return True

    def _wrapped_free(self, req: Any) -> Any:
        manager = self._scheduler.kv_cache_manager
        in_cache_len = self._in_cache_prefix_len(req)
        num_full_pages = min(len(getattr(req, "page_table", ())), in_cache_len // self.page_size)
        if num_full_pages > 0 and self.copy_stream is not None:
            ins = self.l2_store.reserve_insert(req.token_ids, num_full_pages)
            if ins.page_indices:
                d2h_rows = [
                    (int(req.page_table[idx]), 0, self.page_size, int(slot))
                    for idx, slot in zip(ins.page_indices, ins.host_slots)
                ]
                slots_to_commit = [int(slot) for slot in ins.host_slots]
                self._submit_d2h(
                    self._segments_array(d2h_rows),
                    wait_compute_first=True,
                    block_compute_after=True,
                    on_complete=lambda slots=slots_to_commit: self.l2_store.commit_insert(slots),
                )
                self._step_l2_wb_bytes += len(ins.page_indices) * self.page_bytes
        return self._orig_free(req)

    def _mark_blocks_cached(self, req: Any, cached_tokens: int) -> None:
        block_size = int(req.block_size)
        cached_blocks = min(cached_tokens // block_size, len(req.dllm_blocks))
        for block_id in range(cached_blocks):
            req.dllm_blocks[block_id].in_cache()

    def _maybe_promote_full_prompt_to_decoding(self, req: Any, cached_tokens: int) -> None:
        prefix_len = int(getattr(req, "prefix_len", 0))
        if cached_tokens != prefix_len or prefix_len <= 0 or getattr(req, "is_padded", False):
            return
        status_cls = type(req.status)
        decoding_status = getattr(status_cls, "DECODING", req.status)
        history = list(getattr(req, "status_history", ()))
        if not history or history[-1] != decoding_status:
            history.append(decoding_status)
        req.status_history = history
        req.status = decoding_status
        req._resume_prefill_until = 0

    def _restore_admitted_l2(self, reqs: Sequence[Any]) -> tuple[int, int, int, int]:
        manager = self._scheduler.kv_cache_manager
        l2_hit_pages = 0
        l2_miss_pages = 0
        l2_restore_bytes = 0
        h2d_rows: list[tuple[int, int, int, int]] = []
        slots_to_unpin: list[int] = []
        needs_wait_lookahead = False

        for req in reqs:
            if req.req_id not in self._admitted_in_step:
                continue
            prefix_full_pages = int(getattr(req, "prefix_len", len(req.token_ids))) // self.page_size
            l1_pages = self._admitted_l1_pages.get(req.req_id, 0)
            la_pages = self._admitted_lookahead_pages.get(req.req_id, 0)
            already_gpu_pages = l1_pages + la_pages
            if la_pages > 0:
                needs_wait_lookahead = True
                cached_tokens = already_gpu_pages * self.page_size
                self._mark_blocks_cached(req, cached_tokens)
                self._maybe_promote_full_prompt_to_decoding(req, cached_tokens)
                continue

            if prefix_full_pages <= already_gpu_pages or self.copy_stream is None:
                continue

            hit = self.l2_store.match_prefix(
                req.token_ids[: prefix_full_pages * self.page_size],
                pin_hits=True,
            )
            if hit.matched_pages <= already_gpu_pages:
                if hit.host_slots:
                    self.l2_store.unpin(hit.host_slots)
                l2_miss_pages += prefix_full_pages - already_gpu_pages
                continue

            if already_gpu_pages > 0:
                self.l2_store.unpin(hit.host_slots[:already_gpu_pages])

            for page_idx in range(already_gpu_pages, hit.matched_pages):
                slot = int(hit.host_slots[page_idx])
                pid = int(req.page_table[page_idx])
                h2d_rows.append((slot, 0, self.page_size, pid))
                slots_to_unpin.append(slot)
                l2_hit_pages += 1
                l2_restore_bytes += self.page_bytes
                if page_idx < len(req.page_cache_missed):
                    req.page_cache_missed[page_idx] = False
                if getattr(manager, "enable_prefix_caching", False):
                    h = int(hit.hashes[page_idx])
                    page_tokens = req.token_ids[page_idx * self.page_size : (page_idx + 1) * self.page_size]
                    manager.pages[pid].update(h, page_tokens)
                    manager.hash_to_page_id[h] = pid

            cached_tokens = hit.matched_pages * self.page_size
            req.num_cached_tokens = max(int(getattr(req, "num_cached_tokens", 0)), cached_tokens)
            self._mark_blocks_cached(req, cached_tokens)
            self._maybe_promote_full_prompt_to_decoding(req, cached_tokens)
            l2_miss_pages += max(0, prefix_full_pages - hit.matched_pages)

        if h2d_rows:
            self._submit_h2d(
                self._segments_array(h2d_rows),
                block_compute_after=True,
                on_complete=lambda slots=slots_to_unpin: self.l2_store.unpin(slots),
            )
        elif needs_wait_lookahead and self.copy_stream is not None:
            self.copy_stream.wait_compute()

        return l2_hit_pages, l2_miss_pages, l2_restore_bytes, len(h2d_rows)

    def _launch_lookahead_prefetch(self) -> int:
        if not self.enable_lookahead or self.copy_stream is None:
            return 0
        running = getattr(self._scheduler, "running_reqs", ())
        waiting = getattr(self._scheduler, "waiting_reqs", ())
        if not running or not waiting:
            return 0

        next_req = waiting[0]
        if next_req.req_id in self._prefetched or getattr(next_req, "page_table", ()):
            return 0

        prefix_full_pages = int(getattr(next_req, "prefix_len", len(next_req.token_ids))) // self.page_size
        if prefix_full_pages <= 0:
            return 0

        hit = self.l2_store.match_prefix(
            next_req.token_ids[: prefix_full_pages * self.page_size],
            pin_hits=True,
        )
        if hit.matched_pages <= 0:
            if hit.host_slots:
                self.l2_store.unpin(hit.host_slots)
            return 0

        manager = self._scheduler.kv_cache_manager
        enable_prefix = bool(getattr(manager, "enable_prefix_caching", False))
        l1_pages = 0
        if enable_prefix:
            for idx in range(hit.matched_pages):
                h = int(hit.hashes[idx])
                pid = manager.hash_to_page_id.get(h, -1)
                page_tokens = next_req.token_ids[idx * self.page_size : (idx + 1) * self.page_size]
                if (
                    pid != -1
                    and manager.pages[pid].hash == h
                    and manager.pages[pid].token_ids == page_tokens
                ):
                    l1_pages += 1
                else:
                    break

        need_h2d = hit.matched_pages - l1_pages
        headroom = (
            self.lookahead_headroom_pages
            if self.lookahead_headroom_pages is not None
            else max(8, len(running) * 2)
        )
        if need_h2d <= 0 or len(manager.free_page_ids) < need_h2d + headroom:
            self.l2_store.unpin(hit.host_slots)
            return 0

        if l1_pages > 0:
            self.l2_store.unpin(hit.host_slots[:l1_pages])

        page_map: dict[int, int] = {}
        hashes_map: dict[int, int] = {}
        gpu_pages: list[int] = []
        h2d_rows: list[tuple[int, int, int, int]] = []
        slots_to_unpin: list[int] = []

        for page_idx in range(l1_pages, hit.matched_pages):
            pid = manager.free_page_ids[0]
            self._claim_free_page(manager, pid)
            slot = int(hit.host_slots[page_idx])
            page_map[page_idx] = pid
            hashes_map[page_idx] = int(hit.hashes[page_idx])
            gpu_pages.append(pid)
            h2d_rows.append((slot, 0, self.page_size, pid))
            slots_to_unpin.append(slot)

        self._prefetched[next_req.req_id] = _PrefetchedReq(
            req_id=next_req.req_id,
            page_map=page_map,
            hashes=hashes_map,
            gpu_pages=gpu_pages,
        )
        self._submit_h2d(
            self._segments_array(h2d_rows),
            block_compute_after=False,
            on_complete=lambda slots=slots_to_unpin: self.l2_store.unpin(slots),
        )
        return need_h2d * self.page_bytes

    def schedule(self):
        trace = self.trace
        started = time.perf_counter() if trace is not None else 0.0
        self._admitted_in_step.clear()
        self._admitted_l1_pages.clear()
        self._admitted_lookahead_pages.clear()
        self._step_allocate_us = 0.0
        self._step_l1_hit_pages = 0
        self._step_l2_wb_bytes = 0
        self._step_lookahead_hit_pages = 0
        self._step_lookahead_reclaimed_pages = 0

        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        synced = time.perf_counter() if trace is not None else 0.0

        reqs, is_prefill = self._engine_schedule()
        scheduled = time.perf_counter() if trace is not None else 0.0

        l2_hit_pages, l2_miss_pages, l2_restore_bytes, h2d_segs = self._restore_admitted_l2(reqs)
        if is_prefill and reqs and all(
            getattr(req.status, "name", "") not in ("PENDING", "PREFILLING", "WAITING")
            and int(getattr(req, "_resume_prefill_until", 0)) == 0
            for req in reqs
        ):
            is_prefill = False

        planned = time.perf_counter() if trace is not None else 0.0
        lookahead_prefetch_bytes = self._launch_lookahead_prefetch()

        if trace is not None:
            finished = time.perf_counter()
            trace(
                {
                    "step": self._step,
                    "scheduled": len(reqs),
                    "idle_requests": 0,
                    "is_prefill": is_prefill,
                    "sync_us": (synced - started) * 1e6,
                    "schedule_us": (scheduled - synced) * 1e6,
                    "release_us": 0.0,
                    "plan_us": (planned - scheduled) * 1e6,
                    "incremental_liveness": True,
                    "copy_us": (finished - planned) * 1e6,
                    "total_us": (finished - started) * 1e6,
                    "writeback_segments": 0,
                    "prefetch_segments": h2d_segs,
                    "evict_pages": 0,
                    "writeback_bytes": self._step_l2_wb_bytes,
                    "prefetch_bytes": l2_restore_bytes + lookahead_prefetch_bytes,
                    "evict_bytes": 0,
                    "demand_pages": sum(len(getattr(r, "page_table", ())) for r in reqs),
                    "shortfall_pages": 0,
                    "host_slots_free": self.l2_store.num_free_slots(),
                    "allocate_us": self._step_allocate_us,
                    "l1_hit_pages": self._step_l1_hit_pages,
                    "l2_hit_pages": l2_hit_pages,
                    "l2_miss_pages": l2_miss_pages,
                    "l2_restore_bytes": l2_restore_bytes,
                    "l2_writeback_bytes": self._step_l2_wb_bytes,
                    "lookahead_hit_pages": self._step_lookahead_hit_pages,
                    "lookahead_prefetch_bytes": lookahead_prefetch_bytes,
                    "lookahead_reclaimed_pages": self._step_lookahead_reclaimed_pages,
                    "l2_valid_pages": self.l2_store.num_valid_pages(),
                    "l2_pinned_slots": self.l2_store.num_pinned_slots(),
                }
            )
            self._step += 1
        return reqs, is_prefill

    def install(self):
        self._scheduler.schedule = self.schedule
        manager = getattr(self._scheduler, "kv_cache_manager", None)
        if manager is not None:
            self._orig_can_allocate = manager.can_allocate
            self._orig_allocate = manager.allocate
            self._orig_can_append = manager.can_append
            self._orig_free = manager.free
            manager.can_allocate = self._fast_can_allocate
            manager.allocate = self._wrapped_allocate
            manager.can_append = self._wrapped_can_append
            manager.free = self._wrapped_free

        orig_preempt = getattr(self._scheduler, "preempt", None)
        if callable(orig_preempt):
            self._orig_preempt = orig_preempt

            def preempt_and_reclaim(req):
                self._reclaim_prefetched(10**9)
                return orig_preempt(req)

            self._scheduler.preempt = preempt_and_reclaim

        abort = getattr(self._scheduler, "abort_request", None)
        if callable(abort):

            def abort_and_reclaim(req_id: int):
                if req_id in self._prefetched:
                    self._drop_prefetched_req(req_id)
                return abort(req_id)

            self._scheduler.abort_request = abort_and_reclaim
        return self.engine

    def __getattr__(self, name: str):
        return getattr(self.engine, name)
