"""KV offload sidecar for engines that keep request state in Python.

The planner pins every page of the scheduled requests: Diffulex attention reads
the full page table, so those pages are only prefetched, never evicted. Pages of
idle requests may be evicted after a host writeback. Eviction still only updates
planner residency; Diffulex recycles physical page ids, so wiring it to the real
allocator needs a stable logical page id first.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import diffulex_ctrl_core as core


def request_view(req: Any, demanded: bool = True) -> core.KvRequestView:
    """Build the lightweight C++ planner view from a Diffulex-like request."""
    view = core.KvRequestView()
    view.block_size = int(req.block_size)
    view.cache_len = int(req.cache_len)
    view.page_table = [int(page) for page in req.page_table]
    view.block_in_cache = [1 if block.is_in_cache else 0 for block in req.dllm_blocks]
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
            pairs = [
                (gpu_tensor, host_tensor)
                for gpu_pair, host_pair in zip(self.gpu_layers, self.host_layers)
                for gpu_tensor, host_tensor in zip(gpu_pair, host_pair)
            ]
            self.copy_stream.submit_layers(
                plan,
                pairs,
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
