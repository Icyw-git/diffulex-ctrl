from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("DIFFULEX_CTRL_BUILD_DIR", ROOT / "build"))
sys.path.insert(0, str(BUILD / "python"))
sys.path.insert(0, str(ROOT / "python"))

import diffulex_ctrl as dc  # noqa: E402


def make_config() -> dc.EngineConfig:
    config = dc.EngineConfig()
    config.block_size = 4
    config.buffer_size = 4
    config.page_size = 8
    config.num_pages = 64
    config.host_slots = 32
    config.enable_prefix_caching = True
    config.mask_token_id = 99
    config.eos_token_id = -1
    config.max_model_len = 256
    config.max_num_reqs = 8
    config.max_num_batched_tokens = 1024
    config.thresholds.add_block_threshold = 0.5
    config.thresholds.semi_complete_threshold = 0.5
    config.thresholds.accept_threshold = 0.5
    config.thresholds.token_stability_threshold = 0.0
    return config


def fill_active_blocks(req: dc.Request, step: int) -> dc.StepOutput:
    output = dc.StepOutput()
    update = dc.RequestUpdate(req.id)
    tokens = req.tokens

    for block in req.blocks:
        if block.status != "ACTIVE":
            continue
        block_update = dc.BlockUpdate(block.id)
        rel_ids = []
        new_tokens = []
        for rel in range(block.editable_start, block.block_size):
            if tokens[block.start + rel] == 99:
                rel_ids.append(rel)
                new_tokens.append(1000 + step * 100 + block.id * 10 + rel)
        block_update.rel_ids = rel_ids
        block_update.tokens = new_tokens
        block_update.has_state = True
        block_update.committable = True
        block_update.same_token_ratio = 1.0
        block_update.all_confident = True
        update.add(block_update)

    output.add(update)
    return output


def test_engine_views_and_lifecycle() -> None:
    config = make_config()
    plan_config = dc.KvPlanConfig()
    plan_config.page_size = config.page_size
    plan_config.bytes_per_token = 128
    engine = dc.Engine(config, plan_config)

    params = dc.SamplingParams()
    params.max_tokens = 32
    req = engine.add_request(0, list(range(1, 17)), params)

    batch = engine.schedule()
    assert len(batch) == 1
    assert batch.is_prefill
    assert req.status == "PENDING"
    batch.reqs[0].step()

    plan = engine.plan(batch, 10)
    assert plan.input_ids.dtype == np.int32
    assert plan.input_ids.shape == (16,)
    assert plan.input_ids.flags.owndata is False
    assert plan.positions.shape == (16,)
    assert plan.slot_mapping.shape == (16,)
    assert plan.is_prefill.dtype == np.uint8
    assert plan.is_prefill.tolist() == [1]
    assert plan.page_tables.shape == (1, plan.page_table_cols)
    assert plan.page_tables.flags.owndata is False
    assert plan.writeback_segments.shape == (0, 4)
    assert plan.prefetch_segments.shape == (0, 4)
    saved = plan.input_ids

    engine.postprocess(batch, fill_active_blocks(req, 0))

    plan = engine.plan(batch, 10)
    assert plan.writeback_segments.shape == (2, 4)
    assert plan.writeback_segments.flags.owndata is False
    assert plan.writeback_bytes == 2 * config.page_size * plan_config.bytes_per_token
    engine.complete_transfers()
    assert engine.num_free_host_slots() == config.host_slots - 2

    del plan
    gc.collect()
    assert int(saved[0]) == 1

    pages = req.page_table
    assert engine.abort(req.id)
    assert req.is_finished()
    assert engine.num_free_host_slots() == config.host_slots
    assert pages


class _FakeAttnMetadata:
    def __init__(self):
        self.kwargs = None

    def init_multi_block(self, **kwargs):
        self.kwargs = kwargs


class _FakeStepBatchRunner:
    page_size = 8
    block_size = 4
    is_prefix_full = False
    config = SimpleNamespace(buffer_size=4, kv_cache_layout="unified")

    def __init__(self):
        self.metadata = _FakeAttnMetadata()
        self.set_kwargs = None

    def _ensure_runtime_static_buffers(
        self, *, token_capacity, req_capacity, page_capacity
    ):
        import torch

        return {
            "input_ids": torch.empty(token_capacity, dtype=torch.int64),
            "positions": torch.empty(token_capacity, dtype=torch.int64),
            "slot_mapping": torch.empty(token_capacity, dtype=torch.int32),
            "context_lens": torch.empty(req_capacity, dtype=torch.int32),
            "cu_seqlens_q": torch.empty(req_capacity + 1, dtype=torch.int32),
            "cu_seqlens_k": torch.empty(req_capacity + 1, dtype=torch.int32),
            "valid_slices": torch.empty(req_capacity, dtype=torch.int32),
            "status_table": torch.empty(req_capacity, dtype=torch.int32),
            "prefix_lens": torch.empty(req_capacity, dtype=torch.int32),
            "padded_prefix_lens": torch.empty(req_capacity, dtype=torch.int32),
            "page_tables": torch.empty(
                req_capacity, page_capacity, dtype=torch.int32
            ),
        }

    def _get_runtime_host_buffer(self, name, shape, dtype):
        import torch

        return torch.empty(shape, dtype=dtype, device="cpu")

    def set_attn_metadata(self, **kwargs):
        self.set_kwargs = kwargs

    def fetch_attn_metadata(self):
        return self.metadata


def test_step_batch_adapter_prepares_runner() -> None:
    import torch

    config = make_config()
    plan_config = dc.KvPlanConfig()
    plan_config.page_size = config.page_size
    plan_config.bytes_per_token = 128
    engine = dc.Engine(config, plan_config)

    params = dc.SamplingParams()
    params.max_tokens = 32
    engine.add_request(0, list(range(1, 17)), params)
    batch = engine.schedule()
    batch.reqs[0].step()
    step_batch = engine.plan(batch, 10)

    runner = _FakeStepBatchRunner()
    input_ids, positions = dc.prepare_from_step_batch(runner, step_batch)

    assert input_ids.dtype == torch.int64
    assert input_ids.tolist() == step_batch.input_ids.tolist()
    assert positions.tolist() == step_batch.positions.tolist()
    assert runner.set_kwargs["is_prefill"] == [True]
    assert runner.set_kwargs["need_kv_cache_store"] is True
    assert runner.set_kwargs["max_seqlen_q"] == int(step_batch.max_seqlen_q)
    assert runner.set_kwargs["max_seqlen_k"] == int(step_batch.max_seqlen_k)
    assert (
        runner.set_kwargs["context_lens"].tolist()
        == step_batch.context_lens.tolist()
    )
    assert (
        runner.set_kwargs["page_tables"].tolist()
        == step_batch.page_tables.tolist()
    )
    assert (
        runner.metadata.kwargs["valid_slices"].tolist()
        == step_batch.valid_slices.tolist()
    )
    assert (
        runner.metadata.kwargs["status_table"].tolist()
        == step_batch.status_table.tolist()
    )
    assert (
        runner.metadata.kwargs["prefix_lens"].tolist()
        == step_batch.prefix_lens.tolist()
    )


def test_runtime_coalescing_and_cpu_copy() -> None:
    from diffulex_ctrl.runtime import KvCopyStream, _coalesce

    segments = np.array([[0, 0, 8, 0], [1, 0, 8, 1], [3, 2, 5, 2]], dtype=np.int32)
    spans = _coalesce(segments, 8)
    assert len(spans) == 2
    assert spans[0].pages == 2
    assert spans[1].begin == 2 and spans[1].end == 5

    try:
        import torch
    except ImportError:
        return

    class WritebackPlan:
        writeback_segments = np.array([[0, 0, 8, 0], [1, 0, 8, 1]], dtype=np.int32)
        prefetch_segments = np.empty((0, 4), dtype=np.int32)

    class PrefetchPlan:
        writeback_segments = np.empty((0, 4), dtype=np.int32)
        prefetch_segments = np.array([[0, 0, 8, 2]], dtype=np.int32)

    gpu_kv = torch.arange(24, dtype=torch.int32).reshape(3, 8)
    host_kv = torch.full((3, 8), -1, dtype=torch.int32)
    completed = []
    stream = KvCopyStream()
    stream.submit(WritebackPlan(), gpu_kv, host_kv, lambda: completed.append(True))
    stream.synchronize()
    assert completed == [True]
    assert torch.equal(host_kv[:2], gpu_kv[:2])

    gpu_kv.zero_()
    stream.submit(PrefetchPlan(), gpu_kv, host_kv)
    stream.synchronize()
    assert torch.equal(gpu_kv[2], host_kv[0])


def test_sample_output_translation() -> None:
    output = SimpleNamespace(
        true_local_ids_map={"7": {"0": [1, 3]}},
        accepted_ids_map={"7": {"0": [0, 1]}},
        sampled_tokens_map={"7": {"0": [11, 12]}},
        block_writes_map={"7": {"0": {4: 99}}},
        block_state_map={
            "7": {
                "0": {
                    "committable": True,
                    "same_as_previous": False,
                    "same_token_ratio": 0.75,
                    "all_confident": True,
                }
            },
            "8": {"1": {"committable": False}},
        },
    )

    step_output = dc.sample_output_to_step_output(output)
    assert [update.req_id for update in step_output.requests] == [7, 8]
    block = step_output.requests[0].blocks[0]
    assert block.block_id == 0
    assert block.rel_ids == [1, 3]
    assert block.tokens == [11, 12]
    assert block.rewrites == [(4, 99)]
    assert block.has_state
    assert block.committable
    assert block.same_token_ratio == 0.75
    assert block.all_confident
    assert step_output.requests[1].blocks[0].block_id == 1
    assert not step_output.requests[1].blocks[0].committable


def test_control_plane_run_model() -> None:
    config = make_config()
    plan_config = dc.KvPlanConfig()
    plan_config.page_size = config.page_size
    plan_config.bytes_per_token = 128
    engine = dc.Engine(config, plan_config)
    plane = dc.ControlPlane(engine, vram_budget_pages=10)

    params = dc.SamplingParams()
    params.max_tokens = 32
    req = plane.add_request(0, list(range(1, 17)), params)
    step, output = plane.run_model(
        lambda batch, plan: dc.StepOutput()
    )
    assert len(step.batch) == 1
    assert step.plan.input_ids.shape == (16,)
    assert step.plan.demand_pages == 2
    assert step.plan.shortfall_pages == 0
    assert step.plan.evict_pages.shape == (0,)
    assert isinstance(output, dc.StepOutput)
    assert not plane.is_finished()
    assert plane.abort(req.id)
    assert plane.is_finished()


def test_control_plane_completes_without_copy_stream() -> None:
    class FakeEngine:
        def __init__(self):
            self.completed = 0

        def schedule(self):
            return SimpleNamespace(reqs=[])

        def plan(self, batch, budget):
            return SimpleNamespace(
                prefetch_segments=np.empty((0, 4), dtype=np.int32)
            )

        def postprocess(self, batch, output):
            return None

        def complete_transfers(self):
            self.completed += 1

    engine = FakeEngine()
    plane = dc.ControlPlane(engine, vram_budget_pages=4)
    plane.run_model(lambda batch, plan: dc.StepOutput())
    assert engine.completed == 1


def test_control_plane_rejects_unrunnable_prefetch() -> None:
    class FakeEngine:
        def schedule(self):
            return SimpleNamespace(reqs=[])

        def plan(self, batch, budget):
            return SimpleNamespace(
                prefetch_segments=np.array([[0, 0, 8, 0]], dtype=np.int32)
            )

        def complete_transfers(self):
            raise AssertionError("prefetch cannot complete without a copy path")

    plane = dc.ControlPlane(FakeEngine(), vram_budget_pages=4)
    try:
        plane.schedule()
    except RuntimeError as error:
        assert "prefetch" in str(error)
    else:
        raise AssertionError("expected RuntimeError")


def test_control_plane_step_batch_runner_loop() -> None:
    config = make_config()
    plan_config = dc.KvPlanConfig()
    plan_config.page_size = config.page_size
    plan_config.bytes_per_token = 128
    engine = dc.Engine(config, plan_config)
    plane = dc.ControlPlane(engine, vram_budget_pages=10)
    runner = _FakeStepBatchRunner()

    params = dc.SamplingParams()
    params.max_tokens = 32
    req = plane.add_request(0, list(range(1, 17)), params)

    steps = 0

    def run(batch, plan):
        nonlocal steps
        input_ids, positions = dc.prepare_from_step_batch(runner, plan)
        assert input_ids.shape[0] == plan.input_ids.shape[0]
        assert positions.shape[0] == plan.positions.shape[0]
        output = dc.StepOutput()
        for active in batch.reqs:
            for update in fill_active_blocks(active, steps).requests:
                output.add(update)
        steps += 1
        return output

    while not plane.is_finished() and steps < 32:
        plane.run_model(run)

    assert plane.is_finished()
    assert req.is_finished()
    assert steps < 32


def test_control_plane_kv_copy_loop() -> None:
    try:
        import torch
    except ImportError:
        return

    config = make_config()
    plan_config = dc.KvPlanConfig()
    plan_config.page_size = config.page_size
    plan_config.bytes_per_token = 128
    engine = dc.Engine(config, plan_config)
    gpu_kv = torch.arange(
        config.num_pages * config.page_size * 2, dtype=torch.int32
    ).reshape(config.num_pages, config.page_size, 2)
    host_kv = torch.full(
        (config.host_slots, config.page_size, 2), -1, dtype=torch.int32
    )
    plane = dc.ControlPlane(
        engine,
        vram_budget_pages=10,
        copy_stream=dc.KvCopyStream(),
        gpu_kv=gpu_kv,
        host_kv=host_kv,
    )

    params = dc.SamplingParams()
    params.max_tokens = 32
    plane.add_request(0, list(range(1, 17)), params)

    steps = 0
    copied = False

    def run(batch, plan):
        nonlocal steps
        output = dc.StepOutput()
        for active in batch.reqs:
            for update in fill_active_blocks(active, steps).requests:
                output.add(update)
        steps += 1
        return output

    while not plane.is_finished() and steps < 32:
        step, _ = plane.run_model(run)
        for page, begin, end, slot in step.plan.writeback_segments.tolist():
            assert torch.equal(host_kv[slot, begin:end], gpu_kv[page, begin:end])
            copied = True

    assert copied
    assert plane.is_finished()


def test_kv_offload_sidecar() -> None:
    request = SimpleNamespace(
        block_size=4,
        cache_len=32,
        page_table=[0, 1, 2, 3],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(8)],
    )
    offload = dc.DiffulexKvOffload(
        num_pages=64,
        page_size=8,
        host_slots=32,
        bytes_per_token=128,
    )
    plan = offload.plan([request], 10)
    assert plan.writeback_segments.shape == (4, 4)
    assert plan.writeback_bytes == 4 * 8 * 128
    assert plan.demand_pages == 4
    assert plan.shortfall_pages == 0
    offload.complete()
    assert offload.num_free_host_slots == 28

    plan = offload.plan([request], 2)
    assert plan.evict_pages.shape == (0,)
    assert plan.shortfall_pages == 2
    offload.complete()

    idle = SimpleNamespace(
        block_size=4,
        cache_len=32,
        page_table=[4, 5, 6, 7],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(8)],
    )
    plan = offload.plan([request], 4, idle=[idle])
    assert plan.evict_pages.tolist() == [4, 5, 6, 7]
    offload.complete()

    plan = offload.plan([idle], 4)
    assert plan.prefetch_segments.shape == (4, 4)


def test_submit_layers_and_kv_views() -> None:
    try:
        import torch
    except ImportError:
        return

    class Plan:
        writeback_segments = np.array([[0, 0, 8, 0], [1, 0, 8, 1]], dtype=np.int32)
        prefetch_segments = np.empty((0, 4), dtype=np.int32)

    first = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    second = first + 100
    host_first = torch.full((2, 8), -1, dtype=torch.int32)
    host_second = torch.full((2, 8), -1, dtype=torch.int32)
    stream = dc.KvCopyStream()
    stream.submit_layers(
        Plan(),
        [(first, host_first), (second, host_second)],
    )
    stream.synchronize()
    assert torch.equal(host_first, first)
    assert torch.equal(host_second, second)

    class Runner:
        kv_cache = torch.zeros(2, 2, 3, 8, 2, 4)

    layers = dc.canonical_kv_layers(Runner())
    assert len(layers) == 2
    assert layers[0][0].shape == (3, 8, 2, 4)
    host_layers = dc.allocate_host_layers(layers, 5)
    assert host_layers[0][0].shape == (5, 8, 2, 4)

    class DistinctRunner:
        k_cache = torch.zeros(2, 3, 2, 2, 8, 2)
        v_cache = torch.zeros(2, 3, 2, 4, 8)

    distinct_layers = dc.canonical_kv_layers(DistinctRunner())
    assert len(distinct_layers) == 2
    assert distinct_layers[0][0].shape == (3, 8, 2, 2, 2)
    assert distinct_layers[0][1].shape == (3, 8, 2, 4)


def test_offload_hook_install() -> None:
    class FakeScheduler:
        def __init__(self):
            self.steps = 0

        def schedule(self):
            self.steps += 1
            return [], False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    engine = FakeEngine()
    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=8,
        bytes_per_token=128,
    )
    hook = dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[],
        host_layers=[],
    )
    hook.install()
    assert engine.step() == ([], False)
    assert engine.scheduler.steps == 1


def test_offload_hook_transfers() -> None:
    request = SimpleNamespace(
        block_size=4,
        cache_len=32,
        page_table=[0, 1, 2, 3],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(8)],
    )

    class FakeScheduler:
        def schedule(self):
            return [request], False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    class FakeStream:
        def __init__(self):
            self.synchronized = 0
            self.submitted = 0
            self.waited = 0
            self.plan = None

        def synchronize(self):
            self.synchronized += 1

        def submit_layers(self, plan, layers, on_complete=None):
            self.submitted += 1
            self.plan = plan
            if on_complete is not None:
                on_complete()

        def wait_compute(self):
            self.waited += 1

    offload = dc.DiffulexKvOffload(
        num_pages=64,
        page_size=8,
        host_slots=32,
        bytes_per_token=128,
    )
    stream = FakeStream()
    engine = FakeEngine()
    hook = dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=10,
        gpu_layers=[],
        host_layers=[],
        copy_stream=stream,
    )
    hook.install()

    assert engine.step() == ([request], False)
    assert stream.synchronized == 1
    assert stream.submitted == 1
    assert stream.waited == 1
    assert stream.plan.writeback_segments.shape == (4, 4)
    assert offload.num_free_host_slots == 28

    assert engine.step() == ([request], False)
    assert stream.synchronized == 2
    assert stream.submitted == 2
    assert stream.plan.writeback_segments.shape == (0, 4)
    assert offload.num_free_host_slots == 28


def test_offload_hook_plans_before_run() -> None:
    events = []
    request = SimpleNamespace(
        block_size=4,
        cache_len=8,
        page_table=[0],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(2)],
    )

    class FakeScheduler:
        def schedule(self):
            events.append("schedule")
            return [request], False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            reqs, is_prefill = self.scheduler.schedule()
            events.append("run")
            return reqs, is_prefill

    class FakeStream:
        def synchronize(self):
            events.append("sync")

        def submit_layers(self, plan, layers, on_complete=None):
            events.append("submit")
            if on_complete is not None:
                on_complete()

        def wait_compute(self):
            events.append("wait")

    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=8,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[],
        host_layers=[],
        copy_stream=FakeStream(),
    ).install()

    engine.step()
    assert events == ["sync", "schedule", "submit", "wait", "run"]


def test_offload_hook_plans_idle_pages() -> None:
    active = SimpleNamespace(
        req_id=1,
        block_size=4,
        cache_len=16,
        page_table=[0, 1],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(4)],
    )
    idle = SimpleNamespace(
        req_id=2,
        block_size=4,
        cache_len=16,
        page_table=[2, 3],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(4)],
    )

    class FakeScheduler:
        def __init__(self):
            self.running_reqs = [active, idle]
            self.waiting_reqs = []
            self.next_reqs = [active]

        def schedule(self):
            return self.next_reqs, False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=8,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    hook = dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=2,
        gpu_layers=[],
        host_layers=[],
    )
    hook.install()

    engine.step()
    assert hook.last_plan.evict_pages.tolist() == [2, 3]

    engine.scheduler.next_reqs = [idle]
    engine.step()
    assert hook.last_plan.prefetch_segments.shape == (2, 4)


def test_offload_hook_sync_copies_without_stream() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        return

    request = SimpleNamespace(
        block_size=4,
        cache_len=8,
        page_table=[0],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(2)],
    )

    class FakeScheduler:
        def schedule(self):
            return [request], False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    gpu_k = torch.arange(8, dtype=torch.int32).reshape(1, 8)
    gpu_v = gpu_k + 100
    host_k = torch.full_like(gpu_k, -1)
    host_v = torch.full_like(gpu_v, -1)
    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=8,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[(gpu_k, gpu_v)],
        host_layers=[(host_k, host_v)],
    ).install()

    engine.step()
    assert torch.equal(host_k, gpu_k)
    assert torch.equal(host_v, gpu_v)


def test_offload_hook_releases_finished_pages() -> None:
    request = SimpleNamespace(
        block_size=4,
        cache_len=16,
        page_table=[0, 1],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(4)],
    )

    class FakeScheduler:
        def __init__(self):
            self.running_reqs = [request]

        def schedule(self):
            return ([request] if self.running_reqs else []), False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=2,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[],
        host_layers=[],
    ).install()

    engine.step()
    assert offload.num_free_host_slots == 0

    engine.scheduler.running_reqs = []
    engine.step()
    assert offload.num_free_host_slots == 2


def test_offload_hook_keeps_shared_pages_alive() -> None:
    def request(page_table):
        return SimpleNamespace(
            block_size=4,
            cache_len=16,
            page_table=page_table,
            dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(4)],
        )

    first = request([0, 1])
    second = request([1, 2])

    class FakeScheduler:
        def __init__(self):
            self.running_reqs = [first, second]
            self.waiting_reqs = []

        def schedule(self):
            return list(self.running_reqs), False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=3,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[],
        host_layers=[],
    ).install()

    engine.step()
    assert offload.num_free_host_slots == 0

    engine.scheduler.running_reqs = [second]
    engine.step()
    assert offload.num_free_host_slots == 1

    engine.scheduler.running_reqs = []
    engine.step()
    assert offload.num_free_host_slots == 3


def test_offload_invalidates_reused_page() -> None:
    request = SimpleNamespace(
        block_size=4,
        cache_len=8,
        page_table=[0],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(2)],
    )

    class FakeManager:
        def __init__(self):
            self.freed = []
            self.pages = [SimpleNamespace(ref_count=0) for _ in range(8)]

        def free(self, req):
            self.freed.append(list(req.page_table))
            req.page_table.clear()

    class FakeScheduler:
        def __init__(self):
            self.running_reqs = []
            self.waiting_reqs = []
            self.kv_cache_manager = FakeManager()

        def schedule(self):
            return [], False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=2,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[],
        host_layers=[],
    ).install()

    plan = offload.plan([], 0, idle=[request])
    assert plan.evict_pages.tolist() == [0]

    engine.scheduler.kv_cache_manager.free(request)
    assert engine.scheduler.kv_cache_manager.freed == [[0]]
    assert offload.num_free_host_slots == 2
    offload.complete()

    reused = SimpleNamespace(
        block_size=4,
        cache_len=8,
        page_table=[0],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(2)],
    )
    plan = offload.plan([reused], 1)
    assert plan.writeback_segments.shape == (1, 4)
    assert plan.prefetch_segments.shape == (0, 4)

    def fail_release(_):
        raise AssertionError("incremental free path must not scan live pages")

    offload.release_unseen = fail_release
    engine.step()


def test_offload_free_keeps_shared_page() -> None:
    def request(page_table):
        return SimpleNamespace(
            block_size=4,
            cache_len=16,
            page_table=page_table,
            dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(4)],
        )

    first = request([0, 1])
    second = request([1, 2])

    class FakeManager:
        def __init__(self):
            self.pages = [SimpleNamespace(ref_count=0) for _ in range(8)]
            self.pages[0].ref_count = 1
            self.pages[1].ref_count = 2
            self.pages[2].ref_count = 1
            self.freed = []

        def free(self, req):
            pages = list(req.page_table)
            for page in pages:
                self.pages[page].ref_count -= 1
            self.freed.append(pages)
            req.page_table.clear()

    class FakeScheduler:
        def __init__(self):
            self.running_reqs = []
            self.waiting_reqs = []
            self.kv_cache_manager = FakeManager()

        def schedule(self):
            return [], False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=3,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[],
        host_layers=[],
    ).install()

    plan = offload.plan([first, second], 8)
    assert plan.writeback_segments.shape == (3, 4)
    offload.complete()
    assert offload.num_free_host_slots == 0

    engine.scheduler.kv_cache_manager.free(first)
    assert offload.num_free_host_slots == 1

    engine.scheduler.kv_cache_manager.free(second)
    assert offload.num_free_host_slots == 3


def test_offload_hook_traces_steps() -> None:
    request = SimpleNamespace(
        block_size=4,
        cache_len=16,
        page_table=[0, 1],
        dllm_blocks=[SimpleNamespace(is_in_cache=True) for _ in range(4)],
    )

    class FakeScheduler:
        def schedule(self):
            return [request], False

    class FakeEngine:
        def __init__(self):
            self.scheduler = FakeScheduler()

        def step(self):
            return self.scheduler.schedule()

    records = []
    offload = dc.DiffulexKvOffload(
        num_pages=8,
        page_size=8,
        host_slots=2,
        bytes_per_token=128,
    )
    engine = FakeEngine()
    dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=8,
        gpu_layers=[],
        host_layers=[],
        trace=records.append,
    ).install()

    engine.step()
    assert len(records) == 1
    record = records[0]
    assert record["step"] == 0
    assert record["scheduled"] == 1
    assert record["is_prefill"] is False
    assert record["writeback_segments"] == 2
    assert record["prefetch_segments"] == 0
    assert record["host_slots_free"] == 0
    assert record["incremental_liveness"] is False
    assert record["release_us"] >= 0.0
    assert record["plan_us"] >= 0.0


def test_request_view_fast_path_matches_full_scan() -> None:
    blocks = [
        SimpleNamespace(block_id=0, is_in_cache=True),
        SimpleNamespace(block_id=1, is_in_cache=True),
        SimpleNamespace(block_id=2, is_in_cache=False),
        SimpleNamespace(block_id=3, is_in_cache=False),
    ]
    req = SimpleNamespace(
        block_size=4,
        cache_len=8,
        page_table=[0, 1],
        dllm_blocks=blocks,
        dllm_block_buffer=SimpleNamespace(dllm_blocks=blocks[2:]),
        _resume_prefill_until=0,
    )
    view = dc.request_view(req)
    assert list(view.block_in_cache) == [1, 1, 0, 0]

    # When resuming prefill rebuild, fall back to full block scan.
    blocks[1].is_in_cache = False
    req._resume_prefill_until = 8
    fallback_view = dc.request_view(req)
    assert list(fallback_view.block_in_cache) == [1, 0, 0, 0]


def test_swap_hook_b2_and_b2p_zero_recompute() -> None:
    try:
        import torch
    except ImportError:
        return
    from enum import Enum

    class ReqStatus(Enum):
        WAITING = 0
        PENDING = 1
        PREFILLING = 2
        DECODING = 3
        FINISHED = 4
        ABORTED = 5

    class BlockStatus(Enum):
        ACTIVE = 0
        TO_CACHE = 1
        IN_CACHE = 2
        DUMMY = 3

    class FakeBlock:
        def __init__(self, block_id: int, status: BlockStatus):
            self.block_id = block_id
            self.status = status

        @property
        def is_in_cache(self) -> bool:
            return self.status == BlockStatus.IN_CACHE

    class FakeReq:
        def __init__(self, req_id: int, statuses: list[BlockStatus], in_cache_len: int):
            self.req_id = req_id
            self.block_size = 2
            self.cache_len = in_cache_len
            self.contiguous_in_cache_prefix_len = in_cache_len
            self.num_cached_tokens = 0
            self._resume_prefill_until = 0
            self.page_table: list[int] = []
            self.dllm_blocks = [FakeBlock(i, st) for i, st in enumerate(statuses)]
            first_tail = sum(1 for st in statuses if st == BlockStatus.IN_CACHE)
            self.dllm_block_buffer = SimpleNamespace(dllm_blocks=self.dllm_blocks[first_tail:])
            self.status = ReqStatus.DECODING
            self.status_history = [ReqStatus.WAITING, ReqStatus.PENDING, ReqStatus.PREFILLING, ReqStatus.DECODING]

        def preempt(self):
            self._resume_prefill_until = self.contiguous_in_cache_prefix_len
            for block in self.dllm_blocks:
                if block.is_in_cache:
                    block.status = BlockStatus.TO_CACHE
            self.status = ReqStatus.WAITING

    class FakeManager:
        def __init__(self, num_pages: int, gpu_kv):
            self.pages = [SimpleNamespace(ref_count=0) for _ in range(num_pages)]
            self.free_page_ids = list(range(num_pages))
            self.gpu_kv = gpu_kv

        def allocate(self, req: FakeReq, n_pages: int):
            for _ in range(n_pages):
                pid = self.free_page_ids.pop(0)
                self.pages[pid].ref_count = 1
                req.page_table.append(pid)

        def free(self, req: FakeReq):
            for pid in req.page_table:
                self.pages[pid].ref_count = 0
                self.free_page_ids.append(pid)
                self.gpu_kv[pid].fill_(-999)
            req.page_table.clear()

    class FakeScheduler:
        def __init__(self, num_pages: int, gpu_kv):
            self.kv_cache_manager = FakeManager(num_pages, gpu_kv)
            self.running_reqs: list[FakeReq] = []
            self.waiting_reqs: list[FakeReq] = []
            self.admit_pages = 2

        def schedule(self):
            if self.waiting_reqs:
                req = self.waiting_reqs.pop(0)
                self.kv_cache_manager.allocate(req, self.admit_pages)
                req.status = ReqStatus.PENDING
                self.running_reqs.append(req)
                return [req], True
            return list(self.running_reqs), False

        def preempt(self, req: FakeReq):
            req.preempt()
            self.kv_cache_manager.free(req)
            if req in self.running_reqs:
                self.running_reqs.remove(req)
            self.waiting_reqs.insert(0, req)

        def abort_request(self, req_id: int) -> bool:
            for pool in (self.waiting_reqs, self.running_reqs):
                for req in list(pool):
                    if req.req_id == req_id:
                        pool.remove(req)
                        req.status = ReqStatus.ABORTED
                        if req.page_table:
                            self.kv_cache_manager.free(req)
                        return True
            return False

    class FakeEngine:
        def __init__(self, num_pages: int, gpu_kv):
            self.scheduler = FakeScheduler(num_pages, gpu_kv)
            self.config = SimpleNamespace(num_pages=num_pages)

    # 1) Case B2 (writeback_watermark=0.0): partial page swap-out/in with page relocation
    gpu_kv = torch.zeros((6, 4, 2, 2), dtype=torch.int32)
    host_kv = torch.full((4, 4, 2, 2), -1, dtype=torch.int32)
    engine = FakeEngine(6, gpu_kv)
    req0 = FakeReq(10, [BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.ACTIVE], 4)
    req1 = FakeReq(11, [BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.ACTIVE, BlockStatus.DUMMY], 6)
    engine.scheduler.kv_cache_manager.allocate(req0, 2)  # pages 0, 1
    engine.scheduler.kv_cache_manager.allocate(req1, 2)  # pages 2, 3
    engine.scheduler.running_reqs = [req0, req1]
    gpu_kv[2] = torch.arange(16, dtype=torch.int32).reshape(4, 2, 2) + 100
    gpu_kv[3, :2] = torch.arange(8, dtype=torch.int32).reshape(2, 2, 2) + 200
    expected_p0 = gpu_kv[2].clone()
    expected_p1 = gpu_kv[3, :2].clone()

    traces: list[dict[str, object]] = []
    hook = dc.DiffulexKvSwapHook(
        engine,
        host_slots=4,
        page_size=4,
        page_bytes=64,
        gpu_layers=[(gpu_kv, gpu_kv)],
        host_layers=[(host_kv, host_kv)],
        copy_stream=dc.KvCopyStream(),
        writeback_watermark=0.0,
        trace=traces.append,
    )
    hook.install()

    engine.scheduler.schedule()
    assert traces[-1]["proactive_wb_bytes"] == 0
    assert hook.num_free_host_slots == 4

    engine.scheduler.preempt(req1)
    assert req1.status == ReqStatus.WAITING
    assert hook.num_free_host_slots == 2
    # Consume [4, 5] and [2, 3], then release [4, 5] so req1 relocates to [4, 5].
    dummy1 = FakeReq(98, [BlockStatus.ACTIVE], 0)
    dummy2 = FakeReq(99, [BlockStatus.ACTIVE], 0)
    engine.scheduler.kv_cache_manager.allocate(dummy1, 2)
    engine.scheduler.kv_cache_manager.allocate(dummy2, 2)
    assert dummy1.page_table == [4, 5]
    assert dummy2.page_table == [2, 3]
    engine.scheduler.kv_cache_manager.free(dummy1)

    admitted, is_prefill = engine.scheduler.schedule()
    assert admitted == [req1]
    assert is_prefill is False
    assert req1.page_table == [4, 5]
    assert req1.status == ReqStatus.DECODING
    assert req1._resume_prefill_until == 0
    assert req1.num_cached_tokens == 6
    assert [b.status for b in req1.dllm_blocks[:3]] == [BlockStatus.IN_CACHE] * 3
    hook.copy_stream.synchronize()
    assert torch.equal(gpu_kv[4], expected_p0)
    assert torch.equal(gpu_kv[5, :2], expected_p1)
    assert hook.num_free_host_slots == 4

    engine.scheduler.kv_cache_manager.free(req1)
    assert hook.num_free_host_slots == 4

    # 2) Case B2p (writeback_watermark=0.5): proactive tail writeback saves D2H bytes on preempt
    gpu_kv.zero_()
    host_kv.fill_(-1)
    class FakeScheduler2(FakeScheduler):
        def __init__(self, num_pages: int, gpu_kv):
            super().__init__(num_pages, gpu_kv)
            self.trigger_preempt = False

        def schedule(self):
            if self.trigger_preempt:
                self.trigger_preempt = False
                self.preempt(self.running_reqs[-1])
                req = self.waiting_reqs.pop(0)
                self.kv_cache_manager.allocate(req, self.admit_pages)
                req.status = ReqStatus.PENDING
                self.running_reqs.append(req)
                return [req], True
            return super().schedule()

    engine2 = SimpleNamespace(
        scheduler=FakeScheduler2(6, gpu_kv),
        config=SimpleNamespace(num_pages=6),
    )
    req_a = FakeReq(20, [BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.ACTIVE], 4)
    req_b = FakeReq(21, [BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.ACTIVE, BlockStatus.DUMMY], 6)
    engine2.scheduler.kv_cache_manager.allocate(req_a, 3)  # pages 0, 1, 2
    engine2.scheduler.kv_cache_manager.allocate(req_b, 2)  # pages 3, 4 (1/6 free <= 0.5)
    engine2.scheduler.running_reqs = [req_a, req_b]
    gpu_kv[3] = torch.arange(16, dtype=torch.int32).reshape(4, 2, 2) + 300
    gpu_kv[4, :2] = torch.arange(8, dtype=torch.int32).reshape(2, 2, 2) + 400
    exp_b0 = gpu_kv[3].clone()

    traces2: list[dict[str, object]] = []
    hook2 = dc.DiffulexKvSwapHook(
        engine2,
        host_slots=4,
        page_size=4,
        page_bytes=64,
        gpu_layers=[(gpu_kv, gpu_kv)],
        host_layers=[(host_kv, host_kv)],
        copy_stream=dc.KvCopyStream(),
        writeback_watermark=0.5,
        trace=traces2.append,
    )
    hook2.install()

    engine2.scheduler.schedule()
    assert traces2[-1]["proactive_wb_bytes"] == 6 * 16
    # Advance req_b by 1 more committed block (tokens 6..8) before preemption.
    gpu_kv[4, 2:4] = torch.arange(8, dtype=torch.int32).reshape(2, 2, 2) + 500
    exp_b1 = gpu_kv[4].clone()
    req_b.dllm_blocks[3].status = BlockStatus.IN_CACHE
    req_b.dllm_block_buffer = SimpleNamespace(dllm_blocks=req_b.dllm_blocks[4:])
    req_b.contiguous_in_cache_prefix_len = 8

    engine2.scheduler.trigger_preempt = True
    engine2.scheduler.schedule()
    assert traces2[-1]["swap_out_count"] == 1
    assert traces2[-1]["swap_out_saved_bytes"] == 6 * 16
    assert traces2[-1]["swap_out_bytes"] == 2 * 16
    assert req_b.page_table == [5, 3]
    hook2.copy_stream.synchronize()
    assert torch.equal(gpu_kv[5], exp_b0)
    assert torch.equal(gpu_kv[3], exp_b1)
    # B2p keeps host slots for repeat-preempt reuse, so 2nd preempt copies 0 bytes.
    assert hook2.num_free_host_slots == 2
    engine2.scheduler.trigger_preempt = True
    engine2.scheduler.schedule()
    assert traces2[-1]["swap_out_count"] == 1
    assert traces2[-1]["swap_out_bytes"] == 0
    assert traces2[-1]["swap_out_saved_bytes"] == 8 * 16
    assert engine2.scheduler.abort_request(req_b.req_id) is True
    assert hook2.num_free_host_slots == 4
    engine2.scheduler.kv_cache_manager.free(req_a)
    assert hook2.num_free_host_slots == 4

    # 3) Case Fallback: insufficient host slots falls back cleanly to vanilla preempt
    hook_small = dc.DiffulexKvSwapHook(
        FakeEngine(4, gpu_kv),
        host_slots=1,
        page_size=4,
        page_bytes=64,
        gpu_layers=[(gpu_kv, gpu_kv)],
        host_layers=[(host_kv, host_kv)],
        copy_stream=dc.KvCopyStream(),
        writeback_watermark=0.0,
    )
    hook_small.install()
    req_fb = FakeReq(30, [BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.IN_CACHE, BlockStatus.ACTIVE], 6)
    hook_small._scheduler.kv_cache_manager.allocate(req_fb, 2)
    hook_small._scheduler.preempt(req_fb)
    assert req_fb.status == ReqStatus.WAITING
    assert req_fb._resume_prefill_until == 6
    assert hook_small.num_free_host_slots == 1


def test_unified_swap_hook_reversed_and_fragmented_pages() -> None:
    try:
        import torch
    except ImportError:
        return
    from enum import Enum

    class ReqStatus(Enum):
        WAITING = 0
        PENDING = 1
        PREFILLING = 2
        DECODING = 3
        FINISHED = 4

    class BlockStatus(Enum):
        ACTIVE = 0
        TO_CACHE = 1
        IN_CACHE = 2
        DUMMY = 3

    class UnifiedManager:
        def __init__(self, num_pages: int, gpu_kv):
            self.pages = [SimpleNamespace(ref_count=0) for _ in range(num_pages)]
            self.free_page_ids = list(range(num_pages))
            self.gpu_kv = gpu_kv

        def allocate(self, req, n_pages: int):
            for _ in range(n_pages):
                pid = self.free_page_ids.pop(0)
                self.pages[pid].ref_count = 1
                req.page_table.append(pid)

        def free(self, req):
            # Mirror Diffulex KVCacheManager.free(): push freed pages in reverse order.
            for pid in reversed(req.page_table):
                self.pages[pid].ref_count = 0
                self.free_page_ids.append(pid)
                self.gpu_kv[:, :, pid].fill_(-555)
            req.page_table.clear()

    class UnifiedScheduler:
        def __init__(self, num_pages: int, gpu_kv):
            self.kv_cache_manager = UnifiedManager(num_pages, gpu_kv)
            self.running_reqs = []
            self.waiting_reqs = []

        def schedule(self):
            if self.waiting_reqs:
                req = self.waiting_reqs.pop(0)
                self.kv_cache_manager.allocate(req, 5)
                req.status = ReqStatus.PENDING
                self.running_reqs.append(req)
                return [req], True
            return list(self.running_reqs), False

        def preempt(self, req):
            req._resume_prefill_until = req.contiguous_in_cache_prefix_len
            for b in req.dllm_blocks:
                if b.status == BlockStatus.IN_CACHE:
                    b.status = BlockStatus.TO_CACHE
            self.kv_cache_manager.free(req)
            if req in self.running_reqs:
                self.running_reqs.remove(req)
            req.status = ReqStatus.WAITING
            self.waiting_reqs.insert(0, req)

    gpu_kv = torch.zeros((2, 4, 10, 4, 2, 2), dtype=torch.int32)
    host_kv = dc.allocate_unified_host_kv(gpu_kv, host_slots=8)
    sched = UnifiedScheduler(10, gpu_kv)
    engine = SimpleNamespace(scheduler=sched, config=SimpleNamespace(num_pages=10))

    # 9 blocks * 2 tokens = 18 tokens -> 4 full pages + 1 partial page (2 tokens).
    blocks = [
        SimpleNamespace(block_id=i, status=BlockStatus.IN_CACHE, is_in_cache=True)
        for i in range(9)
    ] + [SimpleNamespace(block_id=9, status=BlockStatus.ACTIVE, is_in_cache=False)]
    req = SimpleNamespace(
        req_id=42,
        block_size=2,
        cache_len=18,
        contiguous_in_cache_prefix_len=18,
        num_cached_tokens=0,
        _resume_prefill_until=0,
        page_table=[],
        dllm_blocks=blocks,
        dllm_block_buffer=SimpleNamespace(dllm_blocks=blocks[9:]),
        status=ReqStatus.DECODING,
        status_history=[ReqStatus.WAITING, ReqStatus.PENDING, ReqStatus.PREFILLING, ReqStatus.DECODING],
    )
    other = SimpleNamespace(req_id=43, page_table=[])
    sched.kv_cache_manager.allocate(other, 3)  # pages 0, 1, 2
    sched.kv_cache_manager.allocate(req, 5)    # pages 3, 4, 5, 6, 7
    sched.running_reqs = [other, req]
    for p in range(5):
        pid = req.page_table[p]
        valid = 2 if p == 4 else 4
        gpu_kv[:, :, pid, :valid] = (
            torch.arange(2 * 4 * valid * 2 * 2, dtype=torch.int32).reshape(2, 4, valid, 2, 2)
            + (p + 1) * 1000
        )
    expected = [gpu_kv[:, :, pid, : (2 if p == 4 else 4)].clone() for p, pid in enumerate(req.page_table)]

    hook = dc.DiffulexKvSwapHook(
        engine,
        host_slots=8,
        page_size=4,
        page_bytes=2 * 4 * 4 * 2 * 2 * 4,
        gpu_layers=[],
        host_layers=[],
        copy_stream=dc.KvCopyStream(),
        writeback_watermark=0.0,
        unified_gpu_kv=gpu_kv,
        unified_host_kv=host_kv,
        staging_pages=2,  # force multi-chunk staging (5 pages -> chunks 2+2 + 1 partial)
    )
    hook.install()

    sched.preempt(req)
    assert hook.num_free_host_slots == 3
    # Allocate 2 pages ([8, 9]) to `filler`, leaving descending/scattered free pages [7, 6, 5, 4, 3].
    filler = SimpleNamespace(req_id=44, page_table=[])
    sched.kv_cache_manager.allocate(filler, 2)
    admitted, is_prefill = sched.schedule()
    assert admitted == [req] and is_prefill is False
    # Reversed + non-monotonic physical page IDs: [7, 6, 5, 4, 3]
    assert req.page_table == [7, 6, 5, 4, 3]
    hook.copy_stream.synchronize()
    for p, pid in enumerate(req.page_table):
        valid = 2 if p == 4 else 4
        assert torch.equal(gpu_kv[:, :, pid, :valid], expected[p])
    assert hook.num_free_host_slots == 8


def test_l2_prefix_store_cpp() -> None:
    store = dc.L2PrefixStore(3, 4)
    seq_a = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    hashes = store.hash_token_pages(seq_a)
    assert len(hashes) == 2

    ins_a = store.reserve_insert(seq_a, 2)
    assert ins_a.page_indices == [0, 1]
    assert store.num_pinned_slots() == 2
    store.commit_insert(ins_a.host_slots)
    assert store.num_valid_pages() == 2
    assert store.num_free_slots() == 1
    assert store.num_pinned_slots() == 0

    hit = store.match_prefix(seq_a, pin_hits=True)
    assert hit.matched_pages == 2
    assert store.num_pinned_slots() == 2

    seq_b = [11, 12, 13, 14, 15, 16, 17, 18]
    ins_b = store.reserve_insert(seq_b, 2)
    assert len(ins_b.page_indices) == 1  # only 1 unpinned slot left
    store.commit_insert(ins_b.host_slots)

    store.unpin(hit.host_slots)
    assert store.num_pinned_slots() == 0
    # Touch seq_a so seq_b becomes LRU victim when seq_c arrives.
    assert store.match_prefix(seq_a, pin_hits=False).matched_pages == 2
    ins_c = store.reserve_insert([21, 22, 23, 24], 1)
    assert ins_c.evicted == 1
    store.commit_insert(ins_c.host_slots)
    assert store.match_prefix(seq_b, pin_hits=False).matched_pages == 0
    assert store.match_prefix(seq_a, pin_hits=False).matched_pages == 2
    assert store.hit_pages() > 0


def test_tiered_kv_hook_l2_and_lookahead() -> None:
    try:
        import torch
    except ImportError:
        return
    from collections import deque
    from enum import Enum

    class ReqStatus(Enum):
        WAITING = 0
        PENDING = 1
        PREFILLING = 2
        DECODING = 3
        FINISHED = 4

    class BlockStatus(Enum):
        ACTIVE = 0
        TO_CACHE = 1
        IN_CACHE = 2
        DUMMY = 3

    class Page:
        def __init__(self, pid: int):
            self.page_id = pid
            self.ref_count = 0
            self.hash = -1
            self.token_ids: list[int] = []

        def update(self, h: int, toks: list[int]):
            self.hash = h
            self.token_ids = list(toks)

        def reset(self):
            self.ref_count = 1
            self.hash = -1
            self.token_ids = []

    class Manager:
        def __init__(self, num_pages: int, page_size: int, gpu_kv):
            self.page_size = page_size
            self.enable_prefix_caching = True
            self.pages = [Page(i) for i in range(num_pages)]
            self.hash_to_page_id: dict[int, int] = {}
            self.free_page_ids = deque(range(num_pages))
            self.used_page_ids: set[int] = set()
            self.gpu_kv = gpu_kv

        def _allocate_page(self, pid: int) -> Page:
            p = self.pages[pid]
            if p.hash != -1 and self.hash_to_page_id.get(p.hash) == pid:
                del self.hash_to_page_id[p.hash]
            p.reset()
            self.free_page_ids.remove(pid)
            self.used_page_ids.add(pid)
            return p

        def can_allocate(self, req) -> bool:
            return len(self.free_page_ids) >= req.num_pages

        def can_append(self, req) -> bool:
            return len(self.free_page_ids) >= 0

        def allocate(self, req) -> None:
            raise AssertionError("fast_allocate should handle allocate()")

        def free(self, req) -> None:
            for pid in reversed(req.page_table):
                p = self.pages[pid]
                p.ref_count -= 1
                if p.ref_count == 0:
                    self.used_page_ids.remove(pid)
                    self.free_page_ids.append(pid)
                    self.gpu_kv[:, :, pid].fill_(-888)
            req.page_table.clear()

    class Block:
        def __init__(self, bid: int, status: BlockStatus):
            self.block_id = bid
            self.status = status

        @property
        def is_in_cache(self) -> bool:
            return self.status == BlockStatus.IN_CACHE

        def in_cache(self):
            self.status = BlockStatus.IN_CACHE

    def make_req(req_id: int, prefix_tokens: list[int], total_tokens: list[int], page_size: int = 4, block_size: int = 2):
        n_blocks = len(prefix_tokens) // block_size
        blocks = [Block(i, BlockStatus.ACTIVE) for i in range(n_blocks + 1)]
        num_pages = (len(total_tokens) + page_size - 1) // page_size
        return SimpleNamespace(
            req_id=req_id,
            token_ids=list(total_tokens),
            prefix_len=len(prefix_tokens),
            is_padded=False,
            block_size=block_size,
            page_size=page_size,
            num_pages=num_pages,
            page=lambda idx, toks=total_tokens, ps=page_size: toks[idx * ps : (idx + 1) * ps],
            page_table=[],
            page_cache_missed=[],
            num_cached_tokens=0,
            _resume_prefill_until=0,
            dllm_blocks=blocks,
            dllm_block_buffer=SimpleNamespace(dllm_blocks=blocks[n_blocks:]),
            status=ReqStatus.WAITING,
            status_history=[ReqStatus.WAITING],
            contiguous_in_cache_prefix_len=0,
            cache_len=0,
            num_pages_with_seq_len=lambda sl, ps=page_size: (sl + ps - 1) // ps,
        )

    class Sched:
        def __init__(self, manager: Manager):
            self.kv_cache_manager = manager
            self.running_reqs = []
            self.waiting_reqs = []
            self.max_num_reqs = 10

        def schedule(self):
            scheduled = []
            while (
                self.waiting_reqs
                and len(self.running_reqs) < self.max_num_reqs
                and self.kv_cache_manager.can_allocate(self.waiting_reqs[0])
            ):
                req = self.waiting_reqs.pop(0)
                self.kv_cache_manager.allocate(req)
                req.status = ReqStatus.PENDING
                req.status_history.append(ReqStatus.PENDING)
                self.running_reqs.append(req)
                scheduled.append(req)
            if scheduled:
                return scheduled, True
            return list(self.running_reqs), False

    gpu_kv = torch.zeros((2, 2, 10, 4, 2, 2), dtype=torch.int32)
    host_kv = dc.allocate_unified_host_kv(gpu_kv, host_slots=8)
    mgr = Manager(10, 4, gpu_kv)
    sched = Sched(mgr)
    engine = SimpleNamespace(scheduler=sched, config=SimpleNamespace(num_pages=10))
    traces: list[dict[str, object]] = []
    hook = dc.DiffulexTieredKvHook(
        engine,
        host_slots=8,
        page_size=4,
        page_bytes=2 * 2 * 4 * 2 * 2 * 4,
        unified_gpu_kv=gpu_kv,
        unified_host_kv=host_kv,
        copy_stream=dc.KvCopyStream(),
        staging_pages=2,
        enable_lookahead=True,
        lookahead_headroom_pages=2,
        trace=traces.append,
    )
    hook.install()

    # Turn 1: req1 (3 pages = 12 tokens), populate GPU KV, commit blocks, free -> writes L2.
    toks1 = list(range(100, 112))
    req1 = make_req(1, toks1, toks1 + [99, 99])
    sched.waiting_reqs.append(req1)
    sched.schedule()
    for p, pid in enumerate(req1.page_table[:3]):
        gpu_kv[:, :, pid] = (
            torch.arange(2 * 2 * 4 * 2 * 2, dtype=torch.int32).reshape(2, 2, 4, 2, 2) + (p + 1) * 100
        )
    exp_req1 = [gpu_kv[:, :, pid].clone() for pid in req1.page_table[:3]]
    for b in req1.dllm_blocks[:6]:
        b.in_cache()
    req1.contiguous_in_cache_prefix_len = 12
    sched.running_reqs.remove(req1)
    mgr.free(req1)  # scrambles gpu_kv to -888 and writes to L2
    hook.synchronize()
    assert hook.l2_store.num_valid_pages() == 3

    # Evict L1 by allocating req_evict across 10 pages, then free it.
    req_ev = make_req(2, list(range(500, 540)), list(range(500, 540)))
    sched.waiting_reqs.append(req_ev)
    sched.schedule()
    sched.running_reqs.remove(req_ev)
    mgr.free(req_ev)

    # Turn 2: cap max_num_reqs=1 so req1_t2 waits while req3 decodes, triggering lookahead prefetch!
    sched.max_num_reqs = 1
    req3 = make_req(3, list(range(600, 608)), list(range(600, 608)))
    sched.waiting_reqs.append(req3)
    sched.schedule()
    # Now req3 is running; add req1_turn2 (exact 100% prefix hit on toks1 -> must promote to DECODING)
    req1_t2 = make_req(4, toks1, toks1 + [99, 99])
    sched.waiting_reqs.append(req1_t2)
    sched.schedule()  # decode step for req3 -> launches lookahead prefetch for req1_t2!
    assert traces[-1]["lookahead_prefetch_bytes"] == 3 * hook.page_bytes

    # Finish req3 so req1_t2 admits cleanly via lookahead hit!
    sched.running_reqs.remove(req3)
    mgr.free(req3)
    admitted, is_prefill = sched.schedule()
    assert admitted == [req1_t2]
    assert is_prefill is False  # 100% unpadded prompt hit promotes to DECODING
    assert req1_t2.status == ReqStatus.DECODING
    assert traces[-1]["lookahead_hit_pages"] == 3
    hook.synchronize()
    for p, pid in enumerate(req1_t2.page_table[:3]):
        assert torch.equal(gpu_kv[:, :, pid], exp_req1[p])
    assert hook.l2_store.num_pinned_slots() == 0


def main() -> int:
    test_engine_views_and_lifecycle()
    test_step_batch_adapter_prepares_runner()
    test_runtime_coalescing_and_cpu_copy()
    test_sample_output_translation()
    test_control_plane_run_model()
    test_control_plane_completes_without_copy_stream()
    test_control_plane_rejects_unrunnable_prefetch()
    test_control_plane_step_batch_runner_loop()
    test_control_plane_kv_copy_loop()
    test_kv_offload_sidecar()
    test_submit_layers_and_kv_views()
    test_offload_hook_install()
    test_offload_hook_transfers()
    test_offload_hook_plans_before_run()
    test_offload_hook_plans_idle_pages()
    test_offload_hook_sync_copies_without_stream()
    test_offload_hook_releases_finished_pages()
    test_offload_hook_keeps_shared_pages_alive()
    test_offload_invalidates_reused_page()
    test_offload_free_keeps_shared_page()
    test_offload_hook_traces_steps()
    test_request_view_fast_path_matches_full_scan()
    test_swap_hook_b2_and_b2p_zero_recompute()
    test_unified_swap_hook_reversed_and_fragmented_pages()
    test_l2_prefix_store_cpp()
    test_tiered_kv_hook_l2_and_lookahead()
    print("python bindings ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
