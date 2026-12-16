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
    assert completed == [True]
    assert torch.equal(host_kv[:2], gpu_kv[:2])

    gpu_kv.zero_()
    stream.submit(PrefetchPlan(), gpu_kv, host_kv)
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
    print("python bindings ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
