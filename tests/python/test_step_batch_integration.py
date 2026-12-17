"""Optional CPU integration check against the reference Diffulex runner.

This is separate from CTest because it imports ``refs/Diffulex`` and its
strategy modules. Run it after building the Python extension:

  DIFFULEX_CTRL_BUILD_DIR=build-m3 python tests/python/test_step_batch_integration.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("DIFFULEX_CTRL_BUILD_DIR", ROOT / "build"))
sys.path.insert(0, str(BUILD / "python"))
sys.path.insert(0, str(ROOT / "python"))

import diffulex_ctrl as dc  # noqa: E402
from parity_check import (  # noqa: E402
    OffloadOracle,
    SCENARIOS,
    make_output,
    reference_config,
    reference_modules,
)


request_module, scheduler_module, runner_module = reference_modules()
AttnMetaDataBase = runner_module.AttnMetaDataBase
Mixin = runner_module.MultiBlockModelRunnerMixin


class FakeAttn(AttnMetaDataBase):
    def init_multi_block(self, **kwargs):
        self.kwargs = kwargs


class Runner(Mixin):
    def __init__(self, config):
        self.config = config
        self.page_size = config.page_size
        self.block_size = config.block_size
        self.is_prefix_full = False
        self.mask_prefix_hole = False
        self.prefix_causal = False
        self.metadata = FakeAttn()
        self.set_calls = []

    def _cuda_graph_device(self):
        return torch.device("cpu")

    def set_attn_metadata(self, **kwargs):
        self.set_calls.append(kwargs)

    def fetch_attn_metadata(self):
        return self.metadata


def cpp_engine_config(config):
    result = dc.EngineConfig()
    result.block_size = config.block_size
    result.buffer_size = config.buffer_size
    result.page_size = config.page_size
    result.num_pages = config.num_pages
    result.host_slots = 16
    result.enable_prefix_caching = config.enable_prefix_caching
    result.mask_token_id = config.mask_token_id
    result.eos_token_id = config.eos
    result.max_model_len = config.max_model_len
    result.max_num_reqs = config.max_num_reqs
    result.max_num_batched_tokens = config.max_num_batched_tokens
    for name in (
        "add_block_threshold",
        "semi_complete_threshold",
        "accept_threshold",
        "edit_threshold",
        "remask_threshold",
        "token_stability_threshold",
    ):
        setattr(result.thresholds, name, getattr(config.decoding_thresholds, name))
    return result


def snapshot(runner, input_ids, positions):
    set_kwargs = runner.set_calls[-1]
    init_kwargs = runner.metadata.kwargs
    result = {
        "input_ids": input_ids.tolist(),
        "positions": positions.tolist(),
        "max_seqlen_q": int(set_kwargs["max_seqlen_q"]),
        "max_seqlen_k": int(set_kwargs["max_seqlen_k"]),
        "need_kv_cache_store": bool(set_kwargs["need_kv_cache_store"]),
        "is_prefill": [bool(flag) for flag in set_kwargs["is_prefill"]],
    }
    for key in (
        "cu_seqlens_q",
        "cu_seqlens_k",
        "slot_mapping",
        "context_lens",
        "page_tables",
    ):
        result[key] = set_kwargs[key].tolist()
    for key in ("valid_slices", "status_table", "prefix_lens", "padded_prefix_lens"):
        result[key] = init_kwargs[key].tolist()
    return result


def assert_snapshot_equal(reference, batch, step):
    for key, expected in reference.items():
        actual = batch[key]
        assert actual == expected, f"step {step} {key}: {actual} != {expected}"


def run_scenario(config, prompts) -> int:
    from diffulex.sampling_params import SamplingParams

    params = SamplingParams(max_tokens=24)
    scheduler = scheduler_module.MultiBDScheduler(config)
    reference_reqs = [
        request_module.MultiBDReq(prompt, params) for prompt in prompts
    ]
    for req in reference_reqs:
        req.page_size = config.page_size
        scheduler.add(req)

    plan_config = dc.KvPlanConfig()
    plan_config.page_size = config.page_size
    plan_config.bytes_per_token = 128
    engine = dc.Engine(cpp_engine_config(config), plan_config)
    cpp_params = dc.SamplingParams()
    cpp_params.max_tokens = params.max_tokens
    for req, prompt in zip(reference_reqs, prompts):
        engine.add_request(req.req_id, prompt, cpp_params)
    plane = dc.ControlPlane(engine, vram_budget_pages=10)

    reference_runner = Runner(config)
    batch_runner = Runner(config)
    step = 0
    prefill_steps = 0
    decode_steps = 0
    while not scheduler.is_finished() and step < 100:
        reference_batch, reference_prefill = scheduler.schedule()
        scheduled = plane.schedule()
        assert scheduled.batch.is_prefill == reference_prefill
        if reference_prefill:
            prefill_steps += 1
        else:
            decode_steps += 1

        for req in reference_batch:
            req.step()
            req.mark_execution_prepared()
        reference_input, reference_positions = (
            reference_runner.prepare_chunked_prefill_multi_block(reference_batch)
        )
        batch_input, batch_positions = dc.prepare_from_step_batch(
            batch_runner, scheduled.plan
        )
        assert_snapshot_equal(
            snapshot(reference_runner, reference_input, reference_positions),
            snapshot(batch_runner, batch_input, batch_positions),
            step,
        )

        output = make_output(reference_batch, step)
        plane.postprocess(scheduled, output)
        scheduler.postprocess(reference_batch, output)
        step += 1

    assert scheduler.is_finished()
    assert plane.is_finished()
    assert prefill_steps >= 1 and decode_steps >= 1
    return step


def run_sidecar(config, prompts) -> int:
    from diffulex.sampling_params import SamplingParams

    params = SamplingParams(max_tokens=24)
    scheduler = scheduler_module.MultiBDScheduler(config)
    for prompt in prompts:
        req = request_module.MultiBDReq(prompt, params)
        req.page_size = config.page_size
        scheduler.add(req)

    runner = Runner(config)
    oracle = OffloadOracle(config.num_pages, config.page_size, host_slots=16)
    budget = 10
    expected_plans = []

    def idle_reqs(batch):
        scheduled_ids = {id(req) for req in batch}
        return [
            req
            for attr in ("running_reqs", "waiting_reqs")
            for req in getattr(scheduler, attr, ())
            if id(req) not in scheduled_ids and req.page_table
        ]

    class Engine:
        def __init__(self):
            self.scheduler = scheduler
            self.steps = 0

        def step(self):
            batch, is_prefill = self.scheduler.schedule()
            expected_plans.append(oracle.plan(batch, budget, idle_reqs(batch)))
            oracle.complete()
            for req in batch:
                req.step()
                req.mark_execution_prepared()
            runner.prepare_chunked_prefill_multi_block(batch)
            self.scheduler.postprocess(batch, make_output(batch, self.steps))
            self.steps += 1
            return batch, is_prefill

    engine = Engine()
    offload = dc.DiffulexKvOffload(
        num_pages=config.num_pages,
        page_size=config.page_size,
        host_slots=16,
        bytes_per_token=128,
    )
    trace_records = []
    hook = dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=budget,
        gpu_layers=[],
        host_layers=[],
        trace=trace_records.append,
    )
    hook.install()

    step = 0
    while not scheduler.is_finished() and step < 100:
        engine.step()
        writeback, prefetch, evict, demand, shortfall = expected_plans[-1]
        plan = hook.last_plan
        assert plan.writeback_segments.tolist() == [list(item) for item in writeback]
        assert plan.prefetch_segments.tolist() == [list(item) for item in prefetch]
        assert plan.evict_pages.tolist() == list(evict)
        assert plan.demand_pages == demand
        assert plan.shortfall_pages == shortfall
        step += 1

    assert scheduler.is_finished()
    assert len(trace_records) == step
    assert trace_records[0]["step"] == 0
    assert trace_records[-1]["step"] == step - 1
    assert all(record["incremental_liveness"] for record in trace_records)
    assert all(record["release_us"] >= 0.0 for record in trace_records)
    return step


def run_real_diffulex_preempt_swap(watermark: float, *, unified: bool = False) -> int:
    from diffulex.sampling_params import SamplingParams

    config = reference_config("basic")
    config.kv_cache_layout = "unified"
    config.enable_prefix_caching = False
    config.page_size = 4
    config.block_size = 4
    config.buffer_size = 2
    config.num_pages = 13
    prompts = [list(tokens) for tokens in SCENARIOS["basic"]]
    params = SamplingParams(max_tokens=24)

    scheduler = scheduler_module.MultiBDScheduler(config)
    reqs = []
    for prompt in prompts:
        req = request_module.MultiBDReq(prompt, params)
        req.page_size = config.page_size
        scheduler.add(req)
        reqs.append(req)

    # Wrap manager.free before installing the hook so freed physical pages are scrambled,
    # proving swapped-in requests truly recover KV from host DRAM onto fresh physical pages.
    page_size = config.page_size
    if unified:
        kv_cache = torch.zeros((2, 2, config.num_pages, page_size, 2, 4), dtype=torch.int32)
        k_cache = kv_cache[0, 0]
        v_cache = kv_cache[1, 0]
    else:
        kv_cache = None
        k_cache = torch.zeros((config.num_pages, page_size, 2, 4), dtype=torch.int32)
        v_cache = torch.zeros((config.num_pages, page_size, 2, 4), dtype=torch.int32)
    orig_free = scheduler.kv_cache_manager.free

    def scramble_on_free(req):
        pages = list(req.page_table)
        result = orig_free(req)
        for pid in pages:
            if scheduler.kv_cache_manager.pages[pid].ref_count == 0:
                if kv_cache is not None:
                    kv_cache[:, :, pid].fill_(-777)
                else:
                    k_cache[pid].fill_(-777)
                    v_cache[pid].fill_(-777)
        return result

    scheduler.kv_cache_manager.free = scramble_on_free

    preempt_calls = 0
    orig_preempt = scheduler.preempt

    def count_preempt(req):
        nonlocal preempt_calls
        preempt_calls += 1
        return orig_preempt(req)

    scheduler.preempt = count_preempt

    host_slots = 16
    if kv_cache is not None:
        unified_host_kv = dc.allocate_unified_host_kv(kv_cache, host_slots)
        gpu_layers = []
        host_layers = []
        page_bytes = int(kv_cache[:, :, 0].numel() * kv_cache.element_size())
    else:
        unified_host_kv = None
        gpu_layers = [(k_cache, v_cache)]
        host_layers = dc.allocate_host_layers(gpu_layers, host_slots)
        page_bytes = k_cache[0].numel() * k_cache.element_size() + v_cache[0].numel() * v_cache.element_size()
    trace_records: list[dict[str, object]] = []

    class Engine:
        def __init__(self):
            self.scheduler = scheduler
            self.config = config

    engine = Engine()
    hook = dc.DiffulexKvSwapHook(
        engine,
        host_slots=host_slots,
        page_size=page_size,
        page_bytes=page_bytes,
        gpu_layers=gpu_layers,
        host_layers=host_layers,
        copy_stream=dc.KvCopyStream(),
        writeback_watermark=watermark,
        unified_gpu_kv=kv_cache,
        unified_host_kv=unified_host_kv,
        staging_pages=2,
        proactive_max_victims=1,
        trace=trace_records.append,
    )
    hook.install()

    runner = Runner(config)
    committed_len = {req.req_id: 0 for req in reqs}
    step = 0
    saw_swap_in = False
    while not scheduler.is_finished() and step < 100:
        batch, is_prefill = scheduler.schedule()
        rec = trace_records[-1]
        swapped_in_this_step = rec["swap_in_count"] > 0
        if swapped_in_this_step:
            saw_swap_in = True
            assert is_prefill is False
            hook.copy_stream.synchronize()
            for req in batch:
                assert req.is_decoding
                assert req._resume_prefill_until == 0
                assert req.contiguous_in_cache_prefix_len == committed_len[req.req_id]
                for pos in range(committed_len[req.req_id]):
                    pid = req.page_table[pos // page_size]
                    off = pos % page_size
                    expected_k = (req.req_id + 1) * 10000 + pos
                    expected_v = (req.req_id + 1) * 20000 + pos
                    assert torch.all(k_cache[pid, off] == expected_k)
                    assert torch.all(v_cache[pid, off] == expected_v)

        for req in batch:
            req.step()
            req.mark_execution_prepared()
            if swapped_in_this_step:
                # Zero recompute: swapped-in requests must stay in DECODING, never PREFILLING.
                assert req.is_decoding

        runner.prepare_chunked_prefill_multi_block(batch)
        if swapped_in_this_step:
            assert not any(runner.set_calls[-1]["is_prefill"])

        scheduler.postprocess(batch, make_output(batch, step))
        for req in batch:
            new_len = req.contiguous_in_cache_prefix_len
            old_len = committed_len[req.req_id]
            if new_len > old_len and req.page_table:
                for pos in range(old_len, new_len):
                    pid = req.page_table[pos // page_size]
                    off = pos % page_size
                    k_cache[pid, off].fill_((req.req_id + 1) * 10000 + pos)
                    v_cache[pid, off].fill_((req.req_id + 1) * 20000 + pos)
                committed_len[req.req_id] = new_len
        step += 1

    assert scheduler.is_finished()
    assert preempt_calls >= 1
    assert saw_swap_in
    assert sum(r["swap_out_count"] for r in trace_records) == preempt_calls
    if watermark > 0.0:
        assert sum(r["proactive_wb_bytes"] for r in trace_records) > 0
        assert sum(r["swap_out_saved_bytes"] for r in trace_records) > 0
    assert hook.num_free_host_slots == host_slots
    return step


def run_real_diffulex_tiered_l2_and_lookahead(enable_lookahead: bool) -> int:
    from diffulex.sampling_params import SamplingParams

    config = reference_config("basic")
    config.kv_cache_layout = "unified"
    config.enable_prefix_caching = True
    config.page_size = 4
    config.block_size = 4
    config.buffer_size = 2
    config.num_pages = 14
    config.max_num_reqs = 2
    page_size = config.page_size

    scheduler = scheduler_module.MultiBDScheduler(config)
    kv_cache = torch.zeros((2, 2, config.num_pages, page_size, 2, 4), dtype=torch.int32)
    orig_free = scheduler.kv_cache_manager.free

    def scramble_on_free(req):
        pages = list(req.page_table)
        result = orig_free(req)
        for pid in pages:
            if scheduler.kv_cache_manager.pages[pid].ref_count == 0:
                kv_cache[:, :, pid].fill_(-777)
        return result

    scheduler.kv_cache_manager.free = scramble_on_free

    host_slots = 32
    unified_host_kv = dc.allocate_unified_host_kv(kv_cache, host_slots)
    page_bytes = int(kv_cache[:, :, 0].numel() * kv_cache.element_size())
    trace_records: list[dict[str, object]] = []

    class Engine:
        def __init__(self):
            self.scheduler = scheduler
            self.config = config

    hook = dc.DiffulexTieredKvHook(
        Engine(),
        host_slots=host_slots,
        page_size=page_size,
        page_bytes=page_bytes,
        unified_gpu_kv=kv_cache,
        unified_host_kv=unified_host_kv,
        copy_stream=dc.KvCopyStream(),
        staging_pages=2,
        enable_lookahead=enable_lookahead,
        lookahead_headroom_pages=2,
        trace=trace_records.append,
    )
    hook.install()

    runner = Runner(config)
    params = SamplingParams(max_tokens=16)

    def drive_step(
        step_idx: int,
        committed_kv: dict[int, dict[int, torch.Tensor]],
        track_reqs: set[int],
        verify_before_fill=None,
    ):
        batch, is_prefill = scheduler.schedule()
        for req in batch:
            req.step()
            req.mark_execution_prepared()
        input_ids, _ = runner.prepare_chunked_prefill_multi_block(batch)
        if verify_before_fill is not None:
            verify_before_fill(batch, is_prefill, input_ids)
        # Simulate model forward populating GPU KV for prefix/committed pages before postprocess() frees completed requests.
        for req in batch:
            if not req.page_table:
                continue
            valid_prefix = max(req.contiguous_in_cache_prefix_len, req.prefix_len if req.is_prefilling else 0)
            for pos in range(valid_prefix):
                pid = req.page_table[pos // page_size]
                off = pos % page_size
                if kv_cache[0, 0, pid, off, 0, 0].item() <= 0:
                    kv_cache[0, :, pid, off].fill_(10000 + req.token_ids[pos])
                    kv_cache[1, :, pid, off].fill_(20000 + req.token_ids[pos])
            if req.req_id in track_reqs and valid_prefix >= 16:
                for p in range(4):
                    committed_kv.setdefault(req.req_id, {})[p] = kv_cache[:, :, req.page_table[p]].clone()
        scheduler.postprocess(batch, make_output(batch, step_idx))
        for req in batch:
            if not req.page_table:
                continue
            in_cache = req.contiguous_in_cache_prefix_len
            for pos in range(in_cache):
                pid = req.page_table[pos // page_size]
                off = pos % page_size
                if kv_cache[0, 0, pid, off, 0, 0].item() <= 0:
                    kv_cache[0, :, pid, off].fill_(10000 + req.token_ids[pos])
                    kv_cache[1, :, pid, off].fill_(20000 + req.token_ids[pos])
            if req.req_id in track_reqs and in_cache >= 16:
                for p in range(4):
                    committed_kv.setdefault(req.req_id, {})[p] = kv_cache[:, :, req.page_table[p]].clone()
        return batch, is_prefill, input_ids

    # Turn 1: run 4 distinct 16-token sessions serially (overwrites all 14 L1 GPU pages).
    step = 0
    saved_session0_kv: dict[int, dict[int, torch.Tensor]] = {}
    session0_prompt = list(range(101, 117))
    prompts_t1 = [
        session0_prompt,
        list(range(201, 217)),
        list(range(301, 317)),
        list(range(351, 367)),
    ]
    session0_req = None
    for idx, p in enumerate(prompts_t1):
        req = request_module.MultiBDReq(p, params)
        req.page_size = page_size
        if idx == 0:
            session0_req = req
        scheduler.add(req)
        while not scheduler.is_finished():
            _, _, _ = drive_step(step, saved_session0_kv, {session0_req.req_id})
            step += 1
        hook.synchronize()

    assert len(saved_session0_kv[session0_req.req_id]) == 4
    expected_s0_pages = saved_session0_kv[session0_req.req_id]
    assert hook.l2_store.num_valid_pages() >= 12

    # Turn 2: add a short filler request so lookahead runs while filler is decoding, then revisit session 0 (+4 tokens).
    trace_records.clear()
    filler = request_module.MultiBDReq(list(range(401, 409)), SamplingParams(max_tokens=12))
    filler.page_size = page_size
    s0_t2_prompt = session0_prompt + [501, 502, 503, 504]  # 20 tokens -> 4 cached L2 pages + 1 uncached new page
    s0_t2 = request_module.MultiBDReq(s0_t2_prompt, SamplingParams(max_tokens=16))
    s0_t2.page_size = page_size
    if enable_lookahead:
        # Step 0 admits `filler` only (max_num_reqs=1 queues s0_t2 while filler decodes)
        config.max_num_reqs = 1
        scheduler.max_num_reqs = 1
        scheduler.add(filler)
        scheduler.add(s0_t2)
    else:
        scheduler.add(s0_t2)

    s0_t2_admitted_q_len = None

    def verify_s0_t2_restored(batch, is_prefill, input_ids):
        nonlocal s0_t2_admitted_q_len
        if s0_t2 in batch and s0_t2_admitted_q_len is None:
            hook.synchronize()
            s0_t2_admitted_q_len = len(input_ids)
            for p in range(4):
                assert torch.equal(kv_cache[:, :, s0_t2.page_table[p]], expected_s0_pages[p])

    while not scheduler.is_finished():
        batch, is_prefill, input_ids = drive_step(step, {}, set(), verify_before_fill=verify_s0_t2_restored)
        step += 1
    hook.synchronize()

    assert s0_t2_admitted_q_len == 4  # Only the 4 uncached new Turn-2 tokens ran prefill!
    if enable_lookahead:
        assert sum(r["lookahead_hit_pages"] for r in trace_records) == 4
    else:
        assert sum(r["l2_hit_pages"] for r in trace_records) == 4
    assert hook.l2_store.num_pinned_slots() == 0
    return step


def main() -> int:
    for scenario in ("basic", "shared", "padded"):
        config = reference_config(scenario)
        config.kv_cache_layout = "unified"
        prompts = [list(tokens) for tokens in SCENARIOS[scenario]]
        steps = run_scenario(config, prompts)
        print(f"step batch integration ok: {scenario} {steps} steps")
        sidecar_steps = run_sidecar(config, prompts)
        print(f"sidecar integration ok: {scenario} {sidecar_steps} steps")
    for unified in (False, True):
        for watermark in (0.0, 0.25):
            steps = run_real_diffulex_preempt_swap(watermark, unified=unified)
            print(
                f"real diffulex preempt swap ok: unified={unified} "
                f"watermark={watermark} {steps} steps"
            )
    for lookahead in (False, True):
        steps = run_real_diffulex_tiered_l2_and_lookahead(lookahead)
        print(f"real diffulex tiered l2 ok: lookahead={lookahead} {steps} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
