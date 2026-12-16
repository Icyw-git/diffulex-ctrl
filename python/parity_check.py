"""Step-by-step parity check against the reference Diffulex implementation.

The scenario drives both schedulers with the same deterministic sampler:
every active block has all of its masks filled in one step and is reported as
committable. The trace covers request/block status, token ids and page tables.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import difflib
import importlib.util
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {
    "basic": [range(1, 17), range(101, 117)],
    "shared": [range(1, 17), range(1, 17)],
    "padded": [range(1, 11), range(21, 35)],
    "eos": [range(1, 17), range(101, 117)],
}
_REFERENCE_MODULES = None


def reference_config(scenario):
    config = SimpleNamespace(
        model="",
        model_name="dream",
        decoding_strategy="multi_bd",
        block_size=4,
        buffer_size=4,
        page_size=8,
        num_pages=32,
        enable_prefix_caching=True,
        mask_token_id=99,
        eos=1141 if scenario == "eos" else -1,
        max_model_len=128,
        max_num_reqs=4,
        max_num_batched_tokens=256,
        auto_max_nfe_warmup_steps=8,
        auto_max_nfe_tpf_floor=1.0,
        multi_block_prefix_full=False,
    )
    from diffulex.config_types import DecodingThresholds

    config.decoding_thresholds = DecodingThresholds(
        add_block_threshold=0.5,
        semi_complete_threshold=0.5,
        accept_threshold=0.5,
        token_stability_threshold=0.0,
    )
    return config


def make_output(reqs, step):
    true_local_ids_map = {}
    accepted_ids_map = {}
    sampled_tokens_map = {}
    block_state_map = {}
    block_writes_map = {}

    for req in reqs:
        req_id = str(req.req_id)
        true_local_ids_map[req_id] = {}
        accepted_ids_map[req_id] = {}
        sampled_tokens_map[req_id] = {}
        block_state_map[req_id] = {}
        block_writes_map[req_id] = {}

        for block in req.dllm_block_buffer.dllm_blocks:
            if not block.is_active:
                continue
            rel_ids = []
            tokens = []
            for rel_idx in range(block.editable_start, block.block_size):
                if block.token_ids[rel_idx] == req.mask_token_id:
                    rel_ids.append(rel_idx)
                    tokens.append(1000 + step * 100 + block.block_id * 10 + rel_idx)
            if rel_ids:
                true_local_ids_map[req_id][block.block_id] = rel_ids
                sampled_tokens_map[req_id][block.block_id] = tokens
                accepted_ids_map[req_id][block.block_id] = list(range(len(tokens)))
            block_state_map[req_id][str(block.block_id)] = {
                "committable": True,
                "same_as_previous": False,
                "same_token_ratio": 1.0,
                "all_confident": True,
            }

    return SimpleNamespace(
        true_local_ids_map=true_local_ids_map,
        accepted_ids_map=accepted_ids_map,
        sampled_tokens_map=sampled_tokens_map,
        block_state_map=block_state_map,
        block_writes_map=block_writes_map,
    )


def trace_line(req, step, display_id):
    pages = ",".join(str(page) for page in req.page_table) or "-"
    tokens = ",".join(str(token) for token in req.token_ids)
    blocks = ";".join(
        f"{block.block_id},{block.start},{block.end},{block.status.name},"
        f"{block.block_type.name},{block.num_mask_tokens},{int(block.commit_ready)}"
        for block in req.dllm_blocks
    )
    return (
        f"S{step} R{display_id} {req.status.name} reason={req.completion_reason or '-'} "
        f"n={len(req.token_ids)} "
        f"pages={pages} tokens={tokens} blocks={blocks}"
    )


@dataclass(frozen=True)
class OffloadView:
    block_size: int
    cache_len: int
    page_table: tuple[int, ...]
    block_in_cache: tuple[bool, ...]
    demanded: bool = True


class OffloadOracle:
    """Independent reference for the C++ KV writeback/evict/prefetch planner."""

    def __init__(self, num_pages, page_size, host_slots):
        self.page_size = page_size
        self.host_slots = deque(range(host_slots))
        self.host_slot = {}
        self.host_valid = set()
        self.gpu_resident = {page: True for page in range(num_pages)}
        self.writeback_in_flight = set()
        self.prefetch_in_flight = set()
        self.evict_pages = set()

    def plan(self, reqs, vram_budget_pages, idle=()):
        def view(req, demanded):
            return OffloadView(
                int(req.block_size),
                int(req.cache_len),
                tuple(int(page) for page in req.page_table),
                tuple(bool(block.is_in_cache) for block in req.dllm_blocks),
                demanded,
            )

        views = [view(req, True) for req in reqs]
        views.extend(view(req, False) for req in idle)
        if not views:
            return [], [], [], 0, 0

        info = {}
        for view in views:
            for rel_page, page_id in enumerate(view.page_table):
                fill, demanded, clean = info.get(page_id, (0, False, False))
                info[page_id] = (
                    max(fill, self._page_fill(view, rel_page)),
                    demanded or view.demanded,
                    clean or self._page_is_clean(view, rel_page),
                )

        demand_pages = sum(1 for _, demanded, _ in info.values() if demanded)
        shortfall_pages = max(0, demand_pages - vram_budget_pages)
        resident_pages = sum(
            1 for page_id in info if self.gpu_resident[page_id]
        )
        evict_budget = max(0, resident_pages - vram_budget_pages)

        writeback = []
        prefetch = []
        evict = []
        for page_id in sorted(info):
            fill, demanded, clean = info[page_id]

            if (
                clean
                and page_id not in self.host_valid
                and page_id not in self.writeback_in_flight
            ):
                if not self.host_slots:
                    continue
                slot = self.host_slots.popleft()
                self.host_slot[page_id] = slot
                self.writeback_in_flight.add(page_id)
                writeback.append((page_id, 0, fill, slot))

            will_have_host_copy = (
                page_id in self.host_valid or page_id in self.writeback_in_flight
            )
            if (
                demanded
                and not self.gpu_resident[page_id]
                and will_have_host_copy
                and page_id not in self.prefetch_in_flight
            ):
                self.prefetch_in_flight.add(page_id)
                prefetch.append((self.host_slot[page_id], 0, fill, page_id))

            if (
                not demanded
                and evict_budget > 0
                and will_have_host_copy
                and (
                    self.gpu_resident[page_id]
                    or page_id in self.prefetch_in_flight
                )
            ):
                evict_budget -= 1
                self.evict_pages.add(page_id)
                evict.append(page_id)

        return writeback, prefetch, evict, demand_pages, shortfall_pages

    def complete(self):
        for page_id in self.writeback_in_flight:
            self.host_valid.add(page_id)
        for page_id in self.prefetch_in_flight:
            self.gpu_resident[page_id] = True
        for page_id in self.evict_pages:
            self.gpu_resident[page_id] = False
        self.writeback_in_flight.clear()
        self.prefetch_in_flight.clear()
        self.evict_pages.clear()

    def _page_fill(self, view, rel_page):
        begin = rel_page * self.page_size
        return max(0, min(view.cache_len - begin, self.page_size))

    def _page_is_clean(self, view, rel_page):
        blocks_per_page = self.page_size // view.block_size
        first = rel_page * blocks_per_page
        last = min(len(view.block_in_cache), first + blocks_per_page)
        if first >= last:
            return False
        return all(view.block_in_cache[first:last])


def offload_line(step, budget, writeback, prefetch, evict, demand, shortfall):
    def segments(items):
        return "[" + ",".join(
            f"{src}:{begin}-{end}->{dst}" for src, begin, end, dst in items
        ) + "]"

    return (
        f"O{step} budget={budget} demand={demand} short={shortfall} "
        f"wb={segments(writeback)} "
        f"pf={segments(prefetch)} ev=[{','.join(map(str, evict))}]"
    )


def reference_modules():
    global _REFERENCE_MODULES
    if _REFERENCE_MODULES is not None:
        return _REFERENCE_MODULES

    sys.path.insert(0, str(ROOT / "refs" / "Diffulex"))
    # The scheduler stack imports sampler modules that only need easydict for
    # dataclass defaults. Keep the parity harness dependency-free.
    easydict = types.ModuleType("easydict")

    class EasyDict(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    easydict.EasyDict = EasyDict
    sys.modules.setdefault("easydict", easydict)

    engine_dir = ROOT / "refs" / "Diffulex" / "diffulex" / "strategy" / "multi_bd" / "engine"

    def load_module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load_module("parity_multi_bd_kv_cache_manager", engine_dir / "kv_cache_manager.py")
    request_module = load_module("parity_multi_bd_request", engine_dir / "request.py")
    scheduler_module = load_module("parity_multi_bd_scheduler", engine_dir / "scheduler.py")
    runner_module = load_module(
        "parity_multi_block_model_runner",
        ROOT / "refs" / "Diffulex" / "diffulex" / "mixin" / "multi_block" / "model_runner.py",
    )
    _REFERENCE_MODULES = (request_module, scheduler_module, runner_module)
    return _REFERENCE_MODULES


def metadata_line(runner, req, step, display_id, max_pages):
    prepared = (
        runner._prepare_prefill_req(req)
        if req.is_prefilling
        else runner._prepare_decode_req(req)
    )
    pages = req.page_table + [-1] * (max_pages - len(req.page_table))
    return (
        f"M{step} R{display_id} prefilling={int(req.is_prefilling)} "
        f"seqlen_q={prepared['seqlen_q']} seqlen_k={prepared['seqlen_k']} "
        f"valid={prepared['valid_slice']} ctx={prepared['context_len']} "
        f"status={prepared['status']} prefix={prepared['prefix_len']} "
        f"pprefix={prepared['padded_prefix_len']} "
        f"in={','.join(map(str, prepared['input_ids']))} "
        f"pos={','.join(map(str, prepared['positions']))} "
        f"slots={','.join(map(str, prepared['slot_mapping']))} "
        f"pages={','.join(map(str, pages))}"
    )


def oracle_trace(scenario):
    request_module, scheduler_module, runner_module = reference_modules()
    from diffulex.sampling_params import SamplingParams

    config = reference_config(scenario)
    scheduler = scheduler_module.MultiBDScheduler(config)
    offload = OffloadOracle(config.num_pages, config.page_size, host_slots=16)
    class RunnerStub(runner_module.MultiBlockModelRunnerMixin):
        def __init__(self, cfg):
            self.page_size = cfg.page_size
            self.block_size = cfg.block_size

        @staticmethod
        def _cached_prefix_len(req):
            return req.contiguous_in_cache_prefix_len

    runner = RunnerStub(config)

    params = SamplingParams(max_tokens=64 if scenario == "eos" else 24)
    first = request_module.MultiBDReq(list(SCENARIOS[scenario][0]), params)
    second = request_module.MultiBDReq(list(SCENARIOS[scenario][1]), params)
    first.page_size = config.page_size
    second.page_size = config.page_size
    display_ids = {first.req_id: 0, second.req_id: 1}
    scheduler.add(first)
    scheduler.add(second)

    lines = []
    step = 0
    while not scheduler.is_finished() and step < 200:
        reqs, _ = scheduler.schedule()
        for req in reqs:
            req.step()
        max_pages = max((len(req.page_table) for req in reqs), default=1)
        for req in sorted(reqs, key=lambda item: item.req_id):
            lines.append(metadata_line(runner, req, step, display_ids[req.req_id], max_pages))
        scheduler.postprocess(reqs, make_output(reqs, step))
        for req in sorted(reqs, key=lambda item: item.req_id):
            lines.append(trace_line(req, step, display_ids[req.req_id]))
        budget = 2 if step % 3 == 0 else 10
        writeback, prefetch, evict, demand, shortfall = offload.plan(reqs, budget)
        lines.append(
            offload_line(step, budget, writeback, prefetch, evict, demand, shortfall)
        )
        offload.complete()
        step += 1
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=str(ROOT / "build" / "diffulex_ctrl_parity_dump.exe"))
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), action="append")
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()

    scenarios = args.scenario or list(SCENARIOS)
    if args.oracle:
        for scenario in scenarios:
            print(f"### {scenario}")
            print("\n".join(oracle_trace(scenario)))
        return 0

    for scenario in scenarios:
        oracle = oracle_trace(scenario)
        result = subprocess.run(
            [args.binary, scenario], capture_output=True, text=True, check=True
        )
        cpp = [line for line in result.stdout.splitlines() if line.startswith(("S", "M", "O"))]
        if oracle != cpp:
            diff = difflib.unified_diff(
                oracle, cpp, fromfile=f"diffulex/{scenario}",
                tofile=f"diffulex_ctrl/{scenario}", lineterm=""
            )
            print("\n".join(diff))
            return 1
        print(f"parity ok: {scenario}: {len(oracle)} trace lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
