"""Run one M4 GPU experiment configuration.

Variants:
  b0   original Diffulex, no KV sidecar.
  b1   sidecar with real writeback/prefetch copies.
  b1p  sidecar planning only; host transfers are skipped to isolate planner cost.
  b2   swap-on-preempt to pinned host DRAM + async H2D swap-in (0 recompute).
  b2p  b2 + proactive watermark tail-victim background D2H writeback.

One process loads the model once, then runs the configured context/concurrency
matrix. Steps and run summaries are written as JSONL so they can be compared
across variants without merging large logs.

Example:
  python bench/gpu_m4_experiment.py --config bench/m4/sdar.yaml \
      --variant b0 --out runs/b0-default
  python bench/gpu_m4_experiment.py --config bench/m4/sdar.yaml \
      --variant b1 --num-pages 4096 --out runs/b1-4k
  python bench/gpu_m4_experiment.py --compare runs/b0-4k runs/b1-4k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("DIFFULEX_CTRL_BUILD_DIR", ROOT / "build"))

TRACE_FIELDS = (
    "scheduled",
    "idle_requests",
    "sync_us",
    "schedule_us",
    "release_us",
    "plan_us",
    "copy_us",
    "total_us",
    "incremental_liveness",
    "writeback_segments",
    "prefetch_segments",
    "evict_pages",
    "writeback_bytes",
    "prefetch_bytes",
    "evict_bytes",
    "demand_pages",
    "shortfall_pages",
    "host_slots_free",
    "swap_out_count",
    "swap_in_count",
    "swap_out_bytes",
    "swap_in_bytes",
    "swap_out_saved_bytes",
    "proactive_wb_bytes",
)

DEFAULT_CONFIG: dict[str, Any] = {
    "model": "",
    "seed": 20261213,
    "engine": {
        "model_name": "sdar",
        "decoding_strategy": "multi_bd",
        "tensor_parallel_size": 1,
        "enforce_eager": True,
        "gpu_memory_utilization": 0.85,
        "max_num_reqs": 16,
        "page_size": 32,
        "block_size": 32,
        "buffer_size": 1,
        "enable_prefix_caching": False,
        "num_pages": -1,
    },
    "sampling": {
        "temperature": 0.0,
        "max_tokens": 128,
        "max_nfe": 64,
        "ignore_eos": True,
    },
    "offload": {
        "host_slots": -1,
        "host_slots_ratio": 0.25,
        "copy_stream": True,
        "writeback_watermark": 0.25,
    },
    "matrix": {
        "context_lens": [4096],
        "concurrencies": [1],
        "repeats": 1,
        "warmup_runs": 1,
        "shared_prefix": False,
    },
}


def merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
    else:
        import yaml

        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return merge_dict(DEFAULT_CONFIG, data)


def engine_kwargs_for(config: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(config["engine"])
    matrix = config["matrix"]
    max_tokens = int(config["sampling"]["max_tokens"])
    max_model_len = max(int(value) for value in matrix["context_lens"]) + max_tokens
    kwargs["max_model_len"] = max_model_len
    kwargs["max_num_batched_tokens"] = max_model_len
    return kwargs


def make_prompts(
    context_len: int,
    concurrency: int,
    seed: int,
    shared_prefix: bool,
) -> list[list[int]]:
    rng = random.Random(seed)
    prefix_len = context_len // 2 if shared_prefix else 0
    prefix = [rng.randrange(1000, 30000) for _ in range(prefix_len)]
    prompts = []
    for _ in range(concurrency):
        suffix = [
            rng.randrange(1000, 30000)
            for _ in range(context_len - prefix_len)
        ]
        prompts.append(prefix + suffix)
    return prompts


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RunRecorder:
    """Measures every engine step and keeps the sidecar trace for that step."""

    def __init__(self, engine: Any):
        import torch

        self._torch = torch
        self.engine = engine
        self.scheduler = engine.scheduler
        self._engine_step = engine.step
        self._scheduler_preempt = self.scheduler.preempt
        self.rows: list[dict[str, Any]] = []
        self.events: list[tuple[Any, Any]] = []
        self._trace: dict[str, Any] | None = None
        self._step = 0
        self._preempt_count = 0
        self._recompute_tokens = 0
        self._prev_preempt = 0
        self._prev_recompute = 0
        engine.step = self.step
        self.scheduler.preempt = self.preempt

    def trace(self, row: dict[str, Any]) -> None:
        self._trace = row

    def preempt(self, req: Any) -> Any:
        self._preempt_count += 1
        self._recompute_tokens += max(
            0, len(req) - int(getattr(req, "num_cached_tokens", 0))
        )
        return self._scheduler_preempt(req)

    def begin_run(self) -> None:
        self._torch.cuda.reset_peak_memory_stats()
        self.rows = []
        self.events = []
        self._trace = None
        self._step = 0
        self._preempt_count = 0
        self._recompute_tokens = 0
        self._prev_preempt = 0
        self._prev_recompute = 0

    def step(self) -> Any:
        start = self._torch.cuda.Event(enable_timing=True)
        end = self._torch.cuda.Event(enable_timing=True)
        start.record()
        started = time.perf_counter()
        reqs, is_prefill = self._engine_step()
        wall_us = (time.perf_counter() - started) * 1e6
        end.record()

        manager = self.scheduler.kv_cache_manager
        live_reqs = list(self.scheduler.running_reqs) + list(
            self.scheduler.waiting_reqs
        )
        resident_pages = {
            page for req in live_reqs for page in getattr(req, "page_table", ())
        }
        trace = self._trace or {}
        row = {
            "step": self._step,
            "is_prefill": bool(is_prefill),
            "scheduled": len(reqs),
            "running": len(self.scheduler.running_reqs),
            "waiting": len(self.scheduler.waiting_reqs),
            "resident_pages": len(resident_pages),
            "free_pages": len(manager.free_page_ids),
            "used_pages": len(manager.used_page_ids),
            "new_tokens": sum(int(req.new_tokens) for req in reqs),
            "actual_prefill_tokens": sum(
                int(getattr(req, "_last_execution_prefill_tokens", 0) or 0)
                for req in reqs
            ),
            "preempt_count": self._preempt_count,
            "preempt_delta": self._preempt_count - self._prev_preempt,
            "recompute_tokens": self._recompute_tokens,
            "recompute_delta": self._recompute_tokens - self._prev_recompute,
            "wall_us": wall_us,
            "cuda_us": None,
            "mem_allocated_mb": self._torch.cuda.memory_allocated() / 2**20,
            "mem_peak_mb": self._torch.cuda.max_memory_allocated() / 2**20,
        }
        row.update({field: trace.get(field) for field in TRACE_FIELDS})
        self.rows.append(row)
        self.events.append((start, end))
        self._prev_preempt = self._preempt_count
        self._prev_recompute = self._recompute_tokens
        self._trace = None
        self._step += 1
        return reqs, is_prefill

    def finish_run(self) -> None:
        self._torch.cuda.synchronize()
        for row, (start, end) in zip(self.rows, self.events):
            row["cuda_us"] = start.elapsed_time(end) * 1000.0


def summarize(
    rows: list[dict[str, Any]], outputs: Any, wall_seconds: float
) -> dict[str, Any]:
    decode = [row for row in rows if not row["is_prefill"]]
    prefill = [row for row in rows if row["is_prefill"]]
    cuda_decode = [row["cuda_us"] for row in decode if row["cuda_us"] is not None]
    wall_decode = [row["wall_us"] for row in decode]
    cuda_prefill = [row["cuda_us"] for row in prefill if row["cuda_us"] is not None]
    host_slots = [
        row["host_slots_free"]
        for row in rows
        if row["host_slots_free"] is not None
    ]
    generated = sum(len(item.token_ids) for item in outputs.trajectories)
    return {
        "steps": len(rows),
        "prefill_steps": len(prefill),
        "decode_steps": len(decode),
        "wall_s": wall_seconds,
        "tokens": generated,
        "tokens_per_s": generated / wall_seconds if wall_seconds > 0 else 0.0,
        "ttft_s": outputs.ttft,
        "decode_cuda_p50_ms": percentile(cuda_decode, 0.50) / 1000.0,
        "decode_cuda_p95_ms": percentile(cuda_decode, 0.95) / 1000.0,
        "decode_wall_p50_ms": percentile(wall_decode, 0.50) / 1000.0,
        "decode_wall_p95_ms": percentile(wall_decode, 0.95) / 1000.0,
        "prefill_cuda_p50_ms": percentile(cuda_prefill, 0.50) / 1000.0,
        "preempt_count": rows[-1]["preempt_count"] if rows else 0,
        "recompute_tokens": rows[-1]["recompute_tokens"] if rows else 0,
        "actual_prefill_tokens": sum(
            row["actual_prefill_tokens"] or 0 for row in rows
        ),
        "writeback_bytes": sum(row["writeback_bytes"] or 0 for row in rows),
        "prefetch_bytes": sum(row["prefetch_bytes"] or 0 for row in rows),
        "writeback_segments": sum(
            row["writeback_segments"] or 0 for row in rows
        ),
        "prefetch_segments": sum(
            row["prefetch_segments"] or 0 for row in rows
        ),
        "swap_out_count": sum(row["swap_out_count"] or 0 for row in rows),
        "swap_in_count": sum(row["swap_in_count"] or 0 for row in rows),
        "swap_out_bytes": sum(row["swap_out_bytes"] or 0 for row in rows),
        "swap_in_bytes": sum(row["swap_in_bytes"] or 0 for row in rows),
        "swap_out_saved_bytes": sum(
            row["swap_out_saved_bytes"] or 0 for row in rows
        ),
        "proactive_wb_bytes": sum(
            row["proactive_wb_bytes"] or 0 for row in rows
        ),
        "max_shortfall_pages": max(
            (row["shortfall_pages"] or 0 for row in rows), default=0
        ),
        "min_host_slots_free": min(host_slots) if host_slots else None,
        "mem_peak_mb": rows[-1]["mem_peak_mb"] if rows else 0.0,
    }


def output_payload(outputs: Any) -> list[dict[str, Any]]:
    payload = []
    for item in outputs.trajectories:
        payload.append(
            {
                "token_ids": item.token_ids,
                "full_token_ids": item.full_token_ids or item.token_ids,
                "completion_reason": item.completion_reason,
                "nfe": len(item.trajectory),
            }
        )
    return payload


def install_offload(
    engine: Any,
    variant: str,
    config: dict[str, Any],
    recorder: RunRecorder,
    host_slots_override: int | None,
) -> tuple[int, Any]:
    import diffulex_ctrl as dc

    gpu_layers = dc.canonical_kv_layers(engine.model_runner)
    page_size = int(engine.config.kv_cache_page_size)
    page_bytes = sum(
        math.prod(tensor.shape[1:]) * tensor.element_size()
        for pair in gpu_layers
        for tensor in pair
    )
    host_slots = host_slots_override
    if host_slots is None:
        host_slots = int(config["offload"]["host_slots"])
    if host_slots <= 0:
        host_slots = max(
            64,
            int(engine.config.num_pages * config["offload"]["host_slots_ratio"]),
        )
    copy_stream = dc.KvCopyStream() if config["offload"]["copy_stream"] else None
    if variant in ("b2", "b2p"):
        watermark = (
            float(config["offload"].get("writeback_watermark", 0.25))
            if variant == "b2p"
            else 0.0
        )
        unified_gpu_kv = getattr(engine.model_runner, "kv_cache", None)
        if unified_gpu_kv is not None:
            unified_host_kv = dc.allocate_unified_host_kv(unified_gpu_kv, host_slots)
            hook_gpu_layers: list[tuple[Any, Any]] = []
            hook_host_layers: list[tuple[Any, Any]] = []
            transfer_desc = "unified(staging=32)"
        else:
            unified_host_kv = None
            hook_gpu_layers = gpu_layers
            hook_host_layers = dc.allocate_host_layers(gpu_layers, host_slots)
            transfer_desc = f"layers({len(gpu_layers)})"
        hook = dc.DiffulexKvSwapHook(
            engine,
            host_slots=host_slots,
            page_size=page_size,
            page_bytes=page_bytes,
            gpu_layers=hook_gpu_layers,
            host_layers=hook_host_layers,
            copy_stream=copy_stream,
            writeback_watermark=watermark,
            unified_gpu_kv=unified_gpu_kv,
            unified_host_kv=unified_host_kv,
            staging_pages=32,
            proactive_max_victims=1,
            trace=recorder.trace,
        )
        hook.install()
        print(
            f"swap variant={variant} watermark={watermark:.2f} transfer={transfer_desc} "
            f"host_slots={host_slots} host_bytes={host_slots * page_bytes / 2**30:.2f}GiB "
            f"page_bytes={page_bytes}",
            flush=True,
        )
        return host_slots, hook

    host_layers = dc.allocate_host_layers(gpu_layers, host_slots)

    offload = dc.DiffulexKvOffload(
        num_pages=int(engine.config.num_pages),
        page_size=page_size,
        host_slots=host_slots,
        bytes_per_token=page_bytes // page_size,
    )
    hook = dc.DiffulexKvOffloadHook(
        engine,
        offload,
        vram_budget_pages=int(engine.config.num_pages),
        gpu_layers=gpu_layers,
        host_layers=host_layers,
        copy_stream=copy_stream,
        trace=recorder.trace,
    )
    # The hook creates a stream for a None argument; clear it for plan-only runs.
    if variant == "b1p" or not config["offload"]["copy_stream"]:
        hook.copy_stream = None
    hook.install()
    print(
        f"offload host_slots={host_slots} "
        f"host_bytes={host_slots * page_bytes / 2**30:.2f}GiB "
        f"page_bytes={page_bytes}",
        flush=True,
    )
    return host_slots, hook


def run_matrix(
    config: dict[str, Any],
    variant: str,
    num_pages: int | None,
    out_dir: Path,
    host_slots: int | None,
) -> int:
    from diffulex import Diffulex, SamplingParams

    kwargs = engine_kwargs_for(config)
    if num_pages is not None:
        kwargs["num_pages"] = num_pages
    engine = Diffulex(config["model"], **kwargs)
    if engine.model_parallel_world_size != 1:
        raise RuntimeError(
            "M4 sidecar experiments require a single GPU "
            "(tensor_parallel_size=1, data_parallel_size=1)"
        )

    print(
        f"engine num_pages={engine.config.num_pages} "
        f"page_size={engine.config.kv_cache_page_size} "
        f"max_model_len={engine.config.max_model_len}",
        flush=True,
    )
    recorder = RunRecorder(engine)
    host_slots_used = None
    hook = None
    if variant != "b0":
        host_slots_used, hook = install_offload(
            engine, variant, config, recorder, host_slots
        )

    sampling = SamplingParams(**config["sampling"])
    matrix = config["matrix"]
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_path = out_dir / "outputs.json"
    saved_outputs: list[dict[str, Any]] = []

    with (
        (out_dir / "steps.jsonl").open("w", encoding="utf-8") as steps_file,
        (out_dir / "runs.jsonl").open("w", encoding="utf-8") as runs_file,
    ):
        for context_len in matrix["context_lens"]:
            for concurrency in matrix["concurrencies"]:
                for repeat in range(int(matrix["repeats"])):
                    seed = (
                        int(config["seed"])
                        + context_len * 1009
                        + concurrency * 97
                        + repeat
                    )
                    prompts = make_prompts(
                        int(context_len),
                        int(concurrency),
                        seed,
                        bool(matrix["shared_prefix"]),
                    )
                    for warmup in range(int(matrix["warmup_runs"]) + 1):
                        is_warmup = warmup < int(matrix["warmup_runs"])
                        seed_everything(seed)
                        recorder.begin_run()
                        started = time.perf_counter()
                        outputs = engine.generate(
                            prompts,
                            sampling,
                            use_tqdm=False,
                            progress_log_interval=0,
                        )
                        recorder.finish_run()
                        wall_seconds = time.perf_counter() - started
                        key = f"ctx{context_len}-c{concurrency}-r{repeat}"
                        summary = summarize(
                            recorder.rows, outputs, wall_seconds
                        )
                        summary.update(
                            {
                                "variant": variant,
                                "key": key,
                                "warmup": is_warmup,
                                "seed": seed,
                                "num_pages": int(engine.config.num_pages),
                                "page_size": int(
                                    engine.config.kv_cache_page_size
                                ),
                                "host_slots": host_slots_used,
                                "host_slots_free_end": (
                                    hook.num_free_host_slots
                                    if hasattr(hook, "num_free_host_slots")
                                    else (
                                        hook.offload.num_free_host_slots
                                        if hook is not None
                                        else None
                                    )
                                ),
                            }
                        )
                        runs_file.write(json.dumps(summary) + "\n")
                        runs_file.flush()
                        for row in recorder.rows:
                            row.update(
                                {
                                    "variant": variant,
                                    "key": key,
                                    "warmup": is_warmup,
                                }
                            )
                            steps_file.write(json.dumps(row) + "\n")
                        steps_file.flush()
                        print(json.dumps(summary), flush=True)
                        if not is_warmup:
                            payload = output_payload(outputs)
                            digest = hashlib.sha256(
                                json.dumps(
                                    [item["full_token_ids"] for item in payload]
                                ).encode("utf-8")
                            ).hexdigest()
                            saved_outputs.append(
                                {
                                    "variant": variant,
                                    "key": key,
                                    "seed": seed,
                                    "sha256": digest,
                                    "requests": payload,
                                }
                            )
                            outputs_path.write_text(
                                json.dumps({"runs": saved_outputs}, indent=2),
                                encoding="utf-8",
                            )
    return 0


def compare_runs(left: Path, right: Path) -> int:
    left_data = json.loads((left / "outputs.json").read_text(encoding="utf-8"))
    right_data = json.loads((right / "outputs.json").read_text(encoding="utf-8"))
    left_runs = {run["key"]: run for run in left_data["runs"]}
    right_runs = {run["key"]: run for run in right_data["runs"]}
    mismatches = 0
    for key in sorted(set(left_runs) | set(right_runs)):
        if key not in left_runs or key not in right_runs:
            print(f"{key}: missing on one side")
            mismatches += 1
            continue
        left_run = left_runs[key]
        right_run = right_runs[key]
        if left_run["sha256"] == right_run["sha256"]:
            print(f"{key}: identical")
            continue
        req_mismatch = False
        prefix_only = True
        if len(left_run["requests"]) != len(right_run["requests"]):
            print(
                f"{key}: request count mismatch "
                f"{len(left_run['requests'])} vs {len(right_run['requests'])}"
            )
            mismatches += 1
            continue
        for index, (left_req, right_req) in enumerate(
            zip(left_run["requests"], right_run["requests"])
        ):
            left_tokens = left_req["full_token_ids"]
            right_tokens = right_req["full_token_ids"]
            if left_tokens == right_tokens:
                continue
            left_gen = left_req.get("token_ids", left_tokens)
            right_gen = right_req.get("token_ids", right_tokens)
            min_gen = min(len(left_gen), len(right_gen))
            if left_gen[:min_gen] == right_gen[:min_gen] and len(left_gen) != len(right_gen):
                print(
                    f"{key} req{index}: exact prefix match "
                    f"({len(left_gen)} vs {len(right_gen)} generated tokens, "
                    f"0 diffs; nfe={left_req.get('nfe')} vs {right_req.get('nfe')})"
                )
                continue
            prefix_only = False
            req_mismatch = True
            limit = min(len(left_tokens), len(right_tokens))
            first = next(
                (
                    position
                    for position in range(limit)
                    if left_tokens[position] != right_tokens[position]
                ),
                limit,
            )
            print(
                f"{key} req{index}: mismatch at token {first}, "
                f"len {len(left_tokens)} vs {len(right_tokens)}"
            )
            break
        if req_mismatch or not prefix_only:
            mismatches += 1
        else:
            print(f"{key}: prefix-identical (saved re-prefill NFE)")
    return 1 if mismatches else 0


def dry_run(config: dict[str, Any], variant: str) -> int:
    matrix = config["matrix"]
    print(json.dumps({"variant": variant, **engine_kwargs_for(config)}, indent=2))
    for context_len in matrix["context_lens"]:
        for concurrency in matrix["concurrencies"]:
            for repeat in range(int(matrix["repeats"])):
                seed = (
                    int(config["seed"])
                    + int(context_len) * 1009
                    + int(concurrency) * 97
                    + repeat
                )
                print(
                    f"ctx={context_len} concurrency={concurrency} "
                    f"repeat={repeat} seed={seed} "
                    f"prompt_tokens={int(context_len) * int(concurrency)}"
                )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--variant",
        choices=("b0", "b1", "b1p", "b2", "b2p"),
        default="b1",
    )
    parser.add_argument("--model")
    parser.add_argument("--num-pages", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--host-slots", type=int)
    parser.add_argument("--watermark", type=float)
    parser.add_argument("--context-lens", nargs="+", type=int)
    parser.add_argument("--concurrencies", nargs="+", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup-runs", type=int)
    parser.add_argument("--shared-prefix", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.compare:
        return compare_runs(*args.compare)
    if args.config is None or args.out is None:
        parser.error("--config and --out are required unless --compare is used")

    config = load_config(args.config)
    if args.model:
        config["model"] = args.model
    if args.watermark is not None:
        config["offload"]["writeback_watermark"] = args.watermark
    if args.context_lens:
        config["matrix"]["context_lens"] = args.context_lens
    if args.concurrencies:
        config["matrix"]["concurrencies"] = args.concurrencies
    if args.repeats is not None:
        config["matrix"]["repeats"] = args.repeats
    if args.warmup_runs is not None:
        config["matrix"]["warmup_runs"] = args.warmup_runs
    if args.shared_prefix:
        config["matrix"]["shared_prefix"] = True
    if args.smoke:
        config["matrix"].update(
            {
                "context_lens": [1024],
                "concurrencies": [2],
                "repeats": 1,
                "warmup_runs": 0,
            }
        )
        config["sampling"].update({"max_tokens": 32, "max_nfe": 16})
        if args.num_pages is None:
            args.num_pages = 512

    if args.dry_run:
        return dry_run(config, args.variant)
    return run_matrix(
        config, args.variant, args.num_pages, args.out, args.host_slots
    )


if __name__ == "__main__":
    sys.exit(main())
