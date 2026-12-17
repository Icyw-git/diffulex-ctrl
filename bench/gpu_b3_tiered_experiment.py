"""Multi-session / multi-turn GPU benchmark for B3 Tiered L1+L2 DRAM KV Cache.

Variants:
  b0   vanilla Diffulex with enable_prefix_caching=True (GPU L1 only).
  b3   DiffulexTieredKvHook (GPU L1 + Host DRAM L2 + C++ fast allocate).
  b3p  b3 + MultiBD step-interleaved lookahead prefetch from L2 to GPU.

Workload:
  Turn 1 populates `sessions` distinct sessions of length `prefix_len`, overflowing
  the GPU L1 pool while keeping full-page KVs in Host DRAM L2 (under b3/b3p).
  Turn 2 appends `turn_new_tokens` to each session's Turn-1 output and measures
  TTFT, throughput, L1/L2/lookahead hit rates, and actual prefill recomputation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import gpu_m4_experiment as m4  # noqa: E402

B3_TRACE_FIELDS = m4.TRACE_FIELDS + (
    "allocate_us",
    "l1_hit_pages",
    "l2_hit_pages",
    "l2_miss_pages",
    "l2_restore_bytes",
    "l2_writeback_bytes",
    "lookahead_hit_pages",
    "lookahead_prefetch_bytes",
    "lookahead_reclaimed_pages",
    "l2_valid_pages",
    "l2_pinned_slots",
)


def make_session_prompts(sessions: int, prefix_len: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [
        [rng.randrange(1000, 30000) for _ in range(prefix_len)]
        for _ in range(sessions)
    ]


def build_turn2_prompts(
    turn1_prompts: list[list[int]],
    turn1_outputs: Any,
    turn_new_tokens: int,
    seed: int,
) -> list[list[int]]:
    rng = random.Random(seed + 7919)
    prompts: list[list[int]] = []
    for base_prompt, traj in zip(turn1_prompts, turn1_outputs.trajectories):
        # Reuse Turn-1 prompt and generated response (prefix-aligned), then add user turn.
        suffix = [rng.randrange(1000, 30000) for _ in range(turn_new_tokens)]
        prompts.append(list(base_prompt) + list(traj.token_ids) + suffix)
    return prompts


def install_tiered_hook(
    engine: Any,
    variant: str,
    config: dict[str, Any],
    recorder: m4.RunRecorder,
    host_slots_override: int | None,
    lookahead_headroom: int | None,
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
        host_slots = max(256, int(engine.config.num_pages * 2))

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

    copy_stream = dc.KvCopyStream() if config["offload"]["copy_stream"] else None
    hook = dc.DiffulexTieredKvHook(
        engine,
        host_slots=host_slots,
        page_size=page_size,
        page_bytes=page_bytes,
        gpu_layers=hook_gpu_layers,
        host_layers=hook_host_layers,
        copy_stream=copy_stream,
        unified_gpu_kv=unified_gpu_kv,
        unified_host_kv=unified_host_kv,
        staging_pages=32,
        enable_lookahead=(variant == "b3p"),
        lookahead_headroom_pages=lookahead_headroom,
        enable_fast_allocate=True,
        trace=recorder.trace,
    )
    hook.install()
    print(
        f"tiered variant={variant} lookahead={variant == 'b3p'} transfer={transfer_desc} "
        f"host_slots={host_slots} host_bytes={host_slots * page_bytes / 2**30:.2f}GiB "
        f"page_bytes={page_bytes}",
        flush=True,
    )
    return host_slots, hook


def record_step_extras(recorder: m4.RunRecorder, row: dict[str, Any]) -> dict[str, Any]:
    trace = getattr(recorder, "_last_raw_trace", None) or {}
    for field in B3_TRACE_FIELDS:
        if field not in row or row[field] is None:
            row[field] = trace.get(field)
    return row


class B3RunRecorder(m4.RunRecorder):
    """Extends RunRecorder to keep all B3 trace metrics per step."""

    def begin_run(self) -> None:
        super().begin_run()
        self._last_raw_trace = None

    def trace(self, row: dict[str, Any]) -> None:
        self._trace = row
        self._last_raw_trace = row

    def step(self) -> Any:
        reqs, is_prefill = super().step()
        record_step_extras(self, self.rows[-1])
        self._last_raw_trace = None
        return reqs, is_prefill


def summarize_b3(
    rows: list[dict[str, Any]],
    outputs: Any,
    wall_seconds: float,
    hook: Any,
) -> dict[str, Any]:
    summary = m4.summarize(rows, outputs, wall_seconds)
    summary.update(
        {
            "allocate_ms": sum(row.get("allocate_us") or 0.0 for row in rows) / 1000.0,
            "l1_hit_pages": sum(row.get("l1_hit_pages") or 0 for row in rows),
            "l2_hit_pages": sum(row.get("l2_hit_pages") or 0 for row in rows),
            "l2_miss_pages": sum(row.get("l2_miss_pages") or 0 for row in rows),
            "l2_restore_bytes": sum(row.get("l2_restore_bytes") or 0 for row in rows),
            "l2_writeback_bytes": sum(row.get("l2_writeback_bytes") or 0 for row in rows),
            "lookahead_hit_pages": sum(row.get("lookahead_hit_pages") or 0 for row in rows),
            "lookahead_prefetch_bytes": sum(
                row.get("lookahead_prefetch_bytes") or 0 for row in rows
            ),
            "lookahead_reclaimed_pages": sum(
                row.get("lookahead_reclaimed_pages") or 0 for row in rows
            ),
            "l2_valid_pages_end": (
                hook.l2_store.num_valid_pages() if hook is not None else 0
            ),
            "l2_pinned_slots_end": (
                hook.l2_store.num_pinned_slots() if hook is not None else 0
            ),
            "host_slots_free_end": (
                hook.l2_store.num_free_slots() if hook is not None else None
            ),
        }
    )
    return summary


def run_chunked(
    engine: Any,
    prompts: list[list[int]],
    sampling: Any,
    batch_size: int,
    seed: int,
    recorder: B3RunRecorder,
    hook: Any,
) -> tuple[Any, dict[str, Any]]:
    m4.seed_everything(seed)
    recorder.begin_run()
    all_trajectories = []
    ttfts: list[float] = []
    started = time.perf_counter()
    for offset in range(0, len(prompts), max(1, batch_size)):
        chunk = prompts[offset : offset + max(1, batch_size)]
        out = engine.generate(
            chunk,
            sampling,
            use_tqdm=False,
            progress_log_interval=0,
        )
        all_trajectories.extend(out.trajectories)
        if out.ttft is not None:
            ttfts.append(float(out.ttft))
    if hook is not None:
        hook.synchronize()
    recorder.finish_run()
    wall_seconds = time.perf_counter() - started
    merged = SimpleNamespace(
        trajectories=all_trajectories,
        ttft=(sum(ttfts) / len(ttfts)) if ttfts else 0.0,
    )
    summary = summarize_b3(recorder.rows, merged, wall_seconds, hook)
    summary["mean_batch_ttft_s"] = merged.ttft
    summary["sum_batch_ttft_s"] = sum(ttfts)
    return merged, summary


def run_experiment(args: argparse.Namespace) -> int:
    config = m4.load_config(args.config)
    if args.model:
        config["model"] = args.model
    if args.buffer_size is not None:
        config["engine"]["buffer_size"] = int(args.buffer_size)
    if args.max_nfe is not None:
        config["sampling"]["max_nfe"] = int(args.max_nfe)
    config["sampling"]["max_tokens"] = int(args.gen_tokens)
    config["engine"]["enable_prefix_caching"] = True

    max_model_len = (
        int(args.prefix_len)
        + int(args.gen_tokens)
        + int(args.turn_new_tokens)
        + int(args.gen_tokens)
        + 2 * int(config["engine"].get("page_size", 32))
    )
    kwargs = dict(config["engine"])
    kwargs["max_model_len"] = max_model_len
    kwargs["max_num_batched_tokens"] = max_model_len
    if args.num_pages is not None:
        kwargs["num_pages"] = int(args.num_pages)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "variant": args.variant,
                    "sessions": args.sessions,
                    "prefix_len": args.prefix_len,
                    "turn_new_tokens": args.turn_new_tokens,
                    "gen_tokens": args.gen_tokens,
                    "concurrency": args.concurrency,
                    **kwargs,
                },
                indent=2,
            )
        )
        return 0

    from diffulex import Diffulex, SamplingParams

    engine = Diffulex(config["model"], **kwargs)
    if engine.model_parallel_world_size != 1:
        raise RuntimeError("B3 tiered experiments require a single GPU")

    recorder = B3RunRecorder(engine)
    hook = None
    host_slots_used = None
    if args.variant in ("b3", "b3p"):
        host_slots_used, hook = install_tiered_hook(
            engine,
            args.variant,
            config,
            recorder,
            args.host_slots,
            args.lookahead_headroom,
        )

    sampling = SamplingParams(**config["sampling"])
    seed = int(config["seed"])

    # Tiny Triton kernel warmup on one short prompt (1 page, does not touch test sessions).
    warmup_prompt = [[777 + i for i in range(int(engine.config.kv_cache_page_size))]]
    m4.seed_everything(seed)
    recorder.begin_run()
    engine.generate(warmup_prompt, sampling, use_tqdm=False, progress_log_interval=0)
    if hook is not None:
        hook.synchronize()
        hook.l2_store.clear()
    recorder.finish_run()

    turn1_prompts = make_session_prompts(args.sessions, args.prefix_len, seed)
    turn1_out, turn1_sum = run_chunked(
        engine,
        turn1_prompts,
        sampling,
        batch_size=1,
        seed=seed + 101,
        recorder=recorder,
        hook=hook,
    )
    turn1_sum.update({"turn": "turn1", "variant": args.variant, "host_slots": host_slots_used})

    turn2_prompts = build_turn2_prompts(
        turn1_prompts, turn1_out, args.turn_new_tokens, seed + 202
    )
    turn2_out, turn2_sum = run_chunked(
        engine,
        turn2_prompts,
        sampling,
        batch_size=args.concurrency,
        seed=seed + 303,
        recorder=recorder,
        hook=hook,
    )
    turn2_sum.update(
        {
            "turn": "turn2",
            "variant": args.variant,
            "key": f"s{args.sessions}-p{args.prefix_len}-c{args.concurrency}",
            "host_slots": host_slots_used,
            "warmup": False,
        }
    )

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for row in (turn1_sum, turn2_sum):
            f.write(json.dumps(row) + "\n")

    payload = m4.output_payload(turn2_out)
    digest = hashlib.sha256(
        json.dumps([item["full_token_ids"] for item in payload]).encode("utf-8")
    ).hexdigest()
    (args.out / "outputs.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "variant": args.variant,
                        "key": turn2_sum["key"],
                        "seed": seed + 303,
                        "sha256": digest,
                        "requests": payload,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("TURN1:", json.dumps(turn1_sum), flush=True)
    print("TURN2:", json.dumps(turn2_sum), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "bench/m4/trado4b.yaml")
    parser.add_argument("--variant", choices=("b0", "b3", "b3p"), default="b3p")
    parser.add_argument("--model")
    parser.add_argument("--num-pages", type=int)
    parser.add_argument("--host-slots", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sessions", type=int, default=6)
    parser.add_argument("--prefix-len", type=int, default=8192)
    parser.add_argument("--turn-new-tokens", type=int, default=64)
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--max-nfe", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--buffer-size", type=int)
    parser.add_argument("--lookahead-headroom", type=int)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.compare:
        return m4.compare_runs(*args.compare)
    if args.out is None:
        parser.error("--out is required unless --compare is used")
    return run_experiment(args)


if __name__ == "__main__":
    sys.exit(main())
