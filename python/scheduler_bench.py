"""Scheduler microbenchmark against the reference Python control plane."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from parity_check import ROOT, make_output, reference_modules


def bench_config(max_reqs):
    from diffulex.config_types import DecodingThresholds

    return SimpleNamespace(
        model="",
        model_name="dream",
        decoding_strategy="multi_bd",
        block_size=4,
        buffer_size=4,
        page_size=8,
        num_pages=4096,
        enable_prefix_caching=True,
        mask_token_id=99,
        eos=-1,
        max_model_len=256,
        max_num_reqs=max_reqs,
        max_num_batched_tokens=4096,
        auto_max_nfe_warmup_steps=8,
        auto_max_nfe_tpf_floor=1.0,
        multi_block_prefix_full=False,
        decoding_thresholds=DecodingThresholds(
            add_block_threshold=0.5,
            semi_complete_threshold=0.5,
            accept_threshold=0.5,
            token_stability_threshold=0.0,
        ),
    )


def run_python(requests, max_reqs):
    request_module, scheduler_module, _ = reference_modules()
    from diffulex.sampling_params import SamplingParams
    config = bench_config(max_reqs)
    scheduler = scheduler_module.MultiBDScheduler(config)

    params = SamplingParams(max_tokens=32)
    for i in range(requests):
        tokens = [1 + i * 1000 + token for token in range(32)]
        req = request_module.MultiBDReq(tokens, params)
        req.page_size = config.page_size
        scheduler.add(req)

    request_steps = 0
    scheduler_steps = 0
    step = 0
    started = time.perf_counter()
    while not scheduler.is_finished() and step < 10000:
        reqs, _ = scheduler.schedule()
        request_steps += len(reqs)
        for req in reqs:
            req.step()
        scheduler.postprocess(reqs, make_output(reqs, step))
        scheduler_steps += 1
        step += 1
    seconds = time.perf_counter() - started

    return {
        "requests": requests,
        "rounds": 1,
        "scheduler_steps": scheduler_steps,
        "request_steps": request_steps,
        "seconds": seconds,
        "steps_per_sec": scheduler_steps / seconds,
        "request_steps_per_sec": request_steps / seconds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--max-reqs", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--binary", default=str(ROOT / "build" / "diffulex_ctrl_bench.exe"))
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    if not args.compare:
        print(json.dumps(run_python(args.requests, args.max_reqs)))
        return 0

    cpp = json.loads(
        subprocess.run(
            [
                args.binary,
                "--requests",
                str(args.requests),
                "--max-reqs",
                str(args.max_reqs),
                "--rounds",
                str(args.rounds),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    python_result = run_python(args.requests, args.max_reqs)
    speedup = cpp["request_steps_per_sec"] / python_result["request_steps_per_sec"]
    print(json.dumps({"cpp": cpp, "python": python_result, "speedup": speedup}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
