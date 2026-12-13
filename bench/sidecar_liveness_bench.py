"""Measure the fallback live-page scan used when no allocator free hook exists."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("DIFFULEX_CTRL_BUILD_DIR", ROOT / "build"))
sys.path.insert(0, str(BUILD / "python"))
sys.path.insert(0, str(ROOT / "python"))

import diffulex_ctrl as dc  # noqa: E402


class Scheduler:
    def __init__(self, reqs):
        self.running_reqs = reqs
        self.waiting_reqs = []


def main() -> int:
    requests = 16
    for pages_per_req in (512, 2048, 4096):
        reqs = [
            SimpleNamespace(
                page_table=list(
                    range(r * pages_per_req, (r + 1) * pages_per_req)
                )
            )
            for r in range(requests)
        ]
        hook = dc.DiffulexKvOffloadHook.__new__(dc.DiffulexKvOffloadHook)
        hook._scheduler = Scheduler(reqs)
        offload = dc.DiffulexKvOffload(
            num_pages=requests * pages_per_req,
            page_size=8,
            host_slots=0,
            bytes_per_token=1,
        )
        offload.release_unseen(hook._live_page_ids())

        steps = 30
        started = time.perf_counter()
        for _ in range(steps):
            offload.release_unseen(hook._live_page_ids())
        seconds = (time.perf_counter() - started) / steps
        print(
            f"pages_per_req={pages_per_req} "
            f"pages={requests * pages_per_req} "
            f"us_per_step={seconds * 1e6:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
