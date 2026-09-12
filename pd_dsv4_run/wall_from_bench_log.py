#!/usr/bin/env python3
"""Locate the KV capacity wall from a bench_pd_ttft_tpot.sh sweep log.

The wall is where the pool stops admitting more concurrency. The only
trustworthy evidence is a saturated usage gauge together with a non-zero
preemption count -- the engine's "GPU KV cache size: N tokens" line is an
estimate (max_concurrency * max_model_len) and must not be used.

Reads the per-point JSON summaries that bench_pd_ttft_tpot.py prints, and the
served pool geometry from the "packed KV layout" line.
"""

import json
import re
import sys
from pathlib import Path

LAYOUT = re.compile(
    r"packed KV layout: bytes_per_block=(?P<stride>\d+) num_blocks=(?P<nb>\d+)"
)


def summaries(bench_log: Path) -> list[dict]:
    text = bench_log.read_text(errors="replace")
    out, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(obj, dict) and "decode_concurrency" in obj:
                        out.append(obj)
                start = None
    return out


def pool(decode_log: Path) -> tuple[int, int]:
    best = (0, 0)
    for raw in decode_log.read_bytes().splitlines():
        m = LAYOUT.search(raw.decode("utf-8", "replace"))
        if m and int(m["nb"]) > best[1]:
            best = (int(m["stride"]), int(m["nb"]))
    return best


def main() -> None:
    for arm in sys.argv[1:]:
        d = Path(arm)
        stride, num_blocks = pool(d / "decode.log")
        print(f"\n=== {d.name}   stride={stride} B  num_blocks={num_blocks}  "
              f"pool={num_blocks * stride / 1e6:.1f} MB")
        print(f"{'bs':>4} {'peak_run':>9} {'peak_wait':>10} {'kv_usage':>9} "
              f"{'preempt':>8} {'blocks_used':>12} {'blk/req':>8} {'tpot_p50':>9}")
        wall = None
        for s in summaries(d / "bench.log"):
            c = s["decode_concurrency"]
            bs = s.get("num_requests") or s.get("requests") or s["label"].split("bs")[-1]
            used = c["peak_kv_usage"] * num_blocks
            per = used / c["peak_running"] if c["peak_running"] > 0 else 0
            print(f"{str(bs):>4} {c['peak_running']:>9} {c['peak_waiting']:>10} "
                  f"{c['peak_kv_usage']:>9.4f} {c['preemptions']:>8} "
                  f"{used:>12.0f} {per:>8.1f} {s['tpot_s']['p50']:>9.4f}")
            if wall is None and (c["preemptions"] > 0 or c["peak_kv_usage"] >= 0.95):
                wall = c["peak_running"]
        if wall is not None:
            print(f"  --> wall reached at peak_running={wall}")
        else:
            print("  --> wall NOT reached (no preemption, usage never >= 95%)")


if __name__ == "__main__":
    main()
