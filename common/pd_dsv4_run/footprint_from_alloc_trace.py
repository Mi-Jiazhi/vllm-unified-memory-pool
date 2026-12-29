#!/usr/bin/env python3
"""Per-request decode KV footprint from a UNIFIED_KV_ALLOC_TRACE run.

Bundled partial-CSA groups share their blocks, so the pool sees max(demand)
over them, not the sum (see kv_cache_coordinator.get_num_blocks_to_allocate_by_pool).
Everything else adds up. Bytes = blocks * packed block stride.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

ALLOC = re.compile(
    r"ukv-alloc: req=(?P<req>\S+) group=(?P<g>\d+) mgr=(?P<mgr>\S+) .*?"
    r"num_tokens=(?P<tok>\d+) total_computed=(?P<tc>\d+) -> blocks=(?P<blk>\d+)"
)
LAYOUT = re.compile(r"packed KV layout: bytes_per_block=(?P<stride>\d+) num_blocks=(?P<nb>\d+)")


def parse(path: Path):
    per_req: dict[str, dict[int, tuple[str, int]]] = defaultdict(dict)
    req_tokens: dict[str, int] = {}
    layouts: list[tuple[int, int]] = []
    for raw in path.read_bytes().splitlines():
        line = raw.decode("utf-8", "replace")
        m = ALLOC.search(line)
        if m:
            req = m["req"]
            g = int(m["g"])
            if g not in per_req[req]:
                per_req[req][g] = (m["mgr"], int(m["blk"]))
                req_tokens[req] = max(req_tokens.get(req, 0), int(m["tc"]))
            continue
        m = LAYOUT.search(line)
        if m:
            layouts.append((int(m["stride"]), int(m["nb"])))
    return per_req, req_tokens, layouts


def footprint(groups: dict[int, tuple[str, int]]) -> tuple[int, int, int]:
    bundled = [b for mgr, b in groups.values() if mgr == "PartialResidencyManager"]
    other = [b for mgr, b in groups.values() if mgr != "PartialResidencyManager"]
    return (max(bundled) if bundled else 0), sum(other), len(bundled)


def main() -> None:
    for arm in sys.argv[1:]:
        path = Path(arm)
        per_req, req_tokens, layouts = parse(path)
        # The real request is the one with the longest prompt; warmups are tiny.
        if not per_req:
            print(f"{path}: no ukv-alloc lines")
            continue
        real = max(per_req, key=lambda r: req_tokens[r])
        # Steady-state pool geometry: the last layout line is the serving engine
        # (earlier ones come from the memory-profiling pass with num_blocks=512).
        stride, num_blocks = max(layouts, key=lambda t: t[1])
        b_bundled, b_other, n_bundled = footprint(per_req[real])
        blocks = b_bundled + b_other
        print(f"\n=== {path}")
        print(f"  traced requests : {len(per_req)}  (prompt tokens: "
              f"{sorted(req_tokens.values())})")
        print(f"  real request    : {real}  total_computed={req_tokens[real]}")
        print(f"  stride          : {stride} B   num_blocks={num_blocks}   "
              f"pool={num_blocks * stride / 2**30:.2f} GiB")
        print(f"  bundled groups  : {n_bundled} -> max demand {b_bundled} blocks")
        print(f"  other groups    : {len(per_req[real]) - n_bundled} -> sum "
              f"{b_other} blocks")
        print(f"  BLOCKS/req      : {blocks}")
        print(f"  BYTES/req       : {blocks * stride / 2**20:.1f} MiB")
        print(f"  wall (pool/req) : {num_blocks // blocks} concurrent requests")


if __name__ == "__main__":
    main()
