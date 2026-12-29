#!/usr/bin/env python3
"""Diff the packed KV geometry of two engines from their startup logs.

The producer and consumer size their blocks independently (see
``use_packed_region_split``), and the peer-fetch copy engine addresses the
producer's pool with one flat ``block_id * frame_stride + layer_offset``
formula. Whether that formula stays correct -- and whether the whole-frame
transfer path may be unlocked at all -- is a property of the two geometries,
so it is worth reading off the logs rather than re-deriving.

Both facts are already logged at engine init by ``_get_kv_cache_config_packed``
(``vllm/v1/core/kv_cache_utils.py``): one ``packed KV layout:`` line with the
block width, block count and region map, and one ``packed group N:`` line per
KV cache group. Parsing them avoids rebuilding a synthetic spec set, which is
easy to get subtly wrong.

Usage:
    python pd_dsv4_run/diff_packed_geometry.py PREFILL_LOG DECODE_LOG

Exit status is 1 when the two sides disagree on anything the whole-frame
transfer path depends on.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field

LAYOUT_RE = re.compile(
    r"packed KV layout: bytes_per_block=(\d+) num_blocks=(\d+) regions=(\[.*\])"
)
GROUP_RE = re.compile(
    r"packed group (\d+): spec=(\S+) layers=(\d+) block_size=(\S+) "
    r"page_size=(\S+) first=(\S+) last=(\S+)"
)


@dataclass
class Group:
    index: int
    spec: str
    layers: int
    block_size: str
    page_size: str
    first: str
    last: str

    def key(self) -> tuple:
        return (self.index, self.spec, self.layers, self.block_size, self.page_size)


@dataclass
class Geometry:
    label: str
    block_width: int = 0
    num_blocks: int = 0
    regions: list[dict] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)

    @property
    def region_sizes(self) -> list[int]:
        return [int(r["bytes"]) for r in self.regions]

    @property
    def pool_bytes(self) -> int:
        return self.block_width * self.num_blocks


def parse(path: str, label: str) -> Geometry:
    """Read the last layout report in the log (earlier ones are dry runs)."""
    geo = Geometry(label=label)
    layouts: list[tuple[int, int, list[dict]]] = []
    groups_by_index: dict[int, Group] = {}
    with open(path, errors="replace") as handle:
        for line in handle:
            match = LAYOUT_RE.search(line)
            if match:
                layouts.append(
                    (
                        int(match.group(1)),
                        int(match.group(2)),
                        ast.literal_eval(match.group(3)),
                    )
                )
                continue
            match = GROUP_RE.search(line)
            if match:
                group = Group(
                    index=int(match.group(1)),
                    spec=match.group(2),
                    layers=int(match.group(3)),
                    block_size=match.group(4),
                    page_size=match.group(5),
                    first=match.group(6),
                    last=match.group(7),
                )
                # A later report supersedes an earlier one for the same index.
                groups_by_index[group.index] = group
    if not layouts:
        raise SystemExit(f"{path}: no 'packed KV layout:' line found")
    # The real pool is the largest allocation; probe passes size a tiny one.
    geo.block_width, geo.num_blocks, geo.regions = max(layouts, key=lambda x: x[1])
    geo.groups = [groups_by_index[i] for i in sorted(groups_by_index)]
    return geo


def summarise(geo: Geometry) -> None:
    print(f"--- {geo.label}")
    print(
        f"    block_width = {geo.block_width:,} B    "
        f"num_blocks = {geo.num_blocks:,}    "
        f"pool = {geo.pool_bytes / 2**30:.2f} GiB"
    )
    print(f"    regions     = {len(geo.regions)} "
          f"(widest {max(geo.region_sizes):,} B)")
    for i, region in enumerate(geo.regions):
        slots = region.get("slots_by_page_size", {})
        print(f"      [{i:>2}] {int(region['bytes']):>9,} B  "
              f"slots={ {int(k): int(v) for k, v in slots.items()} }")
    print(f"    groups      = {len(geo.groups)}")
    kinds: dict[tuple, int] = {}
    for group in geo.groups:
        kinds[(group.block_size, group.page_size)] = (
            kinds.get((group.block_size, group.page_size), 0) + 1
        )
    for (block_size, page_size), count in sorted(kinds.items()):
        print(f"      block_size={block_size:<5} page_size={page_size:<9} "
              f"x{count} group(s)")


def diff(a: Geometry, b: Geometry) -> list[str]:
    """Return the disagreements that the whole-frame transfer path cares about."""
    problems: list[str] = []
    if a.block_width != b.block_width:
        problems.append(
            f"block_width differs: {a.label}={a.block_width:,} "
            f"vs {b.label}={b.block_width:,} -> whole-frame transfer stays "
            "fail-closed (pull_worker.py guard), handoff-less requests rejected"
        )
    if len(a.groups) != len(b.groups):
        problems.append(
            f"group count differs: {a.label}={len(a.groups)} "
            f"vs {b.label}={len(b.groups)} -> the P/D handoff carries one "
            "block-id list per group, so the grouping must match"
        )
    else:
        for ga, gb in zip(a.groups, b.groups):
            if ga.key() != gb.key():
                problems.append(
                    f"group {ga.index} differs: "
                    f"{a.label}(layers={ga.layers}, bs={ga.block_size}, "
                    f"page={ga.page_size}) vs "
                    f"{b.label}(layers={gb.layers}, bs={gb.block_size}, "
                    f"page={gb.page_size})"
                )
    if len(a.regions) != len(b.regions):
        problems.append(
            f"region count differs: {a.label}={len(a.regions)} "
            f"vs {b.label}={len(b.regions)} -> block-internal byte layout is "
            "asymmetric; only the geometry-independent per-layer path is safe"
        )
    else:
        for i, (ra, rb) in enumerate(zip(a.regions, b.regions)):
            if ra != rb:
                problems.append(f"region {i} differs: {ra} vs {rb}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefill_log")
    parser.add_argument("decode_log")
    args = parser.parse_args()

    producer = parse(args.prefill_log, "prefill")
    consumer = parse(args.decode_log, "decode")
    summarise(producer)
    summarise(consumer)

    print("\n=== capacity ===")
    for geo in (producer, consumer):
        print(f"    {geo.label:<8} {geo.num_blocks:,} blocks")
    if producer.num_blocks and consumer.num_blocks:
        print(f"    prefill/decode block ratio = "
              f"{producer.num_blocks / consumer.num_blocks:.3f}")

    print("\n=== geometry diff ===")
    problems = diff(producer, consumer)
    if not problems:
        print("    identical: both sides pack a block the same way.")
        return 0
    for problem in problems:
        print(f"    [x] {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
