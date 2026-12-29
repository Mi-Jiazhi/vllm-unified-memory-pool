# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-page selection density from a UNIFIED_KV_MISS_TRACE decode trace.

General principle: a paged cache moves whole pages, but a sparse selector
asks for individual tokens. The redundancy of page-granularity management is
the ratio between the tokens a page carries and the tokens actually consumed
on that page. This script measures, within every (layer, step, request)
attention event, how many selected tokens land on each touched page, and the
same for the miss subset — the density distribution answers "how many tokens
share one page" directly, and 16/density gives the transfer redundancy.

Usage:
    .vllm/bin/python pd_dsv4_run/analyze_page_redundancy.py \
        pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl \
        --output pd_dsv4_run/miss_trace_bs16/analysis_pages/page_density.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def layer_ordinal(layer_name: str) -> int:
    tail = layer_name.rsplit("layers.", 1)[-1]
    return int(tail.split(".", 1)[0])


def main() -> None:
    args = parse_args()
    raw = np.memmap(Path(str(args.trace) + ".bin"), dtype=np.uint8, mode="r")

    sel_hist = np.zeros(64, dtype=np.int64)  # pages by selected-token count
    miss_hist = np.zeros(64, dtype=np.int64)
    sel_entries = 0
    miss_entries = 0
    sel_pages = 0
    miss_pages = 0
    layer_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "sel_entries": 0,
            "sel_pages": 0,
            "miss_entries": 0,
            "miss_pages": 0,
        }
    )
    page_size = None

    with args.trace.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("kind") != "decode_miss":
                continue
            shape = record["shape"]
            n_rows, _width = shape
            page_size = record["storage_block_size"]
            layer = record["layer_name"]

            indices = (
                raw[record["indices_offset_bytes"] : record[
                    "indices_offset_bytes"
                ] + record["indices_nbytes"]]
                .view(np.int32)
                .reshape(shape)
            )
            mask = (
                raw[record["mask_offset_bytes"] : record[
                    "mask_offset_bytes"
                ] + int(np.prod(shape))]
                .view(np.uint8)
                .reshape(shape)
            )

            token_to_req = record.get("token_to_req") or []
            for row in range(min(n_rows, len(token_to_req))):
                valid = indices[row] >= 0
                pages = indices[row] // page_size
                # Selected density: tokens per touched page within the event.
                sel_pages_row, sel_counts = np.unique(
                    pages[valid], return_counts=True
                )
                sel_hist += np.bincount(sel_counts, minlength=64)[:64]
                sel_entries += int(valid.sum())
                sel_pages += len(sel_pages_row)
                miss_row = (mask[row] != 0) & valid
                miss_pages_row, miss_counts = np.unique(
                    pages[miss_row], return_counts=True
                )
                miss_hist += np.bincount(miss_counts, minlength=64)[:64]
                miss_entries += int(miss_row.sum())
                miss_pages += len(miss_pages_row)
                ls = layer_stats[layer]
                ls["sel_entries"] += int(valid.sum())
                ls["sel_pages"] += len(sel_pages_row)
                ls["miss_entries"] += int(miss_row.sum())
                ls["miss_pages"] += len(miss_pages_row)

    def summarize(entries: int, pages: int, hist: np.ndarray) -> dict:
        density = entries / pages if pages else 0.0
        total_pages = int(hist.sum())
        return {
            "token_entries": entries,
            "unique_pages": pages,
            "avg_tokens_per_page": density,
            "page_capacity": page_size,
            "utilization": density / page_size,
            "redundancy_factor": page_size / density if density else 0.0,
            "singleton_page_fraction": (
                int(hist[1]) / total_pages if total_pages else 0.0
            ),
            "density_histogram": {
                str(k): int(hist[k]) for k in range(1, page_size + 1)
            },
        }

    report = {
        "page_size": page_size,
        "selected": summarize(sel_entries, sel_pages, sel_hist),
        "miss": summarize(miss_entries, miss_pages, miss_hist),
        "per_layer": {
            layer: {
                "selected_density": (
                    v["sel_entries"] / v["sel_pages"]
                    if v["sel_pages"]
                    else 0.0
                ),
                "miss_density": (
                    v["miss_entries"] / v["miss_pages"]
                    if v["miss_pages"]
                    else 0.0
                ),
                "sel_entries": v["sel_entries"],
                "sel_pages": v["sel_pages"],
                "miss_entries": v["miss_entries"],
                "miss_pages": v["miss_pages"],
            }
            for layer, v in sorted(
                layer_stats.items(), key=lambda kv: layer_ordinal(kv[0])
            )
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sel = report["selected"]
    mis = report["miss"]
    print(f"page_size={page_size}")
    print(
        "selected: {e} entries over {p} pages → {d:.2f} tokens/page "
        "(utilization {u:.1%}, redundancy {r:.2f}x, singleton pages {s:.1%})".format(
            e=sel_entries, p=sel_pages, d=sel["avg_tokens_per_page"],
            u=sel["utilization"], r=sel["redundancy_factor"],
            s=sel["singleton_page_fraction"],
        )
    )
    print(
        "miss:    {e} entries over {p} pages → {d:.2f} tokens/page "
        "(utilization {u:.1%}, redundancy {r:.2f}x, singleton pages {s:.1%})".format(
            e=miss_entries, p=miss_pages, d=mis["avg_tokens_per_page"],
            u=mis["utilization"], r=mis["redundancy_factor"],
            s=mis["singleton_page_fraction"],
        )
    )
    print("\ndensity histogram (tokens per page → page count):")
    for k in range(1, page_size + 1):
        if sel_hist[k] or miss_hist[k]:
            print(
                f"  {k:2d} tokens: selected_pages={sel_hist[k]:10d} "
                f"miss_pages={miss_hist[k]:10d}"
            )


if __name__ == "__main__":
    main()
