# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Page-granularity statistics from a UNIFIED_KV_MISS_TRACE decode trace.

General principle: a sparse selector picks token indices, but a paged cache
moves and tracks whole pages, so the cost-relevant quantities are page-level.
Each selected token maps to exactly one logical page (``token // page_size``),
and the page numbering is per-request (the selector indexes within one
sequence), so unique-page counting must key on (request, page); a union
across requests would be meaningless. This script reports, on top of the
entry-level counts, the page working set: unique pages selected and unique
pages hit by at least one miss, at per-step/per-layer, per-layer, per-request
and overall granularity.

Usage:
    .venv/bin/python pd_dsv4_run/analyze_decode_miss_pages.py \
        pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl \
        --output-dir pd_dsv4_run/miss_trace_bs16/analysis_pages
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, help="miss_trace.jsonl from the run")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def layer_ordinal(layer_name: str) -> int:
    tail = layer_name.rsplit("layers.", 1)[-1]
    return int(tail.split(".", 1)[0])


def main() -> None:
    args = parse_args()
    raw = np.memmap(Path(str(args.trace) + ".bin"), dtype=np.uint8, mode="r")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Page-entry counts (with multiplicity: one per selected/miss token
    # entry) and unique-page counts (per request-row per event).
    layer_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "selected_pages": 0,  # entry-level page touches
            "miss_pages": 0,
            "unique_selected_pages": 0,  # per-row working sets, summed
            "unique_miss_pages": 0,
            "steps": 0,
        }
    )
    # Per-request page unions over the whole run (page space is per request,
    # so the union is within one request; across layers/steps it is valid).
    request_pages: dict[str, dict[str, set[int]]] = defaultdict(
        lambda: {"selected": set(), "miss": set()}
    )
    step_rows = []  # (step, layer, row-request, unique sel, unique miss)
    total_sel_pages = 0
    total_miss_pages = 0
    total_unique_sel = 0
    total_unique_miss = 0
    page_size = None

    with args.trace.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("kind") != "decode_miss":
                continue
            shape = record["shape"]
            n_rows, _width = shape
            page_size = record["storage_block_size"]
            step = record["token_step"]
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
            valid = indices >= 0
            pages = indices // page_size  # -1 entries stay -1

            sel_entries = int(valid.sum())
            miss_entries = int((mask != 0).sum())
            layer_stats[layer]["selected_pages"] += sel_entries
            layer_stats[layer]["miss_pages"] += miss_entries
            layer_stats[layer]["steps"] += 1
            total_sel_pages += sel_entries
            total_miss_pages += miss_entries

            token_to_req = record.get("token_to_req") or []
            request_ids = record.get("request_ids") or []
            for row in range(min(n_rows, len(token_to_req))):
                req_idx = token_to_req[row]
                req_id = (
                    request_ids[req_idx]
                    if req_idx < len(request_ids)
                    else f"req{req_idx}"
                )
                row_valid = valid[row]
                row_sel_pages = pages[row][row_valid]
                row_miss_mask = (mask[row] != 0) & row_valid
                row_miss_pages = pages[row][row_miss_mask]
                u_sel = np.unique(row_sel_pages)
                u_miss = np.unique(row_miss_pages)
                layer_stats[layer]["unique_selected_pages"] += len(u_sel)
                layer_stats[layer]["unique_miss_pages"] += len(u_miss)
                total_unique_sel += len(u_sel)
                total_unique_miss += len(u_miss)
                request_pages[req_id]["selected"].update(u_sel.tolist())
                request_pages[req_id]["miss"].update(u_miss.tolist())
                step_rows.append(
                    (step, layer, req_id, len(u_sel), len(u_miss))
                )

    def ratio(miss: int, sel: int) -> float:
        return miss / sel if sel else 0.0

    layer_report = {
        layer: {
            "selected_pages": v["selected_pages"],
            "miss_pages": v["miss_pages"],
            "page_miss_ratio": ratio(v["miss_pages"], v["selected_pages"]),
            "unique_selected_pages": v["unique_selected_pages"],
            "unique_miss_pages": v["unique_miss_pages"],
            "unique_page_miss_ratio": ratio(
                v["unique_miss_pages"], v["unique_selected_pages"]
            ),
            "avg_unique_selected_pages_per_step_req": (
                v["unique_selected_pages"] / v["steps"]
            ),
            "steps": v["steps"],
        }
        for layer, v in sorted(
            layer_stats.items(), key=lambda kv: layer_ordinal(kv[0])
        )
    }
    request_report = {
        req: {
            "unique_selected_pages": len(v["selected"]),
            "unique_miss_pages": len(v["miss"]),
            "unique_page_miss_ratio": ratio(len(v["miss"]), len(v["selected"])),
        }
        for req, v in request_pages.items()
    }
    overall = {
        "page_size_compressed_tokens": page_size,
        "selected_pages_entry_level": total_sel_pages,
        "miss_pages_entry_level": total_miss_pages,
        "page_miss_ratio_entry_level": ratio(total_miss_pages, total_sel_pages),
        # Unique pages summed over (step, layer, request-row) events: the
        # aggregate per-event working set ("pages touched per attention
        # event", counting the same page again in later events).
        "unique_selected_pages_per_event_sum": total_unique_sel,
        "unique_miss_pages_per_event_sum": total_unique_miss,
        "unique_page_miss_ratio_per_event": ratio(
            total_unique_miss, total_unique_sel
        ),
        # Distinct (request, page) pairs over the whole run — the true total
        # page footprint, since page numbering is per-request.
        "distinct_request_pages_selected": sum(
            len(v["selected"]) for v in request_pages.values()
        ),
        "distinct_request_pages_missed": sum(
            len(v["miss"]) for v in request_pages.values()
        ),
        "distinct_page_miss_ratio": ratio(
            sum(len(v["miss"]) for v in request_pages.values()),
            sum(len(v["selected"]) for v in request_pages.values()),
        ),
    }

    report = {
        "trace": str(args.trace),
        "overall": overall,
        "per_layer": layer_report,
        "per_request": request_report,
    }
    (args.output_dir / "page_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "per_step_layer_request_pages.csv").open(
        "w", encoding="utf-8"
    ) as out:
        out.write("step,layer,request_id,unique_selected_pages,unique_miss_pages\n")
        for step, layer, req, u_sel, u_miss in step_rows:
            out.write(f"{step},{layer},{req},{u_sel},{u_miss}\n")

    print(f"page_size (compressed tokens/page) = {page_size}")
    print(
        "entry-level page touches: selected="
        f"{total_sel_pages} miss={total_miss_pages} "
        f"ratio={overall['page_miss_ratio_entry_level']:.4%}"
    )
    print(
        "per-event unique pages (summed): selected="
        f"{total_unique_sel} miss={total_unique_miss} "
        f"ratio={overall['unique_page_miss_ratio_per_event']:.4%}"
    )
    print(
        "distinct (request, page) over run: selected="
        f"{overall['distinct_request_pages_selected']} "
        f"miss={overall['distinct_request_pages_missed']} "
        f"ratio={overall['distinct_page_miss_ratio']:.4%}"
    )
    print("\nper-layer (per-event unique pages, averaged per step per request):")
    for layer, v in layer_report.items():
        print(
            f"  {layer}: uniq_sel={v['unique_selected_pages']} "
            f"uniq_miss={v['unique_miss_pages']} "
            f"ratio={v['unique_page_miss_ratio']:.4%} "
            f"avg_sel/step={v['avg_unique_selected_pages_per_step_req']:.1f}"
        )
    print("\nper-request (distinct pages over the run):")
    for req, v in sorted(
        request_report.items(), key=lambda kv: -kv[1]["unique_page_miss_ratio"]
    ):
        print(
            f"  {req[-12:]}: sel={v['unique_selected_pages']} "
            f"miss={v['unique_miss_pages']} "
            f"ratio={v['unique_page_miss_ratio']:.4%}"
        )


if __name__ == "__main__":
    main()
