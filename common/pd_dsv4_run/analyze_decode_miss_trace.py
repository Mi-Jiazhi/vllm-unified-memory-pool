# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize a UNIFIED_KV_MISS_TRACE decode trace into miss-ratio stats.

General principle: a paged sparse-attention decode step selects top-k token
indices per layer per request, and only a snapshot taken before address
translation can say which of those selections were resident versus remote.
The trace records exactly that snapshot (int32 indices + uint8 remote mask
per layer per step); this script reduces it to the three quantities of
interest — selected token indices, miss token indices, and the miss ratio —
at per-step/per-layer, per-layer, per-request, and overall granularity.

Usage:
    .venv/bin/python pd_dsv4_run/analyze_decode_miss_trace.py \
        pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl \
        --output-dir pd_dsv4_run/miss_trace_bs16/analysis

Outputs (under --output-dir):
    report.json        aggregate stats (overall, per layer, per request,
                       per-step timeline)
    per_step_layer.csv one row per (step, layer): selected / miss / ratio
    miss_indices.jsonl.gz  per (layer, step, request): the miss token indices
                       (raw selector order, deduplicated)
"""

from __future__ import annotations

import argparse
import gzip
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
    # "model.layers.<N>.attn" → N
    tail = layer_name.rsplit("layers.", 1)[-1]
    return int(tail.split(".", 1)[0])


def main() -> None:
    args = parse_args()
    raw_path = Path(str(args.trace) + ".bin")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = np.memmap(raw_path, dtype=np.uint8, mode="r")

    per_layer: dict[str, dict[str, int]] = defaultdict(
        lambda: {"selected": 0, "miss": 0, "steps": 0}
    )
    per_request: dict[str, dict[str, int]] = defaultdict(
        lambda: {"selected": 0, "miss": 0, "steps": 0}
    )
    per_step: dict[int, dict[str, int]] = defaultdict(
        lambda: {"selected": 0, "miss": 0, "layers": 0}
    )
    csv_rows = [("step", "layer", "selected", "miss", "miss_ratio")]
    miss_records: list[str] = []
    total_selected = 0
    total_miss = 0
    topk_width = None
    storage_block_size = None

    with args.trace.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("kind") != "decode_miss":
                continue
            shape = record["shape"]
            n_rows, width = shape
            topk_width = width
            storage_block_size = record["storage_block_size"]
            step = record["token_step"]
            layer = record["layer_name"]

            indices = (
                raw[record["indices_offset_bytes"] : record[
                    "indices_offset_bytes"
                ] + record["indices_nbytes"]]
                .view(np.int32)
                .reshape(shape)
            )
            n_entries = int(np.prod(shape))
            mask = (
                raw[record["mask_offset_bytes"] : record[
                    "mask_offset_bytes"
                ] + n_entries]
                .view(np.uint8)
                .reshape(shape)
            )
            valid = indices >= 0
            n_selected = int(valid.sum())
            n_miss = int((mask != 0).sum())

            per_layer[layer]["selected"] += n_selected
            per_layer[layer]["miss"] += n_miss
            per_layer[layer]["steps"] += 1
            per_step[step]["selected"] += n_selected
            per_step[step]["miss"] += n_miss
            per_step[step]["layers"] += 1
            total_selected += n_selected
            total_miss += n_miss
            ratio = n_miss / n_selected if n_selected else 0.0
            csv_rows.append(
                (step, layer, n_selected, n_miss, f"{ratio:.6f}")
            )

            # Per-request accumulation over actual (unpadded) rows; the miss
            # index dump is emitted only for rows with at least one miss.
            token_to_req = record.get("token_to_req") or []
            request_ids = record.get("request_ids") or []
            for row in range(min(n_rows, len(token_to_req))):
                req_idx = token_to_req[row]
                req_id = (
                    request_ids[req_idx]
                    if req_idx < len(request_ids)
                    else f"req{req_idx}"
                )
                miss_idx = indices[row][mask[row] != 0].tolist()
                per_request[req_id]["selected"] += int(valid[row].sum())
                per_request[req_id]["miss"] += len(miss_idx)
                per_request[req_id]["steps"] += 1
                if not miss_idx:
                    continue
                deduped = sorted(set(miss_idx))
                miss_records.append(
                    json.dumps(
                        {
                            "layer": layer,
                            "step": step,
                            "request_id": req_id,
                            "row": int(row),
                            "miss_token_indices": miss_idx,
                            "miss_token_indices_sorted": deduped,
                            "miss_pages_sorted": sorted(
                                {i // storage_block_size for i in deduped}
                            ),
                        },
                        separators=(",", ":"),
                    )
                )

    def stats(selected: int, miss: int) -> dict[str, float | int]:
        return {
            "selected": selected,
            "miss": miss,
            "miss_ratio": miss / selected if selected else 0.0,
        }

    layer_stats = {
        layer: {
            **stats(v["selected"], v["miss"]),
            "steps": v["steps"],
        }
        for layer, v in sorted(per_layer.items(), key=lambda kv: layer_ordinal(kv[0]))
    }
    request_stats = {
        req: {**stats(v["selected"], v["miss"]), "steps": v["steps"]}
        for req, v in per_request.items()
    }
    step_timeline = [
        {"step": step, **stats(v["selected"], v["miss"]), "layers": v["layers"]}
        for step, v in sorted(per_step.items())
    ]

    report = {
        "trace": str(args.trace),
        "topk_width": topk_width,
        "storage_block_size": storage_block_size,
        "layers_traced": len(per_layer),
        "decode_steps_traced": len(per_step),
        "overall": stats(total_selected, total_miss),
        "per_layer": layer_stats,
        "per_request": request_stats,
        "per_step": step_timeline,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "per_step_layer.csv").open("w", encoding="utf-8") as out:
        for row in csv_rows:
            out.write(",".join(str(cell) for cell in row) + "\n")
    with gzip.open(args.output_dir / "miss_indices.jsonl.gz", "wt") as out:
        for record in miss_records:
            out.write(record + "\n")

    print(f"layers_traced={len(per_layer)} steps_traced={len(per_step)}")
    print(
        f"overall: selected={total_selected} miss={total_miss} "
        f"miss_ratio={report['overall']['miss_ratio']:.4%}"
    )
    print("\nper-layer:")
    for layer, v in layer_stats.items():
        print(
            f"  {layer}: selected={v['selected']} miss={v['miss']} "
            f"ratio={v['miss_ratio']:.4%} steps={v['steps']}"
        )


if __name__ == "__main__":
    main()
