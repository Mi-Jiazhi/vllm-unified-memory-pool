# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cross-layer similarity of page density from a UNIFIED_KV_MISS_TRACE.

General principle: in a per-layer-paged cache, the placement policy pays per
layer, so the value of a density observation depends on whether density is a
property of the (sequence position) page itself or of the (layer, page) pair.
If page density transfers across layers, one layer's observation (e.g. taken
during prefill at the first CSA layer) can drive all layers' decisions; if
not, each layer must learn its own. This script builds the per-layer mean
density of every (request, page) and measures the cross-layer correlation,
the dense-page overlap, and how much of the spread is across layers versus
across time within a layer.

Usage:
    .vllm/bin/python pd_dsv4_run/analyze_page_crosslayer.py \
        pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl \
        --output pd_dsv4_run/miss_trace_bs16/analysis_pages/page_crosslayer.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

_PAGE_BITS = 16
_PAGE_MAX = 1 << _PAGE_BITS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def layer_ordinal(layer_name: str) -> int:
    tail = layer_name.rsplit("layers.", 1)[-1]
    return int(tail.split(".", 1)[0])


def masked_pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return float("nan")
    x, y = a[mask], b[mask]
    xm, ym = x - x.mean(), y - y.mean()
    denom = np.sqrt((xm**2).sum() * (ym**2).sum())
    return float((xm * ym).sum() / denom) if denom else float("nan")


def main() -> None:
    args = parse_args()
    raw = np.memmap(Path(str(args.trace) + ".bin"), dtype=np.uint8, mode="r")

    req_to_id: dict[str, int] = {}
    chunk_keys: list[np.ndarray] = []
    chunk_dens: list[np.ndarray] = []
    page_size = None

    with args.trace.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("kind") != "decode_miss":
                continue
            shape = record["shape"]
            n_rows, _width = shape
            page_size = record["storage_block_size"]
            layer = layer_ordinal(record["layer_name"])

            indices = (
                raw[
                    record["indices_offset_bytes"] : record["indices_offset_bytes"]
                    + record["indices_nbytes"]
                ]
                .view(np.int32)
                .reshape(shape)
            )
            token_to_req = record.get("token_to_req") or []
            request_ids = record.get("request_ids") or []
            for row in range(min(n_rows, len(token_to_req))):
                req_idx = token_to_req[row]
                req_id = (
                    request_ids[req_idx]
                    if req_idx < len(request_ids)
                    else f"req{req_idx}"
                )
                if req_id not in req_to_id:
                    req_to_id[req_id] = len(req_to_id)
                req_i = req_to_id[req_id]
                valid = indices[row] >= 0
                pages = indices[row] // page_size
                upages, counts = np.unique(pages[valid], return_counts=True)
                composite = (layer * 64 + req_i) * _PAGE_MAX + upages
                chunk_keys.append(composite)
                chunk_dens.append(counts.astype(np.int16))

    keys = np.concatenate(chunk_keys)
    dens = np.concatenate(chunk_dens)
    uniq, inverse = np.unique(keys, return_inverse=True)
    n_keys = len(uniq)

    visits = np.bincount(inverse, minlength=n_keys).astype(np.int64)
    total = np.bincount(inverse, weights=dens, minlength=n_keys)
    total_sq = np.bincount(
        inverse, weights=dens.astype(np.float64) ** 2, minlength=n_keys
    )
    key_mean = total / np.maximum(visits, 1)
    # Within-layer temporal std per key (across the page's visits).
    key_var = np.maximum(total_sq / np.maximum(visits, 1) - key_mean**2, 0.0)
    key_std = np.sqrt(key_var)

    # Decode keys into (layer, row=(req,page), page).
    key_layer = (uniq // _PAGE_MAX) // 64
    key_req = (uniq // _PAGE_MAX) % 64
    key_page = uniq % _PAGE_MAX
    row_key = key_req * _PAGE_MAX + key_page  # (req, page) identity
    row_ids, row_inv = np.unique(row_key, return_inverse=True)
    n_rows_total = len(row_ids)
    layers = np.unique(key_layer)
    n_layers = len(layers)
    layer_index = {int(v): i for i, v in enumerate(layers)}

    # Dense matrix: rows = (req, page), cols = layers, value = mean density.
    mat = np.full((n_rows_total, n_layers), np.nan)
    mat[row_inv, [layer_index[int(v)] for v in key_layer]] = key_mean

    # Pairwise cross-layer Pearson r.
    pair_r = np.full((n_layers, n_layers), np.nan)
    for i in range(n_layers):
        for j in range(n_layers):
            if i != j:
                pair_r[i, j] = masked_pearson(mat[:, i], mat[:, j])
    off_diag = pair_r[~np.isnan(pair_r)]
    avg_r = float(off_diag.mean()) if len(off_diag) else float("nan")

    # Dense-page overlap: pages with mean >= 8 in one layer — how often also
    # >= 8 in another layer (conditional on both observed).
    dense = mat >= 8
    dense_overlap = []
    for i in range(n_layers):
        for j in range(n_layers):
            if i == j:
                continue
            both = dense[:, i] & np.isfinite(mat[:, j])
            if both.sum() == 0:
                continue
            dense_overlap.append(float(dense[both, j].mean()))
    dense_overlap = float(np.mean(dense_overlap)) if dense_overlap else float("nan")

    # Spread decomposition per page: std of layer means (across layers)
    # versus mean of within-layer temporal std.
    across_layer_std = np.nanstd(mat, axis=1)
    within_layer_std = np.zeros(n_rows_total)
    counts = np.zeros(n_rows_total)
    np.add.at(within_layer_std, row_inv, key_std)
    np.add.at(counts, row_inv, 1)
    within_layer_std /= np.maximum(counts, 1)

    # E[other-layer density | layer-0 (first CSA layer) bucket]
    ref = mat[:, 0]
    edges = np.array([0.5, 4.5, 8.5, 12.5, 15.5])
    labels = ["1-4", "5-8", "9-12", "13-15", "16"]
    ref_b = np.digitize(ref, edges)
    cond_other = {}
    for b, label in enumerate(labels):
        rowsel = ref_b == b + 1
        others = mat[rowsel][:, 1:]
        cond_other[label] = {
            "pages": int(rowsel.sum()),
            "mean_density_other_layers": (
                round(float(np.nanmean(others)), 2) if rowsel.sum() else None
            ),
            "frac_dense_in_other_layers": (
                round(float(np.nanmean(others >= 8)), 3) if rowsel.sum() else None
            ),
        }

    report = {
        "page_size": page_size,
        "pages_total": n_rows_total,
        "layers": [int(v) for v in layers],
        "avg_pairwise_pearson_r": avg_r,
        "pairwise_pearson_r_matrix": [
            [None if np.isnan(v) else round(float(v), 3) for v in row] for row in pair_r
        ],
        "dense_page_overlap_prob": dense_overlap,
        "spread_decomposition": {
            "median_across_layer_std_of_means": float(np.nanmedian(across_layer_std)),
            "median_within_layer_temporal_std": float(np.nanmedian(within_layer_std)),
        },
        "E_other_layers_given_first_csa_layer_bucket": cond_other,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"page_size={page_size} pages={n_rows_total} layers={n_layers}")
    print(f"avg pairwise cross-layer Pearson r = {avg_r:.3f}")
    print(f"P(dense in layer j | dense(>=8) in layer i) = {dense_overlap:.3f}")
    print(
        "spread: across-layer std of layer-means = "
        f"{report['spread_decomposition']['median_across_layer_std_of_means']:.2f}"
        ", within-layer temporal std = "
        f"{report['spread_decomposition']['median_within_layer_temporal_std']:.2f}"
    )
    print("\nE[other layers | first-CSA-layer bucket]:")
    for label, v in cond_other.items():
        print(
            f"  {label:>6}: pages={v['pages']:5d} "
            f"other_mean={v['mean_density_other_layers']} "
            f"P(dense elsewhere)={v['frac_dense_in_other_layers']}"
        )
    print("\npairwise r (first 6 layers):")
    for row in pair_r[:6, :6]:
        print("  " + " ".join(f"{v:6.3f}" if np.isfinite(v) else "   nan" for v in row))


if __name__ == "__main__":
    main()
