# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-page locality and cross-visit stability from a UNIFIED_KV_MISS_TRACE.

General principle: spatial locality of a page in a sparse-selection cache is
the fraction of the page's tokens the selector consumes when it touches the
page; page granularity is only "right" for a page if that fraction is both
high and stable across visits. Stability is a second-order property: a page
whose density fluctuates 1..16 across visits cannot be classified into
always-dense / always-sparse, which is what a placement or fetch policy
would need. This script groups every page visit (one attention event's
selected-token count on that page) by (layer, request, page) — the residency
unit — and reports the mean-density distribution, the per-page coefficient
of variation, and the correlation between consecutive visits.

Usage:
    .vllm/bin/python pd_dsv4_run/analyze_page_locality.py \
        pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl \
        --output pd_dsv4_run/miss_trace_bs16/analysis_pages/page_locality.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Composite key layout: (layer * 64 + req) * 2**16 + page. Layer < 64,
# requests < 64, page < 65536 — fits comfortably in int64.
_PAGE_BITS = 16
_PAGE_MAX = 1 << _PAGE_BITS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--min-visits",
        type=int,
        default=10,
        help="Minimum visits for a page to enter the stability stats.",
    )
    return parser.parse_args()


def layer_ordinal(layer_name: str) -> int:
    tail = layer_name.rsplit("layers.", 1)[-1]
    return int(tail.split(".", 1)[0])


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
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

    # Per-key aggregates: visits, mean, std, CV.
    visits = np.bincount(inverse, minlength=n_keys).astype(np.int64)
    total = np.bincount(inverse, weights=dens, minlength=n_keys)
    total_sq = np.bincount(
        inverse, weights=dens.astype(np.float64) ** 2, minlength=n_keys
    )
    mean = total / np.maximum(visits, 1)
    var = np.maximum(total_sq / np.maximum(visits, 1) - mean**2, 0.0)
    std = np.sqrt(var)
    cv = std / np.maximum(mean, 1e-9)

    # Consecutive-visit correlation. The concatenated arrays are ordered by
    # (step, layer), so a key's visits are NOT adjacent; a stable sort by key
    # groups them while preserving temporal order within each group.
    order = np.argsort(inverse, kind="stable")
    inv_sorted = inverse[order]
    dens_sorted = dens[order]
    pair = inv_sorted[1:] == inv_sorted[:-1]
    x = dens_sorted[:-1][pair].astype(np.float64)
    y = dens_sorted[1:][pair].astype(np.float64)
    consec_r = pearson(x, y)
    # E[next density | current density bucket] — predictability of next visit.
    edges = np.array([0.5, 4.5, 8.5, 12.5, 15.5])
    labels = ["1-4", "5-8", "9-12", "13-15", "16"]
    xb = np.digitize(x, edges)
    cond_next = {
        label: round(float(y[xb == b + 1].mean()), 2) if (xb == b + 1).any() else None
        for b, label in enumerate(labels)
    }

    stable_mask = visits >= args.min_visits
    cv_s = cv[stable_mask]
    visits_mass = int(visits.sum())

    def frac(mask: np.ndarray) -> tuple[float, float]:
        """(page-level fraction, visit-weighted fraction)."""
        if not mask.any():
            return 0.0, 0.0
        return (
            float(mask.sum()) / n_keys,
            float(visits[mask].sum()) / visits_mass,
        )

    thresholds = (4, 8, 12, 16)
    good_pages = {
        f"mean_density>={t}": {
            "page_fraction": frac(mean >= t)[0],
            "visit_weighted_fraction": frac(mean >= t)[1],
        }
        for t in thresholds
    }
    good_stable = {
        f"mean>={t},cv<=0.5": {
            "page_fraction": frac((mean >= t) & (cv <= 0.5))[0],
            "visit_weighted_fraction": frac((mean >= t) & (cv <= 0.5))[1],
        }
        for t in (8, 12)
    }
    stability = {
        "min_visits": args.min_visits,
        "pages_total": n_keys,
        "pages_with_min_visits": int(stable_mask.sum()),
        "median_visits_per_page": float(np.median(visits)),
        "p90_visits_per_page": float(np.percentile(visits, 90)),
        "max_visits": int(visits.max()),
        "median_cv": float(np.median(cv_s)),
        "frac_cv_le_0.25": float((cv_s <= 0.25).mean()),
        "frac_cv_le_0.5": float((cv_s <= 0.5).mean()),
        "frac_cv_le_1.0": float((cv_s <= 1.0).mean()),
        "consecutive_visit_pearson_r": consec_r,
        "E_next_density_given_current_bucket": cond_next,
    }

    report = {
        "page_size": page_size,
        "visits_total": visits_mass,
        "selected_entries_total": int(total.sum()),
        "mean_density_distribution": {
            f"{lo}-{hi}": float(((mean >= lo) & (mean <= hi)).mean())
            for lo, hi in [
                (1, 1),
                (1, 2),
                (2, 4),
                (4, 8),
                (8, 12),
                (12, 16),
                (16, 16),
            ]
        },
        "good_locality_pages": good_pages,
        "good_and_stable_pages": good_stable,
        "stability": stability,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"page_size={page_size} pages={n_keys} visits={visits_mass}")
    print(
        f"visits/page: median={stability['median_visits_per_page']:.0f} "
        f"p90={stability['p90_visits_per_page']:.0f} "
        f"max={stability['max_visits']}"
    )
    print("\nmean-density distribution (page-level):")
    for k, v in report["mean_density_distribution"].items():
        print(f"  {k:>6}: {v:.2%}")
    print("\ngood locality (mean density >= t):")
    for k, v in good_pages.items():
        print(
            f"  {k}: pages {v['page_fraction']:.2%}, "
            f"visit-weighted {v['visit_weighted_fraction']:.2%}"
        )
    print(
        f"\nstability (pages with >= {args.min_visits} visits, n={stable_mask.sum()}):"
    )
    print(f"  median CV = {stability['median_cv']:.3f}")
    print(
        f"  CV<=0.25: {stability['frac_cv_le_0.25']:.2%}  "
        f"CV<=0.5: {stability['frac_cv_le_0.5']:.2%}  "
        f"CV<=1.0: {stability['frac_cv_le_1.0']:.2%}"
    )
    print(f"  consecutive-visit Pearson r = {consec_r:.3f}")
    print(f"  E[next density | current bucket] = {cond_next}")


if __name__ == "__main__":
    main()
