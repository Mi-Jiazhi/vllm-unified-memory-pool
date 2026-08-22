# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Intra-page token-identity stability from a UNIFIED_KV_MISS_TRACE.

General principle: for sub-page caching to work, a page's selection must not
only be sparse (few tokens per visit) but *consistently the same few tokens*
— otherwise a cached token subset never matches the next visit. This script
tests identity stability with a split experiment on every (layer, request,
page): visits are split into even/odd halves of each page's visit sequence;
the even half defines a "hot token set" (top-K slots by selection frequency,
K = the page's observed density); the odd half measures what fraction of
actually-selected tokens that hot set covers. A random-subset selector of
size K would cover K/16; identity-stable pages approach 1.0.

It also reports marginal concentration: per-slot selection probability p_t,
its max, and normalized entropy (uniform selection → 1.0, one fixed token
→ 0.0), against the uniform null.

Usage:
    .vllm/bin/python pd_dsv4_run/analyze_page_token_identity.py \
        pd_dsv4_run/miss_trace_bs16/miss_trace.jsonl \
        --output pd_dsv4_run/miss_trace_bs16/analysis_pages/token_identity.json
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
    parser.add_argument(
        "--min-visits",
        type=int,
        default=8,
        help="Minimum total visits for a page to enter the split stats.",
    )
    return parser.parse_args()


def layer_ordinal(layer_name: str) -> int:
    tail = layer_name.rsplit("layers.", 1)[-1]
    return int(tail.split(".", 1)[0])


def main() -> None:
    args = parse_args()
    raw = np.memmap(Path(str(args.trace) + ".bin"), dtype=np.uint8, mode="r")

    req_to_id: dict[str, int] = {}
    chunk_keys: list[np.ndarray] = []
    chunk_masks: list[np.ndarray] = []  # uint16 per (key visit): token bitmask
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
                raw[record["indices_offset_bytes"] : record[
                    "indices_offset_bytes"
                ] + record["indices_nbytes"]]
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
                sel = indices[row][indices[row] >= 0]
                pages_r = sel // page_size
                offs = sel % page_size
                upages, inv = np.unique(pages_r, return_inverse=True)
                bits = np.zeros(len(upages), dtype=np.uint16)
                np.bitwise_or.at(
                    bits, inv, (1 << offs).astype(np.uint16)
                )
                composite = (layer * 64 + req_i) * _PAGE_MAX + upages
                chunk_keys.append(composite)
                chunk_masks.append(bits)

    keys = np.concatenate(chunk_keys)
    masks = np.concatenate(chunk_masks)
    uniq, inverse = np.unique(keys, return_inverse=True)
    n_keys = len(uniq)

    # Group visits by key, temporal order preserved (stable sort).
    order = np.argsort(inverse, kind="stable")
    inv_sorted = inverse[order]
    masks_sorted = masks[order]
    # Even/odd split by rank within each key's visit sequence.
    starts = np.searchsorted(inv_sorted, np.arange(n_keys), side="left")
    sizes = np.bincount(inv_sorted, minlength=n_keys).astype(np.int64)
    rank = np.arange(len(inv_sorted)) - np.repeat(starts, sizes)
    parity = rank % 2  # 0 = "train" half, 1 = "test" half

    def slot_counts(sel_parity: np.ndarray) -> np.ndarray:
        """n_keys x 16 per-slot selection counts over the chosen visits."""
        counts = np.zeros(n_keys * page_size, dtype=np.float64)
        for slot in range(page_size):
            bit = ((masks_sorted >> slot) & 1).astype(np.float64) * sel_parity
            counts[slot::page_size] += np.bincount(
                inv_sorted, weights=bit, minlength=n_keys
            )
        return counts.reshape(n_keys, page_size)

    even = parity == 0
    odd = ~even
    even_counts = slot_counts(even.astype(np.float64))
    odd_counts = slot_counts(odd.astype(np.float64))
    all_counts = even_counts + odd_counts

    visits = sizes.astype(np.float64)
    even_visits = np.bincount(inv_sorted, weights=even, minlength=n_keys)
    odd_visits = visits - even_visits

    # --- Split experiment: hot set from even, coverage on odd. ---
    eligible = (
        (visits >= args.min_visits)
        & (even_visits > 0)
        & (odd_visits > 0)
    )
    ei = np.nonzero(eligible)[0]
    even_total = even_counts.sum(axis=1)
    K = np.ceil(even_total[ei] / np.maximum(even_visits[ei], 1)).astype(int)
    K = np.clip(K, 1, page_size)
    # Rank slots by even-visit frequency; top K per page = hot set.
    sub = even_counts[ei]
    order_slots = np.argsort(sub, axis=1, kind="stable")
    slot_rank = np.empty_like(order_slots)
    rows = np.arange(len(ei))[:, None]
    slot_rank[rows, order_slots] = np.arange(page_size)[None, :]
    hot = slot_rank >= (page_size - K[:, None])  # bool n_eligible x 16
    covered = np.where(hot, odd_counts[ei], 0.0).sum(axis=1)
    odd_total = odd_counts[ei].sum(axis=1)
    coverage = covered / np.maximum(odd_total, 1)
    random_baseline = K / page_size
    density = odd_total / np.maximum(odd_visits[ei], 1)

    # Coverage at fixed K (sub-page cache sizing sweep), token-weighted.
    coverage_curve = {}
    for k_probe in (2, 4, 6, 8, 12):
        k_arr = np.minimum(k_probe, page_size)
        hot_k = slot_rank >= (page_size - k_arr)
        cov_k = np.where(hot_k, odd_counts[ei], 0.0).sum(axis=1)
        coverage_curve[str(k_probe)] = {
            "token_weighted_coverage": float(
                cov_k.sum() / odd_total.sum()
            ),
            "random_baseline": float(k_probe / page_size),
        }

    # --- Marginal concentration over all visits. ---
    p = all_counts / np.maximum(visits[:, None], 1)  # per-slot prob
    max_p = p.max(axis=1)
    # Entropy of the selection-mass distribution over slots (q sums to 1),
    # normalized by log2(page_size): fixed hot set → log2(density)/log2(16),
    # uniformly random slots → 1.0.
    q = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(
            np.where(q > 0, q * np.log2(q), 0.0), axis=1
        ) / np.log2(page_size)

    report = {
        "page_size": page_size,
        "pages_total": n_keys,
        "min_visits": args.min_visits,
        "split_experiment": {
            "pages_tested": int(len(ei)),
            "mean_K_hot_tokens": float(K.mean()),
            "mean_odd_density": float(density.mean()),
            "token_weighted_coverage": float(
                covered.sum() / odd_total.sum()
            ),
            "median_page_coverage": float(np.median(coverage)),
            "coverage_p10": float(np.percentile(coverage, 10)),
            "coverage_p90": float(np.percentile(coverage, 90)),
            "mean_random_baseline": float(random_baseline.mean()),
            "frac_pages_coverage_ge_0.9": float((coverage >= 0.9).mean()),
            "frac_pages_coverage_ge_0.7": float((coverage >= 0.7).mean()),
            "uplift_vs_random": float(
                (covered.sum() / odd_total.sum()) / random_baseline.mean()
            ),
        },
        "marginal_concentration": {
            "median_max_slot_prob": float(np.median(max_p)),
            "frac_pages_max_p_ge_0.9": float((max_p >= 0.9).mean()),
            "frac_pages_max_p_ge_0.7": float((max_p >= 0.7).mean()),
            "median_normalized_entropy": float(np.median(ent)),
            "frac_pages_entropy_le_0.5": float((ent <= 0.5).mean()),
        },
        "coverage_vs_K": coverage_curve,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    se = report["split_experiment"]
    mc = report["marginal_concentration"]
    print(f"pages={n_keys}, split-tested={se['pages_tested']} "
          f"(min {args.min_visits} visits)")
    print(
        f"hot-set size K ≈ {se['mean_K_hot_tokens']:.2f} tokens "
        f"(odd-half density {se['mean_odd_density']:.2f})"
    )
    print(
        f"coverage of odd-half selections: token-weighted "
        f"{se['token_weighted_coverage']:.3f}, median page "
        f"{se['median_page_coverage']:.3f} "
        f"[p10 {se['coverage_p10']:.3f}, p90 {se['coverage_p90']:.3f}]"
    )
    print(
        f"random-slot baseline: {se['mean_random_baseline']:.3f} "
        f"→ uplift {se['uplift_vs_random']:.2f}x"
    )
    print(
        f"pages with coverage >=0.9: {se['frac_pages_coverage_ge_0.9']:.2%}"
        f"  >=0.7: {se['frac_pages_coverage_ge_0.7']:.2%}"
    )
    print("\nmarginal concentration (all visits):")
    print(
        f"  median max slot-prob = {mc['median_max_slot_prob']:.3f}"
        f"  P(max>=0.9) = {mc['frac_pages_max_p_ge_0.9']:.2%}"
        f"  P(max>=0.7) = {mc['frac_pages_max_p_ge_0.7']:.2%}"
    )
    print(
        f"  median normalized entropy = {mc['median_normalized_entropy']:.3f}"
        f"  P(entropy<=0.5) = {mc['frac_pages_entropy_le_0.5']:.2%}"
    )
    print("\ncoverage vs fixed hot-set size K (token-weighted):")
    for k_probe, v in coverage_curve.items():
        print(
            f"  K={k_probe:>2}: coverage {v['token_weighted_coverage']:.3f}"
            f"  (random {v['random_baseline']:.3f})"
        )


if __name__ == "__main__":
    main()
