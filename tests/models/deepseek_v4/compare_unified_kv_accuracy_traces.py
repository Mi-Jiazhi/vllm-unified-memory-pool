# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare DeepSeek V4 baseline and Unified KV numerical traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def record_key(record: dict[str, Any]) -> tuple[Any, ...]:
    kind = record["kind"]
    if kind == "layers":
        return (
            kind,
            record["request_index"],
            record["phase"],
            record["token_step"],
        )
    return (kind, record["request_index"], record["token_step"])


def flatten_stage(stage: dict[str, Any]) -> list[float]:
    return [
        float(stage["mean"]),
        float(stage["abs_mean"]),
        float(stage["square_mean"]),
        float(stage["min"]),
        float(stage["max"]),
        *(float(value) for value in stage["samples"]),
    ]


def compare_layers(
    baseline: dict[tuple[Any, ...], dict[str, Any]],
    feature: dict[tuple[Any, ...], dict[str, Any]],
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    comparisons: list[dict[str, Any]] = []
    first_divergence = None
    layer_keys = sorted(
        (key for key in baseline if key[0] == "layers"),
        key=lambda key: (
            key[1],
            0 if key[2] == "prefill" else 1,
            key[3],
        ),
    )
    for key in layer_keys:
        if key not in feature:
            continue
        baseline_stages = {stage["stage"]: stage for stage in baseline[key]["stages"]}
        feature_stages = {stage["stage"]: stage for stage in feature[key]["stages"]}
        for stage_name in baseline_stages:
            if stage_name not in feature_stages:
                continue
            left = flatten_stage(baseline_stages[stage_name])
            right = flatten_stage(feature_stages[stage_name])
            abs_diffs = [abs(a - b) for a, b in zip(left, right, strict=True)]
            rel_diffs = [
                abs_diff / max(abs(a), abs(b), 1e-30)
                for a, b, abs_diff in zip(left, right, abs_diffs, strict=True)
            ]
            max_abs = max(abs_diffs)
            max_rel = max(rel_diffs)
            diverged = any(
                abs_diff > atol + rtol * max(abs(a), abs(b))
                for a, b, abs_diff in zip(left, right, abs_diffs, strict=True)
            )
            item = {
                "phase": key[2],
                "token_step": key[3],
                "stage": stage_name,
                "max_abs_diff": max_abs,
                "max_rel_diff": max_rel,
                "diverged": diverged,
            }
            left_full = baseline[key].get("full_values", {}).get(stage_name)
            right_full = feature[key].get("full_values", {}).get(stage_name)
            if left_full is not None and right_full is not None:
                full_abs_diffs = [
                    abs(float(a) - float(b))
                    for a, b in zip(left_full, right_full, strict=True)
                ]
                item["full_value_count"] = len(full_abs_diffs)
                item["full_diff_count"] = sum(diff != 0 for diff in full_abs_diffs)
                item["full_max_abs_diff"] = max(full_abs_diffs, default=0.0)
            comparisons.append(item)
            if diverged and first_divergence is None:
                first_divergence = item
    return {
        "first_divergence": first_divergence,
        "largest_differences": sorted(
            comparisons,
            key=lambda item: item["max_abs_diff"],
            reverse=True,
        )[:20],
    }


def compare_logits(
    baseline: dict[tuple[Any, ...], dict[str, Any]],
    feature: dict[tuple[Any, ...], dict[str, Any]],
) -> list[dict[str, Any]]:
    result = []
    logit_keys = sorted(key for key in baseline if key[0] == "logits")
    for key in logit_keys:
        if key not in feature:
            continue
        left = baseline[key]
        right = feature[key]
        token_ids = sorted(
            set(left["watched_logits"]) | set(right["watched_logits"]),
            key=int,
        )
        watched_deltas = {
            token_id: (
                float(right["watched_logits"][token_id])
                - float(left["watched_logits"][token_id])
            )
            for token_id in token_ids
        }
        left_margin = None
        right_margin = None
        if "1" in token_ids and "6776" in token_ids:
            left_margin = float(left["watched_logits"]["1"]) - float(
                left["watched_logits"]["6776"]
            )
            right_margin = float(right["watched_logits"]["1"]) - float(
                right["watched_logits"]["6776"]
            )
        result.append(
            {
                "token_step": key[2],
                "baseline_sampled": left["sampled_token_id"],
                "feature_sampled": right["sampled_token_id"],
                "baseline_top1": left["topk_token_ids"][0],
                "feature_top1": right["topk_token_ids"][0],
                "baseline_eos_minus_6776": left_margin,
                "feature_eos_minus_6776": right_margin,
                "watched_logit_deltas": watched_deltas,
            }
        )
    return result


def compare_topk(
    baseline_path: Path,
    feature_path: Path,
    *,
    request_index: int,
) -> dict[str, Any]:
    def key(record: dict[str, Any]) -> tuple[Any, ...]:
        return (
            record["request_index"],
            record["phase"],
            record["token_step"],
            record["layer_name"],
        )

    baseline = {
        key(record): record
        for record in load_jsonl(baseline_path)
        if record["request_index"] == request_index
    }
    feature = {
        key(record): record
        for record in load_jsonl(feature_path)
        if record["request_index"] == request_index
    }
    first_difference = None
    equal_records = 0
    compared_records = 0
    for record_key in sorted(baseline):
        if record_key not in feature:
            continue
        compared_records += 1
        left = baseline[record_key]["topk_indices"]
        right = feature[record_key]["topk_indices"]
        if left == right:
            equal_records += 1
        elif first_difference is None:
            common = sum(a == b for a, b in zip(left, right, strict=False))
            first_difference = {
                "key": record_key,
                "equal_positions": common,
                "baseline_count": len(left),
                "feature_count": len(right),
            }
    return {
        "compared_records": compared_records,
        "equal_records": equal_records,
        "first_difference": first_difference,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("feature", type=Path)
    parser.add_argument("--baseline-topk", type=Path)
    parser.add_argument("--feature-topk", type=Path)
    parser.add_argument("--request-index", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()

    baseline_records = load_jsonl(args.baseline)
    feature_records = load_jsonl(args.feature)
    baseline = {record_key(record): record for record in baseline_records}
    feature = {record_key(record): record for record in feature_records}
    result = {
        "layers": compare_layers(
            baseline,
            feature,
            atol=args.atol,
            rtol=args.rtol,
        ),
        "logits": compare_logits(baseline, feature),
    }
    if args.baseline_topk and args.feature_topk:
        result["topk"] = compare_topk(
            args.baseline_topk,
            args.feature_topk,
            request_index=args.request_index,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
