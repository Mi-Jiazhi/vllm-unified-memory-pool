# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the batch-sweep HTML report from sweep run directories.

The manifest lists, per model, the configurations (one run directory each,
as written by run_pd_perf.sh) and the static prose sections:

    {"title": ..., "subtitle": ..., "intro_html": ..., "notes_html": ...,
     "models": [{"key": "dsv32", "label": ..., "subtitle": ...,
                 "summary_html": ..., "extra_html": ...,
                 "configs": [{"key": "base0", "label": ..., "run": DIR}],
                 "batches": ["4", "8", ..., "peak"]}]}

Per-trace breakdowns are cached next to the traces (``*.breakdown.json``).

usage: build_html.py MANIFEST.json OUT.html
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from step_breakdown import analyse  # noqa: E402


def breakdown(trace: Path, model: str) -> dict:
    cache = trace.with_name(trace.name.replace(".pt.trace.json.gz", ".breakdown.json"))
    if (
        cache.exists()
        and cache.stat().st_mtime
        > Path(__file__).with_name("step_breakdown.py").stat().st_mtime
    ):
        return json.loads(cache.read_text())
    res = analyse(str(trace), model)
    cache.write_text(json.dumps(res, ensure_ascii=False))
    return res


def rank_of(trace: Path) -> int:
    m = re.search(r"tp(\d+)", trace.name)
    return int(m.group(1)) if m else 0


def build_dataset(bs_dir: Path, model: str, pool) -> dict | None:
    traces = sorted(bs_dir.glob("*.pt.trace.json.gz"))
    # A batch without result.json never reached a measured steady state.
    if not traces or not (bs_dir / "result.json").exists():
        return None
    futs = {rank_of(t): pool.submit(breakdown, t, model) for t in traces}
    per_rank = {r: f.result() for r, f in sorted(futs.items())}
    r0 = per_rank[min(per_rank)]
    cats: list[str] = []
    for res in per_rank.values():
        for s in res["steps"]:
            for c in s["cats"]:
                if c not in cats:
                    cats.append(c)
    ds = {
        "categories": cats,
        "steps": {str(r): res["steps"] for r, res in per_rank.items()},
        "timeline_step": r0["timeline_step"],
        "timeline": r0["timeline"],
        "top_kernels": r0["top_kernels"],
        "launch_lead_ms": {str(i): s["lead_ms"] for i, s in enumerate(r0["steps"])},
        "batch": r0["batch"],
        "with_stack": False,
    }
    result = bs_dir / "result.json"
    if result.exists():
        ds["metrics"] = json.loads(result.read_text())
        if not ds["batch"]:
            running = int(ds["metrics"]["running_at_profile"])
            ds["batch"] = [[0, running] for _ in r0["steps"]]
    return ds


def encode_timelines(models: list[dict]) -> tuple[list[str], list[str]]:
    cats: dict[str, int] = {}
    names: dict[str, int] = {}
    for m in models:
        for ds in m["datasets"].values():
            enc = []
            for t, d, lane, c, n in ds["timeline"]:
                ci = cats.setdefault(c, len(cats))
                ni = names.setdefault(n, len(names))
                enc.append([t, d, lane, ci, ni])
            ds["timeline"] = enc
    return list(cats), list(names)


def main() -> None:
    manifest = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    models = []
    with cf.ProcessPoolExecutor(max_workers=16) as pool:
        for m in manifest["models"]:
            datasets: dict[str, dict] = {}
            batches = []
            for label in m["batches"]:
                cells = {}
                for cfg in m["configs"]:
                    bs_dir = Path(cfg["run"]) / f"bs{label}"
                    ds = (
                        build_dataset(bs_dir, m["key"], pool)
                        if bs_dir.exists()
                        else None
                    )
                    if ds is None:
                        continue
                    did = f"{m['key']}_{cfg['key']}_{label}"
                    datasets[did] = ds
                    cells[cfg["key"]] = did
                if cells:
                    batches.append(
                        {"label": "峰值" if label == "peak" else label, "cells": cells}
                    )
            models.append(
                {
                    "key": m["key"],
                    "label": m["label"],
                    "subtitle": m.get("subtitle", ""),
                    "summary_html": m.get("summary_html", ""),
                    "extra_html": m.get("extra_html", ""),
                    "configs": [
                        {"key": c["key"], "label": c["label"]} for c in m["configs"]
                    ],
                    "baseline_pairs": m.get("baseline_pairs", []),
                    "batches": batches,
                    "datasets": datasets,
                }
            )
    tl_cats, tl_names = encode_timelines(models)
    data = {"models": models, "tl_categories": tl_cats, "tl_names": tl_names}
    tpl = Path(__file__).with_name("report_template.html").read_text()
    html = (
        tpl.replace("__TITLE__", manifest["title"])
        .replace("__SUBTITLE__", manifest["subtitle"])
        .replace("__INTRO_HTML__", manifest.get("intro_html", ""))
        .replace("__NOTES_HTML__", manifest.get("notes_html", ""))
        .replace(
            "__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        )
    )
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
