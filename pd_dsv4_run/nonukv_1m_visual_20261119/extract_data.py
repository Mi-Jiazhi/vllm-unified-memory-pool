#!/usr/bin/env python
"""Build compact report data from archived AgentX records and telemetry."""

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ = timezone(timedelta(hours=8))
CASES = [
    (
        "original",
        "原始 P320 · 无修复",
        320,
        False,
        "#d65a52",
        "nonukv_e8m_1m_full_p320_20261118",
        "hg15_nonukv_4p4d_E8m_8nic_1m_full_p320",
    ),
    *[
        (
            f"p{p}",
            f"双修复 P{p}",
            p,
            True,
            color,
            f"nonukv_e8m_1m_full_wm08_graphfix_p{p}_20261118",
            f"hg15_graphfix_nonukv_4p4d_E8m_8nic_1m_full_wm08_p{p}",
        )
        for p, color in ((128, "#7b61a8"), (256, "#168879"), (320, "#3276bf"))
    ],
]
METRICS = {
    "ttft": ("time_to_first_token", 1000),
    "itl": ("inter_token_latency", 1),
    "e2e": ("request_latency", 1000),
    "input": ("input_sequence_length", 1),
    "output": ("output_sequence_length", 1),
}
GAUGES = ("run", "wait", "capacity", "deferred", "kv", "gpu")
PHASES = ("request_queue_time", "request_prefill_time", "request_decode_time")
COUNTERS = {
    "generated": ("generation_tokens_total", {}),
    "preempt": ("num_preemptions_total", {}),
    "local_compute": ("prompt_tokens_by_source_total", {"source": "local_compute"}),
    "local_cache_hit": ("prompt_tokens_by_source_total", {"source": "local_cache_hit"}),
    "external_kv_transfer": (
        "prompt_tokens_by_source_total",
        {"source": "external_kv_transfer"},
    ),
    "nixl_bytes": ("nixl_bytes_transferred_sum", {}),
    "nixl_count": ("nixl_xfer_time_seconds_count", {}),
    "nixl_time": ("nixl_xfer_time_seconds_sum", {}),
    "nixl_fail": ("nixl_num_failed_transfers_total", {}),
    "nixl_expired": ("nixl_num_kv_expired_reqs_total", {}),
    "drafts": ("spec_decode_num_drafts_total", {}),
    "draft_tokens": ("spec_decode_num_draft_tokens_total", {}),
    "accepted": ("spec_decode_num_accepted_tokens_total", {}),
}
for phase in PHASES:
    for suffix in ("sum", "count"):
        COUNTERS[f"{phase}_{suffix}"] = (f"{phase}_seconds_{suffix}", {})
for op in ("load_get", "save_put", "save_exists"):
    for out, metric in (
        ("count", "operation_total"),
        ("seconds", "operation_time_seconds_sum"),
        ("bytes", "operation_bytes_total"),
    ):
        COUNTERS[f"store_{op}_{out}"] = (
            f"mooncake_store_{metric}",
            {"operation": op, "status": "ok"},
        )


def qtile(xs, q):
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    a = math.floor(pos)
    b = math.ceil(pos)
    return xs[a] + (xs[b] - xs[a]) * (pos - a)


def stats(values):
    xs = sorted(v for v in values if v is not None and math.isfinite(v))
    if not xs:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p90": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": len(xs),
        "mean": statistics.mean(xs),
        "p50": qtile(xs, 0.5),
        "p90": qtile(xs, 0.9),
        "p99": qtile(xs, 0.99),
        "max": xs[-1],
    }


def pick(series, name, labels=None):
    return sum(
        v
        for k, v in series.items()
        if k.split("{")[0] == "vllm:" + name
        and all(f'{key}="{value}"' in k for key, value in (labels or {}).items())
    )


def flatten_metrics(m):
    if not m:
        return None
    out = {
        "run": pick(m, "num_requests_running"),
        "wait": pick(m, "num_requests_waiting"),
        "capacity": pick(m, "num_requests_waiting_by_reason", {"reason": "capacity"}),
        "deferred": pick(m, "num_requests_waiting_by_reason", {"reason": "deferred"}),
        "kv": 100 * pick(m, "kv_cache_usage_perc"),
    }
    out.update({key: pick(m, name, labels) for key, (name, labels) in COUNTERS.items()})
    return out


def metric(rec, name):
    value = rec.get("metrics", {}).get(name, {}).get("value")
    return float(value) if value is not None else None


def stamp(t):
    return datetime.fromtimestamp(t, TZ).isoformat(timespec="seconds")


def positive_delta(a, b, key):
    x = a.get(key)
    y = b.get(key)
    return max(0.0, y - x) if x is not None and y is not None else 0.0


def window_instances(telemetry, pairs, instances, begin, end):
    samples = [r for r in telemetry if begin <= r["t"] < end]
    accum = {name: {k: 0.0 for k in COUNTERS} for name in instances}
    covered = {name: 0.0 for name in instances}
    for a, b in pairs:
        overlap = max(0.0, min(b["t"], end) - max(a["t"], begin))
        dt = b["t"] - a["t"]
        if overlap <= 0 or not 0 < dt <= 3:
            continue
        for name in instances:
            ma, mb = a["inst"].get(name), b["inst"].get(name)
            if ma is None or mb is None:
                continue
            covered[name] += overlap
            for key in COUNTERS:
                accum[name][key] += positive_delta(ma, mb, key) * overlap / dt
    result = {}
    for name, inst in instances.items():
        xs = [r["inst"][name] for r in samples if r["inst"].get(name) is not None]
        d = accum[name]
        phases = {
            phase: d[f"{phase}_sum"] / d[f"{phase}_count"]
            if d[f"{phase}_count"]
            else None
            for phase in PHASES
        }
        result[name] = {
            "name": name,
            "role": inst["role"],
            "hosts": inst["hosts"],
            "gpus": inst["gpus"],
            "tp": inst["tp"],
            "pp": inst.get("pp") or len(inst["hosts"]),
            "samples": len(xs),
            "coverage": covered[name] / (end - begin),
            "gauges": {k: stats([x.get(k) for x in xs]) for k in GAUGES},
            "counters": d,
            "phases": phases,
            "accept_len": 1 + d["accepted"] / d["drafts"] if d["drafts"] else None,
            "accept_rate": d["accepted"] / d["draft_tokens"]
            if d["draft_tokens"]
            else None,
        }
    return result


def request_window(records, begin, end):
    started = [r for r in records if begin <= r["s"] < end]
    done = [r for r in records if begin <= r["e"] < end]
    out_tokens = 0.0
    for r in records:
        if not r["ok"] or r["output"] is None or r["ttft"] is None:
            continue
        dec_start = r["s"] + r["ttft"]
        if r["e"] <= dec_start:
            continue
        overlap = max(0.0, min(end, r["e"]) - max(begin, dec_start))
        out_tokens += r["output"] * overlap / (r["e"] - dec_start)
    good = [r for r in started if r["ok"]]
    return {
        "started": len(started),
        "success": sum(r["ok"] for r in started),
        "errors": sum(not r["ok"] for r in started),
        "done_success": sum(r["ok"] for r in done),
        "done_errors": sum(not r["ok"] for r in done),
        "throughput_est": out_tokens / (end - begin),
        "stats": {key: stats([r[key] for r in good]) for key in METRICS},
    }


def role_summary(insts, role):
    rows = [v for v in insts.values() if v["role"] == role]
    sources = {
        s: sum(v["counters"][s] for v in rows)
        for s in ("local_compute", "local_cache_hit", "external_kv_transfer")
    }
    phases = {}
    for p in PHASES:
        count = sum(x["counters"][p + "_count"] for x in rows)
        phases[p] = (
            sum(x["counters"][p + "_sum"] for x in rows) / count if count else None
        )
    return {
        "sources": sources,
        "phases": phases,
        "coverage_mean": statistics.mean(x["coverage"] for x in rows),
        "counters": {k: sum(x["counters"][k] for x in rows) for k in COUNTERS},
    }


def timeline(telemetry, records, pairs, instances, begin, end):
    result = []
    for lo in range(0, math.ceil(end - begin), 10):
        hi = min(lo + 10, end - begin)
        if hi - lo < 0.01:
            continue
        a, b = begin + lo, begin + hi
        samples = [r for r in telemetry if a <= r["t"] < b]
        req = request_window(records, a, b)
        item = {
            "t": (lo + hi) / 120,
            "a": lo / 60,
            "b": hi / 60,
            "thr": req["throughput_est"],
            "started": req["started"],
            "success": req["done_success"],
            "errors": req["done_errors"],
            "ttft": req["stats"]["ttft"]["mean"],
            "itl": req["stats"]["itl"]["mean"],
        }
        by_inst = {}
        for name in instances:
            xs = [r["inst"][name] for r in samples if r["inst"].get(name) is not None]
            by_inst[name] = {
                key: statistics.mean(v)
                if (v := [x[key] for x in xs if x.get(key) is not None])
                else None
                for key in GAUGES
            }
            by_inst[name]["coverage"] = len(xs) / max(1, len(samples)) if samples else 0
        item["inst"] = by_inst
        for role, prefix in (("prefill", "p"), ("decode", "d")):
            names = [n for n, inst in instances.items() if inst["role"] == role]
            complete = [
                r for r in samples if all(r["inst"].get(n) is not None for n in names)
            ]
            for key in ("run", "wait", "capacity", "deferred"):
                item[prefix + key] = (
                    statistics.mean(
                        sum(r["inst"][n][key] for n in names) for r in complete
                    )
                    if complete
                    else None
                )
            for key in ("kv", "gpu"):
                vs = [v for n in names if (v := by_inst[n][key]) is not None]
                item[prefix + key] = statistics.mean(vs) if vs else None
            item[prefix + "healthy"] = (
                statistics.mean(
                    sum(r["inst"].get(n) is not None for n in names) for r in samples
                )
                if samples
                else None
            )
        deltas = {"p": 0, "d": 0}
        generated = 0.0
        rate_covered = 0.0
        for r0, r1 in pairs:
            dt = r1["t"] - r0["t"]
            overlap = max(0.0, min(r1["t"], b) - max(r0["t"], a))
            if not 0 < dt <= 3 or overlap <= 0:
                continue
            valid_d = True
            for name in instances:
                x, y = r0["inst"].get(name), r1["inst"].get(name)
                if x is None or y is None:
                    if name.startswith("d"):
                        valid_d = False
                    continue
                deltas[name[0]] += positive_delta(x, y, "preempt") * overlap / dt
                if name.startswith("d"):
                    generated += positive_delta(x, y, "generated") * overlap / dt
            if valid_d:
                rate_covered += overlap
        item.update(
            ppre=deltas["p"],
            dpre=deltas["d"],
            server_thr=generated / (b - a),
            server_complete=rate_covered / (b - a),
        )
        result.append(item)
    return result


def extract_case(base, spec):
    key, name, concurrency, fixed, color, run_dir, case_name = spec
    case = base / run_dir / case_name
    status = json.loads((case / "status.json").read_text())
    export = json.loads(
        (case / "perf_out/aiperf/profile_export_aiperf.json").read_text()
    )
    logs = (case / "perf_out/aiperf/logs/aiperf.log").read_text(errors="replace")
    phase_line = next(
        line
        for line in logs.splitlines()
        if "PhaseRecordsStats(phase=CreditPhase.PROFILING" in line
    )
    bounds = re.search(
        r"start_ns=(\d+), sent_end_ns=(\d+), requests_end_ns=(\d+)", phase_line
    )
    begin, send_end, end = [int(x) / 1e9 for x in bounds.groups()]
    phase_counts = {
        k: int(re.search(rf"{k}=(\d+)", phase_line)[1])
        for k in (
            "final_requests_completed",
            "final_requests_cancelled",
            "final_request_errors",
            "success_records",
            "error_records",
        )
    }
    send_line = next(
        line
        for line in logs.splitlines()
        if "Phase profiling (profiling) sending complete" in line
    )
    sent = int(re.search(r"sent=([\d,]+)", send_line)[1].replace(",", ""))
    phase_counts["sent"] = sent
    warm_line = next(
        line for line in logs.splitlines() if "Credit phase start: warmup" in line
    )
    warm = (
        datetime.fromisoformat(warm_line.split(" - ")[0]).replace(tzinfo=TZ).timestamp()
    )
    instances = {x["name"]: x for x in status["instances"]}
    records = []
    for line in (case / "perf_out/aiperf/profile_export.jsonl").open():
        r = json.loads(line)
        meta = r["metadata"]
        if meta.get("benchmark_phase") != "profiling":
            continue
        s, e = meta["request_start_ns"] / 1e9, meta["request_end_ns"] / 1e9
        if s < begin - 0.01:
            continue
        row = {
            "s": s,
            "e": e,
            "ok": not bool(r.get("error")),
            "depth": meta.get("agent_depth", 0),
            "kind": meta.get("source_kind", "unknown"),
            "id": meta.get("x_request_id"),
            "trace": meta.get("source_trace_id"),
        }
        row.update(
            {
                k: v / scale if (v := metric(r, metric_name)) is not None else None
                for k, (metric_name, scale) in METRICS.items()
            }
        )
        records.append(row)
    assert sum(r["ok"] for r in records) == phase_counts["success_records"]
    assert sum(not r["ok"] for r in records) == phase_counts["error_records"]
    telemetry = []
    peaks = {n: {"kv": None, "preempt": 0} for n in instances}
    for line in (case / "metrics.jsonl").open():
        raw = json.loads(line)
        item = {"t": raw["wall"], "inst": {}}
        for n, inst in instances.items():
            m = flatten_metrics(raw.get("inst", {}).get(n))
            if m is not None:
                ids = {int(i) for i in inst["gpus"].split(",")}
                gpus = [
                    g
                    for h in inst["hosts"]
                    for g in raw.get("gpus", {}).get(h) or []
                    if g["index"] in ids
                ]
                m["gpu"] = (
                    statistics.mean(g["util_pct"] for g in gpus) if gpus else None
                )
                if len(gpus) != 8:
                    m["gpu"] = None
                peaks[n]["kv"] = max(peaks[n]["kv"] or 0, m["kv"])
                peaks[n]["preempt"] = max(peaks[n]["preempt"], m["preempt"])
            item["inst"][n] = m
        telemetry.append(item)
    telemetry.sort(key=lambda r: r["t"])
    pairs = list(zip(telemetry, telemetry[1:]))
    windows = {}
    for label, lo, hi in (
        ("full", begin, end),
        ("send", begin, send_end),
        ("steady", begin + 300, send_end),
        ("tail", begin + 900, send_end),
    ):
        ins = window_instances(telemetry, pairs, instances, lo, hi)
        windows[label] = {
            "a": lo - begin,
            "b": hi - begin,
            **request_window(records, lo, hi),
            "instances": ins,
            "p": role_summary(ins, "prefill"),
            "d": role_summary(ins, "decode"),
        }
    windows["full"]["throughput_official"] = export["output_token_throughput"]["avg"]
    five = [
        {
            "a": i * 5,
            "b": (i + 1) * 5,
            **request_window(records, begin + i * 300, begin + (i + 1) * 300),
        }
        for i in range(6)
    ]
    good = [r for r in records if r["ok"]]
    cdfs = {}
    for label in METRICS:
        xs = sorted(r[label] for r in good if r[label] is not None)
        cdfs[label] = [[qtile(xs, q / 100), q] for q in range(101)] if xs else []
    edges = [0, 65536, 131072, 262144, 524288, 786432, float("inf")]
    groups = []
    for a, b in zip(edges, edges[1:]):
        xs = [r for r in good if r["input"] is not None and a <= r["input"] < b]
        groups.append(
            {
                "label": f"{a // 1024}–{b // 1024}K" if math.isfinite(b) else "≥768K",
                "count": len(xs),
                "ttft": stats([r["ttft"] for r in xs]),
                "itl": stats([r["itl"] for r in xs]),
                "e2e": stats([r["e2e"] for r in xs]),
            }
        )
    routes = {}
    for line in (case / "requests.jsonl").open():
        r = json.loads(line)
        if r.get("request_id"):
            routes[r["request_id"]] = r
    p_done, d_end = {}, {}
    for line in (case / "handoff.jsonl").open():
        r = json.loads(line)
        if r["event"] == "p_done":
            p_done[r["request_id"]] = r
        elif r["event"] == "d_end":
            d_end[r["request_id"]] = r
    routing = {"p": Counter(), "d": Counter()}
    handoff = []
    for request_id, route in routes.items():
        if not begin <= route["wall"] < send_end:
            continue
        routing["p"][str(route["prefill_index"])] += 1
        routing["d"][str(route["decode_index"])] += 1
        p, d = p_done.get(request_id), d_end.get(request_id)
        if p and d and p.get("status") == 200 and d.get("t_d_first_chunk") is not None:
            handoff.append(
                {
                    "p_response": p["t"] - d["t_recv"],
                    "after_p": d["t_d_first_chunk"] - p["t"],
                    "d_stream": d["t"] - d["t_d_first_chunk"],
                }
            )
    startup = {}
    failure_lines = []
    failure_counts = Counter()
    fatal_events = {}
    for n in instances:
        values, mem = [], []
        for rank in (0, 1):
            path = case / "parts" / f"{n}_r{rank}.log"
            for line in path.open(errors="replace"):
                if "GPU KV cache size:" in line:
                    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", line)
                    if m:
                        values.append(int(m[1].replace(",", "")))
                if "Available KV cache memory:" in line:
                    m = re.search(r"Available KV cache memory: ([\d.]+) GiB", line)
                    if m:
                        mem.append(float(m[1]))
                if any(
                    s in line
                    for s in (
                        "EngineCore encountered a fatal",
                        "Layout graph capture failed",
                        "INTERNAL ASSERT",
                        "Offset increment outside graph",
                    )
                ):
                    failure_counts[n] += 1
                    if (
                        failure_counts[n] <= 6
                        or "EngineCore encountered a fatal" in line
                    ):
                        failure_lines.append(
                            {"instance": n, "rank": rank, "line": line.strip()[:700]}
                        )
                    if (
                        "EngineCore encountered a fatal" in line
                        and n not in fatal_events
                    ):
                        match = re.search(
                            r"(?:ERROR|WARNING) (\d\d-\d\d \d\d:\d\d:\d\d)", line
                        )
                        if match:
                            wall = (
                                datetime.strptime(
                                    f"2026-{match[1]}", "%Y-%m-%d %H:%M:%S"
                                )
                                .replace(tzinfo=TZ)
                                .timestamp()
                            )
                            fatal_events[n] = {
                                "instance": n,
                                "time": stamp(wall),
                                "minute": (wall - begin) / 60,
                            }
        startup[n] = {
            "kv_tokens_min": min(values) if values else None,
            "kv_gib_min": min(mem) if mem else None,
        }
    return {
        "key": key,
        "name": name,
        "concurrency": concurrency,
        "fixed": fixed,
        "color": color,
        "path": str(case),
        "status": status["status"],
        "counts": phase_counts,
        "time": {
            "warmup": stamp(warm),
            "warmup_seconds": begin - warm,
            "profiling": stamp(begin),
            "send_end": stamp(send_end),
            "end": stamp(end),
            "teardown": stamp(status["teardown_end_wall"]),
            "full_seconds": end - begin,
        },
        "windows": windows,
        "five": five,
        "timeline": timeline(telemetry, records, pairs, instances, begin, end),
        "cdfs": cdfs,
        "length_groups": groups,
        "overall": {k: stats([r[k] for r in good]) for k in METRICS},
        "export": {
            k: export[name] for k, (name, _) in METRICS.items() if name in export
        },
        "routes": {k: dict(v) for k, v in routing.items()},
        "handoff": {
            k: stats([r[k] for r in handoff])
            for k in ("p_response", "after_p", "d_stream")
        },
        "peaks": peaks,
        "startup": startup,
        "failure_lines": failure_lines[:30],
        "fatal_events": list(fatal_events.values()),
        "failure_line_counts": dict(failure_counts),
        "source_traces_replayed": len({r["trace"] for r in records if r["trace"]}),
        "record_hash": hashlib.sha256(
            (case / "perf_out/aiperf/profile_export_aiperf.json").read_bytes()
        ).hexdigest(),
        "step_time": None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for spec in CASES:
        print("Extracting", spec[1], flush=True)
        run = extract_case(args.run_root, spec)
        runs.append(run)
        print(
            "  success:",
            run["counts"]["success_records"],
            "timeline bins:",
            len(run["timeline"]),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"generated": datetime.now(TZ).isoformat(), "runs": runs},
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
    print("Wrote", args.output, args.output.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
