#!/usr/bin/env python3
"""Extract per-pair KV telemetry and matched request traces for UKV P/D timelines.

Supports both local run directories (when logs/metrics are on the current host
or shared filesystem) and multi-host runs fetched over SSH.

Examples:
  # Local run directory (auto-discovers pair_* subdirectories)
  python3 extract_kv_timeline.py --run-dir /path/to/run --tag my_run --out my_run.json

  # Remote multi-host run over SSH (port 36022)
  python3 extract_kv_timeline.py \\
      --run-dir /dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg13_wf_cg288_r2_5p3d_p320 \\
      --tag ukvhg13_wf_cg288_r2_5p3d_p320 \\
      --head 28.12.27.89 \\
      --pair g1=28.12.27.89:pair_g1/p128/ukv_store_p128 \\
      --pair g2=28.12.25.24:pair_g2/p128/ukv_store_p128 \\
      --pair g3=28.12.131.123:pair_g3/p128/ukv_store_p128 \\
      --pair g4=28.12.129.138:pair_g4/p128/ukv_2p_store_p128 \\
      --out /tmp/ukv_hg13_cg288_v2.json
"""
import argparse
import bisect
import json
import subprocess
from pathlib import Path

REMOTE_REQS_TEMPLATE = r"""
import json
RUN = {run!r}
reqs_j = []
with open(f"{{RUN}}/requests.jsonl") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        reqs_j.append({{
            "wall": r["wall"],
            "rid": r.get("request_id"),
            "sess": r.get("session"),
            "p_idx": r.get("prefill_index"),
            "d_idx": r.get("decode_index"),
            "h_idx": r.get("helper_index"),
            "mct": r.get("max_completion_tokens"),
            "chars": r.get("message_content_chars", 0),
        }})

prof_j = []
with open(f"{{RUN}}/perf_out/aiperf/profile_export.jsonl") as f:
    for line in f:
        if not line.strip():
            continue
        d = json.loads(line)
        md = d.get("metadata", {{}})
        mt = d.get("metrics", {{}})
        t_start = md.get("request_start_ns", 0) / 1e9
        t_end = md.get("request_end_ns", 0) / 1e9
        ttft_ms = mt.get("time_to_first_token", {{}}).get("value")
        prof_j.append({{
            "phase": md.get("benchmark_phase", ""),
            "corr": md.get("x_correlation_id"),
            "isl": mt.get("input_sequence_length", {{}}).get("value", 0),
            "osl": mt.get("output_sequence_length", {{}}).get("value", 0),
            "t_start": t_start,
            "t_ttft": (t_start + ttft_ms / 1e3) if ttft_ms is not None else None,
            "t_end": t_end,
        }})
print(json.dumps({{"reqs_j": reqs_j, "prof_j": prof_j}}))
"""

REMOTE_PAIR_TEMPLATE = r"""
import json, re
from datetime import datetime

PDIR = {pdir!r}
YEAR = {year}

def parse_blocks(log_path):
    res = []
    try:
        with open(log_path, errors="ignore") as f:
            for line in f:
                if "packed KV layout:" in line:
                    m = re.search(r"bytes_per_block=(\d+) num_blocks=(\d+)", line)
                    if m:
                        nb = int(m.group(2))
                        if nb > 1000:
                            res.append([int(m.group(1)), nb])
    except FileNotFoundError:
        pass
    return res[:8]

def parse_handoff_pins(log_path):
    hts = {{}}
    pins = []
    pat = re.compile(
        r"INFO (\d{{2}}-\d{{2}} \d{{2}}:\d{{2}}:\d{{2}}) .*Mooncake export queued: "
        r"request=(?:chat)?cmpl-([^ ]+).*?pinned_blocks=(\d+).*?phase=handoff"
    )
    pat_imp = re.compile(
        r"INFO (\d{{2}}-\d{{2}} \d{{2}}:\d{{2}}:\d{{2}}) .*UKV zero-token import completed: "
        r"request=(?:chat)?cmpl-([^ ]+).*?status=FINISHED_LENGTH_CAPPED"
    )
    try:
        with open(log_path, errors="ignore") as f:
            for line in f:
                if "Mooncake export queued:" in line and "phase=handoff" in line:
                    m = pat.search(line)
                    if m:
                        dt = datetime.strptime(f"{{YEAR}}-{{m.group(1)}}", "%Y-%m-%d %H:%M:%S")
                        ts = dt.timestamp()
                        rid = m.group(2)
                        pb = int(m.group(3))
                        hts[rid] = ts
                        pins.append([ts + 0.495, ts + 0.500, pb])
                elif "UKV zero-token import completed:" in line:
                    m = pat_imp.search(line)
                    if m:
                        dt = datetime.strptime(f"{{YEAR}}-{{m.group(1)}}", "%Y-%m-%d %H:%M:%S")
                        hts[m.group(2)] = dt.timestamp()
    except FileNotFoundError:
        pass
    return hts, pins

p_blocks = parse_blocks(f"{{PDIR}}/prefill.log")
d_blocks = parse_blocks(f"{{PDIR}}/decode.log")
if not d_blocks:
    d_blocks = parse_blocks(f"{{PDIR}}/prefill2.log")

hts, pins = parse_handoff_pins(f"{{PDIR}}/prefill.log")
hts2, pins2 = parse_handoff_pins(f"{{PDIR}}/prefill2.log")
hts.update(hts2)
pins.extend(pins2)

ts, p_kv, p_run, p_def, p_cap = [], [], [], [], []
d_kv, d_run, d_def, d_cap = [], [], [], []

def g(dct, prefix, substr=""):
    for k, v in dct.items():
        if k.startswith(prefix) and substr in k:
            return float(v)
    return 0.0

with open(f"{{PDIR}}/metrics.jsonl") as f:
    for line in f:
        if not line.strip():
            continue
        m = json.loads(line)
        ts.append(float(m["wall"]))
        pf = m.get("prefill", {{}})
        dc = m.get("decode", {{}})
        p_kv.append(g(pf, "vllm:kv_cache_usage_perc"))
        p_run.append(g(pf, "vllm:num_requests_running"))
        p_def.append(g(pf, "vllm:num_requests_waiting_by_reason", 'reason="deferred"'))
        p_cap.append(g(pf, "vllm:num_requests_waiting_by_reason", 'reason="capacity"'))
        d_kv.append(g(dc, "vllm:kv_cache_usage_perc"))
        d_run.append(g(dc, "vllm:num_requests_running"))
        d_def.append(g(dc, "vllm:num_requests_waiting_by_reason", 'reason="deferred"'))
        d_cap.append(g(dc, "vllm:num_requests_waiting_by_reason", 'reason="capacity"'))

print(json.dumps({{
    "info": {{"p_blocks": p_blocks, "d_blocks": d_blocks}},
    "handoff_ts": hts,
    "pins": pins,
    "ts": ts,
    "p_kv": p_kv, "p_run": p_run, "p_def": p_def, "p_cap": p_cap,
    "p_comp_tok": [0.0] * len(ts),
    "d_kv": d_kv, "d_run": d_run, "d_def": d_def, "d_cap": d_cap,
}}))
"""


def run_script(script: str, host: str | None = None, ssh_port: int = 36022) -> dict:
    if host is None:
        cmd = ["python3", "-"]
    else:
        cmd = ["ssh", "-p", str(ssh_port), "-o", "BatchMode=yes", host, "python3", "-"]
    proc = subprocess.run(cmd, input=script, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def discover_local_pairs(run_dir: Path) -> dict[str, tuple[str | None, str]]:
    pairs: dict[str, tuple[str | None, str]] = {}
    for pdir in sorted(run_dir.glob("pair_*")):
        metrics = list(pdir.glob("**/metrics.jsonl"))
        if not metrics:
            continue
        pname = pdir.name.removeprefix("pair_")
        pairs[pname] = (None, str(metrics[0].parent))
    return pairs


def match_requests(reqs_j: list[dict], prof_j: list[dict], all_hts: dict[str, float]):
    reqs_j = sorted(reqs_j, key=lambda d: d["wall"])
    prof_j = sorted(prof_j, key=lambda d: d["t_start"])
    walls = [r["wall"] for r in reqs_j]
    used = [False] * len(reqs_j)

    reqs = []
    t0_prof = None
    matched = 0
    for d in prof_j:
        t_start = d["t_start"]
        t_ttft = d["t_ttft"]
        t_end = d["t_end"]
        isl = d["isl"]
        phase = d["phase"]
        if phase == "profiling" and t_start > 0:
            if t0_prof is None or t_start < t0_prof:
                t0_prof = t_start

        rid = p_idx = d_idx = h_idx = None
        if isl > 0 and t_start > 0:
            is_wu = phase == "warmup"
            corr = d.get("corr")
            max_dt = max(120.0, (t_ttft - t_start + 5.0) if t_ttft is not None else 120.0)
            idx = bisect.bisect_left(walls, t_start - 2.0)
            best = None
            best_cost = 1e9
            for j in range(max(0, idx), len(reqs_j)):
                if used[j]:
                    continue
                dt = walls[j] - t_start
                if dt > max_dt:
                    break
                rj = reqs_j[j]
                rj_sess = rj.get("sess")
                same_sess = bool(corr and rj_sess and corr == rj_sess)
                if corr and rj_sess and not same_sess:
                    continue
                if not same_sess and is_wu != (rj["mct"] == 1):
                    continue
                tf = all_hts.get(rj["rid"])
                if tf is not None:
                    if tf < t_start - 1.5:
                        continue
                    max_gap = 300.0 if same_sess else 120.0
                    if t_ttft is not None and (tf > t_ttft + 1.5 or (t_ttft - tf) > max_gap):
                        continue
                ratio = rj["chars"] / max(isl, 1)
                handoff_pen = (
                    abs((t_ttft - tf) - 1.2) * 3.0
                    if (tf is not None and t_ttft is not None and not same_sess)
                    else 0.0
                )
                cost = abs(dt) * (0.2 if same_sess else 1.5) + abs(ratio - 3.6) * 0.8 + handoff_pen
                if cost < best_cost:
                    best_cost = cost
                    best = j
            if best is not None:
                used[best] = True
                matched += 1
                rj = reqs_j[best]
                rid = rj["rid"]
                p_idx = rj["p_idx"]
                d_idx = rj["d_idx"]
                h_idx = rj["h_idx"]

        reqs.append(
            {
                "phase": phase,
                "isl": isl,
                "osl": d["osl"],
                "t_start": t_start,
                "t_ttft": t_ttft,
                "t_end": t_end,
                "rid": rid,
                "p_idx": p_idx,
                "d_idx": d_idx,
                "h_idx": h_idx,
            }
        )
    return reqs, t0_prof, matched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="Run directory (local or on --head)")
    ap.add_argument("--tag", required=True, help="Run key in output JSON")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--head", default=None, help="SSH host holding requests.jsonl/aiperf")
    ap.add_argument(
        "--pair",
        action="append",
        default=[],
        help="Pair spec: NAME=HOST:SUBDIR or NAME=SUBDIR (repeatable)",
    )
    ap.add_argument("--ssh-port", type=int, default=36022)
    ap.add_argument("--year", type=int, default=2026)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    pair_specs: dict[str, tuple[str | None, str]] = {}
    if args.pair:
        for spec in args.pair:
            pname, rest = spec.split("=", 1)
            if ":" in rest:
                host, sub = rest.split(":", 1)
                pdir = sub if sub.startswith("/") else f"{args.run_dir}/{sub}"
                pair_specs[pname] = (host, pdir)
            else:
                pdir = rest if rest.startswith("/") else f"{args.run_dir}/{rest}"
                pair_specs[pname] = (args.head, pdir)
    else:
        pair_specs = discover_local_pairs(run_dir)
        if not pair_specs:
            raise SystemExit(f"No pair_* directories found under {run_dir}; pass --pair.")

    pairs = {}
    all_hts: dict[str, float] = {}
    for pname, (host, pdir) in pair_specs.items():
        print(f"Extracting {pname} ({host or 'local'}:{pdir})...")
        pairs[pname] = run_script(
            REMOTE_PAIR_TEMPLATE.format(pdir=pdir, year=args.year),
            host=host,
            ssh_port=args.ssh_port,
        )
        all_hts.update(pairs[pname]["handoff_ts"])

    print(f"Extracting requests from {args.head or 'local'}:{args.run_dir}...")
    raw = run_script(
        REMOTE_REQS_TEMPLATE.format(run=args.run_dir),
        host=args.head,
        ssh_port=args.ssh_port,
    )
    reqs, t0_prof, matched = match_requests(raw["reqs_j"], raw["prof_j"], all_hts)

    out_obj = {
        args.tag: {
            "t0_prof": t0_prof,
            "reqs": reqs,
            "resubs": [],
            "pairs": pairs,
        }
    }
    Path(args.out).write_text(json.dumps(out_obj))
    print(f"Saved {args.out}: matched={matched}/{len(reqs)}, t0_prof={t0_prof}")


if __name__ == "__main__":
    main()
