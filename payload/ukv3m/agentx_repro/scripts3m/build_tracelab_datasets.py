#!/usr/bin/env python3
"""Build clean, Weka-compatible traces.jsonl datasets from UW SyFi TraceLab v0.0.2.

Fixes v1 issues:
  1. Decouples client conversation-prefix identity from cloud API prompt-cache TTL expiry:
     when a linear session's input grows monotonically (in_tok >= prev_in_tok), the full
     prior conversation prefix hash chain is preserved (real KV evictions happen naturally
     inside our vLLM + MooncakeStore pool during serving).
  2. Normalizes per-session model IDs so single-session linear traces are not spuriously
     split by WekaTraceLoader's same-model flattened-agent heuristic.
  3. Breaks contiguous windows across long human idle pauses (>600s) and hard context
     resets (in_tok < prev_in_tok with <55% prefix overlap), eliminating multi-hour stalls
     and guaranteeing 0 spurious flattened-agent splits.
  4. Hard-verifies EVERY emitted trace with AIPerf's own `detect_agent_chains` to assert
     `worker_indices == []` (strictly 0 extra agent chains).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from aiperf.common.environment import Environment
from aiperf.dataset.loader.weka_agent_chains import detect_agent_chains
from aiperf.dataset.loader.weka_trace import _split_off_preamble
from aiperf.dataset.loader.weka_trace_models import WekaTrace

RAW_PATH = Path("/dockerdata/ukv3m/agentx_repro/datasets/tracelab_raw/syfi_coding_trace.jsonl.gz")
OUT_BASE = Path("/dockerdata/ukv3m/agentx_repro/datasets")
STATS_OUT = Path("/dockerdata/ukv3m/agentx_repro/datasets/tracelab_raw")
BLOCK_SIZE = 64
MAX_IDLE_GAP_S = 600.0


def parse_iso_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def build_session_requests(rows: list[dict]) -> tuple[list[dict], str]:
    """Convert raw TraceLab session rows into linear WekaStreamingRequest dicts."""
    rows.sort(key=lambda r: (r.get("round_index", 0), r.get("round_id", "")))
    model_counts = Counter(str(r.get("model") or "unknown") for r in rows)
    dominant_model = model_counts.most_common(1)[0][0]

    prev_hashes: list[int] = []
    next_id = 1
    out_reqs: list[dict] = []

    t0: float | None = None
    prev_end: float | None = None

    for r in rows:
        in_raw = r.get("input_tokens_total")
        if not in_raw or in_raw < BLOCK_SIZE:
            continue
        in_tok = (int(in_raw) // BLOCK_SIZE) * BLOCK_SIZE
        n_blocks = in_tok // BLOCK_SIZE
        out_tok = max(1, int(r.get("output_tokens") or 1))
        pref_raw = max(0, int(r.get("prefix_tokens") or 0))
        rec_pref_blocks = min(len(prev_hashes), pref_raw // BLOCK_SIZE, n_blocks)

        if not prev_hashes:
            pref_blocks = 0
        elif n_blocks >= len(prev_hashes):
            # Normal monotonic context growth: preserve full prior prefix chain.
            # (Cloud API prefix_tokens==0 after 5-min idle is server TTL expiry, not new content.)
            pref_blocks = len(prev_hashes)
        else:
            # Genuine Context Compaction (input shrank): preserve recorded prefix overlap.
            pref_blocks = rec_pref_blocks

        new_blocks = n_blocks - pref_blocks
        hashes = prev_hashes[:pref_blocks] + list(range(next_id, next_id + new_blocks))
        next_id += new_blocks
        prev_hashes = hashes

        te = r.get("timing_events") or []
        ts_list = [parse_iso_ts(ev.get("timestamp")) for ev in te]
        ts_list = [x for x in ts_list if x is not None]
        if ts_list:
            start_abs = min(ts_list)
            end_abs = max(ts_list)
        else:
            start_abs = (prev_end + 1.0) if prev_end is not None else 0.0
            end_abs = start_abs + max(0.5, out_tok / 40.0)

        if t0 is None:
            t0 = start_abs
        t_rel = max(0.0, start_abs - t0)
        api_time = max(0.05, min(600.0, end_abs - start_abs))
        think_time = None
        if prev_end is not None:
            think_time = max(0.0, start_abs - prev_end)
        prev_end = max(end_abs, start_abs + api_time)

        req_obj = {
            "t": round(t_rel, 3),
            "model": dominant_model,
            "in": in_tok,
            "out": out_tok,
            "hash_ids": hashes,
            "api_time": round(api_time, 3),
            "type": "s",
            "ttft": round(min(api_time, max(0.05, api_time * 0.25)), 3),
        }
        if think_time is not None:
            req_obj["think_time"] = round(think_time, 3)
        out_reqs.append(req_obj)

    return out_reqs, dominant_model


def _lcp_len(a: list[int], b: list[int]) -> int:
    m = 0
    for x, y in zip(a, b):
        if x == y:
            m += 1
        else:
            break
    return m


def extract_best_window(
    reqs: list[dict],
    min_in: int,
    max_in: int,
    max_total: int,
    min_turns: int,
    max_turns: int,
    max_idle_gap_s: float = MAX_IDLE_GAP_S,
) -> list[dict] | None:
    """Extract longest active contiguous window inside [min_in, max_in] with no multi-hour gaps
    and no hard context resets (overlap < 0.55 on shrink)."""
    best: list[dict] = []
    cur: list[dict] = []
    for r in reqs:
        in_tok = r["in"]
        out_tok = r["out"]
        valid = min_in <= in_tok <= max_in and (in_tok + out_tok) <= max_total
        if not valid:
            cur = []
            continue

        if cur:
            prev = cur[-1]
            dt = r["t"] - prev["t"]
            think = r.get("think_time") or 0.0
            # Break segment across long human idle gaps or timestamp anomalies
            if think > max_idle_gap_s or dt > (max_idle_gap_s + 600.0) or dt < 0.0:
                cur = [r]
                continue
            # If compaction dropped overlap below seam threshold, start a fresh segment
            lcp = _lcp_len(prev["hash_ids"], r["hash_ids"])
            min_len = min(len(prev["hash_ids"]), len(r["hash_ids"]))
            if min_len > 0 and (lcp / min_len) < 0.55:
                cur = [r]
                continue
            cur.append(r)
        else:
            cur = [r]

        if len(cur) > len(best):
            best = cur[:]

    if len(best) < min_turns:
        return None
    if len(best) > max_turns:
        best = best[:max_turns]

    # Re-zero relative timestamps to window start and clear think_time on turn 0
    t_base = best[0]["t"]
    cleaned: list[dict] = []
    for idx, r in enumerate(best):
        nr = dict(r)
        nr["t"] = round(max(0.0, nr["t"] - t_base), 3)
        if idx == 0:
            nr.pop("think_time", None)
        cleaned.append(nr)
    return cleaned


def verify_zero_splits(tr: dict) -> bool:
    """Verify trace passes WekaTrace validation AND triggers strictly 0 flattened-agent splits."""
    wt = WekaTrace.model_validate(tr)
    normals = [(i, req) for i, req in enumerate(wt.requests)]
    _, detect_normals = _split_off_preamble(normals)
    det = detect_agent_chains(
        detect_normals,
        seam_max_gap_seconds=Environment.DATASET.WEKA_SEAM_MAX_GAP_SECONDS,
        seam_min_overlap_ratio=Environment.DATASET.WEKA_SEAM_MIN_OVERLAP_RATIO,
    )
    return len(det.worker_indices) == 0


def compute_stats(traces: list[dict]) -> dict:
    isls, osls, turns, hits, thinks = [], [], [], [], []
    for tr in traces:
        reqs = tr["requests"]
        turns.append(len(reqs))
        prev_h: list[int] = []
        for r in reqs:
            isls.append(r["in"])
            osls.append(r["out"])
            if r.get("think_time") is not None:
                thinks.append(r["think_time"])
            h = r["hash_ids"]
            if prev_h and h:
                hits.append(_lcp_len(prev_h, h) / max(1, len(h)))
            prev_h = h
    isls.sort()
    osls.sort()
    thinks.sort()
    n = len(isls)
    nt = len(thinks)
    return {
        "traces": len(traces),
        "reqs": n,
        "turns_mean": round(statistics.mean(turns), 1),
        "turns_min": min(turns),
        "turns_max": max(turns),
        "isl_mean": round(statistics.mean(isls)),
        "isl_p25": isls[n // 4],
        "isl_p50": isls[n // 2],
        "isl_p90": isls[int(n * 0.9)],
        "isl_max": isls[-1],
        "osl_mean": round(statistics.mean(osls)),
        "osl_p50": osls[n // 2],
        "osl_p90": osls[int(n * 0.9)],
        "osl_max": osls[-1],
        "think_p50_s": round(thinks[nt // 2], 1) if nt else 0.0,
        "think_p90_s": round(thinks[int(nt * 0.9)], 1) if nt else 0.0,
        "think_max_s": round(thinks[-1], 1) if nt else 0.0,
        "turn_gt0_prefix_hit_mean": round(statistics.mean(hits), 4) if hits else 0.0,
    }


def write_dataset(name: str, traces: list[dict]) -> None:
    out_dir = OUT_BASE / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old non-traces.jsonl files to keep HF load_dataset clean
    for p in out_dir.iterdir():
        if p.name != "traces.jsonl":
            p.unlink()
    out_file = out_dir / "traces.jsonl"

    for tr in traces:
        assert verify_zero_splits(tr), f"Trace {tr['id']} failed zero-split gate!"

    with out_file.open("w") as f:
        for tr in traces:
            f.write(json.dumps(tr, separators=(",", ":")) + "\n")

    sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
    stats = compute_stats(traces)
    stats["sha256"] = sha
    STATS_OUT.mkdir(parents=True, exist_ok=True)
    (STATS_OUT / f"stats_{name}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"=== {name} (VERIFIED 0 EXTRA CHAINS) ===")
    print(json.dumps(stats, indent=2))


def main() -> None:
    print(f"Loading {RAW_PATH} ...")
    by_sess: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with gzip.open(RAW_PATH, "rt") as f:
        for line in f:
            d = json.loads(line)
            by_sess[(str(d.get("provider", "unk")), str(d["session_id"]))].append(d)

    print(f"Loaded {len(by_sess)} total sessions. Converting linear prefix chains...")
    converted: dict[tuple[str, str], tuple[list[dict], str]] = {}
    for key, rows in by_sess.items():
        if len(rows) < 10:
            continue
        reqs, dom_model = build_session_requests(rows)
        if len(reqs) >= 10:
            converted[key] = (reqs, dom_model)
    print(f"Converted {len(converted)} sessions with >=10 valid rounds.")

    configs = [
        # (name, allowed_providers, min_in, max_in, max_total, min_turns, max_turns, target_mean_isl, max_traces)
        ("tracelab-codex-160k-win-isl135k", {"codex"}, 108000, 159232, 159500, 12, 90, 135000, 110),
        ("tracelab-codex-196k-win-isl149k", {"codex"}, 112000, 195072, 195500, 12, 120, 149000, 110),
        ("tracelab-750k-win-isl512k", {"codex", "claude"}, 340000, 748032, 749500, 20, 260, 512000, 80),
    ]

    for name, provs, min_in, max_in, max_total, min_t, max_t, target_isl, max_tr in configs:
        cands = []
        rejected_split = 0
        for (prov, sid), (reqs, dom_model) in sorted(converted.items()):
            if prov not in provs:
                continue
            win = extract_best_window(reqs, min_in, max_in, max_total, min_t, max_t)
            if not win:
                continue
            tr = {
                "id": sid.replace(":", "_"),
                "models": [dom_model],
                "block_size": BLOCK_SIZE,
                "hash_id_scope": "local",
                "requests": win,
            }
            if not verify_zero_splits(tr):
                rejected_split += 1
                continue
            mean_isl = statistics.mean(r["in"] for r in win)
            cands.append((abs(mean_isl - target_isl), -len(win), prov, mean_isl, tr))

        if name == "tracelab-750k-win-isl512k":
            cands.sort(key=lambda x: (0 if x[2] == "codex" else 1, x[0], x[1]))
        else:
            cands.sort(key=lambda x: (x[0], x[1]))

        selected = [x[4] for x in cands[:max_tr]]
        prov_counts = defaultdict(int)
        for x in cands[:max_tr]:
            prov_counts[x[2]] += 1
        print(
            f"Selected {len(selected)}/{len(cands)} candidates for {name} "
            f"(providers={dict(prov_counts)}, rejected_by_split_gate={rejected_split})"
        )
        write_dataset(name, selected)


if __name__ == "__main__":
    main()
