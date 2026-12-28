"""Offline paired analysis of the Mistral P24 producer trace and original DP8 run."""

import argparse
import heapq
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

TOL = 3
MAX_SCRAPE_S = 1.5
EVENT_SLACK_S = 1.0
KEY = (
    "source_trace_id",
    "source_outer_idx",
    "turn_index",
    "message_content_chars",
    "message_count",
    "max_completion_tokens",
)
SOURCES = ("local_cache_hit", "external_kv_transfer", "local_compute")
HISTS = {
    "queue": "request_queue_time",
    "prefill": "request_prefill_time",
    "engine_total": "e2e_request_latency",
    "engine_ttft": "time_to_first_token",
}
TRACE = re.compile(r"\bukvreq\s+(?=\{)")
DECODER = json.JSONDecoder()


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def tokens(x):
    return number(x) and x >= 0 and int(x) == x


def lines(path):
    with path.open("rb") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as e:
                    raise ValueError(f"{path}:{n}: invalid JSON") from e


def completed(path):
    if not (path / "status.json").is_file():
        nested = list(path.glob("*/status.json"))
        if len(nested) == 1:
            path = nested[0].parent
    status = json.loads((path / "status.json").read_bytes())
    if (
        status.get("status") != "completed"
        or status.get("client_returncode") != 0
        or not status.get("end_wall")
        or status.get("parallel") != 24
    ):
        raise ValueError(f"{path}: need finalized, successful P24 run")
    return path, status


def get_requests(path):
    rows = list(lines(path / "requests.jsonl"))
    ids = [r["request_id"] for r in rows]
    if (
        not rows
        or len(set(ids)) != len(ids)
        or not all(ids)
        or not all(number(r.get("wall")) for r in rows)
    ):
        raise ValueError(f"{path}: empty, duplicate ID or missing request arrival")
    return rows


def attach_profiles(rows, profiles, counts):
    """Join whole sessions before filtering phases, failures or repeated turn keys."""
    front, client = defaultdict(list), defaultdict(list)
    for r in rows:
        front[r.get("session")].append(r)
    for p in profiles:
        client[p["metadata"].get("x_correlation_id")].append(p)
        counts["profile_rows"] += 1
    by_key = defaultdict(list)
    for session in front.keys() | client.keys():
        rr, pp = front[session], client[session]
        starts = [p["metadata"].get("request_start_ns") for p in pp]
        if (
            not session
            or len(rr) != len(pp)
            or not all(map(number, starts))
            or len(set(starts)) != len(pp)
            or len({r["wall"] for r in rr}) != len(rr)
        ):
            counts["nonbijective_session_request_rows"] += len(rr)
            counts["nonbijective_session_profile_rows"] += len(pp)
            continue
        pairs = list(
            zip(
                sorted(rr, key=lambda r: r["wall"]),
                sorted(pp, key=lambda p: p["metadata"]["request_start_ns"]),
            )
        )
        # The client calls the proxy on loopback. A shifted ordinal must not
        # silently survive a missing record compensated by an extra record.
        if any(
            not number(p["metadata"].get("request_end_ns"))
            or not (
                p["metadata"]["request_start_ns"] / 1e9
                <= r["wall"]
                <= p["metadata"]["request_end_ns"] / 1e9
            )
            for r, p in pairs
        ):
            counts["outside_client_lifetime_session_rows"] += len(rr)
            continue
        for r, p in pairs:
            m, vals = p["metadata"], p.get("metrics", {})
            counts["session_order_joined"] += 1
            length = vals.get("input_sequence_length", {}).get("value")
            usage = vals.get("usage_prompt_tokens", {}).get("value")
            if tokens(length) and length > 0 and (usage is None or usage == length):
                r["input"] = int(length)
            ttft = vals.get("time_to_first_token", {})
            if ttft.get("unit") == "ms" and number(ttft.get("value")):
                r["client_ttft"] = ttft["value"] / 1000
            r["profile_ok"] = (
                m.get("benchmark_phase") == "profiling"
                and not m.get("was_cancelled")
                and not p.get("error")
                and not m.get("context_overflow_skip")
                and r.get("client_ttft", 0) > 0
                and "input" in r
            )
            k = tuple(m.get(s) for s in KEY[:3]) + tuple(r.get(s) for s in KEY[3:])
            if None not in k and k[0]:
                by_key[k].append(r)
    counts["duplicate_key_rows"] = sum(len(v) for v in by_key.values() if len(v) > 1)
    unique = {k: v[0] for k, v in by_key.items() if len(v) == 1}
    counts["unique_turn_keys"] = len(unique)
    counts["usable_unique_profiling_turns"] = sum(
        r["profile_ok"] for r in unique.values()
    )
    return unique


def attach_handoffs(rows, handoffs, ukv, counts):
    events = defaultdict(dict)
    for h in handoffs:
        kind = "handoff" if ukv else h["event"]
        slot = events[h["request_id"]]
        if kind in slot:
            raise ValueError(f"duplicate {kind} for {h['request_id']}")
        slot[kind] = h
    for r in rows:
        e = events.pop(r["request_id"], {})
        h = e.get("handoff" if ukv else "d_end", {})
        ret = e.get("p_done", {})
        r["recv"], r["first"] = h.get("t_recv"), h.get("t_d_first_chunk")
        r["done"] = h.get("t_p_done") if ukv else ret.get("t")
        if ukv and h and h.get("prefill_index") != r["prefill_index"]:
            raise ValueError("UKV handoff and request disagree on destination")
        r["handoff_ok"] = (
            all(number(r[k]) for k in ("recv", "done", "first"))
            and r["done"] >= r["recv"]
            and r["first"] >= r["recv"]
            and (ukv or ret.get("status") == 200)
        )
        if ukv:
            r["ctx"] = h.get("ctx_tokens")
        counts["complete_handoffs"] += int(r["handoff_ok"])
    # UKV logs pinned health checks in handoff.jsonl but rotates requests.jsonl.
    counts["handoff_only_ids"] = len(events)
    if not ukv and events:
        raise ValueError("DP8 has unaccounted handoffs; cannot replay routing")
    return [e["handoff"] for e in events.values()] if ukv else []


def replay_dp8(rows, endpoints, counts):
    """Replay all arrivals, including warmup; p_done, not decode end, releases P."""
    active = [[] for _ in range(16)]
    sessions, pinned = [0] * 16, {}
    # After an unexplained routing divergence the hidden rank is not known.
    trusted = True
    for r in sorted(rows, key=lambda x: x["wall"]):
        t, sid = r["wall"], r.get("session")
        for heap in active:
            while heap and heap[0] < t:
                heapq.heappop(heap)
        if sid in pinned:
            rank, reason = pinned[sid], "sticky"
        else:
            rank = min(range(16), key=lambda i: (len(active[i]), sessions[i], i))
            reason = "new" if sid else "unpinned"
            if sid:
                pinned[sid] = rank
                sessions[rank] += 1
        fit = (
            rank // 8 == r.get("prefill_index")
            and reason == r.get("route")
            and endpoints[rank // 8] == r.get("prefill")
        )
        counts["replay_frontend_disagreements"] += int(not fit)
        trusted &= fit
        r["rank"], r["rank_ok"] = rank, trusted
        r["idle"] = not active[rank]
        counts["trusted_rank_rows"] += int(trusted)
        done = r["done"]
        if not number(done) or done <= t:
            trusted = False
            done = math.inf
        heapq.heappush(active[rank], done)


def idle_ukv(rows, extras):
    """Count other routed P legs not yet returned at proxy receive, not at free."""
    ranks = defaultdict(list)
    for r in rows:
        ranks[r["prefill_index"]].append((r["recv"], r["done"], r))
    for h in extras:
        ranks[h["prefill_index"]].append((h.get("t_recv"), h.get("t_p_done"), None))
    for jobs in ranks.values():
        # An unknown interval must not turn its neighbors into apparently idle rows.
        jobs = [
            (
                a if number(a) else -math.inf,
                b if number(b) and (not number(a) or b >= a) else math.inf,
                r,
            )
            for a, b, r in jobs
        ]
        heap = []
        for t, batch in groupby(sorted(jobs, key=lambda x: x[0]), key=lambda x: x[0]):
            batch = list(batch)
            while heap and heap[0] < t:
                heapq.heappop(heap)
            for _, _, r in batch:
                if r is not None:
                    r["idle"] = math.isfinite(t) and not heap and len(batch) == 1
            for _, done, _ in batch:
                heapq.heappush(heap, done)


def read_traces(root, pairs, counts):
    by_id = defaultdict(list)
    for idx, (name, _, _) in enumerate(pairs):
        for dp in range(4):
            path = root / f"pair_{name}" / f"prefill_dp{dp}_pp0.log"
            if not path.is_file():
                counts["missing_producer_logs"] += 1
                continue
            counts["producer_logs_read"] += 1
            with path.open(errors="replace") as f:
                for line in f:
                    for m in TRACE.finditer(line):
                        try:
                            rec, _ = DECODER.raw_decode(line, m.end())
                            rid = rec["id"].removeprefix("chatcmpl-")
                        except (ValueError, KeyError, AttributeError):
                            counts["malformed_trace_records"] += 1
                            continue
                        by_id[rid].append((idx * 4 + dp, rec))
    counts["unique_trace_ids_seen"] = len(by_id)
    counts["duplicate_trace_ids"] = sum(len(v) != 1 for v in by_id.values())
    return {i: v[0] for i, v in by_id.items() if len(v) == 1}


def validate_trace(r, entry):
    if entry is None:
        return "missing_or_duplicate"
    rank, t = entry
    if rank != r["prefill_index"]:
        return "wrong_replica"
    async_load = "load_admit" in t
    if async_load and "compute_admit" in t:
        return "mixed_admissions_fields_overwritable"
    if ("load_done" in t) != async_load:
        return "incomplete_load_events"
    admit = t.get("load_admit" if async_load else "compute_admit")
    times = [t.get("arrival"), admit]
    if async_load:
        times.append(t["load_done"])
    times.extend(t.get(s) for s in ("first_compute", "finished", "freed"))
    if not all(map(number, times)) or times != sorted(times):
        return "missing_or_disordered_times"
    # Admission fields are last-write-wins, while computed accumulates scheduled
    # tokens. Never infer a local hit merely from a short compute or no load.
    if not all(tokens(t.get(s)) for s in ("prompt", "local", "ext", "computed")):
        return "missing_token_accounting"
    if (
        not t["prompt"]
        or not t["computed"]
        or t["local"] + t["ext"] + t["computed"] != t["prompt"]
        or (async_load and not t["ext"])
    ):
        return "inconsistent_token_accounting"
    r["trace"], r["admit"], r["async"] = t, admit, async_load
    return "verified"


def metric_keys(model):
    keys = []
    for i in range(16):
        labels = f'engine="{i % 8}",model_name="{model}"'
        k = {
            s: "vllm:prompt_tokens_by_source_total{" + labels + f',source="{s}"}}'
            for s in SOURCES
        }
        k["generated"] = "vllm:generation_tokens_total{" + labels + "}"
        for short, hist in HISTS.items():
            for part in ("sum", "count"):
                k[f"{short}_{part}"] = f"vllm:{hist}_seconds_{part}{{{labels}}}"
        keys.append(k)
    return keys


def metric_events(snaps, model, counts):
    """Read two adjacent samples at a time, never differences across missing scrapes."""
    keys, prev, prev_t, events = metric_keys(model), {}, None, defaultdict(list)
    for snap in snaps:
        t, inst = snap["wall"], snap["inst"]
        if not number(t) or (prev_t is not None and t <= prev_t):
            raise ValueError("non-increasing sampler clock")
        cur = {}
        for rank, names in enumerate(keys):
            series = inst.get(f"p{rank // 8}", {})
            v = cur[rank] = {
                k: series[key] for k, key in names.items() if key in series
            }
            if rank not in prev:
                continue
            d = {k: val - prev[rank][k] for k, val in v.items() if k in prev[rank]}
            if not all(tokens(d.get(s)) for s in SOURCES):
                counts["unusable_source_intervals"] += 1
                continue
            n = sum(d[s] for s in SOURCES)
            if not n:
                continue
            counts["rank_intervals_with_input"] += 1
            good = (
                t - prev_t <= MAX_SCRAPE_S
                and d.get("generated") == 1
                and all(
                    d.get(h + "_count") == 1
                    and number(d.get(h + "_sum"))
                    and d[h + "_sum"] >= 0
                    for h in HISTS
                )
            )
            counts["complete_single_finish_intervals"] += int(good)
            events[rank].append(dict(lo=prev_t, hi=t, n=n, d=d, good=good))
        prev_t, prev = t, cur
        counts["snapshots"] += 1
    return events


def match_events(rows, events, counts):
    # Build both directions before selecting idle, phase, local or common keys.
    # A row with unknown length can still contest a nearby event on its rank.
    owners, candidates = Counter(), {}
    for r in rows:
        ranks = (
            [r["rank"]]
            if r["rank_ok"]
            else range(8 * r["prefill_index"], 8 * r["prefill_index"] + 8)
        )
        done = r["done"]
        possible = [
            (rank, i)
            for rank in ranks
            for i, e in enumerate(events.get(rank, ()))
            if (
                not number(done)
                or e["lo"] - EVENT_SLACK_S <= done <= e["hi"] + EVENT_SLACK_S
            )
            and e["hi"] + EVENT_SLACK_S >= r["wall"]
            and ("input" not in r or abs(e["n"] - r["input"]) <= TOL)
        ]
        if r["rank_ok"] and number(done):
            candidates[r["request_id"]] = possible
        owners.update(possible)
    counts["contested_metric_intervals"] = sum(v > 1 for v in owners.values())
    for r in rows:
        cand = candidates.get(r["request_id"], [])
        if len(cand) != 1 or "input" not in r or owners[cand[0]] != 1:
            continue
        rank, i = cand[0]
        e = events[rank][i]
        if e["good"]:
            r["event"] = e
            counts["exclusive_complete_events_matched"] += 1


def clock_bounds(rows, pairs):
    """Causal envelope, not an NTP measurement; unverified drift is not corrected."""
    anchors = defaultdict(list)
    for r in rows:
        if "trace" in r and r["handoff_ok"]:
            t = r["trace"]
            host = pairs[r["prefill_index"] // 4][1]
            anchors[host].append((t["finished"] - r["done"], t["arrival"] - r["recv"]))
    out = {}
    for _, host, _ in pairs:
        a = anchors[host]
        lo = max((x for x, _ in a), default=None)
        hi = min((y for _, y in a), default=None)
        ok = len(a) >= 10 and 0 <= hi - lo <= 0.100
        out[host] = {
            "anchors": len(a),
            "usable_conditional_bounds": ok,
            "offset_lower_s": lo,
            "offset_upper_s": hi,
        }
    return out


def paired_rows(uk, base, pairs, clocks, counts):
    groups = defaultdict(list)
    for k in uk.keys() & base.keys():
        u, b = uk[k], base[k]
        counts["unique_common_keys"] += 1
        if not (
            u["profile_ok"]
            and b["profile_ok"]
            and u["handoff_ok"]
            and b["handoff_ok"]
            and b["rank_ok"]
        ):
            continue
        counts["profiling_valid_handoffs_routing"] += 1
        if not (u["idle"] and b["idle"]):
            continue
        counts["both_arrived_idle"] += 1
        if "trace" not in u or "event" not in b:
            continue
        counts["both_instrumented"] += 1
        t, e = u["trace"], b["event"]
        lengths = [t["prompt"], u["ctx"], u["input"], b["input"], e["n"]]
        if (
            not all(tokens(x) and x > 0 for x in lengths)
            or max(lengths) - min(lengths) > TOL
        ):
            continue
        counts["all_input_lengths_within_3"] += 1
        d = e["d"]
        if 10 * t["local"] <= 9 * t["prompt"] or 10 * d[SOURCES[0]] <= 9 * e["n"]:
            continue
        p = (u["done"] - u["recv"], b["done"] - b["recv"])
        eng = (t["finished"] - t["arrival"], d["engine_total_sum"])
        stages = {
            "proxy_p_total": p,
            "engine_arrival_to_finish": eng,
            # For the one-token P leg this DP8 residual includes the small
            # first-token-to-frontend tail, so the paired difference is a lower bound.
            "before_first_schedule_vs_base_upper_bound": (
                t["first_compute"] - t["arrival"],
                eng[1] - d["prefill_sum"],
            ),
            "first_compute_to_finished_vs_base_prefill": (
                t["finished"] - t["first_compute"],
                d["prefill_sum"],
            ),
            "proxy_p_minus_engine_total": (p[0] - eng[0], p[1] - eng[1]),
            "proxy_p_return_to_first_chunk": (
                u["first"] - u["done"],
                b["first"] - b["done"],
            ),
            "proxy_recv_to_first_chunk": (
                u["first"] - u["recv"],
                b["first"] - b["recv"],
            ),
            "client_ttft": (u["client_ttft"], b["client_ttft"]),
        }
        detail = {
            "ukv_arrival_to_admit": u["admit"] - t["arrival"],
            "ukv_admit_to_first_compute": t["first_compute"] - u["admit"],
            "ukv_finished_to_freed_not_on_p_critical_path": t["freed"] - t["finished"],
            "base_engine_ttft": d["engine_ttft_sum"],
            "base_engine_total_minus_queue_prefill": eng[1]
            - d["queue_sum"]
            - d["prefill_sum"],
        }
        host = pairs[u["prefill_index"] // 4][1]
        clock, bounds = clocks[host], None
        if clock["usable_conditional_bounds"]:
            lo, hi = clock["offset_lower_s"], clock["offset_upper_s"]
            before, after = t["arrival"] - u["recv"], u["done"] - t["finished"]
            bounds = (before - hi, before - lo, after + lo, after + hi)
        row = (stages, detail, (t["computed"], d[SOURCES[2]]), k[0], bounds)
        groups["majority_local"].append(row)
        if not u["async"]:
            groups["majority_local_no_ukv_async_load"].append(row)
            if t["ext"] == 0 and d[SOURCES[1]] == 0:
                groups["no_async_zero_external_both"].append(row)
    return groups


def med(values):
    return round(median(values), 5)


def summarize(rows, denominator):
    n = len(rows)
    report = {
        "pairs": n,
        "distinct_source_traces": len({r[3] for r in rows}),
        "fraction_of_unique_common_keys": round(n / denominator, 4)
        if denominator
        else None,
        "small_sample": n < 20,
        "cross_host_bounded_pairs": sum(r[4] is not None for r in rows),
    }
    report["cross_host_split_status"] = (
        "no_pairs"
        if not n
        else "conditional_bounds"
        if report["cross_host_bounded_pairs"] == n
        else "insufficient_clock_evidence"
    )
    if not n:
        return report

    def compare(pairs):
        return [
            med(x for x, _ in pairs),
            med(y for _, y in pairs),
            med(x - y for x, y in pairs),
        ]

    report["paired_stage_medians_s"] = {
        k: compare([r[0][k] for r in rows]) for k in rows[0][0]
    }
    report["same_pairs_other_medians_s"] = {
        k: med(r[1][k] for r in rows) for k in rows[0][1]
    }
    report["computed_input_tokens_medians"] = compare([r[2] for r in rows])
    crossings = Counter(tuple(v <= 15 for v in r[0]["client_ttft"]) for r in rows)
    report["client_ttft_within_15s_pairs"] = dict(
        both=crossings[True, True],
        ukv_only=crossings[True, False],
        base_only=crossings[False, True],
        neither=crossings[False, False],
    )
    if report["cross_host_bounded_pairs"] == n:
        report["conditional_ukv_cross_host_median_bounds_s"] = {
            name: [med(r[4][i] for r in rows), med(r[4][i + 1] for r in rows)]
            for name, i in [("recv_to_arrival", 0), ("finished_to_p_return", 2)]
        }
    return report


def analyze(uk_dir, base_dir):
    uk_dir, us = completed(uk_dir)
    base_dir, bs = completed(base_dir)
    pairs = us["pairs"]
    inst = [x for x in bs["instances"] if x["role"] == "prefill"]
    if (
        len(pairs) != 2
        or len({x[0] for x in pairs}) != 2
        or bs.get("group") != "base_dp8"
        or us["model"] != bs["model"]
        or [(x["name"], x["dp"]) for x in inst] != [("p0", 8), ("p1", 8)]
    ):
        raise ValueError(
            "expected two UKV pairs and two original eight-rank DP8 frontends"
        )
    u, b = get_requests(uk_dir), get_requests(base_dir)
    for rows, nfront in ((u, 8), (b, 2)):
        if any(r.get("prefill_index") not in range(nfront) for r in rows):
            raise ValueError("missing or invalid producer frontend index")
    uc, bc, funnel = Counter(requests=len(u)), Counter(requests=len(b)), Counter()
    profile = "perf_out/aiperf/profile_export.jsonl"
    uk = attach_profiles(u, lines(uk_dir / profile), uc)
    base = attach_profiles(b, lines(base_dir / profile), bc)
    extras = attach_handoffs(u, lines(uk_dir / "handoff.jsonl"), True, uc)
    attach_handoffs(b, lines(base_dir / "handoff.jsonl"), False, bc)
    idle_ukv(u, extras)
    replay_dp8(b, [f"{x['hosts'][0]}:{x['port']}" for x in inst], bc)
    traces = read_traces(uk_dir, pairs, uc)
    for r in u:
        uc["trace_" + validate_trace(r, traces.get(r["request_id"]))] += 1
    if not traces:
        raise ValueError(
            f"{uk_dir}: no unique producer request traces; check collected pp0 logs"
        )
    events = metric_events(lines(base_dir / "metrics.jsonl"), bs["model"], bc)
    match_events(b, events, bc)
    clocks = clock_bounds(u, pairs)
    groups = paired_rows(uk, base, pairs, clocks, funnel)
    return {
        "runs": {"ukv": str(uk_dir), "base": str(base_dir)},
        "turn_key": KEY,
        "coverage": {"ukv": uc, "base": bc, "paired_funnel": funnel},
        "clock": {
            "independent_sync_evidence": False,
            "producer_minus_proxy": clocks,
            "rule": "Conditional on constant offset: >=10 anchors and width <=100 ms "
            "on each represented host; otherwise withhold the one-way split.",
        },
        "groups": {
            g: summarize(groups[g], funnel["unique_common_keys"])
            for g in (
                "majority_local",
                "majority_local_no_ukv_async_load",
                "no_async_zero_external_both",
            )
        },
        "reading": [
            "Medians: [UKV, DP8, paired UKV minus DP8]. Same turns at every stage.",
            "Idle: no earlier P return outstanding on that replica; not device idle.",
            "UKV: compare the recorded local count with prompt-ext-computed. Reject "
            "mixed admissions or inconsistent counts. Not an independent cache probe.",
            "Local >90% of full input; strict also requires zero external on both.",
            "DP8: adjacent <=1.5 s samples on replayed rank; input within 3; P return "
            "within interval +/-1 s; exclusive match, one token, one count per hist.",
            "UKV first_compute is a scheduler timestamp. DP8 queue starts at enqueue; "
            "prefill ends at first token. The residual includes both engine ends.",
            "Freed is not P return. In DP8 a decode chunk can arrive before P returns.",
            "Turns can share a trace. Small groups (<20) are descriptive only. "
            "No hardware attribution or sum of marginal medians.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ukv", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = analyze(args.ukv, args.base)
    except (OSError, ValueError, KeyError) as e:
        print(json.dumps({"error": str(e)}))
        return 1
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
