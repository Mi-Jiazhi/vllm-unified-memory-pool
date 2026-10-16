# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step GPU breakdown of one decode-worker torch-profiler trace.

Steps are delimited on the GPU by the first kernel each ``execute_context_*``
annotation (one per engine step) launches; a step's span runs to the next
step's first kernel. CUDA-only traces carry no annotations; there the per-step
logits all-gather delimits steps. The compute path is every kernel launched by
the model thread (eager kernels plus every kernel of its CUDA graph replays,
including parallel branches); kernels launched by other threads (Unified KV admission,
publish, peer fetch) are reported separately as the side path. Overlapping
compute-path kernels split their common time equally.

Idle time on the compute path is split by the next kernel's launch call:
already queued and shorter than 20 us (hand-off gap), already queued and
longer (dependency wait), or launched only after the idle began (host wait).

usage: step_breakdown.py --model dsv32|m3 TRACE.pt.trace.json.gz OUT.json
"""

from __future__ import annotations

import argparse
import bisect
import collections
import gzip
import json
import re
import statistics

SMALL_GAP_US = 20.0
BIG_GAP_US = 100.0

# Ordered (category, regex) rules; the first match wins.
RULES_COMMON_HEAD = [
    (
        "TP 通信",
        r"cross_device_reduce|nccl|all_reduce|allreduce|AllGather|"
        r"all_gather|reduce_scatter|one_shot|two_shot|lamport",
    ),
    (
        "Unified-KV 内核",
        r"ukv|unified_kv|peer_fetch|publish_|_detect_|"
        r"_mask_compact|_resolve_sources|staging|_merge_sink|merge_and_sink|"
        r"writeback|lru_",
    ),
    (
        "MoE 路由专家 GEMM",
        r"fused_moe|grouped_gemm|m_grouped|moe_gemm|"
        r"cutlass_moe|moe_mm|moe_wna16|marlin_moe|MoeFC",
    ),
    (
        "MoE 路由/排序/归并",
        r"moe_align|moe_sum|topk_softmax|grouped_topk|"
        r"noaux|count_and_sort|moe_permute|moe_unpermute|expert_|_moe_|"
        r"shuffle_rows|routing|biased_grouped",
    ),
]
RULES_DSV32 = [
    (
        "Indexer (logits/top-k)",
        r"mqa_logits|indexer|top_k_per_row|topk_per_row|"
        r"radix|fast_topk|cp_gather_indexer|_topk_",
    ),
    (
        "FlashMLA 调度元数据",
        r"get_mla_metadata|mla_metadata|sched::|"
        r"get_decoding_metadata|tile_scheduler",
    ),
    (
        "稀疏 MLA 注意力",
        r"flash_fwd_splitkv_mla|flash_fwd_mla|mla_combine|"
        r"sparse_fp8|flash_mla|sparse_prefill",
    ),
    (
        "注意力前处理/KV 写入",
        r"rotary|rope|concat_and_cache|cache_mla|"
        r"reshape_and_cache|q_norm|kv_norm|qk_norm|_fused_qkv",
    ),
]
RULES_M3 = [
    (
        "Indexer (打分/top-k)",
        r"indexer|index_score|block_score|_topk_index|"
        r"topk|top_k|radix",
    ),
    ("块稀疏 GQA 注意力", r"gqa_sparse|sparse_attn|block_sparse|sparse_gqa"),
    (
        "稠密层 FlashAttention",
        r"flash_fwd|flash::|FlashAttn|fmha|"
        r"flash_attn|combine",
    ),
    (
        "注意力前处理/KV 写入",
        r"rotary|rope|Rope|reshape_and_cache|qknorm|"
        r"QNorm|qk_norm|kv_insert|KVInsert|cache_kernel",
    ),
]
RULES_COMMON_TAIL = [
    (
        "稠密 FP8 GEMM",
        r"w8a8|block_scaled|scaled_mm|fp8_gemm|cutlass|"
        r"sm90_fp8|deep_gemm|gemm_fp8|Fp8Gemm|cutlass3x",
    ),
    ("cuBLAS GEMM", r"nvjet|gemm|gemv|xmma|cublas|splitKreduce|Kernel2"),
    ("激活量化", r"quant|fp8|scaled_fp8"),
    ("RMSNorm", r"rms_norm|rmsnorm|RMSNorm|layernorm|layer_norm"),
    ("SwiGLU 激活", r"silu|act_and_mul|swiglu|gelu"),
]


def build_rules(model: str):
    mid = RULES_DSV32 if model == "dsv32" else RULES_M3
    return [(c, re.compile(p)) for c, p in RULES_COMMON_HEAD + mid + RULES_COMMON_TAIL]


def categorize(rules, name: str, cat: str) -> str:
    if cat in ("gpu_memcpy", "gpu_memset"):
        return "拷贝 (memcpy/memset)"
    for c, rx in rules:
        if rx.search(name):
            return c
    return "其他 (elementwise/元数据)"


def short_name(name: str) -> str:
    n = re.sub(r"<.*", "", name) if name.startswith("void ") else name
    n = n.removeprefix("void ")
    n = re.sub(r"\(.*", "", n)
    return n[:120]


ANNOT = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
STEP_MARKER = re.compile(r"ncclDevKernel_AllGather")


def analyse(path: str, model: str) -> dict:
    with gzip.open(path, "rt") as f:
        trace = json.load(f)
    ev = trace["traceEvents"]
    rules = build_rules(model)

    annots = [
        e
        for e in ev
        if e.get("ph") == "X"
        and e.get("cat") == "user_annotation"
        and ANNOT.match(e.get("name", ""))
    ]

    launches = {}
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver"):
            corr = e.get("args", {}).get("correlation")
            if corr is not None:
                launches[corr] = (e["ts"], e["ts"] + e["dur"], e["tid"], e["name"])

    gpu = []
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") not in (
            "kernel",
            "gpu_memcpy",
            "gpu_memset",
        ):
            continue
        a = e.get("args", {})
        corr = a.get("correlation")
        launch = launches.get(corr)
        gpu.append(
            {
                "ts": float(e["ts"]),
                "dur": float(e["dur"]),
                "name": e["name"],
                "cat": e["cat"],
                "stream": a.get("stream"),
                "launch_end": launch[1] if launch else None,
                "launch_tid": launch[2] if launch else None,
                "graph": bool(launch and "Graph" in launch[3]),
                "grid": a.get("grid"),
            }
        )
    gpu.sort(key=lambda g: g["ts"])
    if annots:
        model_tid = collections.Counter(e["tid"] for e in annots).most_common(1)[0][0]
    else:
        # CUDA-only trace: the model thread is the one replaying the graphs.
        launchers = collections.Counter(g["launch_tid"] for g in gpu if g["graph"])
        if not launchers:
            launchers = collections.Counter(g["launch_tid"] for g in gpu)
        model_tid = launchers.most_common(1)[0][0]
    annots = sorted((e for e in annots if e["tid"] == model_tid), key=lambda e: e["ts"])
    compute = [g for g in gpu if g["launch_tid"] == model_tid]
    side = [g for g in gpu if g["launch_tid"] != model_tid]

    starts, batch = [], []
    if annots:
        # Step start = first compute kernel launched inside each annotation.
        by_launch = sorted(
            (g for g in compute if g["launch_end"] is not None),
            key=lambda g: g["launch_end"],
        )
        le = [g["launch_end"] for g in by_launch]
        for an in annots:
            i = bisect.bisect_left(le, an["ts"])
            j = bisect.bisect_right(le, an["ts"] + an["dur"])
            ks = by_launch[i:j]
            if not ks:
                continue
            starts.append(min(k["ts"] for k in ks))
            m = ANNOT.match(an["name"])
            batch.append([int(m.group(1)), int(m.group(3))])
    else:
        # One logits all-gather per step closes the forward pass.
        starts = [g["ts"] for g in compute if STEP_MARKER.search(g["name"])]
    order = sorted(range(len(starts)), key=lambda i: starts[i])
    starts = [starts[i] for i in order]
    batch = [batch[i] for i in order] if batch else []

    steps = []
    for si in range(len(starts) - 1):
        t0, t1 = starts[si], starts[si + 1]
        ks = [g for g in compute if t0 <= g["ts"] < t1]
        steps.append(step_stats(ks, t0, t1, rules, side))
    rep = (
        sorted(range(len(steps)), key=lambda i: steps[i]["span"])[len(steps) // 2]
        if steps
        else 0
    )
    tl = []
    if steps:
        t0, t1 = starts[rep], starts[rep + 1]
        tl = timeline([g for g in compute if t0 <= g["ts"] < t1], t0, rules)
    return {
        "steps": steps,
        "batch": batch[:-1],
        "timeline_step": rep,
        "timeline": tl,
        "top_kernels": top_kernels(compute, starts, rules),
    }


def step_stats(ks, t0, t1, rules, side) -> dict:
    span = t1 - t0
    cats = collections.defaultdict(float)
    # Sweep line: split overlapped time equally among active kernels.
    pts = []
    for idx, k in enumerate(ks):
        a, b = k["ts"], min(k["ts"] + k["dur"], t1)
        if b > a:
            pts.append((a, 1, idx))
            pts.append((b, -1, idx))
    pts.sort(key=lambda p: (p[0], p[1]))
    active: set[int] = set()
    last = t0
    busy = 0.0
    gaps = []
    gap_start = t0
    for t, kind, idx in pts:
        if active and t > last:
            share = (t - last) / len(active)
            for i in active:
                cats[categorize(rules, ks[i]["name"], ks[i]["cat"])] += share
            busy += t - last
        if kind == 1:
            if not active and t > gap_start:
                gaps.append((gap_start, t, idx))
            active.add(idx)
        else:
            active.discard(idx)
            if not active:
                gap_start = t
        last = t
    if not active and t1 > gap_start:
        gaps.append((gap_start, t1, None))

    idle_small = idle_dep = idle_host = 0.0
    n_small = 0
    big = []
    for a, b, nxt in gaps:
        d = b - a
        launch_end = ks[nxt]["launch_end"] if nxt is not None else None
        host = launch_end is not None and launch_end > a
        if nxt is None:
            host = True
        if host:
            idle_host += d
        else:
            idle_dep += d
            if d < SMALL_GAP_US:
                idle_small += d
                n_small += 1
        if d >= BIG_GAP_US:
            big.append({"t": a - t0, "dur": d, "host": host})
    leads = sorted(
        (k["ts"] - k["launch_end"]) / 1000 for k in ks if k["launch_end"] is not None
    )

    def pct(p):
        return leads[min(int(p * len(leads)), len(leads) - 1)] if leads else 0.0

    side_busy = union_len([(g["ts"], g["ts"] + g["dur"]) for g in side], t0, t1)
    return {
        "span": span,
        "busy": busy,
        "idle_host": idle_host,
        "idle_dep": idle_dep,
        "idle_small": idle_small,
        "n_small": n_small,
        "cats": dict(cats),
        "kernels": len(ks),
        "graph_kernels": sum(1 for k in ks if k["graph"]),
        "side_busy": side_busy,
        "big_gaps": big,
        "lead_ms": {"min": pct(0), "p5": pct(0.05), "p50": pct(0.5)},
    }


def union_len(iv, t0, t1) -> float:
    iv = sorted((max(a, t0), min(b, t1)) for a, b in iv if b > t0 and a < t1)
    total, end = 0.0, t0
    for a, b in iv:
        if b > end:
            total += b - max(a, end)
            end = b
    return total


def timeline(ks, t0, rules):
    lanes_end: list[float] = []
    out = []
    for k in sorted(ks, key=lambda g: g["ts"]):
        a = k["ts"] - t0
        for lane, end in enumerate(lanes_end):
            if end <= a + 0.01:
                break
        else:
            lane = len(lanes_end)
            lanes_end.append(0.0)
        lanes_end[lane] = a + k["dur"]
        out.append(
            [
                round(a, 2),
                round(k["dur"], 2),
                lane,
                categorize(rules, k["name"], k["cat"]),
                short_name(k["name"]),
            ]
        )
    return out


def top_kernels(compute, starts, rules, per_cat=4):
    if len(starts) < 2:
        return {}
    n = len(starts) - 1
    t0, t1 = starts[0], starts[-1]
    agg = collections.defaultdict(lambda: [0.0, 0])
    for k in compute:
        if t0 <= k["ts"] < t1:
            key = (categorize(rules, k["name"], k["cat"]), short_name(k["name"]))
            agg[key][0] += k["dur"]
            agg[key][1] += 1
    out = collections.defaultdict(list)
    for (c, name), (d, cnt) in sorted(agg.items(), key=lambda x: -x[1][0]):
        if len(out[c]) < per_cat:
            out[c].append([name, d / n, cnt / n])
    return dict(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["dsv32", "m3"])
    p.add_argument("trace")
    p.add_argument("out")
    a = p.parse_args()
    res = analyse(a.trace, a.model)
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False)
    for i, s in enumerate(res["steps"]):
        top = sorted(s["cats"].items(), key=lambda x: -x[1])[:4]
        print(
            f"step {i}: span {s['span'] / 1000:.2f} ms "
            f"busy {s['busy'] / s['span'] * 100:.1f}% "
            f"host {s['idle_host'] / 1000:.2f} ms "
            f"side {s['side_busy'] / 1000:.2f} ms | "
            + "; ".join(f"{c} {v / 1000:.2f}" for c, v in top)
        )
    print(
        "batch",
        res["batch"],
        "median",
        statistics.median(s["span"] for s in res["steps"]) / 1000
        if res["steps"]
        else None,
    )


if __name__ == "__main__":
    main()
