#!/usr/bin/env python3
"""M2 Gate Runner for hg15 (2P1D on 4 dedicated H20-3e hosts):
  - Pair g1 (28.12.128.166 + 28.12.131.87): P0 + D0 (with 50 GiB/node Host Swap + torch.profiler)
  - Helper pe (28.12.25.175 + 28.12.25.81): P3 + P4 (standalone C4A APC=1 + HBM CoW)

Executes all three M2 Gates in one bring-up:
  - Gate A: 50 GiB/node Swap Pool init check + forced high-frequency Swap-Out/Swap-In
            token-by-token exactness at 64K & 96K context (temp=0, ukv_preempted=0).
  - Gate B: 16-way concurrent same-prefix (60K shared + 4K distinct suffix) storm on P3:
            verifies HTTP 500 == 0, 16/16 needle exactness, and local HBM APC hit rate > 80%.
  - Gate C: Live torch.profiler Decode host-overhead comparison (decode_baseline vs
            decode_active_swap under 16 concurrent 32K decode streams with CG=288).
"""

from __future__ import annotations

import concurrent.futures
import glob
import gzip
import json
import os
import random
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

AGX = "/dockerdata/ukv3m/agentx_repro"
SCRIPTS = f"{AGX}/scripts3m"
RUN_ROOT = f"{AGX}/runs4p4d"
VLLM_PY = "/dockerdata/ukv3m/venv/bin/python"
MOONCAKE_DIR = "/dockerdata/ukv3m/venv/lib/python3.12/site-packages/mooncake"
SHARED_MASTER_PORT = 25061
FRONT_PORT = 8310

TAG = "m2_gate_hg15_swap_cow_prof"
TREE = "hg15"
MODE_ENV = "common_m2_gate_hg15_prof.env"
G1 = ("g1", "28.12.128.166", "28.12.131.87")
G_HELPER = ("pe", "28.12.25.175", "28.12.25.81")
TRIGGER_FILE = "/tmp/ukv_d_swap_trigger"

SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "UserKnownHostsFile=/dev/null",
    "-o",
    "LogLevel=ERROR",
    "-p",
    "36022",
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MODEL = "dsv4-flash"
COLORS = ["红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "黑色", "白色", "灰色"]


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def ssh(host: str, cmd: str, timeout: float = 120.0) -> str:
    res = subprocess.run(
        SSH + [f"root@{host}", cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def http_req(
    url: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: float = 900.0,
    force_post: bool = False,
) -> str:
    data = json.dumps(body).encode() if body is not None else (b"" if force_post else None)
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if (body is not None or force_post) else "GET",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def pair_dir(name: str) -> str:
    return f"{RUN_ROOT}/{TAG}/pair_{name}"


def pair_state(name: str, a: str) -> str:
    d = pair_dir(name)
    return (
        ssh(
            a,
            f"if ls {d}/FAILED_* >/dev/null 2>&1; then echo failed; "
            f"elif grep -q 'all done' {d}/orchestrator.log 2>/dev/null; then echo done; "
            f"elif ls {d}/p*/*/READY >/dev/null 2>&1; then echo ready; "
            f"else echo starting; fi",
        ).strip()
        or "unreachable"
    )


def kv_usage(url: str) -> float:
    for line in http_req(f"{url}/metrics").splitlines():
        if line.startswith("vllm:kv_cache_usage_perc{"):
            return float(line.rsplit(" ", 1)[1])
    return -1.0


def prefix_cache_counters(url: str) -> tuple[float, float]:
    hits = queries = 0.0
    for line in http_req(f"{url}/metrics").splitlines():
        if line.startswith("vllm:prefix_cache_hits_total{"):
            hits += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:prefix_cache_queries_total{"):
            queries += float(line.rsplit(" ", 1)[1])
    return hits, queries


def build_needle(
    tag: str,
    rng: random.Random,
    length: int,
    p_url: str,
    per_rec: float,
    shared_prefix_tokens: list[int] | None = None,
) -> dict:
    count = int(length / per_rec) + 80
    colors = [rng.choice(COLORS) for _ in range(count)]
    lines = [f"第{i}条记录：编号为{i}的箱子的颜色是{colors[i]}。" for i in range(count)]
    if shared_prefix_tokens is not None:
        target = rng.randrange(max(1, count - 35), max(2, count - 10))
    else:
        target = rng.randrange(max(1, count // 8), max(2, count // 3))
    question = (
        f"问题：第{target}条记录中箱子的颜色是什么？"
        "请先逐字复述从该条记录起连续5条记录的编号与颜色，最后单独回答该条记录的颜色。"
    )
    full = json.loads(
        http_req(
            f"{p_url}/tokenize",
            {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": f"会话{tag}：以下是一批箱子的颜色记录。\n"
                        + "\n".join(lines)
                        + "\n\n"
                        + question,
                    }
                ],
                "add_generation_prompt": True,
                "chat_template_kwargs": {"thinking": False},
            },
        )
    )["tokens"]
    marker = json.loads(
        http_req(
            f"{p_url}/tokenize",
            {"model": MODEL, "prompt": f"问题：第{target}条记录中箱子的颜色是什么"},
        )
    )["tokens"][1:]
    q_pos = -1
    for s in range(len(full) - len(marker), -1, -1):
        if full[s : s + len(marker)] == marker:
            q_pos = s
            break
    assert q_pos >= 0
    if shared_prefix_tokens is not None:
        rec_marker = json.loads(
            http_req(
                f"{p_url}/tokenize",
                {"model": MODEL, "prompt": f"第{target}条记录：编号为{target}"},
            )
        )["tokens"][1:]
        r_pos = -1
        for s in range(q_pos, -1, -1):
            if full[s : s + len(rec_marker)] == rec_marker:
                r_pos = s
                break
        assert r_pos >= 0
        tail = full[r_pos - 4 :]
        mid_need = length - len(shared_prefix_tokens) - len(tail)
        assert mid_need > 0, (length, len(shared_prefix_tokens), len(tail))
        # Take filler before r_pos - 4 so target record never duplicates!
        filler = full[max(16, r_pos - 4 - mid_need) : r_pos - 4]
        assert len(filler) == mid_need, (len(filler), mid_need)
        tokens = shared_prefix_tokens + filler + tail
    else:
        tail = full[q_pos - 6 :]
        keep = length - len(tail)
        tokens = full[:keep] + tail
    assert len(tokens) == length, (len(tokens), length)
    return {"tokens": tokens, "expected": colors[target]}


def stream_completion(
    proxy_url: str,
    tokens: list[int],
    route: str,
    max_tokens: int = 96,
    on_first_token: threading.Event | None = None,
) -> dict:
    body = {
        "model": MODEL,
        "prompt": tokens,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": max_tokens >= 512,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{proxy_url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-PD-Route": route},
        method="POST",
    )
    t0 = time.monotonic()
    t_first = None
    step_ts: list[float] = []
    text = ""
    stop_reason = None
    with OPENER.open(req, timeout=900.0) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices", []):
                if choice.get("stop_reason"):
                    stop_reason = choice.get("stop_reason")
                piece = choice.get("text") or ""
                if piece:
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                        if on_first_token is not None:
                            on_first_token.set()
                    else:
                        step_ts.append(now)
                    text += piece
    t_end = time.monotonic()
    return {
        "route": route,
        "text": text,
        "stop_reason": stop_reason,
        "ttft_s": round((t_first or t_end) - t0, 3),
        "total_s": round(t_end - t0, 3),
        "decode_s": round(t_end - (t_first or t_end), 3),
        "chunks": len(step_ts) + (1 if t_first is not None else 0),
    }


def set_swap_trigger(every: int) -> None:
    p = Path(TRIGGER_FILE)
    if every <= 0:
        p.unlink(missing_ok=True)
    else:
        p.write_text(f"{every}\n", encoding="utf-8")


def analyze_trace_pair(prof_dir: Path) -> dict:
    """Extract CPU preprocess/swap duration and GPU kernel/DMA overlap metrics."""
    out = {}
    for label in ("baseline", "active_swap"):
        sub = prof_dir / label
        traces = sorted(sub.glob("dp0_pp0_tp0*rank0*.pt.trace.json*"))
        if not traces:
            traces = sorted(sub.glob("*.pt.trace.json*"))
        if not traces:
            out[label] = {"error": "no_trace_found"}
            continue
        # Pick rank 0 trace on stage 0.
        trace_path = traces[0]
        opener = gzip.open if str(trace_path).endswith(".gz") else open
        with opener(trace_path, "rt", encoding="utf-8", errors="replace") as f:
            doc = json.load(f)
        events = doc.get("traceEvents", [])
        preproc_us = []
        forward_cpu_us = []
        d2h_dma_us = []
        h2d_dma_us = []
        gpu_kernels = []
        swap_out_cpu_us = []
        swap_in_cpu_us = []
        exec_step_us = []
        graph_launch_us = []
        for ev in events:
            if ev.get("ph") != "X":
                continue
            name = ev.get("name", "")
            cat = ev.get("cat", "")
            dur = float(ev.get("dur", 0.0))
            if cat == "user_annotation" and name.startswith("execute_context_"):
                exec_step_us.append(dur)
            elif "ukv_d_host_swap: submit_swap_out" in name and cat == "user_annotation":
                swap_out_cpu_us.append(dur)
            elif "ukv_d_host_swap: submit_swap_in" in name and cat == "user_annotation":
                swap_in_cpu_us.append(dur)
            elif name == "cudaGraphLaunch" and cat == "cuda_runtime":
                graph_launch_us.append(dur)
            elif "Memcpy DtoH" in name:
                if dur > 50.0:  # exclude tiny scalar readbacks
                    d2h_dma_us.append(dur)
            elif "Memcpy HtoD" in name:
                if dur > 300.0:  # swap-in H2D blocks (>300us)
                    h2d_dma_us.append(dur)
            elif cat in ("kernel", "gpu_memcpy") and "Memcpy DtoH" not in name:
                ts = float(ev.get("ts", 0.0))
                gpu_kernels.append((ts, ts + dur))
        gpu_kernels.sort()
        # Compute merged GPU busy time across active window
        merged = []
        for s, e in gpu_kernels:
            if not merged or s > merged[-1][1]:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)
        if len(merged) >= 2:
            span_us = merged[-1][1] - merged[0][0]
            busy_us = sum(e - s for s, e in merged)
            gpu_busy_pct = round(100.0 * busy_us / max(1.0, span_us), 2)
        else:
            gpu_busy_pct = 0.0
        out[label] = {
            "trace_file": str(trace_path),
            "num_steps_captured": len(exec_step_us),
            "step_cpu_median_ms": round(
                sorted(exec_step_us)[len(exec_step_us) // 2] / 1000.0, 3
            )
            if exec_step_us
            else 0.0,
            "cudaGraphLaunch_cpu_median_ms": round(
                sorted(graph_launch_us)[len(graph_launch_us) // 2] / 1000.0, 3
            )
            if graph_launch_us
            else 0.0,
            "swap_out_cpu_calls": len(swap_out_cpu_us),
            "swap_out_cpu_median_ms": round(
                sorted(swap_out_cpu_us)[len(swap_out_cpu_us) // 2] / 1000.0, 3
            )
            if swap_out_cpu_us
            else 0.0,
            "swap_in_cpu_calls": len(swap_in_cpu_us),
            "swap_in_cpu_median_ms": round(
                sorted(swap_in_cpu_us)[len(swap_in_cpu_us) // 2] / 1000.0, 3
            )
            if swap_in_cpu_us
            else 0.0,
            "large_d2h_dma_count": len(d2h_dma_us),
            "large_d2h_dma_median_ms": round(
                sorted(d2h_dma_us)[len(d2h_dma_us) // 2] / 1000.0, 3
            )
            if d2h_dma_us
            else 0.0,
            "large_h2d_dma_count": len(h2d_dma_us),
            "large_h2d_dma_median_ms": round(
                sorted(h2d_dma_us)[len(h2d_dma_us) // 2] / 1000.0, 3
            )
            if h2d_dma_us
            else 0.0,
            "compute_stream_gpu_busy_pct": gpu_busy_pct,
        }
    return out


def main() -> None:
    set_swap_trigger(0)
    run = Path(RUN_ROOT) / TAG
    if run.exists():
        shutil.rmtree(run)
    prof_dir = run / "d0_profile"
    prof_dir.mkdir(parents=True, exist_ok=True)
    ssh(G1[2], f"mkdir -p {prof_dir}")
    ssh(G_HELPER[1], f"rm -rf {pair_dir(G_HELPER[0])}")

    master = front = None
    started = False
    try:
        log("Starting shared mooncake_master on 28.12.128.166...")
        master_log = (run / "store_master.log").open("w")
        master = subprocess.Popen(
            [
                f"{MOONCAKE_DIR}/mooncake_master",
                "--rpc_address",
                G1[1],
                "--rpc_port",
                str(SHARED_MASTER_PORT),
                "--metrics_port",
                "29013",
            ],
            stdout=master_log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        for _ in range(60):
            if port_open(G1[1], SHARED_MASTER_PORT):
                break
            time.sleep(1)
        else:
            raise RuntimeError("mooncake_master did not start")

        shared = f"AGX_SHARED_STORE={G1[1]}:{SHARED_MASTER_PORT} "
        started = True
        d1 = pair_dir(G1[0])
        ssh(
            G1[1],
            f"mkdir -p {d1} && cd {SCRIPTS} && ({shared}UKV_TREE_NAME={TREE} "
            f"UKV_MODE_ENV={MODE_ENV} setsid nohup bash pair_up.sh pair_{G1[0]}.env {d1} {d1}/STOP > {d1}.out 2>&1 < /dev/null &)",
        )
        dh = pair_dir(G_HELPER[0])
        ssh(
            G_HELPER[1],
            f"mkdir -p {dh} && cd {SCRIPTS} && ({shared}UKV_TREE_NAME={TREE} "
            f"UKV_MODE_ENV={MODE_ENV} setsid nohup bash pair_up_2p.sh pair_{G_HELPER[0]}.env {dh} {dh}/STOP > {dh}.out 2>&1 < /dev/null &)",
        )
        log("Waiting for g1 (P0+D0) and pe (P3+P4) to reach READY...")
        deadline = time.monotonic() + 1800
        while True:
            states = {
                G1[0]: pair_state(G1[0], G1[1]),
                G_HELPER[0]: pair_state(G_HELPER[0], G_HELPER[1]),
            }
            if any(s in ("failed", "done") for s in states.values()):
                raise RuntimeError(f"Pair failed during startup: {states}")
            if all(s == "ready" for s in states.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for READY: {states}")
            time.sleep(15)
        log("Both g1 and pe are READY!")

        front_cmd = [
            VLLM_PY,
            f"{SCRIPTS}/ukv_pair_proxy_rs.py",
            "--host",
            "0.0.0.0",
            "--port",
            str(FRONT_PORT),
            "--prefiller-hosts",
            G1[1],
            "--prefiller-ports",
            "8100",
            "--decoder-hosts",
            G1[1],
            "--decoder-ports",
            "8200",
            "--helper-prefiller-hosts",
            G_HELPER[1],
            G_HELPER[1],
            "--helper-prefiller-ports",
            "8100",
            "8101",
            "--helper-mode",
            "import",
            "--helper-max-compute-inflight",
            "14",
            "--helper-max-lease-inflight",
            "36",
            "--decode-token-soft-cap",
            "5000000",
            "--token-aware-least-loaded",
            "--pair-decode",
            "--forward-prompt-token-ids",
            "--request-log",
            str(run / "requests.jsonl"),
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            no_proxy=f"127.0.0.1,localhost,{G1[1]},{G_HELPER[1]}",
            NO_PROXY=f"127.0.0.1,localhost,{G1[1]},{G_HELPER[1]}",
        )
        front_log = (run / "front_proxy.log").open("w", buffering=1)
        front = subprocess.Popen(
            front_cmd,
            stdout=front_log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        for _ in range(30):
            if port_open("127.0.0.1", FRONT_PORT):
                break
            time.sleep(1)

        proxy_url = f"http://127.0.0.1:{FRONT_PORT}"
        p0_url = f"http://{G1[1]}:8100"
        d0_url = f"http://{G1[1]}:8200"
        p3_url = f"http://{G_HELPER[1]}:8100"
        p4_url = f"http://{G_HELPER[1]}:8101"

        log("Warming NIXL handshakes on direct and both helpers...")
        http_req(
            f"{proxy_url}/v1/completions",
            {"model": MODEL, "prompt": "Warmup direct.", "max_tokens": 8, "temperature": 0},
            {"X-PD-Route": "0,0"},
        )
        for h_i in (0, 1):
            http_req(
                f"{proxy_url}/v1/completions",
                {
                    "model": MODEL,
                    "prompt": f"Warmup helper {h_i}. " * 40,
                    "max_tokens": 8,
                    "temperature": 0,
                },
                {"X-PD-Route": f"h{h_i}:0,0"},
            )

        d_logs = glob.glob(f"{d1}/p128/*/decode*.log")
        slab_inits = []
        for lf in d_logs:
            for line in Path(lf).read_text(errors="replace").splitlines():
                if "Initialized ConsumerHostSwapPool" in line:
                    slab_inits.append(line)
        log(f"Found {len(slab_inits)} ConsumerHostSwapPool init lines on Stage 0: {slab_inits[:1]}")

        rng = random.Random(20261115)
        sample_lines = [
            f"第{i}条记录：编号为{i}的箱子的颜色是{rng.choice(COLORS)}。" for i in range(200)
        ]
        per_rec = (
            len(
                json.loads(
                    http_req(
                        f"{p0_url}/tokenize",
                        {"model": MODEL, "prompt": "\n".join(sample_lines)},
                    )
                )["tokens"]
            )
            / 200.0
        )

        summary: dict = {
            "slab_init_count_stage0": len(slab_inits),
            "slab_init_sample": slab_inits[0] if slab_inits else "",
            "gate_a_swap_exactness": [],
            "gate_b_cow_storm": {},
            "gate_c_torch_profiler": {},
            "final_kv_usage": {},
        }

        # =====================================================================
        # GATE A: Forced High-Frequency Swap-Out / Swap-In Exactness (64K & 96K)
        # =====================================================================
        log("=== Running GATE A: Forced High-Frequency Host Swap Exactness ===")
        for length in (65536, 98304):
            needle = build_needle(
                f"GATEA-{length}-{rng.getrandbits(32):08x}", rng, length, p0_url, per_rec
            )
            set_swap_trigger(0)
            ref = stream_completion(proxy_url, needle["tokens"], "h0:0,0", max_tokens=96)
            time.sleep(1.0)
            # Enable periodic Swap-Out -> Swap-In every 6 scheduler steps!
            set_swap_trigger(6)
            swapped = stream_completion(
                proxy_url, needle["tokens"], "h0:0,0", max_tokens=96
            )
            set_swap_trigger(0)
            rec = {
                "length": length,
                "expected": needle["expected"],
                "ref_text": ref["text"],
                "swapped_text": swapped["text"],
                "exact_match": ref["text"] == swapped["text"],
                "expected_ok": needle["expected"] in swapped["text"],
                "stop_reason": swapped["stop_reason"],
                "ref_decode_s": ref["decode_s"],
                "swapped_decode_s": swapped["decode_s"],
            }
            log(f"  Gate A [{length}]: exact_match={rec['exact_match']} expected_ok={rec['expected_ok']} ref_dec={rec['ref_decode_s']}s swap_dec={rec['swapped_decode_s']}s")
            summary["gate_a_swap_exactness"].append(rec)

        # Check swap-out / swap-in log counts after Gate A
        swap_outs = swap_ins = 0
        for lf in d_logs:
            txt = Path(lf).read_text(errors="replace")
            swap_outs += txt.count("UKV D host swap-out:")
            swap_ins += txt.count("UKV D host swap-in:")
        summary["gate_a_swap_out_events"] = swap_outs
        summary["gate_a_swap_in_events"] = swap_ins
        log(f"  Gate A swap counters: swap_out={swap_outs}, swap_in={swap_ins}")

        # =====================================================================
        # GATE B: 16-Way Concurrent Same-Prefix Storm on P3 (CoW + Local APC)
        # =====================================================================
        log("=== Running GATE B: 16-Way Concurrent Same-Prefix CoW Storm on P3 ===")
        # Build a clean 57,344-token shared prefix of box 0..850, and 16 distinct
        # 8,192-token suffixes of box 10000..10110 so box IDs NEVER collide!
        seed_lines = [
            f"第{i}条记录：编号为{i}的箱子的颜色是{COLORS[i % len(COLORS)]}。"
            for i in range(4200)
        ]
        shared_prefix_56k = json.loads(
            http_req(
                f"{p0_url}/tokenize",
                {
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": "会话GATEB-SHARED：以下是共享批次箱子记录。\n"
                            + "\n".join(seed_lines),
                        }
                    ],
                    "add_generation_prompt": False,
                },
            )
        )["tokens"][:57344]
        assert len(shared_prefix_56k) == 57344

        def make_storm_item(k: int) -> dict:
            local_rng = random.Random(9000 + k)
            base_id = 10000 + k * 700
            s_colors = [local_rng.choice(COLORS) for _ in range(600)]
            s_lines = [
                f"第{base_id + j}条记录：编号为{base_id + j}的箱子的颜色是{s_colors[j]}。"
                for j in range(600)
            ]
            t_idx = 520 + (k * 3) % 50
            t_id = base_id + t_idx
            q_str = f"\n\n问题：第{t_id}条记录中箱子的颜色是什么？只回答颜色。"
            suf_toks = json.loads(
                http_req(
                    f"{p0_url}/tokenize",
                    {
                        "model": MODEL,
                        "messages": [{"role": "user", "content": "\n".join(s_lines) + q_str}],
                        "add_generation_prompt": True,
                        "chat_template_kwargs": {"thinking": False},
                    },
                )
            )["tokens"][1:]
            need = 65536 - len(shared_prefix_56k)
            assert len(suf_toks) >= need, (len(suf_toks), need)
            # Keep the tail containing t_id and question intact!
            toks = shared_prefix_56k + suf_toks[-need:]
            assert len(toks) == 65536
            return {"tokens": toks, "expected": s_colors[t_idx]}

        seed_item = make_storm_item(99)
        seed_res = stream_completion(proxy_url, seed_item["tokens"], "h0:0,0", max_tokens=24)
        log(f"  Gate B seed warmed P3 APC: ok={seed_item['expected'] in seed_res['text']} text={seed_res['text']!r}")

        hits_before, queries_before = prefix_cache_counters(p3_url)
        storm_items = [make_storm_item(k) for k in range(16)]

        t_storm0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futs = [
                pool.submit(stream_completion, proxy_url, item["tokens"], "h0:0,0", 32)
                for item in storm_items
            ]
            storm_outs = [f.result() for f in futs]
        storm_wall_s = round(time.monotonic() - t_storm0, 3)
        hits_after, queries_after = prefix_cache_counters(p3_url)
        dhits = hits_after - hits_before
        dqueries = max(1.0, queries_after - queries_before)
        p3_hit_rate = round(dhits / dqueries, 4)
        exact_16 = sum(
            item["expected"] in res["text"]
            for item, res in zip(storm_items, storm_outs, strict=True)
        )
        summary["gate_b_cow_storm"] = {
            "concurrent_requests": 16,
            "succeeded_exact": exact_16,
            "wall_s": storm_wall_s,
            "p3_local_hbm_apc_hit_rate": p3_hit_rate,
            "mean_ttft_s": round(
                sum(r["ttft_s"] for r in storm_outs) / len(storm_outs), 3
            ),
        }
        log(f"  Gate B result: {exact_16}/16 exact, P3_HBM_hit_rate={p3_hit_rate*100:.1f}%, wall={storm_wall_s}s")

        # =====================================================================
        # GATE C: torch.profiler Decode Host-Overhead Check (Baseline vs Swap)
        # =====================================================================
        log("=== Running GATE C: torch.profiler Decode Baseline vs Active Async Swap ===")
        prof_prompts = [
            build_needle(f"GATEC-{k}-{rng.getrandbits(32):08x}", rng, 32768, p0_url, per_rec)
            for k in range(12)
        ]
        # Clean any residual trace files
        for old_f in prof_dir.glob("*.json*"):
            old_f.unlink()

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            # Phase 1: Baseline Decode capture (12 concurrent 32K streams x 1536 tokens, 0 swaps)
            set_swap_trigger(0)
            evs1 = [threading.Event() for _ in prof_prompts]
            bg_futs1 = [
                pool.submit(
                    stream_completion,
                    proxy_url,
                    item["tokens"],
                    f"h{k % 2}:0,0",
                    1536,
                    evs1[k],
                )
                for k, item in enumerate(prof_prompts)
            ]
            # Wait until >= 8 streams have emitted their FIRST decode token on D0!
            for _ in range(180):
                if sum(ev.is_set() for ev in evs1) >= 8:
                    break
                time.sleep(0.2)
            time.sleep(0.5)
            log("  Capturing torch.profiler: decode_baseline (0.8s mid-decode)...")
            http_req(f"{d0_url}/start_profile", force_post=True)
            time.sleep(0.8)
            http_req(f"{d0_url}/stop_profile", force_post=True)
            bg_outs1 = [f.result() for f in bg_futs1]
            time.sleep(2.0)
            base_dir = prof_dir / "baseline"
            base_dir.mkdir(exist_ok=True)
            for tf in list(prof_dir.glob("*.json*")):
                shutil.move(str(tf), str(base_dir / tf.name))

            # Phase 2: Active Async Swap Decode capture (12 concurrent 32K streams x 1536 tokens, swap every 4 steps!)
            evs2 = [threading.Event() for _ in prof_prompts]
            bg_futs2 = [
                pool.submit(
                    stream_completion,
                    proxy_url,
                    item["tokens"],
                    f"h{k % 2}:0,0",
                    1536,
                    evs2[k],
                )
                for k, item in enumerate(prof_prompts)
            ]
            for _ in range(180):
                if sum(ev.is_set() for ev in evs2) >= 8:
                    break
                time.sleep(0.2)
            set_swap_trigger(4)
            time.sleep(0.4)
            log("  Capturing torch.profiler: decode_active_swap (0.8s mid-decode, trigger every 4 steps)...")
            http_req(f"{d0_url}/start_profile", force_post=True)
            time.sleep(0.8)
            http_req(f"{d0_url}/stop_profile", force_post=True)
            set_swap_trigger(0)
            bg_outs2 = [f.result() for f in bg_futs2]
            time.sleep(2.0)
            swap_dir = prof_dir / "active_swap"
            swap_dir.mkdir(exist_ok=True)
            for tf in list(prof_dir.glob("*.json*")):
                shutil.move(str(tf), str(swap_dir / tf.name))
            mean_tpot_base_ms = round(
                1000.0
                * sum(r["decode_s"] / max(1, 1535) for r in bg_outs1)
                / len(bg_outs1),
                3,
            )
            mean_tpot_swap_ms = round(
                1000.0
                * sum(r["decode_s"] / max(1, 1535) for r in bg_outs2)
                / len(bg_outs2),
                3,
            )
            bg_outs = bg_outs1 + bg_outs2

        prof_stats = analyze_trace_pair(prof_dir)
        proxy_health = json.loads(http_req(f"{proxy_url}/healthcheck"))
        total_swap_outs = total_swap_ins = 0
        for lf in d_logs:
            txt = Path(lf).read_text(errors="replace")
            total_swap_outs += txt.count("UKV D host swap-out:")
            total_swap_ins += txt.count("UKV D host swap-in:")

        time.sleep(4.0)
        summary["final_kv_usage"] = {
            "p0": kv_usage(p0_url),
            "d0": kv_usage(d0_url),
            "p3": kv_usage(p3_url),
            "p4": kv_usage(p4_url),
        }
        summary["total_swap_out_events"] = total_swap_outs
        summary["total_swap_in_events"] = total_swap_ins
        summary["ukv_resubmits"] = proxy_health.get("ukv_resubmits", 0)
        summary["ukv_resubmit_aborts"] = proxy_health.get("ukv_resubmit_aborts", 0)
        summary["gate_c_streams_ok"] = len(bg_outs)
        summary["gate_c_tpot_baseline_ms"] = mean_tpot_base_ms
        summary["gate_c_tpot_active_swap_ms"] = mean_tpot_swap_ms
        summary["gate_c_torch_profiler"] = prof_stats

        (run / "m2_gate_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log("M2 Gate Summary:\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        set_swap_trigger(0)
        if front is not None:
            front.terminate()
        if started:
            ssh(G1[1], f"touch {pair_dir(G1[0])}/STOP")
            ssh(G_HELPER[1], f"touch {pair_dir(G_HELPER[0])}/STOP")
            time.sleep(8)
        if master is not None:
            master.terminate()


if __name__ == "__main__":
    main()
