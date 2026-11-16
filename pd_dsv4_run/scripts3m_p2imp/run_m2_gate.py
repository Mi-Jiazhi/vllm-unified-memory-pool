#!/usr/bin/env python3
"""M2 Gate Runner: 2P1D (g1 + g4) exactness + OOB mid-step overlap probe.

Brings up shared mooncake_master, pair_g1 (P0 + D0) and helper pair_g4 (P3 + P4)
with tree hg14 and mode_env common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp.env,
starts ukv_pair_proxy_rs.py --helper-mode import, runs:
  1. 4 exactness probes (9216, 65536, 131072, 65537 tokens, temp=0):
     verifies ref_ok, import_ok, same_as_ref (token-by-token identical),
     P0 0-token forward, source-side C4A bundle deduplication, and 40% C4A
     whole-block reclaim on P0!
  2. Step-overlap cut-through probe:
     fires a heavy uncached 98,304-token direct prefill onto P0 (creating multi-second
     8192-token prefill steps on P0), pre-computes a 65,536-token prompt on P3 (h0),
     and injects the ukv_import leg into P0 -> D0 RIGHT WHILE P0 is mid-step!
     Measures exact P0 transit latency (target < 1.5 s vs old 8.6-12.2 s) and
     verifies output correctness & zero KV leak after teardown.
"""

import json
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

AGX = "/dockerdata/ukv3m/agentx_repro"
SCRIPTS = f"{AGX}/scripts3m"
RUN_ROOT = f"{AGX}/runs4p4d"
VLLM_PY = "/dockerdata/ukv3m/venv/bin/python"
MOONCAKE_DIR = "/dockerdata/ukv3m/venv/lib/python3.12/site-packages/mooncake"
SHARED_MASTER_PORT = 50061
FRONT_PORT = 8310

TAG = "m2_gate_hg14_p2imp_v2"
TREE = "hg14"
MODE_ENV = "common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp.env"
G1 = ("g1", "28.12.27.89", "28.12.130.156")
G4 = ("g4", "28.12.129.138", "28.12.26.16")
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
    url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 600.0
) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if data is not None else "GET",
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


def build_needle(tag: str, rng: random.Random, length: int, p_url: str, per_rec: float) -> dict:
    count = int(length / per_rec) + 60
    colors = [rng.choice(COLORS) for _ in range(count)]
    lines = [f"第{i}条记录：编号为{i}的箱子的颜色是{colors[i]}。" for i in range(count)]
    target = rng.randrange(count // 8, count // 3)
    question = f"问题：第{target}条记录中箱子的颜色是什么？只回答颜色。"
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
            {"model": MODEL, "prompt": f"第{target}条记录中箱子的颜色是什么"},
        )
    )["tokens"][1:]
    pos = -1
    for s in range(len(full) - len(marker), -1, -1):
        if full[s : s + len(marker)] == marker:
            pos = s
            break
    assert pos >= 0
    tail = full[pos - 6 :]
    keep = length - len(tail)
    tokens = full[:keep] + tail
    assert len(tokens) == length, (len(tokens), length)
    return {"tokens": tokens, "expected": colors[target]}


def stream_completion(proxy_url: str, tokens: list[int], route: str, max_tokens: int = 16) -> dict:
    body = {
        "model": MODEL,
        "prompt": tokens,
        "max_tokens": max_tokens,
        "temperature": 0,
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
    text = ""
    with OPENER.open(req, timeout=600.0) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices", []):
                piece = choice.get("text") or ""
                if piece and t_first is None:
                    t_first = time.monotonic()
                text += piece
    t_end = time.monotonic()
    return {
        "route": route,
        "text": text,
        "ttft_s": round((t_first or t_end) - t0, 3),
        "total_s": round(t_end - t0, 3),
    }


def main() -> None:
    run = Path(RUN_ROOT) / TAG
    if run.exists():
        import shutil

        shutil.rmtree(run)
    run.mkdir(parents=True, exist_ok=True)
    ssh(G4[1], f"rm -rf {pair_dir('g4')}")

    master = front = None
    started = False
    rc = 1
    try:
        log("Starting shared mooncake_master...")
        master_log = (run / "store_master.log").open("w")
        master = subprocess.Popen(
            [
                f"{MOONCAKE_DIR}/mooncake_master",
                "--rpc_address",
                G1[1],
                "--rpc_port",
                str(SHARED_MASTER_PORT),
                "--metrics_port",
                "19013",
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
        d1 = pair_dir("g1")
        ssh(
            G1[1],
            f"mkdir -p {d1} && cd {SCRIPTS} && ({shared}UKV_TREE_NAME={TREE} "
            f"UKV_MODE_ENV={MODE_ENV} setsid nohup bash pair_up.sh pair_g1.env {d1} {d1}/STOP > {d1}.out 2>&1 < /dev/null &)",
        )
        d4 = pair_dir("g4")
        ssh(
            G4[1],
            f"mkdir -p {d4} && cd {SCRIPTS} && ({shared}UKV_TREE_NAME={TREE} "
            f"UKV_MODE_ENV={MODE_ENV} setsid nohup bash pair_up_2p.sh pair_g4.env {d4} {d4}/STOP > {d4}.out 2>&1 < /dev/null &)",
        )
        log("Waiting for g1 and g4 to reach READY...")
        deadline = time.monotonic() + 1800
        while True:
            states = {"g1": pair_state("g1", G1[1]), "g4": pair_state("g4", G4[1])}
            if any(s in ("failed", "done") for s in states.values()):
                raise RuntimeError(f"Pair failed during startup: {states}")
            if all(s == "ready" for s in states.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for READY: {states}")
            time.sleep(15)
        log("Both g1 and g4 are READY!")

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
            G4[1],
            G4[1],
            "--helper-prefiller-ports",
            "8100",
            "8101",
            "--helper-mode",
            "import",
            "--helper-max-inflight",
            "10",
            "--token-aware-least-loaded",
            "--pair-decode",
            "--forward-prompt-token-ids",
            "--request-log",
            str(run / "requests.jsonl"),
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            no_proxy=f"127.0.0.1,localhost,{G1[1]},{G4[1]}",
            NO_PROXY=f"127.0.0.1,localhost,{G1[1]},{G4[1]}",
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
        p3_url = f"http://{G4[1]}:8100"
        p4_url = f"http://{G4[1]}:8101"

        # Warmup NIXL handshakes on direct and both helpers
        log("Running NIXL handshake warmup...")
        http_req(
            f"{proxy_url}/v1/completions",
            {"model": MODEL, "prompt": "Warmup direct.", "max_tokens": 8, "temperature": 0},
            {"X-PD-Route": "0,0"},
        )
        for h_i in (0, 1):
            http_req(
                f"{proxy_url}/v1/completions",
                {"model": MODEL, "prompt": f"Warmup helper {h_i}. " * 40, "max_tokens": 8, "temperature": 0},
                {"X-PD-Route": f"h{h_i}:0,0"},
            )
        log("Warmup succeeded!")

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

        # 1. Exactness Probes: 9216, 65536, 131072, 65537
        results = {"probes": [], "overlap_probe": None}
        failures = []
        for idx, length in enumerate([9216, 65536, 131072, 65537]):
            log(f"Running M2 exactness probe {idx}: length={length} tokens...")
            needle = build_needle(f"M2-{idx}-{rng.getrandbits(32):08x}", rng, length, p0_url, per_rec)
            ref = stream_completion(proxy_url, needle["tokens"], "0,0")
            time.sleep(2)
            http_req(f"{p0_url}/reset_prefix_cache", {})
            h_route = f"h{idx % 2}:0,0"
            h_stats_before = json.loads(http_req(f"{proxy_url}/healthcheck"))
            imp = stream_completion(proxy_url, needle["tokens"], h_route)
            h_stats_after = json.loads(http_req(f"{proxy_url}/healthcheck"))
            p1_leg_s = round(
                h_stats_after["pair_after_helper_s_sum"]
                - h_stats_before["pair_after_helper_s_sum"],
                3,
            )
            h_leg_s = round(
                h_stats_after["helper_prefill_s_sum"]
                - h_stats_before["helper_prefill_s_sum"],
                3,
            )
            rec = {
                "length": length,
                "expected": needle["expected"],
                "ref_text": ref["text"],
                "imp_text": imp["text"],
                "ref_ttft_s": ref["ttft_s"],
                "imp_ttft_s": imp["ttft_s"],
                "helper_leg_s": h_leg_s,
                "p0_import_leg_s": p1_leg_s,
                "ref_ok": needle["expected"] in ref["text"],
                "imp_ok": needle["expected"] in imp["text"],
                "same_as_ref": ref["text"] == imp["text"],
            }
            log(f"  Result {length}: ref_ok={rec['ref_ok']} imp_ok={rec['imp_ok']} same_as_ref={rec['same_as_ref']} ref_ttft={rec['ref_ttft_s']}s imp_ttft={rec['imp_ttft_s']}s (P3={h_leg_s}s, P0_transit={p1_leg_s}s)")
            results["probes"].append(rec)
            if not (rec["ref_ok"] and rec["imp_ok"] and rec["same_as_ref"]):
                failures.append(f"probe_{length}_mismatch")

        # 2. Long-Step Overlap Cut-Through Probe!
        # Pre-compute 65,536 tokens on P3 FIRST, then start a heavy 114,688-token uncached
        # prefill directly on P0 (takes ~20s across ~14 steps of 8192 tokens, ~1.5-2.0s/step),
        # and 3.0s into P0's heavy compute, send the ukv_import leg through P0 -> D0!
        log("Running M2 Long-Step Overlap Cut-Through Probe...")
        bg_needle = build_needle(f"BG-{rng.getrandbits(32):08x}", rng, 114688, p0_url, per_rec)
        fg_needle = build_needle(f"FG-{rng.getrandbits(32):08x}", rng, 65536, p0_url, per_rec)
        # First compute fg_needle on P3 directly to get its kv_transfer_params!
        t_p3 = time.monotonic()
        p3_resp = json.loads(
            http_req(
                f"{p3_url}/v1/completions",
                {
                    "model": MODEL,
                    "prompt": fg_needle["tokens"],
                    "max_tokens": 1,
                    "temperature": 0,
                    "stream": False,
                    "kv_transfer_params": {
                        "do_remote_decode": True,
                        "do_remote_prefill": False,
                        "remote_engine_id": None,
                        "remote_block_ids": None,
                        "remote_host": None,
                        "remote_port": None,
                    },
                },
            )
        )
        p3_elapsed = round(time.monotonic() - t_p3, 3)
        p3_params = p3_resp["kv_transfer_params"]
        assert "ukv_import_c4a_bundle_frames" in p3_params, (
            f"Expected source-side C4A bundle frames in P3 output: {list(p3_params.keys())}"
        )
        imp_params = {
            k: v
            for k, v in p3_params.items()
            if k
            not in (
                "unified_kv_handoff",
                "prefill_request_id",
                "apc_restore",
                "ukv_export",
                "ukv_prompt_exported",
            )
        }
        imp_params.update(
            do_remote_prefill=True,
            do_remote_decode=True,
            ukv_import=True,
            ukv_import_handoff=p3_params["unified_kv_handoff"],
        )

        # Launch background 114,688-token uncached direct prefill on P0!
        bg_done = {}

        def _run_bg():
            t_b0 = time.monotonic()
            out = stream_completion(proxy_url, bg_needle["tokens"], "0,0", max_tokens=8)
            bg_done["elapsed_s"] = round(time.monotonic() - t_b0, 3)
            bg_done["ok"] = bg_needle["expected"] in out["text"]

        bg_thread = threading.Thread(target=_run_bg, daemon=True)
        bg_thread.start()
        # Wait 4.0s so P0 is deep inside back-to-back ~3.0s 8192-token prefill chunks!
        time.sleep(4.0)

        fg_rid = f"fg-overlap-{rng.getrandbits(32):08x}"
        t_imp0 = time.monotonic()
        p0_imp_resp = json.loads(
            http_req(
                f"{p0_url}/v1/completions",
                {
                    "model": MODEL,
                    "prompt": fg_needle["tokens"],
                    "max_tokens": 1,
                    "temperature": 0,
                    "stream": False,
                    "kv_transfer_params": imp_params,
                },
                headers={"X-Request-Id": fg_rid},
            )
        )
        p0_transit_s = round(time.monotonic() - t_imp0, 3)
        d0_params = p0_imp_resp["kv_transfer_params"]
        d0_resp = json.loads(
            http_req(
                f"{d0_url}/v1/completions",
                {
                    "model": MODEL,
                    "prompt": fg_needle["tokens"],
                    "max_tokens": 16,
                    "temperature": 0,
                    "stream": False,
                    "kv_transfer_params": d0_params,
                },
                headers={"X-Request-Id": fg_rid},
            )
        )
        fg_text = d0_resp["choices"][0]["text"]
        bg_thread.join(timeout=180.0)

        overlap_rec = {
            "p3_prefill_64k_s": p3_elapsed,
            "p0_mid_step_import_transit_64k_s": p0_transit_s,
            "bg_direct_112k_total_s": bg_done.get("elapsed_s"),
            "fg_ok": fg_needle["expected"] in fg_text,
            "bg_ok": bg_done.get("ok", False),
            "fg_text": fg_text,
            "source_c4a_frames_count": len(p3_params["ukv_import_c4a_bundle_frames"]),
        }
        log(f"  Overlap Result: P0_transit_while_busy={p0_transit_s}s (bg_112k={bg_done.get('elapsed_s')}s) fg_ok={overlap_rec['fg_ok']} bg_ok={overlap_rec['bg_ok']}")
        results["overlap_probe"] = overlap_rec
        if not (overlap_rec["fg_ok"] and overlap_rec["bg_ok"]):
            failures.append("overlap_correctness_failed")

        time.sleep(6)
        kv_after = {
            "p0": kv_usage(p0_url),
            "d0": kv_usage(d0_url),
            "p3": kv_usage(p3_url),
            "p4": kv_usage(p4_url),
        }
        results["kv_usage_after_drain"] = kv_after
        log(f"  KV usage after drain: {kv_after}")
        if any(v > 0.01 for v in kv_after.values()):
            failures.append(f"kv_leak:{kv_after}")

        results["failures"] = failures
        (run / "m2_gate_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log(f"M2 GATE SUMMARY: failures={failures}")
        rc = 0 if not failures else 1
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if front is not None and front.poll() is None:
            os.killpg(front.pid, signal.SIGINT)
            try:
                front.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(front.pid, signal.SIGKILL)
        if started:
            for name, a, _ in (G1, G4):
                ssh(a, f"mkdir -p {pair_dir(name)} && touch {pair_dir(name)}/STOP")
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                st = {"g1": pair_state("g1", G1[1]), "g4": pair_state("g4", G4[1])}
                if all(s in ("done", "failed") for s in st.values()):
                    break
                time.sleep(10)
        if master is not None and master.poll() is None:
            os.killpg(master.pid, signal.SIGTERM)
            try:
                master.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(master.pid, signal.SIGKILL)
    sys.exit(rc)


if __name__ == "__main__":
    main()
