#!/usr/bin/env python3
"""Correctness smoke for the P2 -> P1 import path (run as a run_case_p2i.py hook).

pd_dsv4_run/PLAN_p2_import_handoff.md S4 / S6. Every probe uses a fresh prompt
(a list of records, one asked for), sent as token ids so its length is exact:

  ref     X-PD-Route: direct -> P1 computes the prompt, D decodes.
  (reset P1's GPU prefix cache)
  import  X-PD-Route: import -> P2 computes, P1 pulls every block over NIXL,
          recomputes the last token and hands off, D decodes.

A probe passes when both answers are right, the two greedy outputs are equal
and P1 counted the imported prompt as connector hits. Afterwards P2's KV usage
must fall back (its blocks are released once P1 has read them).

SMOKE_MODE=concurrent instead runs SMOKE_WORKERS clients for SMOKE_SECONDS,
each request a fresh prompt of a random length, imported with probability
SMOKE_IMPORT_SHARE; every request must answer correctly.

Env (run_case_p2i.py): PROXY_URL, P_URL, P2_URL, CASE_DIR. Optional:
SMOKE_LENGTHS (9216,65536,131072,65537: the last leaves one token past a
256-token block), SMOKE_MODE (probe | concurrent), SMOKE_WORKERS (16),
SMOKE_SECONDS (180), SMOKE_IMPORT_SHARE (0.5), SMOKE_SEED (1106).
Writes CASE_DIR/smoke_p2i.jsonl and CASE_DIR/smoke_p2i.json; exits 1 on failure.
"""

import json
import os
import random
import sys
import threading
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY = os.environ["PROXY_URL"]
P_URL = os.environ["P_URL"]
P2_URL = os.environ["P2_URL"]
CASE_DIR = os.environ.get("CASE_DIR", ".")
MODEL = "dsv4-flash"
COLORS = ["红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "黑色", "白色", "灰色"]
LENGTHS = [int(v) for v in os.environ.get("SMOKE_LENGTHS", "9216,65536,131072,65537").split(",")]
MODE = os.environ.get("SMOKE_MODE", "probe")
WORKERS = int(os.environ.get("SMOKE_WORKERS", "16"))
SECONDS = float(os.environ.get("SMOKE_SECONDS", "180"))
IMPORT_SHARE = float(os.environ.get("SMOKE_IMPORT_SHARE", "0.5"))
SEED = int(os.environ.get("SMOKE_SEED", "1106"))
_lock = threading.Lock()


def _request(url: str, body: dict | None = None, headers: dict | None = None,
             timeout: float = 1800.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if data is not None else "GET")
    with OPENER.open(request, timeout=timeout) as response:
        return response.read().decode()


def _metrics(url: str, names: tuple) -> dict:
    out: dict = {}
    for line in _request(f"{url}/metrics").splitlines():
        if line.startswith(names):
            name = line.split("{")[0].split(" ")[0]
            out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


P1_COUNTERS = ("vllm:external_prefix_cache_hits_total", "vllm:prefix_cache_hits_total",
               "vllm:prompt_tokens_total")


def _delta(before: dict, after: dict) -> dict:
    return {k.replace("vllm:", ""): after.get(k, 0.0) - before.get(k, 0.0) for k in after}


def _emit(record: dict) -> None:
    with _lock, open(os.path.join(CASE_DIR, "smoke_p2i.jsonl"), "a", encoding="utf-8") as sink:
        sink.write(json.dumps(record, ensure_ascii=False) + "\n")


def _tokenize_chat(content: str) -> list:
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}],
            "add_generation_prompt": True, "chat_template_kwargs": {"thinking": False}}
    return json.loads(_request(f"{P_URL}/tokenize", body))["tokens"]


def _tokenize_text(text: str) -> list:
    return json.loads(_request(f"{P_URL}/tokenize", {"model": MODEL, "prompt": text}))["tokens"]


def _tokens_per_record() -> float:
    rng = random.Random(0)
    lines = [f"第{i}条记录：编号为{i}的箱子的颜色是{rng.choice(COLORS)}。" for i in range(200)]
    return len(_tokenize_text("\n".join(lines))) / 200


def _find_last(tokens: list, needle: list) -> int:
    for start in range(len(tokens) - len(needle), -1, -1):
        if tokens[start:start + len(needle)] == needle:
            return start
    raise RuntimeError("question not found in the tokenized prompt")


def _build(tag: str, rng: random.Random, length: int, per_record: float) -> dict:
    """Chat token ids of exactly `length` tokens.

    The record list is cut in the middle of its tail; the asked record lies in
    the first third, and the question plus the chat suffix stay last.
    """
    count = int(length / per_record) + 50
    colors = [rng.choice(COLORS) for _ in range(count)]
    lines = [f"第{i}条记录：编号为{i}的箱子的颜色是{colors[i]}。" for i in range(count)]
    target = rng.randrange(count // 8, count // 3)
    question = f"问题：第{target}条记录中箱子的颜色是什么？只回答颜色。"
    full = _tokenize_chat(f"会话{tag}：以下是一批箱子的颜色记录。\n"
                          + "\n".join(lines) + "\n\n" + question)
    marker = _tokenize_text(f"第{target}条记录中箱子的颜色是什么")[1:]
    tail = full[_find_last(full, marker) - 6:]
    keep = length - len(tail)
    if keep < int(count / 3 * per_record) + 64 or keep > len(full) - len(tail):
        raise RuntimeError(f"cannot build {length} tokens from {len(full)}")
    tokens = full[:keep] + tail
    assert len(tokens) == length, (len(tokens), length)
    return {"tokens": tokens, "expected": colors[target]}


def _stream(tokens: list, route: str, max_tokens: int = 16) -> dict:
    body = {"model": MODEL, "prompt": tokens, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(
        f"{PROXY}/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-PD-Route": route}, method="POST")
    t_send, t_first, text = time.time(), None, ""
    with OPENER.open(request, timeout=1800.0) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices", []):
                piece = choice.get("text") or ""
                if piece and t_first is None:
                    t_first = time.time()
                text += piece
    return {"route": route, "text": text, "ttft": round(t_first - t_send, 3) if t_first else None,
            "seconds": round(time.time() - t_send, 3)}


def _p2_usage() -> float:
    return _metrics(P2_URL, ("vllm:kv_cache_usage_perc",)).get("vllm:kv_cache_usage_perc", -1.0)


def run_probes() -> list:
    rng = random.Random(SEED)
    per_record = _tokens_per_record()
    failures = []
    for index, length in enumerate(LENGTHS):
        probe = _build(f"P{index}-{rng.getrandbits(40):010x}", rng, length, per_record)
        before = _metrics(P_URL, P1_COUNTERS)
        ref = _stream(probe["tokens"], "direct")
        ref["P1_delta"] = _delta(before, _metrics(P_URL, P1_COUNTERS))
        time.sleep(3)
        _request(f"{P_URL}/reset_prefix_cache", {})
        time.sleep(2)
        before = _metrics(P_URL, P1_COUNTERS)
        imp = _stream(probe["tokens"], "import")
        imp["P1_delta"] = _delta(before, _metrics(P_URL, P1_COUNTERS))
        record = {
            "probe": index, "length": length, "expected": probe["expected"],
            "ref": ref, "import": imp,
            "ref_ok": probe["expected"] in ref["text"],
            "import_ok": probe["expected"] in imp["text"],
            "same_as_ref": ref["text"] == imp["text"],
            "imported_tokens": imp["P1_delta"].get("external_prefix_cache_hits_total", 0.0),
        }
        record["imported"] = record["imported_tokens"] >= length - 1
        _emit(record)
        for key in ("ref_ok", "import_ok", "same_as_ref", "imported"):
            if not record[key]:
                failures.append(f"probe{index}_{length}_{key}")
    return failures


def run_concurrent() -> list:
    per_record = _tokens_per_record()
    deadline = time.time() + SECONDS
    counts = {"ok": 0, "wrong": 0, "error": 0, "imported": 0}

    def worker(seed: int) -> None:
        rng = random.Random(seed)
        while time.time() < deadline:
            length = rng.randrange(4096, 65536)
            route = "import" if rng.random() < IMPORT_SHARE else "direct"
            probe = _build(f"C{seed}-{rng.getrandbits(40):010x}", rng, length, per_record)
            try:
                result = _stream(probe["tokens"], route)
                key = "ok" if probe["expected"] in result["text"] else "wrong"
            except Exception as exc:  # noqa: BLE001
                result, key = {"route": route, "error": repr(exc)}, "error"
            with _lock:
                counts[key] += 1
                counts["imported"] += route == "import"
            _emit({"worker": seed, "length": length, "expected": probe["expected"],
                   "outcome": key, **result})

    threads = [threading.Thread(target=worker, args=(SEED + i,)) for i in range(WORKERS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    _emit({"summary": counts})
    return [f"{k}={counts[k]}" for k in ("wrong", "error") if counts[k]]


def main() -> None:
    usage_before = _p2_usage()
    failures = run_probes() if MODE == "probe" else run_concurrent()
    time.sleep(10)
    usage_after = _p2_usage()
    if usage_after > max(0.02, usage_before + 0.01):
        failures.append(f"p2_not_released({usage_before:.3f}->{usage_after:.3f})")
    result = {"mode": MODE, "failures": failures,
              "p2_kv_usage": {"before": usage_before, "after": usage_after}}
    with open(os.path.join(CASE_DIR, "smoke_p2i.json"), "w", encoding="utf-8") as sink:
        json.dump(result, sink, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
