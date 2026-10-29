"""A follow-up that forks just before the end of an exported prompt.

Per document: send A (about UKV_TF_LENGTH tokens), wait until its export is
done and its restore committed, clear the producer's local prefix cache, then
send B: A's document without its last ~UKV_TF_CUT tokens and a different
question. B can only reuse the store, at the last checkpoint tail below the
fork: expected hit >= floor((prompt(A) - UKV_TF_CUT) / interval) * interval
(interval = 4096, the export's retention interval).

Env:
    UKV_TF_OUT: output JSONL.
    UKV_TF_LENGTH: A's document tokens.
    UKV_TF_CUT: tokens cut from the end of A's document for B.
    UKV_TF_DOCS: how many documents (one A/B pair each).
    UKV_TF_MAX_TOKENS: decode tokens per request (ignore_eos).
    UKV_TF_WAIT_S: max wait for A's export and restore.
    UKV_TF_INTERVAL: retention interval of the exported checkpoint tails.
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, "/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_pd_ttft_tpot as bench  # noqa: E402
import store_driver as samples  # noqa: E402

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
PREFILL = os.environ["UNIFIED_KV_PD_PREFILL_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
PREFILL_LOG = Path(os.environ["UNIFIED_KV_PD_PREFILL_LOG"])
OUT = os.environ["UKV_TF_OUT"]
LENGTH = int(os.environ.get("UKV_TF_LENGTH", "20000"))
CUT = int(os.environ.get("UKV_TF_CUT", "200"))
DOCS = int(os.environ.get("UKV_TF_DOCS", "2"))
MAX_TOKENS = int(os.environ.get("UKV_TF_MAX_TOKENS", "64"))
WAIT_S = float(os.environ.get("UKV_TF_WAIT_S", "120"))
INTERVAL = int(os.environ.get("UKV_TF_INTERVAL", "4096"))
NO_PROXY = {"http": None, "https": None}


def documents(count: int) -> list[tuple[str, float]]:
    """``count`` LongBench-v2 contexts cut to about LENGTH tokens, with their
    characters per token."""
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json").read_text()
    )
    ids = [i for n, i in sorted((n, i) for i, n in counts.items()) if n >= LENGTH]
    if len(ids) < count:
        raise SystemExit(f"only {len(ids)} contexts >= {LENGTH} tokens")
    out = []
    for sample_id in ids[:count]:
        context = by_id[sample_id]["context"]
        chars_per_token = len(context) / counts[sample_id]
        out.append((context[: int(LENGTH * chars_per_token)], chars_per_token))
    return out


def prompt(doc: str, question: str) -> str:
    return f"<text>\n{doc}\n</text>\n\n{question}"


def log_counts() -> tuple[int, int, int]:
    text = PREFILL_LOG.read_text(errors="replace")
    return (
        text.count("Mooncake export queued"),
        text.count("Mooncake export done"),
        text.count("status=committed"),
    )


def send(text: str) -> dict:
    before = samples.counters(PREFILL)
    started = time.time()
    response = requests.post(
        f"{PROXY}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        timeout=1800,
        proxies=NO_PROXY,
    )
    response.raise_for_status()
    body = response.json()
    elapsed = time.time() - started
    after = samples.counters(PREFILL)
    return {
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "local": int(after["local"] - before["local"]),
        "external": int(after["external"] - before["external"]),
        "seconds": round(elapsed, 3),
    }


def wait_settled(before: tuple[int, int, int]) -> float:
    """Until A's export is done and its restore committed."""
    started = time.time()
    while time.time() - started < WAIT_S:
        queued, done, committed = log_counts()
        if queued > before[0] and done == queued and committed > before[2]:
            break
        time.sleep(0.5)
    return round(time.time() - started, 1)


def reset_local_cache() -> bool:
    for _ in range(20):
        response = requests.post(
            f"{PREFILL}/reset_prefix_cache", timeout=60, proxies=NO_PROXY
        )
        if response.status_code == 200 and "false" not in response.text.lower():
            return True
        time.sleep(1.0)
    return False


with open(OUT, "w", encoding="utf-8") as fh:
    for index, (doc, chars_per_token) in enumerate(documents(DOCS)):
        before = log_counts()
        first = send(prompt(doc, "Summarize the text."))
        waited = wait_settled(before)
        reset = reset_local_cache()
        forked = doc[: len(doc) - int(CUT * chars_per_token)]
        before_b = log_counts()
        second = send(prompt(forked, "Which person is mentioned most often?"))
        # B's own restore and export must not pass for the next A's.
        wait_settled(before_b)
        expected = (first["prompt_tokens"] - CUT) // INTERVAL * INTERVAL
        row = {
            "doc": index,
            "a": first,
            "b": second,
            "export_wait_s": waited,
            "reset": reset,
            "expected_min_store_hit": expected,
            "pass": second["local"] == 0 and second["external"] >= expected,
        }
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print("UKV_TF", json.dumps(row), flush=True)
