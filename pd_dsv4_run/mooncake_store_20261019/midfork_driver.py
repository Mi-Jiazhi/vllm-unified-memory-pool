"""A follow-up that forks in the middle of an exported prompt.

Per document: send A (about UKV_MF_LENGTH tokens) and wait until its
checkpoint step writes, its export and its restore settled; optionally load
the producer with UKV_MF_FILL concurrent distinct prompts so its pool
recycles the blocks A freed; clear the producer's local prefix cache; then
send B: A's first ~UKV_MF_FORK document tokens and a different question,
then B again under another cache salt (computed from scratch) to compare
their outputs.
B can only reuse the store, at the last checkpoint below the fork. Only a
step write stores that checkpoint (a handoff export keeps the trailing
UKV_STORE_EXPORT_TAIL_SEGMENTS checkpoints, far above it): expected hit
>= floor(shared / interval) * interval with the step write on.

Env:
    UKV_MF_OUT: output JSONL.
    UKV_MF_LENGTH: A's document tokens.
    UKV_MF_FORK: document tokens B shares with A.
    UKV_MF_DOCS: how many documents (one A/B pair each).
    UKV_MF_FILL: "count:tokens[:max_tokens]" concurrent filler prompts
        between A and B (empty: none; max_tokens defaults to 8). Longer
        decodes keep the fillers' pages in the producer's pool longer.
    UKV_MF_MAX_TOKENS: decode tokens per request (ignore_eos).
    UKV_MF_WAIT_S: max wait for A's writes and restore.
    UKV_MF_INTERVAL: checkpoint interval.
"""

import contextlib
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
OUT = os.environ["UKV_MF_OUT"]
LENGTH = int(os.environ.get("UKV_MF_LENGTH", "44000"))
FORK = int(os.environ.get("UKV_MF_FORK", "21000"))
DOCS = int(os.environ.get("UKV_MF_DOCS", "2"))
FILL = os.environ.get("UKV_MF_FILL", "")
MAX_TOKENS = int(os.environ.get("UKV_MF_MAX_TOKENS", "64"))
WAIT_S = float(os.environ.get("UKV_MF_WAIT_S", "180"))
INTERVAL = int(os.environ.get("UKV_MF_INTERVAL", "4096"))
NO_PROXY = {"http": None, "https": None}
# Template and question tokens around B's shared document.
QUESTION_SLACK = 64


def documents(count: int, tokens: int, skip: int = 0) -> list[tuple[str, float]]:
    """``count`` LongBench-v2 contexts cut to about ``tokens`` tokens, after
    the first ``skip`` long enough ones, with their characters per token."""
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json").read_text()
    )
    ids = [i for n, i in sorted((n, i) for i, n in counts.items()) if n >= tokens]
    if len(ids) < skip + count:
        raise SystemExit(f"only {len(ids)} contexts >= {tokens} tokens")
    out = []
    for sample_id in ids[skip : skip + count]:
        context = by_id[sample_id]["context"]
        chars_per_token = len(context) / counts[sample_id]
        out.append((context[: int(tokens * chars_per_token)], chars_per_token))
    return out


def prompt(doc: str, question: str) -> str:
    return f"<text>\n{doc}\n</text>\n\n{question}"


def log_counts() -> dict[str, int]:
    text = PREFILL_LOG.read_text(errors="replace")
    return {
        "export_queued": text.count("Mooncake export queued"),
        "export_done": text.count("Mooncake export done"),
        "committed": text.count("status=committed"),
        "ckpt_queued": text.count("attempt=1 phase=step"),
        "ckpt_settled": text.count("Mooncake checkpoint done")
        + text.count("Mooncake checkpoint gave up")
        + text.count("Mooncake checkpoint expired"),
        "ckpt_gave_up": text.count("Mooncake checkpoint gave up"),
        "ckpt_skipped": text.count("Mooncake checkpoint skipped"),
    }


def send(text: str, max_tokens: int = MAX_TOKENS, salt: str | None = None) -> dict:
    before = samples.counters(PREFILL)
    started = time.time()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 0,
        "ignore_eos": True,
        "logprobs": True,
        "top_logprobs": 5,
        "return_tokens_as_token_ids": True,
    }
    if salt is not None:
        # A different salt keys every block differently: no local or store hit.
        payload["cache_salt"] = salt
    response = requests.post(
        f"{PROXY}/v1/chat/completions",
        json=payload,
        timeout=1800,
        proxies=NO_PROXY,
    )
    response.raise_for_status()
    body = response.json()
    elapsed = time.time() - started
    after = samples.counters(PREFILL)
    content = body["choices"][0]["logprobs"]["content"]
    return {
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "local": int(after["local"] - before["local"]),
        "external": int(after["external"] - before["external"]),
        "seconds": round(elapsed, 3),
        "token_ids": [samples.token_id(item["token"]) for item in content],
        "top5": [
            [[samples.token_id(t["token"]), t["logprob"]] for t in item["top_logprobs"]]
            for item in content
        ],
    }


def compare(a: dict, b: dict) -> dict:
    """First differing greedy token and the top-5 total variation before it."""
    first = next(
        (i for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"])) if x != y),
        -1,
    )
    end = len(a["token_ids"]) if first < 0 else first + 1
    distances = []
    for top_a, top_b in zip(a["top5"][:end], b["top5"][:end]):
        pa = {token: math.exp(lp) for token, lp in top_a}
        pb = {token: math.exp(lp) for token, lp in top_b}
        distances.append(
            0.5 * sum(abs(pa.get(t, 0.0) - pb.get(t, 0.0)) for t in pa.keys() | pb)
        )
    return {
        "first_diff": first,
        "tv_token0": round(distances[0], 4) if distances else None,
        "tv_mean": round(sum(distances) / len(distances), 4) if distances else None,
    }


def brief(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("token_ids", "top5")}


def wait_settled(before: dict[str, int]) -> float:
    """Until the request's checkpoint writes and export are done and its
    restore committed."""
    started = time.time()
    while time.time() - started < WAIT_S:
        now = log_counts()
        if (
            now["export_queued"] > before["export_queued"]
            and now["export_done"] == now["export_queued"]
            and now["committed"] > before["committed"]
            and now["ckpt_settled"] == now["ckpt_queued"]
        ):
            break
        time.sleep(0.5)
    return round(time.time() - started, 1)


def kv_usage() -> float:
    text = requests.get(f"{PREFILL}/metrics", proxies=NO_PROXY, timeout=30).text
    for line in text.splitlines():
        if line.startswith("vllm:kv_cache_usage_perc"):
            return float(line.rsplit(" ", 1)[1])
    return float("nan")


def fill(fillers: list[tuple[str, float]]) -> dict:
    """Run the fillers concurrently; the peak producer KV usage meanwhile."""
    if not fillers:
        return {}
    peak = [0.0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            with contextlib.suppress(requests.RequestException):
                peak[0] = max(peak[0], kv_usage())
            time.sleep(0.5)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    started = time.time()
    with ThreadPoolExecutor(len(fillers)) as pool:
        results = list(
            pool.map(
                lambda doc: send(
                    prompt(doc[0], "Summarize the text."), fill_max_tokens
                ),
                fillers,
            )
        )
    stop.set()
    sampler.join()
    return {
        "fillers": len(results),
        "fill_seconds": round(time.time() - started, 1),
        "p_kv_usage_peak": round(peak[0], 4),
    }


def reset_local_cache() -> bool:
    for _ in range(20):
        response = requests.post(
            f"{PREFILL}/reset_prefix_cache", timeout=60, proxies=NO_PROXY
        )
        if response.status_code == 200 and "false" not in response.text.lower():
            return True
        time.sleep(1.0)
    return False


fill_spec = [int(v) for v in FILL.split(":")] if FILL else [0, 0]
fill_count, fill_tokens = fill_spec[:2]
fill_max_tokens = fill_spec[2] if len(fill_spec) > 2 else 8
with open(OUT, "w", encoding="utf-8") as fh:
    for index, (doc, chars_per_token) in enumerate(documents(DOCS, LENGTH)):
        before = log_counts()
        first = send(prompt(doc, "Summarize the text."))
        waited = wait_settled(before)
        after_a = log_counts()
        fillers = (
            documents(fill_count, fill_tokens, skip=DOCS + index * fill_count)
            if fill_count
            else []
        )
        filled = fill(fillers)
        if fillers:
            # The fillers' own exports must not hold their blocks during B.
            time.sleep(10)
        reset = reset_local_cache()
        forked = doc[: int(FORK * chars_per_token)]
        before_b = log_counts()
        question = "Which person is mentioned most often?"
        second = send(prompt(forked, question))
        wait_settled(before_b)
        # The same B computed from scratch: the control for the store's bytes.
        before_miss = log_counts()
        miss = send(prompt(forked, question), salt=f"midfork-miss-{index}")
        wait_settled(before_miss)
        expected = (second["prompt_tokens"] - QUESTION_SLACK) // INTERVAL * INTERVAL
        row = {
            "doc": index,
            "a": brief(first),
            "b": brief(second),
            "b_miss": brief(miss),
            "b_vs_miss": compare(second, miss),
            "settle_wait_s": waited,
            "a_checkpoints_queued": after_a["ckpt_queued"] - before["ckpt_queued"],
            "a_checkpoints_settled": after_a["ckpt_settled"] - before["ckpt_settled"],
            "checkpoints_gave_up": after_a["ckpt_gave_up"],
            "checkpoints_skipped": after_a["ckpt_skipped"],
            **filled,
            "reset": reset,
            "expected_min_store_hit": expected,
            "pass": second["local"] == 0
            and second["external"] >= expected
            and miss["local"] == miss["external"] == 0,
        }
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print("UKV_MF", json.dumps(row), flush=True)
