"""P/D export check: prompts finalize into the Mooncake store, then hit it.

Phases (UKV_EXPORT_PHASES, in order):
    miss   send each prompt once; wait until the producer logs its export
           ("Mooncake export done"/"skipped") or the wait times out.
    reset  clear the producer's local prefix cache (the store stays).
    store  resend each prompt: its prefix must come from the store.
    local  resend again: served by the producer's own cache (A/A reference).

Every send records the producer's local and external (connector) hit deltas,
greedy tokens and top-5 logprobs.

Env:
    UNIFIED_KV_PD_PROXY_URL / UNIFIED_KV_PD_PREFILL_URL / UNIFIED_KV_PD_MODEL
    UNIFIED_KV_PD_PREFILL_LOG: producer log, polled for export outcomes.
    UKV_EXPORT_OUT: output JSONL.
    UKV_EXPORT_LENGTHS: prompt token targets (LongBench-v2 samples).
    UKV_EXPORT_MAX_TOKENS: generation cap (natural stop).
    UKV_EXPORT_IGNORE_EOS: 1 = always generate UKV_EXPORT_MAX_TOKENS tokens
        (for models without meaningful output, e.g. a truncated checkpoint).
    UKV_EXPORT_SETTLE_S: wait after each request.
    UKV_EXPORT_WAIT_S: max wait for one export outcome.
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store_driver as samples  # noqa: E402  (sample picking only)

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
PREFILL = os.environ["UNIFIED_KV_PD_PREFILL_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
PREFILL_LOG = Path(os.environ["UNIFIED_KV_PD_PREFILL_LOG"])
OUT = os.environ.get("UKV_EXPORT_OUT", "")
PHASES = os.environ.get("UKV_EXPORT_PHASES", "miss reset store local").split()
MAX_TOKENS = int(os.environ.get("UKV_EXPORT_MAX_TOKENS", "128"))
IGNORE_EOS = os.environ.get("UKV_EXPORT_IGNORE_EOS", "0") == "1"
SETTLE_S = float(os.environ.get("UKV_EXPORT_SETTLE_S", "3"))
WAIT_S = float(os.environ.get("UKV_EXPORT_WAIT_S", "60"))
NO_PROXY = {"http": None, "https": None}


def export_state() -> tuple[int, int, int]:
    """(queued, done, skipped) export counts in the producer log."""
    text = PREFILL_LOG.read_text(errors="replace")
    return (
        text.count("Mooncake export queued"),
        text.count("Mooncake export done"),
        text.count("Mooncake export skipped"),
    )


def wait_exports(before: tuple[int, int, int] | None) -> float:
    """Wait until a new export outcome (if ``before``) and none in flight."""
    started = time.time()
    while time.time() - started < WAIT_S:
        queued, done, skipped = export_state()
        if done == queued and (
            before is None or queued + skipped > before[0] + before[2]
        ):
            break
        time.sleep(0.5)
    return round(time.time() - started, 1)


def send(prompt: str) -> dict:
    before = samples.counters(PREFILL)
    started = time.time()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 0,
        "logprobs": True,
        "top_logprobs": 5,
        "return_tokens_as_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if IGNORE_EOS:
        payload["ignore_eos"] = True
    content, text, usage, finish, ttft = [], [], {}, None, None
    with requests.post(
        f"{PROXY}/v1/chat/completions",
        json=payload,
        timeout=1800,
        proxies=NO_PROXY,
        stream=True,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", ()):
                tokens = (choice.get("logprobs") or {}).get("content") or []
                if tokens and ttft is None:
                    ttft = time.time() - started
                content.extend(tokens)
                text.append(choice.get("delta", {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
    elapsed = time.time() - started
    time.sleep(SETTLE_S)
    after = samples.counters(PREFILL)
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "finish_reason": finish,
        "local_hit_tokens": int(after["local"] - before["local"]),
        "external_hit_tokens": int(after["external"] - before["external"]),
        "seconds": round(elapsed, 3),
        "ttft_s": round(ttft or elapsed, 3),
        "token_ids": [samples.token_id(item["token"]) for item in content],
        "logprobs": [item["logprob"] for item in content],
        "top5": [
            [[samples.token_id(t["token"]), t["logprob"]] for t in item["top_logprobs"]]
            for item in content
        ],
        "text": "".join(text),
    }


def main() -> None:
    lengths = [
        int(x)
        for x in os.environ.get("UKV_EXPORT_LENGTHS", "12000 32000 44000").split()
    ]
    picked = samples.pick_samples(lengths)
    with open(OUT, "a", encoding="utf-8") as fh:
        for attempt, phase in enumerate(PHASES, start=1):
            if phase == "reset":
                # Pinned export blocks would make the reset fail.
                wait_exports(None)
                requests.post(
                    f"{PREFILL}/reset_prefix_cache", timeout=60, proxies=NO_PROXY
                ).raise_for_status()
                print("UKV_EXPORT reset", flush=True)
                continue
            for sample_id, length, prompt in picked:
                before = export_state()
                row = {
                    "sample_id": sample_id,
                    "length": length,
                    "attempt": attempt,
                    "phase": phase,
                    **send(prompt),
                }
                waited = wait_exports(before) if phase == "miss" else 0.0
                row["export_wait_s"] = waited
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                print(
                    "UKV_EXPORT",
                    phase,
                    sample_id,
                    length,
                    row["prompt_tokens"],
                    row["local_hit_tokens"],
                    row["external_hit_tokens"],
                    row["completion_tokens"],
                    row["seconds"],
                    row["ttft_s"],
                    waited,
                    repr(row["text"][-50:]),
                    flush=True,
                )


if __name__ == "__main__":
    main()
