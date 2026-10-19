"""Send each prompt to a sequence of engines; record hits, tokens, logprobs.

Each send records the target's local prefix-cache hit delta and its external
(connector) hit delta, so "save on A, then load on A / B" sequences show where
the prefix came from.

Env:
    UKV_MC_OUT: output JSONL path.
    UKV_MC_TARGETS: "label=url,..." engines (completions API on each).
    UKV_MC_SEQUENCE: labels to send each prompt to, in order (e.g. "A A B").
    UKV_MC_LENGTHS: prompt token targets, one LongBench-v2 sample each.
    UKV_MC_MAX_TOKENS: generation cap (natural stop, no ignore_eos).
    UKV_MC_SETTLE_S: wait after each request so saves finish.
    UKV_MC_MODEL: model path.
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, "/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
import bench_pd_ttft_tpot as bench  # noqa: E402

MAX_TOKENS = int(os.environ.get("UKV_MC_MAX_TOKENS", "128"))
SETTLE_S = float(os.environ.get("UKV_MC_SETTLE_S", "5"))
MODEL = os.environ.get("UKV_MC_MODEL", "")
NO_PROXY = {"http": None, "https": None}
TEMPLATE = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Explain your reasoning step by step, quoting the text where it helps, then \
finish with "The correct answer is (X)"."""


def pick_samples(lengths: list[int]) -> list[tuple[str, int, str]]:
    """One distinct LongBench-v2 sample per length, shortest context first."""
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        (Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json")).read_text()
    )
    used: set[str] = set()
    picked = []
    for length in lengths:
        sample_id = next(
            i
            for n, i in sorted((n, i) for i, n in counts.items())
            if n >= length * 1.05 and i not in used
        )
        used.add(sample_id)
        item = by_id[sample_id]
        context = item["context"]
        context = context[: int(length * len(context) / counts[sample_id])]
        prompt = (
            TEMPLATE.replace("$DOC$", context.strip())
            .replace("$Q$", item["question"].strip())
            .replace("$C_A$", item["choice_A"].strip())
            .replace("$C_B$", item["choice_B"].strip())
            .replace("$C_C$", item["choice_C"].strip())
            .replace("$C_D$", item["choice_D"].strip())
        )
        picked.append((sample_id, length, prompt))
    return picked


def counters(url: str) -> dict[str, float]:
    text = requests.get(f"{url}/metrics", proxies=NO_PROXY, timeout=30).text
    out = {"local": 0.0, "external": 0.0}
    for line in text.splitlines():
        if line.startswith("vllm:prefix_cache_hits_total"):
            out["local"] += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:external_prefix_cache_hits_total"):
            out["external"] += float(line.rsplit(" ", 1)[1])
    return out


def chat(url: str, prompt: str) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 0,
        "logprobs": True,
        "top_logprobs": 5,
        "return_tokens_as_token_ids": True,
    }
    response = requests.post(
        f"{url}/v1/chat/completions", json=payload, timeout=1800, proxies=NO_PROXY
    )
    response.raise_for_status()
    return response.json()


def token_id(token: str) -> int:
    return int(token.split(":", 1)[1])


def main() -> None:
    targets = dict(
        item.split("=", 1) for item in os.environ["UKV_MC_TARGETS"].split(",") if item
    )
    sequence = os.environ.get("UKV_MC_SEQUENCE", "A A").split()
    lengths = [int(x) for x in os.environ.get("UKV_MC_LENGTHS", "12000 32000").split()]
    with open(os.environ["UKV_MC_OUT"], "a", encoding="utf-8") as fh:
        _run(fh, targets, sequence, lengths)


def _run(fh, targets, sequence, lengths) -> None:
    for sample_id, length, prompt in pick_samples(lengths):
        for attempt, label in enumerate(sequence, start=1):
            url = targets[label]
            before = counters(url)
            started = time.time()
            body = chat(url, prompt)
            elapsed = time.time() - started
            time.sleep(SETTLE_S)
            after = counters(url)
            choice = body["choices"][0]
            content = (choice.get("logprobs") or {}).get("content") or []
            row = {
                "sample_id": sample_id,
                "length": length,
                "attempt": attempt,
                "target": label,
                "prompt_tokens": body["usage"]["prompt_tokens"],
                "completion_tokens": body["usage"]["completion_tokens"],
                "finish_reason": choice["finish_reason"],
                "local_hit_tokens": int(after["local"] - before["local"]),
                "external_hit_tokens": int(after["external"] - before["external"]),
                "seconds": round(elapsed, 3),
                "token_ids": [token_id(item["token"]) for item in content],
                "logprobs": [item["logprob"] for item in content],
                "top5": [
                    [[token_id(t["token"]), t["logprob"]] for t in item["top_logprobs"]]
                    for item in content
                ],
                "text": choice["message"]["content"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                "UKV_MC",
                sample_id,
                length,
                attempt,
                label,
                row["prompt_tokens"],
                row["local_hit_tokens"],
                row["external_hit_tokens"],
                row["completion_tokens"],
                row["seconds"],
                repr(row["text"][-60:]),
                flush=True,
            )


if __name__ == "__main__":
    main()
