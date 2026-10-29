"""Two-turn chats: does turn 2 reuse turn 1's answer from the producer side?

Turn 2 repeats turn 1's messages, its answer and a new question. With a
generated-prefix export the producer side can serve turn 2 up to turn 1's
last aligned boundary past its prompt; with prompt-only exports only up to
turn 1's prompt. Thinking mode drops past reasoning from turn 2, so its
output is not exported (and would not be reused); with tools the template
keeps it, so it is.

Env:
    UNIFIED_KV_PD_PROXY_URL / UNIFIED_KV_PD_PREFILL_URL / UNIFIED_KV_PD_MODEL
    UNIFIED_KV_PD_PREFILL_LOG: producer log, polled for export outcomes.
    UKV_MT_OUT: output JSONL.
    UKV_MT_LENGTHS: turn-1 prompt token targets (LongBench-v2 samples).
    UKV_MT_MODES: any of "chat", "thinking", "tools" (thinking with a tool
        offered, tool_choice=none).
    UKV_MT_MAX_TOKENS: turn-1 / turn-2 generation cap (natural stop).
    UKV_MT_RESET: 1 to clear the producer's local cache before turn 2, so
        its prefix can only come from the store.
    UKV_MT_RECOMPUTE: 1 to repeat turn 2 with the store emptied too (a
        same-instance full prefill to compare outputs against).
    UKV_MT_ISOLATE: 1 to empty the store after each (sample, mode), so no
        conversation hits another's exports.
    UKV_MT_ALIGN: hit granularity in tokens.
"""

import json
import os
import sys
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_driver as export  # noqa: E402  (log polling)
import store_driver as samples  # noqa: E402  (sample picking)

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
PREFILL = os.environ["UNIFIED_KV_PD_PREFILL_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
OUT = os.environ["UKV_MT_OUT"]
LENGTHS = [int(x) for x in os.environ.get("UKV_MT_LENGTHS", "12000 32000").split()]
MODES = os.environ.get("UKV_MT_MODES", "chat thinking").split()
MAX_TOKENS = int(os.environ.get("UKV_MT_MAX_TOKENS", "512"))
RESET = os.environ.get("UKV_MT_RESET", "1") == "1"
RECOMPUTE = os.environ.get("UKV_MT_RECOMPUTE", "1") == "1"
ISOLATE = os.environ.get("UKV_MT_ISOLATE", "1") == "1"
ALIGN = int(os.environ.get("UKV_MT_ALIGN", "256"))
NO_PROXY = {"http": None, "https": None}
FOLLOW_UP = "Thanks. In one sentence, which choice did you pick and why?"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": "Search the provided document for a phrase.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]
TOKENIZER = AutoTokenizer.from_pretrained(MODEL)
THINK_END = TOKENIZER.convert_tokens_to_ids("</think>")


def assistant_message(turn: dict, mode: str) -> dict:
    """Turn 1's output as a client would send it back.

    The server runs without a reasoning parser, so split reasoning from the
    answer at </think> here; the template then re-renders it as generated.
    """
    if mode == "chat":
        return {"role": "assistant", "content": turn["text"]}
    ids = [t for t in turn["token_ids"] if t != TOKENIZER.eos_token_id]
    cut = ids.index(THINK_END) if THINK_END in ids else len(ids)
    return {
        "role": "assistant",
        "reasoning": TOKENIZER.decode(ids[:cut]),
        "content": TOKENIZER.decode(ids[cut + 1 :]),
    }


def chat(messages: list[dict], mode: str) -> dict:
    before = samples.counters(PREFILL)
    started = time.time()
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 0,
        "logprobs": True,
        "top_logprobs": 5,
        "return_tokens_as_token_ids": True,
        "chat_template_kwargs": {"thinking": mode != "chat"},
    }
    if mode == "tools":
        payload.update(tools=TOOLS, tool_choice="none")
    response = requests.post(
        f"{PROXY}/v1/chat/completions", json=payload, timeout=1800, proxies=NO_PROXY
    )
    response.raise_for_status()
    body = response.json()
    elapsed = time.time() - started
    time.sleep(export.SETTLE_S)
    after = samples.counters(PREFILL)
    choice = body["choices"][0]
    content = (choice.get("logprobs") or {}).get("content") or []
    return {
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "completion_tokens": body["usage"]["completion_tokens"],
        "finish_reason": choice["finish_reason"],
        "local_hit_tokens": int(after["local"] - before["local"]),
        "external_hit_tokens": int(after["external"] - before["external"]),
        "seconds": round(elapsed, 3),
        "token_ids": [samples.token_id(item["token"]) for item in content],
        "logprobs": [item["logprob"] for item in content],
        "top5": [
            [[samples.token_id(t["token"]), t["logprob"]] for t in item["top_logprobs"]]
            for item in content
        ],
        "text": choice["message"]["content"] or "",
    }


def reset(external: bool) -> None:
    # Pinned export blocks would make the reset fail.
    export.wait_exports(None)
    requests.post(
        f"{PREFILL}/reset_prefix_cache",
        params={"reset_external": "true"} if external else None,
        timeout=60,
        proxies=NO_PROXY,
    ).raise_for_status()


with open(OUT, "a", encoding="utf-8") as fh:
    for sample_id, length, prompt in samples.pick_samples(LENGTHS):
        for mode in MODES:
            first = [{"role": "user", "content": prompt}]
            before = export.export_state()
            turn1 = chat(first, mode)
            waited = export.wait_exports(before)
            if RESET:
                reset(external=False)
            second = first + [
                assistant_message(turn1, mode),
                {"role": "user", "content": FOLLOW_UP},
            ]
            rows = [("turn1", turn1), ("turn2", chat(second, mode))]
            if RECOMPUTE:
                reset(external=True)
                rows.append(("recompute", chat(second, mode)))
            if ISOLATE:
                reset(external=True)
            computed = turn1["prompt_tokens"] + turn1["completion_tokens"] - 1
            for phase, row in rows:
                row.update(
                    sample_id=sample_id,
                    length=length,
                    mode=mode,
                    phase=phase,
                    turn=1 if phase == "turn1" else 2,
                    reset=RESET,
                    export_wait_s=waited,
                    prompt_boundary=(turn1["prompt_tokens"] - 1) // ALIGN * ALIGN,
                    answer_boundary=computed // ALIGN * ALIGN,
                )
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            turn2 = rows[1][1]
            print(
                "UKV_MT",
                sample_id,
                length,
                mode,
                f"turn1 prompt={turn1['prompt_tokens']} "
                f"gen={turn1['completion_tokens']} {turn1['finish_reason']}",
                f"turn2 prompt={turn2['prompt_tokens']} "
                f"local={turn2['local_hit_tokens']} "
                f"store={turn2['external_hit_tokens']}",
                f"prompt_boundary={turn2['prompt_boundary']} "
                f"answer_boundary={turn2['answer_boundary']}",
                *(
                    f"recompute local={row['local_hit_tokens']} "
                    f"store={row['external_hit_tokens']}"
                    for phase, row in rows
                    if phase == "recompute"
                ),
                flush=True,
            )
