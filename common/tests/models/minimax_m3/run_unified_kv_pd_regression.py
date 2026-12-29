# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Record or verify the MiniMax M3 P/D LongBench v2 regression fixture.

Driven by ``pd_minimax_m3_run/run_minimax_m3_pd.sh``. Record the reference with
the plain NIXL P/D path (``M3_PD_UNIFIED_KV=0 ... --record``), then verify the
Unified KV P/D path reproduces it token for token.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1] / "deepseek_v4"))
from run_unified_kv_longbench_v2_regression import (  # noqa: E402
    DATASET_SHA256,
    build_prompt,
    file_sha256,
    token_ids_sha256,
)

EOS_TOKEN_ID = 200020  # MiniMax M3 generation_config.json eos_token_id
SAMPLE_IDS = (
    "66f41348821e116aacb30c89",
    "66f6bcf3bb02136c067c2703",
)
FIXTURE_DIR = Path(__file__).parent / "fixtures"
# The chat template defaults to adaptive thinking, which can open a think block
# and push EOS past max_tokens; answer directly so the EOS gate stays meaningful.
THINKING_MODE = os.environ.get("M3_REGRESSION_THINKING_MODE", "disabled")
# M3_REGRESSION_IGNORE_EOS=1 decodes the full max_tokens budget, which keeps
# miss fetches and admissions running long after the answer token.
IGNORE_EOS = os.environ.get("M3_REGRESSION_IGNORE_EOS", "0") == "1"
# Batched kernels may reduce in a different order, so each batch size keeps its
# own fixture.
_BATCH_SIZE = int(os.environ.get("M3_REGRESSION_BATCH_SIZE", "1"))
EXPECTED_PATH = FIXTURE_DIR / (
    "unified_kv_pd_longbench_v2_baseline"
    + (
        f"_ignore_eos_{os.environ.get('M3_REGRESSION_MAX_TOKENS', '32')}"
        if IGNORE_EOS
        else ""
    )
    + (f"_bs{_BATCH_SIZE}" if _BATCH_SIZE > 1 else "")
    + ".json"
)


# M3_REGRESSION_LOG_MARGINS=1 records each position's top-1 minus top-2
# logprob, which tells an argmax near-tie apart from a real divergence.
LOG_MARGINS = os.environ.get("M3_REGRESSION_LOG_MARGINS", "0") == "1"


def _margins(choice: dict[str, Any]) -> list[tuple[str, float]]:
    out = []
    for entry in (choice.get("logprobs") or {}).get("content") or []:
        top = sorted(
            (alt["logprob"] for alt in entry.get("top_logprobs") or []), reverse=True
        )
        out.append((entry["token"], top[0] - top[1] if len(top) > 1 else float("inf")))
    return out


def _print_margins(
    sample_id: str, margins: list[tuple[str, float]], token_ids: list[int]
) -> None:
    eos = token_ids.index(EOS_TOKEN_ID) if EOS_TOKEN_ID in token_ids else None
    positions = max(12, (eos or 0) + 1)
    cells = [
        f"{i}:{token!r}:{margin:.3f}"
        for i, (token, margin) in enumerate(margins[:positions])
    ]
    print(f"margins {sample_id[:8]} " + " ".join(cells), flush=True)


def _dataset() -> dict[str, dict[str, str]]:
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    path = hf_home / "datasets/THUDM/LongBench-v2/data.json"
    actual = file_sha256(path)
    if actual != DATASET_SHA256:
        raise RuntimeError(f"LongBench v2 hash mismatch: {actual}")
    return {item["_id"]: item for item in json.loads(path.read_text())}


def _sample_ids() -> tuple[str, ...]:
    if diagnostic := os.environ.get("M3_REGRESSION_SAMPLE_IDS"):
        return tuple(s.strip() for s in diagnostic.split(",") if s.strip())
    if _BATCH_SIZE == 1:
        return SAMPLE_IDS
    return tuple(SAMPLE_IDS[i % len(SAMPLE_IDS)] for i in range(_BATCH_SIZE))


def run() -> tuple[dict[str, Any], dict[str, Any]]:
    import httpx

    by_id = _dataset()
    proxy_url = os.environ.get("M3_PD_PROXY_URL", "http://127.0.0.1:8192")
    decode_url = os.environ.get("M3_PD_DECODE_URL", "http://127.0.0.1:8200")
    model = os.environ["M3_PD_MODEL"]
    max_tokens = int(os.environ.get("M3_REGRESSION_MAX_TOKENS", "32"))
    unified_kv = os.environ.get("UNIFIED_KV") == "1"
    sample_ids = _sample_ids()

    peak = 0

    def poll(stop: threading.Event) -> None:
        nonlocal peak
        while not stop.is_set():
            try:
                groups = httpx.get(f"{decode_url}/unified_kv_runtime", timeout=10.0)
                peak = max(
                    peak,
                    sum(
                        int(g.get("remote_page_count") or 0)
                        for g in groups.json()["groups"]
                    ),
                )
            except Exception:
                pass
            stop.wait(0.05)

    samples: list[dict[str, Any]] = []
    timeout = float(os.environ.get("M3_PD_HTTP_TIMEOUT", "3600"))
    with httpx.Client(timeout=timeout) as c:
        for start in range(0, len(sample_ids), _BATCH_SIZE):
            batch = sample_ids[start : start + _BATCH_SIZE]
            stop = threading.Event()
            poller = threading.Thread(target=poll, args=(stop,), daemon=True)
            if unified_kv:
                poller.start()
            try:
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    futures = [
                        pool.submit(
                            c.post,
                            f"{proxy_url}/v1/chat/completions",
                            json={
                                "model": model,
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": build_prompt(by_id[sid]),
                                    }
                                ],
                                "temperature": 0.0,
                                "top_p": 1.0,
                                "seed": 0,
                                "max_tokens": max_tokens,
                                "stream": False,
                                "return_token_ids": True,
                                "chat_template_kwargs": {
                                    "thinking_mode": THINKING_MODE
                                },
                                **({"ignore_eos": True} if IGNORE_EOS else {}),
                                **(
                                    {"logprobs": True, "top_logprobs": 2}
                                    if LOG_MARGINS
                                    else {}
                                ),
                            },
                            headers={"X-Request-Id": f"m3-pd-{sid}-{i}"},
                        )
                        for i, sid in enumerate(batch)
                    ]
                    responses = [f.result() for f in futures]
            finally:
                stop.set()
                if unified_kv:
                    poller.join(timeout=5.0)
            for sid, response in zip(batch, responses, strict=True):
                response.raise_for_status()
                payload = response.json()
                choice = payload["choices"][0]
                sample = {
                    "_id": sid,
                    "answer": by_id[sid]["answer"],
                    "prompt_token_count": len(payload["prompt_token_ids"]),
                    "prompt_token_sha256": token_ids_sha256(
                        payload["prompt_token_ids"]
                    ),
                    "output_token_ids": choice["token_ids"],
                    "output_text": (choice.get("message") or {}).get("content", ""),
                    "finish_reason": choice.get("finish_reason"),
                }
                if LOG_MARGINS:
                    margins = _margins(choice)
                    _print_margins(sid, margins, choice["token_ids"])
                    sample["margins"] = [round(m, 4) for _, m in margins]
                samples.append(sample)
    actual = {
        "schema_version": 1,
        "model": "MiniMaxAI/MiniMax-M3",
        "dataset_sha256": DATASET_SHA256,
        "thinking_mode": THINKING_MODE,
        "max_tokens": max_tokens,
        "samples": samples,
    }
    return actual, {"unified_kv": unified_kv, "remote_page_count_peak": peak}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    actual, runtime = run()
    print("runtime summary:", json.dumps(runtime, sort_keys=True), flush=True)
    for sample in actual["samples"]:
        print(
            f"{sample['_id'][:8]} prompt={sample['prompt_token_count']} "
            f"out={sample['output_text']!r}",
            flush=True,
        )
    if args.record:
        if runtime["unified_kv"]:
            raise RuntimeError("Record the fixture with UNIFIED_KV=0 only.")
        EXPECTED_PATH.parent.mkdir(parents=True, exist_ok=True)
        EXPECTED_PATH.write_text(json.dumps(actual, indent=2) + "\n")
        print(f"Recorded fixture: {EXPECTED_PATH}")
        return
    if runtime["unified_kv"] and runtime["remote_page_count_peak"] <= 0:
        raise AssertionError("Unified KV run never exposed a remote page.")
    expected = json.loads(EXPECTED_PATH.read_text())
    if actual["max_tokens"] != expected["max_tokens"]:
        raise AssertionError("max_tokens differs from the fixture.")
    if actual["thinking_mode"] != expected["thinking_mode"]:
        raise AssertionError("thinking_mode differs from the fixture.")
    expected_by_id = {s["_id"]: s for s in expected["samples"]}
    failed = False
    for sample in actual["samples"]:
        want = expected_by_id[sample["_id"]]
        if sample["prompt_token_sha256"] != want["prompt_token_sha256"]:
            raise AssertionError(f"Prompt tokens changed for {sample['_id']}.")
        got_ids, want_ids = sample["output_token_ids"], want["output_token_ids"]
        diverge = next(
            (i for i, (a, b) in enumerate(zip(got_ids, want_ids)) if a != b),
            None if len(got_ids) == len(want_ids) else min(len(got_ids), len(want_ids)),
        )
        if diverge is None:
            print(f"{sample['_id'][:8]}: all {len(got_ids)} tokens match")
            continue
        # Past EOS (ignore_eos) the continuation is unconditioned and shifts
        # with batch composition even on the baseline, so it is reported but
        # only the answer through the first EOS gates.
        eos = want_ids.index(EOS_TOKEN_ID) if EOS_TOKEN_ID in want_ids else None
        gating = not IGNORE_EOS or eos is None or diverge <= eos
        failed |= gating
        margin = (want.get("margins") or [])[diverge : diverge + 1]
        print(
            f"Mismatch {sample['_id'][:8]} at token {diverge} "
            f"(expected EOS at {eos}; {'gating' if gating else 'post-EOS'}; "
            f"baseline margin {margin[0] if margin else 'n/a'}): "
            f"expected {want['output_text']!r} got {sample['output_text']!r}"
        )
    if failed:
        raise AssertionError("MiniMax M3 P/D output changed from the fixture.")
    print("MiniMax M3 P/D output matched exactly.")


if __name__ == "__main__":
    main()
