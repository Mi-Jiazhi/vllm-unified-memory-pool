# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ukv_pair_proxy.py resubmits a D-preempted stream through P (fake P / D apps)."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

sys.path.insert(0, str(Path(__file__).parent))
import ukv_pair_proxy as proxy  # noqa: E402

PROMPT = list(range(1, 11))
THINK_END_ID = 7
HANDOFF = {
    "do_remote_prefill": True,
    "remote_engine_id": "e",
    "remote_request_id": "r",
    "remote_host": "h",
    "remote_port": 1,
    "remote_block_ids": [[1]],
    "unified_kv_handoff": {"x": 1},
}
MARKER = {"finish_reason": "abort", "stop_reason": "ukv_preempted"}


def chat_chunk(delta=None, ids=(), prompt=None, **finish):
    chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta": delta or {},
                "logprobs": None,
                "finish_reason": finish.get("finish_reason"),
                "stop_reason": finish.get("stop_reason"),
                "token_ids": list(ids),
            }
        ],
    }
    if prompt is not None:
        chunk["prompt_token_ids"] = prompt
    return chunk


def cmpl_chunk(text="", ids=(), **finish):
    return {
        "id": "cmpl-y",
        "object": "text_completion",
        "created": 2,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish.get("finish_reason"),
                "stop_reason": finish.get("stop_reason"),
                "token_ids": list(ids),
            }
        ],
    }


def usage_chunk(completion, object_="chat.completion.chunk"):
    return {
        "id": "u",
        "object": object_,
        "created": 1,
        "model": "m",
        "choices": [],
        "usage": {"prompt_tokens": len(PROMPT), "completion_tokens": completion},
    }


def fake_servers(chat_stream: list, continuations: list[list]):
    """P answers every prefill with a handoff; D replays chat_stream for the
    client's request and continuations[i] for its i-th /completions call."""
    seen = {"p": [], "d_chat": [], "d_cmpl": []}
    p_app, d_app = FastAPI(), FastAPI()

    @p_app.post("/v1/chat/completions")
    @p_app.post("/v1/completions")
    async def prefill(request: Request):
        seen["p"].append(await request.json())
        return {"kv_transfer_params": HANDOFF}

    def sse(chunks):
        async def gen():
            for chunk in chunks:
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @d_app.post("/v1/chat/completions")
    async def chat(request: Request):
        seen["d_chat"].append(await request.json())
        return sse(chat_stream)

    @d_app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        seen["d_cmpl"].append(body)
        return sse(continuations[len(seen["d_cmpl"]) - 1])

    @d_app.post("/tokenize")
    async def tokenize(request: Request):
        return {"tokens": [THINK_END_ID]}

    return p_app, d_app, seen


def run_proxy(chat_stream, continuations, body, max_resubmits=3):
    p_app, d_app, seen = fake_servers(chat_stream, continuations)
    proxy.global_args = argparse.Namespace(
        inject_thinking_high=False,
        request_log=None,
        sticky_prefill=False,
        pair_decode=False,
        no_require_unified_kv_handoff=False,
        ukv_max_resubmits=max_resubmits,
        decoder_hosts=["d"],
        decoder_ports=[1],
    )
    app = proxy.app
    app.state.prefill = [
        httpx.AsyncClient(transport=httpx.ASGITransport(p_app), base_url="http://p/v1")
    ]
    app.state.decode = [
        httpx.AsyncClient(transport=httpx.ASGITransport(d_app), base_url="http://d/v1")
    ]
    app.state.prefill_iterator = iter([0] * 100)
    app.state.decode_iterator = iter([0] * 100)
    app.state.think_end_ids = {}

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://proxy"
        ) as client:
            response = await client.post("/v1/chat/completions", json=body)
            return response.text

    text = asyncio.run(go())
    events = [line[6:] for line in text.split("\n") if line.startswith("data: ")]
    assert events.count("[DONE]") == 1 and events[-1] == "[DONE]"
    return [json.loads(e) for e in events[:-1]], seen


BODY = {
    "model": "m",
    "messages": [{"role": "user", "content": "q"}],
    "stream": True,
    "stream_options": {"include_usage": True},
    "max_tokens": 20,
    "min_tokens": 5,
    "temperature": 0.0,
    "ignore_eos": True,
    "chat_template_kwargs": {"thinking": True},
}


def deltas(chunks):
    return [c["choices"][0]["delta"] for c in chunks if c["choices"]]


def test_no_preemption_relays_without_token_ids():
    stream = [
        chat_chunk({"role": "assistant", "content": ""}, prompt=PROMPT),
        chat_chunk({"reasoning": "a"}, [101]),
        chat_chunk({"content": "b"}, [201], finish_reason="stop"),
        usage_chunk(2),
    ]
    chunks, seen = run_proxy(stream, [], BODY)
    assert seen["d_chat"][0]["return_token_ids"] is True
    assert not seen["d_cmpl"]
    assert len(chunks) == 4
    assert all("prompt_token_ids" not in c for c in chunks)
    assert all("token_ids" not in ch for c in chunks for ch in c["choices"])
    assert chunks[-1]["usage"]["completion_tokens"] == 2


def test_unicode_line_separator_in_text():
    stream = [
        chat_chunk({"role": "assistant", "content": ""}, prompt=PROMPT),
        chat_chunk({"content": "a\u2028b\u2029c\x85d"}, [201], **MARKER),
    ]
    cont = [cmpl_chunk("e\u2028f", [202], finish_reason="stop")]
    chunks, _ = run_proxy(stream, [cont], dict(BODY, chat_template_kwargs={}))
    assert deltas(chunks)[1:] == [
        {"content": "a\u2028b\u2029c\x85d"},
        {"content": "e\u2028f"},
    ]


def test_preempted_in_reasoning_resumes_through_think_end():
    stream = [
        chat_chunk({"role": "assistant", "content": ""}, prompt=PROMPT),
        chat_chunk({"reasoning": "a"}, [101]),
        chat_chunk({"reasoning": "b c"}, [102, 103]),
        chat_chunk({}, [], **MARKER),
        usage_chunk(3),
    ]
    cont = [
        cmpl_chunk("d", [104]),
        cmpl_chunk("e</think>F", [105, THINK_END_ID, 201]),
        cmpl_chunk("G", [202], finish_reason="length"),
        usage_chunk(4, "text_completion"),
    ]
    chunks, seen = run_proxy(stream, [cont], BODY)

    (p_cont,) = [b for b in seen["p"] if "prompt" in b]
    assert p_cont["max_tokens"] == 1 and p_cont["stream"] is False
    assert p_cont["kv_transfer_params"]["do_remote_decode"] is True
    (d_cont,) = seen["d_cmpl"]
    assert d_cont["prompt"] == PROMPT + [101, 102, 103]
    assert d_cont["max_tokens"] == 17 and d_cont["min_tokens"] == 2
    assert d_cont["temperature"] == 0.0 and d_cont["ignore_eos"] is True
    assert d_cont["kv_transfer_params"] == HANDOFF and d_cont["return_token_ids"]

    assert deltas(chunks) == [
        {"role": "assistant", "content": ""},
        {"reasoning": "a"},
        {"reasoning": "b c"},
        {"reasoning": "d"},
        {"reasoning": "e", "content": "F"},
        {"content": "G"},
    ]
    assert all(c["id"] == "chatcmpl-x" and c["created"] == 1 for c in chunks)
    assert [c["choices"][0]["finish_reason"] for c in chunks[:-1]] == [None] * 5 + [
        "length"
    ]
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 8,
        "total_tokens": 18,
    }


def test_preempted_after_content_resumes_as_content():
    stream = [
        chat_chunk({"role": "assistant", "content": ""}, prompt=PROMPT),
        chat_chunk({"reasoning": "a"}, [101, THINK_END_ID]),
        chat_chunk({"content": "x"}, [201], **MARKER),
    ]
    cont = [cmpl_chunk("y", [202], finish_reason="stop")]
    chunks, _ = run_proxy(stream, [cont], BODY)
    assert deltas(chunks)[-2:] == [{"content": "x"}, {"content": "y"}]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


def test_preempted_right_after_think_end_resumes_as_content():
    stream = [
        chat_chunk({"role": "assistant", "content": ""}, prompt=PROMPT),
        chat_chunk({"reasoning": "a"}, [101, THINK_END_ID], **MARKER),
    ]
    cont = [cmpl_chunk("Z", [203], finish_reason="stop")]
    chunks, _ = run_proxy(stream, [cont], BODY)
    assert deltas(chunks)[-2:] == [{"reasoning": "a"}, {"content": "Z"}]


def test_preempted_twice():
    stream = [
        chat_chunk({"role": "assistant", "content": ""}, prompt=PROMPT),
        chat_chunk({"content": "x"}, [201], **MARKER),
    ]
    cont1 = [cmpl_chunk("y", [202]), cmpl_chunk("", [], **MARKER)]
    cont2 = [cmpl_chunk("z", [203], finish_reason="stop")]
    body = dict(BODY, chat_template_kwargs={})
    chunks, seen = run_proxy(stream, [cont1, cont2], body)
    assert [b["prompt"] for b in seen["d_cmpl"]] == [
        PROMPT + [201],
        PROMPT + [201, 202],
    ]
    assert seen["d_cmpl"][1]["max_tokens"] == 18
    assert deltas(chunks)[1:] == [{"content": "x"}, {"content": "y"}, {"content": "z"}]
    assert chunks[-1]["usage"]["completion_tokens"] == 3


@pytest.mark.parametrize("want_token_ids", [False, True])
def test_resubmit_limit_aborts(want_token_ids):
    stream = [
        chat_chunk({"role": "assistant", "content": ""}, prompt=PROMPT),
        chat_chunk({"content": "x"}, [201], **MARKER),
    ]
    cont1 = [cmpl_chunk("y", [202], **MARKER)]
    body = dict(BODY, return_token_ids=want_token_ids)
    chunks, seen = run_proxy(stream, [cont1], body, max_resubmits=1)
    assert len(seen["d_cmpl"]) == 1
    final = chunks[-2]["choices"][0]
    assert final["finish_reason"] == "abort"
    assert final["stop_reason"] == "ukv_preempted"
    with_ids = [ch for c in chunks for ch in c["choices"] if "token_ids" in ch]
    assert bool(with_ids) == want_token_ids
    assert ("prompt_token_ids" in chunks[0]) == want_token_ids


def test_token_aware_and_helper_max_inflight_selection():
    proxy.global_args = argparse.Namespace(
        pair_decode=True,
        prefill_weight=2.0,
        decode_token_soft_cap=6_000_000,
        handoff_inflight_soft_cap=12,
        helper_min_tokens=2048,
        helper_hop_overhead_tokens=100_000,
        helper_max_inflight=6,
    )
    dummy = FastAPI()
    dummy.state.prefill = [0, 1, 2]
    dummy.state.decode = [0, 1, 2]
    dummy.state.helpers = [0, 1]
    proxy._ensure_ledger_state(dummy)

    # Gate pair 0 via handoff_inflight_reqs >= 12 and pair 1 via decode_token_soft_cap.
    dummy.state.handoff_inflight_reqs = [12, 0, 0]
    dummy.state.decode_inflight_tokens = [1_000_000, 6_500_000, 2_000_000]
    dummy.state.prefill_inflight_tokens = [0, 0, 300_000]
    dummy.state.helper_inflight = [5, 6]
    dummy.state.helper_inflight_tokens = [150_000, 50_000]

    # Helper 1 has fewer tokens but hits max_inflight == 6; Helper 0 + Pair 2 selected.
    h_idx, p_idx, d_idx, reason = proxy._select_helper_or_direct(dummy, 80_000)
    assert (h_idx, p_idx, d_idx, reason) == (0, 2, 2, "helper_0")

    # When all helpers reach max_inflight == 6, route directly to least-cost Pair 2.
    dummy.state.helper_inflight = [6, 6]
    h2, p2, d2, reason2 = proxy._select_helper_or_direct(dummy, 80_000)
    assert (h2, p2, d2, reason2) == (None, 2, 2, "token_aware")

    # Circuit-breaking a dead pair routes subsequent traffic only to live pairs.
    dummy.state.handoff_inflight_reqs = [0, 0, 0]
    dummy.state.decode_inflight_tokens = [0, 0, 0]
    dummy.state.prefill_inflight_tokens = [500_000, 400_000, 0]
    dummy.state.pair_dead = [False, False, True]
    assert proxy._token_aware_pair(dummy) == 1
    assert proxy._least_loaded_pair(dummy) in (0, 1)
