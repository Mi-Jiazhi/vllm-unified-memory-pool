# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-exact archive benchmark tests without serving a model or using a GPU."""

import argparse
import asyncio
import json
import sys
from functools import wraps
from types import SimpleNamespace

import aiohttp
import pytest

from pd_dsv4_run import bench_pd_ttft_tpot as bench

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _async_test(test):
    @wraps(test)
    def run(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))

    return run


def _sse(events, done=True):
    body = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    return body + (b"data: [DONE]\n\n" if done else b"")


def _events(prompt, batches, request_id="cmpl-test"):
    events = []
    for i, tokens in enumerate(batches):
        choice = {"index": 0, "text": "", "token_ids": tokens}
        if i == 0:
            choice["prompt_token_ids"] = prompt
        if i == len(batches) - 1:
            choice["finish_reason"] = "length"
        events.append({"id": request_id, "choices": [choice]})
    events.append(
        {
            "id": request_id,
            "choices": [],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": sum(map(len, batches)),
                # This D-side value must never prove P-side local cache reuse.
                "prompt_tokens_details": {"cached_tokens": 1000000},
            },
        }
    )
    return events


class _Response:
    def __init__(
        self, *, body=b"", data=None, text="", enter=None, exit=None, read_bufsize=2**16
    ):
        self.data = data
        self.metric_text = text
        self.enter = enter
        self.exit = exit
        self.content = aiohttp.StreamReader(
            SimpleNamespace(
                _reading_paused=False,
                pause_reading=lambda: None,
                resume_reading=lambda **_: None,
            ),
            limit=read_bufsize,
        )
        # Deliberately split inside JSON strings and across SSE delimiters.
        for offset in range(0, len(body), 7):
            self.content.feed_data(body[offset : offset + 7])
        self.content.feed_eof()

    async def __aenter__(self):
        if self.enter:
            self.enter()
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, *_):
        if self.exit:
            self.exit()

    def raise_for_status(self):
        pass

    async def json(self):
        return self.data

    async def text(self):
        return self.metric_text


@pytest.mark.parametrize("completion_tokens", [4, 2, None])
@pytest.mark.parametrize("done", [False, True])
@_async_test
async def test_chat_benchmark_uses_usage_not_chunk_count(completion_tokens, done):
    events = [
        {"choices": [{"delta": {"content": "one two"}}]},
        {"choices": [{"delta": {"content": " three four"},
                       "finish_reason": "length"}]},
    ]
    if completion_tokens is not None:
        events.append({"choices": [], "usage": {
            "prompt_tokens": 3, "completion_tokens": completion_tokens,
        }})
    session = SimpleNamespace(
        post=lambda *args, **kwargs: _Response(body=_sse(events, done=done))
    )
    result = await bench.one_request(session, "http://test", "model", "text", 4, 0)
    assert result["completion_tokens"] == completion_tokens
    assert result["stream_chunks"] == 2
    assert (result["error"] is None) == (completion_tokens == 4 and done)


class _Session:
    def __init__(self, *, hit_mode="generated", body=None, fail_prompt=None):
        self.hit_mode = hit_mode
        self.body = body
        self.fail_prompt = fail_prompt
        self.posts = []
        self.gets = []
        self.seeds = {}
        self.hits = self.queries = 0
        self.active = {"seed": 0, "repeat": 0}
        self.peak = {"seed": 0, "repeat": 0}
        self.order = []
        self.metrics_text = None
        self.tokenize_data = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    def post(self, url, *, json=None, **kwargs):
        self.posts.append((url, json))
        if url.endswith(("/start_profile", "/stop_profile")):
            return _Response()
        if url.endswith("/tokenize"):
            prompt = (
                json["messages"][0]["content"] if "messages" in json else json["prompt"]
            )
            tokens = {
                "\nContinue the answer.": [70, 71],
                "Warmup only. Count from one to eight.": [80, 81],
                "alpha": [1, 2, 3],
                "beta": [4, 5],
            }[prompt]
            if "messages" in json:
                tokens = [90, *tokens, 91]
            return _Response(
                data=self.tokenize_data
                or {
                    "tokens": tokens,
                    "count": len(tokens),
                    "max_model_len": 10000,
                }
            )
        if url.endswith("/v1/chat/completions"):
            return _Response(
                body=_sse(
                    [
                        {"choices": [{"delta": {"content": "answer"},
                                      "finish_reason": "length"}]},
                        {"choices": [], "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": json["max_tokens"],
                        }},
                    ]
                )
            )
        assert url.endswith("/v1/completions")
        if self.body is not None:
            return _Response(
                body=self.body, read_bufsize=kwargs.get("read_bufsize", 2**16)
            )
        prompt = json["prompt"]
        count = json["max_tokens"]
        salt = json["cache_salt"]
        self.queries += len(prompt)
        if salt in self.seeds:
            kind = "repeat"
            original, generated = self.seeds[salt]
            self.hits += (
                len(original) + generated - 1
                if self.hit_mode == "generated"
                else len(original)
            )
        else:
            kind = "seed"
            self.seeds[salt] = (list(prompt), count)
        self.order.append(kind)
        batches = [list(range(100, 100 + count))]
        events = _events(prompt, batches, request_id=f"cmpl-{len(self.posts)}")
        if prompt == self.fail_prompt:
            events = [{"error": {"message": "engine failed"}}]

        def enter():
            self.active[kind] += 1
            self.peak[kind] = max(self.peak[kind], self.active[kind])

        def exit():
            self.active[kind] -= 1

        return _Response(body=_sse(events), enter=enter, exit=exit)

    def get(self, url, **kwargs):
        self.gets.append(url)
        if self.metrics_text is not None:
            text = self.metrics_text
        else:
            text = (
                "vllm:num_requests_running 1\n"
                "vllm:num_requests_waiting 0\n"
                "vllm:kv_cache_usage_perc 0.1\n"
                "vllm:num_preemptions_total 0\n"
                "vllm:external_prefix_cache_hits_total 1000000\n"
            )
            if self.hit_mode != "missing":
                text += (
                    f'vllm:prefix_cache_hits_total{{engine="0"}} {self.hits}\n'
                    f'vllm:prefix_cache_queries_total{{engine="0"}} {self.queries}\n'
                )
        return _Response(text=text)


class _OverlapSession(_Session):
    def __init__(
        self, *, overlap=True, divergence=None, fail_b=False, decode_running=2
    ):
        super().__init__()
        self.overlap = overlap
        self.divergence = divergence
        self.fail_b = fail_b
        self.decode_running = decode_running
        self.completions = []
        self.b_submission_counts = []
        self.finished_roles = []

    def post(self, url, *, json=None, **kwargs):
        if not url.endswith("/v1/completions"):
            return super().post(url, json=json, **kwargs)
        self.posts.append((url, json))
        number = len(self.completions)
        is_a = number % 2 == 0
        self.completions.append(json)
        assert kwargs["timeout"].total == 1
        if is_a:
            self.a_emitted = 0
            self.b_started = asyncio.Event()
            self.b_first_token = asyncio.Event()
            self.a_finished = asyncio.Event()
            self.metrics_sampled = asyncio.Event()
        else:
            self.b_submission_counts.append(self.a_emitted)
            self.b_started.set()
        prompt, count = json["prompt"], json["max_tokens"]
        self.queries += len(prompt)
        if number == 3:
            # An idle duplicate could legitimately be hit; this is not forbidden.
            self.hits += len(prompt)
        batches = [[100 + i] for i in range(count)]
        if self.divergence is not None and number == 3:
            batches[self.divergence] = [999]
        events = _events(prompt, batches, request_id=f"cmpl-overlap-{number}")

        async def lines():
            if not is_a and not self.overlap:
                await self.a_finished.wait()
            for i, event in enumerate(events):
                if is_a and i == 2:
                    await self.b_started.wait()
                    if self.overlap:
                        await self.b_first_token.wait()
                        await self.metrics_sampled.wait()
                if not is_a and i == 1:
                    self.b_first_token.set()
                    if self.fail_b:
                        yield _sse([{"error": {"message": "B failed"}}], done=False)
                        return
                    await self.a_finished.wait()
                if is_a and i < count:
                    self.a_emitted += 1
                yield _sse([event], done=False)
                await asyncio.sleep(0)
            if is_a:
                self.a_finished.set()
            self.finished_roles.append(number)
            yield b"data: [DONE]\n\n"

        iterator = lines()

        async def readline():
            return await anext(iterator, b"")

        response = _Response()
        response.content = SimpleNamespace(readline=readline)
        return response

    def get(self, url, **kwargs):
        if self.completions and self.b_first_token.is_set():
            self.metrics_sampled.set()
        response = super().get(url, **kwargs)
        response.metric_text = response.metric_text.replace(
            "vllm:num_requests_running 1\n",
            f"vllm:num_requests_running {self.decode_running}\n",
        )
        return response


def _args(**kwargs):
    values = dict(
        prefill_url="http://prefill",
        proxy_url="http://proxy",
        decode_url="http://decode",
        model="model",
        num_requests=2,
        max_tokens=4,
        archive_alignment=8,
        archive_settle_seconds=0,
        archive_prefill_log=None,
        profile_steps=0,
        decode_profile_url=None,
        require_generated_hit=True,
        overlap_after_tokens=2,
        overlap_timeout_seconds=1,
        label="test",
    )
    values.update(kwargs)
    return argparse.Namespace(**values)


def _snapshot(hits=0, queries=0, created=1):
    return {
        "hits": hits,
        "queries": queries,
        "error": None,
        "series": {
            "vllm:prefix_cache_hits_total": hits,
            "vllm:prefix_cache_queries_total": queries,
            "vllm:prefix_cache_hits_created": created,
            "vllm:prefix_cache_queries_created": created,
        },
    }


def test_percentile_50_is_actual_even_sample_median():
    assert bench._percentile([1, 2, 100, 500], 50) == 51
    assert bench._percentile([1, 2, 100, 500], 90) == 500
    assert bench._percentile([3], 50) == 3


@pytest.mark.parametrize("alignment", [1, 4, 8, 256])
@pytest.mark.parametrize("minimum", [1, 2, 4, 9, 128])
def test_alignment_uses_computed_tokens_not_last_sampled_token(alignment, minimum):
    for prompt in (1, 3, 7, 8, 9, 32, 257):
        count = bench._aligned_output_tokens(prompt, minimum, alignment)
        computed = prompt + count - 1
        assert count >= minimum
        assert computed > prompt
        assert computed % alignment == 0
        assert computed - alignment < max(prompt + 1, prompt + minimum - 1)


@_async_test
async def test_tokenize_payload_and_no_second_round_special_tokens():
    session = _Session()
    assert await bench.tokenize_prompt(session, "http://prefill", "model", "alpha") == [
        1,
        2,
        3,
    ]
    assert session.posts[-1] == (
        "http://prefill/tokenize",
        {
            "model": "model",
            "prompt": "alpha",
            "add_special_tokens": True,
        },
    )
    await bench.tokenize_prompt(
        session,
        "http://prefill",
        "model",
        "\nContinue the answer.",
        add_special_tokens=False,
    )
    assert session.posts[-1][1]["add_special_tokens"] is False


@_async_test
@pytest.mark.parametrize(
    "data",
    [
        {"tokens": [1, 2], "count": 3},
        {"tokens": [], "count": 0},
        {"tokens": [True], "count": 1},
        {"token_ids": [1], "count": 1},
    ],
)
async def test_tokenize_rejects_bad_protocol(data):
    session = _Session()
    session.tokenize_data = data
    with pytest.raises(ValueError):
        await bench.tokenize_prompt(session, "http://prefill", "model", "alpha")


@_async_test
async def test_fragmented_sse_counts_real_ids_and_first_chunk_boundary(monkeypatch):
    events = _events([1, 2], [[11, 12], [13, 14, 15]])
    session = _Session(body=_sse(events))
    clock = iter([10.0, 11.0, 14.0, 15.0, 16.0])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(bench.time, "time", lambda: 1700000000.0)
    progress = {"counts": [0], "done": [False]}
    result = await bench.token_request(
        session, "http://proxy", "model", [1, 2], 5, 0, "unique", progress
    )
    assert result["error"] is None
    assert result["started_at_s"] == 10.0
    assert result["started_at_wall_s"] == 1700000000.0
    assert result["request_id"] == "cmpl-test"
    assert result["token_ids"] == [11, 12, 13, 14, 15]
    assert result["text"] == ""
    assert result["tokens"] == 5
    assert result["first_chunk_tokens"] == 2
    assert result["ttft_s"] == 1
    assert result["tpot_s"] == 1  # (4 - 1) / (5 - 2), not / (5 - 1).
    assert result["stream_chunks"] == [
        {"elapsed_s": 1, "tokens": 2},
        {"elapsed_s": 4, "tokens": 3},
    ]
    assert progress == {"counts": [5], "done": [True]}
    payload = session.posts[0][1]
    assert payload["prompt"] == [1, 2]
    assert payload["return_token_ids"] and payload["ignore_eos"]
    assert payload["cache_salt"] == "unique"
    assert payload["add_special_tokens"] is False
    assert "messages" not in payload


@_async_test
async def test_long_prompt_first_sse_line_exceeds_default_reader_limit():
    prompt = [123456] * 20000
    session = _Session(body=_sse(_events(prompt, [[11]])))
    result = await bench.token_request(
        session, "http://proxy", "model", prompt, 1, 0, "s"
    )
    assert result["error"] is None
    assert result["response_prompt_token_ids"] == prompt


@_async_test
async def test_single_chunk_has_no_measurable_tpot():
    session = _Session(body=_sse(_events([1], [[11, 12, 13]])))
    result = await bench.token_request(session, "http://proxy", "model", [1], 3, 0, "s")
    assert result["error"] is None
    assert result["tpot_s"] is None


@_async_test
@pytest.mark.parametrize(
    "fault",
    [
        "prompt",
        "missing_prompt",
        "ids",
        "request_id",
        "usage",
        "eos",
        "done",
        "json",
    ],
)
async def test_stream_validation_keeps_failures_and_marks_done(fault):
    events = _events([1], [[11], [12]])
    if fault == "prompt":
        events[0]["choices"][0]["prompt_token_ids"] = [2]
    elif fault == "missing_prompt":
        del events[0]["choices"][0]["prompt_token_ids"]
    elif fault == "ids":
        del events[0]["choices"][0]["token_ids"]
    elif fault == "request_id":
        events[1]["id"] = "different"
    elif fault == "usage":
        events[-1]["usage"]["completion_tokens"] = 1
    elif fault == "eos":
        events[1]["choices"][0]["finish_reason"] = "stop"
    body = _sse(events, done=fault != "done")
    if fault == "json":
        body = _sse(events[:1], done=False) + b"data: {broken\n\n"
    progress = {"counts": [0], "done": [False]}
    result = await bench.token_request(
        _Session(body=body), "http://proxy", "model", [1], 2, 0, "s", progress
    )
    assert result["error"]
    assert result["tokens"] == len(result["token_ids"])
    assert progress["done"] == [True]
    if fault in ("json", "request_id"):
        assert result["token_ids"] == [11]


@_async_test
async def test_metrics_sum_local_labels_not_external_or_created():
    session = _Session()
    session.metrics_text = (
        "# HELP vllm:prefix_cache_hits_total Tokens\n"
        'vllm:prefix_cache_hits_total{engine="0"} 100\n'
        'vllm:prefix_cache_hits_total{engine="1"} 200\n'
        'vllm:prefix_cache_queries_total{engine="0"} 300\n'
        'vllm:prefix_cache_queries_total{engine="1"} 400\n'
        'vllm:prefix_cache_hits_created{engine="0"} 12345\n'
        "vllm:external_prefix_cache_hits_total 999999\n"
    )
    result = await bench.scrape_prefix_metrics(session, "http://prefill")
    assert result["error"] is None
    assert result["hits"] == 300
    assert result["queries"] == 700
    assert session.gets == ["http://prefill/metrics"]


@_async_test
async def test_metrics_missing_cannot_claim_zero_or_generated_hit():
    result = await bench.scrape_prefix_metrics(
        _Session(hit_mode="missing"), "http://prefill"
    )
    assert result["error"]
    evidence = bench.generated_hit_evidence(result, result, 10, 20, 1)
    assert not evidence["generated_prefix_hit"]
    assert evidence["hits_delta"] is None


@pytest.mark.parametrize("hits,expected", [(9, False), (10, False), (11, True)])
@pytest.mark.parametrize(
    "num_requests,scope", [(1, "single_pair"), (32, "aggregate_only")]
)
def test_hit_evidence_strictly_exceeds_original_prompts(
    hits, expected, num_requests, scope
):
    result = bench.generated_hit_evidence(
        _snapshot(), _snapshot(hits, 20), 10, 20, num_requests
    )
    assert result["generated_prefix_hit"] is expected
    assert result["scope"] == scope
    assert result["generated_hit_tokens_lower_bound"] == max(0, hits - 10)


@pytest.mark.parametrize(
    "after",
    [
        _snapshot(19, 120),  # Counter decrease.
        _snapshot(35, 120, created=2),  # Restart even if totals have caught up.
        _snapshot(35, 121),  # Unrelated requests or not-yet-published counters.
        _snapshot(50, 120),  # Hits cannot exceed queried tokens.
        {"error": "P metrics missing"},
    ],
)
def test_invalid_evidence_fails_closed(after):
    result = bench.generated_hit_evidence(_snapshot(20, 100), after, 10, 20, 1)
    assert result["error"]
    assert not result["generated_prefix_hit"]


def test_per_series_reset_is_not_hidden_by_aggregate_increase():
    before = _snapshot(20, 100)
    after = _snapshot(35, 120)
    before["series"]["vllm:prefix_cache_hits_total{engine=1}"] = 10
    after["series"]["vllm:prefix_cache_hits_total{engine=1}"] = 0
    result = bench.generated_hit_evidence(before, after, 10, 20, 1)
    assert "reset" in result["error"]
    after["series"].pop("vllm:prefix_cache_hits_total{engine=1}")
    assert (
        "series changed"
        in bench.generated_hit_evidence(before, after, 10, 20, 1)["error"]
    )


@_async_test
@pytest.mark.parametrize("n", [1, 2, 32])
async def test_rounds_exact_prefix_unique_salts_serial_seeds_concurrent_repeats(n):
    session = _Session()
    summary = await bench.archive_rounds(
        session, _args(num_requests=n), [["alpha", "beta"][i % 2] for i in range(n)]
    )
    assert summary["passed"]
    assert summary["warmup"]["excluded"]
    assert not summary["settle_is_readiness_evidence"]
    assert "stream-chunk-based boundary estimation" in summary["timing_basis"]
    assert session.order == ["seed"] * (n + 1) + ["repeat"] * n
    assert session.peak == {"seed": 1, "repeat": n}
    first, second = [r["per_request"] for r in summary["rounds"]]
    for left, right in zip(first, second):
        assert left["computed_tokens"] == 8
        assert left["tokens"] >= 4
        assert right["prompt_token_ids"] == left["prompt_token_ids"] + left[
            "token_ids"
        ] + [70, 71]
        assert right["response_prompt_token_ids"] == right["prompt_token_ids"]
        assert right["prefix_exact"]
        assert left["cache_salt"] == right["cache_salt"]
    assert len({r["cache_salt"] for r in first}) == n
    assert len(session.seeds) == n + 1  # The warmup salt is separate too.
    evidence = summary["prefill_cache_evidence"]
    assert evidence["hits_delta"] == n * 8
    assert evidence["queries_delta"] == n * 11
    assert evidence["generated_prefix_hit"]
    assert len(first) == len(second) == n
    assert all(r["completed_requests"] == n for r in summary["rounds"])


@_async_test
async def test_seed_length_can_be_shorter_without_shortening_measured_round():
    result = await bench.archive_rounds(
        _Session(),
        _args(num_requests=1, max_tokens=12, archive_seed_min_tokens=1),
        ["alpha"],
    )
    assert result["passed"]
    assert result["archive_seed_min_tokens"] == 1
    assert result["rounds"][0]["per_request"][0]["tokens"] == 6
    assert result["rounds"][0]["per_request"][0]["computed_tokens"] == 8
    assert result["rounds"][1]["per_request"][0]["tokens"] == 12


@_async_test
async def test_replay_keeps_identical_round2_inputs_when_seed_output_changes(tmp_path):
    reference = await bench.archive_rounds(_Session(), _args(), ["alpha", "beta"])
    first, second = [r["per_request"] for r in reference["rounds"]]
    for seed, followup in zip(first, second):
        seed["token_ids"] = [token + 1000 for token in seed["token_ids"]]
        followup["prompt_token_ids"] = (
            seed["prompt_token_ids"] + seed["token_ids"] + [70, 71]
        )
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(reference))
    result = await bench.archive_rounds(
        _Session(hit_mode="prompt"),
        _args(archive_replay_file=str(path), require_generated_hit=False),
        ["alpha", "beta"],
    )
    assert result["passed"]
    assert result["round2_input_reference"] == str(path)
    for expected, actual in zip(second, result["rounds"][1]["per_request"]):
        assert actual["prompt_token_ids"] == expected["prompt_token_ids"]
        assert actual["prefix_exact"]
        assert not actual["seed_output_matches_reference"]
    assert not result["prefill_cache_evidence"]["generated_prefix_hit"]


@_async_test
@pytest.mark.parametrize("invalid", ["count", "failed", "prefix"])
async def test_replay_rejects_incomplete_or_inconsistent_reference(tmp_path, invalid):
    reference = await bench.archive_rounds(_Session(), _args(), ["alpha", "beta"])
    if invalid == "count":
        reference["num_requests"] = 1
    elif invalid == "failed":
        reference["rounds"][0]["per_request"][0]["error"] = "failed"
    else:
        reference["rounds"][1]["per_request"][0]["prompt_token_ids"][0] = 999
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="Replay"):
        bench.load_archive_replay(str(path), 2)


@_async_test
async def test_waiting_metric_does_not_match_waiting_by_reason():
    session = _Session()
    session.metrics_text = (
        'vllm:num_requests_running{engine="0"} 2\n'
        'vllm:num_requests_waiting{engine="0"} 51\n'
        'vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 51\n'
        'vllm:num_requests_waiting_by_reason{engine="0",reason="deferred"} 0\n'
        'vllm:kv_cache_usage_perc{engine="0"} 0.9\n'
        'vllm:num_preemptions_total{engine="0"} 3\n'
    )
    assert await bench.scrape_metrics(session, "http://prefill") == (2, 51, 0.9, 3)


@_async_test
async def test_single_round_request_can_use_an_isolated_cache_salt():
    session = _Session()
    await bench.one_request(
        session,
        "http://proxy",
        "model",
        "alpha",
        4,
        0,
        cache_salt="isolated-request",
    )
    assert session.posts[-1][1]["cache_salt"] == "isolated-request"


@_async_test
async def test_archive_reuses_existing_profile_controller():
    session = _Session()
    summary = await bench.archive_rounds(
        session,
        _args(profile_steps=1, decode_profile_url="http://decode"),
        ["alpha", "beta"],
    )
    assert summary["passed"]
    urls = [url for url, _ in session.posts]
    assert urls.count("http://decode/start_profile") == 1
    assert urls.count("http://decode/stop_profile") == 1


@_async_test
@pytest.mark.parametrize("require_hit", [False, True])
async def test_archive_off_control_does_not_mistake_decode_cached_tokens(require_hit):
    summary = await bench.archive_rounds(
        _Session(hit_mode="prompt"),
        _args(require_generated_hit=require_hit),
        ["alpha", "beta"],
    )
    assert summary["passed"] is (not require_hit)
    assert not summary["prefill_cache_evidence"]["generated_prefix_hit"]
    assert summary["prefill_cache_evidence"]["hits_delta"] == 5


@_async_test
async def test_failed_seed_and_skipped_second_round_remain_in_results():
    summary = await bench.archive_rounds(
        _Session(fail_prompt=[1, 2, 3]), _args(), ["alpha", "beta"]
    )
    assert not summary["passed"]
    for result in summary["rounds"]:
        assert result["num_requests"] == 2
        assert result["failed_requests"] == result["zero_token_requests"] == 1
        assert len(result["per_request"]) == 2
        assert result["per_request"][0]["tokens"] == 0
        assert result["per_request"][0]["error"]


@_async_test
@pytest.mark.parametrize(
    "hit_mode,require,passed",
    [
        ("generated", True, True),
        ("prompt", True, False),
        ("missing", True, False),
        ("prompt", False, True),
    ],
)
async def test_main_env_output_ids_and_nonzero_exit(
    monkeypatch, tmp_path, capsys, hit_mode, require, passed
):
    session = _Session(hit_mode=hit_mode)
    monkeypatch.setattr(bench.aiohttp, "ClientSession", lambda **_: session)
    monkeypatch.setattr(bench.aiohttp, "TCPConnector", lambda **_: None)
    monkeypatch.setattr(bench, "load_prompts", lambda *_: ["alpha"])
    for role in ("PROXY", "PREFILL", "DECODE"):
        monkeypatch.setenv(f"UNIFIED_KV_PD_{role}_URL", f"http://{role.lower()}")
    output = tmp_path / "archive.json"
    argv = [
        "bench",
        "--archive-rounds",
        "--archive-alignment",
        "8",
        "--archive-settle-seconds",
        "0",
        "--num-requests",
        "1",
        "--max-tokens",
        "4",
        "--output-file",
        str(output),
    ]
    if require:
        argv.append("--require-generated-hit")
    monkeypatch.setattr(sys, "argv", argv)
    if passed:
        await bench.main()
    else:
        with pytest.raises(SystemExit, match="1"):
            await bench.main()
    summary = json.loads(capsys.readouterr().out)
    stored = json.loads(output.read_text())
    assert summary["passed"] is stored["passed"] is passed
    assert "token_ids" not in summary["rounds"][0]["per_request"][0]
    assert stored["rounds"][0]["per_request"][0]["token_ids"]
    assert stored["rounds"][1]["per_request"][0]["response_prompt_token_ids"]
    assert {url.split("/")[2] for url, _ in session.posts} == {"proxy", "prefill"}
    assert {url.split("/")[2] for url in session.gets} == {"prefill", "decode"}


@_async_test
@pytest.mark.parametrize(
    "options",
    [
        ["--archive-rounds"],
        ["--archive-rounds", "--archive-alignment", "0"],
        [
            "--archive-rounds",
            "--archive-alignment",
            "8",
            "--archive-settle-seconds",
            "nan",
        ],
        ["--archive-rounds", "--archive-alignment", "8", "--thinking"],
        ["--require-generated-hit"],
        ["--num-requests", "0"],
    ],
)
async def test_cli_rejects_invalid_archive_options_before_requests(
    monkeypatch, options
):
    monkeypatch.setenv("UNIFIED_KV_PD_PREFILL_URL", "http://prefill")
    monkeypatch.setattr(sys, "argv", ["bench", *options])
    with pytest.raises(SystemExit, match="2"):
        await bench.main()


@_async_test
async def test_default_path_still_uses_chat_and_existing_metrics(monkeypatch, capsys):
    session = _Session()
    monkeypatch.setattr(bench.aiohttp, "ClientSession", lambda **_: session)
    monkeypatch.setattr(bench.aiohttp, "TCPConnector", lambda **_: None)
    monkeypatch.setattr(bench, "load_prompts", lambda *_: ["alpha"])
    monkeypatch.setattr(sys, "argv", ["bench", "--num-requests", "1"])
    await bench.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["completed_requests"] == 1
    assert session.posts[0][0].endswith("/v1/chat/completions")
    assert not any(url.endswith("/tokenize") for url, _ in session.posts)


@_async_test
async def test_overlap_submits_b_at_real_token_threshold_with_identical_cases():
    session = _OverlapSession()
    result = await bench.shared_prefix_overlap(session, _args(), ["alpha", "beta"])
    assert result["passed"]
    assert result["fresh_case_salts"]
    assert result["exact_match_is_experimental_criterion"]
    assert session.b_submission_counts == [2, 2]
    assert len(session.finished_roles) == 4
    a0, b0, a, b = session.completions
    assert a0["cache_salt"] != b0["cache_salt"]
    assert a["cache_salt"] == b["cache_salt"]
    assert a["cache_salt"] not in (a0["cache_salt"], b0["cache_salt"])
    assert result["prompt_format"] == "model_chat_template_non_thinking"
    for payload in session.completions:
        assert payload["prompt"] == [90, 1, 2, 3, 91]
        assert payload["add_special_tokens"] is False
        assert payload["temperature"] == 0
        assert payload["max_tokens"] == 4
    assert [p[1] for p in session.posts if p[0].endswith("/tokenize")] == [
        {
            "model": "model",
            "messages": [{"role": "user", "content": "alpha"}],
            "add_generation_prompt": True,
            "add_special_tokens": False,
            "chat_template_kwargs": {"thinking": False},
        }
    ]
    for case in result["cases"]:
        assert case["b_submission_trigger"]["a_output_tokens"] == 2
        assert case["b_submission_trigger"]["a_done"] is False
        assert case["proof"]["a_first_before_b_start_before_a_last"]
        assert case["proof"]["decode_overlap_s"] > 0
        assert case["proof"]["decode_running_ge_2_in_overlap"]
        assert case["metrics_samples"]["decode"]
        assert case["proof"]["actual_output_tokens"] == {"A": 4, "B": 4}
        assert all(r["token_ids"] == [100, 101, 102, 103] for r in case["per_request"])
        assert all(r["started_at_wall_s"] > 0 for r in case["per_request"])
    for comparison in result["role_comparisons"]:
        assert comparison["same_prompt_token_ids"]
        assert comparison["token_ids_equal"]
        assert comparison["first_divergence"] is None
    shared_metrics = result["cases"][1]["prefill_prefix_metrics"]
    assert shared_metrics["after"]["hits"] > shared_metrics["before"]["hits"]


@_async_test
async def test_overlap_rejects_b_submitted_during_a_without_decode_overlap():
    result = await bench.shared_prefix_overlap(
        _OverlapSession(overlap=False), _args(), ["alpha"]
    )
    assert not result["passed"]
    for case in result["cases"]:
        assert not case["passed"]
        assert case["proof"]["a_first_before_b_start_before_a_last"]
        assert case["proof"]["decode_overlap_s"] == 0
        assert not case["proof"]["positive_decode_overlap"]


@_async_test
@pytest.mark.parametrize("running", [-1, 0, 1])
async def test_overlap_rejects_missing_engine_concurrency_evidence(running):
    result = await bench.shared_prefix_overlap(
        _OverlapSession(decode_running=running), _args(), ["alpha"]
    )
    assert not result["passed"]
    for case in result["cases"]:
        assert case["proof"]["positive_decode_overlap"]
        assert not case["proof"]["decode_running_ge_2_in_overlap"]
        assert case["proof"]["decode_concurrent_samples_in_overlap"] == 0


@_async_test
@pytest.mark.parametrize("failure", ["early", "error", "all_buffered"])
async def test_overlap_never_submits_b_after_a_ends_or_fails(failure):
    events = _events(
        [90, 1, 2, 3, 91], [[100] if failure == "early" else [100, 101, 102, 103]]
    )
    if failure == "error":
        events = [{"error": {"message": "A failed"}}]
    session = _Session(body=_sse(events))
    result = await bench.shared_prefix_overlap(session, _args(), ["alpha"])
    assert not result["passed"]
    assert len([p for p in session.posts if p[0].endswith("/v1/completions")]) == 2
    for case in result["cases"]:
        first, second = case["per_request"]
        assert case["b_submission_trigger"] is None
        assert "A ended" in case["error"]
        assert "Skipped" in second["error"]
        assert second["token_ids"] == []
        if failure == "all_buffered":
            assert first["error"] is None
        else:
            assert first["error"]


@_async_test
async def test_overlap_waits_for_a_to_finish_normally_when_b_fails():
    session = _OverlapSession(fail_b=True)
    result = await bench.shared_prefix_overlap(session, _args(), ["alpha"])
    assert not result["passed"]
    assert session.finished_roles == [0, 2]
    for case in result["cases"]:
        first, second = case["per_request"]
        assert first["error"] is None
        assert first["tokens"] == 4
        assert second["error"]
        assert second["token_ids"] == [100]


@_async_test
async def test_overlap_reports_first_divergence_and_keeps_complete_outputs():
    result = await bench.shared_prefix_overlap(
        _OverlapSession(divergence=2), _args(), ["alpha"]
    )
    assert all(case["passed"] for case in result["cases"])
    assert not result["passed"]
    assert result["role_comparisons"][0]["token_ids_equal"]
    comparison = result["role_comparisons"][1]
    assert not comparison["token_ids_equal"]
    assert comparison["first_divergence"] == {
        "index": 2,
        "reference_token": 102,
        "shared_token": 999,
    }
    assert result["cases"][1]["per_request"][1]["token_ids"] == [100, 101, 999, 103]


@_async_test
async def test_overlap_trigger_timeout_does_not_cancel_a(monkeypatch):
    original = bench.token_request

    async def slow_request(*args, **kwargs):
        await asyncio.sleep(0.02)
        return await original(*args, **kwargs)

    monkeypatch.setattr(bench, "token_request", slow_request)
    result = await bench.shared_prefix_overlap(
        _Session(), _args(overlap_timeout_seconds=0.001), ["alpha"]
    )
    assert not result["passed"]
    for case in result["cases"]:
        assert "TimeoutError" in case["error"]
        assert case["b_submission_trigger"] is None
        assert case["per_request"][0]["error"] is None
        assert case["per_request"][0]["tokens"] == 4


@_async_test
@pytest.mark.parametrize("passed", [True, False])
async def test_overlap_main_saves_full_results_but_prints_compact_summary(
    monkeypatch, tmp_path, capsys, passed
):
    session = _OverlapSession(divergence=None if passed else 2)
    monkeypatch.setattr(bench.aiohttp, "ClientSession", lambda **_: session)
    monkeypatch.setattr(bench.aiohttp, "TCPConnector", lambda **_: None)
    monkeypatch.setattr(bench, "load_prompts", lambda *_: ["alpha", "beta"])
    output = tmp_path / "overlap.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--shared-prefix-overlap",
            "--prefill-url",
            "http://prefill",
            "--num-requests",
            "2",
            "--max-tokens",
            "4",
            "--overlap-after-tokens",
            "2",
            "--overlap-timeout-seconds",
            "1",
            "--output-file",
            str(output),
        ],
    )
    if passed:
        await bench.main()
    else:
        with pytest.raises(SystemExit, match="1"):
            await bench.main()
    compact = json.loads(capsys.readouterr().out)
    stored = json.loads(output.read_text())
    assert compact["passed"] is stored["passed"] is passed
    for case in stored["cases"]:
        assert all(r["token_ids"] and r["stream_chunks"] for r in case["per_request"])
        assert case["metrics_samples"]["decode"]
    for case in compact["cases"]:
        assert all("token_ids" not in r for r in case["per_request"])
        assert "metrics_samples" not in case
    assert stored["role_comparisons"][1]["token_ids_equal"] is passed


@_async_test
@pytest.mark.parametrize(
    "options",
    [
        ["--archive-rounds"],
        ["--num-requests", "1"],
        ["--prefill-url", ""],
        ["--overlap-after-tokens", "0"],
        ["--overlap-after-tokens", "-1"],
        ["--overlap-after-tokens", "128"],
        ["--overlap-timeout-seconds", "0"],
        ["--overlap-timeout-seconds", "nan"],
        ["--overlap-timeout-seconds", "inf"],
        ["--thinking"],
        ["--unique-prefixes"],
        ["--profile-steps", "2"],
        ["--require-generated-hit"],
    ],
)
async def test_overlap_cli_rejects_conflicts_before_requests(monkeypatch, options):
    monkeypatch.setenv("UNIFIED_KV_PD_PREFILL_URL", "http://prefill")
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--shared-prefix-overlap", "--num-requests", "2", *options],
    )
    with pytest.raises(SystemExit, match="2"):
        await bench.main()
