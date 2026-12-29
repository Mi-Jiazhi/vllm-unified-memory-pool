# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Record or verify the DeepSeek V4 LongBench v2 regression fixture.

This is a heavyweight GPU integration test. It loads the fixed DeepSeek V4
Flash FP8 snapshot on four GPUs and runs three fixed LongBench v2 prompts with
the model's chat template.

Record the expected fixture only after intentional baseline review:

    ALLOW_DSV4_BASELINE_RECORD=1 .vllm/bin/python \
        tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py \
        --mode baseline --record

Verify after subsequent Unified KV changes:

    .vllm/bin/python \
        tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py

Known engine nondeterminism (gate policy, agreed 2026-07-26, refined
2026-07-31): both baseline and feature runs occasionally diverge on these hard
multi-document QA samples while prompt hashes stay identical. Two noise shapes
have been observed:

- the answer-letter token flips (e.g. ``(B)`` -> ``(D)``);
- the answer token agrees but the trailing punctuation/EOS differs
  (``(B).<EOS>`` vs ``(B) Gins``).

Both come from argmax ties, not from a layout bug. On failure, inspect the diff
shape:

- Either noise shape -> rerun. A pass means engine noise (FlashMLA split-K
  planning / MoE reduction order varies across engine instances); proceed and
  note the flake.
- Anything else (deterministic mismatches, prompt hash changes, divergence
  outside the answer/trailing tokens) is a real regression: stop development
  and investigate. Never update the fixture to mask a failure.

Note that a repeated *identical* failure is NOT by itself proof of a
regression: on 2026-07-31 the same sample flipped the same way on two
consecutive runs and still passed on runs 3-5, while the pre-change tree passed
3/3. Before declaring a regression, do one of:

- collect >=5 runs and compare the pass rate against the historical ~83%; or
- show structurally that the change cannot affect numerics in that mode (e.g.
  a new field defaults to None, its feature flag is always False in that mode,
  and no kernel argument changes).

A true regression is *deterministic*: it still fails with the change removed,
or its pass rate is clearly below the historical rate.

Fixture curation (2026-08-02): sample ``66f2e0bc821e116aacb2bf37`` was removed
from SAMPLE_IDS and the fixture. Its trailing-token logits are an exact argmax
tie (measured gap 0.0-0.5 between ``').'`` and ``')'``), so the winner is decided
by FP8/MoE accumulation order and flips run to run. The baseline itself passed
only 3 of 6 consecutive runs on that sample. Such a sample provides noise, not
signal, so it cannot serve as an exact-output criterion. Removal is a fixture
curation decision backed by the 3/6 baseline measurement, not an attempt to mask
a failure: the two remaining samples have wide logit gaps (>= 6) and stay exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from collections.abc import Mapping, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, cast

MODEL_COMMIT = "ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17"
DATASET_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
SAMPLE_IDS = (
    "66f41348821e116aacb30c89",
    "66f6bcf3bb02136c067c2703",
)
EXPECTED_PATH = Path(__file__).parent / "fixtures/unified_kv_longbench_v2_baseline.json"
PROMPT_TEMPLATE = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""

RegressionMode = Literal["baseline", "feature", "pd"]
REGRESSION_MODES = ("baseline", "feature", "pd")

_UNAVAILABLE_MODE_REASONS: dict[RegressionMode, str] = {}


class RegressionModeUnavailableError(RuntimeError):
    """Raised when a requested regression path has not been implemented."""


def resolve_regression_mode(
    cli_mode: str | None,
    env: Mapping[str, str],
) -> RegressionMode:
    """Resolve one unambiguous regression mode from CLI and environment."""
    env_mode = env.get("UNIFIED_KV_REGRESSION_MODE", "").strip().lower()
    normalized_cli_mode = cli_mode.strip().lower() if cli_mode else ""

    if normalized_cli_mode and env_mode and normalized_cli_mode != env_mode:
        raise ValueError(
            "Conflicting regression modes: "
            f"--mode={normalized_cli_mode!r} but "
            f"UNIFIED_KV_REGRESSION_MODE={env_mode!r}."
        )

    mode = normalized_cli_mode or env_mode or "baseline"
    if mode not in REGRESSION_MODES:
        expected = ", ".join(REGRESSION_MODES)
        raise ValueError(
            f"Invalid regression mode {mode!r}. Expected one of: {expected}."
        )
    return cast(RegressionMode, mode)


def configure_mode_environment(
    mode: RegressionMode,
    env: MutableMapping[str, str],
) -> None:
    """Force the Unified KV environment required by a regression mode."""
    env["UNIFIED_KV_REGRESSION_MODE"] = mode
    env["UNIFIED_KV_DRY_RUN"] = "0"
    env.pop("UNIFIED_KV_REQUIRE_HANDOFF", None)

    if mode == "baseline":
        env["UNIFIED_KV"] = "0"
        env["UNIFIED_KV_ROLE"] = "auto"
        env["UNIFIED_KV_WARM_POLICY"] = "all"
        env["UNIFIED_KV_CSA_STORAGE_PAGE_SIZE"] = "64"
        return

    env["UNIFIED_KV"] = "1"
    env["UNIFIED_KV_CSA_STORAGE_PAGE_SIZE"] = "16"
    if mode == "feature":
        env["UNIFIED_KV_ROLE"] = "consumer"
        env["UNIFIED_KV_WARM_POLICY"] = "all"
        return

    env["UNIFIED_KV_ROLE"] = "consumer"
    env["UNIFIED_KV_PAGE_PLACEMENT"] = "worker"
    env["UNIFIED_KV_WARM_POLICY"] = "score_topk"
    env["UNIFIED_KV_RESIDENT_PAGE_RATIO"] = env.get(
        "UNIFIED_KV_RESIDENT_PAGE_RATIO", "0.4"
    )
    env["UNIFIED_KV_WARM_PAGE_BUDGET"] = env.get("UNIFIED_KV_WARM_PAGE_BUDGET", "0")
    env["UNIFIED_KV_REQUIRE_HANDOFF"] = "1"


def resolve_regression_sample_ids(env: Mapping[str, str]) -> tuple[str, ...]:
    """Resolve diagnostic ids or repeat the fixture to exercise one batch."""
    diagnostic = env.get("DSV4_REGRESSION_SAMPLE_IDS")
    if diagnostic:
        return tuple(item.strip() for item in diagnostic.split(",") if item.strip())
    batch_size = int(env.get("DSV4_REGRESSION_BATCH_SIZE", "1"))
    if batch_size <= 0:
        raise ValueError("DSV4_REGRESSION_BATCH_SIZE must be positive")
    if batch_size == 1:
        return SAMPLE_IDS
    return tuple(SAMPLE_IDS[index % len(SAMPLE_IDS)] for index in range(batch_size))


def ensure_mode_available(mode: RegressionMode) -> None:
    """Fail closed instead of silently exercising a different runtime path."""
    reason = _UNAVAILABLE_MODE_REASONS.get(mode)
    if reason is not None:
        raise RegressionModeUnavailableError(reason)


def build_runtime_summary(
    mode: RegressionMode,
    group_metadata: Sequence[Mapping[str, int | str | None]],
) -> dict[str, int | str]:
    """Summarize the actual scheduler and manager path used by the run."""

    def require_int(
        group: Mapping[str, int | str | None],
        key: str,
    ) -> int:
        value = group.get(key)
        if not isinstance(value, int):
            raise AssertionError(
                f"KV cache group metadata field {key!r} is not an int: {value!r}."
            )
        return value

    csa_groups = [
        group for group in group_metadata if int(group.get("csa_layer_count") or 0) > 0
    ]
    storage_page_sizes = {
        require_int(group, "csa_storage_page_size") for group in csa_groups
    }
    if len(storage_page_sizes) != 1:
        raise AssertionError(
            "Expected one DeepSeek V4 CSA storage page size, got "
            f"{sorted(storage_page_sizes)!r}."
        )

    return {
        "mode": mode,
        "csa_storage_page_size": storage_page_sizes.pop(),
        "csa_group_count": len(csa_groups),
        "partial_manager_count": sum(
            group.get("manager_type") == "PartialResidencyManager"
            for group in group_metadata
        ),
        "remote_page_count": sum(
            int(group.get("remote_page_count") or 0) for group in group_metadata
        ),
    }


def validate_runtime_summary(
    summary: Mapping[str, int | str],
    mode: RegressionMode,
) -> None:
    """Verify that the requested mode did not silently use another path."""
    if summary["mode"] != mode:
        raise AssertionError(
            f"Runtime mode mismatch: expected {mode!r}, got {summary['mode']!r}."
        )

    if mode == "baseline":
        expected = {
            "csa_storage_page_size": 64,
            "partial_manager_count": 0,
            "remote_page_count": 0,
        }
        mismatches = {
            key: (value, summary.get(key))
            for key, value in expected.items()
            if summary.get(key) != value
        }
        if mismatches:
            raise AssertionError(f"Baseline runtime path mismatch: {mismatches!r}.")
        if int(summary["csa_group_count"]) <= 0:
            raise AssertionError("Baseline did not expose any CSA KV cache group.")
        return

    if summary["csa_storage_page_size"] != 16:
        raise AssertionError("Unified KV feature modes must use CSA page size 16.")
    # Milestone 1 keeps one shared CSA group; Milestone 2 splits it into one
    # independent group per layer (csa_group_count == 21).
    if int(summary["csa_group_count"]) < 1:
        raise AssertionError("Expected at least one CSA KV cache group.")
    if summary["partial_manager_count"] != summary["csa_group_count"]:
        raise AssertionError(
            "Every CSA group must use a partial residency manager: "
            f"{summary['partial_manager_count']} managers for "
            f"{summary['csa_group_count']} groups."
        )
    if mode == "feature" and summary["remote_page_count"] != 0:
        raise AssertionError("Full-local feature mode must not contain remote pages.")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_ids_sha256(token_ids: list[int]) -> str:
    payload = json.dumps(token_ids, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def build_prompt(item: dict[str, str]) -> str:
    return (
        PROMPT_TEMPLATE.replace("$DOC$", item["context"].strip())
        .replace("$Q$", item["question"].strip())
        .replace("$C_A$", item["choice_A"].strip())
        .replace("$C_B$", item["choice_B"].strip())
        .replace("$C_C$", item["choice_C"].strip())
        .replace("$C_D$", item["choice_D"].strip())
    )


def resolve_paths() -> tuple[Path, Path]:
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    dataset_path = hf_home / "datasets/THUDM/LongBench-v2/data.json"
    model_path = (
        hf_home
        / "hub/models--sgl-project--DeepSeek-V4-Flash-FP8"
        / "snapshots"
        / MODEL_COMMIT
    )
    if not dataset_path.is_file():
        raise FileNotFoundError(f"LongBench v2 data is missing: {dataset_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"DeepSeek V4 snapshot is missing: {model_path}")
    actual_dataset_hash = file_sha256(dataset_path)
    if actual_dataset_hash != DATASET_SHA256:
        raise RuntimeError(
            "LongBench v2 data hash mismatch: "
            f"expected {DATASET_SHA256}, got {actual_dataset_hash}."
        )
    return dataset_path, model_path


def _prometheus_sum(text: str, metric: str) -> float:
    """Sum one Prometheus metric family without depending on label order."""
    total = 0.0
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(metric):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) == 2:
            try:
                total += float(parts[1])
            except ValueError:
                continue
    return total


def _pd_runtime_summary(
    metadata: Sequence[Mapping[str, int | str | None]],
    *,
    admission: Mapping[str, int] | None = None,
    remote_page_count_peak: int,
    nixl_bytes_delta: float,
    nixl_transfer_count_delta: float,
    peer_fetch_enabled: bool,
    peer_fetch_use_tma: bool | None,
) -> dict[str, int | float | str | dict[str, int]]:
    summary = build_runtime_summary("pd", metadata)
    summary.update(
        admission=dict(admission or {}),
        remote_page_count_peak=remote_page_count_peak,
        nixl_bytes_delta=nixl_bytes_delta,
        nixl_transfer_count_delta=nixl_transfer_count_delta,
        peer_fetch_enabled=peer_fetch_enabled,
        peer_fetch_use_tma=(
            "auto" if peer_fetch_use_tma is None else bool(peer_fetch_use_tma)
        ),
    )
    validate_runtime_summary(summary, "pd")
    if remote_page_count_peak <= 0:
        raise AssertionError("P/D request never exposed a remote page.")
    # NIXL baseline: the host-mediated transfer is the only path, so a
    # request with zero NIXL evidence means nothing ran.
    if not peer_fetch_enabled and (
        nixl_bytes_delta <= 0 or nixl_transfer_count_delta <= 0
    ):
        raise AssertionError("P/D request produced no NIXL transfer evidence.")
    # When the fast path is enabled, the MPS persistent kernel replaces the
    # NIXL staging copy, so the NIXL transfer deltas are expected to drop toward
    # zero. exact-output match plus a non-zero remote-page peak is the success
    # signal; a fast-path run whose NIXL delta still matches the NIXL baseline
    # (1436 transfers / ~30.4 GB on bs=1) means the fast path silently fell back
    # to NIXL. That comparison is recorded, not asserted, because handshake and
    # metadata NIXL traffic stays nonzero.
    return summary


def _run_pd_regression(
    sample_ids: Sequence[str],
    max_tokens: int,
) -> tuple[dict[str, Any], dict[str, int | float | str]]:
    """Run one non-streaming request through the P/D Pull proxy."""
    import httpx

    dataset_path, _ = resolve_paths()
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    by_id = {item["_id"]: item for item in dataset}
    proxy_url = os.environ.get("UNIFIED_KV_PD_PROXY_URL", "http://127.0.0.1:8192")
    decode_url = os.environ.get("UNIFIED_KV_PD_DECODE_URL", "http://127.0.0.1:8200")
    timeout = float(os.environ.get("UNIFIED_KV_PD_HTTP_TIMEOUT", "1800"))

    def get_runtime() -> tuple[list[dict[str, int | str | None]], dict[str, int]]:
        response = httpx.get(f"{decode_url}/unified_kv_runtime", timeout=30.0)
        response.raise_for_status()
        payload = response.json()
        return payload["groups"], payload.get("admission", {})

    metrics_before = httpx.get(f"{decode_url}/metrics", timeout=30.0).text
    peak = 0
    # Capacity observables, opt-in via UKV_CAPACITY_SAMPLE=1. The engine's
    # "GPU KV cache size: N tokens" line is an estimate
    # (max_concurrency * max_model_len), so the only trustworthy evidence
    # that the KV pool is the binding constraint is a saturated usage gauge
    # together with a non-zero preemption count. Off by default: scraping
    # /metrics on the polling thread perturbs decode timing enough to change
    # which pages the sparse selection keeps, which breaks the exact-match
    # regression at batch sizes above 1.
    sample_capacity = os.environ.get("UKV_CAPACITY_SAMPLE") == "1"
    kv_usage_peak = 0.0
    running_peak = 0
    waiting_peak = 0
    preemptions_peak = 0.0

    def poll_runtime(stop_polling: threading.Event) -> None:
        nonlocal peak, kv_usage_peak, running_peak, waiting_peak, preemptions_peak
        while not stop_polling.is_set():
            try:
                metadata, _ = get_runtime()
                peak = max(
                    peak,
                    sum(int(group.get("remote_page_count") or 0) for group in metadata),
                )
            except Exception:
                pass
            if sample_capacity:
                try:
                    text = httpx.get(f"{decode_url}/metrics", timeout=5.0).text
                    kv_usage_peak = max(
                        kv_usage_peak, _prometheus_sum(text, "vllm:kv_cache_usage_perc")
                    )
                    running_peak = max(
                        running_peak,
                        int(_prometheus_sum(text, "vllm:num_requests_running")),
                    )
                    waiting_peak = max(
                        waiting_peak,
                        int(_prometheus_sum(text, "vllm:num_requests_waiting")),
                    )
                    preemptions_peak = max(
                        preemptions_peak,
                        _prometheus_sum(text, "vllm:num_preemptions_total"),
                    )
                except Exception:
                    pass
            stop_polling.wait(0.05)

    samples: list[dict[str, Any]] = []
    batch_size = int(os.environ.get("DSV4_REGRESSION_BATCH_SIZE", "1"))
    if batch_size <= 0:
        raise ValueError("DSV4_REGRESSION_BATCH_SIZE must be positive")
    # DSV4_REGRESSION_THINKING=1 turns on DeepSeek V4 thinking mode (long
    # reasoning chains before the answer) — a load knob for concurrency/capacity
    # probes; fixture exact-match does not apply with it on.
    thinking = os.environ.get("DSV4_REGRESSION_THINKING", "0") == "1"
    batches = [
        tuple(sample_ids[index : index + batch_size])
        for index in range(0, len(sample_ids), batch_size)
    ]
    with httpx.Client(timeout=timeout) as client:
        for batch in batches:
            requests: list[tuple[str, dict[str, Any]]] = []
            for sample_id in batch:
                item = by_id[sample_id]
                requests.append(
                    (
                        sample_id,
                        {
                            "model": os.environ.get(
                                "UNIFIED_KV_PD_MODEL", "deepseek-v4"
                            ),
                            "messages": [
                                {"role": "user", "content": build_prompt(item)}
                            ],
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "seed": 0,
                            "max_tokens": max_tokens,
                            "stream": False,
                            "return_token_ids": True,
                            **(
                                {
                                    # Diagnostic: dump per-token logprobs with
                                    # EOS suppressed, so the logits at the
                                    # would-be-EOS position are visible too.
                                    "logprobs": True,
                                    "top_logprobs": 10,
                                    "ignore_eos": True,
                                }
                                if os.environ.get("DSV4_REGRESSION_LOGPROBS")
                                else {}
                            ),
                            **(
                                {"chat_template_kwargs": {"thinking": True}}
                                if thinking
                                else {}
                            ),
                        },
                    )
                )

            stop_polling = threading.Event()
            poller = threading.Thread(
                target=poll_runtime, args=(stop_polling,), daemon=True
            )
            poller.start()
            try:
                with ThreadPoolExecutor(max_workers=len(requests)) as executor:
                    futures = [
                        executor.submit(
                            client.post,
                            f"{proxy_url}/v1/chat/completions",
                            json=request,
                            headers={
                                "X-Request-Id": (
                                    f"dsv4-pd-{sample_id}-{batch.index(sample_id)}"
                                )
                            },
                        )
                        for sample_id, request in requests
                    ]
                    responses = [
                        (sample_id, future.result())
                        for (sample_id, _), future in zip(
                            requests, futures, strict=True
                        )
                    ]
                    for _, response in responses:
                        response.raise_for_status()
            finally:
                stop_polling.set()
                poller.join(timeout=5.0)

            for sample_id, response in responses:
                item = by_id[sample_id]
                payload = response.json()
                if _logprobs_path := os.environ.get("DSV4_REGRESSION_LOGPROBS"):
                    with open(_logprobs_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"_id": sample_id, "response": payload}, ensure_ascii=False) + "\n")
                choices = payload.get("choices") or []
                if not choices:
                    raise AssertionError(f"P/D response has no choices: {payload!r}")
                choice = choices[0]
                message = choice.get("message") or {}
                prompt_token_ids = payload.get("prompt_token_ids")
                output_token_ids = choice.get("token_ids")
                if not isinstance(prompt_token_ids, list) or not isinstance(
                    output_token_ids, list
                ):
                    raise AssertionError(
                        "P/D response omitted token IDs; keep return_token_ids enabled."
                    )
                samples.append(
                    {
                        "_id": sample_id,
                        "domain": item["domain"],
                        "sub_domain": item["sub_domain"],
                        "difficulty": item["difficulty"],
                        "answer": item["answer"],
                        "prompt_token_count": len(prompt_token_ids),
                        "prompt_token_sha256": token_ids_sha256(prompt_token_ids),
                        "output_token_ids": output_token_ids,
                        "output_text": message.get("content", ""),
                        "finish_reason": choice.get("finish_reason"),
                    }
                )

    metrics_after = httpx.get(f"{decode_url}/metrics", timeout=30.0).text
    bytes_delta = _prometheus_sum(
        metrics_after, "vllm:nixl_bytes_transferred_sum"
    ) - _prometheus_sum(metrics_before, "vllm:nixl_bytes_transferred_sum")
    transfer_count_delta = _prometheus_sum(
        metrics_after, "vllm:nixl_xfer_time_seconds_count"
    ) - _prometheus_sum(metrics_before, "vllm:nixl_xfer_time_seconds_count")
    failed_delta = _prometheus_sum(
        metrics_after, "vllm:nixl_num_failed_transfers"
    ) - _prometheus_sum(metrics_before, "vllm:nixl_num_failed_transfers")
    if failed_delta > 0:
        raise AssertionError(f"NIXL reported failed transfers: {failed_delta}.")

    metadata, admission = get_runtime()
    from vllm.v1.unified_kv.config import get_unified_kv_config

    # Capacity observables go to stdout only: the fixture comparison is an
    # exact match on `actual`, so load-dependent numbers must stay out of it.
    # Emitted before verification so a fixture mismatch still yields the data.
    if sample_capacity:
        print(
            "UKV_CAPACITY "
            + json.dumps(
                {
                    "batch_size": batch_size,
                    "kv_cache_usage_perc_peak": round(kv_usage_peak, 4),
                    "num_requests_running_peak": running_peak,
                    "num_requests_waiting_peak": waiting_peak,
                    "preemptions_total": int(preemptions_peak),
                    "remote_page_count_peak": peak,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    ukv_config = get_unified_kv_config()
    runtime_summary = _pd_runtime_summary(
        metadata,
        admission=admission,
        remote_page_count_peak=peak,
        nixl_bytes_delta=bytes_delta,
        nixl_transfer_count_delta=transfer_count_delta,
        peer_fetch_enabled=ukv_config.peer_fetch_enabled,
        peer_fetch_use_tma=ukv_config.peer_fetch_use_tma,
    )
    actual = {
        "schema_version": 1,
        "model_repo": "sgl-project/DeepSeek-V4-Flash-FP8",
        "model_commit": MODEL_COMMIT,
        "dataset_repo": "THUDM/LongBench-v2",
        "dataset_sha256": DATASET_SHA256,
        "unified_kv": True,
        "tensor_parallel_size": 4,
        "enable_expert_parallel": True,
        "kv_cache_dtype": "fp8",
        "moe_backend": "triton",
        "linear_backend": "triton",
        "enforce_eager": False,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": 0,
        "samples": samples,
    }
    return actual, runtime_summary


def run_regression(
    mode: RegressionMode,
) -> tuple[dict[str, Any], dict[str, int | str]]:
    if mode == "pd":
        sample_ids = resolve_regression_sample_ids(os.environ)
        max_tokens = int(os.environ.get("DSV4_REGRESSION_MAX_TOKENS", "32"))
        actual, runtime_summary = _run_pd_regression(sample_ids, max_tokens)
        return actual, runtime_summary  # type: ignore[return-value]

    from vllm import LLM, SamplingParams
    from vllm.v1.unified_kv.config import get_unified_kv_config

    unified_kv_config = get_unified_kv_config()
    if mode == "baseline" and unified_kv_config.enabled:
        raise RuntimeError("Baseline recording/verification requires UNIFIED_KV=0.")
    if mode == "feature" and not unified_kv_config.enabled:
        raise RuntimeError("Feature verification requires UNIFIED_KV=1.")

    dataset_path, model_path = resolve_paths()
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    by_id = {item["_id"]: item for item in dataset}
    sample_ids = resolve_regression_sample_ids(os.environ)
    max_tokens = int(os.environ.get("DSV4_REGRESSION_MAX_TOKENS", "32"))
    batch_size = int(os.environ.get("DSV4_REGRESSION_BATCH_SIZE", "1"))
    if batch_size <= 0:
        raise ValueError("DSV4_REGRESSION_BATCH_SIZE must be positive")

    llm = LLM(
        model=str(model_path),
        trust_remote_code=True,
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        tokenizer_mode="deepseek_v4",
        moe_backend="triton",
        linear_backend="triton",
        kv_cache_dtype="fp8",
        enforce_eager=not unified_kv_config.enabled,
        async_scheduling=False,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.9,
        max_model_len=16384,
        dynamic_sparse_token_budget=0,
        # This checkpoint's config.json carries no expert_dtype; the default
        # "fp4" misroutes FP8 experts to the mxfp4 triton kernel (SWIGLUOAI).
        hf_overrides={"expert_dtype": "fp8"},
        seed=0,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        seed=0,
    )

    samples: list[dict[str, Any]] = []
    for index in range(0, len(sample_ids), batch_size):
        batch = sample_ids[index : index + batch_size]
        outputs = llm.chat(
            [
                [{"role": "user", "content": build_prompt(by_id[sample_id])}]
                for sample_id in batch
            ],
            sampling_params,
            use_tqdm=True,
        )
        for sample_id, output in zip(batch, outputs, strict=True):
            item = by_id[sample_id]
            completion = output.outputs[0]
            samples.append(
                {
                    "_id": sample_id,
                    "domain": item["domain"],
                    "sub_domain": item["sub_domain"],
                    "difficulty": item["difficulty"],
                    "answer": item["answer"],
                    "prompt_token_count": len(output.prompt_token_ids),
                    "prompt_token_sha256": token_ids_sha256(output.prompt_token_ids),
                    "output_token_ids": list(completion.token_ids),
                    "output_text": completion.text,
                    "finish_reason": completion.finish_reason,
                }
            )

    actual = {
        "schema_version": 1,
        "model_repo": "sgl-project/DeepSeek-V4-Flash-FP8",
        "model_commit": MODEL_COMMIT,
        "dataset_repo": "THUDM/LongBench-v2",
        "dataset_sha256": DATASET_SHA256,
        "unified_kv": unified_kv_config.enabled,
        "tensor_parallel_size": 4,
        "enable_expert_parallel": True,
        "kv_cache_dtype": "fp8",
        "moe_backend": "triton",
        "linear_backend": "triton",
        "enforce_eager": not unified_kv_config.enabled,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": 0,
        "samples": samples,
    }
    group_metadata = llm.llm_engine.get_kv_cache_group_metadata()
    runtime_summary = build_runtime_summary(mode, group_metadata)
    validate_runtime_summary(runtime_summary, mode)
    return actual, runtime_summary


def verify(
    actual: dict[str, Any],
    expected: dict[str, Any],
    mode: RegressionMode,
) -> None:
    # Baseline compares the full record; feature/P/D modes must reproduce the
    # baseline samples exactly (prompt tokens, output token ids, output text,
    # finish reason) while their engine configuration differs by design.
    batch_size = int(os.environ.get("DSV4_REGRESSION_BATCH_SIZE", "1"))
    if batch_size > 1:
        expected_by_id = {
            sample["_id"]: sample for sample in expected.get("samples", [])
        }
        actual_config = {
            key: value for key, value in actual.items() if key != "samples"
        }
        expected_config = {
            key: value for key, value in expected.items() if key != "samples"
        }
        matched = (mode != "baseline" or actual_config == expected_config) and all(
            sample == expected_by_id.get(sample.get("_id"))
            for sample in actual.get("samples", [])
        )
    elif mode == "baseline":
        matched = actual == expected
    else:
        expected_by_id = {
            sample["_id"]: sample for sample in expected.get("samples", [])
        }
        expected_samples = [
            expected_by_id[sample["_id"]] for sample in actual.get("samples", [])
        ]
        matched = actual.get("samples") == expected_samples

    if matched:
        print(f"DeepSeek V4 LongBench v2 {mode} regression matched exactly.")
        return

    if batch_size > 1:
        expected_by_id = {
            sample["_id"]: sample for sample in expected.get("samples", [])
        }
        for index, actual_sample in enumerate(actual.get("samples", [])):
            expected_sample = expected_by_id.get(actual_sample.get("_id"))
            if actual_sample != expected_sample:
                print(f"Mismatch for batch sample index {index}:")
                print("Expected:")
                print(json.dumps(expected_sample, ensure_ascii=False, indent=2))
                print("Actual:")
                print(json.dumps(actual_sample, ensure_ascii=False, indent=2))
        raise AssertionError(
            "DeepSeek V4 LongBench v2 batch output changed from the fixture."
        )

    for expected_sample, actual_sample in zip(
        expected.get("samples", []),
        actual.get("samples", []),
    ):
        if expected_sample != actual_sample:
            print(f"Mismatch for sample {expected_sample.get('_id')}:")
            print("Expected:")
            print(json.dumps(expected_sample, ensure_ascii=False, indent=2))
            print("Actual:")
            print(json.dumps(actual_sample, ensure_ascii=False, indent=2))
    raise AssertionError(
        "DeepSeek V4 LongBench v2 output changed from the recorded baseline."
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=REGRESSION_MODES,
        default=None,
        help=(
            "Regression runtime path. Defaults to "
            "UNIFIED_KV_REGRESSION_MODE or baseline."
        ),
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Overwrite the reviewed expected fixture.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    mode = resolve_regression_mode(args.mode, os.environ)
    ensure_mode_available(mode)
    configure_mode_environment(mode, os.environ)

    if args.record:
        if mode != "baseline":
            raise RuntimeError("Only the baseline mode may record the fixture.")
        if os.environ.get("ALLOW_DSV4_BASELINE_RECORD") != "1":
            raise RuntimeError(
                "Refusing to overwrite the baseline fixture. Set "
                "ALLOW_DSV4_BASELINE_RECORD=1 after reviewing the new output."
            )
        actual, runtime_summary = run_regression(mode)
        EXPECTED_PATH.parent.mkdir(parents=True, exist_ok=True)
        EXPECTED_PATH.write_text(
            json.dumps(actual, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"Unified KV runtime summary: {json.dumps(runtime_summary, sort_keys=True)}"
        )
        print(f"Recorded baseline fixture: {EXPECTED_PATH}")
        return

    if not EXPECTED_PATH.is_file():
        raise FileNotFoundError(
            f"Expected fixture is missing: {EXPECTED_PATH}. Run with --record "
            "only after reviewing a UNIFIED_KV=0 baseline."
        )
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    actual, runtime_summary = run_regression(mode)
    verify(actual, expected, mode)
    print(f"Unified KV runtime summary: {json.dumps(runtime_summary, sort_keys=True)}")


if __name__ == "__main__":
    main()
