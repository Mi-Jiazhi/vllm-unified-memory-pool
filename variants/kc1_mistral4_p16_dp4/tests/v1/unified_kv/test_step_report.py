# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UNIFIED_KV_ASYNC_STEP_REPORT: the deferred part of a step's report."""

from concurrent.futures import Future

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.unified_kv import step_report
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageWorkerMetadata


def _meta(rank):
    return UnifiedKVWarmPageWorkerMetadata.from_candidates(
        {}, worker_ranks=(rank,), expected_workers=2
    )


def _deferred(value):
    future: Future = Future()
    future.set_result(value)
    return step_report.DeferredWorkerMeta(future)


def test_resolve_nested_and_plain():
    plain = _meta(0)
    assert step_report.resolve(plain) is plain
    assert step_report.resolve(_deferred(plain)) is plain
    nested = MultiKVConnectorWorkerMetadata(
        metadata=(
            None,
            MultiKVConnectorWorkerMetadata(metadata=(_deferred(plain), _meta(1))),
        )
    )
    resolved = step_report.resolve(nested)
    assert resolved.metadata[0] is None
    assert resolved.metadata[1].metadata[0] is plain


def test_resolve_output_in_place():
    plain = _meta(0)
    output = ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(kv_connector_worker_meta=_deferred(plain))
    )
    assert step_report.resolve_output(output).kv_connector_output is not None
    assert output.kv_connector_output.kv_connector_worker_meta is plain
    assert step_report.resolve_output(None) is None


def test_activate_needs_flag_and_no_debug_fault_check(monkeypatch):
    import vllm.v1.unified_kv.staging_provider as staging_provider

    monkeypatch.setattr(step_report, "_active", False)
    monkeypatch.setattr(step_report, "ENABLED", False)
    step_report.activate()
    assert not step_report.active()
    monkeypatch.setattr(step_report, "ENABLED", True)
    monkeypatch.setattr(staging_provider, "_fault_check_debug", True)
    step_report.activate()
    assert not step_report.active()
    monkeypatch.setattr(staging_provider, "_fault_check_debug", False)
    step_report.activate()
    assert step_report.active()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_inline_work_runs_once_at_the_drain_point_or_on_demand():
    calls = []

    def job(tag):
        assert torch.cuda.current_stream() == step_report.side_stream()
        calls.append(tag)
        return tag

    first = step_report.defer_inline(job, "a")
    second = step_report.defer_inline(job, "b")
    assert calls == []
    step_report.run_inline_pending()
    assert calls == ["a", "b"]
    assert (first.result(), second.result()) == ("a", "b")
    lazy = step_report.defer_inline(job, "c")
    assert lazy.result() == "c"
    step_report.run_inline_pending()
    assert calls == ["a", "b", "c"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_submit_orders_jobs_after_the_model_stream():
    src = torch.zeros(1, device="cuda")
    torch.cuda._sleep(200_000_000)
    src.fill_(7)
    done = torch.cuda.Event()
    done.record()
    model_stream = torch.cuda.current_stream()
    order = []

    def job(tag):
        assert torch.cuda.current_stream() != model_stream
        torch.cuda.current_stream().wait_event(done)
        order.append(tag)
        return int(src.cpu().item())

    first = step_report.submit(job, "a")
    second = step_report.submit(job, "b")
    assert first.result() == 7
    assert second.result() == 7
    assert order == ["a", "b"]
