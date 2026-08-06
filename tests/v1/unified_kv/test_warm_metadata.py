# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.sparse_attn_indexer import (
    _collect_dsv4_prefill_warm_metadata,
)
from vllm.v1.unified_kv.warm_metadata import (
    UnifiedKVWarmPageCandidate,
    UnifiedKVWarmPageCollector,
    UnifiedKVWarmPageWorkerMetadata,
    build_prefill_chunk_metadata,
    get_unified_kv_warm_page_collector,
)

pytestmark = pytest.mark.cpu_test


def make_chunk(
    *,
    request_ids=("req",),
    prompt_lens=(128,),
    computed_starts=(0,),
    query_start_locs=(0, 64),
    num_decodes=0,
    num_prefills=1,
):
    return build_prefill_chunk_metadata(
        request_ids=request_ids,
        prompt_lens=prompt_lens,
        computed_starts=computed_starts,
        query_start_locs=query_start_locs,
        num_decodes=num_decodes,
        num_prefills=num_prefills,
    )


def test_chunked_prefill_commits_only_final_chunk():
    collector = UnifiedKVWarmPageCollector()
    topk = torch.arange(8, dtype=torch.int64).repeat(64, 1)
    collector.observe(
        layer_name="layer.2",
        chunk_metadata=make_chunk(),
        topk_indices=topk,
        storage_page_size=16,
    )
    assert collector.get("req", "layer.2") is None

    final_chunk = make_chunk(
        computed_starts=(64,),
        query_start_locs=(0, 64),
    )
    collector.observe(
        layer_name="layer.2",
        chunk_metadata=final_chunk,
        topk_indices=topk + 100,
        storage_page_size=16,
    )

    candidate = collector.get("req", "layer.2")
    assert candidate is not None
    torch.testing.assert_close(
        candidate.compressed_topk_indices,
        topk[-1] + 100,
    )
    assert candidate.storage_page_size == 16
    assert candidate.prompt_logical_pages == 2


@pytest.mark.parametrize("prompt_len", [32768, 65536])
def test_large_chunked_prefill_submits_once(prompt_len: int):
    collector = UnifiedKVWarmPageCollector()
    chunk_size = 8192
    topk = torch.arange(4, dtype=torch.int64).repeat(chunk_size, 1)
    for computed_start in range(0, prompt_len, chunk_size):
        collector.observe(
            layer_name="layer.2",
            chunk_metadata=make_chunk(
                prompt_lens=(prompt_len,),
                computed_starts=(computed_start,),
                query_start_locs=(0, chunk_size),
            ),
            topk_indices=topk + computed_start,
            storage_page_size=16,
        )

    candidate = collector.get("req", "layer.2")
    assert candidate is not None
    expected_last_row = topk[-1] + prompt_len - chunk_size
    torch.testing.assert_close(
        candidate.compressed_topk_indices,
        expected_last_row,
    )

    # Re-observing the final chunk must not submit or overwrite a second time.
    collector.observe(
        layer_name="layer.2",
        chunk_metadata=make_chunk(
            prompt_lens=(prompt_len,),
            computed_starts=(prompt_len - chunk_size,),
            query_start_locs=(0, chunk_size),
        ),
        topk_indices=topk + 999999,
        storage_page_size=16,
    )
    torch.testing.assert_close(
        collector.get("req", "layer.2").compressed_topk_indices,
        expected_last_row,
    )


def test_multiple_requests_and_layers_do_not_overwrite():
    collector = UnifiedKVWarmPageCollector()
    chunk = make_chunk(
        request_ids=("req-a", "req-b"),
        prompt_lens=(4, 8),
        computed_starts=(0, 0),
        query_start_locs=(0, 4, 12),
        num_prefills=2,
    )
    topk = torch.arange(12, dtype=torch.int64).unsqueeze(1)
    collector.observe(
        layer_name="layer.2",
        chunk_metadata=chunk,
        topk_indices=topk,
        storage_page_size=16,
    )
    collector.observe(
        layer_name="layer.4",
        chunk_metadata=chunk,
        topk_indices=topk + 100,
        storage_page_size=16,
    )

    assert collector.get("req-a", "layer.2").compressed_topk_indices.item() == 3
    assert collector.get("req-b", "layer.2").compressed_topk_indices.item() == 11
    assert collector.get("req-a", "layer.4").compressed_topk_indices.item() == 103
    assert collector.get("req-b", "layer.4").compressed_topk_indices.item() == 111


def test_collector_take_all_is_atomic():
    collector = UnifiedKVWarmPageCollector()
    collector.observe(
        layer_name="layer.2",
        chunk_metadata=make_chunk(query_start_locs=(0, 128)),
        topk_indices=torch.arange(8, dtype=torch.int64).repeat(128, 1),
        storage_page_size=16,
    )

    taken = collector.take_all()
    assert set(taken) == {"req"}
    assert set(taken["req"]) == {"layer.2"}
    assert collector.take_all() == {}


def test_worker_metadata_aggregate_unions_tp_candidates():
    candidate = UnifiedKVWarmPageCandidate(
        request_id="req",
        layer_name="layer.2",
        compressed_topk_indices=torch.tensor([1, 2]),
        storage_page_size=16,
        prompt_logical_pages=2,
    )
    first = UnifiedKVWarmPageWorkerMetadata.from_candidates(
        {"req": {"layer.2": candidate}}
    )
    assert first.candidates["req"]["layer.2"].compressed_topk_indices == [1, 2]
    conflict = UnifiedKVWarmPageWorkerMetadata.from_candidates(
        {
            "req": {
                "layer.2": UnifiedKVWarmPageCandidate(
                    request_id="req",
                    layer_name="layer.2",
                    compressed_topk_indices=torch.tensor([1, 3]),
                    storage_page_size=16,
                    prompt_logical_pages=2,
                )
            }
        }
    )
    merged = first.aggregate(conflict)
    assert merged.candidates["req"]["layer.2"].compressed_topk_indices == [
        1,
        2,
        1,
        3,
    ]


def test_indexer_hook_uses_main_layer_name_with_trace_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    monkeypatch.delenv("DSV4_TOPK_TRACE_PATH", raising=False)
    collector = get_unified_kv_warm_page_collector()
    collector.clear()
    metadata = SimpleNamespace(
        unified_kv_prefill_chunk=make_chunk(
            prompt_lens=(4,),
            query_start_locs=(0, 4),
        )
    )
    topk = torch.arange(16, dtype=torch.int64).view(4, 4)

    _collect_dsv4_prefill_warm_metadata(
        "model.layers.2.self_attn.indexer.k_cache",
        metadata,
        topk,
    )

    candidate = collector.get("req", "model.layers.2.self_attn")
    assert candidate is not None
    torch.testing.assert_close(candidate.compressed_topk_indices, topk[3])


def test_trace_environment_does_not_change_collector(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    monkeypatch.setenv("DSV4_TOPK_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    collector = get_unified_kv_warm_page_collector()
    collector.clear()
    metadata = SimpleNamespace(
        unified_kv_prefill_chunk=make_chunk(
            prompt_lens=(4,),
            query_start_locs=(0, 4),
        )
    )
    topk = torch.arange(16, dtype=torch.int64).view(4, 4)

    _collect_dsv4_prefill_warm_metadata("layer.2.indexer.k_cache", metadata, topk)

    torch.testing.assert_close(
        collector.get("req", "layer.2").compressed_topk_indices,
        topk[3],
    )


def test_consumer_role_does_not_capture_producer_metadata(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_ROLE", "consumer")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    collector = get_unified_kv_warm_page_collector()
    collector.clear()
    metadata = SimpleNamespace(
        unified_kv_prefill_chunk=make_chunk(
            prompt_lens=(4,),
            query_start_locs=(0, 4),
        )
    )

    _collect_dsv4_prefill_warm_metadata(
        "layer.2.indexer.k_cache",
        metadata,
        torch.arange(16, dtype=torch.int64).view(4, 4),
    )

    assert collector.get_request("req") == {}
