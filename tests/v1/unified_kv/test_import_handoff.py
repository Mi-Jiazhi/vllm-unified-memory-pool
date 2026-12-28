# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A producer imports another producer's finished prefill and hands it off."""

from types import SimpleNamespace

import msgspec
import pytest
import torch

from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.kv_connector.unit import utils as connector_utils
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MLAAttentionSpec
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv import config, warm_metadata
from vllm.v1.unified_kv.import_handoff import (
    UKV_IMPORT_HANDOFF_PARAM,
    UKV_IMPORT_PARAM,
    imported_warm_pages,
    is_unified_kv_import,
)

pytestmark = pytest.mark.cpu_test

LAYER = "model.layers.2.attn"
PROMPT = 130


@pytest.fixture
def producer_config(monkeypatch):
    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: config.UnifiedKVConfig(
            enabled=True,
            role="producer",
            conserve_pool=False,
            warm_policy="score_topk",
            warm_page_budget=2,
            resident_page_ratio=-1,
            csa_storage_page_size=16,
        ),
    )


def _producer(engine_id: str, candidates: dict):
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    return SimpleNamespace(
        engine_id=engine_id,
        kv_cache_config=KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec([LAYER], spec)],
        ),
        _unified_kv_warm_candidates=candidates,
        blocks_per_sw=[0],
    )


def _candidate(request_id: str):
    return warm_metadata.UnifiedKVWarmPageCandidate(
        request_id=request_id,
        layer_name=LAYER,
        compressed_topk_indices=torch.tensor([0, 1, 16]),
        storage_page_size=16,
        prompt_logical_pages=3,
    )


def _request(request_id: str, params=None, prompt: int = PROMPT):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt,
        request_generation=0,
        kv_transfer_params=params,
    )


def _source_handoff():
    source = _producer("p2", {"p2-req": {LAYER: _candidate("p2-req")}})
    return NixlBaseConnectorScheduler._build_unified_kv_producer_handoff(
        source, _request("p2-req"), ([1, 2, 3],)
    )


def _import_params(handoff) -> dict:
    return {
        "do_remote_prefill": False,
        "do_remote_decode": True,
        UKV_IMPORT_PARAM: True,
        UKV_IMPORT_HANDOFF_PARAM: msgspec.to_builtins(handoff),
    }


def test_imported_request_hands_off_with_the_source_warm_pages(producer_config):
    source = _source_handoff()
    importer = _producer("p1", {})

    handoff = NixlBaseConnectorScheduler._build_unified_kv_producer_handoff(
        importer, _request("p1-req", _import_params(source)), ([7, 8, 9],)
    )

    assert handoff.request_id == "p1-req"
    assert handoff.warm_pages_by_layer[LAYER] == source.warm_pages_by_layer[LAYER]
    assert handoff.remote_owner_by_layer[LAYER] == "p1"


def test_local_request_still_needs_candidates(producer_config):
    with pytest.raises(RuntimeError, match="Missing Unified KV warm candidates"):
        NixlBaseConnectorScheduler._build_unified_kv_producer_handoff(
            _producer("p1", {}), _request("p1-req", {}), ([7, 8, 9],)
        )


def _geometry():
    return SimpleNamespace(
        partial_layers=frozenset({LAYER}),
        storage_page_size_by_layer={LAYER: 16},
        logical_page_count_by_layer=lambda num_tokens: {LAYER: -(-num_tokens // 64)},
    )


def _wire(**overrides) -> dict:
    handoff = {
        "request_id": "p2-req",
        "warm_pages_by_layer": {LAYER: [0, 2]},
        "logical_page_count_by_layer": {LAYER: 3},
        "storage_page_size_by_layer": {LAYER: 16},
        "remote_owner_by_layer": {LAYER: "p2"},
        "transfer_mode_by_layer": {LAYER: "partial"},
    }
    handoff.update(overrides)
    return {UKV_IMPORT_PARAM: True, UKV_IMPORT_HANDOFF_PARAM: handoff}


def test_valid_source_handoff():
    warm = imported_warm_pages(_wire(), _geometry(), PROMPT)
    assert warm[LAYER].tolist() == [0, 2]


@pytest.mark.parametrize(
    ("params", "prompt", "match"),
    [
        ({UKV_IMPORT_PARAM: True}, PROMPT, "has no"),
        (_wire(warm_pages_by_layer={}), PROMPT, "no warm pages"),
        (_wire(), 200, "expected 4"),
        (_wire(storage_page_size_by_layer={LAYER: 64}), PROMPT, "page size"),
        (_wire(warm_pages_by_layer={LAYER: [3]}), PROMPT, "out of range"),
    ],
)
def test_mismatched_source_handoff_is_rejected(params, prompt, match):
    with pytest.raises(ValueError, match=match):
        imported_warm_pages(params, _geometry(), prompt)


def test_import_flag():
    assert is_unified_kv_import({UKV_IMPORT_PARAM: True})
    assert not is_unified_kv_import({"do_remote_decode": True})
    assert not is_unified_kv_import(None)


@pytest.mark.parametrize("imported", [False, True])
def test_final_chunk_hooks_skip_imported_requests(imported):
    params = {"do_remote_decode": True, UKV_IMPORT_PARAM: imported}
    request = SimpleNamespace(
        num_computed_tokens=PROMPT - 1,
        num_prompt_tokens=PROMPT,
        kv_transfer_params=params,
        max_tokens=1,
    )
    assert Scheduler._runs_final_producer_chunk(request, 1) is not imported


@pytest.mark.parametrize("imported", [False, True])
def test_imported_request_needs_no_handoff(imported):
    scheduler = SimpleNamespace(
        unified_kv_require_handoff=True,
        _has_unified_kv_partial_policy=lambda: True,
    )
    request = SimpleNamespace(
        kv_transfer_params={"do_remote_decode": True, UKV_IMPORT_PARAM: imported}
    )
    assert Scheduler._requires_unified_kv_handoff(scheduler, request) is not imported


def test_invalid_import_fails_only_that_request():
    scheduler = create_scheduler()
    scheduler._import_geometry = _geometry()
    good, bad = create_requests(num_requests=2, num_tokens=PROMPT, max_tokens=1)
    good.kv_transfer_params = _wire()
    bad.kv_transfer_params = _wire(warm_pages_by_layer={LAYER: [9]})
    scheduler.add_request(good)
    scheduler.add_request(bad)
    errors: list[str] = []

    assert not scheduler._reject_invalid_unified_kv_import(good, errors)
    assert scheduler._reject_invalid_unified_kv_import(bad, errors)

    assert errors == [bad.request_id]
    assert bad.status == RequestStatus.FINISHED_ERROR
    assert good.status == RequestStatus.WAITING


def test_import_is_not_held_behind_a_running_prefill():
    """A long prefill spends every step's budget; an import still starts its
    transfer at once and computes its last token next to the prefill."""
    vllm_config = connector_utils.create_vllm_config(max_num_batched_tokens=64)
    vllm_config.scheduler_config.async_scheduling = False
    scheduler = connector_utils.create_scheduler(vllm_config)
    scheduler._import_geometry = _geometry()
    block_size = vllm_config.cache_config.block_size
    prefill = connector_utils.create_request(num_tokens=640, block_size=block_size)
    scheduler.add_request(prefill)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {prefill.request_id: 64}
    scheduler.update_from_output(
        output, connector_utils.create_model_runner_output([prefill])
    )

    imported = connector_utils.create_request(
        num_tokens=PROMPT, block_size=block_size, do_remote_prefill=True
    )
    imported.kv_transfer_params.update(
        _wire(), remote_block_ids=[imported.kv_transfer_params["remote_block_ids"]]
    )
    scheduler.add_request(imported)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {prefill.request_id: 64}
    assert imported.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(
        output,
        connector_utils.create_model_runner_output(
            [prefill], finished_recving={imported.request_id}
        ),
    )

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {
        prefill.request_id: 63,
        imported.request_id: 1,
    }
