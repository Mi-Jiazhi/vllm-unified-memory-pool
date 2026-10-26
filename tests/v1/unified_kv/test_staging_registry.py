# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.unified_kv.staging import StagingArena, WorkerStagingWorkspace
from vllm.v1.unified_kv.staging_registry import (
    clear_staging_providers,
    estimate_csa_staging_reserved_bytes,
    get_staging_provider,
    has_staging_provider,
    register_csa_staging_providers,
    register_staging_provider,
    release_retained_staging_requests,
    resolve_staging_decode_rows,
)

pytestmark = pytest.mark.cpu_test


class _Spec:
    def __init__(self, compress_ratio, storage_block_size):
        self.compress_ratio = compress_ratio
        self.storage_block_size = storage_block_size
        self.block_size = storage_block_size * compress_ratio
        self.real_page_size_bytes = storage_block_size * 584
        self.page_size_bytes = (
            9792 if storage_block_size == 16 else self.real_page_size_bytes
        )


class _Ticket:
    def wait(self, timeout_s=None):
        pass

    def close(self):
        pass


class _Backend:
    def __init__(self, arena, layer_geometries):
        self.arena = arena
        self.layer_geometries = layer_geometries

    def submit_batch(self, pages):
        return _Ticket()

    def finish_requests(self, finished_req_ids):
        pass


class _Connector:
    def __init__(self, supported=True):
        self.supported = supported
        self.backend = None
        self.candidates = []

    def create_unified_kv_staging_fetch_backend(self, *, arena, layer_geometries):
        if not self.supported:
            return None
        self.backend = _Backend(arena, layer_geometries)
        return self.backend

    def record_unified_kv_staged_candidate(self, candidate):
        self.candidates.append(candidate)


def _group(layer_names, spec, group_id):
    return SimpleNamespace(
        layer_names=layer_names,
        kv_cache_spec=spec,
        kv_cache_group_id=group_id,
    )


@pytest.fixture(autouse=True)
def _clean():
    clear_staging_providers()
    yield
    clear_staging_providers()


def test_registers_only_c4a_layers_over_one_shared_arena():
    c4a = _Spec(4, 16)
    c128a = _Spec(128, 1)
    groups = [
        _group(["layer.0"], c4a, 3),
        _group(["layer.1"], c4a, 4),
        _group(["layer.2"], c128a, 5),
    ]
    caches = {
        name: torch.zeros((64, 16, 584), dtype=torch.uint8)
        for name in ("layer.0", "layer.1", "layer.2")
    }
    connector = _Connector()

    registered = register_csa_staging_providers(
        csa_groups=groups,
        kv_caches=caches,
        connector=connector,
        max_model_len=4096,
        index_topk=8,
        staging_max_bytes=512 * 1024 * 1024,
    )

    assert registered == 2
    assert has_staging_provider("layer.0")
    assert has_staging_provider("layer.1")
    assert not has_staging_provider("layer.2")
    provider0 = get_staging_provider("layer.0")
    provider1 = get_staging_provider("layer.1")
    assert provider0.arena is provider1.arena is connector.backend.arena
    assert isinstance(provider0.arena, StagingArena)
    assert provider0.residency_store is not provider1.residency_store
    assert provider0.residency_store is not None
    assert provider1.residency_store is not None
    assert provider0.namespace_id == 3
    assert provider1.namespace_id == 4
    assert provider0.arena.geometry.page_bytes == 9792
    assert provider0.arena.capacity_pages == provider0.arena.geometry.required_pages
    assert provider0.arena.total_bytes == (
        provider0.arena.geometry.required_pages * 9792
    )
    provider0.record_staged_candidate("candidate")
    assert connector.candidates == ["candidate"]


def test_worker_placement_shares_workspace_without_scheduler_state():
    c4a = _Spec(4, 16)
    groups = [
        _group(["layer.0"], c4a, 3),
        _group(["layer.1"], c4a, 4),
    ]
    caches = {
        name: torch.zeros((64, 16, 584), dtype=torch.uint8)
        for name in ("layer.0", "layer.1")
    }
    connector = _Connector()

    registered = register_csa_staging_providers(
        csa_groups=groups,
        kv_caches=caches,
        connector=connector,
        max_model_len=4096,
        index_topk=8,
        staging_max_bytes=512 * 1024 * 1024,
        replacement_enabled=True,
        replacement_scratch_pages=2,
        command_lookup=lambda identity: identity,
        command_batch_lookup=lambda identities: identities,
        result_sink=lambda result: None,
        retention_enabled=False,
        worker_page_placement=True,
    )

    assert registered == 2
    provider0 = get_staging_provider("layer.0")
    provider1 = get_staging_provider("layer.1")
    assert provider0.arena is provider1.arena is connector.backend.arena
    assert isinstance(provider0.arena, WorkerStagingWorkspace)
    assert provider0.residency_store is None
    assert provider1.residency_store is None
    assert provider0._command_lookup is None
    assert provider0._command_batch_lookup is None
    assert provider0._result_sink is None
    assert provider0._replacement_executor is None
    assert provider0._candidate_sink is None
    provider0.record_staged_candidate("candidate")
    assert connector.candidates == []


def test_conserve_pool_registration_binds_the_native_writeback_ledger(monkeypatch):
    """The conserve path must make the native ledger the resource authority.

    Without this the registration silently falls back to the Python reference
    coordinator, which would allocate the same scratch and descriptor slots the
    native executor owns. The production call site passes no flag of its own, so
    only this assertion keeps the choice from regressing unnoticed.
    """
    from vllm.v1.unified_kv import config, staging_registry

    monkeypatch.setattr(
        config, "get_unified_kv_config",
        lambda: SimpleNamespace(
            conserve_pool=True, split_attention_enabled=True,
            csa_storage_page_size=16,
            # Worker placement sizes the workspace from this, and the registry
            # reads it here rather than from the environment so that the
            # memory reservation can be told the same number.
            staging_partitions=4,
        ),
    )
    recorded = {}

    def record(session, *, storage_block_size, device, **kwargs):
        recorded.update(kwargs, session=session, device=device)
        raise RuntimeError("stop after recording the ledger choice")

    monkeypatch.setattr(
        staging_registry, "_create_pending_remap_coordinator", record
    )
    c4a = _Spec(4, 16)
    groups = [_group(["layer.0"], c4a, 3)]
    caches = {"layer.0": torch.zeros((64, 16, 584), dtype=torch.uint8)}
    session = SimpleNamespace(writeback_scratch_pages=2)

    # The session comes from the fetch backend, which is what production wires.
    class _SessionConnector(_Connector):
        def create_unified_kv_staging_fetch_backend(self, **kwargs):
            backend = super().create_unified_kv_staging_fetch_backend(**kwargs)
            backend.create_peer_fetch_session = lambda *, namespace_id: session
            backend.peer_fetch_request_ids = {}
            return backend

    with pytest.raises(RuntimeError, match="stop after recording"):
        register_csa_staging_providers(
            csa_groups=groups,
            kv_caches=caches,
            connector=_SessionConnector(),
            max_model_len=4096,
            index_topk=8,
            staging_max_bytes=512 * 1024 * 1024,
            replacement_enabled=True,
            replacement_scratch_pages=2,
            retention_enabled=False,
            worker_page_placement=True,
        )

    assert recorded["session"] is session
    assert recorded["native_ledger"] is True


@pytest.mark.parametrize("first_worker_placement", [False, True])
def test_repeated_registration_rejects_placement_mode_mismatch(
    first_worker_placement,
):
    c4a = _Spec(4, 16)
    groups = [_group(["layer.0"], c4a, 0)]
    caches = {
        "layer.0": torch.zeros((64, 16, 584), dtype=torch.uint8),
    }

    register_csa_staging_providers(
        csa_groups=groups,
        kv_caches=caches,
        connector=_Connector(),
        max_model_len=4096,
        index_topk=8,
        staging_max_bytes=512 * 1024 * 1024,
        retention_enabled=not first_worker_placement,
        worker_page_placement=first_worker_placement,
    )

    with pytest.raises(RuntimeError, match="different page-placement mode"):
        register_csa_staging_providers(
            csa_groups=groups,
            kv_caches=caches,
            connector=_Connector(),
            max_model_len=4096,
            index_topk=8,
            staging_max_bytes=512 * 1024 * 1024,
            retention_enabled=first_worker_placement,
            worker_page_placement=not first_worker_placement,
        )


def test_worker_placement_requires_retention_disabled():
    c4a = _Spec(4, 16)
    with pytest.raises(ValueError, match="retention_enabled=False"):
        register_csa_staging_providers(
            csa_groups=[_group(["layer.0"], c4a, 0)],
            kv_caches={
                "layer.0": torch.zeros((64, 16, 584), dtype=torch.uint8),
            },
            connector=_Connector(),
            max_model_len=4096,
            index_topk=8,
            staging_max_bytes=512 * 1024 * 1024,
            worker_page_placement=True,
        )


def test_estimate_csa_staging_bytes_matches_runtime_geometry():
    spec = _Spec(4, 16)
    estimated = estimate_csa_staging_reserved_bytes(
        kv_cache_specs={"layer.0": spec},
        max_model_len=4096,
        index_topk=8,
        staging_max_bytes=512 * 1024 * 1024,
        max_decode_rows=16,
    )

    assert estimated == 128 * 9792


@pytest.mark.parametrize("configured,expected", [(0, 120), (48, 48)])
def test_staging_decode_rows_follow_max_num_seqs_unless_set(
    monkeypatch, configured, expected
):
    from vllm.v1.unified_kv import config

    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(staging_max_decode_rows=configured),
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=115, max_num_batched_tokens=8192),
        num_speculative_tokens=0,
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4, *range(8, 129, 8)]
        ),
    )

    assert resolve_staging_decode_rows(vllm_config) == expected


def test_skips_layer_without_kv_cache_entry():
    c4a = _Spec(4, 16)
    connector = _Connector()
    registered = register_csa_staging_providers(
        csa_groups=[_group(["layer.0", "layer.missing"], c4a, 0)],
        kv_caches={
            "layer.0": torch.zeros((64, 16, 584), dtype=torch.uint8),
        },
        connector=connector,
        max_model_len=4096,
        index_topk=8,
        staging_max_bytes=512 * 1024 * 1024,
    )

    assert registered == 1
    assert has_staging_provider("layer.0")
    assert not has_staging_provider("layer.missing")


def test_unsupported_connector_fails_closed():
    c4a = _Spec(4, 16)
    with pytest.raises(RuntimeError, match="does not provide"):
        register_csa_staging_providers(
            csa_groups=[_group(["layer.0"], c4a, 0)],
            kv_caches={
                "layer.0": torch.zeros((64, 16, 584), dtype=torch.uint8),
            },
            connector=_Connector(supported=False),
            max_model_len=4096,
            index_topk=8,
            staging_max_bytes=512 * 1024 * 1024,
        )


def test_releases_retained_pages_for_finished_requests():
    entry = SimpleNamespace(
        key=SimpleNamespace(
            request_id="finished",
            logical_page_id=2,
            fetch_epoch=7,
        )
    )

    class Provider:
        def __init__(self):
            self.released = []

        def retained_candidates(self):
            return (entry,)

        def release_retained_page(self, request_id, logical_page_id, fetch_epoch):
            self.released.append((request_id, logical_page_id, fetch_epoch))
            return True

    provider = Provider()
    register_staging_provider("layer.0", provider)
    assert release_retained_staging_requests({"finished"}) == 1
    assert provider.released == [("finished", 2, 7)]
    assert release_retained_staging_requests({"other"}) == 0
