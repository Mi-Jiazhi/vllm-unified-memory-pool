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
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(
            conserve_pool=True,
            split_attention_enabled=True,
            csa_storage_page_size=16,
            # Worker placement sizes the workspace from this, and the registry
            # reads it here rather than from the environment so that the
            # memory reservation can be told the same number.
            staging_partitions=4,
            staging_units=0,
        ),
    )
    recorded = {}

    def record(session, *, storage_block_size, device, **kwargs):
        recorded.update(kwargs, session=session, device=device)
        raise RuntimeError("stop after recording the ledger choice")

    monkeypatch.setattr(staging_registry, "_create_pending_remap_coordinator", record)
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


@pytest.fixture
def token_buffer_consumer(monkeypatch):
    from vllm.v1.unified_kv import token_buffer as tb_module
    from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

    for name, value in {
        "UNIFIED_KV": "1",
        "UNIFIED_KV_ROLE": "consumer",
        "UNIFIED_KV_PEER_FETCH": "1",
        "UNIFIED_KV_PAGE_PLACEMENT": "worker",
        "UNIFIED_KV_WARM_POLICY": "score_topk",
        "UNIFIED_KV_CONSERVE_POOL": "0",
        "UNIFIED_KV_TOKEN_BUFFER_SLOTS": "128",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(tb_module, "_LAYER_ORDINALS", {})
    reset_unified_kv_config_cache()
    yield tb_module
    reset_unified_kv_config_cache()


def _register_worker_placement(groups, caches):
    return register_csa_staging_providers(
        csa_groups=groups,
        kv_caches=caches,
        connector=_Connector(),
        max_model_len=4096,
        index_topk=64,
        staging_max_bytes=512 * 1024 * 1024,
        retention_enabled=False,
        worker_page_placement=True,
    )


def test_token_buffer_orders_sparse_mla_layers_at_registration(
    token_buffer_consumer,
):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    main = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
    )
    names = [f"model.layers.{layer}.self_attn.attn" for layer in range(3)]
    groups = [_group([name], main, 1 + i) for i, name in enumerate(names)]
    caches = {name: torch.zeros((8, 64, 656), dtype=torch.uint8) for name in names}

    assert _register_worker_placement(groups, caches) == 3
    assert token_buffer_consumer.token_buffer_layer_names() == names
    # Re-registration (profiling, warmup) keeps the ordinals.
    clear_staging_providers()
    _register_worker_placement(groups[::-1], caches)
    assert token_buffer_consumer.token_buffer_layer_names() == names


def test_token_buffer_leaves_deepseek_v4_layers_to_model_construction(
    token_buffer_consumer,
):
    c4a = _Spec(4, 16)
    groups = [_group(["layer.0"], c4a, 3), _group(["layer.1"], c4a, 4)]
    caches = {
        name: torch.zeros((64, 16, 584), dtype=torch.uint8)
        for name in ("layer.0", "layer.1")
    }
    assert _register_worker_placement(groups, caches) == 2
    assert token_buffer_consumer.num_token_buffer_layers() == 0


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


@pytest.mark.parametrize(
    "configured,max_num_batched_tokens,num_speculative_tokens,expected",
    [
        # CUDA graph padding (115 -> 120) is not counted.
        (0, 8192, 0, 115),
        (48, 8192, 0, 48),
        # The token budget caps the batch: 160 tokens of 2 rows each.
        (0, 160, 1, 80),
    ],
)
def test_staging_decode_rows_follow_max_num_seqs_unless_set(
    monkeypatch, configured, max_num_batched_tokens, num_speculative_tokens, expected
):
    from vllm.v1.unified_kv import config

    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(staging_max_decode_rows=configured),
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=115, max_num_batched_tokens=max_num_batched_tokens
        ),
        num_speculative_tokens=num_speculative_tokens,
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4, *range(8, 129, 8)]
        ),
    )

    assert resolve_staging_decode_rows(vllm_config) == expected


@pytest.fixture
def token_staging(monkeypatch):
    """A consumer configured for token-addressed staging, registering over
    DeepSeek V4 pages. Conservation is off for the registration only: it
    needs a peer-fetch session the geometry does not depend on."""
    from dataclasses import fields

    from vllm.v1.unified_kv import config as config_module
    from vllm.v1.unified_kv import staging_registry, token_buffer

    config = config_module.UnifiedKVConfig(
        enabled=True,
        role="consumer",
        page_placement="worker",
        warm_policy="score_topk",
        peer_fetch_enabled=True,
        eviction_policy="hot",
        hot_max_swaps=4,
        staging_addressing="token",
        csa_storage_page_size=16,
    )
    view = SimpleNamespace(
        **{field.name: getattr(config, field.name) for field in fields(config)}
    )
    view.conserve_pool = False
    view.token_staging = True
    view.token_buffer_enabled = False
    view.archive_transport_enabled = False
    monkeypatch.setattr(config_module, "get_unified_kv_config", lambda env=None: view)
    monkeypatch.setattr(token_buffer, "row_layout_for_spec", lambda spec: (576, 8))
    # _Spec stands in for a sparse main cache; the indexer case is below.
    monkeypatch.setattr(
        staging_registry,
        "is_sparse_main_spec",
        lambda spec: not getattr(spec, "indexer", False),
    )
    return view


def _register_token_staging(max_decode_rows, num_speculative_tokens=0):
    return register_csa_staging_providers(
        csa_groups=[_group(["layer.0"], _Spec(4, 16), 0)],
        kv_caches={"layer.0": torch.zeros((64, 16, 584), dtype=torch.uint8)},
        connector=_Connector(),
        max_model_len=131072,
        index_topk=1024,
        staging_max_bytes=None,
        max_decode_rows=max_decode_rows,
        retention_enabled=False,
        worker_page_placement=True,
        num_speculative_tokens=num_speculative_tokens,
    )


@pytest.mark.parametrize("token", [True, False])
@pytest.mark.parametrize("num_speculative_tokens", [0, 1])
def test_estimate_matches_registration_in_either_addressing(
    token_staging, token, num_speculative_tokens
):
    from vllm.v1.unified_kv.staging_registry import staging_addressing_kwargs

    token_staging.staging_partitions = 2
    if not token:
        token_staging.staging_addressing = "page"
        token_staging.token_staging = False
    assert _register_token_staging(2, num_speculative_tokens) == 1
    arena = get_staging_provider("layer.0").arena
    estimated = estimate_csa_staging_reserved_bytes(
        kv_cache_specs={"layer.0": _Spec(4, 16)},
        max_model_len=131072,
        index_topk=1024,
        staging_max_bytes=None,
        max_decode_rows=2,
        num_speculative_tokens=num_speculative_tokens,
        partitions=token_staging.staging_partitions,
        units=token_staging.staging_units,
        addressing=staging_addressing_kwargs(token_staging),
    )

    query_rows = 1 + num_speculative_tokens
    assert arena.geometry.token_rows == token
    if token:
        # 2 requests x (topk + 15 K) rows, plus a slot of alignment.
        rows = 1024 * query_rows + 60
        assert arena.event_capacity_pages == -(-(2 * rows + 15) // 16)
    else:
        assert arena.event_capacity_pages == 2 * 1024 * query_rows
    assert estimated == arena.total_bytes == 2 * arena.event_capacity_pages * 9792


def test_token_addressing_registers_deepseek_v4_pages_only(token_staging, monkeypatch):
    from vllm.v1.unified_kv import token_buffer

    layout = {False: (576, 8), True: None}
    monkeypatch.setattr(
        token_buffer,
        "row_layout_for_spec",
        lambda spec: layout[getattr(spec, "indexer", False)],
    )
    # A C4 indexer cache registers too but is never staged by the engine.
    indexer = _Spec(4, 16)
    indexer.indexer = True
    clear_staging_providers()
    assert (
        register_csa_staging_providers(
            csa_groups=[
                _group(["layer.0"], _Spec(4, 16), 0),
                _group(["layer.0.indexer"], indexer, 1),
            ],
            kv_caches={
                name: torch.zeros((64, 16, 584), dtype=torch.uint8)
                for name in ("layer.0", "layer.0.indexer")
            },
            connector=_Connector(),
            max_model_len=131072,
            index_topk=1024,
            staging_max_bytes=512 * 1024 * 1024,
            max_decode_rows=8,
            retention_enabled=False,
            worker_page_placement=True,
        )
        == 2
    )
    # (16, 656, 0) MLA page16 also has a copy_mode 9 row engine.
    monkeypatch.setattr(token_buffer, "row_layout_for_spec", lambda spec: (656, 0))
    clear_staging_providers()
    assert _register_token_staging(8) == 1
    # Unsupported token layouts still fail closed.
    monkeypatch.setattr(token_buffer, "row_layout_for_spec", lambda spec: (512, 0))
    clear_staging_providers()
    with pytest.raises(ValueError, match="row-engine page layout"):
        _register_token_staging(8)


def test_estimate_counts_unit_rounding_of_the_worker_workspace():
    def estimate(**partitioning):
        return estimate_csa_staging_reserved_bytes(
            kv_cache_specs={"layer.0": _Spec(4, 16)},
            max_model_len=4096,
            index_topk=8,
            staging_max_bytes=512 * 1024 * 1024,
            max_decode_rows=16,
            **partitioning,
        )

    # Finer units hold the same 8 events of 128 pages; 3 units round up.
    assert estimate(partitions=8, units=16) == estimate(partitions=8) == 1024 * 9792
    assert estimate(partitions=8, units=3) == 1026 * 9792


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
