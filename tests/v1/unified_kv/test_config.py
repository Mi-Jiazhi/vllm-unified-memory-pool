# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.config.vllm import VllmConfig
from vllm.v1.unified_kv.config import (
    UnifiedKVConfig,
    default_prefix_cache_retention_interval,
    drop_consumer_mps_environment,
    get_unified_kv_config,
    use_c4a_bundle_allocator,
    use_packed_region_split,
    use_producer_prefill_window_recycling,
)

pytestmark = pytest.mark.cpu_test

_CONSERVE_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_PEER_FETCH": "1",
    "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
    "UNIFIED_KV_PAGE_PLACEMENT": "worker",
}


def test_archive_defaults_and_explicit_budgets():
    config = get_unified_kv_config({"UNIFIED_KV_CONSERVE_POOL": "0"})
    assert not config.archive_enabled
    assert config.archive_timeout_s == 3.0
    assert config.archive_max_inflight == 1
    assert config.archive_max_blocks == 8192
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_CONSERVE_POOL": "0",
            "UNIFIED_KV_ARCHIVE_ENABLED": "1",
            "UNIFIED_KV_ARCHIVE_TIMEOUT_S": "2.5",
            "UNIFIED_KV_ARCHIVE_MAX_INFLIGHT": "2",
            "UNIFIED_KV_ARCHIVE_MAX_BLOCKS": "1024",
        }
    )
    assert config.archive_enabled
    assert config.archive_timeout_s == 2.5
    assert config.archive_max_inflight == 2
    assert config.archive_max_blocks == 1024


@pytest.mark.parametrize(
    "env,expected",
    [
        ({"UNIFIED_KV_ROLE": "consumer"}, True),
        ({"UNIFIED_KV_ROLE": "producer"}, False),
        ({"UNIFIED_KV_ROLE": "producer", "UNIFIED_KV_PRODUCER_APC": "1"}, True),
        ({"UNIFIED_KV_ROLE": "consumer", "UNIFIED_KV_CONSERVE_POOL": "0"}, False),
        ({"UNIFIED_KV_ROLE": "consumer", "UNIFIED_KV_APC_RESTORE": "0"}, False),
        ({"UNIFIED_KV_ROLE": "producer", "UNIFIED_KV_APC_RESTORE": "1"}, True),
    ],
)
def test_apc_restore_default_follows_role_and_producer_apc(env, expected):
    config = get_unified_kv_config({**_CONSERVE_ENV, **env})
    assert config.apc_restore is expected


def test_apc_restore_timeout_default_and_validation():
    base = {"UNIFIED_KV_CONSERVE_POOL": "0"}
    assert get_unified_kv_config(base).apc_restore_timeout_s == 10.0
    config = get_unified_kv_config({**base, "UNIFIED_KV_APC_RESTORE_TIMEOUT_S": "2.5"})
    assert config.apc_restore_timeout_s == 2.5
    for value in ("0", "-1", "inf", "nan"):
        with pytest.raises(ValueError, match="APC_RESTORE_TIMEOUT_S"):
            get_unified_kv_config({**base, "UNIFIED_KV_APC_RESTORE_TIMEOUT_S": value})


def test_staging_cap_is_unset_unless_configured():
    base = {"UNIFIED_KV_CONSERVE_POOL": "0"}
    config = get_unified_kv_config(base)
    assert config.staging_max_bytes is None
    assert config.staging_max_decode_rows == 0
    config = get_unified_kv_config(
        {**base, "UNIFIED_KV_STAGING_MAX_BYTES": str(640 << 20)}
    )
    assert config.staging_max_bytes == 640 << 20
    for value in ("0", "-1"):
        with pytest.raises(ValueError, match="STAGING_MAX_BYTES"):
            get_unified_kv_config({**base, "UNIFIED_KV_STAGING_MAX_BYTES": value})


def test_swapped_ring_capacity_default_and_validation():
    base = {"UNIFIED_KV_CONSERVE_POOL": "0"}
    assert get_unified_kv_config(base).swapped_ring_capacity == 1 << 23
    config = get_unified_kv_config(
        {**base, "UNIFIED_KV_SWAPPED_RING_CAPACITY": str(1 << 18)}
    )
    assert config.swapped_ring_capacity == 1 << 18
    for value in ("0", "-4", "3", "1000", str(1 << 32)):
        with pytest.raises(ValueError, match="SWAPPED_RING_CAPACITY"):
            get_unified_kv_config({**base, "UNIFIED_KV_SWAPPED_RING_CAPACITY": value})


def test_row_metadata_cap_defaults_to_the_request_table():
    from vllm.v1.unified_kv.peer_fetch import row_metadata_arena_bytes

    base = {"UNIFIED_KV_CONSERVE_POOL": "0"}
    assert get_unified_kv_config(base).row_metadata_max_bytes is None
    for raw, expected in (("0", 0), (str(64 << 20), 64 << 20)):
        config = get_unified_kv_config(
            {**base, "UNIFIED_KV_ROW_METADATA_MAX_BYTES": raw}
        )
        assert config.row_metadata_max_bytes == expected
    with pytest.raises(ValueError, match="ROW_METADATA_MAX_BYTES"):
        get_unified_kv_config({**base, "UNIFIED_KV_ROW_METADATA_MAX_BYTES": "-1"})

    # DSV4 at 256K: 4096 pages x 21 layers per chunk; 64 MiB held 97 requests.
    geometry = dict(max_requests=256, max_pages_per_request=4096, num_layers=21)
    chunk = 4096 * 21 * 8
    assert row_metadata_arena_bytes(None, **geometry) // chunk == 256
    assert row_metadata_arena_bytes(64 << 20, **geometry) // chunk == 97
    assert row_metadata_arena_bytes(0, **geometry) == 0


_STORE_EXPORT_PRODUCER_ENV = {
    "UNIFIED_KV_ROLE": "producer",
    "UNIFIED_KV_PRODUCER_APC": "1",
    "UNIFIED_KV_STORE_EXPORT": "1",
}


@pytest.mark.parametrize(
    "env,scheduler_block_size,expected",
    [
        ({"UNIFIED_KV_ROLE": "producer", "UNIFIED_KV_PRODUCER_APC": "1"}, 256, None),
        (_STORE_EXPORT_PRODUCER_ENV, 256, 4096),
        (_STORE_EXPORT_PRODUCER_ENV, 384, 0),
        (
            {**_STORE_EXPORT_PRODUCER_ENV, "UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS": "0"},
            256,
            None,
        ),
        ({"UNIFIED_KV_ROLE": "consumer", "UNIFIED_KV_STORE_EXPORT": "1"}, 256, None),
    ],
)
def test_store_export_producer_defaults_to_sparse_window_tails(
    env, scheduler_block_size, expected
):
    config = get_unified_kv_config({**_CONSERVE_ENV, **env})
    assert (
        default_prefix_cache_retention_interval(config, scheduler_block_size)
        == expected
    )


def test_store_export_at_handoff_defaults_and_requirements():
    producer = {**_CONSERVE_ENV, **_STORE_EXPORT_PRODUCER_ENV}
    config = get_unified_kv_config(producer)
    # Unset: on wherever the requirements hold, off (not an error) elsewhere.
    assert config.store_export_at_handoff
    off = {**producer, "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF": "0"}
    assert not get_unified_kv_config(off).store_export_at_handoff
    for name in ("UNIFIED_KV_STORE_EXPORT", "UNIFIED_KV_PRODUCER_APC"):
        unmet = {**producer, "UNIFIED_KV_APC_RESTORE": "1", name: "0"}
        assert not get_unified_kv_config(unmet).store_export_at_handoff
    permute = {**producer, "UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1"}
    assert not get_unified_kv_config(permute).store_export_at_handoff
    assert config.store_export_tail_segments == 2
    assert config.store_export_gate_expect_timeout_s == 60.0
    config = get_unified_kv_config(
        {
            **producer,
            "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF": "1",
            "UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS": "-1",
            "UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S": "5",
        }
    )
    assert config.store_export_at_handoff
    assert config.store_export_tail_segments == -1
    assert config.store_export_gate_expect_timeout_s == 5.0

    handoff = {
        **producer,
        "UNIFIED_KV_APC_RESTORE": "1",
        "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF": "1",
    }
    for name in ("UNIFIED_KV_STORE_EXPORT", "UNIFIED_KV_PRODUCER_APC"):
        with pytest.raises(ValueError, match=f"AT_HANDOFF requires {name}$"):
            get_unified_kv_config({**handoff, name: "0"})
    with pytest.raises(ValueError, match="AT_HANDOFF requires .*CONSERVE_POOL"):
        get_unified_kv_config(
            {
                **handoff,
                "UNIFIED_KV_CONSERVE_POOL": "0",
                "UNIFIED_KV_APC_RESTORE": "0",
                "UNIFIED_KV_STORE_EXPORT": "0",
            }
        )
    # The export pins after the scheduler mirrored a permutation.
    assert get_unified_kv_config(
        {**handoff, "UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1"}
    ).producer_c4a_permute
    # Inert on a consumer that shares the producer's environment.
    consumer = get_unified_kv_config(
        {
            **_CONSERVE_ENV,
            "UNIFIED_KV_ROLE": "consumer",
            "UNIFIED_KV_STORE_EXPORT": "1",
            "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF": "1",
        }
    )
    assert consumer.store_export_at_handoff and not consumer.producer_apc


@pytest.mark.parametrize(
    "env,expected",
    [
        ({**_CONSERVE_ENV, "UNIFIED_KV_ROLE": "consumer"}, True),
        ({**_CONSERVE_ENV, "UNIFIED_KV_ROLE": "producer"}, False),
        ({"UNIFIED_KV_ROLE": "consumer", "UNIFIED_KV_CONSERVE_POOL": "0"}, False),
        (
            {
                **_CONSERVE_ENV,
                "UNIFIED_KV_ROLE": "consumer",
                "UNIFIED_KV_ASYNC_TABLE_COMMIT": "0",
            },
            False,
        ),
        (
            {"UNIFIED_KV_CONSERVE_POOL": "0", "UNIFIED_KV_ASYNC_TABLE_COMMIT": "1"},
            True,
        ),
    ],
)
def test_async_table_commit_defaults_to_the_consumer(env, expected):
    assert get_unified_kv_config(env).async_table_commit is expected


@pytest.mark.parametrize(
    "role,extra,dropped",
    [
        ("consumer", {}, True),
        ("producer", {"UNIFIED_KV_PRODUCER_APC": "1"}, False),
        ("consumer", {"UNIFIED_KV_CONSUMER_MPS": "1"}, False),
    ],
)
def test_consumer_drops_the_mps_client_environment(role, extra, dropped):
    mps = {
        "CUDA_MPS_PIPE_DIRECTORY": "/tmp/mps/pipe",
        "CUDA_MPS_LOG_DIRECTORY": "/tmp/mps/log",
    }
    environ = {**_CONSERVE_ENV, "UNIFIED_KV_ROLE": role, **extra, **mps}
    assert drop_consumer_mps_environment(environ) is dropped
    assert (mps.keys() & environ.keys() == set()) is dropped


def test_checkpoint_step_write_config():
    producer = {**_CONSERVE_ENV, **_STORE_EXPORT_PRODUCER_ENV}
    # Unset: on wherever the requirements hold, off (not an error) elsewhere.
    assert get_unified_kv_config(producer).store_checkpoint_step_write
    for name in ("UNIFIED_KV_STORE_EXPORT", "UNIFIED_KV_PRODUCER_APC"):
        config = get_unified_kv_config(
            {**producer, "UNIFIED_KV_APC_RESTORE": "1", name: "0"}
        )
        assert not config.store_checkpoint_step_write
    consumer = get_unified_kv_config(
        {**_CONSERVE_ENV, "UNIFIED_KV_ROLE": "consumer", "UNIFIED_KV_STORE_EXPORT": "1"}
    )
    assert not consumer.store_checkpoint_step_write
    off = {**producer, "UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE": "0"}
    assert not get_unified_kv_config(off).store_checkpoint_step_write
    step_write = {
        **producer,
        "UNIFIED_KV_APC_RESTORE": "1",
        "UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE": "1",
    }
    config = get_unified_kv_config(step_write)
    assert config.store_checkpoint_step_write
    assert config.store_export_at_handoff
    for name in ("UNIFIED_KV_STORE_EXPORT", "UNIFIED_KV_PRODUCER_APC"):
        with pytest.raises(ValueError, match=f"STEP_WRITE requires {name}$"):
            get_unified_kv_config({**step_write, name: "0"})
    with pytest.raises(ValueError, match="STEP_WRITE requires .*CONSERVE_POOL"):
        get_unified_kv_config(
            {
                **step_write,
                "UNIFIED_KV_CONSERVE_POOL": "0",
                "UNIFIED_KV_APC_RESTORE": "0",
                "UNIFIED_KV_STORE_EXPORT": "0",
            }
        )
    # Inert on a consumer that shares the producer's environment.
    consumer = get_unified_kv_config(
        {
            **_CONSERVE_ENV,
            "UNIFIED_KV_ROLE": "consumer",
            "UNIFIED_KV_STORE_EXPORT": "1",
            "UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE": "1",
        }
    )
    assert consumer.store_checkpoint_step_write and not consumer.producer_apc


@pytest.mark.parametrize("value", ["0", "-1", "300", "301", "nan", "inf"])
def test_store_export_gate_timeout_stays_below_the_binding_deadline(value):
    with pytest.raises(ValueError, match="GATE_EXPECT_TIMEOUT_S"):
        get_unified_kv_config(
            {
                "UNIFIED_KV_CONSERVE_POOL": "0",
                "UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S": value,
            }
        )


@pytest.mark.parametrize("value", ["-2", "x"])
def test_store_export_tail_segments_validation(value):
    with pytest.raises(ValueError, match="TAIL_SEGMENTS"):
        get_unified_kv_config(
            {
                "UNIFIED_KV_CONSERVE_POOL": "0",
                "UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS": value,
            }
        )


def test_explicit_apc_restore_requires_conservation():
    with pytest.raises(ValueError, match="UNIFIED_KV_APC_RESTORE"):
        get_unified_kv_config(
            {
                **_CONSERVE_ENV,
                "UNIFIED_KV_ROLE": "consumer",
                "UNIFIED_KV_CONSERVE_POOL": "0",
                "UNIFIED_KV_APC_RESTORE": "1",
            }
        )


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-1"])
def test_archive_timeout_must_be_finite_and_positive(value):
    with pytest.raises(ValueError, match="ARCHIVE_TIMEOUT_S"):
        get_unified_kv_config(
            {
                "UNIFIED_KV_CONSERVE_POOL": "0",
                "UNIFIED_KV_ARCHIVE_TIMEOUT_S": value,
            }
        )


@pytest.mark.parametrize("name", ["MAX_INFLIGHT", "MAX_BLOCKS"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_archive_budgets_must_be_positive(name, value):
    with pytest.raises(ValueError):
        get_unified_kv_config(
            {
                "UNIFIED_KV_CONSERVE_POOL": "0",
                f"UNIFIED_KV_ARCHIVE_{name}": value,
            }
        )


def test_default_config_disables_unified_kv():
    config = get_unified_kv_config({})

    assert config == UnifiedKVConfig()
    assert not config.enabled
    assert config.warm_policy == "all"
    assert config.page_placement == "scheduler"
    assert config.resident_page_ratio == 0.4
    assert config.csa_storage_page_size == 64
    assert config.csa_main_block_size == 256
    assert not config.require_handoff
    assert not config.record_runtime_metrics
    assert not config.uses_partial_warm_policy
    assert not config.requires_piecewise_cudagraph


def test_parse_enabled_consumer_dry_run_config():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": "consumer",
            "UNIFIED_KV_WARM_POLICY": "recent",
            "UNIFIED_KV_WARM_PAGE_BUDGET": "8",
            "UNIFIED_KV_STRIDE": "4",
            "UNIFIED_KV_DRY_RUN": "true",
            "UNIFIED_KV_REQUIRE_HANDOFF": "true",
        }
    )

    assert config.enabled
    assert config.role == "consumer"
    assert config.warm_policy == "recent"
    assert config.warm_page_budget == 8
    assert config.stride == 4
    assert config.dry_run
    assert config.require_handoff
    assert config.csa_storage_page_size == 64
    assert config.uses_partial_warm_policy
    # forward_mqa carries an unconditional eager break by default, so decode
    # keeps FULL_AND_PIECEWISE capture.
    assert not config.requires_piecewise_cudagraph
    assert not use_producer_prefill_window_recycling(config)


def test_window_local_recycling_is_producer_prefill_only():
    producer = UnifiedKVConfig(
        enabled=True,
        role="producer",
        c4a_bundle_layout=True,
        producer_region_split=True,
    )
    consumer = UnifiedKVConfig(
        enabled=True,
        role="consumer",
        c4a_bundle_layout=True,
    )
    auto = UnifiedKVConfig(enabled=True, role="auto", c4a_bundle_layout=True)

    assert use_producer_prefill_window_recycling(producer)
    assert not use_producer_prefill_window_recycling(consumer)
    assert not use_producer_prefill_window_recycling(auto)


@pytest.mark.parametrize("role", ["producer", "consumer"])
def test_unified_kv_enables_split_regions_by_default(role: str):
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": role,
        }
    )

    assert config.c4a_bundle_layout
    assert config.producer_region_split
    assert config.producer_bundle_alloc
    assert use_packed_region_split(config)
    assert use_c4a_bundle_allocator(config)


def test_producer_split_region_diagnostic_opt_out():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": "producer",
            "UNIFIED_KV_PRODUCER_REGION_SPLIT": "0",
        }
    )

    assert not use_packed_region_split(config)
    # The allocator half remains independently enabled for diagnosis.
    assert use_c4a_bundle_allocator(config)


def test_producer_window_recycling_follows_region_split_switch():
    producer = UnifiedKVConfig(
        enabled=True,
        role="producer",
        c4a_bundle_layout=True,
        producer_region_split=False,
    )

    assert not use_producer_prefill_window_recycling(producer)


def test_parse_full_cudagraph_decode_opt_out():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "recent",
            "UNIFIED_KV_FULL_CUDAGRAPH_DECODE": "0",
        }
    )

    assert config.uses_partial_warm_policy
    assert not config.full_cudagraph_decode
    assert config.requires_piecewise_cudagraph


def test_parse_worker_page_placement_and_resident_ratio():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_PAGE_PLACEMENT": "worker",
            "UNIFIED_KV_RESIDENT_PAGE_RATIO": "0.25",
            "UNIFIED_KV_WARM_POLICY": "recent",
        }
    )

    assert config.worker_page_placement
    assert config.resident_pages(10) == 3


@pytest.mark.parametrize("value", ["0", "-0.1", "1.1", "-2", "nan", "invalid"])
def test_invalid_resident_page_ratio_raises(value: str):
    with pytest.raises(ValueError, match="UNIFIED_KV_RESIDENT_PAGE_RATIO"):
        get_unified_kv_config({"UNIFIED_KV_RESIDENT_PAGE_RATIO": value})


def test_minus_one_ratio_selects_legacy_fixed_budget():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "recent",
            "UNIFIED_KV_RESIDENT_PAGE_RATIO": "-1",
            "UNIFIED_KV_WARM_PAGE_BUDGET": "3",
        }
    )
    assert config.resident_pages(10) == 3

    unlimited = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "recent",
            "UNIFIED_KV_RESIDENT_PAGE_RATIO": "-1",
        }
    )
    assert unlimited.resident_pages(10) == 10


def test_worker_page_placement_rejects_retention():
    with pytest.raises(ValueError, match="incompatible with retained-page"):
        get_unified_kv_config(
            {
                "UNIFIED_KV_PAGE_PLACEMENT": "worker",
                "UNIFIED_KV_RETAINED_PAGE_BUDGET": "1",
            }
        )


def test_resident_page_ratio_is_bypassed_by_all_policy():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "all",
            "UNIFIED_KV_RESIDENT_PAGE_RATIO": "0.1",
        }
    )
    assert config.resident_pages(11) == 11


def test_resident_page_ratio_overrides_fixed_budget():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "recent",
            "UNIFIED_KV_RESIDENT_PAGE_RATIO": "0.5",
            "UNIFIED_KV_WARM_PAGE_BUDGET": "3",
        }
    )
    assert config.resident_pages(10) == 5


def test_parse_retained_budget_and_ttl():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV_RETAINED_PAGE_BUDGET": "7",
            "UNIFIED_KV_RETAINED_TTL_EVENTS": "11",
        }
    )

    assert config.retained_page_budget == 7
    assert config.retained_ttl_events == 11


def test_parse_runtime_metrics_flag():
    config = get_unified_kv_config({"UNIFIED_KV_RECORD_RUNTIME_METRICS": "1"})
    assert config.record_runtime_metrics


def test_replacement_is_disabled_by_default():
    config = get_unified_kv_config({})

    assert not config.replacement_enabled
    assert config.replacement_scratch_pages == 0


def test_conservation_requires_explicit_runtime_role_and_peer_fetch():
    with pytest.raises(ValueError, match="explicit producer or consumer role"):
        get_unified_kv_config(
            {
                "UNIFIED_KV": "1",
                "UNIFIED_KV_CONSERVE_POOL": "1",
            }
        )

    with pytest.raises(ValueError, match="UNIFIED_KV_PEER_FETCH"):
        get_unified_kv_config(
            {
                "UNIFIED_KV": "1",
                "UNIFIED_KV_ROLE": "consumer",
                "UNIFIED_KV_CONSERVE_POOL": "1",
                "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
                "UNIFIED_KV_PAGE_PLACEMENT": "worker",
            }
        )


def test_conservation_accepts_default_page_and_rejects_bad_capacity():
    # Whether layers own their KV cache group is checked on the final groups
    # (check_conserve_pool_groups); DeepSeek V3.2's native 64-token pages do.
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": "producer",
            "UNIFIED_KV_PEER_FETCH": "1",
            "UNIFIED_KV_CONSERVE_POOL": "1",
            "UNIFIED_KV_PAGE_PLACEMENT": "worker",
        }
    )
    assert config.conserve_pool
    assert config.csa_storage_page_size == 64

    with pytest.raises(ValueError, match="entries_per_desc"):
        get_unified_kv_config(
            {
                "UNIFIED_KV": "1",
                "UNIFIED_KV_ROLE": "producer",
                "UNIFIED_KV_PEER_FETCH": "1",
                "UNIFIED_KV_CONSERVE_POOL": "1",
                "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
                "UNIFIED_KV_PAGE_PLACEMENT": "worker",
                "UNIFIED_KV_WRITEBACK_SCRATCH_PAGES": "1",
                "UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC": "2",
            }
        )


def test_conservation_writeback_capacity_defaults_and_legacy_override():
    env = {
        "UNIFIED_KV": "1",
        "UNIFIED_KV_ROLE": "producer",
        "UNIFIED_KV_PEER_FETCH": "1",
        "UNIFIED_KV_CONSERVE_POOL": "1",
        "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
        "UNIFIED_KV_PAGE_PLACEMENT": "worker",
    }
    config = get_unified_kv_config(env)
    assert config.writeback_descriptor_slots == 24
    assert config.writeback_entries_per_desc == 300
    assert config.writeback_scratch_pages == 24 * 300

    config = get_unified_kv_config(
        {
            **env,
            "UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC": "32",
            "UNIFIED_KV_WRITEBACK_SCRATCH_PAGES": "768",
        }
    )
    assert config.writeback_entries_per_desc == 32
    assert config.writeback_scratch_pages == 768


def test_replacement_requires_scratch_pages():
    with pytest.raises(ValueError, match="replacement_scratch_pages"):
        get_unified_kv_config({"UNIFIED_KV_REPLACEMENT_ENABLED": "1"})


def test_parse_disabled_replacement_scratch_budget():
    config = get_unified_kv_config({"UNIFIED_KV_REPLACEMENT_SCRATCH_PAGES": "4"})

    assert not config.replacement_enabled
    assert config.replacement_scratch_pages == 4


@pytest.mark.parametrize(
    "name",
    ["UNIFIED_KV_RETAINED_PAGE_BUDGET", "UNIFIED_KV_RETAINED_TTL_EVENTS"],
)
def test_invalid_retained_policy_values_raise(name):
    with pytest.raises(ValueError, match=name):
        get_unified_kv_config({name: "-1"})


@pytest.mark.parametrize(
    ("storage_page_size", "main_block_size"),
    [(16, 64), (32, 128), (64, 256)],
)
def test_parse_supported_csa_storage_page_sizes(
    storage_page_size: int,
    main_block_size: int,
):
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": str(storage_page_size),
        }
    )

    assert config.csa_storage_page_size == storage_page_size
    assert config.csa_main_block_size == main_block_size


@pytest.mark.parametrize("value", ["0", "8", "48", "128", "invalid"])
def test_invalid_csa_storage_page_size_raises_clear_error(value: str):
    with pytest.raises(ValueError, match="UNIFIED_KV_CSA_STORAGE_PAGE_SIZE"):
        get_unified_kv_config(
            {
                "UNIFIED_KV": "1",
                "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": value,
            }
        )


@pytest.mark.parametrize("storage_page_size", ["16", "32"])
def test_non_default_csa_storage_page_size_requires_unified_kv(
    storage_page_size: str,
):
    with pytest.raises(ValueError, match="requires UNIFIED_KV=1"):
        get_unified_kv_config(
            {
                "UNIFIED_KV": "0",
                "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": storage_page_size,
            }
        )


def test_disabled_unified_kv_accepts_explicit_default_storage_page_size():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "0",
            "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "64",
        }
    )

    assert config == UnifiedKVConfig()


def test_direct_config_construction_rejects_disabled_page16():
    with pytest.raises(ValueError, match="requires UNIFIED_KV=1"):
        UnifiedKVConfig(enabled=False, csa_storage_page_size=16)


def _platform(monkeypatch: pytest.MonkeyPatch, *, rocm: bool, xpu: bool):
    platform = SimpleNamespace(
        is_rocm=lambda: rocm,
        is_xpu=lambda: xpu,
    )
    monkeypatch.setattr("vllm.platforms.current_platform", platform)
    return platform


@pytest.mark.parametrize("storage_page_size", [16, 32])
def test_csa_storage_page_size_fails_closed_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
    storage_page_size: int,
):
    _platform(monkeypatch, rocm=True, xpu=False)

    with pytest.raises(ValueError, match="only supported on NVIDIA CUDA"):
        UnifiedKVConfig(enabled=True, csa_storage_page_size=storage_page_size)


@pytest.mark.parametrize("storage_page_size", [16, 32])
def test_csa_storage_page_size_fails_closed_on_xpu(
    monkeypatch: pytest.MonkeyPatch,
    storage_page_size: int,
):
    _platform(monkeypatch, rocm=False, xpu=True)

    with pytest.raises(ValueError, match="only supported on NVIDIA CUDA"):
        UnifiedKVConfig(enabled=True, csa_storage_page_size=storage_page_size)


def test_csa_storage_page_size_64_allowed_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
):
    _platform(monkeypatch, rocm=True, xpu=False)

    config = UnifiedKVConfig(enabled=True, csa_storage_page_size=64)
    assert config.csa_storage_page_size == 64


def test_csa_storage_page_size_allowed_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
):
    _platform(monkeypatch, rocm=False, xpu=False)

    config = UnifiedKVConfig(enabled=True, csa_storage_page_size=16)
    assert config.csa_storage_page_size == 16


def test_invalid_policy_raises_clear_error():
    with pytest.raises(ValueError, match="UNIFIED_KV_WARM_POLICY"):
        get_unified_kv_config({"UNIFIED_KV_WARM_POLICY": "invalid"})


def test_invalid_role_raises_clear_error():
    with pytest.raises(ValueError, match="UNIFIED_KV_ROLE"):
        get_unified_kv_config({"UNIFIED_KV_ROLE": "decoder"})


def test_invalid_boolean_raises_clear_error():
    with pytest.raises(ValueError, match="UNIFIED_KV"):
        get_unified_kv_config({"UNIFIED_KV": "maybe"})


def test_invalid_budget_raises_clear_error():
    with pytest.raises(ValueError, match="UNIFIED_KV_WARM_PAGE_BUDGET"):
        get_unified_kv_config({"UNIFIED_KV_WARM_PAGE_BUDGET": "-1"})


_HOT_CONSUMER_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_CONSERVE_POOL": "0",
    "UNIFIED_KV_ROLE": "consumer",
    "UNIFIED_KV_PAGE_PLACEMENT": "worker",
    "UNIFIED_KV_EVICTION_POLICY": "hot",
}


def test_eviction_policy_defaults_to_lru():
    config = get_unified_kv_config({"UNIFIED_KV_CONSERVE_POOL": "0"})
    assert config.eviction_policy == "lru"
    assert config.hot_decay == 0.7
    assert config.hot_max_swaps == 4
    assert config.hot_threshold_mode == "relative"
    assert config.hot_threshold == 1.5
    assert config.hot_evict_selected
    assert config.worker_lru_kwargs()["eviction_policy"] == "lru"


def test_parse_hot_eviction_policy():
    config = get_unified_kv_config(
        {
            **_HOT_CONSUMER_ENV,
            "UNIFIED_KV_HOT_DECAY": "0.5",
            "UNIFIED_KV_HOT_MAX_SWAPS": "0",
            "UNIFIED_KV_HOT_THRESHOLD_MODE": "Absolute",
            "UNIFIED_KV_HOT_THRESHOLD": "10",
            "UNIFIED_KV_HOT_EVICT_SELECTED": "0",
        }
    )
    assert config.worker_lru_kwargs() == {
        "eviction_policy": "hot",
        "hot_decay": 0.5,
        "hot_max_swaps": 0,
        "hot_threshold_mode": "absolute",
        "hot_threshold": 10.0,
        "hot_evict_selected": False,
    }


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"UNIFIED_KV_EVICTION_POLICY": "lfu"}, "UNIFIED_KV_EVICTION_POLICY"),
        ({"UNIFIED_KV_HOT_THRESHOLD_MODE": "ratio"}, "UNIFIED_KV_HOT_THRESHOLD_MODE"),
        ({"UNIFIED_KV_HOT_DECAY": "1"}, "UNIFIED_KV_HOT_DECAY"),
        ({"UNIFIED_KV_HOT_DECAY": "0"}, "UNIFIED_KV_HOT_DECAY"),
        ({"UNIFIED_KV_HOT_DECAY": "nan"}, "UNIFIED_KV_HOT_DECAY"),
        ({"UNIFIED_KV_HOT_MAX_SWAPS": "-1"}, "UNIFIED_KV_HOT_MAX_SWAPS"),
        ({"UNIFIED_KV_HOT_THRESHOLD": "0.9"}, "UNIFIED_KV_HOT_THRESHOLD"),
        ({"UNIFIED_KV_HOT_THRESHOLD": "inf"}, "UNIFIED_KV_HOT_THRESHOLD"),
        (
            {
                "UNIFIED_KV_HOT_THRESHOLD_MODE": "absolute",
                "UNIFIED_KV_HOT_THRESHOLD": "0",
            },
            "UNIFIED_KV_HOT_THRESHOLD",
        ),
        ({"UNIFIED_KV_PAGE_PLACEMENT": "scheduler"}, "worker page placement"),
        ({"UNIFIED_KV": "0"}, "requires UNIFIED_KV=1"),
    ],
)
def test_invalid_hot_eviction_policy_raises(overrides, match):
    with pytest.raises(ValueError, match=match):
        get_unified_kv_config({**_HOT_CONSUMER_ENV, **overrides})


_TOKEN_BUFFER_CONSUMER_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_ROLE": "consumer",
    "UNIFIED_KV_PAGE_PLACEMENT": "worker",
    "UNIFIED_KV_PEER_FETCH": "1",
    "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
    "UNIFIED_KV_WARM_POLICY": "score_topk",
    "UNIFIED_KV_TOKEN_BUFFER_SLOTS": "128",
}


def test_token_buffer_defaults_to_disabled():
    config = get_unified_kv_config({"UNIFIED_KV_CONSERVE_POOL": "0"})
    assert config.token_buffer_slots == 0
    assert config.token_buffer_policy == "lru"
    assert config.token_buffer_decay == 0.7
    assert not config.token_buffer_enabled
    assert config.token_buffer_blocks_per_request == 0


def test_parse_token_buffer():
    config = get_unified_kv_config(
        {
            **_TOKEN_BUFFER_CONSUMER_ENV,
            "UNIFIED_KV_TOKEN_BUFFER_POLICY": "LRFU",
            "UNIFIED_KV_TOKEN_BUFFER_DECAY": "0.5",
        }
    )
    assert config.token_buffer_enabled
    assert config.token_buffer_slots == 128
    assert config.token_buffer_policy == "lrfu"
    assert config.token_buffer_decay == 0.5
    assert config.token_buffer_blocks_per_request == 8
    assert config.token_buffer_min_batch == 0
    config = get_unified_kv_config(
        {**_TOKEN_BUFFER_CONSUMER_ENV, "UNIFIED_KV_TOKEN_BUFFER_MIN_BATCH": "64"}
    )
    assert config.token_buffer_min_batch == 64


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"UNIFIED_KV_TOKEN_BUFFER_SLOTS": "-16"}, "UNIFIED_KV_TOKEN_BUFFER_SLOTS"),
        ({"UNIFIED_KV_TOKEN_BUFFER_SLOTS": "24"}, "multiple"),
        ({"UNIFIED_KV_TOKEN_BUFFER_SLOTS": "2048"}, "<= 1024"),
        ({"UNIFIED_KV_TOKEN_BUFFER_POLICY": "lfu"}, "UNIFIED_KV_TOKEN_BUFFER_POLICY"),
        ({"UNIFIED_KV_TOKEN_BUFFER_DECAY": "1"}, "UNIFIED_KV_TOKEN_BUFFER_DECAY"),
        (
            {"UNIFIED_KV_TOKEN_BUFFER_MIN_BATCH": "-1"},
            "UNIFIED_KV_TOKEN_BUFFER_MIN_BATCH",
        ),
        ({"UNIFIED_KV_WARM_POLICY": "all"}, "partial warm policy"),
        ({"UNIFIED_KV_PAGE_PLACEMENT": "scheduler"}, "worker page placement"),
        ({"UNIFIED_KV_PEER_FETCH": "0"}, "UNIFIED_KV_PEER_FETCH=1"),
        ({"UNIFIED_KV_C4A_BUNDLE_LAYOUT": "0"}, "BUNDLE_LAYOUT"),
    ],
)
def test_invalid_token_buffer_raises(overrides, match):
    env = {**_TOKEN_BUFFER_CONSUMER_ENV, **overrides}
    if env["UNIFIED_KV_PEER_FETCH"] == "0" or env["UNIFIED_KV_PAGE_PLACEMENT"] != (
        "worker"
    ):
        env["UNIFIED_KV_CONSERVE_POOL"] = "0"
    with pytest.raises(ValueError, match=match):
        get_unified_kv_config(env)


def test_token_buffer_accepts_the_default_64_token_page():
    # Whether partial layers own their groups at this page (DeepSeek V3.2
    # does, DeepSeek V4 does not) is checked on the final KV cache groups.
    env = {**_TOKEN_BUFFER_CONSUMER_ENV, "UNIFIED_KV_TOKEN_BUFFER_SLOTS": "256"}
    del env["UNIFIED_KV_CSA_STORAGE_PAGE_SIZE"]
    config = get_unified_kv_config(env)
    assert config.csa_storage_page_size == 64
    assert config.token_buffer_enabled
    assert config.token_buffer_blocks_per_request == 4
    with pytest.raises(ValueError, match="multiple"):
        get_unified_kv_config({**env, "UNIFIED_KV_TOKEN_BUFFER_SLOTS": "96"})


def test_token_buffer_is_inert_on_producer():
    config = get_unified_kv_config(
        {
            **_TOKEN_BUFFER_CONSUMER_ENV,
            "UNIFIED_KV_ROLE": "producer",
            "UNIFIED_KV_TOKEN_BUFFER_SLOTS": "24",
        }
    )
    assert config.token_buffer_slots == 24
    assert not config.token_buffer_enabled
    assert config.token_buffer_blocks_per_request == 0


_TOKEN_STAGING_CONSUMER_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_ROLE": "consumer",
    "UNIFIED_KV_PAGE_PLACEMENT": "worker",
    "UNIFIED_KV_PEER_FETCH": "1",
    "UNIFIED_KV_CONSERVE_POOL": "1",
    "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
    "UNIFIED_KV_WARM_POLICY": "score_topk",
    "UNIFIED_KV_EVICTION_POLICY": "hot",
    "UNIFIED_KV_STAGING_ADDRESSING": "token",
}


def test_staging_addressing_defaults_to_auto():
    config = get_unified_kv_config({"UNIFIED_KV_CONSERVE_POOL": "0"})
    assert config.staging_addressing == "auto"
    assert not config.token_staging
    assert not config.eviction_policy_explicit
    assert config.peer_fetch_copy_mode == 9
    assert "token_staging" not in config.worker_lru_kwargs()


_AUTO_STAGING_CONSUMER_ENV = {
    name: value
    for name, value in _TOKEN_STAGING_CONSUMER_ENV.items()
    if name not in ("UNIFIED_KV_EVICTION_POLICY", "UNIFIED_KV_STAGING_ADDRESSING")
}


def _dsv4_c4a_specs(storage_block_size=16):
    import torch

    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    def spec(compress_ratio):
        return MLAAttentionSpec(
            block_size=storage_block_size * compress_ratio,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            compress_ratio=compress_ratio,
            model_version="deepseek_v4",
        )

    return {"layers.2.attn": spec(4), "layers.3.attn": spec(128)}


def _v32_specs(block_size: int = 64):
    import torch

    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    return {
        "layers.0.attn": MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=656,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
        )
    }


def _minimax_m3_specs():
    import torch

    from vllm.v1.kv_cache_interface import BlockSparseAttentionSpec

    return {
        "layers.0.attn": BlockSparseAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        )
    }


@pytest.mark.parametrize(
    ("overrides", "specs", "expected", "missing"),
    [
        ({}, _dsv4_c4a_specs, ("token", "hot"), None),
        (
            {"UNIFIED_KV_EVICTION_POLICY": "hot"},
            _dsv4_c4a_specs,
            ("token", "hot"),
            None,
        ),
        (
            {"UNIFIED_KV_EVICTION_POLICY": "lru"},
            _dsv4_c4a_specs,
            ("page", "lru"),
            "EVICTION_POLICY=hot",
        ),
        (
            {"UNIFIED_KV_PAGE_PLACEMENT": "scheduler", "UNIFIED_KV_CONSERVE_POOL": "0"},
            _dsv4_c4a_specs,
            ("page", "lru"),
            "worker page placement",
        ),
        (
            {"UNIFIED_KV_HOT_MAX_SWAPS": "0"},
            _dsv4_c4a_specs,
            ("page", "lru"),
            "HOT_MAX_SWAPS > 0",
        ),
        (
            {"UNIFIED_KV_PEER_FETCH_COPY_MODE": "6"},
            _dsv4_c4a_specs,
            ("page", "lru"),
            "COPY_MODE=9",
        ),
        (
            {"UNIFIED_KV_PEER_FETCH_USE_TMA": "0"},
            _dsv4_c4a_specs,
            ("page", "lru"),
            "USE_TMA=1",
        ),
        (
            {"UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "32"},
            lambda: _dsv4_c4a_specs(32),
            ("page", "lru"),
            "STORAGE_PAGE_SIZE=16",
        ),
        ({}, _v32_specs, ("page", "lru"), None),
        (
            {"UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16"},
            lambda: _v32_specs(16),
            ("token", "hot"),
            None,
        ),
        ({}, _minimax_m3_specs, ("page", "lru"), None),
    ],
)
def test_auto_staging_addressing_matrix(overrides, specs, expected, missing):
    from vllm.v1.unified_kv.staging_registry import auto_staging_addressing

    config = get_unified_kv_config({**_AUTO_STAGING_CONSUMER_ENV, **overrides})
    addressing, policy, reason = auto_staging_addressing(config, specs().values())

    assert (addressing, policy) == expected
    if missing is None:
        assert reason is None
    else:
        assert missing in reason


def test_auto_staging_addressing_resolves_once_per_process(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.unified_kv import config as config_module
    from vllm.v1.unified_kv import staging_registry

    logger = Mock()
    monkeypatch.setattr(staging_registry, "logger", logger)
    monkeypatch.setattr(
        config_module,
        "_CACHED_CONFIG",
        get_unified_kv_config(_AUTO_STAGING_CONSUMER_ENV),
    )

    staging_registry.resolve_staging_addressing(_dsv4_c4a_specs())
    resolved = get_unified_kv_config()
    assert resolved.staging_addressing == "token"
    assert resolved.eviction_policy == "hot"
    assert resolved.token_staging
    assert resolved.worker_lru_kwargs()["token_staging"] is True
    logger.warning.assert_not_called()
    # Resolved: later readers (the registration) leave it alone.
    staging_registry.resolve_staging_addressing(_v32_specs())
    assert get_unified_kv_config() is resolved


def test_auto_staging_addressing_falls_back_with_a_warning(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.unified_kv import config as config_module
    from vllm.v1.unified_kv import staging_registry

    logger = Mock()
    monkeypatch.setattr(staging_registry, "logger", logger)
    monkeypatch.setattr(
        config_module,
        "_CACHED_CONFIG",
        get_unified_kv_config(
            {**_AUTO_STAGING_CONSUMER_ENV, "UNIFIED_KV_EVICTION_POLICY": "lru"}
        ),
    )

    staging_registry.resolve_staging_addressing(_dsv4_c4a_specs())
    resolved = get_unified_kv_config()
    assert resolved.staging_addressing == "page"
    assert resolved.eviction_policy == "lru"
    assert not resolved.token_staging
    logger.warning.assert_called_once()


def test_auto_staging_addressing_leaves_the_producer_alone(monkeypatch):
    from vllm.v1.unified_kv import config as config_module
    from vllm.v1.unified_kv import staging_registry

    producer = get_unified_kv_config(
        {**_AUTO_STAGING_CONSUMER_ENV, "UNIFIED_KV_ROLE": "producer"}
    )
    monkeypatch.setattr(config_module, "_CACHED_CONFIG", producer)

    staging_registry.resolve_staging_addressing(_dsv4_c4a_specs())
    assert get_unified_kv_config() is producer
    assert producer.staging_addressing == "auto"
    assert producer.eviction_policy == "lru"
    assert not producer.token_staging


def test_parse_token_staging():
    config = get_unified_kv_config(_TOKEN_STAGING_CONSUMER_ENV)
    assert config.staging_addressing == "token"
    assert config.token_staging
    assert config.worker_lru_kwargs()["token_staging"] is True


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"UNIFIED_KV_STAGING_ADDRESSING": "slot"}, "UNIFIED_KV_STAGING_ADDRESSING"),
        ({"UNIFIED_KV_PEER_FETCH_COPY_MODE": "6"}, "COPY_MODE=9"),
        ({"UNIFIED_KV_EVICTION_POLICY": "lru"}, "EVICTION_POLICY=hot"),
        ({"UNIFIED_KV_HOT_MAX_SWAPS": "0"}, "HOT_MAX_SWAPS > 0"),
        ({"UNIFIED_KV_CONSERVE_POOL": "0"}, "CONSERVE_POOL=1"),
        (
            {"UNIFIED_KV_PEER_FETCH": "0", "UNIFIED_KV_CONSERVE_POOL": "0"},
            "UNIFIED_KV_PEER_FETCH=1",
        ),
    ],
)
def test_token_staging_requires_its_prerequisites(overrides, match):
    with pytest.raises(ValueError, match=match):
        get_unified_kv_config({**_TOKEN_STAGING_CONSUMER_ENV, **overrides})


def test_token_staging_is_inert_on_producer():
    config = get_unified_kv_config(
        {
            **_TOKEN_STAGING_CONSUMER_ENV,
            "UNIFIED_KV_ROLE": "producer",
            "UNIFIED_KV_EVICTION_POLICY": "lru",
        }
    )
    assert config.staging_addressing == "token"
    assert not config.token_staging


def test_hot_eviction_policy_is_inert_on_producer():
    config = get_unified_kv_config(
        {
            **_HOT_CONSUMER_ENV,
            "UNIFIED_KV_ROLE": "producer",
            "UNIFIED_KV_PAGE_PLACEMENT": "scheduler",
        }
    )
    assert config.eviction_policy == "hot"


def test_partial_policy_requires_guard_without_dry_run_or_backend_support():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "recent",
        }
    )

    assert config.remote_blocks_require_guard()
    with pytest.raises(RuntimeError, match="partial warm policies"):
        config.validate_runtime_safety()


def test_partial_policy_is_allowed_in_dry_run():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "stride",
            "UNIFIED_KV_DRY_RUN": "1",
        }
    )

    assert not config.remote_blocks_require_guard()
    config.validate_runtime_safety()


def test_partial_policy_is_allowed_with_backend_support():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "score_topk",
        }
    )

    assert not config.remote_blocks_require_guard(backend_supports_remote_blocks=True)
    config.validate_runtime_safety(backend_supports_remote_blocks=True)


def test_all_policy_never_requires_remote_block_guard():
    config = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_WARM_POLICY": "all",
        }
    )

    assert not config.remote_blocks_require_guard()
    assert not config.requires_piecewise_cudagraph
    config.validate_runtime_safety()


def test_partial_policy_keeps_full_cudagraph_with_forward_mqa_break(
    monkeypatch: pytest.MonkeyPatch,
):
    # With the unconditional eager break at forward_mqa, the unified-KV host
    # work never enters a graph, so the decode mode needs no downgrade.
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_WARM_POLICY", "score_topk")

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    VllmConfig._maybe_override_unified_kv_cudagraph_mode(config)

    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


def test_partial_policy_downgrades_when_full_cudagraph_decode_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_WARM_POLICY", "score_topk")
    monkeypatch.setenv("UNIFIED_KV_FULL_CUDAGRAPH_DECODE", "0")

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    VllmConfig._maybe_override_unified_kv_cudagraph_mode(config)

    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE


def test_full_local_policy_keeps_default_full_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_WARM_POLICY", "all")

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    VllmConfig._maybe_override_unified_kv_cudagraph_mode(config)

    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"UNIFIED_KV": "1", "UNIFIED_KV_ROLE": "consumer"}, True),
        ({"UNIFIED_KV": "1", "UNIFIED_KV_ROLE": "producer"}, False),
        (
            {
                "UNIFIED_KV": "1",
                "UNIFIED_KV_ROLE": "consumer",
                "UNIFIED_KV_WARM_POLICY": "all",
            },
            False,
        ),
    ],
)
def test_dsv32_breakable_cudagraph_follows_split_decode(monkeypatch, env, expected):
    import vllm.config.vllm as vllm_config

    for name in ("UNIFIED_KV", "UNIFIED_KV_ROLE", "UNIFIED_KV_WARM_POLICY"):
        monkeypatch.delenv(name, raising=False)
    env = {
        "UNIFIED_KV_PEER_FETCH": "1",
        "UNIFIED_KV_PAGE_PLACEMENT": "worker",
        "UNIFIED_KV_WARM_POLICY": "score_topk",
        **env,
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert vllm_config._unified_kv_split_decode() is expected
