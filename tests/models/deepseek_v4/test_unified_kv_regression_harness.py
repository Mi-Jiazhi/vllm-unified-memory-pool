# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.deepseek_v4.run_unified_kv_longbench_v2_regression import (
    build_runtime_summary,
    configure_mode_environment,
    ensure_mode_available,
    resolve_regression_mode,
    validate_runtime_summary,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("mode", ["baseline", "feature", "pd"])
def test_cli_mode_is_resolved(mode: str):
    assert resolve_regression_mode(mode, {}) == mode


def test_environment_mode_is_resolved():
    env = {"UNIFIED_KV_REGRESSION_MODE": "feature"}

    assert resolve_regression_mode(None, env) == "feature"


def test_regression_mode_defaults_to_baseline():
    assert resolve_regression_mode(None, {}) == "baseline"


def test_conflicting_cli_and_environment_modes_fail_closed():
    env = {"UNIFIED_KV_REGRESSION_MODE": "feature"}

    with pytest.raises(ValueError, match="Conflicting regression modes"):
        resolve_regression_mode("baseline", env)


def test_invalid_environment_mode_fails_closed():
    env = {"UNIFIED_KV_REGRESSION_MODE": "typo"}

    with pytest.raises(ValueError, match="Invalid regression mode"):
        resolve_regression_mode(None, env)


def test_baseline_mode_forces_unified_kv_off():
    env = {
        "UNIFIED_KV": "1",
        "UNIFIED_KV_ROLE": "consumer",
        "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
    }

    configure_mode_environment("baseline", env)

    assert env["UNIFIED_KV_REGRESSION_MODE"] == "baseline"
    assert env["UNIFIED_KV"] == "0"
    assert env["UNIFIED_KV_ROLE"] == "auto"
    assert env["UNIFIED_KV_WARM_POLICY"] == "all"
    assert env["UNIFIED_KV_CSA_STORAGE_PAGE_SIZE"] == "64"


def test_feature_mode_forces_page16_full_local_configuration():
    env: dict[str, str] = {}

    configure_mode_environment("feature", env)

    assert env["UNIFIED_KV_REGRESSION_MODE"] == "feature"
    assert env["UNIFIED_KV"] == "1"
    assert env["UNIFIED_KV_ROLE"] == "consumer"
    assert env["UNIFIED_KV_WARM_POLICY"] == "all"
    assert env["UNIFIED_KV_CSA_STORAGE_PAGE_SIZE"] == "16"
    assert env["UNIFIED_KV_DRY_RUN"] == "0"


def test_pd_mode_forces_partial_page16_configuration():
    env: dict[str, str] = {}

    configure_mode_environment("pd", env)

    assert env["UNIFIED_KV_REGRESSION_MODE"] == "pd"
    assert env["UNIFIED_KV"] == "1"
    assert env["UNIFIED_KV_ROLE"] == "consumer"
    assert env["UNIFIED_KV_WARM_POLICY"] == "score_topk"
    assert env["UNIFIED_KV_RESIDENT_PAGE_RATIO"] == "0.4"
    assert env["UNIFIED_KV_WARM_PAGE_BUDGET"] == "0"
    assert env["UNIFIED_KV_CSA_STORAGE_PAGE_SIZE"] == "16"
    assert env["UNIFIED_KV_REQUIRE_HANDOFF"] == "1"


def test_all_regression_modes_are_available():
    for mode in ("baseline", "feature", "pd"):
        ensure_mode_available(mode)


def test_build_and_validate_baseline_runtime_summary():
    metadata: list[dict[str, int | str | None]] = [
        {
            "group_idx": 0,
            "kind": "mla",
            "block_size": 256,
            "sliding_window": None,
            "layer_count": 21,
            "model_version": "deepseek_v4",
            "compress_ratio": 4,
            "semantic_transfer_mode": "partial",
            "csa_layer_count": 21,
            "csa_storage_page_size": 64,
            "manager_type": "FullAttentionManager",
            "remote_page_count": 0,
        },
        {
            "group_idx": 1,
            "kind": "mla",
            "block_size": 256,
            "sliding_window": None,
            "layer_count": 1,
            "model_version": None,
            "compress_ratio": 4,
            "semantic_transfer_mode": "full",
            "csa_layer_count": 0,
            "csa_storage_page_size": None,
            "manager_type": "FullAttentionManager",
            "remote_page_count": 0,
        },
    ]

    summary = build_runtime_summary("baseline", metadata)

    assert summary == {
        "mode": "baseline",
        "csa_storage_page_size": 64,
        "csa_group_count": 1,
        "partial_manager_count": 0,
        "remote_page_count": 0,
    }
    validate_runtime_summary(summary, "baseline")


def test_feature_runtime_summary_requires_actual_per_layer_path():
    metadata: list[dict[str, int | str | None]] = [
        {
            "block_size": 64,
            "compress_ratio": 4,
            "semantic_transfer_mode": "partial",
            "csa_layer_count": 1,
            "csa_storage_page_size": 16,
            "manager_type": "PartialResidencyManager",
            "remote_page_count": 0,
        }
        for _ in range(21)
    ]

    summary = build_runtime_summary("feature", metadata)

    validate_runtime_summary(summary, "feature")


def test_feature_runtime_summary_rejects_silent_baseline_fallback():
    summary: dict[str, int | str] = {
        "mode": "feature",
        "csa_storage_page_size": 64,
        "csa_group_count": 1,
        "partial_manager_count": 0,
        "remote_page_count": 0,
    }

    with pytest.raises(AssertionError, match="page size 16"):
        validate_runtime_summary(summary, "feature")


def test_feature_runtime_summary_accepts_shared_csa_group_milestone1():
    metadata: list[dict[str, int | str | None]] = [
        {
            "group_idx": 0,
            "kind": "mla",
            "block_size": 64,
            "sliding_window": None,
            "layer_count": 21,
            "model_version": "deepseek_v4",
            "compress_ratio": 4,
            "semantic_transfer_mode": "partial",
            "csa_layer_count": 21,
            "csa_storage_page_size": 16,
            "manager_type": "PartialResidencyManager",
            "remote_page_count": 0,
        }
    ]

    summary = build_runtime_summary("feature", metadata)

    assert summary["csa_group_count"] == 1
    assert summary["partial_manager_count"] == 1
    validate_runtime_summary(summary, "feature")


def test_feature_runtime_summary_rejects_remote_pages():
    summary: dict[str, int | str] = {
        "mode": "feature",
        "csa_storage_page_size": 16,
        "csa_group_count": 1,
        "partial_manager_count": 1,
        "remote_page_count": 3,
    }

    with pytest.raises(AssertionError, match="remote pages"):
        validate_runtime_summary(summary, "feature")


def test_feature_runtime_summary_rejects_non_partial_manager():
    summary: dict[str, int | str] = {
        "mode": "feature",
        "csa_storage_page_size": 16,
        "csa_group_count": 1,
        "partial_manager_count": 0,
        "remote_page_count": 0,
    }

    with pytest.raises(AssertionError, match="partial residency manager"):
        validate_runtime_summary(summary, "feature")
