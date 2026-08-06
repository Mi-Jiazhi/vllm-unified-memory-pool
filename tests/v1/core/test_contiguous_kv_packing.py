# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for contiguous KV cache packing."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.core.kv_cache_utils import (
    _get_kv_cache_config_packed,
    _get_kv_cache_groups_uniform_groups,
    get_kv_cache_capacity,
    get_kv_cache_config_from_groups,
    group_and_unify_kv_cache_specs,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)


def _make_mla_spec(page_size: int, block_size: int = 256) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        page_size_padded=page_size,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
        alignment=576,
    )


def _make_full_spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
    )


def _make_sw_spec() -> SlidingWindowSpec:
    return SlidingWindowSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
        sliding_window=128,
    )


PS_C4_MLA = 37440
PS_C4_IDX = 8640
PS_C128 = 1728
PS_SWA = 37440


def _make_groups(n_c4, n_c128, n_swa):
    mla_specs = {}
    for i in range(n_c4):
        mla_specs[f"c4_mla.{i}"] = _make_mla_spec(PS_C4_MLA)
        mla_specs[f"c4_idx.{i}"] = _make_mla_spec(PS_C4_IDX)
    for i in range(n_c128):
        mla_specs[f"c128_mla.{i}"] = _make_mla_spec(PS_C128)

    mla_group = KVCacheGroupSpec(
        layer_names=list(mla_specs.keys()),
        kv_cache_spec=UniformTypeKVCacheSpecs(block_size=256, kv_cache_specs=mla_specs),
    )

    swa_specs = {}
    for i in range(n_swa):
        swa_specs[f"swa.{i}"] = _make_mla_spec(PS_SWA)

    swa_group = KVCacheGroupSpec(
        layer_names=list(swa_specs.keys()),
        kv_cache_spec=UniformTypeKVCacheSpecs(block_size=256, kv_cache_specs=swa_specs),
    )

    return [mla_group, swa_group]


def _mock_vllm_config(kv_connector_extra_config: dict[str, str] | None = None):
    config = MagicMock()
    config.cache_config.num_gpu_blocks_override = None
    config.kv_transfer_config = None
    if kv_connector_extra_config is not None:
        config.kv_transfer_config = MagicMock()
        config.kv_transfer_config.kv_connector_extra_config = kv_connector_extra_config
    return config


def _run(n_c4=3, n_c128=2, n_swa=5, mem=100 * 1024 * 1024):
    groups = _make_groups(n_c4, n_c128, n_swa)
    return _get_kv_cache_config_packed(_mock_vllm_config(), groups, mem)


# DeepSeek V4 packed layouts with real per-layer page geometry. The CSA
# storage page shrinks the C4A main page below every SWA page at page16, so
# the SWA pages form their own bucket instead of sharing C4A slots. The C4A
# state pages (block size 4, allocation-granularity floor) pad up to the SWA
# page and share the SWA bucket at every storage page size.
PS_C4A_PAGE64 = 37440  # round_up(64 * 584, 576)
PS_C4A_PAGE16 = 9792  # round_up(16 * 584, 576)
PS_C4_STATE_PAGE = 37440  # raw 32768, grouping-padded to the SWA page


def _make_c4a_spec(storage_page_size: int) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=storage_page_size * 4,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        compress_ratio=4,
        alignment=576,
        model_version="deepseek_v4",
    )


def _make_c4_idx_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        compress_ratio=4,
        alignment=576,
    )


def _make_c128_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        compress_ratio=128,
        alignment=576,
        model_version="deepseek_v4",
    )


def _make_dsv4_swa_spec() -> SlidingWindowMLASpec:
    return SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=4096,
        cache_dtype_str="fp8_ds_mla",
        alignment=576,
        model_version="deepseek_v4",
    )


def _make_c4_state_spec(storage_page_size: int) -> SlidingWindowMLASpec:
    # Mirrors CompressorStateCache: fp32 state slots, 576B alignment. The
    # block size keeps the legacy granularity of 4 at every storage page; the
    # grouping pass pads the 32832B page up to the SWA page so the state
    # layers share the SWA bucket.
    spec = SlidingWindowMLASpec(
        block_size=4,
        num_kv_heads=1,
        head_size=2048,
        dtype=torch.float32,
        sliding_window=8,
        alignment=576,
    )
    object.__setattr__(spec, "page_size_padded", PS_C4_STATE_PAGE)
    return spec


def _make_dsv4_groups(storage_page_size: int, n_c4=3, n_c128=2, n_swa=3):
    """DeepSeek V4-style packed groups for one CSA storage page geometry."""
    partial_specs = {
        f"c4_mla.{i}": _make_c4a_spec(storage_page_size) for i in range(n_c4)
    }
    partial_group = KVCacheGroupSpec(
        layer_names=list(partial_specs.keys()),
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=storage_page_size * 4, kv_cache_specs=partial_specs
        ),
    )

    full_specs = {}
    for i in range(n_c4):
        full_specs[f"c4_idx.{i}"] = _make_c4_idx_spec()
    for i in range(n_c128):
        full_specs[f"c128_mla.{i}"] = _make_c128_spec()
    full_group = KVCacheGroupSpec(
        layer_names=list(full_specs.keys()),
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=256, kv_cache_specs=full_specs
        ),
    )

    swa_specs = {f"swa.{i}": _make_dsv4_swa_spec() for i in range(n_swa)}
    swa_group = KVCacheGroupSpec(
        layer_names=list(swa_specs.keys()),
        kv_cache_spec=UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=swa_specs),
    )

    state_specs = {
        f"c4_state.{i}": _make_c4_state_spec(storage_page_size) for i in range(n_c4)
    }
    state_group = KVCacheGroupSpec(
        layer_names=list(state_specs.keys()),
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=4,
            kv_cache_specs=state_specs,
        ),
    )

    return [partial_group, full_group, swa_group, state_group]


def _page_sizes_by_layer(
    groups: list[KVCacheGroupSpec],
) -> dict[str, int]:
    page_sizes = {}
    for group in groups:
        specs = group.kv_cache_spec.kv_cache_specs
        for layer_name in group.layer_names:
            page_sizes[layer_name] = specs[layer_name].page_size_bytes
    return page_sizes


class TestInterleavedPacking:
    def test_all_tensors_have_block_stride(self):
        _, tensors = _run()
        for t in tensors:
            assert t.block_stride > 0

    def test_all_tensors_share_same_size(self):
        _, tensors = _run()
        sizes = set(t.size for t in tensors)
        assert len(sizes) == 1
        assert sizes.pop() > 0

    def test_offsets_within_one_block(self):
        _, tensors = _run()
        for t in tensors:
            assert t.offset < t.block_stride

    def test_all_layers_accounted_for(self):
        n_c4, n_c128, n_swa = 5, 4, 7
        _, tensors = _run(n_c4=n_c4, n_c128=n_c128, n_swa=n_swa)
        all_names = set()
        for t in tensors:
            all_names.update(t.shared_by)
        expected = n_c4 * 2 + n_c128 + n_swa
        assert len(all_names) == expected

    def test_strided_views_are_independent(self):
        groups = _make_groups(n_c4=3, n_c128=2, n_swa=5)
        page_sizes = _page_sizes_by_layer(groups)
        num_blocks, tensors = _get_kv_cache_config_packed(
            _mock_vllm_config(), groups, 100 * 1024 * 1024
        )
        backing = torch.zeros(tensors[0].size, dtype=torch.uint8)
        views = []
        for t in tensors:
            page_size = page_sizes[t.shared_by[0]]
            v = torch.as_strided(
                backing,
                size=(num_blocks, page_size),
                stride=(t.block_stride, 1),
                storage_offset=t.offset,
            )
            views.append(v)

        for i, v in enumerate(views):
            v.fill_(i + 1)

        for i, v in enumerate(views):
            assert (v == i + 1).all(), f"View {i} was corrupted"

    def test_hma_attention_groups_keep_default_backing(self):
        full = _make_full_spec()
        sw = _make_sw_spec()
        page_size = full.page_size_bytes
        groups = [
            KVCacheGroupSpec(["full.0", "full.1"], full),
            KVCacheGroupSpec(["sw.0", "sw.2"], sw),
            KVCacheGroupSpec(["sw.1", "sw.3"], sw),
        ]

        config = get_kv_cache_config_from_groups(
            _mock_vllm_config(), groups, available_memory=page_size * 2 * 32
        )

        assert config.num_blocks == 32
        assert sum(t.size for t in config.kv_cache_tensors) == page_size * 2 * 32
        assert config.kv_cache_tensors == [
            KVCacheTensor(size=page_size * 32, shared_by=["full.0", "sw.0", "sw.1"]),
            KVCacheTensor(size=page_size * 32, shared_by=["full.1", "sw.2", "sw.3"]),
        ]

    def test_hma_attention_groups_use_packed_backing_with_enable_cross_layers(self):
        full = _make_full_spec()
        sw = _make_sw_spec()
        page_size = full.page_size_bytes
        groups = [
            KVCacheGroupSpec(["full.0", "full.1"], full),
            KVCacheGroupSpec(["sw.0", "sw.2"], sw),
            KVCacheGroupSpec(["sw.1", "sw.3"], sw),
        ]

        config = get_kv_cache_config_from_groups(
            _mock_vllm_config({"enable_cross_layers_blocks": "True"}),
            groups,
            available_memory=page_size * 2 * 32,
        )

        assert config.num_blocks == 32
        assert {t.size for t in config.kv_cache_tensors} == {page_size * 2 * 32}
        assert config.kv_cache_tensors == [
            KVCacheTensor(
                size=page_size * 2 * 32,
                shared_by=["full.0", "sw.0", "sw.1"],
                offset=0,
                block_stride=page_size * 2,
            ),
            KVCacheTensor(
                size=page_size * 2 * 32,
                shared_by=["full.1", "sw.2", "sw.3"],
                offset=page_size,
                block_stride=page_size * 2,
            ),
        ]

    def test_single_group_attention_keeps_unpacked_layout(self):
        spec = _make_full_spec()
        groups = [KVCacheGroupSpec(["full.0", "full.1"], spec)]

        config = get_kv_cache_config_from_groups(
            _mock_vllm_config(), groups, available_memory=spec.page_size_bytes * 2 * 32
        )

        assert sum(t.size for t in config.kv_cache_tensors) == (
            spec.page_size_bytes * 2 * 32
        )
        assert [t.block_stride for t in config.kv_cache_tensors] == [0, 0]


def _tensor_page_sizes(tensors: list[KVCacheTensor]) -> list[int]:
    by_offset = sorted(tensors, key=lambda t: t.offset)
    pages = []
    for i, tensor in enumerate(by_offset):
        if i + 1 < len(by_offset):
            pages.append(by_offset[i + 1].offset - tensor.offset)
        else:
            pages.append(tensor.block_stride - tensor.offset)
    return pages


class TestPage16PackedLayout:
    """Packed layout when the CSA storage page shrinks C4A pages (page16).

    The SWA page (37440B) then exceeds every MLA page and must form its own
    bucket instead of sharing slots with the C4A main pages.
    """

    def test_page16_bucket_composition_and_stride(self):
        n_c4, n_c128, n_swa = 3, 2, 3
        groups = _make_dsv4_groups(16, n_c4, n_c128, n_swa)
        num_blocks, tensors = _get_kv_cache_config_packed(
            _mock_vllm_config(), groups, 100 * 1024 * 1024
        )

        expected_stride = (
            n_c4 * PS_C4A_PAGE16 + n_c4 * PS_C4_IDX + n_c128 * PS_C128 + n_swa * PS_SWA
        )
        # C4 state pages pad to the SWA page and share the SWA bucket, so they
        # add no bucket of their own; only the shrunken C4A pages do.
        for t in tensors:
            assert t.block_stride == expected_stride
            assert 0 <= t.offset < expected_stride
        pages = _tensor_page_sizes(tensors)
        assert pages.count(PS_C4A_PAGE16) == n_c4
        assert pages.count(PS_C4_IDX) == n_c4
        assert pages.count(PS_C128) == n_c128
        assert pages.count(PS_SWA) == n_swa
        assert num_blocks == 100 * 1024 * 1024 // expected_stride

    def test_page16_all_layers_accounted_for(self):
        n_c4, n_c128, n_swa = 4, 3, 5
        groups = _make_dsv4_groups(16, n_c4, n_c128, n_swa)
        _, tensors = _get_kv_cache_config_packed(
            _mock_vllm_config(), groups, 100 * 1024 * 1024
        )
        all_names = set()
        for t in tensors:
            all_names.update(t.shared_by)
        assert len(all_names) == n_c4 * 3 + n_c128 + n_swa

    def test_page16_strided_views_are_independent(self):
        groups = _make_dsv4_groups(16, n_c4=3, n_c128=2, n_swa=3)
        page_sizes = _page_sizes_by_layer(groups)
        num_blocks, tensors = _get_kv_cache_config_packed(
            _mock_vllm_config(), groups, 100 * 1024 * 1024
        )
        backing = torch.zeros(tensors[0].size, dtype=torch.uint8)
        views = []
        for t in tensors:
            page_size = page_sizes[t.shared_by[0]]
            v = torch.as_strided(
                backing,
                size=(num_blocks, page_size),
                stride=(t.block_stride, 1),
                storage_offset=t.offset,
            )
            views.append(v)

        for i, v in enumerate(views):
            v.fill_(i + 1)

        for i, v in enumerate(views):
            assert (v == i + 1).all(), f"View {i} was corrupted"

    def test_page16_capacity_delta_is_c4a_own_bucket(self):
        # With n_swa == n_c4, SWA and C4A state pages stay together in the
        # 37440B bucket, so the block-stride delta between page64 and page16
        # is exactly the new C4A page16 bucket; per-request block counts are
        # unchanged because the legacy state granularity of 4 is preserved.
        n_c4, n_c128, n_swa = 3, 2, 3
        mem = 100 * 1024 * 1024
        _, tensors64 = _get_kv_cache_config_packed(
            _mock_vllm_config(), _make_dsv4_groups(64, n_c4, n_c128, n_swa), mem
        )
        blocks16, tensors16 = _get_kv_cache_config_packed(
            _mock_vllm_config(), _make_dsv4_groups(16, n_c4, n_c128, n_swa), mem
        )
        stride64 = tensors64[0].block_stride
        stride16 = tensors16[0].block_stride
        assert stride64 == n_c4 * PS_C4_MLA + n_c4 * PS_C4_IDX + n_c128 * PS_C128
        assert stride16 - stride64 == n_c4 * PS_C4A_PAGE16
        assert blocks16 == mem // stride16


class TestM23Page16CapacityBenchmark:
    """M2.3 capacity comparison against the M1 shared-CSA allocator."""

    @staticmethod
    def _capacity_config():
        config = _mock_vllm_config()
        config.model_config.max_model_len = 16384
        config.scheduler_config.max_num_batched_tokens = 16384
        config.parallel_config.decode_context_parallel_size = 1
        config.parallel_config.prefill_context_parallel_size = 1
        return config

    @staticmethod
    def _split_csa_group_per_layer(
        shared_groups: list[KVCacheGroupSpec],
    ) -> list[KVCacheGroupSpec]:
        partial_group = shared_groups[0]
        partial_spec = partial_group.kv_cache_spec
        assert isinstance(partial_spec, UniformTypeKVCacheSpecs)

        per_layer_groups = []
        for layer_name in partial_group.layer_names:
            layer_spec = UniformTypeKVCacheSpecs.from_specs(
                {layer_name: partial_spec.kv_cache_specs[layer_name]}
            )
            assert layer_spec is not None
            per_layer_groups.append(KVCacheGroupSpec([layer_name], layer_spec))
        per_layer_groups.extend(shared_groups[1:])
        return per_layer_groups

    def test_capacity_and_concurrency_regression_within_five_percent(self):
        # DeepSeek V4 has 21 C4A layers. The remaining counts model the full
        # packed backing used by the feature Gate; both layouts receive the
        # same physical layer specs and available memory.
        shared_groups = _make_dsv4_groups(
            storage_page_size=16,
            n_c4=21,
            n_c128=20,
            n_swa=43,
        )
        per_layer_groups = self._split_csa_group_per_layer(shared_groups)
        available_memory = 10 * 1024**3

        shared_vllm_config = self._capacity_config()
        per_layer_vllm_config = self._capacity_config()
        shared_config = get_kv_cache_config_from_groups(
            shared_vllm_config,
            shared_groups,
            available_memory,
        )
        per_layer_config = get_kv_cache_config_from_groups(
            per_layer_vllm_config,
            per_layer_groups,
            available_memory,
        )

        shared_stride = shared_config.kv_cache_tensors[0].block_stride
        per_layer_stride = per_layer_config.kv_cache_tensors[0].block_stride
        assert per_layer_stride == shared_stride
        assert per_layer_config.num_blocks == shared_config.num_blocks

        shared_tokens, shared_concurrency = get_kv_cache_capacity(
            shared_vllm_config,
            shared_config,
        )
        per_layer_tokens, per_layer_concurrency = get_kv_cache_capacity(
            per_layer_vllm_config,
            per_layer_config,
        )
        token_capacity_regression = 1 - per_layer_tokens / shared_tokens
        concurrency_regression = 1 - (per_layer_concurrency / shared_concurrency)

        assert token_capacity_regression <= 0.05
        assert concurrency_regression <= 0.05


class TestPerLayerCsaSlotIsolation:
    """Milestone 2.2: per-layer CSA groups own independent packed slots.

    Each CSA layer's namespace pool reuses the same numeric block ids, so
    two layers must never alias the same physical slot.
    """

    def _per_layer_layout(self, monkeypatch: pytest.MonkeyPatch, n_c4: int = 3):
        monkeypatch.setenv("UNIFIED_KV", "1")
        monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
        specs: dict[str, KVCacheSpec] = {}
        for i in range(n_c4):
            specs[f"c4_mla.{i}"] = _make_c4a_spec(16)
            specs[f"c4_idx.{i}"] = _make_c4_idx_spec()
            specs[f"c4_state.{i}"] = _make_c4_state_spec(16)
            specs[f"swa.{i}"] = _make_dsv4_swa_spec()
        specs["c128_mla.0"] = _make_c128_spec()
        grouped = group_and_unify_kv_cache_specs(
            specs, split_unified_kv_transfer_modes=True
        )
        groups = _get_kv_cache_groups_uniform_groups(grouped)
        num_blocks, tensors = _get_kv_cache_config_packed(
            _mock_vllm_config(), groups, 100 * 1024 * 1024
        )
        return specs, groups, num_blocks, tensors

    def test_per_layer_csa_slots_are_unique(self, monkeypatch: pytest.MonkeyPatch):
        specs, groups, _, tensors = self._per_layer_layout(monkeypatch)

        c4a_names = {name for name in specs if name.startswith("c4_mla.")}
        csa_tensors = [
            t for t in tensors if any(name in c4a_names for name in t.shared_by)
        ]
        # Each CSA layer owns exactly one slot, and no slot aliases another.
        assert len(csa_tensors) == len(c4a_names)
        for t in csa_tensors:
            assert len(t.shared_by) == 1
        assert len({t.offset for t in csa_tensors}) == len(c4a_names)

    def test_per_layer_same_block_id_no_conflict(self, monkeypatch: pytest.MonkeyPatch):
        specs, _, num_blocks, tensors = self._per_layer_layout(monkeypatch)

        c4a_names = sorted(name for name in specs if name.startswith("c4_mla."))
        backing = torch.zeros(tensors[0].size, dtype=torch.uint8)
        page_size = specs[c4a_names[0]].page_size_bytes
        views = {}
        for name in c4a_names:
            t = next(t for t in tensors if t.shared_by == [name])
            views[name] = torch.as_strided(
                backing,
                size=(num_blocks, page_size),
                stride=(t.block_stride, 1),
                storage_offset=t.offset,
            )

        # Same numeric block id 5 in two different layers: writing layer A's
        # page must not touch layer B's page.
        views[c4a_names[0]][5].fill_(0xAB)
        views[c4a_names[1]][5].fill_(0xCD)
        assert (views[c4a_names[0]][5] == 0xAB).all()
        assert (views[c4a_names[1]][5] == 0xCD).all()
        for name in c4a_names[2:]:
            assert (views[name][5] == 0).all()

    def test_non_csa_aliasing_is_preserved(self, monkeypatch: pytest.MonkeyPatch):
        specs, _, _, tensors = self._per_layer_layout(monkeypatch)

        # SWA and C4 state pages both pad to 37440B and intentionally share a
        # slot (their managers use the shared global pool, so block-id
        # exclusivity keeps them safe).
        swa_tensors = [t for t in tensors if "swa.0" in t.shared_by]
        assert len(swa_tensors) == 1
        assert "c4_state.0" in swa_tensors[0].shared_by


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
