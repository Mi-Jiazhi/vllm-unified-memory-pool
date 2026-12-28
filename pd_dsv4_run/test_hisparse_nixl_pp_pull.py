# SPDX-License-Identifier: Apache-2.0
"""Unit and two-GPU NIXL UCX tests for Pull-mode P(PP>1) -> D(PP=1 HiSparse)."""

from __future__ import annotations

import importlib
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch
import zmq

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    base_worker as bw,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)


def _make_vllm_config(
    *,
    role: str,
    tp_size: int,
    pp_size: int,
    block_size: int = 16,
) -> VllmConfig:
    cfg = VllmConfig.__new__(VllmConfig)
    cfg.model_config = SimpleNamespace(
        model="fake-dsv4-pro",
        dtype=torch.bfloat16,
        use_mla=True,
        enable_sleep_mode=False,
        get_total_num_kv_heads=lambda: 1,
        get_head_size=lambda: 64,
        get_total_num_hidden_layers=lambda: 4,
    )
    cfg.cache_config = SimpleNamespace(
        block_size=block_size,
        cache_dtype="fp8_ds_mla",
        get_resolved_kv_cache_layout=lambda: SimpleNamespace(
            name="BLHNC", is_block_outermost=True
        ),
    )
    cfg.parallel_config = SimpleNamespace(
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        data_parallel_size=1,
        data_parallel_index=0,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        dcp_kv_cache_interleave_size=1,
        rank=0,
    )
    cfg.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    cfg.compilation_config = SimpleNamespace(static_forward_context={})
    cfg.speculative_config = None
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role=role,
        kv_buffer_device="cuda",
    )
    return cfg


def _fake_backend(name: str):
    b = MagicMock()
    b.get_name.return_value = name
    b.full_cls_name.return_value = f"fake.{name}"
    b.get_supported_kernel_block_sizes.return_value = [16]
    return b


def _make_hisparse_d_worker(
    *,
    tp_rank: int,
    tp_size: int = 8,
    host_num_blocks: int = 16,
    gpu_num_blocks: int = 12,
):
    """Create a mocked HiSparse D worker (PP=1, TP=8) with 2 sparse MLA layers
    on host DRAM (group 0) and 2 indexer + 1 draft layers on GPU VRAM (groups 1, 2)."""
    mla_host_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    idx_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        sliding_window=64,
    )
    host_page = mla_host_spec.page_size_bytes  # 256 B
    idx_page = idx_spec.page_size_bytes  # 128 B
    swa_page = swa_spec.page_size_bytes  # 128 B
    gpu_row = 2 * idx_page + swa_page  # 384 B

    kv_cache_config = KVCacheConfig(
        num_blocks=gpu_num_blocks,
        hisparse_host_num_blocks=host_num_blocks,
        hisparse_shared_host_pool=True,
        kv_cache_tensors=[
            KVCacheTensor(
                size=host_num_blocks * host_page * 2,
                layers=["l0.mla", "l1.mla"],
                layer_stride=host_num_blocks * host_page,
                block_stride=host_page,
                host_resident=True,
            ),
            KVCacheTensor(
                size=gpu_num_blocks * gpu_row,
                layers=["l0.idx", "l1.idx", "l1.swa"],
                layer_stride=idx_page,
                block_stride=gpu_row,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["l0.mla", "l1.mla"], mla_host_spec, host_resident=True),
            KVCacheGroupSpec(["l0.idx", "l1.idx"], idx_spec),
            KVCacheGroupSpec(["l1.swa"], swa_spec),
        ],
    )
    vllm_config = _make_vllm_config(role="kv_consumer", tp_size=tp_size, pp_size=1)

    host_l0 = torch.zeros(host_num_blocks, host_page, dtype=torch.uint8)
    host_l1 = torch.zeros(host_num_blocks, host_page, dtype=torch.uint8)
    gpu_backing = torch.zeros(gpu_num_blocks, gpu_row, dtype=torch.uint8)
    caches = {
        "l0.mla": host_l0,
        "l1.mla": host_l1,
        "l0.idx": gpu_backing[:, :idx_page],
        "l1.idx": gpu_backing[:, idx_page : 2 * idx_page],
        "l1.swa": gpu_backing[:, 2 * idx_page : 3 * idx_page],
    }

    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    wrapper = MagicMock()
    wrapper.get_agent_metadata.return_value = b"d-meta"
    next_handle = [100]

    def _prep(agent, descs, mem_type="VRAM"):
        h = next_handle[0]
        next_handle[0] += 1
        return h

    wrapper.prep_xfer_dlist.side_effect = _prep
    wrapper.add_remote_agent.side_effect = lambda raw: raw.decode()

    with (
        patch.object(bw, "NixlWrapper", return_value=wrapper),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=tp_rank),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=tp_size),
        patch.object(
            bw,
            "get_current_attn_backends",
            return_value=[_fake_backend("FLASHMLA"), _fake_backend("SWA")],
        ),
        patch.object(bw, "current_platform", fake_platform),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlPullConnectorWorker(vllm_config, "engD", kv_cache_config)
        # Patch device check so CPU backing tensors mimic CUDA VRAM tensors
        orig_caches = caches
        # Mark gpu views as device != cpu via a tiny wrapper subclass or monkeypatch
        # Simpler: inspect register_kv_caches -> it checks `cache.device.type == "cpu"`.
        # Use cuda if available, else mock!
        if torch.cuda.is_available():
            gpu_backing = gpu_backing.cuda()
            orig_caches = {
                "l0.mla": host_l0,
                "l1.mla": host_l1,
                "l0.idx": gpu_backing[:, :idx_page],
                "l1.idx": gpu_backing[:, idx_page : 2 * idx_page],
                "l1.swa": gpu_backing[:, 2 * idx_page : 3 * idx_page],
            }
        worker.register_kv_caches(orig_caches)
    return worker, wrapper, (host_page, idx_page, swa_page)


def _make_p_stage_metadata(
    *,
    engine_id: str,
    agent_name: str,
    num_blocks: int,
    layers: list[tuple[str, int, int, int, int]],
) -> NixlAgentMetadata:
    """Build remote NixlAgentMetadata for one P PP stage.
    Each layer tuple is (layer_name, base_addr, block_len, block_stride, p_group_id).
    """
    return NixlAgentMetadata(
        engine_id=engine_id,
        agent_metadata=agent_name.encode(),
        kv_caches_base_addr=[x[1] for x in layers],
        device_id=0,
        num_blocks=num_blocks,
        block_lens=[x[2] for x in layers],
        block_strides=[x[3] for x in layers],
        kv_cache_layout="BLHNC",
        block_size=16,
        ssm_sizes=(0, 0),
        attn_backend_name="FLASHMLA,SWA",
        physical_blocks_per_logical_kv_block=1,
        region_num_blocks=[num_blocks] * len(layers),
        region_group_ids=[x[4] for x in layers],
        region_names=[x[0] for x in layers],
        region_mem_types=["VRAM"] * len(layers),
        region_members=[[x[0]] for x in layers],
        layer_group_ids={x[0]: x[4] for x in layers},
        packed_member_layouts={},
    )


def test_pull_worker_allows_pp_producer_and_rejects_pp_consumer():
    mla_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        sliding_window=64,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["l0.mla"], mla_spec),
            KVCacheGroupSpec(["l0.swa"], swa_spec),
        ],
    )
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    p_vllm_cfg = _make_vllm_config(role="kv_producer", tp_size=4, pp_size=2)
    d_vllm_cfg = _make_vllm_config(role="kv_consumer", tp_size=4, pp_size=2)

    with (
        patch.object(bw, "NixlWrapper"),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=4),
        patch.object(
            bw,
            "get_current_attn_backends",
            return_value=[_fake_backend("SWA"), _fake_backend("FLASHMLA")],
        ),
        patch.object(bw, "current_platform", fake_platform),
    ):
        with set_current_vllm_config(p_vllm_cfg):
            p_worker = NixlPullConnectorWorker(p_vllm_cfg, "engP", kv_cfg)
            assert p_worker.pp_size == 2
            assert p_worker._supports_pp_hma is True

        with set_current_vllm_config(d_vllm_cfg):
            with pytest.raises(NotImplementedError, match="consumer"):
                NixlPullConnectorWorker(d_vllm_cfg, "engD", kv_cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for VRAM tensors")
def test_pull_pp2_tp4_to_hisparse_tp8_handshake_read_dedup_and_cleanup():
    """End-to-end mocked verification of P(PP2xTP4) -> D(PP1xTP8 HiSparse):
    - P has 2 stages with asymmetric group IDs and aligned MLA page padding
      (PP0: l0.mla in P-group 0 [padded +64B], l0.idx in P-group 0;
       PP1: l1.mla in P-group 0 [padded +64B], l1.idx in P-group 0, l1.swa in P-group 1).
    - D rank 0 pulls DRAM+VRAM from BOTH PP0 and PP1 (4 READs) and notifies both stages.
    - D rank 1 skips DRAM (_skip_dram_xfer=True), pulls VRAM only from PP0 and PP1
      (2 READs), and notifies both stages.
    - Full prefix cache hit sends notifs to both PP0 and PP1.
    - _cleanup_remote_engine releases all stage dlist handles once without duplicates.
    """
    for d_rank in (0, 1):
        worker, wrapper, (host_page, idx_page, swa_page) = _make_hisparse_d_worker(
            tp_rank=d_rank, tp_size=8, host_num_blocks=20, gpu_num_blocks=16
        )
        assert worker._skip_dram_xfer is (d_rank != 0)
        assert worker._mixed_mem_types is True

        # Simulate P(PP2xTP4): PP0 holds l0.mla + l0.idx (2 regions, 10 blocks),
        # PP1 holds l1.mla + l1.idx + l1.swa (3 regions, 10 blocks).
        # Note aligned padding on P's MLA pages: host_page + 64!
        p_pp0_meta = _make_p_stage_metadata(
            engine_id="engP",
            agent_name="agent_p_pp0_tp0",
            num_blocks=10,
            layers=[
                ("l0.mla", 0x100000, host_page + 64, 512, 0),
                ("l0.idx", 0x100140, idx_page, 512, 0),
            ],
        )
        p_pp1_meta = _make_p_stage_metadata(
            engine_id="engP",
            agent_name="agent_p_pp1_tp0",
            num_blocks=10,
            layers=[
                ("l1.mla", 0x200000, host_page + 64, 640, 0),
                ("l1.idx", 0x200140, idx_page, 640, 0),
                ("l1.swa", 0x2001C0, swa_page, 640, 1),
            ],
        )

        # Register both PP stages via add_remote_agent (as _nixl_handshake does)
        a0 = worker.add_remote_agent(
            p_pp0_meta,
            remote_tp_rank=0,
            remote_tp_size=4,
            remote_dcp_size=1,
            remote_pp_rank=0,
            remote_pp_size=2,
        )
        a1 = worker.add_remote_agent(
            p_pp1_meta,
            remote_tp_rank=0,
            remote_tp_size=4,
            remote_dcp_size=1,
            remote_pp_rank=1,
            remote_pp_size=2,
        )
        assert (a0, a1) == ("agent_p_pp0_tp0", "agent_p_pp1_tp0")
        worker._remote_agents["engP"] = {(0, 0): a0, (1, 0): a1}

        # Verify disjoint full coverage across PP0 and PP1
        p0_layers = worker._get_dst_pairs("engP", 0).paired_layers
        p1_layers = worker._get_dst_pairs("engP", 1).paired_layers
        assert p0_layers == {"l0.mla", "l0.idx"}
        assert p1_layers == {"l1.mla", "l1.idx", "l1.swa"}
        assert not (p0_layers & p1_layers)
        assert p0_layers | p1_layers == set(worker._regions_by_layer.keys())

        # Verify MLA remote block_lens were shrunk from host_page+64 to host_page
        assert p_pp0_meta.block_lens == [host_page, idx_page]
        assert p_pp1_meta.block_lens == [host_page, idx_page, swa_page]

        # Record make_prepped_xfer calls
        posted_xfers: list[tuple[str, int, list[int], int, list[int]]] = []
        xfer_id = [500]

        def _make_xfer(op, lh, lids, rh, rids, notif_msg=""):
            h = xfer_id[0]
            xfer_id[0] += 1
            posted_xfers.append((op, lh, list(lids), rh, list(rids)))
            return h

        wrapper.make_prepped_xfer.side_effect = _make_xfer

        # Build a request with partial prefix cache hit on D group 0 (1 cached block)
        # D transfer groups: 0=host MLA [blocks 4,5], 1=idx [blocks 2,3,4], 2=swa [blocks 6,7]
        # P transfer groups: 0=MLA+idx [blocks 1,2,3], 1=swa [blocks 8,9]
        md = NixlConnectorMetadata()
        md.add_new_req_to_recv(
            request_id="req1",
            local_block_ids=[[4, 5], [2, 3, 4], [6, 7]],
            local_num_computed_blocks=(1, 0, 0),
            awaiting_kvs=True,
            kv_transfer_params={
                "remote_engine_id": "engP",
                "remote_request_id": "req1-P",
                "remote_host": "127.0.0.1",
                "remote_port": 5555,
                "tp_size": 4,
                "pp_size": 2,
                "remote_num_tokens": 48,
                "remote_block_ids": [[1, 2, 3], [8, 9]],
            },
        )
        meta = md.reqs_to_recv["req1"]
        meta.local_physical_block_ids = worker._logical_to_kernel_block_ids(
            meta.local_block_ids, 1
        )
        worker._read_blocks_for_req("req1", meta)

        # Remote handles for PP0 and PP1 must be distinct!
        h_pp0 = worker._get_dst_xfer_side_handle("engP", 0, 0)
        h_pp1 = worker._get_dst_xfer_side_handle("engP", 0, 1)
        assert h_pp0 != h_pp1

        # Verify number of READ xfers: rank 0 issues DRAM+VRAM per stage (=4),
        # rank 1 skips DRAM and issues VRAM-only per stage (=2).
        if d_rank == 0:
            assert len(posted_xfers) == 4
            assert [x[3] for x in posted_xfers] == [h_pp0, h_pp0, h_pp1, h_pp1]
            # PP0 DRAM: l0.mla end-trimmed remote [2,3] -> local [4,5]
            assert posted_xfers[0][4] == [2, 3]
            # PP0 VRAM: l0.idx remote region 1 (offset 10) [11,12,13]
            assert posted_xfers[1][4] == [11, 12, 13]
            # PP1 DRAM: l1.mla end-trimmed remote [2,3] -> local [24,25]
            assert posted_xfers[2][4] == [2, 3]
            # PP1 VRAM: l1.idx (region 1 -> 11,12,13) + l1.swa (region 2 -> 28,29)
            assert posted_xfers[3][4] == [11, 12, 13, 28, 29]
        else:
            assert len(posted_xfers) == 2
            assert [x[3] for x in posted_xfers] == [h_pp0, h_pp1]
            assert posted_xfers[0][4] == [11, 12, 13]
            assert posted_xfers[1][4] == [11, 12, 13, 28, 29]

        # Both PP stages must be queued for completion notification with expected_consumers=2
        assert worker._pending_recv_notifs["req1"] == [
            ("agent_p_pp0_tp0", b"req1-P:2"),
            ("agent_p_pp1_tp0", b"req1-P:2"),
        ]

        # Full prefix cache hit (empty local_block_ids) must notify BOTH PP stages
        wrapper.send_notif.reset_mock()
        md_hit = NixlConnectorMetadata()
        md_hit.add_new_req_to_recv(
            request_id="req_hit",
            local_block_ids=[],
            local_num_computed_blocks=(3, 3, 2),
            awaiting_kvs=False,
            kv_transfer_params={
                "remote_engine_id": "engP",
                "remote_request_id": "req_hit-P",
                "remote_host": "127.0.0.1",
                "remote_port": 5555,
                "tp_size": 4,
                "pp_size": 2,
                "remote_num_tokens": 48,
                "remote_block_ids": [[1, 2, 3], [8, 9]],
            },
        )
        meta_hit = md_hit.reqs_to_recv["req_hit"]
        meta_hit.local_physical_block_ids = []
        worker._read_blocks_for_req("req_hit", meta_hit)
        sent = [(c.args[0], c.kwargs["notif_msg"]) for c in wrapper.send_notif.call_args_list]
        assert sent == [
            ("agent_p_pp0_tp0", b"req_hit-P:2"),
            ("agent_p_pp1_tp0", b"req_hit-P:2"),
        ]

        # Cleanup must release both h_pp0 and h_pp1 exactly once and clear *_by_pp
        wrapper.release_dlist_handle.reset_mock()
        worker._cleanup_remote_engine("engP", log_eviction=False)
        released = [c.args[0] for c in wrapper.release_dlist_handle.call_args_list]
        assert sorted(released) == sorted([h_pp0, h_pp1])
        assert not worker._dst_pairs_by_pp
        assert not worker._dst_xfer_side_handles_by_pp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pull_pp2_handshake_fails_closed_on_missing_or_overlapping_layers():
    """_nixl_handshake must reject a PP>1 producer whose stages miss or duplicate
    any local KV layer."""
    worker, _, (host_page, idx_page, swa_page) = _make_hisparse_d_worker(
        tp_rank=0, tp_size=8, host_num_blocks=10, gpu_num_blocks=8
    )

    def _run_handshake_with_metas(pp0_meta: NixlAgentMetadata, pp1_meta: NixlAgentMetadata):
        enc = msgspec.msgpack.Encoder()
        payloads = {
            0: enc.encode(
                NixlHandshakePayload(
                    compatibility_hash=worker.compat_hash,
                    agent_metadata_bytes=enc.encode(pp0_meta),
                )
            ),
            1: enc.encode(
                NixlHandshakePayload(
                    compatibility_hash=worker.compat_hash,
                    agent_metadata_bytes=enc.encode(pp1_meta),
                )
            ),
        }
        fake_sock = MagicMock()
        last_pp = [0]

        def _send(raw):
            _, pp_rank, _ = msgspec.msgpack.decode(raw)
            last_pp[0] = pp_rank

        fake_sock.send.side_effect = _send
        fake_sock.recv_multipart.side_effect = lambda: [
            payloads[last_pp[0]],
            enc.encode(0.0),
        ]
        cm = MagicMock()
        cm.__enter__.return_value = fake_sock
        cm.__exit__.return_value = False
        with patch.object(bw, "zmq_ctx", return_value=cm):
            return worker._nixl_handshake(
                "127.0.0.1", 5555, 4, "engP", remote_dcp_size=1, remote_pp_size=2
            )

    # Case 1: Missing l1.swa across both stages -> must fail closed!
    m0 = _make_p_stage_metadata(
        engine_id="engP",
        agent_name="a0",
        num_blocks=8,
        layers=[
            ("l0.mla", 0x100000, host_page, 512, 0),
            ("l0.idx", 0x100100, idx_page, 512, 0),
        ],
    )
    m1_missing = _make_p_stage_metadata(
        engine_id="engP",
        agent_name="a1",
        num_blocks=8,
        layers=[
            ("l1.mla", 0x200000, host_page, 512, 0),
            ("l1.idx", 0x200100, idx_page, 512, 0),
        ],
    )
    with pytest.raises(RuntimeError, match="does not cover all local KV layers"):
        _run_handshake_with_metas(m0, m1_missing)

    # Case 2: Overlapping l0.idx across both stages -> must fail closed!
    worker2, _, _ = _make_hisparse_d_worker(
        tp_rank=0, tp_size=8, host_num_blocks=10, gpu_num_blocks=8
    )
    worker = worker2
    m1_overlap = _make_p_stage_metadata(
        engine_id="engP",
        agent_name="a1",
        num_blocks=8,
        layers=[
            ("l0.idx", 0x200000, idx_page, 512, 0),
            ("l1.mla", 0x200100, host_page, 512, 0),
            ("l1.idx", 0x200200, idx_page, 512, 0),
            ("l1.swa", 0x200300, swa_page, 512, 1),
        ],
    )
    with pytest.raises(RuntimeError, match="duplicate KV layers across PP stages"):
        _run_handshake_with_metas(m0, m1_overlap)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs 2 CUDA GPUs",
)
def test_real_two_gpu_nixl_ucx_pp2_to_hisparse_mixed_dram_vram_pull():
    """Real NIXL UCX two-GPU test: two separate producer agents (PP0 on GPU 0,
    PP1 on GPU 0) serving packed BLHNC VRAM rows -> one HiSparse consumer agent
    on GPU 1 pulling MLA layers into pinned host DRAM and indexer/SWA layers
    into GPU 1 VRAM in Pull mode, verifying byte-exact copy and notifs."""
    try:
        importlib.import_module("nixl._api")
    except (ImportError, OSError) as exc:
        pytest.skip(f"NIXL unavailable: {exc}")

    from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config

    num_blocks = 8
    host_page = 4096
    idx_page = 1024
    swa_page = 1024
    p_pp0_stride = host_page + idx_page  # 5120
    p_pp1_stride = host_page + idx_page + swa_page  # 6144
    d_gpu_stride = 2 * idx_page + swa_page  # 3072

    torch.cuda.set_device(0)
    p_pp0_buf = torch.randint(
        1, 250, (num_blocks, p_pp0_stride), dtype=torch.uint8, device="cuda:0"
    )
    p_pp1_buf = torch.randint(
        1, 250, (num_blocks, p_pp1_stride), dtype=torch.uint8, device="cuda:0"
    )

    torch.cuda.set_device(1)
    d_host_l0 = torch.zeros((num_blocks, host_page), dtype=torch.uint8, pin_memory=True)
    d_host_l1 = torch.zeros((num_blocks, host_page), dtype=torch.uint8, pin_memory=True)
    d_gpu_buf = torch.zeros(
        (num_blocks, d_gpu_stride), dtype=torch.uint8, device="cuda:1"
    )
    torch.cuda.synchronize()

    cfg = nixl_agent_config(
        enable_prog_thread=True, num_threads=2, backends=["UCX"], capture_telemetry=True
    )
    p0_agent = NixlWrapper("p-pp0-tp0", cfg)
    p1_agent = NixlWrapper("p-pp1-tp0", cfg)
    d_agent = NixlWrapper("d-hisparse-tp0", cfg)

    p0_agent.register_memory(
        p0_agent.get_reg_descs([(p_pp0_buf.data_ptr(), p_pp0_buf.nbytes, 0, "")], "VRAM"),
        backends=["UCX"],
    )
    p1_agent.register_memory(
        p1_agent.get_reg_descs([(p_pp1_buf.data_ptr(), p_pp1_buf.nbytes, 0, "")], "VRAM"),
        backends=["UCX"],
    )

    # Wire real NixlPullConnectorWorker for D with real d_agent
    mla_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=host_page // 32, dtype=torch.float16
    )
    idx_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=idx_page // 32, dtype=torch.float16
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=swa_page // 32,
        dtype=torch.float16,
        sliding_window=64,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=num_blocks,
        hisparse_shared_host_pool=True,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * host_page * 2,
                layers=["l0.mla", "l1.mla"],
                layer_stride=num_blocks * host_page,
                block_stride=host_page,
                host_resident=True,
            ),
            KVCacheTensor(
                size=num_blocks * d_gpu_stride,
                layers=["l0.idx", "l1.idx", "l1.swa"],
                layer_stride=idx_page,
                block_stride=d_gpu_stride,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["l0.mla", "l1.mla"], mla_spec, host_resident=True),
            KVCacheGroupSpec(["l0.idx", "l1.idx"], idx_spec),
            KVCacheGroupSpec(["l1.swa"], swa_spec),
        ],
    )
    vllm_cfg = _make_vllm_config(role="kv_consumer", tp_size=8, pp_size=1)
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"

    with (
        patch.object(bw, "NixlWrapper", return_value=d_agent),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=8),
        patch.object(
            bw,
            "get_current_attn_backends",
            return_value=[_fake_backend("FLASHMLA"), _fake_backend("SWA")],
        ),
        patch.object(bw, "current_platform", fake_platform),
        set_current_vllm_config(vllm_cfg),
    ):
        d_worker = NixlPullConnectorWorker(vllm_cfg, "engD", kv_cfg)
        d_worker.register_kv_caches(
            {
                "l0.mla": d_host_l0,
                "l1.mla": d_host_l1,
                "l0.idx": d_gpu_buf[:, :idx_page],
                "l1.idx": d_gpu_buf[:, idx_page : 2 * idx_page],
                "l1.swa": d_gpu_buf[:, 2 * idx_page : 3 * idx_page],
            }
        )

    p0_meta = _make_p_stage_metadata(
        engine_id="engP",
        agent_name="unused",
        num_blocks=num_blocks,
        layers=[
            ("l0.mla", p_pp0_buf.data_ptr(), host_page, p_pp0_stride, 0),
            ("l0.idx", p_pp0_buf.data_ptr() + host_page, idx_page, p_pp0_stride, 0),
        ],
    )
    p0_meta.agent_metadata = p0_agent.get_agent_metadata()
    p1_meta = _make_p_stage_metadata(
        engine_id="engP",
        agent_name="unused",
        num_blocks=num_blocks,
        layers=[
            ("l1.mla", p_pp1_buf.data_ptr(), host_page, p_pp1_stride, 0),
            ("l1.idx", p_pp1_buf.data_ptr() + host_page, idx_page, p_pp1_stride, 0),
            (
                "l1.swa",
                p_pp1_buf.data_ptr() + host_page + idx_page,
                swa_page,
                p_pp1_stride,
                1,
            ),
        ],
    )
    p1_meta.agent_metadata = p1_agent.get_agent_metadata()

    a0 = d_worker.add_remote_agent(
        p0_meta,
        remote_tp_rank=0,
        remote_tp_size=4,
        remote_dcp_size=1,
        remote_pp_rank=0,
        remote_pp_size=2,
    )
    a1 = d_worker.add_remote_agent(
        p1_meta,
        remote_tp_rank=0,
        remote_tp_size=4,
        remote_dcp_size=1,
        remote_pp_rank=1,
        remote_pp_size=2,
    )
    d_worker._remote_agents["engP"] = {(0, 0): a0, (1, 0): a1}

    md = NixlConnectorMetadata()
    md.add_new_req_to_recv(
        request_id="req-real",
        local_block_ids=[[1, 3, 5], [2, 4, 6], [0, 7]],
        local_num_computed_blocks=(0, 0, 0),
        awaiting_kvs=True,
        kv_transfer_params={
            "remote_engine_id": "engP",
            "remote_request_id": "req-real-P",
            "remote_host": "127.0.0.1",
            "remote_port": 5555,
            "tp_size": 4,
            "pp_size": 2,
            "remote_num_tokens": 48,
            "remote_block_ids": [[0, 2, 4], [1, 3]],
        },
    )
    d_worker.start_load_kv(md)
    assert len(d_worker._recving_transfers["req-real"]) == 4

    # Wait until all 4 READ handles (PP0 DRAM+VRAM, PP1 DRAM+VRAM) finish
    import time

    deadline = time.monotonic() + 15.0
    done = set()
    while time.monotonic() < deadline and "req-real" not in done:
        res = d_worker.get_transfer_results()
        done |= res.finished_recving
        time.sleep(0.002)
    assert "req-real" in done

    # Both P stages must have received the completion notification!
    got_p0 = got_p1 = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not (got_p0 and got_p1):
        for ns in p0_agent.get_new_notifs().values():
            if b"req-real-P:2" in ns:
                got_p0 = True
        for ns in p1_agent.get_new_notifs().values():
            if b"req-real-P:2" in ns:
                got_p1 = True
        time.sleep(0.002)
    assert got_p0 and got_p1

    # Byte-exact verification of DRAM + VRAM copies across both PP stages!
    torch.cuda.synchronize()
    p0_cpu = p_pp0_buf.cpu()
    p1_cpu = p_pp1_buf.cpu()
    d_gpu_cpu = d_gpu_buf.cpu()
    for src_b, dst_b in zip([0, 2, 4], [1, 3, 5]):
        assert torch.equal(d_host_l0[dst_b], p0_cpu[src_b, :host_page])
        assert torch.equal(d_host_l1[dst_b], p1_cpu[src_b, :host_page])
    for src_b, dst_b in zip([0, 2, 4], [2, 4, 6]):
        assert torch.equal(
            d_gpu_cpu[dst_b, :idx_page], p0_cpu[src_b, host_page : host_page + idx_page]
        )
        assert torch.equal(
            d_gpu_cpu[dst_b, idx_page : 2 * idx_page],
            p1_cpu[src_b, host_page : host_page + idx_page],
        )
    for src_b, dst_b in zip([1, 3], [0, 7]):
        assert torch.equal(
            d_gpu_cpu[dst_b, 2 * idx_page : 2 * idx_page + swa_page],
            p1_cpu[src_b, host_page + idx_page : host_page + idx_page + swa_page],
        )

    d_worker.shutdown()


def test_base_connector_pp_aware_handshake_noop_vs_reject():
    """Connectors that do not override set_xfer_handshake_metadata (e.g.
    MooncakeStoreConnector inside MultiConnector) must silently ignore
    pp_rank > 0 metadata, while connectors that DO override it without PP
    support must still fail closed with ValueError."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
    )

    class _NoOpSubConnector(KVConnectorBase_V1):
        pass

    class _NonPPSubConnector(KVConnectorBase_V1):
        def set_xfer_handshake_metadata(self, metadata):
            self.seen = metadata

    _NoOpSubConnector.__abstractmethods__ = frozenset()
    _NonPPSubConnector.__abstractmethods__ = frozenset()

    md_pp2 = {(0, 0): object(), (1, 0): object()}
    noop = object.__new__(_NoOpSubConnector)
    assert noop.set_xfer_handshake_metadata_pp_aware(md_pp2) is None

    non_pp = object.__new__(_NonPPSubConnector)
    with pytest.raises(ValueError, match="does not support PP-disaggregated"):
        non_pp.set_xfer_handshake_metadata_pp_aware(md_pp2)

