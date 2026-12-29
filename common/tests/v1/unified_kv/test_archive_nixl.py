# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in two-GPU UCX/CUDA archive tests without a model or scheduler process."""

import importlib
import inspect
import os
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm.v1.unified_kv.archive import (
    UKV_ARCHIVE_ACCEPT,
    UKV_ARCHIVE_ACK,
    UKV_ARCHIVE_DONE,
    UKV_ARCHIVE_OFFER,
    ArchivePage,
    ArchivePlan,
)

pytestmark = [
    pytest.mark.skipif(
        os.getenv("UNIFIED_KV_ARCHIVE_NIXL_TEST") != "1",
        reason="set UNIFIED_KV_ARCHIVE_NIXL_TEST=1 to use two GPUs and NIXL UCX",
    ),
    pytest.mark.skip_global_cleanup,
]


@pytest.mark.parametrize(
    "case", ["mixed", "producer_only", "reject_unprepared", "no_transfer_ack"]
)
def test_archive_real_nixl(case):
    if torch.version.cuda is None or torch.cuda.device_count() < 2:
        pytest.skip("two CUDA GPUs are required")
    try:
        importlib.import_module("nixl._api")
    except (ImportError, OSError) as exc:
        pytest.skip(f"NIXL dependencies are unavailable: {exc}")

    # Isolate uncertain DMA from pytest and its tensor/agent finalizers on failure.
    try:
        result = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), case],
            env={**os.environ, "NIXL_BACKEND": "UCX"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        pytest.fail(f"archive subprocess timed out:\n{output}", pytrace=False)
    assert result.returncode == 0, result.stdout
    print(result.stdout, end="")


def _make_endpoint(engine, device, *, blocks, stride, offsets):
    from nixl._api import nixl_agent, nixl_agent_config

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_worker import (
        NixlArchiveWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
        NixlPackedLayerRegion,
    )

    with torch.cuda.device(device):
        storage = (
            (
                torch.arange(
                    blocks * stride, dtype=torch.int32, device=f"cuda:{device}"
                )
                * 13
                + device * 43
            )
            % 251
        ).to(torch.uint8)
        regions = tuple(
            NixlPackedLayerRegion(
                layer_name=layer,
                namespace_id=0,
                region_ordinal=ordinal,
                payload_bytes=payload,
                slot_bytes=slot,
                frame_stride_bytes=stride,
                layer_offset_bytes=offset,
                num_blocks=blocks,
            )
            for ordinal, (layer, payload, slot, offset) in enumerate(
                zip(("a", "b"), (257, 769), (320, 832), offsets, strict=True)
            )
        )
        caches = {
            region.layer_name: storage.as_strided(
                (blocks, region.slot_bytes), (stride, 1), region.layer_offset_bytes
            )
            for region in regions
        }
        config = {"backends": ["UCX"], "num_threads": 1}
        if "device_id" in inspect.signature(nixl_agent_config).parameters:
            config["device_id"] = str(device)
        agent = nixl_agent(
            f"archive-test-{os.getpid()}-{engine}", nixl_agent_config(**config)
        )
        assert set(agent.backends) == {"UCX"}
        registered = agent.get_reg_descs(
            [(storage.data_ptr(), storage.numel(), device, "")], "VRAM"
        )
        agent.register_memory(registered, backends=["UCX"])
        descriptors = NixlBaseConnectorWorker._build_packed_layer_blocks(
            storage.data_ptr(), device, regions
        )
        local_handle = agent.prep_xfer_dlist(
            "NIXL_INIT_AGENT", agent.get_xfer_descs(descriptors, "VRAM")
        )
        metadata = NixlAgentMetadata(
            engine_id=engine,
            agent_metadata=agent.get_agent_metadata(),
            kv_caches_base_addr=[storage.data_ptr()],
            device_id=device,
            num_blocks=blocks,
            block_lens=[stride],
            kv_cache_layout="HND",
            block_size=2,
            ssm_sizes=(0, 0),
            attn_backend_name="FLASH_ATTN",
            physical_blocks_per_logical_kv_block=1,
            packed_layer_regions=regions,
            archive_protocol_version=1,
        )
        worker = SimpleNamespace(
            engine_id=engine,
            tp_rank=0,
            world_size=1,
            device_kv_caches=caches,
            local_packed_layer_regions={r.layer_name: r for r in regions},
            local_packed_layer_xfer_handle=local_handle,
            remote_packed_layer_regions={},
            remote_packed_layer_xfer_handles={},
            _remote_agents={},
            nixl_wrapper=agent,
        )
        archive = NixlArchiveWorker(worker)
        archive._max_inflight = 1
        return SimpleNamespace(
            device=device,
            storage=storage,
            registered=registered,
            metadata=msgspec.msgpack.encode(metadata),
            archive=archive,
            worker=worker,
            events=[],
            notifications=[],
        )


def _connect(local, remote):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    metadata = msgspec.msgpack.decode(remote.metadata, type=NixlAgentMetadata)
    with torch.cuda.device(local.device):
        agent = local.worker.nixl_wrapper
        remote_name = agent.add_remote_agent(metadata.agent_metadata)
        local.worker._remote_agents[metadata.engine_id] = {0: remote_name}
        descriptors = NixlBaseConnectorWorker._build_packed_layer_blocks(
            metadata.kv_caches_base_addr[0],
            metadata.device_id,
            metadata.packed_layer_regions,
        )
        remote_handle = agent.prep_xfer_dlist(
            remote_name, agent.get_xfer_descs(descriptors, "VRAM")
        )
        local.worker.remote_packed_layer_xfer_handles[metadata.engine_id] = {
            0: remote_handle
        }
        local.worker.remote_packed_layer_regions[metadata.engine_id] = {
            0: {r.layer_name: r for r in metadata.packed_layer_regions}
        }


def _command(plan, kind, **payload):
    return {
        "kind": kind,
        "archive_id": plan.archive_id,
        "plans": {plan.tp_rank: plan.to_wire()},
        **payload,
    }


def _start(endpoint, plan, kind, **payload):
    with torch.cuda.device(endpoint.device):
        endpoint.archive.start((_command(plan, kind, **payload),))


def _wait_event(pair, endpoint, kind):
    deadline = time.monotonic() + 10
    while True:
        for side in pair:
            with torch.cuda.device(side.device):
                for notifications in side.worker.nixl_wrapper.get_new_notifs().values():
                    for notification in notifications:
                        side.notifications.append(notification)
                        assert side.archive.handle_notification(notification)
                side.archive.poll()
                side.events.extend(side.archive.take_events())
        failures = [
            event for side in pair for event in side.events if event["kind"] == "failed"
        ]
        assert not failures, failures
        matches = [event for event in endpoint.events if event["kind"] == kind]
        if matches:
            assert len(matches) == 1
            return matches[0]
        if time.monotonic() >= deadline:
            states = {
                side.worker.engine_id: {
                    "events": side.events,
                    "transactions": side.archive._transfers,
                    "notifications": side.notifications,
                }
                for side in pair
            }
            raise AssertionError(f"timed out waiting for {kind}: {states}")
        time.sleep(0.001)


def _cleanup(pair):
    for endpoint in pair:
        assert not endpoint.archive._transfers
        torch.cuda.synchronize(endpoint.device)
    # No descriptor, registration or tensor is released until both ranks retire.
    for endpoint in pair:
        with torch.cuda.device(endpoint.device):
            worker = endpoint.worker
            agent = worker.nixl_wrapper
            for handles in worker.remote_packed_layer_xfer_handles.values():
                for handle in handles.values():
                    agent.release_dlist_handle(handle)
            agent.release_dlist_handle(worker.local_packed_layer_xfer_handle)
            for names in worker._remote_agents.values():
                for name in names.values():
                    agent.remove_remote_agent(name)
            agent.deregister_memory(endpoint.registered, backends=["UCX"])


def _run_case(case):
    from importlib.metadata import version

    import nixl._bindings

    pair = []
    try:
        p = _make_endpoint("p", 0, blocks=16, stride=2048, offsets=(64, 640))
        pair.append(p)
        d = _make_endpoint("d", 1, blocks=12, stride=2304, offsets=(128, 1152))
        pair.append(d)
        _connect(p, d)
        _connect(d, p)
        plan = ArchivePlan(
            archive_id="archive",
            producer_request_id="prefill",
            consumer_request_id="decode",
            prefill_request_id=7,
            request_generation=2,
            consumer_generation=9,
            handoff_epoch=3,
            producer_engine_id="p",
            consumer_engine_id="d",
            tp_size=1,
            tp_rank=0,
            num_tokens=4,
            num_prompt_tokens=2,
            token_ids=(1, 2, 3, 4),
            block_hashes=(b"hash1", b"hash2"),
            hash_block_size=2,
            hash_fingerprint="sha256:test",
            pages=(
                ArchivePage("a", 0, "producer", 2),
                ArchivePage("a", 1, "decode", 3),
                ArchivePage("b", 0, "producer", 4),
                ArchivePage("b", 1, "decode", 5),
            ),
        )
        if case == "producer_only":
            plan = replace(
                plan,
                pages=tuple(replace(page, source="producer") for page in plan.pages),
            )
        targets = tuple(
            {"layer_name": layer, "logical_page": logical, "block_id": block}
            for layer in ("a", "b")
            for logical, block in ((0, 7), (1, 8))
        )
        for index, page in enumerate(plan.pages):
            source = p if page.source == "producer" else d
            region = source.worker.local_packed_layer_regions[page.layer_name]
            with torch.cuda.device(source.device):
                pattern = (
                    torch.arange(region.payload_bytes, device=source.storage.device)
                    * 17
                    + 31 * (index + 1)
                ) % 251
                source.worker.device_kv_caches[page.layer_name][
                    page.block_id, : region.payload_bytes
                ].copy_(pattern.to(torch.uint8))
        before = {side.worker.engine_id: side.storage.cpu() for side in pair}
        expected = before["p"].clone()
        for page, target in zip(plan.pages, targets, strict=True):
            source = p if page.source == "producer" else d
            src = source.worker.local_packed_layer_regions[page.layer_name]
            dst = p.worker.local_packed_layer_regions[page.layer_name]
            src_start = src.layer_offset_bytes + page.block_id * src.frame_stride_bytes
            dst_start = (
                dst.layer_offset_bytes + target["block_id"] * dst.frame_stride_bytes
            )
            expected[dst_start : dst_start + dst.payload_bytes] = before[
                source.worker.engine_id
            ][src_start : src_start + src.payload_bytes]
            # An accidental whole-slot copy must change the target padding.
            assert not torch.equal(
                before[source.worker.engine_id][
                    src_start + src.payload_bytes : src_start + src.slot_bytes
                ],
                before["p"][dst_start + dst.payload_bytes : dst_start + dst.slot_bytes],
            )

        with torch.cuda.device(d.device):
            d.archive.offer(plan)
        _wait_event(pair, p, "offer")
        assert [event["kind"] for event in d.events] == ["offered"]
        assert p.archive.holds_request("prefill")
        assert d.archive.holds_request("decode")
        p_txn = p.archive._transfers[plan.archive_id]
        d_txn = d.archive._transfers[plan.archive_id]
        no_transfer = case in ("reject_unprepared", "no_transfer_ack")
        if not no_transfer:
            _start(p, plan, "prepare", targets=targets, request_id="prefill")
            done = _wait_event(pair, p, "done")
            assert done["payload"]["success"] is True
            assert p_txn.local_done and p_txn.local_event is None
            assert p_txn.sender_done and d_txn.sender_done and d_txn.handle is None
            assert p_txn.write_done == (case == "mixed")
            evidence = {
                msgspec.msgpack.decode(notification[len(UKV_ARCHIVE_DONE) :])[
                    "evidence"
                ]
                for notification in p.notifications
                if notification.startswith(UKV_ARCHIVE_DONE)
            }
            assert evidence == (
                {"sender_done", "write_done"} if case == "mixed" else {"sender_done"}
            )
            assert any(n.startswith(UKV_ARCHIVE_ACCEPT) for n in d.notifications)
        else:
            expected = before["p"]
        assert any(n.startswith(UKV_ARCHIVE_OFFER) for n in p.notifications)

        committed = case != "reject_unprepared"
        _start(p, plan, "ack", committed=committed)
        retired = _wait_event(pair, d, "retired")
        assert retired["payload"] == {"request_id": "decode", "committed": committed}
        acknowledgements = [
            msgspec.msgpack.decode(notification[len(UKV_ARCHIVE_ACK) :])
            for notification in d.notifications
            if notification.startswith(UKV_ARCHIVE_ACK)
        ]
        assert acknowledgements
        assert all(ack["no_transfer"] == no_transfer for ack in acknowledgements)
        if no_transfer:
            for txn in (p_txn, d_txn):
                assert txn.targets is None and txn.handle is None
                assert txn.local_done and txn.local_event is None
                assert not txn.accepted and not txn.sender_done
            assert not any(n.startswith(UKV_ARCHIVE_ACCEPT) for n in d.notifications)
            assert not any(n.startswith(UKV_ARCHIVE_DONE) for n in p.notifications)
        assert torch.equal(p.storage.cpu(), expected)
        assert torch.equal(d.storage.cpu(), before["d"])
        assert not p.archive.holds_request("prefill")
        assert not p.archive.holds_engine("d")
        assert d.archive.holds_request("decode")
        assert d.archive.take_finished() == set()
        _start(d, plan, "release", request_id="decode")
        assert d.archive.take_finished() == {"decode"}
        assert not d.archive.holds_request("decode")
        assert not d.archive.holds_engine("p")
        _start(d, plan, "release", request_id="decode")
        assert d.archive.take_finished() == set()
        _cleanup(pair)
        print(
            f"archive {case} passed; torch={torch.__version__} "
            f"cuda={torch.version.cuda} nixl={version('nixl')} "
            f"bindings={nixl._bindings.__file__}; "
            f"GPUs={[torch.cuda.get_device_name(side.device) for side in pair]}; "
            "payload and all packed-allocation canaries match; both ranks retired",
            flush=True,
        )
    except BaseException:
        traceback.print_exc()
        for endpoint in pair:
            print(
                endpoint.worker.engine_id,
                endpoint.events,
                endpoint.archive._transfers,
                endpoint.notifications,
                file=sys.stderr,
            )
        sys.stderr.flush()
        sys.stdout.flush()
        # DMA may still reference these allocations. Let process teardown own them.
        os._exit(1)


if __name__ == "__main__":
    assert os.getenv("UNIFIED_KV_ARCHIVE_NIXL_TEST") == "1"
    _run_case(sys.argv[1])
