# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GPU test: _forward_decode split-attention integration (plan step 9).

The integration contract, verified on the real FlashMLA kernel:

1. **Full-local fast path**: with split attention enabled but no remote pages,
   ``_forward_decode`` must produce output identical to the single-call path.
   This is the step 9 acceptance criterion ("split output == single-pass
   full-local").
2. **Split + merge equivalence**: when remote pages are routed to a staging
   buffer that holds the same bytes the local KV pool holds, the two-pass path
   (local pass + remote pass + LSE merge + one sink) must reproduce the
   single-pass output.
3. **Fail closed**: a non-empty remote set without an installed staging
   provider must raise rather than read garbage.

These call ``DeepseekV4FlashMLAAttention._forward_decode`` with a minimal
stand-in object carrying only the attributes that method touches, so the test
exercises the real integration code without a full model build.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.v1.attention.ops.flashmla import (
    get_mla_metadata,
    is_flashmla_sparse_supported,
)
from vllm.v1.unified_kv.admission import (
    AdmissionCommand,
    UnifiedKVAdmissionRuntimeCounters,
)
from vllm.v1.unified_kv.peer_fetch import UKV_PEER_FETCH_FAULT_CTX_KEY, PeerFetchFault
from vllm.v1.unified_kv.residency import ResidencyKey

TOKEN_BYTES = 584
HEAD_DIM_QK = 512
HEAD_DIM_V = 512

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_flashmla_sparse_supported()[0],
    reason="requires CUDA and sparse FlashMLA support",
)


def _cache(num_blocks: int, block_size: int, device: str) -> torch.Tensor:
    """Valid fp8_ds_mla cache, 3D like production: [nb, bs, 584].

    ``_forward_decode`` reshapes both caches itself (``swa_cache`` via
    ``.unsqueeze(-2)`` in the caller, ``kv_cache`` via ``.unsqueeze(-2)`` inside
    the method), so the raw tensors must be 3D to avoid ending up 5D.
    """
    t = torch.zeros(
        (num_blocks, block_size, TOKEN_BYTES), dtype=torch.uint8, device=device
    )
    t[..., :448].random_(0, 16)
    t[..., 576:584] = 127  # UE8M0 exponent 127 == 2^0
    return t


def _pattern_cache(num_blocks: int, block_size: int, device: str) -> torch.Tensor:
    """Build valid, page-distinct FP8 bytes without relying on RNG state."""
    t = torch.zeros(
        (num_blocks, block_size, TOKEN_BYTES), dtype=torch.uint8, device=device
    )
    block = torch.arange(num_blocks, device=device, dtype=torch.int32).view(-1, 1, 1)
    storage = torch.arange(block_size, device=device, dtype=torch.int32).view(1, -1, 1)
    payload = torch.arange(448, device=device, dtype=torch.int32).view(1, 1, -1)
    t[..., :448] = (block * 5 + storage * 3 + payload) % 16
    t[..., 576:584] = 127  # UE8M0 exponent 127 == 2^0
    return t


def _make_attention(device: str) -> SimpleNamespace:
    """Minimal stand-in for DeepseekV4FlashMLAAttention._forward_decode."""
    scale = torch.tensor(HEAD_DIM_QK, dtype=torch.float32, device=device).pow(-0.5)
    attn_sink = torch.full((64,), float("-inf"), dtype=torch.float32, device=device)
    swa_cache_layer = SimpleNamespace(
        kv_cache=torch.empty(0),  # replaced per-call via patch
        prefix="swa",
    )
    obj = SimpleNamespace(
        _remote_tail_graph=None,
        _remote_tail_scratch=None,
        _local_head_graph=None,
        _detect_graph=None,
        _detect_ws={},
        compress_ratio=4,
        scale=float(scale),
        attn_sink=attn_sink,
        topk_indices_buffer=None,
        swa_cache_layer=swa_cache_layer,
        prefix="model.layers.0.attn",
        padded_heads=64,
        max_model_len=16384,
        max_num_batched_tokens=2048,
        window_size=128,
        PREFILL_CHUNK_SIZE=0,
        _remote_staging_provider=None,
        _staging_provider_resolved=False,
        _einsum_recipe=(0, 0, 0),
        _tma_aligned_scales=False,
    )
    # Bind the real integration methods so _forward_decode's split path runs
    # against them instead of failing on the bare namespace.
    for name in (
        "_split_attention_enabled",
        "_resolve_staging_provider",
        "_detect_and_split_remote_pages",
        "_forward_decode_split",
        "_consume_retained_admissions",
        "_lookup_admission_command",
        "_record_install_result",
        "_emit_staged_candidate",
        "_remote_tail",
        "_remote_tail_scratch_for",
        "_local_head",
        "_detect_graph_for",
    ):
        method = getattr(DeepseekV4FlashMLAAttention, name)
        setattr(obj, name, method.__get__(obj, type(obj)))
    obj._validate_admission_command = (
        DeepseekV4FlashMLAAttention._validate_admission_command
    )
    obj._resolve_page_slots = DeepseekV4FlashMLAAttention._resolve_page_slots
    return obj


def _make_metadata(
    *,
    b: int,
    swa_window: int,
    c4a_pages: int,
    storage_block_size: int,
    device: str,
    block_table_offset: int = 0,
):
    """Build swa/attn metadata stand-ins with per-token block tables.

    ``storage_block_size`` is the compressed-token width of one C4A page. The
    metadata's ``block_size`` (original-token width) is 4x that, because
    ``_forward_decode`` derives the storage block size as
    ``block_size // compress_ratio`` with ``compress_ratio == 4``.
    ``block_table_offset`` models a producer pool with a reserved block 0.
    """
    block_size = storage_block_size * 4
    # One request per token for simplicity (b == num_decode_tokens).
    swa_idx = torch.zeros((b, 1, swa_window), dtype=torch.int32, device=device)
    swa_lens = torch.full((b,), swa_window, dtype=torch.int32, device=device)
    is_valid = torch.ones((b,), dtype=torch.bool, device=device)
    token_to_req = torch.arange(b, dtype=torch.int32, device=device)
    req_id_per_token = torch.arange(b, dtype=torch.int32, device=device)

    # block table: [b, c4a_pages] with every entry local (>= 0).
    block_table = torch.zeros((b, c4a_pages), dtype=torch.int32, device=device)
    for r in range(b):
        block_table[r] = torch.arange(
            block_table_offset,
            block_table_offset + c4a_pages,
            dtype=torch.int32,
            device=device,
        )

    swa_meta = SimpleNamespace(
        num_decodes=b,
        num_prefills=0,
        num_decode_tokens=b,
        unified_kv_request_ids=tuple(f"r{i}" for i in range(b)),
        num_prefill_tokens=0,
        is_valid_token=is_valid,
        token_to_req_indices=token_to_req,
        decode_swa_indices=swa_idx,
        decode_swa_lens=swa_lens,
        block_table=block_table,
        tile_sched_c4a=get_mla_metadata()[0],
        tile_sched_c4a_remote=get_mla_metadata()[0],
    )
    attn_meta = SimpleNamespace(
        num_reqs=b,
        block_table=block_table,
        block_size=block_size,  # original-token width; _forward_decode divides by 4
        req_id_per_token=req_id_per_token,
        topk_tokens=8,
    )
    return swa_meta, attn_meta


def _run_decode(
    attn,
    *,
    b: int,
    swa_window: int,
    c4a_pages: int,
    storage_block_size: int,
    topk_flat: torch.Tensor,
    device: str,
    remote_provider=None,
    swa_cache=None,
    kv_cache=None,
    q=None,
    block_table_offset: int = 0,
):
    """Run one _forward_decode call with shared caches (default: fresh).

    Callers that need bit-identical inputs across two runs must pass the same
    ``swa_cache`` / ``kv_cache`` tensors; otherwise each call draws fresh random
    cache bytes and the outputs differ for that reason alone.
    """
    if swa_cache is None:
        swa_cache = _cache(2 * b, swa_window, device)
    if kv_cache is None:
        kv_cache = _cache(c4a_pages * 2, storage_block_size, device)
    attn.swa_cache_layer.kv_cache = swa_cache
    attn.topk_indices_buffer = topk_flat
    attn._remote_staging_provider = remote_provider

    swa_meta, attn_meta = _make_metadata(
        b=b,
        swa_window=swa_window,
        c4a_pages=c4a_pages,
        storage_block_size=storage_block_size,
        device=device,
        block_table_offset=block_table_offset,
    )
    if q is None:
        q = torch.randn((b, 64, HEAD_DIM_QK), dtype=torch.bfloat16, device=device)
    output = torch.zeros((b, 64, HEAD_DIM_V), dtype=torch.bfloat16, device=device)

    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with override_forward_context(ctx), torch.inference_mode():
        DeepseekV4FlashMLAAttention._forward_decode(
            attn,
            q=q,
            kv_cache=kv_cache,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            swa_only=False,
            output=output,
        )
    torch.accelerator.synchronize()
    return output


def _topk(
    tokens: int, topk: int, device: str, storage_block_size: int = 16
) -> torch.Tensor:
    """Flat [tokens, topk] compressed-token indices spanning distinct pages.

    Production top-k spans many KV pages, and FlashMLA's extra path requires
    the selected slots to live on distinct pages (same-page multi-offset slots
    return NaN). Indices ``i * storage_block_size`` put each selected token at
    offset 0 of a different page, which is both valid and page-distinct.
    """
    idx = torch.arange(topk, dtype=torch.int32, device=device) * storage_block_size
    return idx.unsqueeze(0).expand(tokens, topk).contiguous()


def _staging_provider_copy_from_pool(
    *,
    kv_cache: torch.Tensor,
    storage_block_size: int,
    device: str,
    admission_command: AdmissionCommand | None = None,
):
    """Provider whose staging holds copies of the local C4A pages.

    Remote pages read the same bytes they would read locally, so split + merge
    must equal the single pass. Returns an object with a ``remote_indices`` and
    ``remote_lens`` prebuilt to cover *all* selected pages (all-remote case).
    """

    class Provider:
        def __init__(self):
            self.events = []
            self.copy_page_keys = []
            self.admission_command = admission_command

        def submit(
            self,
            *,
            req_ids,
            is_valid,
            topk_indices,
            is_remote,
            storage_block_size,
            request_ids=None,
        ):
            self.events.append("submit")
            slot = torch.where(
                is_remote,
                topk_indices // storage_block_size,
                torch.full_like(topk_indices, -1),
            )
            slot_ids = torch.where(
                slot >= 0,
                slot * storage_block_size + (topk_indices % storage_block_size),
                torch.full_like(topk_indices, -1),
            ).unsqueeze(1)
            lens = (slot >= 0).sum(dim=1).to(torch.int32)
            page_slots = ()
            if request_ids is not None:
                page_slots_by_key = {}
                for token_idx in range(topk_indices.shape[0]):
                    for topk_idx in range(topk_indices.shape[1]):
                        if not bool(is_remote[token_idx, topk_idx]):
                            continue
                        key = ResidencyKey(
                            0,
                            request_ids[token_idx],
                            int(topk_indices[token_idx, topk_idx])
                            // storage_block_size,
                        )
                        page_slots_by_key[key] = int(slot[token_idx, topk_idx])
                page_slots = tuple(page_slots_by_key.items())
            return SimpleNamespace(
                staging_cache=kv_cache.clone(),
                remote_indices=slot_ids,
                remote_lens=lens,
                fetch_epoch=1,
                page_slots=page_slots,
            )

        def wait(self, prepared):
            self.events.append("wait")

        def wait_stream(self, prepared):
            self.events.append("wait_stream")

        def wait_host(self, prepared):
            self.events.append("wait_host")

        def lookup_admission_command(self, identity):
            if (
                self.admission_command is not None
                and identity == self.admission_command.identity
            ):
                return self.admission_command
            return None

        def copy_staged_page_to_persistent(
            self, prepared, target_cache, target_block_id, *, page_key=None
        ):
            self.events.append("copy")
            self.copy_page_keys.append(page_key)
            if page_key is not None:
                slot = dict(prepared.page_slots)[page_key]
                target_cache[target_block_id].copy_(prepared.staging_cache[slot])

        def record_admission_result(self, result):
            self.events.append("result")

        def retain(self, prepared, *, page_key=None):
            self.events.append("retain")
            if page_key is None:
                return prepared.page_slots
            return tuple(
                (key, slot) for key, slot in prepared.page_slots if key == page_key
            )

        def retained_candidates(self, fetch_epoch=None):
            return ()

        def release_after_current_stream(self, prepared):
            self.events.append("release")

        def abort(self, prepared):
            self.events.append("abort")

    return Provider()


def _real_provider_from_pool(
    kv_pool,
    storage_block_size,
    device,
    *,
    command_lookup=None,
    result_sink=None,
    candidate_sink=None,
    copy_sink=None,
    retained_sink=None,
    rejected_sink=None,
):
    from vllm.v1.unified_kv.residency import ResidencyStateStore
    from vllm.v1.unified_kv.staging import StagingArena, StagingArenaGeometry
    from vllm.v1.unified_kv.staging_fetch import StagingPageGeometry
    from vllm.v1.unified_kv.staging_provider import UnifiedKVStagingProvider

    page_bytes = storage_block_size * 584
    arena = StagingArena(
        StagingArenaGeometry(
            capacity_pages=16,
            page_bytes=page_bytes,
            storage_block_size=storage_block_size,
            required_pages=16,
            cap_pages=16,
        ),
        device=device,
    )

    class Ticket:
        def wait(self, timeout_s=None):
            pass

        def close(self):
            pass

    class Backend:
        layer_geometries = {}

        def submit_batch(self, pages):
            for page in pages:
                block = kv_pool[page.logical_page_id + 1]
                arena.buffer[page.staging_slot, :page_bytes].view_as(block).copy_(block)
            return Ticket()

        def finish_requests(self, finished_req_ids):
            pass

    geometry = StagingPageGeometry(
        storage_block_size=storage_block_size,
        payload_bytes=page_bytes,
        source_slot_bytes=page_bytes,
        destination_slot_bytes=page_bytes,
    )
    Backend.layer_geometries = {"model.layers.0.attn": geometry}
    return UnifiedKVStagingProvider(
        arena=arena,
        fetch_backend=Backend(),
        layer_name="model.layers.0.attn",
        namespace_id=0,
        geometry=geometry,
        residency_store=ResidencyStateStore(),
        command_lookup=command_lookup,
        result_sink=result_sink,
        candidate_sink=candidate_sink,
        copy_sink=copy_sink,
        retained_sink=retained_sink,
        rejected_sink=rejected_sink,
    )


@pytest.fixture(autouse=True)
def _not_capturing_cudagraph(monkeypatch):
    # monitor.cudagraph_capturing_enabled defaults True in a fresh process,
    # and the Unified KV split gate reads it as a startup-pass signal. These
    # tests never capture, so pin it False or the split path stays off and
    # all-remote block tables reach kernels that reject them.
    monkeypatch.setattr(
        "vllm.compilation.monitor.cudagraph_capturing_enabled", False
    )


@pytest.fixture
def env():
    torch.manual_seed(0)
    return dict(
        device="cuda",
        b=8,
        swa_window=128,
        c4a_pages=8,
        block_size=16,  # storage page 16
    )


def test_full_local_fast_path_matches_single_pass(env):
    """No remote pages -> split path must not change the output."""
    device = env["device"]
    b = env["b"]
    block_size = env["block_size"]

    # Shared caches so the two runs differ only in the split flag, not in the
    # random cache bytes they draw.
    swa_cache = _cache(2 * b, env["swa_window"], device)
    kv_cache = _cache(env["c4a_pages"] * 2, block_size, device)
    topk = _topk(b, 8, device)  # all local (block table all >= 0)

    # Force split attention ON but with a fully local table.
    attn = _make_attention(device)
    attn._split_attention_enabled = lambda: True
    provider = _real_provider_from_pool(kv_cache, block_size, device)
    out_split = _run_decode(
        attn,
        b=b,
        swa_window=env["swa_window"],
        c4a_pages=env["c4a_pages"],
        storage_block_size=block_size,
        topk_flat=topk,
        device=device,
        swa_cache=swa_cache,
        kv_cache=kv_cache,
        remote_provider=provider,
    )

    # Same config with split OFF must be identical.
    attn2 = _make_attention(device)
    attn2._split_attention_enabled = lambda: False
    out_single = _run_decode(
        attn2,
        b=b,
        swa_window=env["swa_window"],
        c4a_pages=env["c4a_pages"],
        storage_block_size=block_size,
        topk_flat=topk,
        device=device,
        swa_cache=swa_cache,
        kv_cache=kv_cache,
    )

    assert torch.equal(out_split, out_single), (
        "split fast path diverged from single pass on a full-local table"
    )


def test_split_merge_equals_single_pass_when_staged(env):
    """Two passes + LSE merge reproduce the single pass bit-for-bit."""
    device = env["device"]
    b = env["b"]
    block_size = env["block_size"]

    topk = _topk(b, 8, device)
    q = torch.randn((b, 64, HEAD_DIM_QK), dtype=torch.bfloat16, device=device)
    # Share all inputs between the single and split passes. Comparing fresh
    # caches would only test random input differences, not split equivalence.
    swa_cache = _cache(2 * b, env["swa_window"], device)
    kv_cache = _cache(env["c4a_pages"] * 2, block_size, device)

    # Single pass baseline (split disabled).
    attn_single = _make_attention(device)
    attn_single._split_attention_enabled = lambda: False
    out_single = _run_decode(
        attn_single,
        b=b,
        swa_window=env["swa_window"],
        c4a_pages=env["c4a_pages"],
        storage_block_size=block_size,
        topk_flat=topk,
        device=device,
        swa_cache=swa_cache,
        kv_cache=kv_cache,
        q=q,
    )

    # Split path with ALL pages treated as remote, staged from a copy of the
    # pool. The provider returns a staging cache identical to the local KV, so
    # the remote pass reads exactly the bytes the single pass read.
    attn = _make_attention(device)
    attn._split_attention_enabled = lambda: True
    kv_cache_before_admission = kv_cache.clone()
    attn.swa_cache_layer.kv_cache = swa_cache
    attn.topk_indices_buffer = topk
    admission_command = AdmissionCommand(
        request_id="r0",
        namespace_id=0,
        layer_name=attn.prefix,
        logical_page_id=0,
        staging_fetch_epoch=1,
        staged_version=1,
        target_block_id=15,
    )
    provider = _staging_provider_copy_from_pool(
        kv_cache=kv_cache,
        storage_block_size=block_size,
        device=device,
        admission_command=admission_command,
    )
    attn._remote_staging_provider = provider

    swa_meta, attn_meta = _make_metadata(
        b=b,
        swa_window=env["swa_window"],
        c4a_pages=env["c4a_pages"],
        storage_block_size=block_size,
        device=device,
    )
    # Mark every selected page remote so the split path actually engages.
    block_table = attn_meta.block_table.clone().fill_(-1)
    attn_meta.block_table = block_table
    swa_meta.block_table = block_table
    # The local pass must then have zero valid indices; merge is identity-ish
    # but must still produce finite output matching the single pass because the
    # remote pass reads identical bytes.

    output = torch.zeros((b, 64, HEAD_DIM_V), dtype=torch.bfloat16, device=device)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with override_forward_context(ctx), torch.inference_mode():
        DeepseekV4FlashMLAAttention._forward_decode(
            attn,
            q=q,
            kv_cache=kv_cache,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            swa_only=False,
            output=output,
        )
    torch.accelerator.synchronize()

    # The remote pass reads identical bytes to the single pass, so merged
    # output must match to within fp8 dequant noise.
    assert output.shape == out_single.shape
    assert torch.isfinite(output).all()
    diff = (output.float() - out_single.float()).abs().max().item()
    assert diff < 1e-2, f"split+merge diverged from single pass: max|diff|={diff}"
    assert provider.events[:2] == ["submit", "wait_stream"]
    assert provider.events[-1] == "release"
    assert provider.events.count("retain") == 63
    assert provider.copy_page_keys == [ResidencyKey(0, "r0", 0)]
    assert provider.events.index("copy") < provider.events.index("result")
    assert provider.events.index("result") < provider.events.index("release")
    # The command promotes page 0 into its explicit target block. Pages without
    # commands remain staging-only and must not modify any persistent block.
    assert torch.equal(kv_cache[15], kv_cache_before_admission[0])
    unchanged_blocks = [
        block_id for block_id in range(kv_cache.shape[0]) if block_id != 15
    ]
    assert torch.equal(
        kv_cache[unchanged_blocks], kv_cache_before_admission[unchanged_blocks]
    )


def test_peer_fetch_fault_is_deferred_and_stays_sticky(env):
    """A terminal peer-fetch fault must not unwind out of the split path.

    Raising mid-layer would skip this rank's remaining collectives (e.g. the
    o_proj all-reduce) while sibling TP ranks proceed into them, deadlocking
    on NCCL. Instead the fault must be recorded on the forward context and
    _forward_decode_split must return normally, so gpu_model_runner can raise
    on every rank together after the full forward pass.
    """
    device = env["device"]
    b = env["b"]
    block_size = env["block_size"]

    attn = _make_attention(device)
    attn._split_attention_enabled = lambda: True
    swa_cache = _cache(2 * b, env["swa_window"], device)
    kv_cache = _cache(env["c4a_pages"] * 2, block_size, device)
    attn.swa_cache_layer.kv_cache = swa_cache
    attn.topk_indices_buffer = _topk(b, 8, device)

    provider = _staging_provider_copy_from_pool(
        kv_cache=kv_cache, storage_block_size=block_size, device=device
    )

    def _wait_raises_fault(prepared):
        provider.events.append("wait_host")
        raise PeerFetchFault(4, 123)

    provider.wait_host = _wait_raises_fault
    attn._remote_staging_provider = provider

    swa_meta, attn_meta = _make_metadata(
        b=b,
        swa_window=env["swa_window"],
        c4a_pages=env["c4a_pages"],
        storage_block_size=block_size,
        device=device,
    )
    # Mark every selected page remote so the split path actually engages.
    block_table = attn_meta.block_table.clone().fill_(-1)
    attn_meta.block_table = block_table
    swa_meta.block_table = block_table

    q = torch.randn((b, 64, HEAD_DIM_QK), dtype=torch.bfloat16, device=device)
    output = torch.zeros((b, 64, HEAD_DIM_V), dtype=torch.bfloat16, device=device)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with (
        override_forward_context(ctx),
        torch.inference_mode(),
    ):
        # Must not raise: the fault is deferred, not propagated.
        DeepseekV4FlashMLAAttention._forward_decode(
            attn,
            q=q,
            kv_cache=kv_cache,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            swa_only=False,
            output=output,
        )
        torch.accelerator.synchronize()
        assert ctx.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] == (4, 123)
        assert provider.events == ["submit", "wait_stream", "wait_host", "abort"]

        # A second layer in the same step must see the sticky flag and skip
        # the fetch entirely rather than risk retriggering the fault.
        provider.events.clear()
        DeepseekV4FlashMLAAttention._forward_decode_split(
            attn,
            q=q,
            swa_cache=swa_cache,
            kv_cache=kv_cache,
            persistent_kv_cache=None,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            split_miss=SimpleNamespace(is_remote=torch.ones_like(block_table).bool()),
            num_decodes=b,
            num_decode_tokens=b,
            block_size=block_size,
            topk_indices=attn.topk_indices_buffer,
            # Fault short-circuits before the local pass reads these.
            global_local=None,
            local_lens=None,
            tile_metadata=None,
            output=output,
        )
        assert provider.events == []


def test_worker_placement_releases_without_scheduler_admission(env):
    device = env["device"]
    b = env["b"]
    block_size = env["block_size"]
    c4a_pages = env["c4a_pages"]
    swa_cache = _cache(2 * b, env["swa_window"], device)
    kv_cache = _cache(c4a_pages * 2, block_size, device)
    topk = _topk(b, 8, device)
    q = torch.randn((b, 64, HEAD_DIM_QK), dtype=torch.bfloat16, device=device)
    provider = _staging_provider_copy_from_pool(
        kv_cache=kv_cache,
        storage_block_size=block_size,
        device=device,
    )

    def forbidden_scheduler_api(*args, **kwargs):
        raise AssertionError("worker placement entered a scheduler admission API")

    provider.lookup_admission_command = forbidden_scheduler_api
    provider.lookup_admission_commands = forbidden_scheduler_api
    provider.record_admission_result = forbidden_scheduler_api
    provider.retain = forbidden_scheduler_api
    provider.retained_candidates = forbidden_scheduler_api

    class WorkerLRU:
        def __init__(self):
            self.events = []

        def sync_row(self, **kwargs):
            self.events.append(("sync", kwargs["request_id"]))

        def touch(self, **kwargs):
            self.events.append(("touch", kwargs["request_id"]))

        def plan(self, **kwargs):
            request_id = kwargs["request_id"]
            self.events.append(("plan", request_id))
            if request_id != "r0":
                return [], False
            return [
                SimpleNamespace(
                    request_id="r0",
                    logical_page_id=0,
                    target_block_id=15,
                    group_idx=0,
                    victim_logical_page_id=7,
                )
            ], False

        def commit(self, remaps, **kwargs):
            self.events.append(("commit", len(remaps)))

    worker_lru = WorkerLRU()
    patches = []
    attn = _make_attention(device)
    attn._split_attention_enabled = lambda: True
    attn._staging_provider_resolved = True
    attn._remote_staging_provider = provider
    attn._consume_retained_admissions = forbidden_scheduler_api
    attn.swa_cache_layer.kv_cache = swa_cache
    attn.topk_indices_buffer = topk
    swa_meta, attn_meta = _make_metadata(
        b=b,
        swa_window=env["swa_window"],
        c4a_pages=c4a_pages,
        storage_block_size=block_size,
        device=device,
    )
    table = attn_meta.block_table.clone().fill_(-1)
    attn_meta.block_table = table
    swa_meta.block_table = table
    swa_meta.unified_kv_request_generations = (0,) * b
    swa_meta.unified_kv_prompt_lens = (c4a_pages * block_size,) * b
    swa_meta.seq_lens = torch.full(
        (b,), c4a_pages * block_size, dtype=torch.int32, device=device
    )
    attn_meta.unified_kv_worker_lru = worker_lru
    attn_meta.unified_kv_group_idx = 0
    attn_meta.unified_kv_worker_row = lambda *args: tuple(range(c4a_pages))
    attn_meta.unified_kv_worker_patch = patches.append
    output = torch.zeros((b, 64, HEAD_DIM_V), dtype=torch.bfloat16, device=device)

    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with (
        override_forward_context(ctx),
        torch.inference_mode(),
        mock.patch(
            "vllm.models.deepseek_v4.nvidia.flashmla.get_unified_kv_config",
            return_value=SimpleNamespace(worker_page_placement=True),
        ),
    ):
        DeepseekV4FlashMLAAttention._forward_decode(
            attn,
            q=q,
            kv_cache=kv_cache,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            swa_only=False,
            output=output,
        )
    torch.accelerator.synchronize()

    assert torch.isfinite(output).all()
    assert provider.events == ["submit", "wait_stream", "wait_host", "copy", "release"]
    assert [event[0] for event in worker_lru.events[:4]] == [
        "sync",
        "touch",
        "plan",
        "commit",
    ]
    assert len(patches) == 1
    assert patches[0].logical_page_id == 0


def test_worker_placement_missing_metadata_fails_closed(env):
    attn = _make_attention(env["device"])
    attn._remote_staging_provider = object()

    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with (
        override_forward_context(ctx),
        mock.patch(
            "vllm.models.deepseek_v4.nvidia.flashmla.get_unified_kv_config",
            return_value=SimpleNamespace(worker_page_placement=True),
        ),
        pytest.raises(RuntimeError, match="worker page placement metadata"),
    ):
        DeepseekV4FlashMLAAttention._forward_decode_split(
            attn,
            q=None,
            swa_cache=None,
            kv_cache=None,
            persistent_kv_cache=torch.empty(1, device=env["device"]),
            swa_metadata=SimpleNamespace(
                unified_kv_request_ids=("r0",),
                seq_lens=torch.ones(1, device=env["device"]),
            ),
            attn_metadata=SimpleNamespace(),
            split_miss=None,
            num_decodes=1,
            num_decode_tokens=1,
            block_size=16,
            topk_indices=None,
            # The metadata check fires before the local pass reads these.
            global_local=None,
            local_lens=None,
            tile_metadata=None,
            output=None,
        )


def test_missing_provider_fails_closed(env):
    """A non-empty remote set without a staging provider must raise."""
    device = env["device"]
    b = env["b"]
    block_size = env["block_size"]

    attn = _make_attention(device)
    attn._split_attention_enabled = lambda: True

    swa_cache = _cache(2 * b, env["swa_window"], device)
    kv_cache = _cache(env["c4a_pages"] * 2, block_size, device)
    attn.swa_cache_layer.kv_cache = swa_cache
    attn.topk_indices_buffer = _topk(b, 8, device)
    # No provider installed.

    swa_meta, attn_meta = _make_metadata(
        b=b,
        swa_window=env["swa_window"],
        c4a_pages=env["c4a_pages"],
        storage_block_size=block_size,
        device=device,
    )
    attn_meta.block_table = attn_meta.block_table.clone().fill_(-1)
    swa_meta.block_table = attn_meta.block_table

    q = torch.randn((b, 64, HEAD_DIM_QK), dtype=torch.bfloat16, device=device)
    output = torch.zeros((b, 64, HEAD_DIM_V), dtype=torch.bfloat16, device=device)
    with torch.inference_mode(), pytest.raises(AssertionError, match="staging"):
        DeepseekV4FlashMLAAttention._forward_decode(
            attn,
            q=q,
            kv_cache=kv_cache,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            swa_only=False,
            output=output,
        )


def test_resolve_staging_provider_from_registry(env):
    """_resolve_staging_provider pulls the registered provider for this layer."""
    from unittest import mock

    from vllm.v1.unified_kv.staging_registry import (
        clear_staging_providers,
        register_staging_provider,
    )

    device = env["device"]
    attn = _make_attention(device)
    assert attn._remote_staging_provider is None

    fake = object()
    register_staging_provider(attn.prefix, fake)
    try:
        with mock.patch(
            "vllm.models.deepseek_v4.nvidia.flashmla.get_unified_kv_config",
            return_value=SimpleNamespace(split_attention_enabled=True),
        ):
            attn._resolve_staging_provider()
        assert attn._remote_staging_provider is fake
    finally:
        clear_staging_providers()


def test_resolve_staging_provider_missing_registration_stays_none(env):
    """No registered provider -> keep None so the split pass fails closed."""
    from unittest import mock

    device = env["device"]
    attn = _make_attention(device)

    with mock.patch(
        "vllm.models.deepseek_v4.nvidia.flashmla.get_unified_kv_config",
        return_value=SimpleNamespace(split_attention_enabled=True),
    ):
        attn._resolve_staging_provider()
    assert attn._remote_staging_provider is None


def test_resolve_staging_provider_split_disabled_is_noop(env):
    """split_attention_enabled False must not even consult the registry."""
    from unittest import mock

    from vllm.v1.unified_kv.staging_registry import (
        clear_staging_providers,
        register_staging_provider,
    )

    device = env["device"]
    attn = _make_attention(device)
    register_staging_provider(attn.prefix, object())
    try:
        with mock.patch(
            "vllm.models.deepseek_v4.nvidia.flashmla.get_unified_kv_config",
            return_value=SimpleNamespace(split_attention_enabled=False),
        ):
            attn._resolve_staging_provider()
        assert attn._remote_staging_provider is None
    finally:
        clear_staging_providers()


def test_mixed_residency_split_with_real_provider(env):
    """Mixed local/remote with the real UnifiedKVStagingProvider.

    A subset of pages is marked remote (block table -1). The real provider
    gathers them from the same pool the local pages live in, so remote bytes
    equal local bytes and split + merge must reproduce the all-local single
    pass. Exercises the actual arena claim + block_id_resolver + gather path.
    """
    device = env["device"]
    b = env["b"]
    block_size = env["block_size"]
    c4a_pages = env["c4a_pages"]
    swa_window = env["swa_window"]

    # Shared pool: local pages and (via resolver) remote pages read it. Fill
    # each block with a page-distinct pattern so a wrong-block gather produces
    # a measurable output difference rather than vanishing in tiny fp8 values.
    kv_pool = _cache(c4a_pages * 2, block_size, device)
    for p in range(kv_pool.shape[0]):
        kv_pool[p, :, 0] = (p * 3) % 16  # distinct first byte plane per block
    swa_cache = _cache(2 * b, swa_window, device)
    topk = _topk(b, 8, device)  # spans pages 0..7
    q = torch.randn((b, 64, HEAD_DIM_QK), dtype=torch.bfloat16, device=device)

    # All-local reference (split disabled).
    attn_ref = _make_attention(device)
    attn_ref._split_attention_enabled = lambda: False
    attn_ref.swa_cache_layer.kv_cache = swa_cache
    attn_ref.topk_indices_buffer = topk
    out_single = _run_decode(
        attn_ref,
        b=b,
        swa_window=swa_window,
        c4a_pages=c4a_pages,
        storage_block_size=block_size,
        topk_flat=topk,
        device=device,
        swa_cache=swa_cache,
        kv_cache=kv_pool,
        q=q,
        block_table_offset=1,
    )

    # Split enabled: pages 2,3 are remote; the rest local.
    attn = _make_attention(device)
    attn._split_attention_enabled = lambda: True
    attn.swa_cache_layer.kv_cache = swa_cache
    attn.topk_indices_buffer = topk
    provider = _real_provider_from_pool(kv_pool, block_size, device)
    attn._remote_staging_provider = provider

    swa_meta, attn_meta = _make_metadata(
        b=b,
        swa_window=swa_window,
        c4a_pages=c4a_pages,
        storage_block_size=block_size,
        device=device,
        block_table_offset=1,
    )
    # Mark pages 2 and 3 remote for the first request only; the rest keep
    # their local block id (page id + the reserved producer block). This is
    # the mixed-residency case: most requests are fully local, one request
    # pulls two remote pages.
    table = attn_meta.block_table.clone()
    table[0, 2] = -1
    table[0, 3] = -1
    attn_meta.block_table = table
    swa_meta.block_table = table

    output = torch.zeros((b, 64, HEAD_DIM_V), dtype=torch.bfloat16, device=device)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with override_forward_context(ctx), torch.inference_mode():
        DeepseekV4FlashMLAAttention._forward_decode(
            attn,
            q=q,
            kv_cache=kv_pool,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            swa_only=False,
            output=output,
        )
    torch.accelerator.synchronize()

    # The split path must actually have run: the provider gathered the two
    # remote pages into the arena. Without this, the test would pass even if
    # split attention never engaged (a fast-path fallthrough would also match
    # the single pass trivially).
    arena = provider._arena.buffer
    assert arena is not None and (arena.sum() > 0).item(), (
        "provider never gathered: split attention did not engage"
    )
    retained = provider.retained_candidates()
    assert len(retained) == 2
    assert {entry.key.logical_page_id for entry in retained} == {2, 3}

    # Remote pages 2/3 were gathered from the pool; local pages read the pool
    # directly. Both passes see identical bytes, so the merged output must
    # match the all-local single pass within fp8 dequant noise.
    assert output.shape == out_single.shape
    assert torch.isfinite(output).all()
    diff = (output.float() - out_single.float()).abs().max().item()
    assert diff < 1e-2, f"mixed split+merge diverged: max|diff|={diff}"


def test_mixed_residency_provider_gathers_only_remote(env):
    """The real provider must fetch exactly the remote pages, not local ones."""
    device = env["device"]
    block_size = env["block_size"]
    c4a_pages = env["c4a_pages"]

    kv_pool = _cache(c4a_pages * 2, block_size, device)
    provider = _real_provider_from_pool(kv_pool, block_size, device)

    # Only page 3 of request r0 is remote.
    req_ids = torch.tensor([0, 0], dtype=torch.int32)
    is_valid = torch.tensor([True, True])
    topk2 = torch.tensor(
        [
            [3 * block_size, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    is_remote = torch.tensor(
        [
            [True, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    staging, remote_idx, remote_lens = provider(
        req_ids=req_ids,
        is_valid=is_valid,
        topk_indices=topk2,
        is_remote=is_remote,
        storage_block_size=block_size,
        request_ids=("r0", "r1"),
    )

    # One remote page -> one arena slot; token 1 has no remote selection.
    assert remote_lens.tolist() == [1, 0]
    slot = int(remote_idx[0, 0, 0]) // block_size
    # Slot content came from producer block (page 3 + 1 == 4).
    assert (staging[slot] == kv_pool[4]).all().item()


def test_admission_runtime_gpu_smoke(env):
    """Exercise one install and one retained page through FlashMLA decode."""
    from vllm.v1.unified_kv.admission import AdmissionResult

    device = env["device"]
    block_size = env["block_size"]
    b = 1
    c4a_pages = 2
    target_block_id = 4
    unmatched_target_block_id = 3

    kv_pool = _pattern_cache(5, block_size, device)
    kv_pool[target_block_id].fill_(0x5A)
    kv_pool[unmatched_target_block_id].fill_(0xA5)
    source_page = kv_pool[1].clone()
    unmatched_before = kv_pool[unmatched_target_block_id].clone()
    target_before = kv_pool[target_block_id].clone()
    swa_cache = _cache(2 * b, env["swa_window"], device)
    topk = _topk(b, 2, device, block_size)
    q = torch.arange(b * 64 * HEAD_DIM_QK, dtype=torch.float32, device=device).reshape(
        b, 64, HEAD_DIM_QK
    )
    q = ((q % 17) - 8).to(torch.bfloat16)

    events = []
    candidates = []
    acks = []
    counters = UnifiedKVAdmissionRuntimeCounters()
    command = AdmissionCommand(
        request_id="r0",
        namespace_id=0,
        layer_name="model.layers.0.attn",
        logical_page_id=0,
        staging_fetch_epoch=1,
        staged_version=2,
        target_block_id=target_block_id,
    )

    def command_lookup(identity):
        return command if identity == command.identity else None

    def result_sink(result):
        assert isinstance(result, AdmissionResult)
        events.append("ack")
        acks.append(result)

    def candidate_sink(candidate):
        events.append("candidate")
        candidates.append(candidate)

    def copy_sink(count):
        events.extend(["copy"] * count)
        counters.record_worker_copy(count)

    def retained_sink(count, occupancy):
        if count:
            events.extend(["retain"] * count)
            counters.record_worker_retained(count)
        counters.set_retained_occupancy(occupancy)

    def rejected_sink(count):
        counters.record_worker_rejected(count)

    provider = _real_provider_from_pool(
        kv_pool,
        block_size,
        device,
        command_lookup=command_lookup,
        result_sink=result_sink,
        candidate_sink=candidate_sink,
        copy_sink=copy_sink,
        retained_sink=retained_sink,
        rejected_sink=rejected_sink,
    )
    original_release = provider.release_after_current_stream

    def release_after_current_stream(prepared):
        events.append("release")
        original_release(prepared)

    provider.release_after_current_stream = release_after_current_stream

    def run(provider, pool):
        attn = _make_attention(device)
        attn._split_attention_enabled = lambda: True
        attn.swa_cache_layer.kv_cache = swa_cache
        attn.topk_indices_buffer = topk
        attn._remote_staging_provider = provider
        swa_meta, attn_meta = _make_metadata(
            b=b,
            swa_window=env["swa_window"],
            c4a_pages=c4a_pages,
            storage_block_size=block_size,
            device=device,
        )
        table = attn_meta.block_table.clone().fill_(-1)
        attn_meta.block_table = table
        swa_meta.block_table = table
        output = torch.zeros((b, 64, HEAD_DIM_V), dtype=torch.bfloat16, device=device)
        ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        with override_forward_context(ctx), torch.inference_mode():
            DeepseekV4FlashMLAAttention._forward_decode(
                attn,
                q=q,
                kv_cache=pool,
                swa_metadata=swa_meta,
                attn_metadata=attn_meta,
                swa_only=False,
                output=output,
            )
        torch.accelerator.synchronize()
        return output

    output = run(provider, kv_pool)

    assert provider._geometry.payload_bytes == block_size * TOKEN_BYTES
    assert provider._arena.geometry.page_bytes == block_size * TOKEN_BYTES
    assert torch.equal(kv_pool[target_block_id], source_page)
    assert torch.equal(kv_pool[unmatched_target_block_id], unmatched_before)
    assert not torch.equal(kv_pool[target_block_id], target_before)
    assert torch.isfinite(output).all()
    assert events == ["copy", "ack", "retain", "candidate", "release"]
    assert candidates[0].logical_page_id == 1
    assert acks[0].target_block_id == target_block_id
    assert counters.worker_copy == 1
    assert counters.worker_retained == 1
    assert counters.retained_occupancy == 1
    assert counters.worker_rejected == 0

    # With no matching command, the remote pass remains observational only:
    # no persistent destination is touched, while both pages become candidates.
    neutral_pool = kv_pool.clone()
    neutral_pool[target_block_id].copy_(target_before)
    neutral_pool[unmatched_target_block_id].copy_(unmatched_before)
    neutral_before = neutral_pool.clone()
    neutral_events = []
    neutral_candidates = []
    neutral_counters = UnifiedKVAdmissionRuntimeCounters()

    def neutral_candidate_sink(candidate):
        neutral_events.append("candidate")
        neutral_candidates.append(candidate)

    def neutral_retained_sink(count, occupancy):
        if count:
            neutral_events.extend(["retain"] * count)
            neutral_counters.record_worker_retained(count)
        neutral_counters.set_retained_occupancy(occupancy)

    neutral_provider = _real_provider_from_pool(
        neutral_pool,
        block_size,
        device,
        command_lookup=lambda identity: None,
        candidate_sink=neutral_candidate_sink,
        retained_sink=neutral_retained_sink,
    )
    neutral_release = neutral_provider.release_after_current_stream

    def neutral_release_after_current_stream(prepared):
        neutral_events.append("release")
        neutral_release(prepared)

    neutral_provider.release_after_current_stream = neutral_release_after_current_stream
    neutral_output = run(neutral_provider, neutral_pool)
    assert torch.equal(neutral_pool, neutral_before)
    assert torch.isfinite(neutral_output).all()
    assert neutral_events == ["retain", "candidate", "retain", "candidate", "release"]
    assert len(neutral_candidates) == 2
    assert neutral_counters.worker_retained == 2
    assert neutral_counters.retained_occupancy == 2

    for owner in (provider, neutral_provider):
        for entry in owner.retained_candidates():
            owner.release_retained_page(
                entry.key.request_id,
                entry.key.logical_page_id,
                entry.key.fetch_epoch,
            )
