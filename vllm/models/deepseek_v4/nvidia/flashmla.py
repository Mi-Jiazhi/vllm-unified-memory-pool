# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, cast

import torch

from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.ops import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
    dequantize_and_gather_k_cache,
)
from vllm.models.deepseek_v4.nvidia.ops.o_proj import (
    compute_fp8_einsum_recipe,
    deep_gemm_fp8_o_proj,
)
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLABackend,
    DeepseekV4FlashMLAMetadata,
)
from vllm.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.miss_detection import detect_remote_pages
from vllm.v1.unified_kv.peer_fetch import (
    UKV_PEER_FETCH_FAULT_CTX_KEY,
    PeerFetchFault,
)
from vllm.v1.unified_kv.split_attention import (
    apply_attn_sink,
    assert_disjoint_cover,
    compact_selected_slots,
    merge_split_attention,
)
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata


class DeepseekV4FlashMLAAttention(DeepseekV4Attention):
    """FlashMLA sparse MLA attention layer for DeepSeek V4 (CUDA)."""

    backend_cls = DeepseekV4FlashMLABackend

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._einsum_recipe, self._tma_aligned_scales = compute_fp8_einsum_recipe()
        # Resolved lazily from the staging registry on first use. None keeps the
        # split-attention remote pass failing closed until the worker registers
        # a provider.
        self._remote_staging_provider = None
        self._staging_provider_resolved = False

    def _resolve_staging_provider(self) -> None:
        """Look up the provider from the build-time registry once.

        Absence is not an error here: the split-attention remote pass asserts on
        the resolved provider, so a missing registration fails closed at the
        point of use rather than during model construction.
        """
        if self._staging_provider_resolved:
            return
        self._staging_provider_resolved = True
        if get_unified_kv_config().split_attention_enabled:
            from vllm.v1.unified_kv.staging_registry import (
                get_staging_provider,
                has_staging_provider,
            )

            layer_name = self.prefix
            if has_staging_provider(layer_name):
                self._remote_staging_provider = get_staging_provider(layer_name)

    def _o_proj(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return deep_gemm_fp8_o_proj(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.wo_a,
            self.wo_b,
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            o_lora_rank=self.o_lora_rank,
            einsum_recipe=self._einsum_recipe,
            tma_aligned_scales=self._tma_aligned_scales,
        )

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        # FP8 decode kernel only supports h_q = 64 or 128.
        if num_heads > 128:
            raise ValueError(
                f"DeepseekV4 FlashMLA does not support {num_heads} heads "
                "(FP8 decode kernel requires h_q in {64, 128})."
            )
        return 64 if num_heads <= 64 else 128

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.shape == q.shape, (
            f"output buffer shape {output.shape} must match q shape {q.shape}"
        )
        assert output.dtype == q.dtype, (
            f"output buffer dtype {output.dtype} must match q dtype {q.dtype}"
        )

        # Get SWA and indexer metadata from forward context
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # Warmup dummy run: no real metadata. Reserve the same bf16
            # gather workspace _forward_prefill would; the dequantize / topk
            # / sparse_fwd kernels are skipped this step.
            swa_only = self.compress_ratio <= 1
            N = (
                0
                if swa_only
                else (self.max_model_len + self.compress_ratio - 1)
                // self.compress_ratio
            )
            M = N + self.window_size + self.max_num_batched_tokens
            current_workspace_manager().get_simultaneous(
                ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16),
            )
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None, attn_metadata.get(self.prefix)
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio <= 1
        # SWA-only layers (compress_ratio <= 1) don't have their own KV cache
        # allocation, so self.kv_cache may be empty after profiling cleanup.
        self_kv_cache = self.kv_cache if not swa_only else None
        swa_kv_cache = self.swa_cache_layer.kv_cache

        # Split prefill and decode
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens

        if num_prefills > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                positions=positions[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=flashmla_metadata,
                swa_metadata=swa_metadata,
            )
        if num_decodes > 0:
            self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,  # Only used when compress_ratio > 1
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_indices = None
        topk_lens = None
        split_miss = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            if self.compress_ratio == 4:
                # C4A: local indices differ per layer (filled by Indexer).
                assert self.topk_indices_buffer is not None
                is_profile = (
                    get_forward_context().is_profile
                    if is_forward_context_available()
                    else False
                )
                if self._split_attention_enabled() and not is_profile:
                    self._resolve_staging_provider()
                    split_miss = self._detect_and_split_remote_pages(
                        self.topk_indices_buffer[:num_decode_tokens],
                        swa_metadata,
                        attn_metadata,
                        num_decodes,
                        block_size,
                        is_valid,
                    )
                    # Partial residency always uses the fixed split dataflow.
                    # Avoid reading a device-side remote count into Python:
                    # zero-remote events naturally produce zero remote lengths.
                    topk_indices = None
                    topk_lens = None
                else:
                    global_indices, topk_lens = compute_global_topk_indices_and_lens(
                        self.topk_indices_buffer[:num_decode_tokens],
                        swa_metadata.token_to_req_indices,
                        attn_metadata.block_table[:num_decodes],
                        block_size,
                        is_valid,
                    )
                    topk_indices = global_indices.view(num_decode_tokens, 1, -1)
            else:
                # C128A: pre-computed during metadata build.
                topk_indices = attn_metadata.c128a_global_decode_topk_indices
                topk_lens = attn_metadata.c128a_decode_topk_lens

        swa_indices = swa_metadata.decode_swa_indices
        swa_lens = swa_metadata.decode_swa_lens

        # We treat queries in the same seq as different queries
        # and later we only attend by generated indices.
        # q arrives pre-padded to self.padded_heads by the outer wrapper.
        q = q.unsqueeze(1)

        # Prepare SWA cache (num_blocks, swa_block_size, 1, head_bytes)
        # Use unsqueeze to preserve strides (handles padded blocks correctly)
        swa_cache = self.swa_cache_layer.kv_cache.unsqueeze(-2)
        # Keep the original persistent 3-D cache for same-step admission copies.
        # Attention receives only an unsqueezed view of that cache.
        persistent_kv_cache = kv_cache
        if kv_cache is not None:
            kv_cache = kv_cache.unsqueeze(-2)
        if (
            persistent_kv_cache is not None
            and self._remote_staging_provider is not None
        ):
            finalize = getattr(
                self._remote_staging_provider,
                "finalize_replacement_transactions",
                None,
            )
            if finalize is not None:
                finalize(persistent_kv_cache)

        # One FlashMLASchedMeta per layer type, shared across all same-type
        # layers within this decode step. The first forward call per type
        # triggers the in-kernel planner (allocating tile_scheduler_metadata
        # and num_splits via PyTorch's graph-aware allocator so CUDA graph
        # capture reuses the same addresses on replay); subsequent same-type
        # layers see have_initialized=True and skip the planner.
        if self.compress_ratio <= 1:
            tile_metadata = swa_metadata.tile_sched_swaonly
        elif self.compress_ratio == 4:
            tile_metadata = swa_metadata.tile_sched_c4a
        elif self.compress_ratio == 128:
            tile_metadata = swa_metadata.tile_sched_c128a
        else:
            raise ValueError(
                f"Unsupported compress_ratio={self.compress_ratio}; "
                "expected 1, 4, or 128."
            )
        assert tile_metadata is not None, (
            "swa_metadata missing tile_sched entry for "
            f"compress_ratio={self.compress_ratio}; "
            "DeepseekSparseSWAMetadataBuilder.build_tile_scheduler did not "
            "allocate one for this layer type."
        )

        if split_miss is not None:
            # Unified KV split attention: remote pages are not resident, so the
            # single flash_mla_with_kvcache call cannot consume the full top-k
            # (its global resolution would read the remote sentinel). Run the
            # local pass now and defer the remote pass to _forward_decode_split.
            self._forward_decode_split(
                q=q,
                swa_cache=swa_cache,
                kv_cache=kv_cache,
                persistent_kv_cache=persistent_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=attn_metadata,
                split_miss=split_miss,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                block_size=block_size,
                topk_indices=self.topk_indices_buffer[:num_decode_tokens],
                tile_metadata=swa_metadata.tile_sched_c4a,
                output=output,
            )
            return

        out, _ = flash_mla_with_kvcache(
            q=q,
            k_cache=swa_cache,
            block_table=None,
            head_dim_v=512,
            tile_scheduler_metadata=tile_metadata,
            cache_seqlens=None,
            is_fp8_kvcache=True,
            indices=swa_indices,
            topk_length=swa_lens,
            softmax_scale=self.scale,
            attn_sink=self.attn_sink,
            extra_k_cache=kv_cache if not swa_only else None,
            extra_indices_in_kvcache=topk_indices,
            extra_topk_length=topk_lens,
            out=output.unsqueeze(1),
        )

    @staticmethod
    def _validate_admission_command(command, identity):
        from vllm.v1.unified_kv.admission import AdmissionCommand

        if command is None:
            return None
        if not isinstance(command, AdmissionCommand):
            raise TypeError("Unified KV admission lookup returned malformed command.")
        if command.identity != identity:
            raise ValueError(
                "Unified KV admission command identity does not match the staging page."
            )
        if command.replacement_phase not in ("prepare", "commit", "rollback"):
            raise ValueError("Unified KV admission command has invalid phase.")
        if (
            isinstance(command.target_block_id, bool)
            or not isinstance(command.target_block_id, int)
            or command.target_block_id < 0
            or isinstance(command.staged_version, bool)
            or not isinstance(command.staged_version, int)
            or command.staged_version < 0
        ):
            raise ValueError("Unified KV admission command is malformed.")
        return command

    def _lookup_admission_command(self, identity):
        lookup = getattr(
            self._remote_staging_provider, "lookup_admission_command", None
        )
        if lookup is None:
            return None
        return self._validate_admission_command(lookup(identity), identity)

    def _lookup_admission_commands(self, identities):
        lookup = getattr(
            self._remote_staging_provider, "lookup_admission_commands", None
        )
        if lookup is None:
            return tuple(
                self._lookup_admission_command(identity) for identity in identities
            )
        commands = tuple(lookup(identities))
        return tuple(
            self._validate_admission_command(command, identity)
            for command, identity in zip(commands, identities, strict=True)
        )

    def _record_install_result(self, command) -> None:
        from vllm.v1.unified_kv.admission import AdmissionResult

        victim = command.victim_logical_page_id
        replacement = victim is not None
        result = AdmissionResult(
            request_id=command.request_id,
            namespace_id=command.namespace_id,
            layer_name=command.layer_name,
            logical_page_id=command.logical_page_id,
            action="install",
            copy_completed=True,
            target_block_id=command.target_block_id,
            victim_logical_page_id=victim,
            fetch_epoch=command.staging_fetch_epoch,
            staged_version=command.staged_version,
            victim_version=command.victim_version,
            staged_score=command.staged_score,
            victim_score=command.victim_score,
            worker_step=0,
            victim_fetch_epoch=command.victim_fetch_epoch,
            victim_request_id=command.victim_request_id,
            victim_request_generation=command.victim_request_generation,
            replacement_phase="copied" if replacement else "committed",
        )
        self._remote_staging_provider.record_admission_result(result)

    @staticmethod
    def _resolve_page_slots(prepared):
        """Page-to-slot table, tolerating providers without deferred resolution.

        The compact peer-fetch path leaves the page list on the device until a
        host consumer asks, so this is the only place that materializes it. Test
        doubles that build the table eagerly keep working unchanged.
        """
        resolve = getattr(prepared, "resolve_page_slots", None)
        if resolve is not None:
            return resolve()
        return prepared.page_slots

    def _emit_staged_candidate(self, prepared, page_key) -> None:
        """Publish a retained page to the provider's candidate callback."""
        provider = self._remote_staging_provider
        callback = None
        for name in (
            "emit_staged_candidate",
            "record_staged_candidate",
            "emit_candidate",
            "record_candidate",
        ):
            callback = getattr(provider, name, None)
            if callback is not None:
                break
        if callback is None:
            return

        candidate = page_key
        candidates = getattr(provider, "retained_candidates", None)
        if candidates is not None:
            for entry in candidates(prepared.fetch_epoch):
                key = entry.key
                if (
                    key.request_id == page_key.request_id
                    and key.logical_page_id == page_key.logical_page_id
                    and key.fetch_epoch == prepared.fetch_epoch
                ):
                    candidate = entry
                    break
        callback(candidate)

    def _consume_retained_admissions(
        self,
        persistent_kv_cache: torch.Tensor | None,
        *,
        exclude_keys: frozenset[tuple[str, int]] = frozenset(),
    ) -> None:
        provider = self._remote_staging_provider
        if provider is None or persistent_kv_cache is None:
            return
        retained_candidates = getattr(provider, "retained_candidates", None)
        if retained_candidates is None:
            return
        for candidate in retained_candidates():
            key = candidate.key
            if (key.request_id, key.logical_page_id) in exclude_keys:
                continue
            identity = (
                key.request_id,
                key.namespace_id,
                key.request_generation,
                self.prefix,
                key.logical_page_id,
                key.fetch_epoch,
            )
            command = self._lookup_admission_command(identity)
            if command is None:
                continue
            provider.copy_retained_page_to_persistent(
                persistent_kv_cache,
                command.target_block_id,
                request_id=key.request_id,
                logical_page_id=key.logical_page_id,
                fetch_epoch=key.fetch_epoch,
                request_generation=key.request_generation,
            )
            self._record_install_result(command)
            # The retained copy is a device-side transfer; fence it before
            # returning the arena slot to the provider.
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
            event.synchronize()
            if not provider.release_retained_page(
                key.request_id,
                key.logical_page_id,
                key.fetch_epoch,
                key.request_generation,
            ):
                raise RuntimeError("Retained Unified KV staging page disappeared.")

    def _split_attention_enabled(self) -> bool:
        """Whether this layer participates in Unified KV split attention.

        Split attention exists only to serve non-resident pages, so it is active
        only under a partial warm policy. It is gated on ``compress_ratio == 4``
        at the call site: C128A/HCA and SWA-only layers never split.
        """
        return get_unified_kv_config().split_attention_enabled

    def _detect_and_split_remote_pages(
        self,
        topk_indices: torch.Tensor,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata,
        num_decodes: int,
        block_size: int,
        is_valid: torch.Tensor,
    ):
        """Run miss detection on the raw per-layer top-k.

        Must run before global resolution: ``compute_global_topk_indices_and_lens``
        folds the block-table lookup into the slot id, so residency information
        is gone afterwards. The block table is indexed by token so padding
        tokens (``is_valid == 0``) resolve to a row whose page ids are skipped.
        """
        num_decode_tokens = topk_indices.shape[0]
        token_to_req = swa_metadata.token_to_req_indices[:num_decode_tokens]
        # [num_tokens, max_pages] rows aligned to topk_indices' token order.
        # Decode tokens' req indices are in [0, num_decodes); prefill tokens
        # occupy rows num_decodes: and are never present here.
        block_rows = attn_metadata.block_table[:num_decodes][token_to_req]
        miss = detect_remote_pages(
            topk_indices,
            block_rows,
            storage_block_size=block_size,
        )
        assert_disjoint_cover(miss.page_ids, miss.local_pages, miss.remote_pages)
        return miss

    def _forward_decode_split(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        kv_cache: torch.Tensor | None,
        persistent_kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata,
        split_miss,
        num_decodes: int,
        num_decode_tokens: int,
        block_size: int,
        topk_indices: torch.Tensor,
        tile_metadata,
        output: torch.Tensor,
    ) -> None:
        """Local pass + remote pass + LSE merge for one C4A layer.

        The remote pass needs staging bytes that only exist after a fetch. The
        fetch path is injected through ``_remote_staging_provider``; while it is
        None the remote pass fails closed rather than reading garbage.
        """
        from vllm.v1.unified_kv.split_attention import UNSELECTED_SLOT

        assert self._remote_staging_provider is not None, (
            "Unified KV split attention reached a non-empty remote set but no "
            "remote staging provider is installed. Wire the fetch path before "
            "enabling partial warm policies, or a remote page would be read as "
            "garbage."
        )

        if get_forward_context().additional_kwargs.get(UKV_PEER_FETCH_FAULT_CTX_KEY):
            # A prior layer already faulted this step. The step is doomed
            # regardless, so skip the redundant fetch and leave `output`
            # untouched rather than risk retriggering the terminal fault.
            return

        worker_placement = get_unified_kv_config().worker_page_placement
        worker_lru = getattr(attn_metadata, "unified_kv_worker_lru", None)
        worker_row = getattr(attn_metadata, "unified_kv_worker_row", None)
        worker_patch = getattr(attn_metadata, "unified_kv_worker_patch", None)
        worker_group_idx = getattr(attn_metadata, "unified_kv_group_idx", None)
        if worker_placement:
            worker_metadata = {
                "unified_kv_worker_lru": worker_lru,
                "unified_kv_worker_row": worker_row,
                "unified_kv_worker_patch": worker_patch,
                "unified_kv_group_idx": worker_group_idx,
                "unified_kv_request_ids": getattr(
                    swa_metadata, "unified_kv_request_ids", None
                ),
                "seq_lens": getattr(swa_metadata, "seq_lens", None),
                "persistent_kv_cache": persistent_kv_cache,
            }
            missing = [name for name, value in worker_metadata.items() if value is None]
            if missing:
                raise RuntimeError(
                    "Unified KV worker page placement metadata is missing: "
                    + ", ".join(missing)
                )

        token_to_req = swa_metadata.token_to_req_indices[:num_decode_tokens]
        is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
        req_ids = attn_metadata.req_id_per_token[:num_decode_tokens]

        # Local pass: mask remote pages to the padding sentinel before global
        # resolution. compute_global_topk_indices_and_lens expects compressed-
        # token indices (it divides by block_size internally), so the remote
        # positions must be -1 here or their sentinel becomes a slot id.
        local_topk = torch.where(split_miss.is_remote, UNSELECTED_SLOT, topk_indices)
        local_topk, _ = compact_selected_slots(local_topk)
        global_local, local_lens = compute_global_topk_indices_and_lens(
            local_topk,
            token_to_req,
            attn_metadata.block_table[:num_decodes],
            block_size,
            is_valid,
        )
        local_indices = global_local.view(num_decode_tokens, 1, -1)

        # Submit the remote READ before local attention. Correctness-first NIXL
        # completion is host-polled after the local pass; a CUDA-native
        # completion bridge can later remove that host wait without changing
        # this provider boundary.
        submit_kwargs = dict(
            req_ids=req_ids,
            is_valid=is_valid,
            topk_indices=topk_indices,
            is_remote=split_miss.is_remote,
            storage_block_size=block_size,
            request_ids=swa_metadata.unified_kv_request_ids,
            request_generations=getattr(
                swa_metadata,
                "unified_kv_request_generations",
                (0,) * len(swa_metadata.unified_kv_request_ids),
            ),
            token_request_ids=getattr(
                swa_metadata, "unified_kv_token_request_ids", None
            ),
            token_request_generations=getattr(
                swa_metadata, "unified_kv_token_request_generations", None
            ),
        )
        try:
            prepared = self._remote_staging_provider.submit(**submit_kwargs)
        except TypeError as exc:
            # Keep small unit-test providers and third-party staging adapters
            # source-compatible while the optional per-step metadata fields
            # are rolled out.  The production provider accepts all fields.
            if "unexpected keyword argument" not in str(exc):
                raise
            submit_kwargs.pop("request_generations", None)
            submit_kwargs.pop("token_request_ids", None)
            submit_kwargs.pop("token_request_generations", None)
            prepared = self._remote_staging_provider.submit(**submit_kwargs)
        page_fetch_epoch_map = getattr(prepared, "page_fetch_epoch_map", None)
        if page_fetch_epoch_map is None:
            page_fetch_epoch_map = {}

        # The local/remote counts depend on this layer's sparse selection and
        # residency. FlashMLA plans may only be reused when those lengths are
        # identical, so split passes use fresh per-layer plan holders.
        local_tile_metadata = get_mla_metadata()[0]
        remote_meta = get_mla_metadata()[0]

        try:
            local_out, local_lse = flash_mla_with_kvcache(
                q=q,
                k_cache=swa_cache,
                block_table=None,
                head_dim_v=512,
                tile_scheduler_metadata=local_tile_metadata,
                cache_seqlens=None,
                is_fp8_kvcache=True,
                indices=swa_metadata.decode_swa_indices,
                topk_length=swa_metadata.decode_swa_lens,
                softmax_scale=self.scale,
                attn_sink=None,  # applied once after the merge, never per pass
                extra_k_cache=kv_cache,
                extra_indices_in_kvcache=local_indices,
                extra_topk_length=local_lens,
            )
            self._remote_staging_provider.wait(prepared)

            # Remote pass: compressed KV only; SWA is suppressed via
            # topk_length=0 (zero-width indices are rejected by the kernel).
            zero_swa = torch.zeros_like(swa_metadata.decode_swa_lens)
            remote_out, remote_lse = flash_mla_with_kvcache(
                q=q,
                k_cache=swa_cache,
                block_table=None,
                head_dim_v=512,
                tile_scheduler_metadata=remote_meta,
                cache_seqlens=None,
                is_fp8_kvcache=True,
                indices=swa_metadata.decode_swa_indices,
                topk_length=zero_swa,
                softmax_scale=self.scale,
                attn_sink=None,
                extra_k_cache=prepared.staging_cache.unsqueeze(-2),
                extra_indices_in_kvcache=prepared.remote_indices,
                extra_topk_length=prepared.remote_lens,
            )

            merged, merged_lse = merge_split_attention(
                local_out, local_lse, remote_out, remote_lse
            )
            merged = apply_attn_sink(merged, merged_lse, self.attn_sink)
            output.unsqueeze(1).copy_(merged)

            # Admission is ordered after attention consumed the staging bytes.
            if worker_placement:
                for req_idx in range(num_decodes):
                    request_id = (
                        swa_metadata.unified_kv_request_ids[req_idx]
                        if swa_metadata.unified_kv_request_ids is not None
                        else None
                    )
                    if request_id is None:
                        continue
                    generation = (
                        swa_metadata.unified_kv_request_generations[req_idx]
                        if swa_metadata.unified_kv_request_generations is not None
                        else 0
                    )
                    selected = split_miss.page_ids[token_to_req == req_idx].reshape(-1)
                    selected_pages = sorted(
                        {int(page) for page in selected.tolist() if int(page) >= 0}
                    )
                    miss_pages = split_miss.remote_pages[
                        token_to_req == req_idx
                    ].reshape(-1)
                    miss_pages = sorted(
                        {int(page) for page in miss_pages.tolist() if int(page) >= 0}
                    )
                    prompt_len = (
                        swa_metadata.unified_kv_prompt_lens[req_idx]
                        if swa_metadata.unified_kv_prompt_lens is not None
                        else len(worker_row(request_id, generation, worker_group_idx))
                        * block_size
                    )
                    worker_lru.sync_row(
                        request_id=request_id,
                        request_generation=generation,
                        layer_name=self.prefix,
                        group_idx=worker_group_idx,
                        block_row=worker_row(request_id, generation, worker_group_idx),
                        prompt_len=int(prompt_len),
                        tokens_per_page=block_size,
                        access_step=int(swa_metadata.seq_lens[req_idx].item()),
                    )
                    worker_lru.touch(
                        request_id=request_id,
                        request_generation=generation,
                        layer_name=self.prefix,
                        group_idx=worker_group_idx,
                        logical_page_ids=selected_pages,
                        access_step=int(swa_metadata.seq_lens[req_idx].item()),
                    )
                    remaps, _ = worker_lru.plan(
                        request_id=request_id,
                        request_generation=generation,
                        layer_name=self.prefix,
                        group_idx=worker_group_idx,
                        miss_page_ids=miss_pages,
                        selected_page_ids=selected_pages,
                        access_step=int(swa_metadata.seq_lens[req_idx].item()),
                    )
                    for remap in remaps:
                        page_key = next(
                            (
                                key
                                for key, _ in self._resolve_page_slots(prepared)
                                if key.request_id == remap.request_id
                                and key.logical_page_id == remap.logical_page_id
                            ),
                            None,
                        )
                        if page_key is None:
                            continue
                        self._remote_staging_provider.copy_staged_page_to_persistent(
                            prepared,
                            persistent_kv_cache,
                            remap.target_block_id,
                            page_key=page_key,
                        )
                        worker_patch(remap)
                    worker_lru.commit(
                        remaps,
                        access_step=int(swa_metadata.seq_lens[req_idx].item()),
                    )
                self._remote_staging_provider.release_after_current_stream(prepared)
                return

            # Pages without a command become cross-step candidates; retention is
            # established before the stream fence below.
            reused_retained = set(getattr(prepared, "reused_retained_page_keys", ()))
            fresh_page_keys = []
            retain_page_keys = []
            actionable_page_keys = [
                page_key
                for page_key, _ in self._resolve_page_slots(prepared)
                if page_key not in reused_retained
            ]
            identities = [
                (
                    page_key.request_id,
                    page_key.namespace_id,
                    page_key.request_generation,
                    self.prefix,
                    page_key.logical_page_id,
                    page_fetch_epoch_map.get(page_key, prepared.fetch_epoch),
                )
                for page_key in actionable_page_keys
            ]
            commands = (
                DeepseekV4FlashMLAAttention._lookup_admission_commands(self, identities)
                if persistent_kv_cache is not None
                else (None,) * len(identities)
            )
            for page_key, command in zip(actionable_page_keys, commands, strict=True):
                if page_key in reused_retained:
                    continue
                fresh_page_keys.append(page_key)
                if command is None:
                    retain_page_keys.append(page_key)
                    continue

                # This call runs on the current CUDA stream, after remote
                # attention has consumed the staging bytes.
                if command.victim_logical_page_id is None:
                    self._remote_staging_provider.copy_staged_page_to_persistent(
                        prepared,
                        persistent_kv_cache,
                        command.target_block_id,
                        page_key=page_key,
                    )
                else:
                    self._remote_staging_provider.copy_replacement_page_to_persistent(
                        prepared,
                        persistent_kv_cache,
                        command.target_block_id,
                        page_key=page_key,
                        command=command,
                    )
                self._record_install_result(command)

            if retain_page_keys:
                candidate_batch_enabled = (
                    getattr(
                        self._remote_staging_provider,
                        "_candidate_batch_sink",
                        None,
                    )
                    is not None
                )
                if not candidate_batch_enabled:
                    for page_key in retain_page_keys:
                        retained = self._remote_staging_provider.retain(
                            prepared, page_key=page_key
                        )
                        if retained:
                            self._emit_staged_candidate(prepared, page_key)
                else:
                    retain_pages = self._remote_staging_provider.retain_pages
                    retained = retain_pages(
                        prepared,
                        page_keys=retain_page_keys,
                    )
                    retained_keys = {key for key, _ in retained}
                    emit_many = self._remote_staging_provider.record_staged_candidates
                    emit_many(
                        prepared,
                        [key for key in retain_page_keys if key in retained_keys],
                    )

            self._consume_retained_admissions(
                persistent_kv_cache,
                exclude_keys=frozenset(
                    (key.request_id, key.logical_page_id) for key in fresh_page_keys
                ),
            )
            self._remote_staging_provider.release_after_current_stream(prepared)
        except PeerFetchFault as fault:
            # A peer-fetch fault is terminal (no fallback), but raising here
            # would skip this rank's remaining collectives for the layer
            # (e.g. the o_proj all-reduce) while sibling TP ranks that didn't
            # fault proceed into them, deadlocking on NCCL. Defer the abort:
            # record it and return normally so every rank stays in lockstep;
            # gpu_model_runner checks this after the full forward pass and
            # raises on every rank together.
            torch.accelerator.synchronize()
            self._remote_staging_provider.abort(prepared)
            get_forward_context().additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                fault.fault_code,
                fault.fault_detail,
            )
        except Exception:
            # Error paths are rare; synchronize before recycling slots in case
            # a CUDA launch succeeded before a later host-side exception.
            torch.accelerator.synchronize()
            self._remote_staging_provider.abort(prepared)
            raise

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,  # Only used when compress_ratio > 1
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> None:
        swa_only = attn_metadata is None

        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        # Use pre-computed prefill metadata.
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        assert seq_lens is not None
        assert gather_lens is not None

        # Derive prefill-local token offsets from the full query_start_loc_cpu.
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert query_start_loc_cpu is not None
        assert query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        if not swa_only:
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                topk_indices = self.topk_indices_buffer[num_decode_tokens:]
                topk_indices = topk_indices[:num_prefill_tokens]
            else:
                # C128A: pre-computed during metadata build.
                assert attn_metadata is not None
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            top_k = topk_indices.shape[-1]
        else:
            # NOTE(woosuk): topk_indices will not be used for SWA-only layers.
            assert self.topk_indices_buffer is not None
            topk_indices = self.topk_indices_buffer[num_decode_tokens:]
            top_k = 0
        chunk_plan = swa_metadata.get_prefill_chunk_plan(
            compress_ratio=self.compress_ratio,
            prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
        )
        assert chunk_plan, "prefill chunk plan must be non-empty when num_prefills > 0"
        workspace_manager = current_workspace_manager()
        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            chunk_size = chunk_end - chunk_start
            kv = workspace_manager.get_simultaneous(
                ((chunk_size, chunk_M, q.shape[-1]), torch.bfloat16),
            )[0]
            if not swa_only:
                # Gather compressed KV
                assert attn_metadata is not None
                block_table = attn_metadata.block_table[num_decodes:]
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                )

            # Gather SWA KV
            swa_block_table = swa_metadata.block_table[num_decodes:]
            dequantize_and_gather_k_cache(
                kv[:chunk_size],
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=chunk_N,
            )

            # Combine the topk indices and SWA indices for gathered KV cache
            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )

            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
            )
            flash_mla_sparse_fwd(
                q=q[query_start:query_end],
                kv=kv.view(-1, 1, q.shape[-1]),
                indices=combined_indices.unsqueeze(1),
                sm_scale=self.scale,
                attn_sink=self.attn_sink,
                topk_length=combined_lens,
                out=output[query_start:query_end],
            )
