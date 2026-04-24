# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import regex as re
import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_engine import (
    P2pNcclEngine,
)
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
from vllm.v1.lserve_kv_cache import LServeKVCacheSpec

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass
class ReqMeta:
    # Request Id
    request_id: str
    # Request block ids for each KV cache group.
    block_ids: tuple[torch.Tensor, ...]
    # Request num tokens
    num_tokens: int

    @property
    def total_num_blocks(self) -> int:
        """Return the total number of physical blocks tracked by this request."""
        return sum(len(group_block_ids) for group_block_ids in self.block_ids)

    def get_group_block_ids(self, group_idx: int) -> torch.Tensor:
        """Return block IDs for one KV cache group or an empty tensor."""
        if group_idx >= len(self.block_ids):
            return torch.empty(0, dtype=torch.long)
        return self.block_ids[group_idx]

    @staticmethod
    def make_meta(
        request_id: str,
        token_ids: list[int],
        block_ids: tuple[list[int], ...],
        block_size: int,
    ) -> "ReqMeta":
        del block_size
        block_ids_tensor = tuple(
            torch.tensor(group_block_ids, dtype=torch.long)
            for group_block_ids in block_ids
        )
        return ReqMeta(
            request_id=request_id,
            block_ids=block_ids_tensor,
            num_tokens=len(token_ids),
        )


@dataclass
class P2pNcclConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta]

    def __init__(self):
        self.requests = []

    def add_request(
        self,
        request_id: str,
        token_ids: list[int],
        block_ids: tuple[list[int], ...],
        block_size: int,
    ) -> None:
        self.requests.append(
            ReqMeta.make_meta(request_id, token_ids, block_ids, block_size)
        )


class P2pNcclConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig | None" = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._block_size = vllm_config.cache_config.block_size
        self._requests_need_load: dict[str, Any] = {}
        self.is_producer = self._kv_transfer_config.is_kv_producer
        self.chunked_prefill: dict[str, tuple[tuple[list[int], ...], list[int] | None]] = {}
        self._kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
        self._lserve_layer_info = self._build_lserve_layer_info()

        self._rank = get_world_group().rank if role == KVConnectorRole.WORKER else 0
        self._local_rank = (
            get_world_group().local_rank if role == KVConnectorRole.WORKER else 0
        )

        self.p2p_nccl_engine = (
            P2pNcclEngine(
                local_rank=self._local_rank,
                config=self._kv_transfer_config,
                hostname="",
                port_offset=self._rank,
            )
            if role == KVConnectorRole.WORKER
            else None
        )

    def _build_lserve_layer_info(
        self,
    ) -> dict[str, tuple[int, int, str, LServeKVCacheSpec, LServeKVCacheSpec]]:
        """Build logical-layer metadata for LServe dual retrieval/streaming groups."""
        if self._kv_cache_config is None or self._kv_cache_config.lserve_group_pairs is None:
            return {}

        def _get_group_layer_spec(
            group_idx: int,
            layer_name: str,
        ) -> LServeKVCacheSpec:
            """Resolve one layer spec from either uniform or projected groups."""
            group_spec = self._kv_cache_config.kv_cache_groups[group_idx].kv_cache_spec
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                return cast(LServeKVCacheSpec, group_spec.kv_cache_specs[layer_name])
            return cast(LServeKVCacheSpec, group_spec)

        layer_info: dict[str, tuple[int, int, str, LServeKVCacheSpec, LServeKVCacheSpec]] = {}
        kv_cache_groups = self._kv_cache_config.kv_cache_groups
        for retrieval_gid, streaming_gid in self._kv_cache_config.lserve_group_pairs.items():
            retrieval_group = kv_cache_groups[retrieval_gid]
            streaming_group = kv_cache_groups[streaming_gid]
            streaming_key_by_layer = {
                layer_name: cache_key
                for layer_name, cache_key in zip(
                    streaming_group.layer_names,
                    streaming_group.cache_keys,
                    strict=True,
                )
            }
            for layer_name in retrieval_group.layer_names:
                layer_info[layer_name] = (
                    retrieval_gid,
                    streaming_gid,
                    streaming_key_by_layer[layer_name],
                    _get_group_layer_spec(retrieval_gid, layer_name),
                    _get_group_layer_spec(streaming_gid, layer_name),
                )
        return layer_info

    def bind_kv_cache_raw_tensors(
        self,
        kv_cache_raw_tensors: dict[str, torch.Tensor],
    ) -> None:
        """Bind raw KV tensors so the connector can access allocate-only groups."""
        self._kv_cache_raw_tensors = kv_cache_raw_tensors

    def _gather_lserve_pages(
        self,
        raw_tensor: torch.Tensor,
        page_size_bytes: int,
        block_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        """Gather LServe raw pages into a compact page-major tensor."""
        if page_size_bytes == 0 or len(block_ids) == 0:
            return None
        pages = raw_tensor.view(-1, page_size_bytes)
        return pages.index_select(
            0, block_ids.to(device=pages.device, dtype=torch.long)
        ).contiguous()

    def _scatter_lserve_pages(
        self,
        raw_tensor: torch.Tensor,
        page_size_bytes: int,
        block_ids: torch.Tensor,
        page_tensor: torch.Tensor,
        *,
        request_id: str,
        tensor_key: str,
    ) -> None:
        """Scatter received LServe raw pages back into the page buffer."""
        if page_size_bytes == 0 or len(block_ids) == 0:
            return
        pages = raw_tensor.view(-1, page_size_bytes)
        target_block_ids = block_ids.to(device=pages.device, dtype=torch.long)
        num_blocks = page_tensor.shape[0]
        if len(target_block_ids) != num_blocks:
            logger.warning(
                "P2P LServe page mismatch request_id=%s tensor_key=%s "
                "block_ids=%d recv_pages=%d",
                request_id,
                tensor_key,
                len(target_block_ids),
                num_blocks,
            )
        pages[target_block_ids[:num_blocks], ...] = page_tensor

    def _get_lserve_page_size_bytes(
        self,
        raw_tensor: torch.Tensor,
        tensor_key: str,
        fallback_spec: LServeKVCacheSpec,
    ) -> int:
        """Infer one physical page size from the actual raw tensor allocation."""
        num_blocks = self._kv_cache_config.num_blocks if self._kv_cache_config else 0
        if num_blocks > 0 and raw_tensor.numel() % num_blocks == 0:
            return raw_tensor.numel() // num_blocks
        logger.warning(
            "P2P LServe falling back to spec page size for tensor_key=%s "
            "numel=%d num_blocks=%d spec_page_size=%d",
            tensor_key,
            raw_tensor.numel(),
            num_blocks,
            fallback_spec.page_size_bytes,
        )
        return fallback_spec.page_size_bytes

    def _get_lserve_transfer_tensors(
        self,
        layer_name: str,
        kv_layer: torch.Tensor | None,
    ) -> tuple[
        tuple[torch.Tensor | None, int, LServeKVCacheSpec, str],
        tuple[torch.Tensor | None, int, LServeKVCacheSpec, str],
    ] | None:
        """Resolve retrieval/streaming raw tensors for one LServe logical layer."""
        layer_info = self._lserve_layer_info.get(layer_name)
        if layer_info is None:
            return None

        retrieval_gid, streaming_gid, streaming_cache_key, retrieval_spec, streaming_spec = (
            layer_info
        )
        retrieval_tensor = kv_layer
        streaming_tensor = self._kv_cache_raw_tensors.get(streaming_cache_key)
        return (
            (retrieval_tensor, retrieval_gid, retrieval_spec, layer_name),
            (streaming_tensor, streaming_gid, streaming_spec, streaming_cache_key),
        )

    # ==============================
    # Worker-side methods
    # ==============================

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """Start loading the KV cache from the connector buffer to vLLM's
        paged KV buffer.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.
        """

        # Only consumer/decode loads KV Cache
        if self.is_producer:
            return

        assert self.p2p_nccl_engine is not None

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return

        def inject_kv_into_layer(
            layer: torch.Tensor,
            kv_cache: torch.Tensor,
            block_ids: torch.Tensor,
            request_id: str,
        ) -> None:
            """
            Inject KV cache data into a given attention layer tensor.

            This function updates `layer` in-place with values from `kv_cache`,
            handling different backend layouts:
              - MLA (Multi-Linear Attention) or FlashInfer: KV tensors are
                indexed along the first dimension.
              - FlashAttention: KV tensors are indexed along the second
                dimension.

            If the number of provided block IDs does not match the number of KV
            blocks, only the overlapping portion is updated, and a warning is
            logged.

            Args:
                layer (torch.Tensor): The attention layer KV tensor to update.
                kv_cache (torch.Tensor): The KV cache tensor to inject.
                block_ids (torch.Tensor): Indices of the blocks to update.
                request_id (str): Request identifier used for logging.

            Returns:
                None. The function modifies `layer` in-place.
            """
            if (
                isinstance(attn_metadata, MLACommonMetadata) or layer.shape[1] == 2
            ):  # MLA or FlashInfer
                num_block = kv_cache.shape[0]
                self.check_tensors_except_dim(layer, kv_cache, 0)
                if len(block_ids) == num_block:
                    layer[block_ids, ...] = kv_cache
                else:
                    layer[block_ids[:num_block], ...] = kv_cache
                    logger.warning(
                        "🚧kv_cache does not match, block_ids:%d, "
                        "num_block:%d, request_id:%s",
                        len(block_ids),
                        num_block,
                        request_id,
                    )

            elif layer.shape[0] == 2:  # FlashAttention
                num_block = kv_cache.shape[1]
                self.check_tensors_except_dim(layer, kv_cache, 1)
                if len(block_ids) == num_block:
                    layer[:, block_ids, ...] = kv_cache
                else:
                    layer[:, block_ids[:num_block], ...] = kv_cache
                    logger.warning(
                        "🚧kv_cache does not match, block_ids:%d, "
                        "num_block:%d, request_id:%s",
                        len(block_ids),
                        num_block,
                        request_id,
                    )

        def inject_lserve_kv(
            layer_name: str,
            request: ReqMeta,
            remote_address: str,
        ) -> None:
            """Receive and scatter retrieval/streaming raw pages for one layer."""
            layer_module = forward_context.no_compile_layers[layer_name]
            kv_cache = getattr(layer_module, "kv_cache", None)
            transfer_tensors = self._get_lserve_transfer_tensors(layer_name, kv_cache)
            if transfer_tensors is None:
                return

            for raw_tensor, group_idx, kv_cache_spec, tensor_key in transfer_tensors:
                if raw_tensor is None:
                    logger.warning(
                        "P2P consumer missing LServe raw tensor request_id=%s "
                        "layer=%s tensor_key=%s",
                        request.request_id,
                        layer_name,
                        tensor_key,
                    )
                    continue
                block_ids = request.get_group_block_ids(group_idx)
                page_size_bytes = self._get_lserve_page_size_bytes(
                    raw_tensor, tensor_key, kv_cache_spec
                )
                if len(block_ids) == 0 or page_size_bytes == 0:
                    continue
                page_tensor = self.p2p_nccl_engine.recv_tensor(
                    request.request_id + "#" + tensor_key, remote_address
                )
                if page_tensor is None:
                    logger.warning(
                        "P2P consumer received empty LServe pages request_id=%s "
                        "tensor_key=%s",
                        request.request_id,
                        tensor_key,
                    )
                    continue
                self._scatter_lserve_pages(
                    raw_tensor,
                    page_size_bytes,
                    block_ids,
                    page_tensor,
                    request_id=request.request_id,
                    tensor_key=tensor_key,
                )

        # Get the metadata
        metadata: KVConnectorMetadata = self._get_connector_metadata()
        assert isinstance(metadata, P2pNcclConnectorMetadata)

        if metadata is None:
            return

        # Load the KV for each request each layer
        for request in metadata.requests:
            request_id = request.request_id
            ip, port = self.parse_request_id(request_id, False)
            remote_address = ip + ":" + str(port + self._rank)
            for layer_name in forward_context.no_compile_layers:
                layer = forward_context.no_compile_layers[layer_name]

                # Only process layers that have kv_cache
                # attribute (attention layers) Skip non-attention
                # layers like FusedMoE
                kv_cache = getattr(layer, "kv_cache", None)
                if kv_cache is None:
                    continue

                if layer_name in self._lserve_layer_info:
                    inject_lserve_kv(layer_name, request, remote_address)
                    continue

                layer = kv_cache

                kv_cache = self.p2p_nccl_engine.recv_tensor(
                    request.request_id + "#" + layer_name, remote_address
                )

                if kv_cache is None:
                    logger.warning("🚧kv_cache is None, %s", request.request_id)
                    continue

                inject_kv_into_layer(
                    layer,
                    kv_cache,
                    request.get_group_block_ids(0),
                    request.request_id,
                )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Blocking until the KV for a specific layer is loaded into vLLM's
        paged buffer.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        """Start saving the KV cache of the layer from vLLM's paged buffer
        to the connector.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """

        # Only producer/prefill saves KV Cache
        if not self.is_producer:
            return

        assert self.p2p_nccl_engine is not None

        def extract_kv_from_layer(
            layer: torch.Tensor,
            block_ids: torch.Tensor,
        ) -> torch.Tensor:
            """
            Extract KV cache slices from a given attention layer tensor.

            This function handles multiple backend layouts:
              - MLA (Multi-Linear Attention) or FlashInfer: KV tensors are
                indexed along the first dimension.
              - FlashAttention: KV tensors are indexed along the second
                dimension.

            Args:
                layer (torch.Tensor): The KV cache from the attention layer.
                block_ids (torch.Tensor): Indices of blocks to extract.

            Returns:
                torch.Tensor: A tensor containing the extracted KV slices.
                Returns None if the layout is unsupported.
            """
            if (
                isinstance(attn_metadata, MLACommonMetadata) or layer.shape[1] == 2
            ):  # MLA or FlashInfer
                return layer[block_ids, ...]

            if layer.shape[0] == 2:  # FlashAttention
                return layer[:, block_ids, ...]

            return None

        connector_metadata = self._get_connector_metadata()
        assert isinstance(connector_metadata, P2pNcclConnectorMetadata)
        for request in connector_metadata.requests:
            request_id = request.request_id
            ip, port = self.parse_request_id(request_id, True)
            remote_address = ip + ":" + str(port + self._rank)

            if layer_name in self._lserve_layer_info:
                transfer_tensors = self._get_lserve_transfer_tensors(layer_name, kv_layer)
                if transfer_tensors is None:
                    continue
                for raw_tensor, group_idx, kv_cache_spec, tensor_key in transfer_tensors:
                    if raw_tensor is None:
                        logger.warning(
                            "P2P producer missing LServe raw tensor request_id=%s "
                            "layer=%s tensor_key=%s",
                            request_id,
                            layer_name,
                            tensor_key,
                        )
                        continue
                    block_ids = request.get_group_block_ids(group_idx)
                    page_size_bytes = self._get_lserve_page_size_bytes(
                        raw_tensor, tensor_key, kv_cache_spec
                    )
                    page_tensor = self._gather_lserve_pages(
                        raw_tensor,
                        page_size_bytes,
                        block_ids,
                    )
                    if page_tensor is None:
                        continue
                    self.p2p_nccl_engine.send_tensor(
                        request_id + "#" + tensor_key, page_tensor, remote_address
                    )
                continue

            kv_cache = extract_kv_from_layer(kv_layer, request.get_group_block_ids(0))
            if kv_cache is None:
                logger.warning(
                    "P2P producer extracted empty kv_cache request_id=%s "
                    "layer=%s remote_address=%s block_count=%d",
                    request_id,
                    layer_name,
                    remote_address,
                    len(request.get_group_block_ids(0)),
                )
                continue
            self.p2p_nccl_engine.send_tensor(
                request_id + "#" + layer_name, kv_cache, remote_address
            )

    def wait_for_save(self):
        if self.is_producer:
            assert self.p2p_nccl_engine is not None
            self.p2p_nccl_engine.wait_for_sent()

    def get_finished(
        self, finished_req_ids: set[str], **kwargs: Any
    ) -> tuple[set[str] | None, set[str] | None]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens.

        Returns:
            ids of requests that have finished asynchronous transfer,
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """

        assert self.p2p_nccl_engine is not None

        no_compile_layers = self._vllm_config.compilation_config.static_forward_context
        return self.p2p_nccl_engine.get_finished(finished_req_ids, no_compile_layers)

    # ==============================
    # Scheduler-side methods
    # ==============================

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        if self.is_producer:
            return 0, False

        prompt_token_ids = request.prompt_token_ids or []
        num_external_tokens = len(prompt_token_ids) - 1 - num_computed_tokens

        if num_external_tokens < 0:
            num_external_tokens = 0

        return num_external_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """
        Update KVConnector state after block allocation.
        """
        if not self.is_producer and num_external_tokens > 0:
            self._requests_need_load[request.request_id] = (
                request,
                blocks.get_block_ids(),
            )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        """Build the connector metadata for this step.

        This function should NOT modify any fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """

        meta = P2pNcclConnectorMetadata()

        for new_req in scheduler_output.scheduled_new_reqs:
            if self.is_producer:
                num_scheduled_tokens = (scheduler_output.num_scheduled_tokens)[
                    new_req.req_id
                ]
                num_tokens = num_scheduled_tokens + new_req.num_computed_tokens
                # the request's prompt is chunked prefill
                if num_tokens < len(new_req.prompt_token_ids or []):
                    # 'CachedRequestData' has no attribute 'prompt_token_ids'
                    self.chunked_prefill[new_req.req_id] = (
                        new_req.block_ids,
                        new_req.prompt_token_ids,
                    )
                    continue
                # the request's prompt is not chunked prefill
                meta.add_request(
                    request_id=new_req.req_id,
                    token_ids=new_req.prompt_token_ids or [],
                    block_ids=new_req.block_ids,
                    block_size=self._block_size,
                )
                continue
            if new_req.req_id in self._requests_need_load:
                meta.add_request(
                    request_id=new_req.req_id,
                    token_ids=new_req.prompt_token_ids or [],
                    block_ids=new_req.block_ids,
                    block_size=self._block_size,
                )
                self._requests_need_load.pop(new_req.req_id)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            num_computed_tokens = cached_reqs.num_computed_tokens[i]
            new_block_ids = cached_reqs.new_block_ids[i]
            resumed_from_preemption = req_id in cached_reqs.resumed_req_ids

            if self.is_producer:
                num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
                num_tokens = num_scheduled_tokens + num_computed_tokens
                assert req_id in self.chunked_prefill
                assert new_block_ids is not None
                block_ids = new_block_ids
                if not resumed_from_preemption:
                    prev_block_ids = self.chunked_prefill[req_id][0]
                    block_ids = tuple(
                        prev_group + new_group
                        for prev_group, new_group in zip(
                            prev_block_ids, block_ids, strict=True
                        )
                    )
                prompt_token_ids = self.chunked_prefill[req_id][1]
                assert prompt_token_ids is not None
                # the request's prompt is chunked prefill again
                if num_tokens < len(prompt_token_ids):
                    self.chunked_prefill[req_id] = (block_ids, prompt_token_ids)
                    continue
                # the request's prompt is all prefilled finally
                meta.add_request(
                    request_id=req_id,
                    token_ids=prompt_token_ids,
                    block_ids=block_ids,
                    block_size=self._block_size,
                )
                self.chunked_prefill.pop(req_id, None)
                continue

            # NOTE(rob): here we rely on the resumed requests being
            # the first N requests in the list scheduled_cache_reqs.
            if not resumed_from_preemption:
                break
            if req_id in self._requests_need_load:
                request, _ = self._requests_need_load.pop(req_id)
                total_tokens = num_computed_tokens + 1
                token_ids = request.all_token_ids[:total_tokens]

                # NOTE(rob): For resumed req, new_block_ids is all
                # of the block_ids for the request.
                assert new_block_ids is not None
                block_ids = new_block_ids

                meta.add_request(
                    request_id=req_id,
                    token_ids=token_ids,
                    block_ids=block_ids,
                    block_size=self._block_size,
                )

        self._requests_need_load.clear()
        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """

        self.chunked_prefill.pop(request.request_id, None)

        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Handle request completion for multi-group KV layouts such as LServe."""
        first_group_block_ids = block_ids[0] if block_ids else []
        return self.request_finished(request, first_group_block_ids)

    # ==============================
    # Static methods
    # ==============================

    @staticmethod
    def parse_request_id(request_id: str, is_prefill=True) -> tuple[str, int]:
        # Regular expression to match the string hostname and integer port
        if is_prefill:
            pattern = r"___decode_addr_(.*):(\d+)"
        else:
            pattern = r"___prefill_addr_(.*):(\d+)___"

        # Use re.search to find the pattern in the request_id
        match = re.search(pattern, request_id)
        if match:
            # Extract the ranks
            ip = match.group(1)
            port = int(match.group(2))

            return ip, port
        raise ValueError(f"Request id {request_id} does not contain hostname and port")

    @staticmethod
    def check_tensors_except_dim(tensor1, tensor2, dim):
        shape1 = tensor1.size()
        shape2 = tensor2.size()

        if len(shape1) != len(shape2) or not all(
            s1 == s2 for i, (s1, s2) in enumerate(zip(shape1, shape2)) if i != dim
        ):
            raise NotImplementedError(
                "Currently, only symmetric TP is supported. Asymmetric TP, PP,"
                "and others will be supported in future PRs."
            )
