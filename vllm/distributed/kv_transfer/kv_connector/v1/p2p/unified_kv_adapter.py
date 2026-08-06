# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Legacy P2P adapter for layer-batched Unified KV warm transfers."""

from __future__ import annotations

from collections.abc import Callable

from vllm.v1.unified_kv.static_transfer import PackedStaticWarmTransfer

P2PBatchedTransferOp = Callable[[PackedStaticWarmTransfer], None]


class P2PStaticWarmTransferAdapter:
    """Submit one legacy transport launch for each layer page batch."""

    def __init__(self, transfer_op: P2PBatchedTransferOp) -> None:
        self._transfer_op = transfer_op
        self.launch_count = 0

    def transfer_layer_batch(
        self,
        transfer: PackedStaticWarmTransfer,
    ) -> None:
        self._transfer_op(transfer)
        self.launch_count += 1
