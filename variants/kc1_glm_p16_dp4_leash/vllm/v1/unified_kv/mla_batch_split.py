# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention-Only Batch-Split MLA (WS-1A) with SM90 1-Hop Direct P2P All-to-All.

Partitions decode tokens ``T`` across Decode TP ranks (or TP subgroups) for
``FlashMLA_Sparse``, eliminating redundant KV-cache bandwidth and zero-padded
head compute while keeping Route 2 NVLS multicast, DPM, staging, and token
buffer completely untouched.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_DEFAULT_CAP_BYTES = 16 * 1024 * 1024  # 16 MiB per buffer (~48 MiB/GPU total)

_EXT_CACHE: Any = False  # False = unattempted, None = unavailable, module = loaded


def _load_extension() -> Any | None:
    global _EXT_CACHE
    if _EXT_CACHE is not False:
        return _EXT_CACHE
    so_path = Path(__file__).with_name("_tp_mla_p2p_a2a.so")
    if not so_path.is_file():
        logger.warning(
            "WS-1A P2P extension not found at %s; will fall back to NCCL.",
            so_path,
        )
        _EXT_CACHE = None
        return None
    try:
        spec = importlib.util.spec_from_file_location("_tp_mla_p2p_a2a", so_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT_CACHE = mod
        return mod
    except Exception:
        logger.exception("Failed to load WS-1A P2P extension from %s", so_path)
        _EXT_CACHE = None
        return None


@dataclass
class MlaA2aChannel:
    """Persistent SM90 1-Hop P2P (or NCCL fallback) All-to-All channel."""

    is_p2p: bool
    ext: Any | None
    comm_group: Any  # torch.distributed ProcessGroup (GPU) for NCCL fallback
    rank: int
    world_size: int
    device: int
    num_ctas: int
    use_pdl: bool
    cap_bytes: int
    local_ctrl: int
    peer_ctrls: list[int]
    q_buf: torch.Tensor
    peer_qs: list[int]
    res_buf: torch.Tensor
    peer_rs: list[int]
    out_a2a_buf: torch.Tensor
    _q_views: dict[tuple[int, int, int], torch.Tensor] = field(default_factory=dict)
    _out_views: dict[tuple[int, int, int], torch.Tensor] = field(default_factory=dict)
    _res_views: dict[tuple[int, int, int], torch.Tensor] = field(default_factory=dict)

    def can_fit(self, T: int, H_local: int, D: int = 576) -> bool:
        max_t_shard = (T + self.world_size - 1) // self.world_size
        need_q = max_t_shard * self.world_size * H_local * D * 2
        need_r = T * H_local * 512 * 2
        return need_q <= self.cap_bytes and need_r <= self.cap_bytes

    def q_view(self, T_r: int, H_total: int, D: int = 576) -> torch.Tensor:
        key = (T_r, H_total, D)
        v = self._q_views.get(key)
        if v is None:
            nbytes = T_r * H_total * D * 2
            v = self.q_buf[:nbytes].view(torch.bfloat16).view(T_r, 1, H_total, D)
            self._q_views[key] = v
        return v

    def out_view(self, T_r: int, H_total: int, D: int = 512) -> torch.Tensor:
        key = (T_r, H_total, D)
        v = self._out_views.get(key)
        if v is None:
            nelems = T_r * H_total * D
            v = self.out_a2a_buf[:nelems].view(T_r, 1, H_total, D)
            self._out_views[key] = v
        return v

    def res_view(self, T: int, H_local: int, D: int = 512) -> torch.Tensor:
        key = (T, H_local, D)
        v = self._res_views.get(key)
        if v is None:
            nbytes = T * H_local * D * 2
            v = self.res_buf[:nbytes].view(torch.bfloat16).view(T, H_local, D)
            self._res_views[key] = v
        return v


_CHANNELS: dict[tuple[int, int, bool], MlaA2aChannel | None] = {}
_SHARD_CACHE: dict[tuple[int, int, int], tuple[list[int], int, int]] = {}


def compute_mla_shard_starts(
    T: int, world_size: int, rank: int
) -> tuple[list[int], int, int]:
    """Return ``(shard_starts, tok_start, tok_end)`` balancing ``T`` across ranks."""
    key = (T, world_size, rank)
    cached = _SHARD_CACHE.get(key)
    if cached is not None:
        return cached
    base, rem = divmod(T, world_size)
    starts: list[int] = [0]
    cur = 0
    for r in range(world_size):
        cur += base + (1 if r < rem else 0)
        starts.append(cur)
    res = (starts, starts[rank], starts[rank + 1])
    _SHARD_CACHE[key] = res
    return res


def _resolve_subgroups(
    tp_group: Any, group_size: int
) -> tuple[Any, Any, int, int]:
    """Resolve ``(cpu_group, device_group, rank, world_size)`` for full TP or subgroup."""
    tp_world = int(getattr(tp_group, "world_size", 1))
    tp_rank = int(getattr(tp_group, "rank_in_group", 0))
    eff_size = tp_world if (group_size <= 0 or group_size >= tp_world) else group_size
    if eff_size <= 1 or tp_world % eff_size != 0:
        return tp_group.cpu_group, tp_group.device_group, tp_rank, tp_world
    if eff_size == tp_world:
        return tp_group.cpu_group, tp_group.device_group, tp_rank, tp_world

    # Create deterministic subgroup process groups across all TP ranks in order.
    tp_ranks = list(tp_group.ranks)
    my_sub_idx = tp_rank // eff_size
    my_cpu_grp = None
    my_dev_grp = None
    for sg in range(tp_world // eff_size):
        sub_ranks = tp_ranks[sg * eff_size : (sg + 1) * eff_size]
        cpu_g = dist.new_group(ranks=sub_ranks, backend="gloo")
        dev_g = dist.new_group(ranks=sub_ranks, backend="nccl")
        if sg == my_sub_idx:
            my_cpu_grp = cpu_g
            my_dev_grp = dev_g
    return my_cpu_grp, my_dev_grp, tp_rank % eff_size, eff_size


def ensure_mla_a2a_channel(
    tp_group: Any,
    *,
    group_size: int = 0,
    use_p2p: bool = True,
    num_ctas: int = 32,
    use_pdl: bool = True,
    cap_bytes: int = _DEFAULT_CAP_BYTES,
) -> MlaA2aChannel | None:
    """Initialize (once per TP group) the WS-1A P2P or NCCL All-to-All channel.

    Must be called outside CUDA Graph capture because it allocates persistent
    buffers and exchanges CUDA IPC handles over the CPU process group.
    """
    tp_world = int(getattr(tp_group, "world_size", 1))
    if tp_world <= 1:
        return None
    eff_size = tp_world if (group_size <= 0 or group_size >= tp_world) else group_size
    if eff_size <= 1 or tp_world % eff_size != 0:
        return None

    key = (id(tp_group), eff_size, bool(use_p2p))
    if key in _CHANNELS:
        return _CHANNELS[key]
    if torch.cuda.is_current_stream_capturing():
        return None

    cpu_grp, dev_grp, rank, world_size = _resolve_subgroups(tp_group, eff_size)
    device = int(torch.accelerator.current_device_index())
    torch_dev = torch.device(f"cuda:{device}")

    ext = _load_extension() if use_p2p else None
    if ext is not None:
        try:
            from vllm.v1.unified_kv.peer_fetch import local_host_identity

            local_ctrl = int(ext.alloc_device(int(ext.control_bytes()), device))
            q_buf = ext.alloc_ipc_tensor(cap_bytes, device)
            res_buf = ext.alloc_ipc_tensor(cap_bytes, device)
            out_a2a_buf = torch.empty(
                (cap_bytes // 2,), dtype=torch.bfloat16, device=torch_dev
            )

            c_h, c_off, _ = ext.export_region(local_ctrl)
            q_h, q_off, _ = ext.export_region(int(q_buf.data_ptr()))
            r_h, r_off, _ = ext.export_region(int(res_buf.data_ptr()))

            my_info = {
                "host": local_host_identity(),
                "device": device,
                "c_h": bytes(c_h),
                "c_off": int(c_off),
                "q_h": bytes(q_h),
                "q_off": int(q_off),
                "r_h": bytes(r_h),
                "r_off": int(r_off),
            }
            gathered: list[dict[str, Any] | None] = [None] * world_size
            dist.all_gather_object(gathered, my_info, group=cpu_grp)

            same_host = (
                all(g is not None for g in gathered)
                and len({g["host"] for g in gathered if g is not None}) == 1
            )
            p2p_ok = same_host and all(
                bool(ext.can_access_peer(device, int(g["device"])))
                for g in gathered
                if g is not None
            )
            if p2p_ok:
                peer_ctrls: list[int] = [0] * world_size
                peer_qs: list[int] = [0] * world_size
                peer_rs: list[int] = [0] * world_size
                for p in range(world_size):
                    if p == rank:
                        peer_ctrls[p] = local_ctrl
                        peer_qs[p] = int(q_buf.data_ptr())
                        peer_rs[p] = int(res_buf.data_ptr())
                    else:
                        info = gathered[p]
                        assert info is not None
                        peer_ctrls[p] = int(
                            ext.open_region(info["c_h"], info["c_off"], device)
                        )
                        peer_qs[p] = int(
                            ext.open_region(info["q_h"], info["q_off"], device)
                        )
                        peer_rs[p] = int(
                            ext.open_region(info["r_h"], info["r_off"], device)
                        )
                dist.barrier(group=cpu_grp)
                chan = MlaA2aChannel(
                    is_p2p=True,
                    ext=ext,
                    comm_group=dev_grp,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    num_ctas=max(1, min(64, int(num_ctas))),
                    use_pdl=bool(use_pdl),
                    cap_bytes=cap_bytes,
                    local_ctrl=local_ctrl,
                    peer_ctrls=peer_ctrls,
                    q_buf=q_buf,
                    peer_qs=peer_qs,
                    res_buf=res_buf,
                    peer_rs=peer_rs,
                    out_a2a_buf=out_a2a_buf,
                )
                _CHANNELS[key] = chan
                logger.info(
                    "Unified KV MLA Batch-Split (WS-1A) 1-hop P2P channel ready: "
                    "rank=%d/%d device=%d ctas=%d pdl=%s cap=%dMiB",
                    rank,
                    world_size,
                    device,
                    chan.num_ctas,
                    chan.use_pdl,
                    cap_bytes // (1024 * 1024),
                )
                return chan

            logger.warning(
                "WS-1A P2P unavailable (same_host=%s); falling back to NCCL.",
                same_host,
            )
            ext.free_device(local_ctrl)
        except Exception:
            logger.exception(
                "WS-1A P2P channel init failed; falling back to NCCL."
            )

    # NCCL fallback channel (for debugging / non-P2P topologies)
    q_buf = torch.empty((cap_bytes,), dtype=torch.uint8, device=torch_dev)
    res_buf = torch.empty((cap_bytes,), dtype=torch.uint8, device=torch_dev)
    out_a2a_buf = torch.empty(
        (cap_bytes // 2,), dtype=torch.bfloat16, device=torch_dev
    )
    chan = MlaA2aChannel(
        is_p2p=False,
        ext=None,
        comm_group=dev_grp,
        rank=rank,
        world_size=world_size,
        device=device,
        num_ctas=int(num_ctas),
        use_pdl=False,
        cap_bytes=cap_bytes,
        local_ctrl=0,
        peer_ctrls=[],
        q_buf=q_buf,
        peer_qs=[],
        res_buf=res_buf,
        peer_rs=[],
        out_a2a_buf=out_a2a_buf,
    )
    _CHANNELS[key] = chan
    logger.info(
        "Unified KV MLA Batch-Split (WS-1A) NCCL fallback channel ready: "
        "rank=%d/%d device=%d",
        rank,
        world_size,
        device,
    )
    return chan


def ensure_mla_a2a_channel_from_config(config: Any) -> MlaA2aChannel | None:
    """Resolve the active TP group and ensure the WS-1A channel is initialized."""
    if not getattr(config, "mla_batch_split", False):
        return None
    from vllm.distributed.parallel_state import get_tp_group

    return ensure_mla_a2a_channel(
        get_tp_group(),
        group_size=int(getattr(config, "mla_batch_split_group_size", 0)),
        use_p2p=bool(getattr(config, "mla_batch_split_p2p", True)),
        num_ctas=int(getattr(config, "mla_batch_split_num_ctas", 32)),
        use_pdl=bool(getattr(config, "mla_batch_split_pdl", True)),
    )


def head_to_batch_a2a(
    chan: MlaA2aChannel,
    src: torch.Tensor,
    shard_starts: list[int],
) -> None:
    """All-to-All ``src(T, H_local, D)`` -> ``chan.q_view(T_r, W*H_local, D)``."""
    if chan.is_p2p:
        chan.ext.p2p_mla_head_to_batch_1hop_bf16(
            src,
            shard_starts,
            chan.rank,
            chan.world_size,
            chan.local_ctrl,
            chan.peer_ctrls,
            chan.peer_qs,
            chan.cap_bytes,
            chan.num_ctas,
            chan.use_pdl,
        )
        return

    T, H_local, D = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    send_splits = [
        shard_starts[p + 1] - shard_starts[p] for p in range(chan.world_size)
    ]
    T_r = send_splits[chan.rank]
    recv_splits = [T_r] * chan.world_size
    recv_buf = torch.empty(
        (chan.world_size * T_r, H_local, D), dtype=src.dtype, device=src.device
    )
    dist.all_to_all_single(
        recv_buf,
        src.contiguous(),
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=chan.comm_group,
    )
    if T_r > 0:
        dst = chan.q_view(T_r, chan.world_size * H_local, D)
        dst.copy_(
            recv_buf.view(chan.world_size, T_r, H_local, D)
            .transpose(0, 1)
            .contiguous()
            .view(T_r, 1, chan.world_size * H_local, D)
        )


def batch_to_head_a2a(
    chan: MlaA2aChannel,
    src: torch.Tensor,
    H_local: int,
    D: int,
    shard_starts: list[int],
) -> None:
    """All-to-All ``src(T_r, 1, W*H_local, D)`` -> ``chan.res_view(T, H_local, D)``."""
    if chan.is_p2p:
        chan.ext.p2p_mla_batch_to_head_1hop_bf16(
            src,
            H_local,
            D,
            shard_starts,
            chan.rank,
            chan.world_size,
            chan.local_ctrl,
            chan.peer_ctrls,
            chan.peer_rs,
            chan.cap_bytes,
            chan.num_ctas,
            chan.use_pdl,
        )
        return

    T = shard_starts[-1]
    T_r = shard_starts[chan.rank + 1] - shard_starts[chan.rank]
    send_buf = (
        src.view(T_r, chan.world_size, H_local, D)
        .transpose(0, 1)
        .contiguous()
        .view(chan.world_size * T_r, H_local, D)
    )
    send_splits = [T_r] * chan.world_size
    recv_splits = [
        shard_starts[p + 1] - shard_starts[p] for p in range(chan.world_size)
    ]
    dst = chan.res_view(T, H_local, D)
    dist.all_to_all_single(
        dst,
        send_buf,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=chan.comm_group,
    )
