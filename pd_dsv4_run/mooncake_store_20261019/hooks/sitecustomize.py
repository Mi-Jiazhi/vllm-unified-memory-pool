"""Diagnostics for MooncakeStoreConnector runs (T0 of the Mooncake plan).

Put this directory first on PYTHONPATH.

UKV_MC_LAYOUT=1   log every registered KV storage (shape, stride, layers,
                  inferred page size) and the KV cache groups, per rank.
UKV_MC_SHA=<dir>  append "op key sha256 nbytes unix_time" for every key put to
                  or got from the store to <dir>/tp<rank>_pid<pid>.tsv, so put
                  and get bytes can be compared per key afterwards.
UKV_MC_RANKSHA=1  with UKV_MC_SHA: every rank also logs "frame key sha" for
                  every key of each save request, not only its striped share,
                  so ranks can be compared per key (are pages replicated?).
UKV_LOOKUP_TRACE=1  log each long request's producer-local prefix lookup:
                  the hit, and per full-attention group where its chain stops
                  (key absent, or cached only in blocks still referenced, with
                  their export pins), plus the window tails at that boundary.
UKV_FORCE_TAIL_COLD=1  experiment: UnifiedKVConfig.writable_prompt_tail is
                  False, so a partial last prompt page is not forced warm.
UKV_TAIL_WARM_ADD=1  experiment: a forced-warm partial last page is added to
                  the warm set instead of replacing its lowest-score page.
UKV_LOOKUP_TRACE=light  the same lookups, but only the state of three pages
                  (group 0 and group 1 page 0, the first window group's tail
                  page at the prompt boundary), so scheduling timing barely
                  changes.
"""

import bisect
import hashlib
import importlib.abc
import importlib.util
import os
import sys
import threading
import time

_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker"
_MANAGER_MODULE = "vllm.v1.core.kv_cache_manager"
_LAYOUT = os.environ.get("UKV_MC_LAYOUT") == "1"
_SHA_DIR = os.environ.get("UKV_MC_SHA", "")
_LOOKUP_TRACE = os.environ.get("UKV_LOOKUP_TRACE") in ("1", "light")
_LOOKUP_LIGHT = os.environ.get("UKV_LOOKUP_TRACE") == "light"
_LOOKUP_MIN_TOKENS = 4096
_ALIGN = 256


class _ShaStore:
    """Forwarding proxy that hashes the bytes of every put / successful get."""

    def __init__(self, store, regions, path):
        self._store = store
        self._regions = regions  # sorted [(base, end, uint8 view)]
        self._bases = [r[0] for r in regions]
        self._lock = threading.Lock()
        self._fh = open(path, "a", buffering=1)  # noqa: SIM115

    def __getattr__(self, name):
        return getattr(self._store, name)

    def _digest(self, addrs, sizes):
        h = hashlib.sha256()
        for addr, size in zip(addrs, sizes):
            i = bisect.bisect_right(self._bases, addr) - 1
            base, end, view = self._regions[i]
            assert base <= addr and addr + size <= end, (addr, size)
            h.update(view[addr - base : addr - base + size].cpu().numpy().tobytes())
        return h.hexdigest()

    def _log(self, op, keys, addrs, sizes, ok):
        now = time.time()
        lines = [
            f"{op}\t{k}\t{self._digest(a, s)}\t{sum(s)}\t{now:.6f}\n"
            for k, a, s, good in zip(keys, addrs, sizes, ok)
            if good
        ]
        with self._lock:
            self._fh.writelines(lines)

    def log_frames(self, req_meta, token_databases, lcm_block_size):
        if req_meta.current_event is not None:
            req_meta.current_event.synchronize()
        token_len = req_meta.token_len_chunk // lcm_block_size * lcm_block_size
        keys, addrs, sizes, pages = [], [], [], []
        for g_idx, db in enumerate(token_databases):
            for start, end, block_hash in db.process_tokens(
                token_len, req_meta.block_hashes
            ):
                addr, size, _ = db.prepare_value(start, end, req_meta.block_ids[g_idx])
                keys.append(db.key_for(block_hash))
                addrs.append(addr)
                sizes.append(size)
                # The group's own bytes; the frame tail is padding for groups
                # whose page is smaller than the largest group's.
                pages.append([min(size[0], self.group_page_bytes[g_idx])])
        ok = [True] * len(keys)
        self._log("frame", keys, addrs, sizes, ok)
        self._log("page", keys, addrs, pages, ok)

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, *args):
        self._log("put", keys, addrs, sizes, [True] * len(keys))
        return self._store.batch_put_from_multi_buffers(keys, addrs, sizes, *args)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes, *args):
        res = self._store.batch_get_into_multi_buffers(keys, addrs, sizes, *args)
        self._log("get", keys, addrs, sizes, [v >= 0 for v in res])
        return res


def _patch(module):
    import torch

    from vllm.logger import init_logger

    logger = init_logger("vllm.ukv_mc_diag")
    original = module.MooncakeStoreWorker.register_kv_caches

    def register_kv_caches(self, kv_caches):
        num_blocks = self.cache_config.num_gpu_blocks
        by_storage = {}
        for name, value in kv_caches.items():
            tensor = value if isinstance(value, torch.Tensor) else value[0]
            storage = tensor.untyped_storage()
            by_storage.setdefault(storage.data_ptr(), []).append((name, tensor))
        regions = []
        for ptr, entries in sorted(by_storage.items()):
            name, tensor = entries[0]
            storage = tensor.untyped_storage()
            nbytes = storage.nbytes()
            if _LAYOUT:
                el = tensor.element_size()
                page = nbytes // num_blocks
                outer = [
                    d
                    for d in range(tensor.ndim)
                    if tensor.stride(d) * el > page
                ]
                offsets = sorted(
                    {t.data_ptr() - ptr for _, t in entries}
                )
                logger.info(
                    "MCDIAG storage rank=%d ptr=%#x nbytes=%d page=%d "
                    "num_blocks=%d layers=%d first=%s shape=%s stride=%s "
                    "dtype=%s storage_offset=%d outer_dims=%s "
                    "distinct_view_offsets=%s",
                    self.tp_rank,
                    ptr,
                    nbytes,
                    page,
                    num_blocks,
                    len(entries),
                    name,
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    tensor.storage_offset(),
                    outer,
                    offsets[:8] + (["..."] if len(offsets) > 8 else []),
                )
            view = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                storage
            )
            regions.append((ptr, ptr + nbytes, view))
        if _LAYOUT:
            for g_idx, group in enumerate(self._kv_cache_groups):
                spec = group.kv_cache_spec
                logger.info(
                    "MCDIAG group rank=%d g=%d spec=%s block_size=%d "
                    "page_size_bytes=%s layers=%d first=%s",
                    self.tp_rank,
                    g_idx,
                    type(spec).__name__,
                    spec.block_size,
                    getattr(spec, "page_size_bytes", "?"),
                    len(group.layer_names),
                    group.layer_names[:2],
                )
        if _SHA_DIR:
            os.makedirs(_SHA_DIR, exist_ok=True)
            path = os.path.join(_SHA_DIR, f"tp{self.tp_rank}_pid{os.getpid()}.tsv")
            self.store = _ShaStore(self.store, regions, path)
            self.store.group_page_bytes = [
                g.kv_cache_spec.page_size_bytes for g in self._kv_cache_groups
            ]
        result = original(self, kv_caches)
        if _LAYOUT:
            db = self.token_dbs[0]
            logger.info(
                "MCDIAG registered rank=%d segments=%d block_len=%s put_step=%d "
                "key_tp_rank=%d lcm_block_size=%d",
                self.tp_rank,
                len(db.kv_caches_base_addr),
                sorted(set(db.block_len)),
                self.put_step,
                self.head_or_tp_rank,
                self.coord.lcm_block_size,
            )
        return result

    module.MooncakeStoreWorker.register_kv_caches = register_kv_caches

    if _SHA_DIR and os.environ.get("UKV_MC_RANKSHA") == "1":
        handle = module.KVCacheStoreSendingThread._handle_request

        def _handle_request(self, req_meta):
            if req_meta.req_id in self.stored_requests and isinstance(
                self.store, _ShaStore
            ):
                self.store.log_frames(
                    req_meta, self.token_databases, self.coord.lcm_block_size
                )
            return handle(self, req_meta)

        module.KVCacheStoreSendingThread._handle_request = _handle_request


def _patch_lookup(module):
    from vllm.logger import init_logger
    from vllm.v1.core.kv_cache_utils import (
        BlockHashListWithBlockSize,
        make_block_hash_with_group_id,
    )
    from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

    logger = init_logger("vllm.ukv_lookup_diag")
    original = module.KVCacheManager.get_computed_blocks
    logged: dict[str, int] = {}

    def page_status(coordinator, manager, group_id, hashes, page):
        key = make_block_hash_with_group_id(hashes[page], group_id)
        blocks = manager.block_pool.cached_block_hash_to_block.get_all_blocks(key)
        if not blocks:
            return "absent"
        if any(block.ref_cnt == 0 for block in blocks):
            return None
        refs = [block.ref_cnt for block in blocks]
        pins = [coordinator._export_pins.get(id(block), 0) for block in blocks]
        return f"busy(ref={refs},pins={pins})"

    def get_computed_blocks(self, request):
        result = original(self, request)
        hit = result[1]
        if (
            request.num_prompt_tokens < _LOOKUP_MIN_TOKENS
            or logged.get(request.request_id) == hit
        ):
            return result
        logged[request.request_id] = hit
        coordinator = self.coordinator
        limit = request.num_tokens - 1
        if _LOOKUP_LIGHT:
            managers = coordinator.single_type_managers
            boundary = limit // _ALIGN * _ALIGN
            probes = []
            for group_id in (0, 1, 22):
                if group_id >= len(managers):
                    continue
                manager = managers[group_id]
                pool = manager.block_pool
                hashes = (
                    request.block_hashes
                    if manager.block_size == pool.hash_block_size
                    else BlockHashListWithBlockSize(
                        request.block_hashes, pool.hash_block_size, manager.block_size
                    )
                )
                page = 0 if group_id < 22 else boundary // manager.block_size - 1
                if 0 <= page < len(hashes):
                    status = page_status(coordinator, manager, group_id, hashes, page)
                    probes.append((group_id, page, status or "free"))
            logger.info(
                "UKVLOOKUP req=%s prompt=%d hit=%d probes=%s",
                request.request_id,
                request.num_prompt_tokens,
                hit,
                probes,
            )
            return result
        stops, windowed = [], []
        for group_id, manager in enumerate(coordinator.single_type_managers):
            spec = manager.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = next(iter(spec.kv_cache_specs.values()))
            pool = manager.block_pool
            hashes = (
                request.block_hashes
                if manager.block_size == pool.hash_block_size
                else BlockHashListWithBlockSize(
                    request.block_hashes, pool.hash_block_size, manager.block_size
                )
            )
            if not isinstance(spec, FullAttentionSpec):
                windowed.append((group_id, manager, hashes))
                continue
            stop, status = min(len(hashes), limit // manager.block_size), "ok"
            for page in range(stop):
                status = page_status(coordinator, manager, group_id, hashes, page)
                if status is not None:
                    stop = page
                    break
            else:
                status = "ok"
            stops.append((stop * manager.block_size, group_id, status))
        stops.sort()
        reach = stops[0][0] // _ALIGN * _ALIGN if stops else 0
        tails = []
        for group_id, manager, hashes in windowed:
            need = max(1, -(-(manager.sliding_window - 1) // manager.block_size))
            end = reach // manager.block_size
            for page in range(max(0, end - need), min(end, len(hashes))):
                status = page_status(coordinator, manager, group_id, hashes, page)
                if status is not None:
                    tails.append((group_id, page, status))
                    break
        logger.info(
            "UKVLOOKUP req=%s prompt=%d tokens=%d hit=%d full_attn_reach=%d "
            "first_stops=%s window_tail_misses=%d first_tail_miss=%s",
            request.request_id,
            request.num_prompt_tokens,
            request.num_tokens,
            hit,
            reach,
            stops[:3],
            len(tails),
            tails[:1],
        )
        return result

    module.KVCacheManager.get_computed_blocks = get_computed_blocks


def _patch_tail_cold(module):
    module.UnifiedKVConfig.writable_prompt_tail = property(lambda self: False)


def _patch_tail_add(module):
    import numpy as np

    original = module._score_topk_batch

    def _score_topk_batch(topks, num_pages, storage_page_size, *, tail_warm, **kw):
        selections = original(
            topks, num_pages, storage_page_size, tail_warm=False, **kw
        )
        if not tail_warm or num_pages <= 0:
            return selections
        tail = num_pages - 1
        return [
            pages if tail in pages else np.append(pages, tail).astype(np.int64)
            for pages in selections
        ]

    module._score_topk_batch = _score_topk_batch


_TARGETS = {}
if _LAYOUT or _SHA_DIR:
    _TARGETS[_MODULE] = _patch
if _LOOKUP_TRACE:
    _TARGETS[_MANAGER_MODULE] = _patch_lookup
if os.environ.get("UKV_FORCE_TAIL_COLD") == "1":
    _TARGETS["vllm.v1.unified_kv.config"] = _patch_tail_cold
if os.environ.get("UKV_TAIL_WARM_ADD") == "1":
    _TARGETS["vllm.v1.unified_kv.c4a_permutation"] = _patch_tail_add


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patch = _TARGETS.pop(name, None)
        if patch is None:
            return None
        if not _TARGETS:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def patched(module):
            exec_module(module)
            patch(module)

        spec.loader.exec_module = patched
        return spec


if _TARGETS:
    sys.meta_path.insert(0, _Finder())
