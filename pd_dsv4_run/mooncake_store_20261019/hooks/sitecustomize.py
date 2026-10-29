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
UKV_FORCE_TAIL_COLD=1  experiment: a partial last prompt page is not forced
                  warm (score_topk warm sets only, the DSV4 policy).
UKV_TAIL_TRACE=1  with UNIFIED_KV_MISS_TRACE_STEADY=1 on the consumer: every
                  traced request also records "tail_sel", its selected
                  compressed ids in the decode-written part of the partial
                  last prompt page ([ceil(prompt / 4), page end)).
UKV_TAIL_WARM_ADD=1  experiment: a forced-warm partial last page is added to
                  the warm set instead of replacing its lowest-score page.
UKV_LOOKUP_TRACE=light  the same lookups, but only the state of three pages
                  (group 0 and group 1 page 0, the first window group's tail
                  page at the prompt boundary), so scheduling timing barely
                  changes.
UKV_EVICT_TRACE=1  who removes the prefix-cache keys a follow-up request needs.
                  When a long request's prefill completes, its replay keys
                  (page 0 and the last page of every full-attention group, the
                  window tail of every window group at the 256-aligned prompt
                  boundary) are watched: UKVWATCH. Every later removal that
                  leaves a watched key with no block is logged with its cause
                  (the stack of tagged entry points: alloc:<request>,
                  writeback, copy_src, c4a_regroup, dedup, quota, overflow,
                  evict_blocks, or the calling function): UKVEVICT. Each long
                  request's free logs its footprint, surviving watched keys and
                  cumulative removal counts per cause: UKVFREE. With
                  UKV_LOOKUP_TRACE=light, each lookup line also names the
                  watched request sharing its group-0 page 0 and which of
                  that request's keys are absent or held.
UKV_TRACE_MIN_TOKENS  prompt length from which requests are traced (4096).
UKV_INJECT_STEP_FAULT=<role>:<pp_rank>:<step>  fault injection: that role's
                  workers of that pipeline stage raise in their <step>-th
                  forward step (the other stage then waits on them).
UKV_SYNC_TRACE=<role>  that Unified KV role's workers synchronize the device
                  at the start of every step, after every forward and after
                  every archive prepare, so a sticky CUDA fault surfaces at
                  the phase that raised it (UKVSYNC), with the last steps'
                  batches and the KV storages' address ranges.
UKV_SYNC_TRACE_LAYERS=1  with UKV_SYNC_TRACE (eager DeepSeek V4 only): also
                  synchronize after every layer's attention and after its MoE.
UKV_SYNC_TRACE_PHASES=<list>  with UKV_SYNC_TRACE: only these of
                  start,forward,layers,archive (default: all but layers,
                  which UKV_SYNC_TRACE_LAYERS=1 adds); the step log is kept
                  either way.
UKV_PP_BCAST_TRACE=<dir>  every PP + async-scheduling sampled-token broadcast
                  (last stage) and receive (other stages) appends "seq kind
                  num_reqs skipped reqs_digest discard_mask time" to
                  <dir>/pp<k>_tp<i>_pid<pid>.tsv, so the two sides can be
                  paired call by call afterwards (pp_bcast_pairs.py).
"""

import bisect
import collections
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
_LOOKUP_MIN_TOKENS = int(os.environ.get("UKV_TRACE_MIN_TOKENS", "4096"))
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


def _victim_state(managers, request):
    """With UKV_EVICT_TRACE: the watched request whose group-0 page 0 this
    request shares, and which of its replay keys are absent or held now."""
    if not _Evict.req_keys or not managers:
        return ""
    from vllm.v1.core.kv_cache_utils import (
        BlockHashListWithBlockSize,
        make_block_hash_with_group_id,
    )

    manager = managers[0]
    pool = manager.block_pool
    hashes = (
        request.block_hashes
        if manager.block_size == pool.hash_block_size
        else BlockHashListWithBlockSize(
            request.block_hashes, pool.hash_block_size, manager.block_size
        )
    )
    if not len(hashes):
        return ""
    watched = _Evict.watch.get(make_block_hash_with_group_id(hashes[0], 0))
    if watched is None:
        return " victim=-"
    victim = watched[0]
    dead, busy = [], []
    for key, group_id, page, key_pool in _Evict.req_keys.get(victim, ()):
        blocks = key_pool.cached_block_hash_to_block.get_all_blocks(key)
        if not blocks:
            dead.append((group_id, page))
        elif all(block.ref_cnt > 0 for block in blocks):
            busy.append((group_id, page))
    total = len(_Evict.req_keys.get(victim, ()))
    return (
        f" victim={victim} dead={len(dead)}/{total} first_dead={dead[:6]}"
        f" busy={len(busy)} first_busy={busy[:3]}"
    )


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
                "UKVLOOKUP req=%s prompt=%d hit=%d probes=%s%s",
                request.request_id,
                request.num_prompt_tokens,
                hit,
                probes,
                _victim_state(managers, request),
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
    original = module._score_topk_batch

    def _score_topk_batch(topks, num_pages, storage_page_size, *, tail_warm, **kw):
        return original(topks, num_pages, storage_page_size, tail_warm=False, **kw)

    module._score_topk_batch = _score_topk_batch


def _patch_tail_trace(module):
    cls = module.DeepseekV4FlashMLAAttention
    original = cls._collect_miss_trace

    def _collect_miss_trace(self, **kw):
        record = original(self, **kw)
        count = kw["num_decode_tokens"]
        page = kw["block_size"]
        toks = kw["topk_indices"][:count].tolist()
        rows = kw["token_to_req"][:count].tolist()
        valid = kw["is_valid"][:count].tolist()
        request_ids, prompt_lens = kw["request_ids"], kw["prompt_lens"]
        selected: dict[str, set[int]] = {}
        for row in range(count):
            index = rows[row]
            if not valid[row] or index >= kw["num_decodes"]:
                continue
            request_id = request_ids[index]
            first = int(prompt_lens[index]) if prompt_lens is not None else 0
            if request_id is None or first % page == 0:
                continue
            end = (first // page + 1) * page
            selected.setdefault(request_id, set()).update(
                tok for tok in toks[row] if first <= tok < end
            )
        for request in record["requests"]:
            request["tail_sel"] = sorted(selected.get(request["request_id"], ()))
        return record

    cls._collect_miss_trace = _collect_miss_trace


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


class _Evict:
    """State of UKV_EVICT_TRACE (scheduler thread only)."""

    ctx: list[tuple[str, str | None]] = []
    # Watched key -> (request id, group id, page).
    watch: dict = {}
    # Request id -> [(key, group id, page, pool)] of its watched keys.
    req_keys: dict = {}
    # Cause -> keys removed with no block left under them.
    counts: collections.Counter = collections.Counter()
    root_pool = None
    logger = None


def _evict_cause():
    ctx = _Evict.ctx
    if ctx:
        actor = next((a for _, a in reversed(ctx) if a is not None), "-")
        return "/".join(tag for tag, _ in ctx), actor
    frame = sys._getframe(2)
    while frame is not None and frame.f_code.co_filename.endswith(
        ("block_pool.py", "sitecustomize.py", "bundle_allocator.py")
    ):
        frame = frame.f_back
    if frame is None:
        return "unknown", "-"
    code = frame.f_code
    return f"{code.co_name}@{os.path.basename(code.co_filename)}:{frame.f_lineno}", "-"


def _evict_record(pool, keys, block_id):
    cache = pool.cached_block_hash_to_block._cache
    gone = [key for key in keys if key not in cache]
    if not gone:
        return
    cause, actor = _evict_cause()
    _Evict.counts[cause] += len(gone)
    watch = _Evict.watch
    hits = [(key, watch[key]) for key in gone if key in watch]
    if not hits:
        return
    now = time.time()
    root = _Evict.root_pool
    free = root.get_num_free_blocks() if root is not None else -1
    for _, (victim, group_id, page) in hits:
        _Evict.logger.info(
            "UKVEVICT victim=%s g=%d page=%d by=%s actor=%s block=%d free=%d t=%.3f",
            victim,
            group_id,
            page,
            cause,
            actor,
            block_id,
            free,
            now,
        )


def _evict_ctx(tag, actor_of=None):
    def wrap(fn):
        def wrapper(*args, **kwargs):
            _Evict.ctx.append((tag, actor_of(*args, **kwargs) if actor_of else None))
            try:
                return fn(*args, **kwargs)
            finally:
                _Evict.ctx.pop()

        return wrapper

    return wrap


def _patch_evict_pool(module):
    from vllm.logger import init_logger
    from vllm.v1.core.kv_cache_utils import get_group_id

    _Evict.logger = init_logger("vllm.ukv_evict_diag")
    pool_cls = module.BlockPool
    remove = pool_cls._remove_cached_block_hashes

    def _remove_cached_block_hashes(self, block):
        removed = remove(self, block)
        if removed:
            _evict_record(self, removed, block.block_id)
        return removed

    evict_group = pool_cls.evict_block_group_keys

    def evict_block_group_keys(self, block_id, group_id):
        block = self.blocks[block_id]
        keys = [
            key
            for key in (block.block_hash, *self.cached_block_hashes_by_block.get(block_id, ()))
            if key is not None and get_group_id(key) == group_id
        ]
        result = evict_group(self, block_id, group_id)
        if keys:
            _evict_record(self, keys, block_id)
        return result

    pool_cls._remove_cached_block_hashes = _remove_cached_block_hashes
    pool_cls.evict_block_group_keys = evict_block_group_keys
    pool_cls.evict_all_cached_blocks = _evict_ctx("overflow")(
        pool_cls.evict_all_cached_blocks
    )
    pool_cls._enforce_cache_quota = _evict_ctx("quota")(pool_cls._enforce_cache_quota)
    pool_cls.evict_blocks = _evict_ctx("evict_blocks")(pool_cls.evict_blocks)


def _evict_class_counts(coordinator, request_id):
    """Non-null blocks the request holds: group 0, first C4A, SWA, state."""
    managers = coordinator.single_type_managers
    held = []
    for group_id in (0, 1, 22, 32):
        if group_id < len(managers):
            blocks = managers[group_id].req_to_blocks.get(request_id, ())
            held.append(sum(not block.is_null for block in blocks))
    return held


def _patch_evict_manager(module):
    manager_cls = module.KVCacheManager
    allocate = manager_cls.allocate_slots

    def allocate_slots(self, request, *args, **kwargs):
        if _Evict.root_pool is None and self.enable_caching:
            _Evict.root_pool = self.block_pool
        _Evict.ctx.append(("alloc", request.request_id))
        try:
            return allocate(self, request, *args, **kwargs)
        finally:
            _Evict.ctx.pop()

    manager_cls.allocate_slots = allocate_slots
    manager_cls.evict_block_keys = _evict_ctx("writeback")(manager_cls.evict_block_keys)
    free = manager_cls.free

    def free_request(self, request):
        rid = request.request_id
        if not self.enable_caching or request.num_prompt_tokens < _LOOKUP_MIN_TOKENS:
            return free(self, request)
        try:
            held = _evict_class_counts(self.coordinator, rid)
        except Exception:
            held = None
        before = self.block_pool.get_num_free_blocks()
        free(self, request)
        keys = _Evict.req_keys.get(rid, ())
        dead = [
            (group_id, page)
            for key, group_id, page, pool in keys
            if key not in pool.cached_block_hash_to_block._cache
        ]
        _Evict.logger.info(
            "UKVFREE req=%s prompt=%d tokens=%d held=%s watched_alive=%d/%d "
            "first_dead=%s free=%d->%d cached=%d t=%.3f counts=%s",
            rid,
            request.num_prompt_tokens,
            request.num_tokens,
            held,
            len(keys) - len(dead),
            len(keys),
            dead[:8],
            before,
            self.block_pool.get_num_free_blocks(),
            self.block_pool.cached_block_count,
            time.time(),
            dict(_Evict.counts.most_common(8)),
        )

    manager_cls.free = free_request


def _patch_evict_coordinator(module):
    from vllm.v1.core.kv_cache_utils import (
        BlockHashListWithBlockSize,
        make_block_hash_with_group_id,
    )
    from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

    def watch(coordinator, request):
        rid = request.request_id
        _Evict.req_keys[rid] = keys = []
        boundary = request.num_prompt_tokens // _ALIGN * _ALIGN
        for group_id, manager in enumerate(coordinator.single_type_managers):
            spec = manager.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = next(iter(spec.kv_cache_specs.values()))
            pool = manager.block_pool
            block_size = manager.block_size
            hashes = (
                request.block_hashes
                if block_size == pool.hash_block_size
                else BlockHashListWithBlockSize(
                    request.block_hashes, pool.hash_block_size, block_size
                )
            )
            end = min(boundary // block_size, len(hashes))
            if isinstance(spec, FullAttentionSpec):
                pages = sorted({0, end - 1})
            else:
                window = getattr(manager, "sliding_window", block_size + 1)
                need = max(1, -(-(window - 1) // block_size))
                pages = range(max(0, end - need), end)
            for page in pages:
                if not 0 <= page < end:
                    continue
                key = make_block_hash_with_group_id(hashes[page], group_id)
                _Evict.watch[key] = (rid, group_id, page)
                keys.append((key, group_id, page, pool))
        present = sum(
            key in pool.cached_block_hash_to_block._cache for key, _, _, pool in keys
        )
        root = _Evict.root_pool
        _Evict.logger.info(
            "UKVWATCH req=%s prompt=%d boundary=%d keys=%d present=%d free=%d t=%.3f",
            rid,
            request.num_prompt_tokens,
            boundary,
            len(keys),
            present,
            root.get_num_free_blocks() if root is not None else -1,
            time.time(),
        )

    for cls in (module.KVCacheCoordinator, module.HybridKVCacheCoordinator):
        cache = cls.__dict__.get("cache_blocks")
        if cache is None:
            continue

        def cache_blocks(self, request, num_computed_tokens, _cache=cache):
            _cache(self, request, num_computed_tokens)
            rid = request.request_id
            if (
                num_computed_tokens >= request.num_prompt_tokens >= _LOOKUP_MIN_TOKENS
                and rid not in _Evict.req_keys
                and not rid.startswith("ukv-")
            ):
                try:
                    watch(self, request)
                except Exception:
                    _Evict.logger.exception("UKVWATCH failed for %s", rid)

        cls.cache_blocks = cache_blocks

    base = module.KVCacheCoordinator
    base.evict_unified_kv_c4a_keys = _evict_ctx(
        "c4a_regroup", lambda self, request_id, *a, **k: request_id
    )(base.evict_unified_kv_c4a_keys)
    base.uncache_duplicate_blocks = _evict_ctx(
        "dedup", lambda self, request_id, *a, **k: request_id
    )(base.uncache_duplicate_blocks)


def _patch_evict_archive(module):
    cls = module.NixlArchiveScheduler
    cls._invalidate_copy_sources = _evict_ctx(
        "copy_src", lambda self, txn: txn.request_id
    )(cls._invalidate_copy_sources)


_PUT_FAIL = os.environ.get("UKV_INJECT_PUT_FAIL", "")


def _patch_put_fail(module):
    """UKV_INJECT_PUT_FAIL=handoff: every put of a handoff export fails
    (returns -1 per key, nothing stored); =all: every put fails."""
    from vllm.logger import init_logger

    logger = init_logger("vllm.ukv_put_fail")
    state = threading.local()
    cls = module.KVCacheStoreSendingThread
    handle = cls._handle_request

    def _handle_request(self, req_meta):
        state.handoff = getattr(req_meta, "handoff_of", None) is not None
        try:
            return handle(self, req_meta)
        finally:
            state.handoff = False

    cls._handle_request = _handle_request

    class _FailPuts:
        def __init__(self, store):
            self._store = store

        def __getattr__(self, name):
            return getattr(self._store, name)

        def batch_put_from_multi_buffers(self, keys, *args):
            if _PUT_FAIL == "all" or getattr(state, "handoff", False):
                logger.warning("UKVPUTFAIL injected for %d keys", len(keys))
                return [-1] * len(keys)
            return self._store.batch_put_from_multi_buffers(keys, *args)

    register = module.MooncakeStoreWorker.register_kv_caches

    def register_kv_caches(self, kv_caches):
        result = register(self, kv_caches)
        self.store = _FailPuts(self.store)
        if self.kv_send_thread is not None:
            self.kv_send_thread.store = self.store
        return result

    module.MooncakeStoreWorker.register_kv_caches = register_kv_caches


def _patch_gate_trace(module):
    """UKV_GATE_TRACE=1: log every gate operation with the live entry count."""
    from vllm.logger import init_logger

    logger = init_logger("vllm.ukv_gate_trace")
    cls = module.HandoffExportGate

    def traced(name):
        original = getattr(cls, name)

        def wrapper(self, key, *args, **kwargs):
            result = original(self, key, *args, **kwargs)
            logger.info(
                "UKVGATE op=%s key=%s result=%s size=%d", name, key, result, len(self)
            )
            return result

        return wrapper

    for name in ("hold", "start", "finish", "forget"):
        setattr(cls, name, traced(name))


_STEP_FAULT = os.environ.get("UKV_INJECT_STEP_FAULT", "")


def _patch_step_fault(module):
    """UKV_INJECT_STEP_FAULT=<role>:<pp_rank>:<step>: the workers of that
    pipeline stage of that Unified KV role (producer/consumer) raise in their
    <step>-th forward step, before the stage's activations go out."""
    from vllm.distributed.parallel_state import get_pp_group
    from vllm.logger import init_logger
    from vllm.v1.unified_kv.config import get_unified_kv_config

    logger = init_logger("vllm.ukv_step_fault")
    role, pp_rank, step = _STEP_FAULT.split(":")
    cls = module.GPUModelRunner
    execute_model = cls.execute_model
    count = [0]

    def wrapper(self, scheduler_output, *args, **kwargs):
        if (
            scheduler_output.total_num_scheduled_tokens > 0
            and get_unified_kv_config().role == role
            and get_pp_group().rank_in_group == int(pp_rank)
        ):
            count[0] += 1
            if count[0] == int(step):
                logger.warning("UKVSTEPFAULT injected at step %d", count[0])
                raise RuntimeError("UKV_INJECT_STEP_FAULT injected fault")
        return execute_model(self, scheduler_output, *args, **kwargs)

    cls.execute_model = wrapper


_SYNC_TRACE = os.environ.get("UKV_SYNC_TRACE", "")
_SYNC_PHASES = set(
    os.environ.get("UKV_SYNC_TRACE_PHASES", "start,forward,archive").split(",")
)
if os.environ.get("UKV_SYNC_TRACE_LAYERS") == "1":
    _SYNC_PHASES.add("layers")


class _Sync:
    """State of UKV_SYNC_TRACE (model thread only)."""

    steps: collections.deque = collections.deque(maxlen=8)
    count = 0
    inside = False
    logged_storages = False
    logger = None


def _sync_active():
    from vllm.v1.unified_kv.config import get_unified_kv_config

    return get_unified_kv_config().role == _SYNC_TRACE


def _sync_check(phase, detail=""):
    import torch

    if phase not in _SYNC_PHASES or torch.cuda.is_current_stream_capturing():
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        _Sync.logger.error(
            "UKVSYNC fault surfaced at %s of step %d %s; last steps: %s",
            phase,
            _Sync.count,
            detail,
            list(_Sync.steps),
        )
        raise


def _describe_step(runner, so):
    num_blocks = runner.kv_cache_config.num_blocks
    reqs, top = [], -1
    for new in so.scheduled_new_reqs:
        top = max([top] + [max(ids) for ids in new.block_ids if ids])
        reqs.append(
            (new.req_id[-8:], "new", new.num_computed_tokens,
             so.num_scheduled_tokens.get(new.req_id, 0))
        )
    cached = so.scheduled_cached_reqs
    for i, rid in enumerate(cached.req_ids):
        ids = cached.new_block_ids[i]
        if ids is not None:
            top = max([top] + [max(group) for group in ids if group])
        reqs.append(
            (rid[-8:], "cached", cached.num_computed_tokens[i],
             so.num_scheduled_tokens.get(rid, 0))
        )
    if top >= num_blocks:
        _Sync.logger.error(
            "UKVSYNC step %d schedules block %d of %d", _Sync.count, top, num_blocks
        )
    return {
        "step": _Sync.count,
        "tokens": so.total_num_scheduled_tokens,
        "max_new_block": top,
        "finished": len(so.finished_req_ids),
        "reqs": reqs,
    }


def _patch_sync_runner(module):
    from vllm.logger import init_logger

    _Sync.logger = init_logger("vllm.ukv_sync_trace")
    cls = module.GPUModelRunner
    execute_model = cls.execute_model
    model_forward = cls._model_forward

    def execute_wrapper(self, scheduler_output, *args, **kwargs):
        if scheduler_output.total_num_scheduled_tokens <= 0 or not _sync_active():
            return execute_model(self, scheduler_output, *args, **kwargs)
        _Sync.count += 1
        if not _Sync.logged_storages:
            _Sync.logged_storages = True
            storages = sorted(
                {
                    (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
                    for t in self.kv_caches
                    if hasattr(t, "untyped_storage")
                }
            )
            _Sync.logger.info(
                "UKVSYNC kv storages: %s",
                [(hex(p), hex(p + n), n) for p, n in storages],
            )
        _sync_check("start")
        try:
            _Sync.steps.append(_describe_step(self, scheduler_output))
        except Exception as exc:
            _Sync.steps.append({"step": _Sync.count, "describe_error": repr(exc)})
        _Sync.inside = True
        try:
            return execute_model(self, scheduler_output, *args, **kwargs)
        except Exception as exc:
            _Sync.logger.error(
                "UKVSYNC step %d raised %r; last steps: %s",
                _Sync.count,
                exc,
                list(_Sync.steps),
            )
            raise
        finally:
            _Sync.inside = False

    def forward_wrapper(self, *args, **kwargs):
        result = model_forward(self, *args, **kwargs)
        if _Sync.inside:
            _sync_check("forward")
        return result

    cls.execute_model = execute_wrapper
    cls._model_forward = forward_wrapper


def _patch_sync_archive(module):
    cls = module.NixlArchiveWorker
    prepare = cls._prepare

    def _prepare(self, txn, *args, **kwargs):
        result = prepare(self, txn, *args, **kwargs)
        if _Sync.logger is not None and _sync_active():
            _sync_check(
                "archive",
                f"txn={getattr(txn.plan, 'producer_request_id', '?')} "
                f"kind={txn.plan.kind}",
            )
        return result

    cls._prepare = _prepare


def _patch_sync_layers(module):
    # The consumer traces these forwards (torch.compile): leave them alone.
    if not _sync_active():
        return
    layer_cls = module.DeepseekV4DecoderLayer
    moe_cls = module.DeepseekV4MoE
    layer_forward = layer_cls.forward
    moe_forward = moe_cls.forward
    current = [""]

    def layer_wrapper(self, *args, **kwargs):
        current[0] = self.prefix
        result = layer_forward(self, *args, **kwargs)
        if _Sync.inside:
            _sync_check("layers", f"after the MoE of {self.prefix}")
        return result

    def moe_wrapper(self, *args, **kwargs):
        if _Sync.inside:
            _sync_check("layers", f"after the attention of {current[0]}")
        return moe_forward(self, *args, **kwargs)

    layer_cls.forward = layer_wrapper
    moe_cls.forward = moe_wrapper


_PPB_DIR = os.environ.get("UKV_PP_BCAST_TRACE", "")


def _patch_pp_bcast_trace(module):
    from vllm.distributed.parallel_state import get_pp_group, get_tp_group

    cls = module.GPUModelRunner
    broadcast = cls._pp_broadcast_prev_sampled_token_ids
    receive = cls._pp_receive_prev_sampled_token_ids_to_input_batch
    state = {"fh": None, "seq": 0}

    def log(self, kind):
        if state["fh"] is None:
            from vllm.v1.unified_kv.config import get_unified_kv_config

            os.makedirs(_PPB_DIR, exist_ok=True)
            name = (
                f"{get_unified_kv_config().role}_pp{get_pp_group().rank_in_group}"
                f"_tp{get_tp_group().rank_in_group}_pid{os.getpid()}.tsv"
            )
            state["fh"] = open(os.path.join(_PPB_DIR, name), "a", buffering=1)  # noqa: SIM115
        num_reqs = self.input_batch.num_reqs
        req_ids = "\0".join(str(r) for r in self.input_batch.req_ids[:num_reqs])
        mask = "".join("1" if x else "0" for x in self.discard_request_mask.np[:num_reqs])
        state["seq"] += 1
        state["fh"].write(
            f"{state['seq']}\t{kind}\t{num_reqs}\t"
            f"{int(self._is_all_reqs_chunked_prefill())}\t"
            f"{hashlib.sha1(req_ids.encode()).hexdigest()[:12]}\t{mask or '-'}\t"
            f"{time.time():.6f}\n"
        )

    def broadcast_wrapper(self, sampled_token_ids):
        log(self, f"send{sampled_token_ids.shape[0]}")
        return broadcast(self, sampled_token_ids)

    def receive_wrapper(self):
        log(self, "recv")
        return receive(self)

    cls._pp_broadcast_prev_sampled_token_ids = broadcast_wrapper
    cls._pp_receive_prev_sampled_token_ids_to_input_batch = receive_wrapper


_TARGETS: dict[str, list] = collections.defaultdict(list)
if _PPB_DIR:
    _TARGETS["vllm.v1.worker.gpu_model_runner"].append(_patch_pp_bcast_trace)
if _STEP_FAULT:
    _TARGETS["vllm.v1.worker.gpu_model_runner"].append(_patch_step_fault)
if _SYNC_TRACE:
    _TARGETS["vllm.v1.worker.gpu_model_runner"].append(_patch_sync_runner)
    _TARGETS[
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_worker"
    ].append(_patch_sync_archive)
    if "layers" in _SYNC_PHASES:
        _TARGETS["vllm.models.deepseek_v4.nvidia.model"].append(_patch_sync_layers)
if _LAYOUT or _SHA_DIR:
    _TARGETS[_MODULE].append(_patch)
if _LOOKUP_TRACE:
    _TARGETS[_MANAGER_MODULE].append(_patch_lookup)
if os.environ.get("UKV_FORCE_TAIL_COLD") == "1":
    _TARGETS["vllm.v1.unified_kv.c4a_permutation"].append(_patch_tail_cold)
if os.environ.get("UKV_TAIL_TRACE") == "1":
    _TARGETS["vllm.models.deepseek_v4.nvidia.flashmla"].append(_patch_tail_trace)
if os.environ.get("UKV_TAIL_WARM_ADD") == "1":
    _TARGETS["vllm.v1.unified_kv.c4a_permutation"].append(_patch_tail_add)
if os.environ.get("UKV_EVICT_TRACE") == "1":
    _TARGETS["vllm.v1.core.block_pool"].append(_patch_evict_pool)
    _TARGETS[_MANAGER_MODULE].append(_patch_evict_manager)
    _TARGETS["vllm.v1.core.kv_cache_coordinator"].append(_patch_evict_coordinator)
    _TARGETS[
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_scheduler"
    ].append(_patch_evict_archive)
if _PUT_FAIL:
    _TARGETS[_MODULE].append(_patch_put_fail)
if os.environ.get("UKV_GATE_TRACE") == "1":
    _TARGETS["vllm.v1.unified_kv.export_gate"].append(_patch_gate_trace)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patches = _TARGETS.pop(name, None)
        if patches is None:
            return None
        if not _TARGETS:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def patched(module):
            exec_module(module)
            for patch in patches:
                patch(module)

        spec.loader.exec_module = patched
        return spec


if _TARGETS:
    sys.meta_path.insert(0, _Finder())
