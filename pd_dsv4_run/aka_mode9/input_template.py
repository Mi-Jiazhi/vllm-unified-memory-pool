"""ukv-peer-copy-rows-dsv4: evaluator for the DeepSeek V4 copy_mode 9 row engine.

CANDIDATE CONTRACT
==================

The operator is one fetch round of vLLM Unified KV's P-side copy engine for
DeepSeek V4 (copy_mode 9). A persistent kernel on the prefill GPU (cuda:0)
snapshots a FetchRequest that the decode GPU (cuda:1) published in its own
memory, then copies the token rows each compact miss page selects from the
packed KV pool (cuda:0) into the decode GPU's staging arena (cuda:1, written
over NVLink peer stores). One page is 16 token rows of a 576-byte value row
(rows 0..15 back to back) followed by their 8-byte scale rows:

    page bytes [0, 9216)      value row r at r * 576
    page bytes [9216, 9344)   scale row r at 9216 + r * 8

A candidate ``kernel.py`` defines exactly:

    DEVICE_SOURCE = r'''...'''   # CUDA C++, self-authored
    CONFIG = {"threads": T, "dynamic_smem_bytes": S}

DEVICE_SOURCE must define

    __device__ void ukv_copy_init(const UkvCopyArgs& args, uint32_t* phase);
    __device__ void ukv_copy_round_rows(const UkvCopyArgs& args,
                                        const FetchRequest* __restrict__ snapshot,
                                        uint32_t request_count,
                                        uint32_t total_pages,
                                        uint64_t layer_offset, bool token_rows,
                                        uint32_t* phase);

It is compiled (nvcc -O3 -std=c++17 --expt-relaxed-constexpr
--expt-extended-lambda -lineinfo -arch sm_90 -DUKV_ENABLE_TMA
-DUKV_MASKED_THREADS=T -DUKV_FETCH_CTAS=C) into namespace ``ukv_eval_engine``
of one translation unit whose other parts are frozen and extracted verbatim
from production (csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu): the
structs, the resolve primitives, and the persistent kernel
``ukv_peer_fetch_persistent_kernel<false, true, UKV_MASKED_DSV4>``. That kernel
runs C = @@CTAS@@ fetch CTAs of T threads (blockIdx.x 0..C-1) and, as production
does with pool conservation, one more CTA after them: the writeback worker,
which never calls ``ukv_copy_init`` or ``ukv_copy_round_rows``. So
``gridDim.x`` is C + 1, or C where conservation writeback is off: the fetch
CTA count is ``UKV_FETCH_CTAS``, never ``gridDim.x``. Per round the driver
waits for ``request_ready``, snapshots
the header, all offsets/ids and the page arrays (``logical_page_ids``,
``row_masks``, and ``staging_rows`` when token_rows), zeroes
``*args.next_page_index``, releases the slot, then calls
``ukv_copy_round_rows`` from every thread of every fetch CTA, then
``cp.async.bulk.commit_group; wait_group 0; __syncthreads()`` and counts the CTA
complete; the last fetch CTA to finish fences (system scope) from thread 0 and
publishes completion. ``ukv_copy_init`` runs once per fetch CTA at kernel
start; ``phase`` points to 64 shared uint32 words zeroed before it, persistent
across rounds.

Each round (compact page i of total_pages; request r owns pages
[request_page_offsets[r], request_page_offsets[r+1])): bit b of
``row_masks[i]`` (b < 16) selects token row b of page i. The k-th selected
row (ascending b) is staged at token
    t = staging_slot_base * 16 + (token_rows ? staging_rows[i] : i * 16) + k
i.e. in staging slot t / 16 (``args.destination_slot_bytes`` bytes apart) at
row t % 16 of both segments (value at (t%16)*576, scale at 9216 + (t%16)*8).
A whole page (mask 0xFFFF) with token_rows has t % 16 == 0. The source page
is the physical block that ``ukv_resolve_page_block`` / ``ukv_resolve_row``
return; its bytes start at block * args.frame_stride_bytes + layer_offset.
Unselected staging bytes must stay untouched. Faults are raised through the
resolve primitives (or ukv_raise_fault) exactly as V0 raises them; a faulting
page is skipped and the round still completes.

Provided to DEVICE_SOURCE (global namespace): FetchRequest, FetchControl,
UkvCopyArgs, UkvRequestSlot, UkvRowLayout UKV_ROW_LAYOUT_DSV4 {16, 576, 8},
ukv_full_row_mask, UKV_MAX_BATCH_REQUESTS (256), UKV_MAX_MISS_PAGES,
UKV_MASKED_THREADS (= T), UKV_FETCH_CTAS (= C), ukv_acquire_load_u32/u64,
ukv_release_store_u32,
ukv_globaltimer, ukv_debug_add, ukv_raise_fault, ukv_lookup_request_slot,
ukv_find_request_slot, ukv_load_request_slot, ukv_resolve_row,
ukv_resolve_page, ukv_resolve_page_block, ukv_page_offsets, the fault codes,
``extern __shared__ uint8_t ukv_smem[]`` (dynamic shared memory) and the
``ukv_rctx`` resolve context. The request table and block rows are reachable
only through these primitives; do not read ``ukv_rctx`` fields directly.

Rules (enforced by this evaluator):
- DEVICE_SOURCE and CONFIG are plain literals: the evaluator reads them from
  kernel.py's syntax tree and never imports or runs kernel.py.
- C = @@CTAS@@ fetch CTAs, plus the writeback CTA; 160 <= T <= 320, T % 32 == 0
  (sm_90 caps a thread at 168 registers at 320 threads, 255 at 256); static +
  dynamic shared memory <= 231552 bytes.
- All of a round's stores are issued before ukv_copy_round_rows returns.
- Nothing about requests, block rows or row_offset may be cached across
  rounds: the evaluator rewrites block rows (under their seqlock) and request
  slots' row_offset between rounds of one launch.
- The FetchRequest layout and the decode-side inputs are fixed (P/D ABI 5).

Correctness (every evaluation, V0 and candidate): staging is filled with a
sentinel; every selected value and scale row must equal its source row byte
for byte and every other staging byte must still be the sentinel, for
page- and token-addressed staging, with K = 4, 0 and -1 widening, across
mid-launch metadata rewrites, plus bad-input rounds whose fault codes must
match V0's. Every shape's correctness launches run twice, with and without the
writeback CTA in the grid; timing and the bad-input rounds run with it, as
production does by default. The publisher also checks, at every observed
completion, that the driver counted all of its fetch CTAs in (completion may
only come from the driver),
and the last two rounds of every timing launch run after metadata rewrites and
are verified too. This is bit-exact data movement: there are no floating-point
outputs, tolerances or tensor input generators (no ``_make_inputs``), so
numerical/distribution probes do not apply.

Harness: ``test_kernel.py`` is the thin wrapper
``import sys; from input import cli; sys.exit(cli(sys.argv[1:]))``.
``python test_kernel.py [--correctness-only] [--multi-seed N] [--seed S]``
prints one ``[test_kernel] RESULT_JSON=`` line. It needs two peer-capable
GPUs (cuda:0 producer, cuda:1 decode peer): run it only through the sandbox.

Timing: per round, the decode-side publisher records globaltimer just before
it releases request_ready and when it observes completion_seq (publish to
completion). Each launch replays a shape's recorded events (real Pro L31
decode selections) several times interleaved; the first round is dropped.
An event's latency is the median of its replays, a shape's latency the mean
over its events. V0 (the production engine, embedded below as
V0_DEVICE_SOURCE) and the candidate are measured in the
same process in ABBA order.

Score: ``performance_score`` = geometric mean over the TARGET shapes (bs 32,
48, 64, 80; hot and lru recordings; 12k and 80k prompts; page and token
addressing) of V0 latency / candidate latency. GUARD shapes (bs 1, 8, 16,
128) are not scored, but a candidate slower than V0 by more than 2% on any
guard shape fails (all_pass = false). For reference, production copy_mode 6
(whole pages) measured 0.023 / 0.030 ms at bs1 / bs8 and 0.080 ms at bs48 on
the same path (including the decode-side plan build).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = @@DATA_PATH@@
HOLDOUT_PATH = @@HOLDOUT_PATH@@
DRIVER_STAMP = @@DRIVER_STAMP@@
SOURCE_REV = "@@SOURCE_REV@@"
RESULT_PREFIX = "[test_kernel] RESULT_JSON="
CACHE_DIR = Path(os.environ.get("UKV_EVAL_CACHE", "/dockerdata/aka-ops/cache"))

# Fetch CTAs (UKV_FETCH_CTAS). The grid adds the writeback CTA after them.
CTAS = int(os.environ.get("UKV_EVAL_CTAS", @@CTAS@@))
# Timing with the writeback CTA (production's default); 0 times without it.
TAIL_CTA_TIMING = os.environ.get("UKV_EVAL_TAIL_CTA", "1") != "0"
# vllm/v1/unified_kv/config.py _DEFAULT_WRITEBACK_DESCRIPTOR_SLOTS: what the
# idle writeback worker polls every pass.
WRITEBACK_DESCRIPTOR_SLOTS = 24
MAX_SMEM = 231552
SENTINEL = 0xA5
PAGE_ROWS = 16
VALUE_BYTES = 576
SCALE_BYTES = 8
GUARD_TOLERANCE = 1.02
TIMING_REPEATS = int(os.environ.get("UKV_EVAL_REPEATS", "24"))
ROUND_TIMEOUT_NS = 2_000_000_000
LAUNCH_TIMEOUT_S = 60.0
NVCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-lineinfo",
    "-gencode",
    "arch=compute_90,code=sm_90",
    "-DUKV_ENABLE_TMA",
    "-Xcompiler",
    "-fPIC",
    "-shared",
]

# fmt: off
DRIVER_PRELUDE = @@DRIVER_PRELUDE@@

DRIVER_KERNEL = @@DRIVER_KERNEL@@

EVAL_HOST = @@EVAL_HOST@@

# The scoring baseline: production ukv_copy_round_split_rows<16, 36, 8, 8>.
V0_DEVICE_SOURCE = @@V0_DEVICE_SOURCE@@
V0_CONFIG = {"threads": 256, "dynamic_smem_bytes": 0}
# fmt: on


class EvalError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidate(path: Path) -> tuple[str, dict]:
    """DEVICE_SOURCE and CONFIG as literals; the candidate file is never run."""
    import ast

    values = {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise EvalError(f"{path.name}: {exc}") from exc
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("DEVICE_SOURCE", "CONFIG"):
                try:
                    values[target.id] = ast.literal_eval(node.value)
                except ValueError as exc:
                    raise EvalError(f"{path.name}: {target.id} must be a literal") from exc
    source = values.get("DEVICE_SOURCE")
    config = dict(values.get("CONFIG") or {})
    if not isinstance(source, str) or "ukv_copy_round_rows" not in source:
        raise EvalError(f"{path.name}: DEVICE_SOURCE must define ukv_copy_round_rows")
    threads = int(config.get("threads", 0))
    smem = int(config.get("dynamic_smem_bytes", 0))
    if threads % 32 or not 160 <= threads <= 320:
        raise EvalError(f"CONFIG threads must be a multiple of 32 in [160, 320], got {threads}")
    if smem < 0 or smem > MAX_SMEM:
        raise EvalError(f"CONFIG dynamic_smem_bytes out of range: {smem}")
    return source, {"threads": threads, "dynamic_smem_bytes": smem}


def _nvcc() -> str:
    for candidate in (
        os.environ.get("NVCC"),
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise EvalError("nvcc not found")


def translation_unit(device_source: str) -> str:
    # A driver that also instantiates production's candidate row engine names
    # it; only the UKV_MASKED_DSV4 instance is built here, so this one stands in.
    stand_in = (
        [
            "namespace ukv_masked_candidate = ukv_eval_engine;",
            "constexpr int UKV_ROWS_CANDIDATE_THREADS = UKV_MASKED_THREADS;",
        ]
        if "ukv_masked_candidate" in DRIVER_KERNEL
        else []
    )
    return "\n".join(
        [
            "#include <cuda.h>",
            "#include <cuda_runtime.h>",
            "#include <climits>",
            "#include <cstddef>",
            "#include <cstdint>",
            DRIVER_PRELUDE,
            "static_assert(2u * UKV_MASKED_THREADS > UKV_MAX_BATCH_REQUESTS,",
            '              "the copy_mode 9 snapshot reads the offsets in two passes");',
            "// Always null: where production passes args.debug_times (null unless",
            "// UKV_DEBUG_TIMING), V0 passes this, keeping its timing branch a runtime",
            "// one as in production.",
            "__device__ uint64_t* ukv_eval_debug_times = nullptr;",
            "namespace ukv_eval_engine {",
            "#line 1 \"DEVICE_SOURCE\"",
            device_source,
            "}  // namespace ukv_eval_engine",
            *stand_in,
            "#line 1 \"frozen_driver\"",
            DRIVER_KERNEL,
            EVAL_HOST,
        ]
    )


def build(device_source: str, config: dict, tag: str):
    """Compile one revision into a shared library (cached by content)."""
    nvcc = _nvcc()
    flags = NVCC_FLAGS + [
        f"-DUKV_MASKED_THREADS={config['threads']}",
        f"-DUKV_FETCH_CTAS={CTAS}u",
    ]
    unit = translation_unit(device_source)
    key = hashlib.sha256(
        (unit + "\0" + " ".join(flags) + "\0" + nvcc).encode()
    ).hexdigest()[:24]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    library = CACHE_DIR / f"ukv_rows_{key}.so"
    if not library.is_file():
        with tempfile.TemporaryDirectory(prefix="ukv-rows-build-", dir=CACHE_DIR) as tmp:
            source = Path(tmp) / f"{tag}.cu"
            source.write_text(unit)
            output = Path(tmp) / "lib.so"
            started = time.time()
            process = subprocess.run(
                [nvcc, *flags, str(source), "-o", str(output)],
                capture_output=True,
                text=True,
            )
            if process.returncode != 0:
                raise EvalError(
                    f"{tag}: nvcc failed:\n" + (process.stderr or process.stdout)[-6000:]
                )
            os.replace(output, library)
            print(f"[eval] built {tag} in {time.time() - started:.1f}s", flush=True)
    lib = ctypes.CDLL(str(library))
    lib.ukv_eval_last_error.restype = ctypes.c_char_p
    lib.ukv_eval_size.restype = ctypes.c_uint64
    lib.ukv_eval_size.argtypes = [ctypes.c_int]
    return lib


def _check(lib, code: int, what: str) -> None:
    if code != 0:
        raise EvalError(f"{what}: {lib.ukv_eval_last_error().decode()}")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class Dataset:
    """Recorded Pro L31 selections (see pd_dsv4_run/aka_mode9/build_dataset.py)."""

    def __init__(self, path: str) -> None:
        with np.load(path, allow_pickle=False) as npz:
            self.arrays = {name: npz[name] for name in npz.files}
        self.shapes = json.loads(str(self.arrays.pop("shapes_json")))
        self.recordings = json.loads(str(self.arrays.pop("recordings_json")))

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    def event(self, index: int, k: str) -> dict:
        a = self.arrays
        r0, r1 = int(a["ev_req_begin"][index]), int(a["ev_req_begin"][index + 1])
        p0, p1 = int(a["ev_page_begin"][index]), int(a["ev_page_begin"][index + 1])
        counts = a["ev_req_pages"][r0:r1].astype(np.int64)
        return {
            "recording": int(a["ev_recording"][index]),
            "layer": int(a["ev_layer"][index]),
            "requests": a["ev_req"][r0:r1].astype(np.int64),
            "offsets": np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32),
            "pages": a["pg_logical"][p0:p1].astype(np.uint32),
            "masks": a[f"pg_mask_k{k}"][p0:p1].astype(np.uint64),
            "rows": a[f"pg_rows_k{k}"][p0:p1].astype(np.uint32),
        }


# ---------------------------------------------------------------------------
# Device state
# ---------------------------------------------------------------------------

ENGINE_FIELDS = (
    "request snapshot control slots block_rows row_epochs block_row_capacity "
    "max_pages_per_request conserve_pool packed_base packed_bytes staging_base "
    "staging_bytes layer_offsets num_layers frame_stride_bytes payload_bytes "
    "destination_slot_bytes stop_flag next_page_index snapshot_seq done_count "
    "token_rows writeback_descriptors writeback_descriptor_slots"
).split()
PUBLISH_FIELDS = (
    "request control stop_flag rounds offsets ids pages masks staging_rows writes "
    "published_ns completed_ns faults status timeout_ns round_count token_rows "
    "done_count done_seen staging mirror"
).split()
ROUND_DTYPE = np.dtype(
    [
        (name, np.uint32)
        for name in (
            "fetch_seq layer_index request_count staging_slot_base total_pages "
            "offset_begin request_begin page_begin write_begin write_count"
        ).split()
    ]
    + [("mirror_offset", np.uint64), ("mirror_bytes", np.uint64)]
)
WRITE_DTYPE = np.dtype([("address", np.uint64), ("value", np.uint32), ("reserved", np.uint32)])
SLOT_DTYPE = np.dtype(
    [
        ("prefill_request_id", np.uint64),
        ("num_pages", np.int32),
        ("row_offset", np.int32),
        ("request_generation", np.uint32),
        ("pad", np.uint32),
    ]
)


def _hash_request_id(request_id: int) -> int:
    mask = (1 << 64) - 1
    x = request_id & mask
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & mask
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & mask
    x ^= x >> 31
    return x


class Rig:
    """Buffers shared by every revision: producer pool and tables on cuda:0,
    the decode side's request block, control and staging on cuda:1."""

    def __init__(self, data: Dataset, devices: tuple[int, int], seed: int) -> None:
        import torch

        self.torch = torch
        self.data = data
        self.prefill, self.decode = devices
        self.p = torch.device("cuda", self.prefill)
        self.d = torch.device("cuda", self.decode)
        self.sp = torch.cuda.Stream(self.p)
        self.sd = torch.cuda.Stream(self.d)
        geometry = [rec["geometry"] for rec in data.recordings]
        self.packed_bytes = max(int(g["packed_bytes"]) for g in geometry)
        self.slot_bytes = int(geometry[0]["destination_slot_bytes"])
        self.payload_bytes = int(geometry[0]["payload_bytes"])
        self.pool = torch.empty(self.packed_bytes, dtype=torch.uint8, device=self.p)
        self.seed = seed
        self.snapshot = None
        self.request = None
        self.control = torch.zeros(128, dtype=torch.uint8, device=self.d)
        self.scalars = torch.zeros(64, dtype=torch.int32, device=self.p)
        self.staging = torch.empty(0, dtype=torch.uint8, device=self.d)
        self.mirror = torch.empty(0, dtype=torch.uint8, device=self.d)
        self.layer_offsets = {}
        self.max_rows = 0
        self.rows_dev = None
        self.epochs_dev = None
        self.slots_dev = torch.zeros(
            2048 * SLOT_DTYPE.itemsize, dtype=torch.uint8, device=self.p
        )
        for rec in data.recordings:
            g = rec["geometry"]
            chunk = int(g["max_pages_per_request"]) * int(g["num_layers"])
            self.max_rows = max(self.max_rows, chunk * int(g["row_chunks"]))
            self.layer_offsets[rec["name"]] = torch.tensor(
                g["layer_offsets"], dtype=torch.int64, device=self.p
            )
        self.rows_dev = torch.full((self.max_rows,), -1, dtype=torch.int32, device=self.p)
        self.epochs_dev = torch.zeros(self.max_rows, dtype=torch.int32, device=self.p)
        self.libs = {}

    def attach(self, lib) -> None:
        torch = self.torch
        sizes = {i: int(lib.ukv_eval_size(i)) for i in range(13)}
        if sizes[2] != SLOT_DTYPE.itemsize or sizes[7] != 12:
            raise EvalError(f"UkvRequestSlot layout mismatch: {sizes}")
        if sizes[3] != ROUND_DTYPE.itemsize or sizes[4] != WRITE_DTYPE.itemsize:
            raise EvalError(f"publisher struct mismatch: {sizes}")
        if sizes[5] != 8 * len(PUBLISH_FIELDS) or sizes[6] != 8 * len(ENGINE_FIELDS):
            raise EvalError(f"argument block mismatch: {sizes}")
        if self.request is None:
            self.request_bytes = sizes[0]
            self.snapshot = torch.zeros(sizes[0], dtype=torch.uint8, device=self.p)
            self.request = torch.zeros(sizes[0], dtype=torch.uint8, device=self.d)
            # Decode memory, as production allocates and exports them: the idle
            # worker's polls cross the peer link.
            self.writeback = torch.zeros(
                WRITEBACK_DESCRIPTOR_SLOTS * sizes[12], dtype=torch.uint8, device=self.d
            )
            for a, b in ((self.prefill, self.decode), (self.decode, self.prefill)):
                _check(lib, lib.ukv_eval_enable_peer(a, b), "peer access")
            with torch.cuda.stream(self.sp):
                _check(
                    lib,
                    lib.ukv_eval_fill(
                        self.prefill,
                        ctypes.c_uint64(self.pool.data_ptr()),
                        ctypes.c_uint64(self.packed_bytes),
                        ctypes.c_uint64(self.seed),
                        ctypes.c_uint64(self.sp.cuda_stream),
                    ),
                    "pool fill",
                )
            self.sp.synchronize()
        elif sizes[0] != self.request_bytes:
            raise EvalError("FetchRequest size differs between revisions")

    def ensure_staging(self, nbytes: int) -> None:
        if self.staging.numel() < nbytes:
            self.staging = self.mirror = None
            self.torch.cuda.empty_cache()
            self.staging = self.torch.empty(nbytes, dtype=self.torch.uint8, device=self.d)
            self.mirror = self.torch.empty(nbytes, dtype=self.torch.uint8, device=self.d)


# ---------------------------------------------------------------------------
# One shape: install, rounds, expected copies
# ---------------------------------------------------------------------------


class Shape:
    """A shape's requests installed into the producer tables, with each
    request's current and alternate row chunks mirrored on the host."""

    def __init__(self, rig: Rig, sid: str, spec: dict, rng: np.random.Generator) -> None:
        self.rig = rig
        self.sid = sid
        self.spec = spec
        data = rig.data
        self.k = spec["K"]
        self.token_rows = spec["addressing"] == "token"
        self.rec_index = int(spec["recording"])
        rec = data.recordings[self.rec_index]
        self.rec = rec
        g = rec["geometry"]
        self.frame = int(g["frame_stride_bytes"])
        self.offsets_by_layer = [int(v) for v in g["layer_offsets"]]
        self.num_layers = int(g["num_layers"])
        self.max_pages = int(g["max_pages_per_request"])
        self.packed_bytes = int(g["packed_bytes"])
        self.chunk_rows = self.max_pages * self.num_layers
        self.chunks = int(g["row_chunks"])
        self.blocks = (self.packed_bytes - self.payload_tail()) // self.frame
        self.events = [data.event(e, self.k) for e in spec["events"]]
        requests = sorted({int(q) for ev in self.events for q in ev["requests"]})
        if 2 * len(requests) > self.chunks:
            raise EvalError(f"{sid}: {len(requests)} requests exceed the row chunks")
        prefix = f"r{self.rec_index}_"
        ids = data[prefix + "req_id"]
        pages = data[prefix + "req_pages"]
        begin = data[prefix + "req_row_begin"]
        flat = data[prefix + "req_rows"]
        self.local = {q: i for i, q in enumerate(requests)}
        n = len(requests)
        self.ids = np.array([int(ids[q]) for q in requests], dtype=np.uint64)
        self.num_pages = np.array([int(pages[q]) for q in requests], dtype=np.int32)
        # [request, chunk (0 primary, 1 alternate), layer, page]
        self.rows = np.full((n, 2, self.num_layers, self.max_pages), -1, dtype=np.int32)
        for i, q in enumerate(requests):
            count = int(pages[q])
            block = flat[int(begin[q]) : int(begin[q + 1])].reshape(self.num_layers, count)
            self.rows[i, 0, :, :count] = block
            self.rows[i, 1, :, :count] = block
            remap = rng.random((self.num_layers, count)) < 0.1
            self.rows[i, 1][:, :count][remap] = rng.integers(
                0, self.blocks, int(remap.sum()), dtype=np.int64
            ).astype(np.int32)
        order = rng.permutation(self.chunks)[: 2 * n]
        self.chunk_of = order.reshape(n, 2).astype(np.int64)
        self.current = np.zeros(n, dtype=np.int64)
        self.epochs = np.zeros(self.chunks * self.chunk_rows, dtype=np.uint32)
        self.slot_index = np.zeros(n, dtype=np.int64)
        table = np.zeros(2048, dtype=SLOT_DTYPE)
        occupied = np.zeros(2048, dtype=bool)
        for i in range(n):
            index = _hash_request_id(int(self.ids[i])) % 2048
            while occupied[index]:
                index = (index + 1) % 2048
            occupied[index] = True
            self.slot_index[i] = index
            table[index] = (self.ids[i], self.num_pages[i], self.row_offset(i), 0, 0)
        self.table = table

    def payload_tail(self) -> int:
        return max(self.offsets_by_layer) + self.rig.payload_bytes

    def row_offset(self, i: int) -> int:
        return int(self.chunk_of[i, self.current[i]]) * self.chunk_rows

    def install(self) -> None:
        torch = self.rig.torch
        rows = np.full(self.chunks * self.chunk_rows, -1, dtype=np.int32)
        for i in range(len(self.ids)):
            for c in range(2):
                base = int(self.chunk_of[i, c]) * self.chunk_rows
                rows[base : base + self.chunk_rows] = self.rows[i, c].reshape(-1)
        self.epochs[:] = 0
        for i in range(len(self.ids)):
            self.table[int(self.slot_index[i])]["row_offset"] = self.row_offset(i)
        rig = self.rig
        rig.rows_dev[: rows.size].copy_(torch.from_numpy(rows))
        rig.rows_dev[rows.size :].fill_(-1)
        rig.epochs_dev.zero_()
        rig.slots_dev.copy_(torch.from_numpy(self.table.view(np.uint8)))
        torch.cuda.synchronize(rig.p)

    def context(self, lib) -> None:
        rig = self.rig
        _check(
            lib,
            lib.ukv_eval_set_context(
                rig.prefill,
                ctypes.c_uint64(rig.slots_dev.data_ptr()),
                ctypes.c_uint64(rig.rows_dev.data_ptr()),
                ctypes.c_uint64(rig.epochs_dev.data_ptr()),
                ctypes.c_int64(self.chunks * self.chunk_rows),
                ctypes.c_int32(self.max_pages),
                ctypes.c_int32(1),
            ),
            "resolve context",
        )

    # -- host mirror of the producer metadata --------------------------------

    def block_of(self, local: np.ndarray, layer: int, pages: np.ndarray) -> np.ndarray:
        return self.rows[local, self.current[local], layer, pages]

    def remap_writes(self, i: int, layer: int, page: int, block: int) -> list[tuple[int, int]]:
        """Seqlocked rewrite of one block row of request i's current chunk."""
        rig = self.rig
        row = self.row_offset(i) + layer * self.max_pages + page
        epoch = int(self.epochs[row])
        self.epochs[row] = epoch + 2
        self.rows[i, self.current[i], layer, page] = block
        rows_base = rig.rows_dev.data_ptr()
        epochs_base = rig.epochs_dev.data_ptr()
        return [
            (epochs_base + 4 * row, epoch + 1),
            (rows_base + 4 * row, block & 0xFFFFFFFF),
            (epochs_base + 4 * row, epoch + 2),
        ]

    def toggle_writes(self, i: int) -> list[tuple[int, int]]:
        """Move request i to its other row chunk (a writeback/install of the
        request's whole row set)."""
        self.current[i] ^= 1
        address = (
            self.rig.slots_dev.data_ptr()
            + int(self.slot_index[i]) * SLOT_DTYPE.itemsize
            + 12
        )
        return [(address, self.row_offset(i) & 0xFFFFFFFF)]


class Launch:
    """Concatenated rounds of one engine launch plus their expected copies."""

    def __init__(self, shape: Shape, token_rows: bool) -> None:
        self.shape = shape
        self.token_rows = token_rows
        self.rounds = []
        self.offsets = []
        self.ids = []
        self.pages = []
        self.masks = []
        self.rows = []
        self.writes = []
        self.expected = []  # per round: (value_src, value_dst, scale_src, scale_dst)
        self.event_of_round = []
        self.n_offsets = 0
        self.n_ids = 0
        self.n_pages = 0

    def add(
        self,
        event: dict,
        staging_slot_base: int,
        *,
        event_index: int,
        writes=(),
        expect: bool = True,
        ids_override: np.ndarray | None = None,
        pages_override: np.ndarray | None = None,
    ) -> None:
        shape = self.shape
        reference = _reference()
        local = np.array([shape.local[int(q)] for q in event["requests"]], dtype=np.int64)
        ids = shape.ids[local] if ids_override is None else ids_override
        pages = event["pages"] if pages_override is None else pages_override
        offsets = event["offsets"]
        counts = np.diff(offsets.astype(np.int64))
        owner = np.repeat(local, counts)
        write_begin = len(self.writes)
        self.writes.extend(writes)
        slot_bytes = shape.rig.slot_bytes
        mirror = (
            (staging_slot_base * slot_bytes, _slots_needed([event], self.token_rows) * slot_bytes)
            if expect
            else (0, 0)
        )
        self.rounds.append(
            (
                len(self.rounds) + 1,
                event["layer"],
                len(local),
                staging_slot_base,
                len(pages),
                self.n_offsets,
                self.n_ids,
                self.n_pages,
                write_begin,
                len(writes),
                *mirror,
            )
        )
        self.offsets.append(offsets)
        self.ids.append(ids.astype(np.uint64))
        self.pages.append(pages.astype(np.uint32))
        self.masks.append(event["masks"])
        self.rows.append(event["rows"])
        self.n_offsets += len(offsets)
        self.n_ids += len(local)
        self.n_pages += len(pages)
        self.event_of_round.append(event_index)
        if expect:
            layer = event["layer"]
            blocks = shape.block_of(owner, layer, event["pages"].astype(np.int64))
            self.expected.append(
                reference.expected_copies(
                    event["masks"],
                    event["rows"],
                    blocks,
                    token_rows=self.token_rows,
                    staging_slot_base=staging_slot_base,
                    frame_stride_bytes=shape.frame,
                    layer_offset=shape.offsets_by_layer[layer],
                    slot_bytes=shape.rig.slot_bytes,
                )
            )
        else:
            self.expected.append(None)

    def run(self, lib, config: dict, staging_bytes: int, tail: bool) -> dict:
        """One engine launch: CTAS fetch CTAs, plus the writeback CTA if ``tail``."""
        shape = self.shape
        rig = shape.rig
        torch = rig.torch
        dev = rig.d
        rounds = np.array(self.rounds, dtype=ROUND_DTYPE)
        writes = (
            np.array([(a, v, 0) for a, v in self.writes], dtype=WRITE_DTYPE)
            if self.writes
            else np.zeros(1, dtype=WRITE_DTYPE)
        )

        def put(parts, dtype):
            array = np.concatenate(parts).astype(dtype) if parts else np.zeros(1, dtype)
            if array.size == 0:
                array = np.zeros(1, dtype)
            return torch.from_numpy(array.view(np.uint8).copy()).to(dev)

        buffers = {
            "rounds": torch.from_numpy(rounds.view(np.uint8).copy()).to(dev),
            "offsets": put(self.offsets, np.uint32),
            "ids": put(self.ids, np.uint64),
            "pages": put(self.pages, np.uint32),
            "masks": put(self.masks, np.uint64),
            "staging_rows": put(self.rows, np.uint32),
            "writes": torch.from_numpy(writes.view(np.uint8).copy()).to(dev),
        }
        n = len(self.rounds)
        published = torch.zeros(n, dtype=torch.int64, device=dev)
        completed = torch.zeros(n, dtype=torch.int64, device=dev)
        faults = torch.zeros(2 * n, dtype=torch.int32, device=dev)
        status = torch.zeros(4, dtype=torch.int32, device=dev)
        done_seen = torch.zeros(n, dtype=torch.int32, device=dev)
        rig.control.zero_()
        rig.scalars.zero_()
        rig.writeback.zero_()
        torch.cuda.synchronize(rig.p)
        torch.cuda.synchronize(dev)
        scalars = rig.scalars.data_ptr()
        engine = {
            "request": rig.request.data_ptr(),
            "snapshot": rig.snapshot.data_ptr(),
            "control": rig.control.data_ptr(),
            "slots": rig.slots_dev.data_ptr(),
            "block_rows": rig.rows_dev.data_ptr(),
            "row_epochs": rig.epochs_dev.data_ptr(),
            "block_row_capacity": shape.chunks * shape.chunk_rows,
            "max_pages_per_request": shape.max_pages,
            "conserve_pool": 1,
            "packed_base": rig.pool.data_ptr(),
            "packed_bytes": shape.packed_bytes,
            "staging_base": rig.staging.data_ptr(),
            "staging_bytes": staging_bytes,
            "layer_offsets": rig.layer_offsets[shape.rec["name"]].data_ptr(),
            "num_layers": shape.num_layers,
            "frame_stride_bytes": shape.frame,
            "payload_bytes": rig.payload_bytes,
            "destination_slot_bytes": rig.slot_bytes,
            "stop_flag": scalars,
            "next_page_index": scalars + 64,
            "snapshot_seq": scalars + 128,
            "done_count": scalars + 192,
            "token_rows": int(self.token_rows),
            "writeback_descriptors": rig.writeback.data_ptr() if tail else 0,
            "writeback_descriptor_slots": WRITEBACK_DESCRIPTOR_SLOTS if tail else 0,
        }
        publish = {
            "request": rig.request.data_ptr(),
            "control": rig.control.data_ptr(),
            "stop_flag": scalars,
            **{name: buffers[name].data_ptr() for name in buffers},
            "published_ns": published.data_ptr(),
            "completed_ns": completed.data_ptr(),
            "faults": faults.data_ptr(),
            "status": status.data_ptr(),
            "timeout_ns": ROUND_TIMEOUT_NS,
            "round_count": n,
            "token_rows": int(self.token_rows),
            "done_count": scalars + 192,
            "done_seen": done_seen.data_ptr(),
            "staging": rig.staging.data_ptr(),
            "mirror": rig.mirror.data_ptr(),
        }
        engine_args = (ctypes.c_uint64 * len(ENGINE_FIELDS))(
            *[int(engine[name]) for name in ENGINE_FIELDS]
        )
        publish_args = (ctypes.c_uint64 * len(PUBLISH_FIELDS))(
            *[int(publish[name]) for name in PUBLISH_FIELDS]
        )
        _check(
            lib,
            lib.ukv_eval_launch_engine(
                rig.prefill,
                engine_args,
                CTAS + int(tail),
                config["threads"],
                config["dynamic_smem_bytes"],
                ctypes.c_uint64(rig.sp.cuda_stream),
            ),
            "engine launch",
        )
        _check(
            lib,
            lib.ukv_eval_launch_publisher(
                rig.decode, publish_args, ctypes.c_uint64(rig.sd.cuda_stream)
            ),
            "publisher launch",
        )
        deadline = time.monotonic() + LAUNCH_TIMEOUT_S
        for stream in (rig.sd, rig.sp):
            while not stream.query():
                if time.monotonic() > deadline:
                    hang = {
                        "all_pass": False,
                        "failures": [f"{shape.sid}: the persistent kernel hung"],
                        "latency_us_by_shape": {},
                        "performance_score": None,
                        "max_abs_err": 0.0,
                        "max_rel_err": 0.0,
                    }
                    print(RESULT_PREFIX + json.dumps(hang), flush=True)
                    os._exit(3)
                time.sleep(0.0005)
        try:
            torch.cuda.synchronize(rig.p)
            torch.cuda.synchronize(dev)
        except RuntimeError as exc:
            raise EvalError(f"CUDA error during the launch (kernel fault?): {exc}") from exc
        done, timed_out = status[:2].tolist()
        seen = done_seen.cpu().numpy().astype(np.int64)
        early = np.nonzero(seen[:done] < (np.arange(done) + 1) * CTAS)[0]
        return {
            "published": published.cpu().numpy(),
            "completed": completed.cpu().numpy(),
            "faults": faults.cpu().numpy().reshape(-1, 2),
            "rounds_done": done,
            "timed_out_round": timed_out,
            "early_completion": int(early[0]) + 1 if early.size else 0,
        }


_REFERENCE = None


def _reference():
    global _REFERENCE
    if _REFERENCE is None:
        _REFERENCE = _load_module(HERE / "reference.py", "ukv_rows_reference")
    return _REFERENCE


def _verify(
    shape: Shape, launch: Launch, staging_bytes: int, stray: bool = True, mirror: bool = True
) -> list[str]:
    """Every expected row equal to its source; with ``stray``, all other bytes
    still the sentinel. ``mirror`` checks the publisher's copy of each round's
    staging taken when it observed completion, otherwise the final staging."""
    rig = shape.rig
    torch = rig.torch
    failures = []
    staging = (rig.mirror if mirror else rig.staging)[:staging_bytes]
    where = "at completion" if mirror else "after the launch"
    for r, expected in enumerate(launch.expected):
        if expected is None:
            continue
        for name, (src, dst, width) in (
            ("value", (expected[0], expected[1], VALUE_BYTES)),
            ("scale", (expected[2], expected[3], SCALE_BYTES)),
        ):
            if src.size == 0:
                continue
            step = 1 << 15
            for s in range(0, src.size, step):
                span = torch.arange(width, device=rig.p, dtype=torch.int64)
                s_idx = torch.from_numpy(src[s : s + step]).to(rig.p)[:, None] + span
                d_idx = torch.from_numpy(dst[s : s + step]).to(rig.d)[:, None] + span.to(rig.d)
                want = rig.pool[s_idx].to(rig.d)
                got = staging[d_idx]
                bad = (want != got).any(dim=1)
                if bool(bad.any()):
                    first = int(bad.nonzero()[0])
                    failures.append(
                        f"round {r + 1} (event {launch.event_of_round[r]}): "
                        f"{int(bad.sum())} {name} rows differ {where}; first staged "
                        f"at byte {int(dst[s + first])}"
                    )
                    break
                staging[d_idx] = SENTINEL
    if stray and not failures:
        written = staging != SENTINEL
        if bool(written.any()):
            index = int(written.nonzero()[0])
            failures.append(
                f"{int(written.sum())} staging bytes outside the selected rows were "
                f"written {where} (first at byte {index}, slot {index // rig.slot_bytes})"
            )
    return failures


def _round_failures(shape: Shape, result: dict, what: str) -> list[str]:
    if result["timed_out_round"]:
        return [f"{shape.sid}: {what} round {result['timed_out_round']} never completed"]
    if result["early_completion"]:
        return [
            f"{shape.sid}: {what} round {result['early_completion']} completed before "
            "every CTA of the driver finished it"
        ]
    return []


# ---------------------------------------------------------------------------
# Evaluation passes
# ---------------------------------------------------------------------------


def _popcount16(masks: np.ndarray) -> np.ndarray:
    bits = (masks[:, None] >> np.arange(PAGE_ROWS, dtype=np.uint64)) & np.uint64(1)
    return bits.sum(axis=1).astype(np.int64)


def _slots_needed(events: list[dict], token_rows: bool) -> int:
    if not token_rows:
        return max(max(len(e["pages"]) for e in events), 1)
    worst = 1
    for e in events:
        if len(e["pages"]):
            end = int((e["rows"].astype(np.int64) + _popcount16(e["masks"])).max())
            worst = max(worst, -(-end // PAGE_ROWS))
    return worst


def correctness_launch(shape: Shape, rng: np.random.Generator, mutate: bool) -> Launch:
    """Every event once at its own staging region; with ``mutate``, every
    event again after rewriting some of its rows and moving one of its
    requests to the other row chunk."""
    launch = Launch(shape, shape.token_rows)
    per = _slots_needed(shape.events, shape.token_rows)
    base = 0
    passes = 2 if mutate else 1
    for p in range(passes):
        for e, event in enumerate(shape.events):
            writes = []
            if p == 1 and len(event["pages"]):
                writes = _mutation_writes(shape, event, rng)
            launch.add(event, base, event_index=e, writes=writes)
            base += per
    launch.staging_slots = base
    return launch


def _mutation_writes(shape: Shape, event: dict, rng: np.random.Generator) -> list:
    local = np.array([shape.local[int(q)] for q in event["requests"]])
    counts = np.diff(event["offsets"].astype(np.int64))
    owner = np.repeat(local, counts)
    writes = shape.toggle_writes(int(rng.choice(local)))
    picks = rng.choice(len(event["pages"]), min(8, len(event["pages"])), replace=False)
    for i in picks:
        writes += shape.remap_writes(
            int(owner[i]),
            event["layer"],
            int(event["pages"][i]),
            int(rng.integers(0, shape.blocks)),
        )
    return writes


def timing_launch(shape: Shape, repeats: int, rng: np.random.Generator) -> Launch:
    """``repeats`` passes over the shape's events, alternating the two staging
    halves as the decode side does by layer parity, then two untimed rounds
    after metadata rewrites whose staged rows are verified."""
    launch = Launch(shape, shape.token_rows)
    half = _slots_needed(shape.events, shape.token_rows)
    n = 0
    for _ in range(repeats):
        for e, event in enumerate(shape.events):
            launch.add(event, (n % 2) * half, event_index=e, expect=False)
            n += 1
    launch.timed_rounds = n
    busiest = sorted(range(len(shape.events)), key=lambda e: -len(shape.events[e]["pages"]))
    for e in (busiest + busiest)[:2]:
        event = shape.events[e]
        if not len(event["pages"]):
            continue
        writes = _mutation_writes(shape, event, rng)
        launch.add(event, (n % 2) * half, event_index=e, writes=writes)
        n += 1
    launch.staging_slots = 2 * half
    return launch


def fault_launch(shape: Shape) -> Launch:
    """Bad inputs, one per round, then a clean round."""
    launch = Launch(shape, shape.token_rows)
    e = max(range(len(shape.events)), key=lambda i: len(shape.events[i]["pages"]))
    event = shape.events[e]
    per = _slots_needed([event], shape.token_rows)
    local = np.array([shape.local[int(q)] for q in event["requests"]])
    counts = np.diff(event["offsets"].astype(np.int64))
    owner = np.repeat(local, counts)
    first = int(owner[0])
    first_position = int(np.nonzero(counts)[0][0])
    # 1. a logical page past the request's page count
    pages = event["pages"].copy()
    pages[0] = shape.num_pages[first]
    launch.add(event, 0, event_index=e, expect=False, pages_override=pages)
    # 2. a row the decode side owns
    row = shape.row_offset(first) + event["layer"] * shape.max_pages + int(event["pages"][0])
    address = shape.rig.rows_dev.data_ptr() + 4 * row
    original = int(shape.rows[first, shape.current[first], event["layer"], int(event["pages"][0])])
    launch.add(event, per, event_index=e, expect=False, writes=[(address, 0xFFFFFFFE)])
    # 3. an id the producer never installed
    ids = shape.ids[local].copy()
    ids[first_position] = np.uint64(0x7EADBEEF00000000 + int(ids[first_position]) % 1000)
    launch.add(
        event, 2 * per, event_index=e, expect=False, writes=[(address, original & 0xFFFFFFFF)],
        ids_override=ids,
    )
    # 4. clean
    launch.add(event, 3 * per, event_index=e)
    launch.staging_slots = 4 * per
    return launch


def _staging_bytes(slots: int, rig: Rig) -> int:
    return max(slots, 1) * rig.slot_bytes


def run_correctness(
    shape: Shape, lib, config: dict, seed: int, *, mutate: bool = True, tail: bool = True
) -> list[str]:
    rng = np.random.default_rng(seed)
    shape.install()
    shape.context(lib)
    launch = correctness_launch(shape, rng, mutate)
    nbytes = _staging_bytes(launch.staging_slots, shape.rig)
    shape.rig.ensure_staging(nbytes)
    shape.rig.staging[:nbytes].fill_(SENTINEL)
    shape.rig.mirror[:nbytes].fill_(SENTINEL)
    result = launch.run(lib, config, nbytes, tail)
    failures = _round_failures(shape, result, "correctness")
    if failures:
        return failures
    bad = result["faults"][:, 0] != 0
    if bad.any():
        r = int(np.argmax(bad))
        failures.append(
            f"{shape.sid}: round {r + 1} raised fault {int(result['faults'][r, 0])} "
            f"(detail {int(result['faults'][r, 1])})"
        )
    for mirror in (True, False):
        if not failures:
            failures += [
                f"{shape.sid}: {f}" for f in _verify(shape, launch, nbytes, mirror=mirror)
            ]
    return failures


def run_faults(shape: Shape, lib, config: dict) -> tuple[list[int], list[str]]:
    shape.install()
    shape.context(lib)
    launch = fault_launch(shape)
    nbytes = _staging_bytes(launch.staging_slots, shape.rig)
    shape.rig.ensure_staging(nbytes)
    shape.rig.staging[:nbytes].fill_(SENTINEL)
    shape.rig.mirror[:nbytes].fill_(SENTINEL)
    result = launch.run(lib, config, nbytes, tail=True)
    failures = _round_failures(shape, result, "bad-input")
    if failures:
        return [], failures
    codes = [int(c) for c in result["faults"][:, 0]]
    # Only the clean round's rows are checked; the bad rounds' staging is
    # cleared back to the sentinel first.
    per = launch.staging_slots // 4
    shape.rig.staging[: 3 * per * shape.rig.slot_bytes].fill_(SENTINEL)
    failures = _verify(shape, launch, nbytes) or _verify(shape, launch, nbytes, mirror=False)
    return codes, failures


def run_timing(shape: Shape, lib, config: dict, repeats: int, seed: int) -> float:
    shape.install()
    shape.context(lib)
    launch = timing_launch(shape, repeats, np.random.default_rng(seed))
    nbytes = _staging_bytes(launch.staging_slots, shape.rig)
    shape.rig.ensure_staging(nbytes)
    result = launch.run(lib, config, nbytes, TAIL_CTA_TIMING)
    failures = _round_failures(shape, result, "timing")
    if (result["faults"][:, 0] != 0).any():
        failures.append(f"{shape.sid}: timing rounds raised faults")
    if not failures:
        failures = [
            f"{shape.sid}: timing launch: {f}"
            for f in _verify(shape, launch, nbytes, stray=False)
        ]
    if failures:
        raise EvalError("; ".join(failures))
    timed = launch.timed_rounds
    latency = (result["completed"] - result["published"])[:timed].astype(np.float64) / 1000.0
    events = np.array(launch.event_of_round[:timed])
    per_event = []
    for e in range(len(shape.events)):
        samples = latency[1:][events[1:] == e]
        per_event.append(float(np.median(samples)))
    return float(np.mean(per_event))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _devices() -> tuple[int, int]:
    value = os.environ.get("UKV_EVAL_DEVICES", "0,1")
    a, b = (int(v) for v in value.split(","))
    return a, b


def _geomean(values):
    values = [v for v in values if v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else 0.0


def evaluate(
    kernel_path: Path,
    *,
    correctness_only: bool = False,
    extra_seeds: int = 0,
    seed: int = 0,
    holdout: bool = False,
    shape_filter: list[str] | None = None,
) -> dict:
    started = time.time()
    failures: list[str] = []
    data = Dataset(HOLDOUT_PATH if holdout else DATA_PATH)
    shape_ids = [s for s in data.shapes if not shape_filter or s in shape_filter]
    v0_source, v0_config = V0_DEVICE_SOURCE, dict(V0_CONFIG)
    source, config = _candidate(kernel_path)
    v0 = build(v0_source, v0_config, "v0")
    cand = build(source, config, "candidate")
    info = (ctypes.c_int64 * 4)()
    rig = Rig(data, _devices(), seed=0x5EED0000 + seed)
    rig.attach(v0)
    rig.attach(cand)
    _check(cand, cand.ukv_eval_kernel_info(rig.prefill, config["dynamic_smem_bytes"], info),
           "kernel info")
    kernel_info = {
        "static_smem": int(info[0]),
        "registers": int(info[1]),
        "local_bytes": int(info[2]),
        "max_threads": int(info[3]),
        "threads": config["threads"],
        "dynamic_smem": config["dynamic_smem_bytes"],
    }
    if info[0] + config["dynamic_smem_bytes"] > MAX_SMEM:
        failures.append(f"shared memory {info[0]} + {config['dynamic_smem_bytes']} > {MAX_SMEM}")
    if info[3] < config["threads"]:
        failures.append(f"kernel cannot launch {config['threads']} threads ({info[3]} max)")
    rng = np.random.default_rng(seed)
    shapes = {
        sid: Shape(rig, sid, data.shapes[sid], np.random.default_rng(seed * 7919 + i))
        for i, sid in enumerate(shape_ids)
    }

    # Correctness: every shape on both grids (with and without the writeback
    # CTA), plus K = 0 / -1 widening on the bs48 shapes.
    grids = ((True, f"{CTAS}+1 CTAs"), (False, f"{CTAS} CTAs"))
    if not failures:
        seeds = [seed + 101 * s for s in range(1 + max(0, extra_seeds))]
        for s in seeds:
            for sid, shape in shapes.items():
                for tail, grid in grids:
                    failures += [
                        f"[{grid}] {f}"
                        for f in run_correctness(
                            shape, cand, config, s + zlib.crc32(sid.encode()), tail=tail
                        )
                    ]
                    if failures:
                        break
                if failures:
                    break
            if failures:
                break
        if not failures:
            for sid, spec in data.shapes.items():
                if sid not in shapes or spec["bs"] != 48:
                    continue
                for n, k in enumerate(("0", "m1")):
                    variant = Shape(rig, sid, {**spec, "K": k}, np.random.default_rng(seed + n))
                    failures += [
                        f.replace(sid, f"{sid}/K{k}")
                        for f in run_correctness(variant, cand, config, seed + 7)
                    ]
    # Bad inputs: the candidate's fault codes must match V0's.
    if not failures:
        probe = next(
            (shapes[s] for s in shapes if data.shapes[s]["bs"] == 8), next(iter(shapes.values()))
        )
        want, v0_fail = run_faults(probe, v0, v0_config)
        got, cand_fail = run_faults(probe, cand, config)
        if v0_fail:
            failures.append(f"evaluator: V0 failed its bad-input rounds: {v0_fail}")
        if got[:3] != want[:3] or (got and got[3] != 0):
            failures.append(f"bad-input fault codes {got} differ from V0's {want}")
        failures += [f"clean round after faults: {f}" for f in cand_fail]
        fault_codes = {"v0": want, "candidate": got}
    else:
        fault_codes = None

    result = {
        "all_pass": False,
        "failures": failures,
        "latency_us_by_shape": {},
        "v0_latency_us_by_shape": {},
        "speedup_by_shape": {},
        "performance_score": None,
        "speedup_vs_ref_mean": None,
        "speedup_vs_ref_geomean": None,
        "performance_objective": "target_shape_speedup_geomean_vs_v0",
        "latency_us_geomean": 0.0,
        "latency_us_arith_mean": 0.0,
        "max_abs_err": 0.0,
        "max_rel_err": 0.0,
        "numerical_metrics": {},
        "nonfinite_outputs": [],
        "kernel_info": kernel_info,
        "fault_codes": fault_codes,
        "evaluator": "ukv-peer-copy-rows-dsv4/input.py",
        "driver_stamp": DRIVER_STAMP,
        "fetch_ctas": CTAS,
        "tail_cta_timing": TAIL_CTA_TIMING,
    }
    if failures or correctness_only:
        result["all_pass"] = not failures
        result["seconds"] = round(time.time() - started, 1)
        return result

    repeats = TIMING_REPEATS
    v0_lat, cand_lat = {}, {}
    for sid, shape in shapes.items():
        a1 = run_timing(shape, v0, v0_config, repeats, seed + 1)
        b1 = run_timing(shape, cand, config, repeats, seed + 2)
        b2 = run_timing(shape, cand, config, repeats, seed + 3)
        a2 = run_timing(shape, v0, v0_config, repeats, seed + 4)
        v0_lat[sid] = (a1 + a2) / 2
        cand_lat[sid] = (b1 + b2) / 2
    speedups = {sid: v0_lat[sid] / cand_lat[sid] for sid in shapes}
    targets = [sid for sid in shapes if data.shapes[sid]["role"] == "target"]
    guards = [sid for sid in shapes if data.shapes[sid]["role"] == "guard"]
    for sid in guards:
        if cand_lat[sid] > GUARD_TOLERANCE * v0_lat[sid]:
            failures.append(
                f"guard {sid}: {cand_lat[sid]:.2f} us vs V0 {v0_lat[sid]:.2f} us "
                f"(> {GUARD_TOLERANCE:.2f}x)"
            )
    score = _geomean([speedups[s] for s in targets]) if targets else None
    latencies = list(cand_lat.values())
    result.update(
        {
            "all_pass": not failures,
            "failures": failures,
            "latency_us_by_shape": {s: round(v, 3) for s, v in cand_lat.items()},
            "v0_latency_us_by_shape": {s: round(v, 3) for s, v in v0_lat.items()},
            "speedup_by_shape": {s: round(v, 4) for s, v in speedups.items()},
            "performance_score": score,
            "speedup_vs_ref_mean": score,
            "speedup_vs_ref_geomean": score,
            "guard_speedup_min": min((speedups[s] for s in guards), default=None),
            "latency_us_geomean": _geomean(latencies),
            "latency_us_arith_mean": sum(latencies) / len(latencies),
            "seconds": round(time.time() - started, 1),
        }
    )
    return result


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ukv-peer-copy-rows-dsv4 evaluator")
    parser.add_argument("--kernel", default="kernel.py")
    parser.add_argument("--version", default=None, help="memory version label (unused)")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--multi-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--shape" + "-id", action="append", dest="shape_ids")
    parser.add_argument("--correctness-max-rel-l2", type=float, default=None)
    args, _unknown = parser.parse_known_args(argv)
    try:
        result = evaluate(
            Path(args.kernel).resolve(),
            correctness_only=args.correctness_only,
            extra_seeds=args.multi_seed,
            seed=args.seed,
            holdout=args.holdout,
            shape_filter=args.shape_ids,
        )
    except EvalError as exc:
        result = {
            "all_pass": False,
            "failures": [str(exc)],
            "latency_us_by_shape": {},
            "performance_score": None,
            "max_abs_err": 0.0,
            "max_rel_err": 0.0,
            "numerical_metrics": {},
            "nonfinite_outputs": [],
            "evaluator": "ukv-peer-copy-rows-dsv4/input.py",
        }
    if result.get("latency_us_by_shape"):
        for sid in sorted(result["latency_us_by_shape"]):
            print(
                f"[eval] {sid:<28} cand {result['latency_us_by_shape'][sid]:8.2f} us  "
                f"v0 {result['v0_latency_us_by_shape'][sid]:8.2f} us  "
                f"x{result['speedup_by_shape'][sid]:.3f}",
                flush=True,
            )
    print(RESULT_PREFIX + json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(cli())
