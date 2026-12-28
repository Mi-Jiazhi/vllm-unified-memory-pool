// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Host-side C++ implementation of the worker Unified KV admission hot path.
//
// Two pieces share this module:
//
// * group_pages_by_request: the per-layer GPU->host page grouping. The torch
//   reference pays two device-side sorts plus a handful of small tensor
//   dispatches and host synchronizations per call; here the raw page tensors
//   are copied into one pinned staging buffer with a single stream
//   synchronization and the dedup/sort runs on plain integers.
// * WorkerLru: the worker-local page-replacement state. The Python reference
//   keeps three parallel dicts per namespace and re-hashes a string-bearing
//   key on every method call; here each namespace is one
//   unordered_map<page, Entry{block, last_access, frequency}> behind a single
//   lookup.
//
// Both must be behaviorally identical to the Python reference in
// vllm/v1/unified_kv/worker_lru.py and worker_placement.py; the differential
// tests in tests/v1/unified_kv/test_worker_lru_cpp.py pin that down.

#include <torch/extension.h>

#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef USE_CUDA
  #include <c10/cuda/CUDAGuard.h>
  #include <c10/cuda/CUDAStream.h>
  #include <cuda_runtime_api.h>
  #include "../unified_kv_writeback.cuh"
#endif

namespace py = pybind11;

namespace {

constexpr int64_t kRemotePageBlockId = -1;

// ---------------------------------------------------------------------------
// Admission stall attribution (UNIFIED_KV_ADMISSION_TRACE=1)
// ---------------------------------------------------------------------------

constexpr int64_t kTraceEvery = 100;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool admission_trace_enabled() {
  static const bool enabled =
      std::getenv("UNIFIED_KV_ADMISSION_TRACE") != nullptr;
  return enabled;
}

bool writeback_edge_trace_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("UNIFIED_KV_WRITEBACK_EDGE_TRACE");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

// Recomputes the in-flight pin set the way it was computed before the gather
// rewrite and requires the two to agree. Off by default: it reintroduces
// exactly the cost the rewrite removed, so it is a verification switch, not a
// safety net left on in production.
bool check_pin_gather() {
  static const bool enabled =
      std::getenv("UNIFIED_KV_CHECK_PIN_GATHER") != nullptr;
  return enabled;
}

// Redoes the work the gather rewrite removed and throws the answer away, so
// that one binary can be run with and without that cost and nothing else.
// This exists because the equivalence check above is not a usable stand-in for
// it: the check also builds a per-request set and compares, so it costs about
// 2.5x the removed work and touches memory differently. Attributing a step-time
// change to a cost requires putting back that cost, not a larger relative.
bool replay_old_pin_cost() {
  static const bool enabled =
      std::getenv("UNIFIED_KV_REPLAY_PIN_COST") != nullptr;
  return enabled;
}

// Cadence of the writeback executor loop between polls while it still has
// something to discover. Named because the knob below is expressed against it.
constexpr int64_t kPollIdleUs = 1000;

// Report window for the barrier-wait trace. Wider than kTraceEvery because a
// per-layer barrier blocks far more often than the phases that use it.
constexpr int64_t kWaitTraceEvery = 500;

// Floor on that cadence while a caller is parked on a phase the executor
// alone can publish.
//
// The executor learns of every such phase by polling, and nothing wakes it
// when a CUDA event lands or when the producer writes its acknowledgement, so
// this period *is* the discovery latency. The acknowledgement costs two turns
// -- one to issue the 48-byte header snapshot, one to read it -- which at the
// idle cadence puts 1-2ms in front of a fact that is already true.
//
// Three regimes, one variable, so a single build carries every arm:
//   0           off. No announcement, no wake, idle cadence throughout. This
//               is the control.
//   1000        announce only. The parked caller hands the loop one immediate
//               look but does not change its cadence. The wake and the cadence
//               are separate mechanisms and this separates them.
//   20..999     announce, and let the loop poll this fast while parked.
//   unset       kDefaultPollFloorUs, the floor the bs=128 decode runs used.
//
// A malformed or out-of-range value is rejected rather than clamped: silently
// falling back would make a typo in a sweep script read as a null result, and
// clamping toward zero would produce the spin this file rejects above.
constexpr int64_t kDefaultPollFloorUs = 30;

int64_t writeback_poll_floor_us() {
  static const int64_t floor_us = [] {
    const char* env = std::getenv("UNIFIED_KV_WRITEBACK_POLL_FLOOR_US");
    if (env == nullptr || *env == '\0') return kDefaultPollFloorUs;
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(env, &end, 10);
    TORCH_CHECK(errno == 0 && end != env && *end == '\0',
                "UNIFIED_KV_WRITEBACK_POLL_FLOOR_US must be an integer number "
                "of microseconds, got '",
                env, "'");
    if (parsed == 0) return int64_t{0};
    TORCH_CHECK(parsed >= 20 && parsed <= kPollIdleUs,
                "UNIFIED_KV_WRITEBACK_POLL_FLOOR_US must be 0 or in [20, ",
                kPollIdleUs, "], got ", parsed);
    return static_cast<int64_t>(parsed);
  }();
  return floor_us;
}

// Per-rank witness for the barrier wait, printed by the worker process itself.
// The equivalent scheduler counters do not survive the trip: the writeback
// interval is merged only when the transfer stats for that step are non-empty,
// which a decode rank in steady state does not satisfy. Off by default; it
// holds the executor lock while it prints, so it is a measurement switch, not
// something to leave on for a latency run.
bool writeback_wait_trace() {
  static const bool enabled =
      std::getenv("UNIFIED_KV_WRITEBACK_WAIT_TRACE") != nullptr;
  return enabled;
}

// Keeps a discarded computation from being optimised away.
std::atomic<int64_t>& pin_cost_sink() {
  static std::atomic<int64_t> sink{0};
  return sink;
}

// How often, and by how many pages, scanning the in-flight ledger actually
// contributes a pin. Cumulative for the life of the process, because the
// question is whether it is ever nonzero, not what its typical value is.
std::atomic<int64_t>& inflight_pin_calls() {
  static std::atomic<int64_t> calls{0};
  return calls;
}

std::atomic<int64_t>& inflight_pin_pages() {
  static std::atomic<int64_t> pages{0};
  return pages;
}

// A/B switch for the reused grouping bitmaps; "0" restores the per-call
// allocate-and-zero so both can be measured from one .so. Temporary: drop it
// once the reuse is confirmed neutral-or-better on steady tok/s.
bool bitmap_reuse_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_BITMAP_REUSE");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Same, for uploading the block-table patch values as int32 (the table's own
// dtype) instead of int64 plus a device-side .to(kInt).
bool patch_val_int32_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PATCH_VAL_INT32");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Same, for reusing the grouping's pinned staging buffers across calls
// instead of allocating them per call.
bool pinned_reuse_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PINNED_REUSE");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Same, for uploading the enqueue path's index vectors through persistent
// pinned staging with an async copy instead of at::tensor(std::vector, cuda).
bool async_upload_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_ASYNC_UPLOAD");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Sensitivity control, not an optimization: run plan_state N times per request
// and keep the first result. Behaviour is unchanged (the extra passes are
// side-effect-free whenever resident_miss == 0, which steady-state decode is),
// but the plan phase's share of the task grows N-fold. The point is to settle
// whether plan time passes through to the main thread's drain and to TPOT at
// all: the real candidate optimizations are worth ~70us/layer, which is inside
// run-to-run noise, whereas N=4 moves ~4.4ms/step and must be resolvable. If
// TPOT does not track it, no amount of admit_plan work can pay off.
int64_t plan_repeat() {
  static const int64_t reps = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PLAN_REPEAT");
    const int64_t n = env == nullptr ? 1 : std::atoll(env);
    return n < 1 ? 1 : n;
  }();
  return reps;
}

// Per-step mirror replay. Off by default: the Python block-id list is only
// read back by add_row, which fires when a request re-enters the persistent
// batch, and gpu_model_runner._snapshot_unified_kv_block_ids now captures the
// live row at the moment a request leaves it. Replaying every step therefore
// maintained a copy nobody read -- 4233 remaps/step, and ~2.5ms/step of held
// GIL once the replay moved onto the worker.
//
// UNIFIED_KV_MIRROR_REPLAY=1 restores it (both the deferred and the on-worker
// forms, per UNIFIED_KV_MIRROR_REPLAY_ON_WORKER).
bool mirror_replay_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_MIRROR_REPLAY");
    return env != nullptr && std::string(env) != "0";
  }();
  return enabled;
}

// Upload host vectors to the device without the implicit synchronization that
// at::tensor(std::vector, cuda_options) performs.
//
// The convenience form has to assume the caller may free or overwrite the
// vector the moment it returns, so PyTorch stages through a non-pinned buffer
// and inserts a cudaStreamSynchronize -- measured at 8.9us per call on the
// admission worker, twice per task. Copying into PERSISTENT PINNED staging
// instead lets the H2D be genuinely async.
//
// Reuse safety: a slot's pinned block must not be overwritten while its H2D is
// still reading it. In process() the task's copies_done event is recorded after
// every upload and synchronized before process() returns, so the next task on
// this lane cannot race the previous one's copies -- `release()` is called
// there to mark the buffers reusable. If a throw unwinds between the copy and
// that sync, release() is never reached and the buffers are dropped instead.
//
// One instance per admission lane (thread_local at the use site): two lanes
// running the identical code must not share staging.
class IndexUploader {
 public:
  // Slots are fixed rather than keyed, so each call site keeps its own buffers
  // and a large batch never forces a later small one to reallocate.
  enum Slot { kSlots_ = 0, kBlocks_ = 1, kPatchPos_ = 2, kPatchVal_ = 3 };

  template <typename T>
  at::Tensor upload(const std::vector<T>& values, Slot slot,
                    at::ScalarType dtype, at::Device device) {
    Staging& s = staging_[slot];
    const int64_t n = static_cast<int64_t>(values.size());
    if (s.inflight) {
      // The previous upload never reached its completion sync; its H2D may
      // still be reading the pinned block, so start over.
      s.host.reset();
      s.device.reset();
      s.inflight = false;
    }
    if (!s.host.defined() || s.host.numel() < n) {
      s.host =
          at::empty({n}, at::TensorOptions().dtype(dtype).pinned_memory(true));
      s.device =
          at::empty({n}, at::TensorOptions().dtype(dtype).device(device));
    }
    at::Tensor host_view = s.host.narrow(0, 0, n);
    std::memcpy(host_view.data_ptr(), values.data(),
                static_cast<size_t>(n) * sizeof(T));
    at::Tensor device_view = s.device.narrow(0, 0, n);
    s.inflight = true;
    device_view.copy_(host_view, /*non_blocking=*/true);
    return device_view;
  }

  // Call once the uploads issued since the last release are known complete.
  void release() {
    for (Staging& s : staging_) {
      s.inflight = false;
    }
  }

 private:
  struct Staging {
    at::Tensor host;    // pinned
    at::Tensor device;  // high-water device buffer
    bool inflight = false;
  };
  std::array<Staging, 4> staging_;
};

// Same, for letting the GPU produce the per-request page grouping (Tier 2)
// instead of rebuilding it from the full page tensors on the host.
bool gpu_grouping_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_GPU_GROUPING");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Flags for the events the grouping waits on. Blocking-sync parks the thread on
// a driver semaphore; the default (cudaDeviceScheduleAuto) busy-spins.
//
// DEFAULT: spin, as of 2026-09-02. Set UNIFIED_KV_ADMISSION_SYNC_MODE=park to
// go back to blocking-sync.
//
// Parking was originally chosen because a spin burns a core for the whole D2H
// latency and competes with the main thread for memory bandwidth and driver
// locks. The measured cost of parking is the wakeup: the trace puts
// cudaEventSynchronize returning a median 54us (p90 117us) AFTER the last copy
// had already landed on the device -- pure scheduler latency. That trade
// shifted once the grouping moved to the device: the worker now copies back
// ~15KB of CSR (4.9us of device time) instead of 128KB of page tensors, so the
// window a core would spin through is small.
//
// Evidence, stated honestly because it is weaker than the other defaults here:
// the bs=32 A/B put the layer drain at 662.1us parked versus 661.2us spinning,
// which is NOT a resolvable difference -- the two rounds disagreed in sign
// (-11.2us then +9.3us) and the parked arm's own two rounds differed by 19.5us.
// Every configuration measured that day landed in 661-665us regardless of
// lanes, plan threads, or sync mode, so that band is the noise floor. Spin is
// the default because it is not worse on the judged metric and it removes a
// mechanism (scheduler wakeup) from the critical path; it is not a demonstrated
// win. Note also that `d2h` did NOT improve in production (392-419us parked vs
// 416-440us spinning) even though the replay harness showed -37us: with the GPU
// busy the worker is genuinely waiting on the device, not on a wakeup.
unsigned int grouping_event_flags() {
  static const unsigned int flags = [] {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_SYNC_MODE");
    const bool park = env != nullptr && std::string(env) == "park";
    return park ? (cudaEventBlockingSync | cudaEventDisableTiming)
                : cudaEventDisableTiming;
  }();
  return flags;
}

// Windowed phase statistics. A cumulative mean is useless here: startup and
// fault paths produce multi-second outliers that dominate the average forever
// (one 76s task poisoned a 3100-task mean into reading 26ms when the typical
// task was ~1ms). Each report covers only the last kTraceEvery samples and
// leads with the median, which no single outlier can move; the global max is
// still carried so the outliers stay visible.
struct PhaseStats {
  int64_t count = 0;
  int64_t max_ns = 0;
  std::vector<int64_t> window;

  void add(int64_t ns) {
    ++count;
    if (ns > max_ns) {
      max_ns = ns;
    }
    window.push_back(ns);
  }
  double p50_ms() {
    if (window.empty()) {
      return 0.0;
    }
    const size_t mid = window.size() / 2;
    std::nth_element(window.begin(), window.begin() + mid, window.end());
    return static_cast<double>(window[mid]) / 1e6;
  }
  double p99_ms() {
    if (window.empty()) {
      return 0.0;
    }
    const size_t idx = window.size() - 1 - window.size() / 100;
    std::nth_element(window.begin(), window.begin() + idx, window.end());
    return static_cast<double>(window[idx]) / 1e6;
  }
  double max_ms() const { return static_cast<double>(max_ns) / 1e6; }
  void reset_window() { window.clear(); }
};

// Diagnostic owner tags are published only while the named critical section
// owns its mutex. They let a contending thread identify the holder's path.
struct TraceLockOwner {
  std::atomic<const char*>& owner;
  std::atomic<int64_t>& tid;
  bool enabled;

  TraceLockOwner(std::atomic<const char*>& owner_, std::atomic<int64_t>& tid_,
                 const char* name)
      : owner(owner_), tid(tid_), enabled(admission_trace_enabled()) {
    if (enabled) {
      tid.store(static_cast<int64_t>(syscall(SYS_gettid)),
                std::memory_order_relaxed);
      owner.store(name, std::memory_order_release);
    }
  }
  ~TraceLockOwner() {
    if (enabled) owner.store(nullptr, std::memory_order_release);
  }
};

// ---------------------------------------------------------------------------
// group_pages_by_request
// ---------------------------------------------------------------------------

using PageLists = std::vector<std::vector<int32_t>>;

// selected_counts_out, when given, receives per request the number of valid
// top-k slots landing in each selected page, aligned with the selected list.
std::pair<PageLists, PageLists> group_pages_by_request(
    const at::Tensor& page_ids, const at::Tensor& remote_pages,
    const at::Tensor& token_to_req, const at::Tensor& is_valid,
    int64_t num_requests, std::vector<at::Tensor>* keepalive = nullptr,
    PageLists* selected_counts_out = nullptr) {
  TORCH_CHECK(num_requests >= 0, "num_requests must be non-negative");
  // Prologue: reshape/dtype/contiguity normalization of the four inputs. On
  // CUDA these are not free -- a non-int32 or non-contiguous input turns each
  // into a real kernel launch plus an output allocation, all of it inside the
  // d2h phase but outside every sub-timer below. Timed so the phase adds up.
  const auto t_prologue0 = now_ns();
  at::Tensor pages = page_ids.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor remote = remote_pages.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor reqs = token_to_req.reshape({-1}).to(at::kInt).contiguous();
  at::Tensor valid = is_valid.reshape({-1}).to(at::kBool).contiguous();
  const int64_t dbg_prologue = now_ns() - t_prologue0;
  const int64_t num_tokens = reqs.numel();
  const int64_t total = pages.numel();
  TORCH_CHECK(remote.numel() == total,
              "page_ids and remote_pages must have the same element count");
  TORCH_CHECK(valid.numel() == num_tokens,
              "is_valid and token_to_req must have the same element count");
  TORCH_CHECK(num_tokens == 0 || total % num_tokens == 0,
              "page tensors must be a whole number of per-token rows");
  const int64_t width = num_tokens > 0 ? total / num_tokens : 0;

  at::Tensor host_pages;
  at::Tensor host_reqs;
  at::Tensor host_valid;
  int64_t dbg_allocs = 0, dbg_copies = 0, dbg_sync = 0;
  // Points at the reusing thread's in-flight flag while copies are pending;
  // null when the buffers are per-call (nothing to protect).
  bool* pinned_inflight_flag = nullptr;
#ifdef USE_CUDA
  if (pages.is_cuda()) {
    // One pinned staging area, four async copies, one synchronization. The
    // copies are stream-ordered after the kernels that produced the inputs.
    c10::cuda::CUDAGuard guard(pages.device());
    const auto iopts = at::TensorOptions().dtype(at::kInt).pinned_memory(true);
    const auto bopts = at::TensorOptions().dtype(at::kBool).pinned_memory(true);
    {
      const auto t0 = now_ns();
      if (pinned_reuse_enabled()) {
        // Persistent high-water-mark buffers instead of three per-call
        // at::empty. What this removes is not the allocation (the caching host
        // allocator already serves it from a free list) but the bookkeeping
        // around it: freeing a pinned block records one reuse event per stream
        // that touched it, and the next allocate queries those events. That is
        // the (cudaStreamIsCapturing, cudaEventRecordWithFlags) x3 burst plus a
        // cudaEventQuery visible on this thread every layer.
        //
        // Reuse is safe here for a stronger reason than the allocator's own
        // rule: this function ends with cudaEventSynchronize(copies_landed),
        // so every D2H into these buffers has COMPLETED before it returns.
        // The outputs are plain host vectors, so no pointer into the pinned
        // memory escapes. Hence no in-flight copy can ever target a buffer the
        // next call is about to overwrite -- the exact hazard the free-path
        // events exist to prevent.
        //
        // thread_local, not static: the grouping runs on whichever thread owns
        // the task (each admission lane, or the main thread in tests), and a
        // shared buffer would be concurrently overwritten by two lanes.
        // Buffers are never shrunk, so a large batch does not force later
        // small ones to reallocate.
        static thread_local at::Tensor pin_pages, pin_reqs, pin_valid;
        // Covers the exceptional path: a throw between issuing the copies and
        // the sync below would unwind with D2H still in flight into these
        // buffers, and reusing them then WOULD hit the hazard the free-path
        // events prevent. The flag is set before the copies and cleared after
        // the sync, so an unwound call forces the next one to allocate fresh
        // (matching `bitmaps_dirty` for the grouping bitmaps).
        static thread_local bool pinned_inflight = false;
        if (pinned_inflight) {
          pin_pages.reset();
          pin_reqs.reset();
          pin_valid.reset();
          pinned_inflight = false;
        }
        if (!pin_pages.defined() || pin_pages.numel() < 2 * total) {
          pin_pages = at::empty({2 * total}, iopts);
        }
        if (!pin_reqs.defined() || pin_reqs.numel() < num_tokens) {
          pin_reqs = at::empty({num_tokens}, iopts);
        }
        if (!pin_valid.defined() || pin_valid.numel() < num_tokens) {
          pin_valid = at::empty({num_tokens}, bopts);
        }
        pinned_inflight_flag = &pinned_inflight;
        // Narrow to this call's shape: the buffers are at or above it.
        host_pages = pin_pages.narrow(0, 0, 2 * total);
        host_reqs = pin_reqs.narrow(0, 0, num_tokens);
        host_valid = pin_valid.narrow(0, 0, num_tokens);
      } else {
        // Control arm: fresh pinned buffers per call, as before.
        host_pages = at::empty({2 * total}, iopts);
        host_reqs = at::empty({num_tokens}, iopts);
        host_valid = at::empty({num_tokens}, bopts);
      }
      dbg_allocs = now_ns() - t0;
    }
    if (keepalive != nullptr) {
      // A failed stream synchronization must not free in-flight D2H storage,
      // even when the admission thread exits during shutdown.
      keepalive->insert(keepalive->end(), {pages, remote, reqs, valid,
                                           host_pages, host_reqs, host_valid});
    }
    {
      const auto t0 = now_ns();
      if (pinned_inflight_flag != nullptr) {
        *pinned_inflight_flag = true;
      }
      host_reqs.copy_(reqs, /*non_blocking=*/true);
      host_valid.copy_(valid, /*non_blocking=*/true);
      host_pages.narrow(0, 0, total).copy_(pages, /*non_blocking=*/true);
      host_pages.narrow(0, total, total).copy_(remote, /*non_blocking=*/true);
      dbg_copies = now_ns() - t0;
    }
    {
      const auto t0 = now_ns();
      // Wait mode (park vs spin) is a build-wide choice; see
      // grouping_event_flags() for the trade and how it was measured.
      //
      // Per thread, because the event is recorded and waited on by whichever
      // thread runs the grouping (the worker in production, the main thread in
      // tests); sharing one event across threads would let a second waiter
      // bind to the wrong record.
      static thread_local cudaEvent_t copies_landed = nullptr;
      if (copies_landed == nullptr) {
        C10_CUDA_CHECK(
            cudaEventCreateWithFlags(&copies_landed, grouping_event_flags()));
      }
      C10_CUDA_CHECK(cudaEventRecord(
          copies_landed, c10::cuda::getCurrentCUDAStream().stream()));
      C10_CUDA_CHECK(cudaEventSynchronize(copies_landed));
      // Copies are complete: the pinned buffers are safe to reuse next call.
      if (pinned_inflight_flag != nullptr) {
        *pinned_inflight_flag = false;
      }
      dbg_sync = now_ns() - t0;
    }
  } else
#endif
  {
    host_pages = at::cat({pages, remote});
    host_reqs = reqs;
    host_valid = valid;
  }

  const int32_t* const sel_src = host_pages.data_ptr<int32_t>();
  const int32_t* const rem_src = sel_src + total;
  const int32_t* const req_src = host_reqs.data_ptr<int32_t>();
  const bool* const valid_src = host_valid.data_ptr<bool>();

  PageLists selected(num_requests);
  PageLists missed(num_requests);
  int64_t dbg_group_set = 0, dbg_group_emit = 0;
  {
    const auto t0 = now_ns();
    // Bitmap grouping (same algorithm as ukv_mark_miss_pages_kernel on GPU):
    // one pass to set bits — no per-element push_back, no vector growth —
    // then one ordered scan per request emits sorted, unique page ids.
    //
    // The bitmaps are reused across calls instead of allocated per call: at
    // bs=32 they are 64 KiB whose malloc and zero-fill are pure overhead on
    // every layer, and the allocation also contends for the same host
    // allocator locks as the pinned staging above. Reuse requires an all-zero
    // buffer on entry, which the emit pass restores by zeroing each word as it
    // consumes it (the word is already in a register there, so clearing is
    // free). `dirty` covers the exceptional path: if a throw skips the emit
    // pass, the next call pays one full fill to re-establish the invariant.
    constexpr int32_t kMaxPages = 16384;  // matches UKV_MAX_PAGES_PER_REQUEST
    constexpr int64_t kWords = (kMaxPages + 31) / 32;
    const size_t needed = static_cast<size_t>(num_requests) * kWords;
    const bool reuse = bitmap_reuse_enabled();
    static thread_local std::vector<uint32_t> sel_reuse, mis_reuse;
    static thread_local bool bitmaps_dirty = false;
    std::vector<uint32_t> sel_local, mis_local;
    if (reuse) {
      if (sel_reuse.size() < needed) {
        sel_reuse.resize(needed, 0u);
        mis_reuse.resize(needed, 0u);
      }
      if (bitmaps_dirty) {
        std::fill(sel_reuse.begin(), sel_reuse.end(), 0u);
        std::fill(mis_reuse.begin(), mis_reuse.end(), 0u);
      }
      bitmaps_dirty = true;
    } else {
      // Control arm: fresh storage every call, as before the reuse landed.
      sel_local.assign(needed, 0u);
      mis_local.assign(needed, 0u);
    }
    uint32_t* const sel_base = reuse ? sel_reuse.data() : sel_local.data();
    uint32_t* const mis_base = reuse ? mis_reuse.data() : mis_local.data();
    // Token counter beside the selected bitmap, under the same reuse rule: the
    // emit pass zeroes each entry it reads, and a throw in between forces one
    // full fill on the next call.
    static thread_local std::vector<int32_t> cnt_reuse;
    static thread_local bool counts_dirty = false;
    int32_t* cnt_base = nullptr;
    if (selected_counts_out != nullptr) {
      const size_t cells = static_cast<size_t>(num_requests) * kMaxPages;
      if (cnt_reuse.size() < cells) {
        cnt_reuse.resize(cells, 0);
      }
      if (counts_dirty) {
        std::fill(cnt_reuse.begin(), cnt_reuse.end(), 0);
      }
      counts_dirty = true;
      cnt_base = cnt_reuse.data();
      selected_counts_out->assign(static_cast<size_t>(num_requests), {});
    }
    for (int64_t t = 0; t < num_tokens; ++t) {
      if (!valid_src[t]) {
        continue;
      }
      const int32_t req = req_src[t];
      if (req < 0 || req >= num_requests) {
        continue;
      }
      const int32_t* const sel_row = sel_src + t * width;
      const int32_t* const rem_row = rem_src + t * width;
      uint32_t* const sel_bmp = sel_base + static_cast<int64_t>(req) * kWords;
      uint32_t* const mis_bmp = mis_base + static_cast<int64_t>(req) * kWords;
      int32_t* const cnt_row =
          cnt_base != nullptr ? cnt_base + static_cast<int64_t>(req) * kMaxPages
                              : nullptr;
      for (int64_t w = 0; w < width; ++w) {
        const int32_t p = sel_row[w];
        if (p >= 0 && p < kMaxPages) {
          sel_bmp[p >> 5] |= 1u << (p & 31);
          if (cnt_row != nullptr) {
            ++cnt_row[p];
          }
        }
        const int32_t m = rem_row[w];
        if (m >= 0 && m < kMaxPages) {
          mis_bmp[m >> 5] |= 1u << (m & 31);
        }
      }
    }
    const auto t_set = now_ns();
    // Emit sorted unique pages from the bitmaps, zeroing each word on the way
    // out so the next call starts from an all-zero buffer.
    for (int64_t r = 0; r < num_requests; ++r) {
      uint32_t* const sel_bmp = sel_base + r * kWords;
      uint32_t* const mis_bmp = mis_base + r * kWords;
      auto& sel_out = selected[r];
      auto& mis_out = missed[r];
      int64_t sel_count = 0, mis_count = 0;
      for (int64_t w = 0; w < kWords; ++w) {
        sel_count += __builtin_popcount(sel_bmp[w]);
        mis_count += __builtin_popcount(mis_bmp[w]);
      }
      sel_out.reserve(sel_count);
      mis_out.reserve(mis_count);
      int32_t* const cnt_row =
          cnt_base != nullptr ? cnt_base + r * kMaxPages : nullptr;
      std::vector<int32_t>* const cnt_out =
          cnt_row != nullptr ? &(*selected_counts_out)[r] : nullptr;
      if (cnt_out != nullptr) {
        cnt_out->reserve(sel_count);
      }
      for (int64_t w = 0; w < kWords; ++w) {
        uint32_t bits = sel_bmp[w];
        // Only the reuse arm needs the word cleared; in the control arm the
        // buffer is discarded, so zeroing it would charge that arm ~64 KiB of
        // stores per call that the pre-reuse code never paid.
        if (reuse) {
          sel_bmp[w] = 0u;
        }
        while (bits != 0u) {
          const int bit = __builtin_ctz(bits);
          const int32_t page = static_cast<int32_t>(w * 32 + bit);
          sel_out.push_back(page);
          if (cnt_out != nullptr) {
            cnt_out->push_back(cnt_row[page]);
            cnt_row[page] = 0;
          }
          bits &= bits - 1u;
        }
        bits = mis_bmp[w];
        if (reuse) {
          mis_bmp[w] = 0u;
        }
        while (bits != 0u) {
          const int bit = __builtin_ctz(bits);
          mis_out.push_back(static_cast<int32_t>(w * 32 + bit));
          bits &= bits - 1u;
        }
      }
    }
    bitmaps_dirty = false;
    if (cnt_base != nullptr) {
      counts_dirty = false;
    }
    dbg_group_set = t_set - t0;
    dbg_group_emit = now_ns() - t_set;
  }
  // Report sub-phase breakdown alongside the existing self-timer. thread_local
  // rather than static: this block is not trace-gated, so a second admission
  // thread would otherwise race on the windows (see the Part B thread pool).
  {
    static thread_local PhaseStats s_allocs, s_copies, s_sync, s_group_set,
        s_group_emit, s_prologue, s_total;
    const int64_t total_ns = now_ns() - t_prologue0;
    s_allocs.add(dbg_allocs);
    s_copies.add(dbg_copies);
    s_sync.add(dbg_sync);
    s_group_set.add(dbg_group_set);
    s_group_emit.add(dbg_group_emit);
    s_prologue.add(dbg_prologue);
    s_total.add(total_ns);
    if (s_allocs.count % kTraceEvery == 0) {
      // `other` is the residual: total minus every timed segment. A large
      // residual means the cost is in something none of these names covers,
      // which is the failure mode this line exists to expose.
      const double other = s_total.p50_ms() - s_prologue.p50_ms() -
                           s_allocs.p50_ms() - s_copies.p50_ms() -
                           s_sync.p50_ms() - s_group_set.p50_ms() -
                           s_group_emit.p50_ms();
      std::fprintf(stderr,
                   "ukv-admission d2h sub: n=%lld total=%.3fms "
                   "prologue=%.3fms (max %.3f) allocs=%.3fms copies=%.3fms "
                   "sync=%.3fms (max %.3f) group_set=%.3fms "
                   "group_emit=%.3fms (max %.3f) other=%.3fms\n",
                   static_cast<long long>(s_allocs.count), s_total.p50_ms(),
                   s_prologue.p50_ms(), s_prologue.max_ms(), s_allocs.p50_ms(),
                   s_copies.p50_ms(), s_sync.p50_ms(), s_sync.max_ms(),
                   s_group_set.p50_ms(), s_group_emit.p50_ms(),
                   s_group_emit.max_ms(), other);
      for (PhaseStats* s : {&s_allocs, &s_copies, &s_sync, &s_group_set,
                            &s_group_emit, &s_prologue, &s_total}) {
        s->reset_window();
      }
    }
  }
  return {std::move(selected), std::move(missed)};
}

// Parse a Linux cpulist ("0-95,192-287") into a CPU set. Returns false when
// the file is missing or unparsable.
inline bool read_cpulist(const std::string& path, cpu_set_t* out) {
  std::FILE* file = std::fopen(path.c_str(), "r");
  if (file == nullptr) {
    return false;
  }
  char buffer[4096] = {0};
  const size_t read = std::fread(buffer, 1, sizeof(buffer) - 1, file);
  std::fclose(file);
  if (read == 0) {
    return false;
  }
  CPU_ZERO(out);
  const char* cursor = buffer;
  while (*cursor != '\0') {
    char* end = nullptr;
    const long lo = std::strtol(cursor, &end, 10);
    if (end == cursor) {
      break;
    }
    long hi = lo;
    if (*end == '-') {
      cursor = end + 1;
      hi = std::strtol(cursor, &end, 10);
    }
    for (long cpu = lo; cpu <= hi && cpu < CPU_SETSIZE; ++cpu) {
      CPU_SET(static_cast<int>(cpu), out);
    }
    if (*end != ',') {
      break;
    }
    cursor = end + 1;
  }
  return CPU_COUNT(out) > 0;
}

// Affinity mask for the plan pool: the NUMA node that owns the admission
// thread's core, intersected with what the process is allowed to use.
//
// This matters more than it looks. The per-request namespace states are
// allocated by the admission thread, which is pinned to one core; this box has
// two NUMA nodes and the four TP ranks' admission cores straddle both. Left on
// the full process mask, half the pool threads land on the far node and every
// PageMap walk becomes a remote access — measured as a 2.4x inflation of the
// loop's total CPU time, which cancelled the parallel speedup outright.
inline bool admission_numa_mask(cpu_set_t* out) {
  const char* core_env = std::getenv("UNIFIED_KV_ADMISSION_CORE");
  if (core_env == nullptr || std::string(core_env) == "off") {
    return false;
  }
  int core = -1;
  try {
    core = std::stoi(core_env);
  } catch (const std::exception&) {
    return false;
  }
  if (core < 0) {
    return false;
  }
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(getpid(), sizeof(allowed), &allowed) != 0) {
    return false;
  }
  for (int node = 0; node < 64; ++node) {
    cpu_set_t node_cpus;
    const std::string path =
        "/sys/devices/system/node/node" + std::to_string(node) + "/cpulist";
    if (!read_cpulist(path, &node_cpus)) {
      continue;
    }
    if (!CPU_ISSET(core, &node_cpus)) {
      continue;
    }
    CPU_ZERO(out);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &node_cpus) && CPU_ISSET(cpu, &allowed)) {
        CPU_SET(cpu, out);
      }
    }
    return CPU_COUNT(out) > 0;
  }
  return false;
}

// ---------------------------------------------------------------------------
// PlanPool
// ---------------------------------------------------------------------------

// Fixed worker pool for the per-request admission loop.
//
// admit_plan's body is O(batch): each request syncs its block row, touches its
// selected pages and plans its evictions against its OWN namespace state (the
// key includes request_id), victims come only from that request's resident set,
// and the result lands in its own output slot. Nothing crosses requests, so the
// loop parallelizes without changing its output — which matters because the
// P/D regression compares tokens exactly.
//
// Own pool rather than at::parallel_for: this runs on the admission background
// thread, and borrowing torch's intra-op pool there would contend with the main
// thread's own parallel regions. The pool is process-wide and outlives every
// caller, so a task never pays thread creation (the whole region is ~250us at
// bs=32, which a spawn per call would swallow).
class PlanPool {
 public:
  static PlanPool& instance() {
    static PlanPool pool(configured_threads());
    return pool;
  }

  // Parallel slots, counting the calling thread. 1 means "run inline".
  int slots() const { return 1 + static_cast<int>(threads_.size()); }

  // Run body(i, slot) for every i in [0, n). `slot` is a stable index in
  // [0, slots()) the body can use to reach per-thread scratch. Indices are
  // claimed atomically rather than block-partitioned: per-request cost varies
  // with prompt length, so a static split would leave slots idle.
  //
  // One caller at a time: the calling thread takes slot 0, so two concurrent
  // callers would both claim it. The only caller is admit_plan, which holds the
  // LRU lock across its parallel region, so admission lanes are already
  // mutually excluded here.
  void run(int64_t n, const std::function<void(int64_t, int)>& body) {
    if (n <= 0) {
      return;
    }
    if (threads_.empty() || n == 1) {
      for (int64_t i = 0; i < n; ++i) {
        body(i, 0);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      body_ = &body;
      n_ = n;
      next_.store(0, std::memory_order_relaxed);
      pending_ = static_cast<int>(threads_.size());
      error_ = nullptr;
      ++epoch_;
    }
    cv_.notify_all();
    consume(0);
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    body_ = nullptr;
    if (error_ != nullptr) {
      std::exception_ptr error = error_;
      error_ = nullptr;
      std::rethrow_exception(error);
    }
  }

 private:
  // The per-request loop is genuinely independent and O(batch). At bs=32 it is
  // only 10-19% of a task (~0.07-0.13ms of ~0.7ms) and the work is
  // memory-bound PageMap walking, so four slots buy 1.6-2.4x the total CPU
  // time for no steady tok/s change. At bs=128 the plan holds the shared LRU
  // lock long enough to stall the writeback thread: four slots cut the lock's
  // p99 hold 0.766 -> 0.398ms and writeback waits over 1ms 3652 -> 12, so four
  // is the default; set 1 to plan serially.
  static constexpr int kDefaultThreads = 4;

  static int configured_threads() {
    const char* env = std::getenv("UNIFIED_KV_ADMISSION_PLAN_THREADS");
    int threads = kDefaultThreads;
    if (env != nullptr) {
      try {
        threads = std::stoi(env);
      } catch (const std::exception&) {
        threads = kDefaultThreads;
      }
    }
    return std::max(1, threads);
  }

  explicit PlanPool(int threads) {
    // The admission thread pins itself to a single core (see
    // AdmissionWorker::run), and a thread inherits its creator's affinity
    // mask: without a reset every pool thread would land on that one core and
    // the parallel region would be pure overhead. Prefer the admission core's
    // NUMA node over the whole process mask so the per-request states stay
    // local; fall back to the process mask when the topology is unreadable.
    cpu_set_t mask;
    CPU_ZERO(&mask);
    bool have_mask = admission_numa_mask(&mask);
    if (!have_mask) {
      have_mask = sched_getaffinity(getpid(), sizeof(mask), &mask) == 0;
    }
    if (threads > 1) {
      std::fprintf(stderr, "ukv-plan pool: %d slots, affinity %d cpus%s\n",
                   threads, have_mask ? CPU_COUNT(&mask) : 0,
                   have_mask ? "" : " (inherited)");
    }
    for (int i = 1; i < threads; ++i) {
      threads_.emplace_back([this, i, mask, have_mask] {
        if (have_mask) {
          sched_setaffinity(0, sizeof(mask), &mask);
        }
        pthread_setname_np(pthread_self(), "ukv-plan");
        worker(i);
      });
    }
  }

  ~PlanPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

  PlanPool(const PlanPool&) = delete;
  PlanPool& operator=(const PlanPool&) = delete;

  // Claim and run indices until the batch is exhausted. Errors are stashed for
  // the caller to rethrow; a throwing body must not take down a pool thread.
  void consume(int slot) {
    const std::function<void(int64_t, int)>* body = body_;
    const int64_t n = n_;
    for (;;) {
      const int64_t index = next_.fetch_add(1, std::memory_order_relaxed);
      if (index >= n) {
        return;
      }
      try {
        (*body)(index, slot);
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_ == nullptr) {
          error_ = std::current_exception();
        }
        next_.store(n, std::memory_order_relaxed);  // stop the other slots
        return;
      }
    }
  }

  void worker(int slot) {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this, &seen] { return stop_ || epoch_ != seen; });
        if (stop_) {
          return;
        }
        seen = epoch_;
      }
      consume(slot);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --pending_;
      }
      done_cv_.notify_one();
    }
  }

  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  const std::function<void(int64_t, int)>* body_ = nullptr;
  std::atomic<int64_t> next_{0};
  int64_t n_ = 0;
  int pending_ = 0;
  uint64_t epoch_ = 0;
  std::exception_ptr error_;
  bool stop_ = false;
};

// ---------------------------------------------------------------------------
// WorkerLru
// ---------------------------------------------------------------------------

// Same field set as worker_lru.WorkerLRURemap so duck-typed consumers (block
// table patch, admission driver) cannot tell the two apart. compact_slot is
// filled by admit_plan: the page's position in the compact staged-page array
// (CSR-dense over the batch), or -1 when the page is not in the miss list.
struct RemapEntry {
  std::string request_id;
  int64_t request_generation;
  std::string layer_name;
  int64_t group_idx;
  int64_t victim_logical_page_id;
  int64_t logical_page_id;
  int64_t target_block_id;
  int64_t compact_slot = -1;
  // The victim is read by the current step (hot policy only), so its block
  // may be overwritten only after that step's attention for the layer.
  bool victim_selected = false;
};

// Per-request outcome of one batched admit_plan call.
struct AdmitPlanResult {
  std::string request_id;
  int64_t request_generation = 0;
  int64_t access_step = 0;
  std::vector<RemapEntry> remaps;
  std::vector<int64_t> fallback;
  int64_t row_index = -1;
  int64_t row_length = 0;
};

// ---------------------------------------------------------------------------
// Miss / eviction recorder (driven by vllm/v1/unified_kv/miss_record.py)
// ---------------------------------------------------------------------------
//
// The model thread stamps every decode step of the recording window with
// miss_record_set_step(step) before that step's first submission, and with -1
// outside it. A submission copies the stamp into its task, so the planner and
// the ledger, which run later on their own threads, still attribute their
// record to the right step. Records are int32 word streams framed as
// [magic, total_words, version, ...]; 64-bit fields are two words (lo, hi).
// Building one costs a few microseconds of memcpy on the background threads
// and nothing on the model thread.
constexpr int32_t kMissRecordPlanMagic = 0x4E414C50;     // "PLAN"
constexpr int32_t kMissRecordReserveMagic = 0x45565352;  // "RSVE"
constexpr int32_t kMissRecordVersion = 1;
// Reserve outcome of one planned remap.
constexpr int32_t kSwapReserved = 0;
constexpr int32_t kSwapDescriptorBusy = 1;
constexpr int32_t kSwapDescriptorFull = 2;
constexpr int32_t kSwapNoScratch = 3;

class MissRecordWriter {
 public:
  MissRecordWriter(int32_t magic, size_t reserve_words) {
    words_.reserve(reserve_words);
    words_.push_back(magic);
    words_.push_back(0);
    words_.push_back(kMissRecordVersion);
  }
  void i32(int64_t value) { words_.push_back(static_cast<int32_t>(value)); }
  void i64(int64_t value) {
    const uint64_t bits = static_cast<uint64_t>(value);
    words_.push_back(static_cast<int32_t>(bits & 0xffffffffu));
    words_.push_back(static_cast<int32_t>(bits >> 32));
  }
  void str(const std::string& value) {
    i32(static_cast<int64_t>(value.size()));
    const size_t offset = words_.size();
    words_.resize(offset + (value.size() + 3) / 4, 0);
    std::memcpy(words_.data() + offset, value.data(), value.size());
  }
  template <typename T>
  void list(const std::vector<T>& values) {
    i32(static_cast<int64_t>(values.size()));
    for (const T value : values) i32(value);
  }
  std::vector<int32_t> finish() {
    words_[1] = static_cast<int32_t>(words_.size());
    return std::move(words_);
  }

 private:
  std::vector<int32_t> words_;
};

class MissRecorder {
 public:
  static MissRecorder& instance() {
    static MissRecorder recorder;
    return recorder;
  }

  int64_t step() const { return step_.load(std::memory_order_relaxed); }
  void set_step(int64_t step) { step_.store(step, std::memory_order_relaxed); }

  void append(std::vector<int32_t> record) {
    std::lock_guard<std::mutex> lock(mutex_);
    words_ += static_cast<int64_t>(record.size());
    records_.push_back(std::move(record));
  }

  bool first_sighting(const std::string& request_id, const std::string& layer) {
    std::lock_guard<std::mutex> lock(mutex_);
    return seen_.emplace(request_id, layer).second;
  }

  // Writes every buffered record to `path` and clears the buffer. Returns
  // (records, bytes).
  std::pair<int64_t, int64_t> dump(const std::string& path) {
    std::deque<std::vector<int32_t>> records;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      records.swap(records_);
      words_ = 0;
    }
    FILE* out = std::fopen(path.c_str(), "wb");
    TORCH_CHECK(out != nullptr, "cannot open miss record file ", path);
    int64_t bytes = 0;
    for (const auto& record : records) {
      const size_t n =
          std::fwrite(record.data(), sizeof(int32_t), record.size(), out);
      bytes += static_cast<int64_t>(n * sizeof(int32_t));
      if (n != record.size()) {
        std::fclose(out);
        TORCH_CHECK(false, "short write to miss record file ", path);
      }
    }
    TORCH_CHECK(std::fclose(out) == 0, "cannot close miss record file ", path);
    return {static_cast<int64_t>(records.size()), bytes};
  }

  std::pair<int64_t, int64_t> stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    return {static_cast<int64_t>(records_.size()), words_ * 4};
  }

 private:
  std::atomic<int64_t> step_{-1};
  std::mutex mutex_;
  std::deque<std::vector<int32_t>> records_;
  int64_t words_ = 0;
  std::set<std::pair<std::string, std::string>> seen_;
};

struct NsKey {
  std::string request_id;
  int64_t generation;
  std::string layer_name;
  int64_t group_idx;

  bool operator==(const NsKey& other) const {
    return generation == other.generation && group_idx == other.group_idx &&
           request_id == other.request_id && layer_name == other.layer_name;
  }
};

struct NsKeyHash {
  size_t operator()(const NsKey& key) const {
    size_t h = std::hash<std::string>{}(key.request_id);
    constexpr size_t kMix = 0x9e3779b97f4a7c15ULL;
    h ^= std::hash<std::string>{}(key.layer_name) + kMix + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(key.generation) + kMix + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(key.group_idx) + kMix + (h << 6) + (h >> 2);
    return h;
  }
};

// The Python reference spreads this over three parallel dicts
// (logical_to_block / last_access_step / frequency); merging them is what
// removes two thirds of the per-page hash operations.
struct PageEntry {
  int64_t block_id = 0;
  int64_t last_access = 0;
  int64_t frequency = 0;
};

// Dense page storage. Logical page ids are contiguous small integers
// ([0, logical_page_count), a ~740-entry range for a 12k-token prompt), so a
// hash map pays a hash per access to index what is already an array index.
// The cost showed up in three places on the admission thread's critical path:
// sync_row and touch walk every page of a row, and the victim sort's
// comparator hashed twice per comparison — O(n log n) hashes to order n
// pages. Indexing a vector removes all of them.
//
// Iteration order differs from the hash map's, which does not affect results:
// the victim ordering is a total order (last_access, frequency, page, block)
// and every other consumer either sorts or is order-independent.
class PageMap {
 public:
  bool contains(int64_t page) const {
    return page >= 0 && static_cast<size_t>(page) < present_.size() &&
           present_[page] != 0;
  }

  // Null when absent; callers must check. Mirrors find() != end().
  PageEntry* find(int64_t page) {
    return contains(page) ? &entries_[page] : nullptr;
  }
  const PageEntry* find(int64_t page) const {
    return contains(page) ? &entries_[page] : nullptr;
  }

  // Unchecked: only valid for a page the caller already knows is present.
  const PageEntry& at_unchecked(int64_t page) const { return entries_[page]; }

  void set(int64_t page, const PageEntry& entry) {
    if (page < 0) {
      return;
    }
    grow_to(page);
    if (present_[page] == 0) {
      present_[page] = 1;
      ++size_;
    }
    entries_[page] = entry;
  }

  void erase(int64_t page) {
    if (!contains(page)) {
      return;
    }
    present_[page] = 0;
    --size_;
  }

  void clear() {
    present_.assign(present_.size(), 0);
    size_ = 0;
  }

  int64_t size() const { return size_; }
  int64_t capacity_pages() const {
    return static_cast<int64_t>(present_.size());
  }

  // Reserve at least `pages` slots so a row walk never reallocates mid-loop.
  void reserve_pages(int64_t pages) {
    if (pages > 0) {
      grow_to(pages - 1);
    }
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    for (size_t page = 0; page < present_.size(); ++page) {
      if (present_[page] != 0) {
        fn(static_cast<int64_t>(page), entries_[page]);
      }
    }
  }

 private:
  void grow_to(int64_t page) {
    const size_t needed = static_cast<size_t>(page) + 1;
    if (needed > present_.size()) {
      present_.resize(needed, 0);
      entries_.resize(needed);
    }
  }

  std::vector<PageEntry> entries_;
  std::vector<uint8_t> present_;
  int64_t size_ = 0;
};

// Reusable membership set over logical page ids, for the plan's scratch sets
// (selected / pinned / installed / evicted). Same reasoning as PageMap: the
// members are contiguous small integers, so a hash set pays a hash to answer
// what an array index answers. Two extra properties matter here:
//
//   * it is reused across calls, so the per-call construction of four hash
//     sets (measured as the largest single item inside plan_locked) becomes a
//     single O(1) reset;
//   * the reset is an epoch bump rather than a memset, so clearing does not
//     scale with the page capacity.
//
// Out-of-range and negative ids are simply not members, matching the hash
// set's behavior for ids that were never inserted.
class PageSet {
 public:
  void reset() {
    // Wrapping the epoch would alias stale stamps as members; on wrap, clear
    // the stamps so the new epoch starts from a clean slate.
    if (++epoch_ == 0) {
      std::fill(stamps_.begin(), stamps_.end(), 0u);
      epoch_ = 1;
    }
  }

  void insert(int64_t page) {
    if (page < 0) {
      return;
    }
    const size_t idx = static_cast<size_t>(page);
    if (idx >= stamps_.size()) {
      stamps_.resize(idx + 1, 0u);
    }
    stamps_[idx] = epoch_;
  }

  bool contains(int64_t page) const {
    if (page < 0) {
      return false;
    }
    const size_t idx = static_cast<size_t>(page);
    return idx < stamps_.size() && stamps_[idx] == epoch_;
  }

  void assign(const std::vector<int64_t>& pages) {
    reset();
    for (const int64_t page : pages) {
      insert(page);
    }
  }

 private:
  std::vector<uint32_t> stamps_;
  uint32_t epoch_ = 0;
};

// Victim key, materialized alongside the page so the comparator never reads
// the page table: a comparator that looks pages up costs two lookups per
// comparison, i.e. O(n log n) lookups to order n pages.
struct VictimCandidate {
  int64_t last_access;
  int64_t frequency;
  int64_t page;
  int64_t block_id;
};

inline bool victim_less(const VictimCandidate& a, const VictimCandidate& b) {
  return std::tie(a.last_access, a.frequency, a.page, a.block_id) <
         std::tie(b.last_access, b.frequency, b.page, b.block_id);
}

struct NsState {
  PageMap pages;
  // The protected set is always {0 .. protected_sink_count-1} u
  // {protected_tail_page}, so it is a range test rather than a container. It
  // used to be an unordered_set, which the two hottest loops in plan_state
  // queried once per element: the miss loop per non-resident miss and the
  // candidate build per resident page — ~120k hash lookups per step at bs=32
  // across 21 layers.
  int64_t protected_sink_count = 0;
  int64_t protected_tail_page = -1;
  bool is_protected(int64_t page) const {
    return page < protected_sink_count || page == protected_tail_page;
  }
  int64_t prompt_logical_pages = 0;
  int64_t logical_page_count = 0;
  int64_t version = 0;
  // Snapshot of the sync_row inputs the resident mapping was derived from;
  // maintained incrementally by commit. has_snapshot == false forces the next
  // sync_row to rebuild.
  std::vector<int64_t> row_snapshot;
  bool has_snapshot = false;
  int64_t synced_prompt_len = -1;
  int64_t synced_tokens_per_page = 0;

  // Victim ordering, prebuilt off the critical path (see
  // prebuild_victim_orders). It holds every page the *static* criteria admit
  // as a victim -- resident, inside the prompt, not protected -- and is NOT
  // filtered by the step's selection, which is unknown when it is built. The
  // consumer skips selected entries as it pops, which yields the same sequence
  // as filtering before the sort: deleting elements from a sorted range leaves
  // the order of the rest unchanged.
  std::vector<VictimCandidate> victim_order;
  // Bumped by every mutation of `pages` that could invalidate the ordering
  // (sync_row's rebuild, commit). A prebuilt order is only usable while the
  // two match; recency bumps of *selected* pages are deliberately excluded,
  // since those entries are skipped anyway.
  int64_t pages_epoch = 0;
  int64_t victim_order_epoch = -1;

  // Hot policy, dense over prompt pages and independent of residency.
  // heat[p] is the score as of clock tick heat_clock[p] (0 = never scored);
  // the live score is heat[p] * decay^(clock - heat_clock[p]). The clock
  // advances once per distinct access step, so a re-planned step is not
  // counted twice. Mirrors WorkerLRUState in worker_lru.py.
  std::vector<double> heat;
  std::vector<int64_t> heat_clock;
  int64_t clock = 0;
  bool heat_started = false;
  int64_t heat_last_step = 0;
};

// Per-request bookkeeping that the admission worker postpones until after the
// staging->persistent copies are enqueued and copies_done is recorded, i.e.
// after the main thread's drain has been released. Both deferred pieces only
// bump recency, and nothing between the plan and that record reads recency:
// the remaps are already chosen, and the candidate ordering excludes selected
// pages by construction, so touching them cannot reorder it.
//
// `selected` / `miss` point into the caller's widened page lists, which outlive
// the deferred call inside one process() invocation.
struct DeferredPlanTail {
  NsState* state = nullptr;
  const std::vector<int64_t>* selected = nullptr;
  const std::vector<int64_t>* miss = nullptr;
  size_t tail_from = 0;
  int64_t access_step = 0;
};

// Parameters of the heat-score replacement policy; see WorkerKVLRU._plan_hot.
enum class HotThresholdMode { kNone, kRelative, kAbsolute };

struct HotPolicy {
  double decay = 0.7;
  int64_t max_swaps = 4;  // per request, layer and step; 0 = unlimited
  HotThresholdMode threshold_mode = HotThresholdMode::kRelative;
  double threshold = 1.5;
  bool evict_selected = true;
};

// Ages past the table decay to zero. Same size as HOT_DECAY_TABLE_SIZE.
constexpr int64_t kHotDecayTableSize = 256;

class WorkerLru {
 public:
  // ``token_staging``: the fetch stages token-addressed (copy_mode 9), where
  // only the whole pages own a staging slot, see admit_plan_with_deferred.
  explicit WorkerLru(int64_t protected_sink_pages,
                     const std::string& eviction_policy = "lru",
                     double hot_decay = 0.7, int64_t hot_max_swaps = 4,
                     const std::string& hot_threshold_mode = "relative",
                     double hot_threshold = 1.5, bool hot_evict_selected = true,
                     bool token_staging = false)
      : protected_sink_pages_(protected_sink_pages),
        token_staging_(token_staging) {
    if (protected_sink_pages < 0) {
      throw std::invalid_argument("protected_sink_pages must be non-negative");
    }
    if (eviction_policy != "lru" && eviction_policy != "hot") {
      throw std::invalid_argument("eviction_policy must be lru or hot, got '" +
                                  eviction_policy + "'");
    }
    if (eviction_policy != "hot") {
      return;
    }
    if (!(hot_decay > 0.0 && hot_decay < 1.0)) {
      throw std::invalid_argument("hot_decay must be in (0, 1)");
    }
    if (hot_max_swaps < 0) {
      throw std::invalid_argument("hot_max_swaps must be non-negative");
    }
    HotThresholdMode mode;
    if (hot_threshold_mode == "none") {
      mode = HotThresholdMode::kNone;
    } else if (hot_threshold_mode == "relative") {
      mode = HotThresholdMode::kRelative;
      if (!(hot_threshold >= 1.0)) {
        throw std::invalid_argument("relative hot_threshold must be >= 1");
      }
    } else if (hot_threshold_mode == "absolute") {
      mode = HotThresholdMode::kAbsolute;
      if (!(hot_threshold > 0.0)) {
        throw std::invalid_argument("absolute hot_threshold must be positive");
      }
    } else {
      throw std::invalid_argument(
          "hot_threshold_mode must be none, relative or absolute, got '" +
          hot_threshold_mode + "'");
    }
    hot_ = true;
    hot_policy_ = HotPolicy{hot_decay, hot_max_swaps, mode, hot_threshold,
                            hot_evict_selected};
    // Repeated multiplication, exactly as HotPolicy.decay_table() does, so
    // both planners see bit-identical scores.
    decay_table_.assign(kHotDecayTableSize, 1.0);
    for (int64_t age = 1; age < kHotDecayTableSize; ++age) {
      decay_table_[age] = decay_table_[age - 1] * hot_decay;
    }
  }

  bool wants_token_counts() const { return hot_; }
  bool token_staging() const { return token_staging_; }

  void sync_row(const std::string& request_id, int64_t request_generation,
                const std::string& layer_name, int64_t group_idx,
                const std::vector<int64_t>& block_row, int64_t prompt_len,
                int64_t tokens_per_page, int64_t access_step) {
    std::lock_guard<std::mutex> lock(mutex_);
    sync_row_locked(request_id, request_generation, layer_name, group_idx,
                    block_row, prompt_len, tokens_per_page, access_step);
  }

 private:
  void sync_row_locked(const std::string& request_id,
                       int64_t request_generation,
                       const std::string& layer_name, int64_t group_idx,
                       const std::vector<int64_t>& block_row,
                       int64_t prompt_len, int64_t tokens_per_page,
                       int64_t access_step) {
    if (tokens_per_page <= 0) {
      throw std::invalid_argument("tokens_per_page must be positive");
    }
    NsState& state =
        states_[NsKey{request_id, request_generation, layer_name, group_idx}];
    sync_row_state(state, block_row, prompt_len, tokens_per_page, access_step);
  }

  // State-taking core. The namespace lookup is hoisted to the caller so a
  // batched admission resolves each request's state once instead of re-hashing
  // its (request_id, generation, layer_name, group) key in sync_row, touch and
  // plan separately — each hash walks two strings.
  void sync_row_state(NsState& state, const std::vector<int64_t>& block_row,
                      int64_t prompt_len, int64_t tokens_per_page,
                      int64_t access_step) {
    const int64_t row_len = static_cast<int64_t>(block_row.size());
    const int64_t prompt_pages = std::min<int64_t>(
        row_len, (std::max<int64_t>(0, prompt_len) + tokens_per_page - 1) /
                     tokens_per_page);
    // Fast-path accounting. sync_row costs ~82us per layer at bs=32, and the
    // whole point of the snapshot is to skip the row walk below; if the
    // snapshot rarely matches, that cost is a missing fast path rather than
    // inherent work. The counters separate the three reasons a call can miss,
    // because they call for different fixes: no snapshot at all (first sync of
    // a namespace), a row that genuinely changed, or a geometry change.
    if (admission_trace_enabled()) {
      static thread_local int64_t hits = 0, no_snap = 0, row_diff = 0,
                                  geom_diff = 0;
      // When the row differs, characterise HOW: a length change means the row
      // grew (decode appended a block), whereas an equal-length mismatch means
      // entries were rewritten. The first differing index localises it -- a
      // mismatch at the tail is growth, one in the middle is a patch the
      // snapshot mirror failed to track.
      static thread_local int64_t len_grew = 0, entries_diff = 0;
      static thread_local int64_t first_diff_sum = 0, diff_count_sum = 0;
      const bool geom_same = state.synced_prompt_len == prompt_len &&
                             state.synced_tokens_per_page == tokens_per_page;
      if (!state.has_snapshot) {
        ++no_snap;
      } else if (state.row_snapshot != block_row) {
        ++row_diff;
        if (state.row_snapshot.size() != block_row.size()) {
          ++len_grew;
        } else {
          ++entries_diff;
          const int64_t n = static_cast<int64_t>(block_row.size());
          int64_t first = -1, differing = 0;
          for (int64_t i = 0; i < n; ++i) {
            if (state.row_snapshot[i] != block_row[i]) {
              if (first < 0) first = i;
              ++differing;
            }
          }
          first_diff_sum += first;
          diff_count_sum += differing;
        }
      } else if (!geom_same) {
        ++geom_diff;
      } else {
        ++hits;
      }
      const int64_t calls = hits + no_snap + row_diff + geom_diff;
      if (calls % kTraceEvery == 0) {
        std::fprintf(
            stderr,
            "ukv-admission sync_row fast path: n=%lld hit=%.1f%% "
            "| no_snapshot=%lld row_changed=%lld geometry=%lld "
            "| grew=%lld rewritten=%lld avg_first_diff=%.0f "
            "avg_ndiff=%.1f row_len=%lld\n",
            static_cast<long long>(calls),
            100.0 * static_cast<double>(hits) / static_cast<double>(calls),
            static_cast<long long>(no_snap), static_cast<long long>(row_diff),
            static_cast<long long>(geom_diff), static_cast<long long>(len_grew),
            static_cast<long long>(entries_diff),
            entries_diff ? static_cast<double>(first_diff_sum) /
                               static_cast<double>(entries_diff)
                         : -1.0,
            entries_diff ? static_cast<double>(diff_count_sum) /
                               static_cast<double>(entries_diff)
                         : 0.0,
            static_cast<long long>(row_len));
        hits = no_snap = row_diff = geom_diff = 0;
        len_grew = entries_diff = first_diff_sum = diff_count_sum = 0;
      }
    }
    if (state.has_snapshot && state.row_snapshot == block_row &&
        state.synced_prompt_len == prompt_len &&
        state.synced_tokens_per_page == tokens_per_page) {
      // The row is a pure input to the resident mapping; an identical
      // snapshot means the mapping is already up to date.
      return;
    }

    state.prompt_logical_pages = prompt_pages;
    state.logical_page_count = row_len;
    state.protected_sink_count = std::min(protected_sink_pages_, prompt_pages);
    state.protected_tail_page = prompt_pages > 0 ? prompt_pages - 1 : -1;

    // Drop residency for pages the row no longer backs. Bounded by the
    // storage extent, not by the row: pages beyond row_len must go too.
    const int64_t resident_extent = state.pages.capacity_pages();
    for (int64_t page = 0; page < resident_extent; ++page) {
      if (!state.pages.contains(page)) {
        continue;
      }
      if (page >= row_len || block_row[page] < 0) {
        state.pages.erase(page);
      }
    }
    state.pages.reserve_pages(row_len);
    for (int64_t page = 0; page < row_len; ++page) {
      const int64_t block = block_row[page];
      if (block < 0) {
        continue;
      }
      PageEntry* entry = state.pages.find(page);
      if (entry == nullptr) {
        state.pages.set(page, PageEntry{block, access_step, 0});
      } else {
        // A changed block keeps the page's recency/frequency, matching the
        // reference's setdefault behavior.
        entry->block_id = block;
      }
    }
    state.row_snapshot = block_row;
    state.has_snapshot = true;
    state.synced_prompt_len = prompt_len;
    state.synced_tokens_per_page = tokens_per_page;
    // Reached only on the rebuild path, so any prebuilt victim ordering is now
    // stale (pages may have been added or dropped, and the protected range may
    // have moved).
    ++state.pages_epoch;
  }

 public:
  void touch(const std::string& request_id, int64_t request_generation,
             const std::string& layer_name, int64_t group_idx,
             const std::vector<int64_t>& logical_page_ids,
             int64_t access_step) {
    std::lock_guard<std::mutex> lock(mutex_);
    touch_locked(request_id, request_generation, layer_name, group_idx,
                 logical_page_ids, access_step);
  }

 private:
  void touch_locked(const std::string& request_id, int64_t request_generation,
                    const std::string& layer_name, int64_t group_idx,
                    const std::vector<int64_t>& logical_page_ids,
                    int64_t access_step) {
    auto it = states_.find(
        NsKey{request_id, request_generation, layer_name, group_idx});
    if (it == states_.end()) {
      return;
    }
    touch_state(it->second, logical_page_ids, access_step);
  }

  static void touch_state(NsState& state,
                          const std::vector<int64_t>& logical_page_ids,
                          int64_t access_step) {
    for (const int64_t page : logical_page_ids) {
      PageEntry* entry = state.pages.find(page);
      if (entry == nullptr) {
        continue;
      }
      entry->last_access = access_step;
      entry->frequency += 1;
    }
  }

 public:
  std::pair<std::vector<RemapEntry>, std::vector<int64_t>> plan(
      const std::string& request_id, int64_t request_generation,
      const std::string& layer_name, int64_t group_idx,
      const std::vector<int64_t>& miss_page_ids,
      const std::vector<int64_t>& selected_page_ids, int64_t access_step,
      const std::vector<int64_t>& pinned_page_ids,
      const std::optional<std::vector<int64_t>>& selected_token_counts =
          std::nullopt) {
    std::lock_guard<std::mutex> lock(mutex_);
    return plan_locked(
        request_id, request_generation, layer_name, group_idx, miss_page_ids,
        selected_page_ids, access_step, pinned_page_ids,
        selected_token_counts.has_value() ? &*selected_token_counts : nullptr);
  }

 private:
  std::pair<std::vector<RemapEntry>, std::vector<int64_t>> plan_locked(
      const std::string& request_id, int64_t request_generation,
      const std::string& layer_name, int64_t group_idx,
      const std::vector<int64_t>& miss_page_ids,
      const std::vector<int64_t>& selected_page_ids, int64_t access_step,
      const std::vector<int64_t>& pinned_page_ids,
      const std::vector<int64_t>* selected_token_counts = nullptr) {
    auto it = states_.find(
        NsKey{request_id, request_generation, layer_name, group_idx});
    if (it == states_.end()) {
      return {{}, miss_page_ids};
    }
    if (hot_ && selected_token_counts != nullptr &&
        selected_token_counts->size() != selected_page_ids.size()) {
      throw std::invalid_argument(
          "selected_token_counts must match selected_page_ids length");
    }
    return plan_state(it->second, request_id, request_generation, layer_name,
                      group_idx, miss_page_ids, selected_page_ids, access_step,
                      pinned_page_ids, /*want_fallback=*/true,
                      /*tail_from_out=*/nullptr, selected_token_counts);
  }

  // State-taking core; see sync_row_state for why the lookup is hoisted. The
  // identity arguments are only stamped into the emitted remaps.
  //
  // want_fallback controls whether the unplannable pages are collected. Only
  // ~5 of the ~56 misses per request can be admitted (the pool holds no more
  // victims), so the fallback list is by far the larger output — and the
  // async worker never reads it.
  //
  // tail_from_out, when given, suppresses the tail loop and reports where it
  // would have started, so the caller can run it off the drain's critical path
  // (see DeferredPlanTail).
  //
  // admissible, when given, flags which miss pages were staged whole (one
  // entry per miss_page_ids entry): a page copy_mode 9 staged only some rows
  // of can never be installed, so it is treated like any page the pool cannot
  // take.
  std::pair<std::vector<RemapEntry>, std::vector<int64_t>> plan_state(
      NsState& state, const std::string& request_id, int64_t request_generation,
      const std::string& layer_name, int64_t group_idx,
      const std::vector<int64_t>& miss_page_ids,
      const std::vector<int64_t>& selected_page_ids, int64_t access_step,
      const std::vector<int64_t>& pinned_page_ids, bool want_fallback = true,
      size_t* tail_from_out = nullptr,
      const std::vector<int64_t>* selected_token_counts = nullptr,
      const std::vector<uint8_t>* admissible = nullptr) {
    if (hot_) {
      // The hot plan finishes its own tail: nothing is left to defer.
      if (tail_from_out != nullptr) {
        *tail_from_out = miss_page_ids.size();
      }
      return plan_hot(state, request_id, request_generation, layer_name,
                      group_idx, miss_page_ids, selected_page_ids,
                      selected_token_counts, access_step, pinned_page_ids,
                      want_fallback, admissible);
    }
    const bool ptrace = admission_trace_enabled();
    const int64_t tp0 = ptrace ? now_ns() : 0;
    int64_t ns_sets = 0, ns_build = 0, ns_sort = 0, ns_resort = 0;
    int64_t n_resorts = 0, n_pool = -1, n_skipped = 0;
    // Scratch membership sets, reused across calls. Per thread rather than per
    // WorkerLru: admit_plan runs its per-request loop on the PlanPool, and
    // PageSet's epoch trick requires a single user at a time, which
    // thread_local gives without any coordination. `selected` starts from the
    // caller's list and grows as pages are installed; the previous code built
    // one set and then deep-copied it purely to have a mutable version.
    static thread_local PageSet scratch_selected;
    static thread_local PageSet scratch_pinned;
    static thread_local PageSet scratch_installed;
    static thread_local PageSet scratch_evicted;
    PageSet& selected = scratch_selected;
    PageSet& pinned = scratch_pinned;
    PageSet& installed = scratch_installed;
    PageSet& evicted = scratch_evicted;
    selected.assign(selected_page_ids);
    pinned.assign(pinned_page_ids);
    installed.reset();
    evicted.reset();
    if (ptrace) {
      ns_sets = now_ns() - tp0;
    }

    // Victim ordering. The key is identical to the reference —
    // (last_access, frequency, page, block) — see VictimCandidate.
    //
    // Two production sites feed the same consumer: `state.victim_order`, built
    // off the critical path by prebuild_victim_orders, or an inline build into
    // thread-local scratch when no usable prebuild exists. Both hold every
    // statically eligible page and leave the selection filtering to the pop
    // loop, so the consumed sequence is identical either way.
    using Candidate = VictimCandidate;
    // Refresh a candidate's key in place after its page was touched; keys are
    // only stale for pages whose recency this call already bumped.
    const auto refresh_keys = [&state](std::vector<Candidate>::iterator first,
                                       std::vector<Candidate>::iterator last) {
      for (auto cand = first; cand != last; ++cand) {
        const PageEntry* entry = state.pages.find(cand->page);
        if (entry != nullptr) {
          cand->last_access = entry->last_access;
          cand->frequency = entry->frequency;
          cand->block_id = entry->block_id;
        }
      }
    };

    // Reused across calls for the same reason as the scratch PageSets above:
    // plan_state runs single-threaded on each PlanPool slot, and a fresh
    // vector here is one malloc per request per layer.
    static thread_local std::vector<Candidate> inline_candidates;
    // A prebuilt order is only valid while the resident set has not moved
    // under it, and only when no page is pinned: the prebuild cannot know a
    // future pinned set, and pinned pages must never be evicted.
    const bool use_prebuilt = state.victim_order_epoch == state.pages_epoch &&
                              pinned_page_ids.empty();
    std::vector<Candidate>& candidates =
        use_prebuilt ? state.victim_order : inline_candidates;
    if (!use_prebuilt) {
      inline_candidates.clear();
    }
    size_t candidate_idx = 0;
    bool candidates_built = use_prebuilt;
    bool candidates_dirty = false;
    std::vector<RemapEntry> remaps;
    // The pool yields only a handful of victims per request in practice, so a
    // small reserve covers the common case without sizing to the miss list.
    remaps.reserve(std::min<size_t>(miss_page_ids.size(), 16));
    std::vector<int64_t> fallback;
    if (want_fallback) {
      fallback.reserve(miss_page_ids.size());
    }
    // Counts the one branch that couples the miss set to the victim ORDERING:
    // a miss page that is already resident bumps its own recency and dirties
    // the candidate sort. Everything else in this loop only consumes the
    // ordering. If this is rare, a victim ordering computed before the miss set
    // is known would almost always still be valid, which is what a
    // precompute-then-consume split would need.
    int64_t n_resident_miss = 0;
    // Index-based so the loop can hand the remaining misses to the fast tail
    // below the moment the candidate pool runs dry.
    const size_t n_miss = miss_page_ids.size();
    size_t mi = 0;
    for (; mi < n_miss; ++mi) {
      const int64_t page = miss_page_ids[mi];
      if (installed.contains(page)) {
        // A duplicate of a miss already planned above.
        continue;
      }
      PageEntry* entry = state.pages.find(page);
      if (entry != nullptr && !evicted.contains(page)) {
        ++n_resident_miss;
        entry->last_access = access_step;
        entry->frequency += 1;
        // The refreshed recency feeds later victim picks.
        candidates_dirty = candidates_built;
        continue;
      }
      if (pinned.contains(page)) {
        // Non-resident page with an uncommitted transaction: it may be
        // planned neither as an incoming page nor as a victim, matching the
        // Python reference. It stays transient until the transaction
        // resolves.
        if (want_fallback) {
          fallback.push_back(page);
        }
        installed.insert(page);
        continue;
      }
      if (page < 0 || page >= state.prompt_logical_pages ||
          state.is_protected(page) ||
          (admissible != nullptr && !(*admissible)[mi])) {
        if (want_fallback) {
          fallback.push_back(page);
        }
        continue;
      }
      if (!candidates_built) {
        const int64_t tb0 = ptrace ? now_ns() : 0;
        build_victim_order(state, &pinned, candidates);
        const int64_t tb1 = ptrace ? now_ns() : 0;
        std::sort(candidates.begin(), candidates.end(), victim_less);
        candidates_built = true;
        if (ptrace) {
          ns_build = tb1 - tb0;
          ns_sort = now_ns() - tb1;
        }
      } else if (candidates_dirty) {
        const int64_t tr0 = ptrace ? now_ns() : 0;
        // Remaining candidates are still all eligible: exclusions are static
        // and consumed victims sit below candidate_idx. Their keys may be
        // stale (this call bumped some pages' recency), so refresh before
        // reordering — the comparator no longer reads the page table.
        refresh_keys(candidates.begin() + candidate_idx, candidates.end());
        std::sort(candidates.begin() + candidate_idx, candidates.end(),
                  victim_less);
        candidates_dirty = false;
        if (ptrace) {
          ns_resort += now_ns() - tr0;
          ++n_resorts;
        }
      }
      if (ptrace && n_pool < 0) {
        n_pool = static_cast<int64_t>(candidates.size());
      }
      // Pop the least-valuable page that this step is not reading. Entries that
      // are selected (or already evicted here) are skipped rather than removed,
      // so the prebuilt order survives into later requests untouched.
      int64_t victim_page = -1;
      while (candidate_idx < candidates.size()) {
        const int64_t cand = candidates[candidate_idx++].page;
        if (selected.contains(cand) || evicted.contains(cand) ||
            !state.pages.contains(cand)) {
          ++n_skipped;
          continue;
        }
        victim_page = cand;
        break;
      }
      if (victim_page < 0) {
        // Pool exhausted: nothing from here on can be admitted, so leave the
        // victim machinery behind and let the tail loop finish the list --
        // including this page, which it reclassifies from scratch.
        break;
      }
      const int64_t target_block_id =
          state.pages.at_unchecked(victim_page).block_id;
      remaps.push_back(RemapEntry{request_id, request_generation, layer_name,
                                  group_idx, victim_page, page,
                                  target_block_id});
      evicted.insert(victim_page);
      installed.insert(page);
      selected.insert(page);
    }
    // Fast tail. At bs=32 the miss list is ~56 pages but the pool offers only
    // ~5 victims, so ~50 of those iterations used to run the full branch chain
    // only to reach the same conclusion. Once the pool is dry the outcome is
    // fixed, and only two effects remain:
    //
    //   * a miss page that is already resident still bumps its own recency;
    //   * with want_fallback, every other page joins the fallback list, in the
    //     miss-list order -- all three of the original branches (pinned,
    //     protected/out-of-range, exhausted) pushed it, so the branch it would
    //     have taken does not change the result. Only `pinned` additionally
    //     marked the page installed.
    //
    // No resort is needed: it would run over the empty range above
    // candidate_idx. `evicted` is kept in the resident test rather than assumed
    // empty because plan() is also callable with caller-supplied page lists.
    //
    // With tail_from_out the loop is skipped entirely and its start index is
    // handed back; `resident_miss` in the trace then counts only the pages
    // before the break (zero in steady-state decode either way).
    if (tail_from_out != nullptr) {
      *tail_from_out = mi;
    } else {
      run_plan_tail(state, miss_page_ids, mi, access_step, pinned, installed,
                    evicted, want_fallback, fallback, n_resident_miss);
    }
    if (ptrace) {
      // thread_local: plan_state runs on every PlanPool slot, so a shared
      // window would be a data race on the sample vectors.
      static thread_local PhaseStats s_sets, s_build, s_sort, s_resort, s_nres,
          s_ncand, s_total, s_nmiss, s_nresident, s_nsel, s_npages, s_nskip;
      // candidates == |resident| - |resident n selected| - protected, so
      // candidates alone cannot say whether the pool is saturated by the
      // selection (a capacity shortfall) or merely churning. These two make
      // that comparison direct: with a shortfall, |resident| tracks
      // |selected| - miss.
      s_nsel.add(static_cast<int64_t>(selected_page_ids.size()));
      s_npages.add(state.pages.size());
      s_sets.add(ns_sets);
      s_build.add(ns_build);
      s_sort.add(ns_sort);
      s_resort.add(ns_resort);
      s_nres.add(n_resorts);
      s_ncand.add(n_pool < 0 ? 0 : n_pool);
      s_nskip.add(n_skipped);
      s_total.add(now_ns() - tp0);
      s_nmiss.add(static_cast<int64_t>(miss_page_ids.size()));
      s_nresident.add(n_resident_miss);
      if (s_sets.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission plan_locked: n=%lld total=%.3fms | "
                     "sets=%.3f build=%.3f sort=%.3f resort=%.3f | "
                     "resorts=%.1f pool=%.0f skipped=%.0f | miss=%.0f "
                     "resident_miss=%.0f | selected=%.0f resident=%.0f\n",
                     static_cast<long long>(s_sets.count), s_total.p50_ms(),
                     s_sets.p50_ms(), s_build.p50_ms(), s_sort.p50_ms(),
                     s_resort.p50_ms(), s_nres.p50_ms() * 1e6,
                     s_ncand.p50_ms() * 1e6, s_nskip.p50_ms() * 1e6,
                     s_nmiss.p50_ms() * 1e6, s_nresident.p50_ms() * 1e6,
                     s_nsel.p50_ms() * 1e6, s_npages.p50_ms() * 1e6);
        for (PhaseStats* s :
             {&s_sets, &s_build, &s_sort, &s_resort, &s_nres, &s_ncand,
              &s_total, &s_nmiss, &s_nresident, &s_nsel, &s_npages, &s_nskip}) {
          s->reset_window();
        }
      }
    }
    return {std::move(remaps), std::move(fallback)};
  }

  double heat_of(const NsState& state, int64_t page) const {
    if (page < 0 || page >= static_cast<int64_t>(state.heat_clock.size())) {
      return 0.0;
    }
    const int64_t scored_at = state.heat_clock[page];
    if (scored_at == 0) {
      return 0.0;
    }
    const int64_t age = state.clock - scored_at;
    if (age >= kHotDecayTableSize) {
      return 0.0;
    }
    return state.heat[page] * decay_table_[age];
  }

  // Folds this step's per-page token counts into the heat scores, once per
  // distinct access step. Absent counts mean one token per selected page.
  void update_heat(NsState& state, const std::vector<int64_t>& selected,
                   const std::vector<int64_t>* counts,
                   int64_t access_step) const {
    if (state.heat_started && state.heat_last_step == access_step) {
      return;
    }
    state.heat_started = true;
    state.heat_last_step = access_step;
    ++state.clock;
    const int64_t prompt_pages = state.prompt_logical_pages;
    if (static_cast<int64_t>(state.heat.size()) < prompt_pages) {
      state.heat.resize(static_cast<size_t>(prompt_pages), 0.0);
      state.heat_clock.resize(static_cast<size_t>(prompt_pages), 0);
    }
    for (size_t i = 0; i < selected.size(); ++i) {
      const int64_t page = selected[i];
      const int64_t count = counts != nullptr ? (*counts)[i] : 1;
      if (page < 0 || page >= prompt_pages || count <= 0) {
        continue;
      }
      const double decayed = heat_of(state, page);
      state.heat[page] = decayed + static_cast<double>(count);
      state.heat_clock[page] = state.clock;
    }
  }

  // Swaps the hottest staged misses against the coldest resident pages; same
  // rule as WorkerKVLRU._plan_hot. Incoming candidates are this step's
  // non-resident misses (only their bytes are staged). Pairing walks both
  // orders and stops at the first rejected pair: incoming scores only fall
  // and victim scores only rise, so no later pair can pass.
  std::pair<std::vector<RemapEntry>, std::vector<int64_t>> plan_hot(
      NsState& state, const std::string& request_id, int64_t request_generation,
      const std::string& layer_name, int64_t group_idx,
      const std::vector<int64_t>& miss_page_ids,
      const std::vector<int64_t>& selected_page_ids,
      const std::vector<int64_t>* selected_token_counts, int64_t access_step,
      const std::vector<int64_t>& pinned_page_ids, bool want_fallback,
      const std::vector<uint8_t>* admissible = nullptr) {
    const bool ptrace = admission_trace_enabled();
    update_heat(state, selected_page_ids, selected_token_counts, access_step);
    static thread_local PageSet scratch_selected;
    static thread_local PageSet scratch_pinned;
    static thread_local PageSet scratch_installed;
    static thread_local PageSet scratch_evicted;
    static thread_local PageSet scratch_seen;
    PageSet& selected = scratch_selected;
    PageSet& pinned = scratch_pinned;
    PageSet& installed = scratch_installed;
    PageSet& evicted = scratch_evicted;
    PageSet& seen = scratch_seen;
    selected.assign(selected_page_ids);
    pinned.assign(pinned_page_ids);
    installed.reset();
    evicted.reset();
    seen.reset();

    struct HotCandidate {
      double heat;
      int64_t scored_at;
      int64_t page;
    };
    static thread_local std::vector<HotCandidate> incoming;
    static thread_local std::vector<HotCandidate> victims;
    incoming.clear();
    victims.clear();
    const int64_t prompt_pages = state.prompt_logical_pages;
    int64_t n_pinned_in = 0, n_pinned_out = 0;
    for (size_t mi = 0; mi < miss_page_ids.size(); ++mi) {
      const int64_t page = miss_page_ids[mi];
      if (seen.contains(page)) {
        continue;
      }
      seen.insert(page);
      if (state.pages.contains(page) || page < 0 || page >= prompt_pages ||
          state.is_protected(page) ||
          (admissible != nullptr && !(*admissible)[mi])) {
        continue;
      }
      if (pinned.contains(page)) {
        ++n_pinned_in;
        continue;
      }
      incoming.push_back(HotCandidate{heat_of(state, page), 0, page});
    }
    const bool evict_selected = hot_policy_.evict_selected;
    state.pages.for_each([&](int64_t page, const PageEntry&) {
      if (page >= prompt_pages || state.is_protected(page)) {
        return;
      }
      if (pinned.contains(page)) {
        ++n_pinned_out;
        return;
      }
      if (!evict_selected && selected.contains(page)) {
        return;
      }
      const int64_t scored_at =
          page < static_cast<int64_t>(state.heat_clock.size())
              ? state.heat_clock[page]
              : 0;
      victims.push_back(HotCandidate{heat_of(state, page), scored_at, page});
    });

    size_t limit = std::min(incoming.size(), victims.size());
    if (hot_policy_.max_swaps > 0) {
      limit = std::min(limit, static_cast<size_t>(hot_policy_.max_swaps));
    }
    const auto hotter = [](const HotCandidate& a, const HotCandidate& b) {
      return a.heat != b.heat ? a.heat > b.heat : a.page < b.page;
    };
    const auto colder = [](const HotCandidate& a, const HotCandidate& b) {
      return std::tie(a.heat, a.scored_at, a.page) <
             std::tie(b.heat, b.scored_at, b.page);
    };
    std::partial_sort(incoming.begin(), incoming.begin() + limit,
                      incoming.end(), hotter);
    std::partial_sort(victims.begin(), victims.begin() + limit, victims.end(),
                      colder);

    std::vector<RemapEntry> remaps;
    remaps.reserve(limit);
    int64_t n_selected_victims = 0;
    bool threshold_reject = false;
    for (size_t i = 0; i < limit; ++i) {
      const HotCandidate& in = incoming[i];
      const HotCandidate& out = victims[i];
      if (!(in.heat > out.heat)) {
        break;
      }
      if (hot_policy_.threshold_mode == HotThresholdMode::kRelative &&
          in.heat < hot_policy_.threshold * out.heat) {
        threshold_reject = true;
        break;
      }
      if (hot_policy_.threshold_mode == HotThresholdMode::kAbsolute &&
          in.heat < hot_policy_.threshold) {
        threshold_reject = true;
        break;
      }
      RemapEntry remap{request_id,
                       request_generation,
                       layer_name,
                       group_idx,
                       out.page,
                       in.page,
                       state.pages.at_unchecked(out.page).block_id};
      remap.victim_selected = selected.contains(out.page);
      n_selected_victims += remap.victim_selected ? 1 : 0;
      remaps.push_back(std::move(remap));
      installed.insert(in.page);
      evicted.insert(out.page);
    }

    std::vector<int64_t> fallback;
    if (want_fallback) {
      fallback.reserve(miss_page_ids.size());
    }
    int64_t n_resident_miss = 0;
    run_plan_tail(state, miss_page_ids, 0, access_step, pinned, installed,
                  evicted, want_fallback, fallback, n_resident_miss);

    if (ptrace) {
      static thread_local PhaseStats s_swaps, s_sel_victims, s_incoming,
          s_victims, s_pin_in, s_pin_out;
      static thread_local int64_t threshold_rejects = 0, cap_hits = 0;
      s_swaps.add(static_cast<int64_t>(remaps.size()));
      s_sel_victims.add(n_selected_victims);
      s_incoming.add(static_cast<int64_t>(incoming.size()));
      s_victims.add(static_cast<int64_t>(victims.size()));
      s_pin_in.add(n_pinned_in);
      s_pin_out.add(n_pinned_out);
      threshold_rejects += threshold_reject ? 1 : 0;
      cap_hits += (hot_policy_.max_swaps > 0 &&
                   remaps.size() == static_cast<size_t>(hot_policy_.max_swaps))
                      ? 1
                      : 0;
      if (s_swaps.count % kTraceEvery == 0) {
        // PhaseStats stores raw integers; p50_ms()*1e6 reads them back.
        std::fprintf(stderr,
                     "ukv-admission plan_hot: n=%lld swaps_p50=%.0f "
                     "swaps_p99=%.0f selected_victims_p50=%.0f "
                     "incoming_p50=%.0f victims_p50=%.0f pinned_in_p50=%.0f "
                     "pinned_out_p50=%.0f threshold_rejects=%lld "
                     "cap_hits=%lld\n",
                     static_cast<long long>(s_swaps.count),
                     s_swaps.p50_ms() * 1e6, s_swaps.p99_ms() * 1e6,
                     s_sel_victims.p50_ms() * 1e6, s_incoming.p50_ms() * 1e6,
                     s_victims.p50_ms() * 1e6, s_pin_in.p50_ms() * 1e6,
                     s_pin_out.p50_ms() * 1e6,
                     static_cast<long long>(threshold_rejects),
                     static_cast<long long>(cap_hits));
        for (PhaseStats* s : {&s_swaps, &s_sel_victims, &s_incoming, &s_victims,
                              &s_pin_in, &s_pin_out}) {
          s->reset_window();
        }
        threshold_rejects = cap_hits = 0;
      }
    }
    return {std::move(remaps), std::move(fallback)};
  }

  // Every page the static criteria admit as a victim: resident, inside the
  // prompt, not protected, not pinned. Decode-growth pages (>=
  // prompt_logical_pages) exist only on the decode side and can never be
  // written back, so they are never eligible. Matches the Python reference.
  //
  // The step's selection is deliberately NOT applied here: the prebuild does
  // not know it, and the consumer skips selected entries as it pops, which
  // yields the same sequence.
  static void build_victim_order(const NsState& state, const PageSet* pinned,
                                 std::vector<VictimCandidate>& out) {
    out.clear();
    out.reserve(static_cast<size_t>(state.pages.size()));
    state.pages.for_each([&](int64_t page, const PageEntry& e) {
      if (page < state.prompt_logical_pages && !state.is_protected(page) &&
          (pinned == nullptr || !pinned->contains(page))) {
        out.push_back(
            VictimCandidate{e.last_access, e.frequency, page, e.block_id});
      }
    });
  }

 public:
  // Rebuilds each request's victim ordering so the next step's plan can pop
  // from it instead of scanning the page table on the critical path. Called by
  // the admission worker after commit_batch -- i.e. after the drain has been
  // released and after the last mutation of `pages` for this layer -- so the
  // recorded epoch stays valid until the next step's sync_row.
  void prebuild_victim_orders(const std::vector<DeferredPlanTail>& items) {
    // The hot plan orders victims by heat, which this step's counts change.
    if (items.empty() || hot_) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    TraceLockOwner owner(mutex_owner_, mutex_owner_tid_,
                         "prebuild_victim_orders");
    for (const DeferredPlanTail& item : items) {
      if (item.state == nullptr) {
        continue;
      }
      NsState& state = *item.state;
      build_victim_order(state, nullptr, state.victim_order);
      std::sort(state.victim_order.begin(), state.victim_order.end(),
                victim_less);
      state.victim_order_epoch = state.pages_epoch;
    }
  }

 private:
  // Shared by the inline and the deferred path so the two cannot drift.
  static void run_plan_tail(NsState& state,
                            const std::vector<int64_t>& miss_page_ids,
                            size_t from, int64_t access_step,
                            const PageSet& pinned, PageSet& installed,
                            const PageSet& evicted, bool want_fallback,
                            std::vector<int64_t>& fallback,
                            int64_t& n_resident_miss) {
    const size_t n_miss = miss_page_ids.size();
    for (size_t mi = from; mi < n_miss; ++mi) {
      const int64_t page = miss_page_ids[mi];
      if (installed.contains(page)) {
        continue;
      }
      PageEntry* entry = state.pages.find(page);
      if (entry != nullptr && !evicted.contains(page)) {
        ++n_resident_miss;
        entry->last_access = access_step;
        entry->frequency += 1;
        continue;
      }
      if (want_fallback) {
        fallback.push_back(page);
        if (pinned.contains(page)) {
          installed.insert(page);
        }
      }
    }
  }

 public:
  // Runs the postponed touch + plan tail for one layer's batch. The admission
  // worker calls this after copies_done is recorded, so the work sits outside
  // the window the main thread's drain waits on.
  //
  // Order matters: touch before tail for each request, matching the inline
  // sequence. A resident miss page is also in `selected`, so both orderings
  // bump it twice (frequency += 2).
  void finish_deferred_plan(const std::vector<DeferredPlanTail>& items) {
    if (items.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    TraceLockOwner owner(mutex_owner_, mutex_owner_tid_,
                         "finish_deferred_plan");
    // The deferred tail never emits fallback (the worker path does not ask for
    // it) and the pages it reaches produced no remaps, so pinned / installed /
    // evicted membership is empty by construction. Empty scratch sets satisfy
    // run_plan_tail's signature without re-deriving them.
    static thread_local PageSet no_pinned;
    static thread_local PageSet no_installed;
    static thread_local PageSet no_evicted;
    no_pinned.reset();
    no_installed.reset();
    no_evicted.reset();
    std::vector<int64_t> unused_fallback;
    int64_t unused_resident = 0;
    for (const DeferredPlanTail& item : items) {
      if (item.state == nullptr) {
        continue;
      }
      if (item.selected != nullptr) {
        touch_state(*item.state, *item.selected, item.access_step);
      }
      if (item.miss != nullptr) {
        run_plan_tail(*item.state, *item.miss, item.tail_from, item.access_step,
                      no_pinned, no_installed, no_evicted,
                      /*want_fallback=*/false, unused_fallback,
                      unused_resident);
      }
    }
  }

 private:
 public:
  void commit(const std::vector<RemapEntry>& remaps, int64_t access_step) {
    std::lock_guard<std::mutex> lock(mutex_);
    commit_locked(remaps, access_step);
  }

  // Batched variant: one crossing for the whole layer, per-remap steps.
  void commit_batch(const std::vector<RemapEntry>& remaps,
                    const std::vector<int64_t>& access_steps) {
    if (remaps.size() != access_steps.size()) {
      throw std::invalid_argument(
          "remaps and access_steps must have equal lengths");
    }
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    const char* holder =
        trace ? mutex_owner_.load(std::memory_order_acquire) : nullptr;
    const int64_t holder_tid =
        trace ? mutex_owner_tid_.load(std::memory_order_relaxed) : 0;
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t t_locked = trace ? now_ns() : 0;
    TraceLockOwner owner(mutex_owner_, mutex_owner_tid_, "commit_batch");
    for (size_t i = 0; i < remaps.size(); ++i) {
      commit_locked({remaps[i]}, access_steps[i]);
    }
    if (trace) {
      const int64_t t_end = now_ns();
      static thread_local PhaseStats s_wait, s_hold;
      s_wait.add(t_locked - t_enter);
      s_hold.add(t_end - t_locked);
      char thread_name[16] = {};
      pthread_getname_np(pthread_self(), thread_name, sizeof(thread_name));
      if (t_locked - t_enter >= 1000000) {
        std::fprintf(stderr,
                     "ukv-admission lru_commit slow: dev_thread=%s tid=%lld "
                     "wait=%.3fms hold=%.3fms holder=%s holder_tid=%lld "
                     "remaps=%zu ns=%lld\n",
                     thread_name, static_cast<long long>(syscall(SYS_gettid)),
                     (t_locked - t_enter) / 1e6, (t_end - t_locked) / 1e6,
                     holder ? holder : "unmarked",
                     static_cast<long long>(holder_tid), remaps.size(),
                     static_cast<long long>(t_enter));
      }
      if (s_wait.count % kTraceEvery == 0) {
        std::fprintf(
            stderr,
            "ukv-admission lru_commit: thread=%s n=%lld p99_wait=%.3fms "
            "p99_hold=%.3fms max_wait=%.3fms max_hold=%.3fms\n",
            thread_name, static_cast<long long>(s_wait.count), s_wait.p99_ms(),
            s_hold.p99_ms(), s_wait.max_ms(), s_hold.max_ms());
        s_wait.reset_window();
        s_hold.reset_window();
      }
    }
  }

  // One-layer batched admission: sync_row + touch + plan for every request
  // in a single crossing. Namespaces are independent per request, so the
  // batched result is identical to the sequential loop. Each remap also
  // carries its compact slot: the staged page list is by contract the
  // CSR-dense concatenation of each request's sorted distinct miss pages, so
  // the slot is a prefix sum plus a binary search, computed here where the
  // miss lists already live.
  // Python-facing signature: no deferral, so the pybind arg list stays in
  // step with the bound overload.
  std::vector<AdmitPlanResult> admit_plan(
      const std::string& layer_name, int64_t group_idx,
      const std::vector<std::optional<std::string>>& request_ids,
      const std::optional<std::vector<int64_t>>& request_generations,
      const std::optional<std::vector<int64_t>>& prompt_lens,
      const std::vector<int64_t>& access_steps,
      const std::vector<std::vector<int64_t>>& block_rows,
      const std::vector<std::vector<int64_t>>& selected_by_req,
      const std::vector<std::vector<int64_t>>& miss_by_req,
      int64_t tokens_per_page, bool want_fallback = true,
      const std::optional<std::vector<std::vector<int64_t>>>& pinned_by_req =
          std::nullopt,
      const std::optional<std::vector<std::vector<int64_t>>>&
          selected_counts_by_req = std::nullopt,
      const std::optional<std::vector<std::vector<uint8_t>>>&
          admissible_by_req = std::nullopt) {
    return admit_plan_with_deferred(
        layer_name, group_idx, request_ids, request_generations, prompt_lens,
        access_steps, block_rows, selected_by_req, miss_by_req, tokens_per_page,
        want_fallback, nullptr, pinned_by_req, selected_counts_by_req,
        admissible_by_req);
  }

  std::vector<AdmitPlanResult> admit_plan_with_deferred(
      const std::string& layer_name, int64_t group_idx,
      const std::vector<std::optional<std::string>>& request_ids,
      const std::optional<std::vector<int64_t>>& request_generations,
      const std::optional<std::vector<int64_t>>& prompt_lens,
      const std::vector<int64_t>& access_steps,
      const std::vector<std::vector<int64_t>>& block_rows,
      const std::vector<std::vector<int64_t>>& selected_by_req,
      const std::vector<std::vector<int64_t>>& miss_by_req,
      int64_t tokens_per_page, bool want_fallback = true,
      std::vector<DeferredPlanTail>* deferred = nullptr,
      const std::optional<std::vector<std::vector<int64_t>>>& pinned_by_req =
          std::nullopt,
      const std::optional<std::vector<std::vector<int64_t>>>&
          selected_counts_by_req = std::nullopt,
      const std::optional<std::vector<std::vector<uint8_t>>>&
          admissible_by_req = std::nullopt) {
    const size_t n = request_ids.size();
    TORCH_CHECK(access_steps.size() == n && block_rows.size() == n &&
                    selected_by_req.size() == n && miss_by_req.size() == n,
                "per-request inputs must match request_ids length");
    TORCH_CHECK(
        !request_generations.has_value() || request_generations->size() == n,
        "request_generations must match request_ids length");
    TORCH_CHECK(!prompt_lens.has_value() || prompt_lens->size() == n,
                "prompt_lens must match request_ids length");
    TORCH_CHECK(!pinned_by_req.has_value() || pinned_by_req->size() == n,
                "pinned_by_req must match request_ids length");
    if (selected_counts_by_req.has_value()) {
      TORCH_CHECK(selected_counts_by_req->size() == n,
                  "selected_counts_by_req must match request_ids length");
      for (size_t i = 0; i < n; ++i) {
        TORCH_CHECK(
            (*selected_counts_by_req)[i].size() == selected_by_req[i].size(),
            "selected_counts_by_req must match selected_by_req");
      }
    }
    const auto counts_of = [&](size_t i) -> const std::vector<int64_t>* {
      return selected_counts_by_req.has_value() ? &(*selected_counts_by_req)[i]
                                                : nullptr;
    };
    if (admissible_by_req.has_value()) {
      TORCH_CHECK(admissible_by_req->size() == n,
                  "admissible_by_req must match request_ids length");
      for (size_t i = 0; i < n; ++i) {
        TORCH_CHECK((*admissible_by_req)[i].size() == miss_by_req[i].size(),
                    "admissible_by_req must match miss_by_req");
      }
    }
    const auto admissible_of = [&](size_t i) -> const std::vector<uint8_t>* {
      return admissible_by_req.has_value() ? &(*admissible_by_req)[i] : nullptr;
    };
    const std::vector<int64_t> no_pins;
    TORCH_CHECK(!token_staging_ || admissible_by_req.has_value(),
                "token-addressed staging needs the whole-page flags");

    // CSR-dense bases span every ordinal, including id-less slots. With
    // token-addressed staging only the whole pages own a slot, in plan order,
    // so a page's slot is the whole pages before it.
    std::vector<int64_t> slot_bases(n, 0);
    int64_t running = 0;
    for (size_t i = 0; i < n; ++i) {
      slot_bases[i] = running;
      running += token_staging_
                     ? std::count_if((*admissible_by_req)[i].begin(),
                                     (*admissible_by_req)[i].end(),
                                     [](uint8_t flag) { return flag != 0; })
                     : static_cast<int64_t>(miss_by_req[i].size());
    }

    std::vector<AdmitPlanResult> results(n);
    if (deferred != nullptr) {
      deferred->assign(n, DeferredPlanTail{});
    }
    const bool trace = admission_trace_enabled();
    int64_t ns_lock = 0, ns_sync = 0, ns_touch = 0, ns_plan = 0;
    const int64_t t_lock0 = trace ? now_ns() : 0;
    if (tokens_per_page <= 0) {
      throw std::invalid_argument("tokens_per_page must be positive");
    }
    // mutex_ stays held across the parallel region below. The pool threads
    // never take it, so there is no deadlock, and every other entry point
    // (the synchronous driver, the pending-remap on_commit callback) remains
    // excluded exactly as it was when this loop ran inline.
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t t_locked = trace ? now_ns() : 0;
    if (trace) {
      ns_lock = t_locked - t_lock0;
    }
    TraceLockOwner owner(mutex_owner_, mutex_owner_tid_, "admit_plan");
    // Serial pre-pass: resolve (and insert) every namespace state before the
    // parallel region, so the map itself is only ever mutated by one thread.
    // unordered_map is node-based, so these pointers survive later rehashes
    // even though none can happen here.
    std::vector<NsState*> state_of(n, nullptr);
    std::vector<int64_t> prompt_len_of(n, 0);
    for (size_t i = 0; i < n; ++i) {
      if (!request_ids[i].has_value()) {
        continue;
      }
      const int64_t generation =
          request_generations.has_value() ? (*request_generations)[i] : 0;
      state_of[i] =
          &states_[NsKey{*request_ids[i], generation, layer_name, group_idx}];
      prompt_len_of[i] =
          prompt_lens.has_value()
              ? (*prompt_lens)[i]
              : static_cast<int64_t>(block_rows[i].size()) * tokens_per_page;
    }

    PlanPool& pool = PlanPool::instance();
    // Trace timers accumulate per slot and reduce below: a shared counter
    // would be a data race. Padded to a cache line — three int64 per slot
    // would otherwise pack several slots into one line and turn every timer
    // update into cross-core ping-pong, which measured as a 2.5x inflation of
    // the loop's total CPU time and made the parallel arm look like a loss.
    struct alignas(64) SlotTimers {
      int64_t sync_ns = 0;
      int64_t touch_ns = 0;
      int64_t plan_ns = 0;
    };
    std::vector<SlotTimers> slot_ns(static_cast<size_t>(pool.slots()));
    if (trace) {
      // Which (layer, group) pairs exist, and how many distinct groups. Layers
      // that share a group share ONE block table, so a layer would then see the
      // row rewritten by its group-siblings between its own syncs -- which is
      // the leading explanation for the 97% snapshot-miss rate (the diff is 3x
      // what one layer's own remaps account for). Printed once per layer.
      static std::mutex seen_mutex;
      static std::set<std::pair<std::string, int64_t>> seen;
      static std::set<int64_t> groups;
      std::lock_guard<std::mutex> lock(seen_mutex);
      if (seen.emplace(layer_name, group_idx).second) {
        groups.insert(group_idx);
        std::fprintf(stderr,
                     "ukv-admission layer/group map: layer=%s group=%lld "
                     "| distinct_layers=%zu distinct_groups=%zu\n",
                     layer_name.c_str(), static_cast<long long>(group_idx),
                     seen.size(), groups.size());
      }
    }
    pool.run(static_cast<int64_t>(n), [&](int64_t idx, int slot) {
      const size_t i = static_cast<size_t>(idx);
      NsState* const state = state_of[i];
      if (state == nullptr) {
        return;
      }
      const std::string& request_id = *request_ids[i];
      const int64_t generation =
          request_generations.has_value() ? (*request_generations)[i] : 0;
      const int64_t access_step = access_steps[i];
      const int64_t t0 = trace ? now_ns() : 0;
      sync_row_state(*state, block_rows[i], prompt_len_of[i], tokens_per_page,
                     access_step);
      const int64_t t1 = trace ? now_ns() : 0;
      // touch only bumps recency of pages in `selected`, and the victim
      // ordering excludes exactly those pages -- so deferring it past the
      // drain release cannot change the plan below.
      if (deferred == nullptr) {
        touch_state(*state, selected_by_req[i], access_step);
      }
      const int64_t t2 = trace ? now_ns() : 0;
      size_t tail_from = 0;
      auto [remaps, fallback] =
          plan_state(*state, request_id, generation, layer_name, group_idx,
                     miss_by_req[i], selected_by_req[i], access_step,
                     pinned_by_req.has_value() ? (*pinned_by_req)[i] : no_pins,
                     want_fallback, deferred != nullptr ? &tail_from : nullptr,
                     counts_of(i), admissible_of(i));
      if (deferred != nullptr) {
        (*deferred)[i] =
            DeferredPlanTail{state, &selected_by_req[i], &miss_by_req[i],
                             tail_from, access_step};
      }
      // Sensitivity control (see plan_repeat): amplify the plan phase without
      // changing the result. Off by default.
      for (int64_t rep = plan_repeat(); rep > 1; --rep) {
        plan_state(*state, request_id, generation, layer_name, group_idx,
                   miss_by_req[i], selected_by_req[i], access_step,
                   pinned_by_req.has_value() ? (*pinned_by_req)[i] : no_pins,
                   /*want_fallback=*/false, nullptr, counts_of(i),
                   admissible_of(i));
      }
      if (trace) {
        SlotTimers& acc = slot_ns[static_cast<size_t>(slot)];
        const int64_t t3 = now_ns();
        acc.sync_ns += t1 - t0;
        acc.touch_ns += t2 - t1;
        acc.plan_ns += t3 - t2;
      }
      const std::vector<int64_t>& misses = miss_by_req[i];
      for (RemapEntry& remap : remaps) {
        const auto it = std::lower_bound(misses.begin(), misses.end(),
                                         remap.logical_page_id);
        // Defensive: plan only emits pages from the miss list, and with
        // token-addressed staging only whole ones.
        remap.compact_slot = -1;
        if (it == misses.end() || *it != remap.logical_page_id) {
          continue;
        }
        const auto position = it - misses.begin();
        if (!token_staging_) {
          remap.compact_slot = slot_bases[i] + position;
          continue;
        }
        const std::vector<uint8_t>& whole = (*admissible_by_req)[i];
        if (whole[static_cast<size_t>(position)] != 0) {
          remap.compact_slot =
              slot_bases[i] +
              std::count_if(whole.begin(), whole.begin() + position,
                            [](uint8_t flag) { return flag != 0; });
        }
      }
      results[i] = AdmitPlanResult{request_id, generation, access_step,
                                   std::move(remaps), std::move(fallback)};
    });
    if (trace) {
      for (const SlotTimers& acc : slot_ns) {
        ns_sync += acc.sync_ns;
        ns_touch += acc.touch_ns;
        ns_plan += acc.plan_ns;
      }
    }
    if (trace) {
      static thread_local PhaseStats s_lock, s_sync, s_touch, s_plan;
      s_lock.add(ns_lock);
      s_sync.add(ns_sync);
      s_touch.add(ns_touch);
      s_plan.add(ns_plan);
      if (s_lock.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission plan sub: n=%lld lock=%.3fms "
                     "sync_row=%.3fms touch=%.3fms plan=%.3fms\n",
                     static_cast<long long>(s_lock.count), s_lock.p50_ms(),
                     s_sync.p50_ms(), s_touch.p50_ms(), s_plan.p50_ms());
        for (PhaseStats* s : {&s_lock, &s_sync, &s_touch, &s_plan}) {
          s->reset_window();
        }
      }
    }
    if (trace) {
      const int64_t t_done = now_ns();
      static thread_local PhaseStats s_wait, s_hold;
      static thread_local int64_t slow_holds = 0;
      s_wait.add(t_locked - t_lock0);
      s_hold.add(t_done - t_locked);
      if (t_done - t_locked >= 1000000) ++slow_holds;
      if (s_hold.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission plan_lock: tid=%lld n=%lld "
                     "wait_p50=%.3fms wait_p99=%.3fms "
                     "hold_p50=%.3fms hold_p99=%.3fms "
                     "hold_max=%.3fms hold_ge_1ms=%lld\n",
                     static_cast<long long>(syscall(SYS_gettid)),
                     static_cast<long long>(s_hold.count), s_wait.p50_ms(),
                     s_wait.p99_ms(), s_hold.p50_ms(), s_hold.p99_ms(),
                     s_hold.max_ms(), static_cast<long long>(slow_holds));
        s_wait.reset_window();
        s_hold.reset_window();
        slow_holds = 0;
      }
    }
    return results;
  }

 private:
  void commit_locked(const std::vector<RemapEntry>& remaps,
                     int64_t access_step) {
    // Reconciliation counters. sync_row sees ~80 entries differ per row per
    // step while the remap count says only ~25 should, so either commit is
    // mirroring fewer entries than it is given (state_missing / out_of_range
    // drop the mirror) or the two are counting different things. These make the
    // comparison direct: mirrored should equal 2x committed.
    const bool ctrace = admission_trace_enabled();
    static thread_local int64_t c_remaps = 0, c_state_missing = 0,
                                c_no_snapshot = 0, c_out_of_range = 0,
                                c_mirrored = 0;
    for (const RemapEntry& remap : remaps) {
      if (ctrace) ++c_remaps;
      auto it = states_.find(NsKey{remap.request_id, remap.request_generation,
                                   remap.layer_name, remap.group_idx});
      if (it == states_.end()) {
        if (ctrace) ++c_state_missing;
        continue;
      }
      NsState& state = it->second;
      state.pages.erase(remap.victim_logical_page_id);
      const PageEntry* existing = state.pages.find(remap.logical_page_id);
      const int64_t frequency =
          existing != nullptr ? existing->frequency + 1 : 1;
      state.pages.set(remap.logical_page_id,
                      PageEntry{remap.target_block_id, access_step, frequency});
      state.version += 1;
      // The resident set moved, so a prebuilt victim ordering no longer
      // describes it.
      ++state.pages_epoch;
      if (state.has_snapshot) {
        const int64_t len = static_cast<int64_t>(state.row_snapshot.size());
        // Mirror the block-table patch into the snapshot so the next
        // sync_row can still skip the full reconciliation.
        if (0 <= remap.victim_logical_page_id &&
            remap.victim_logical_page_id < len && 0 <= remap.logical_page_id &&
            remap.logical_page_id < len) {
          state.row_snapshot[remap.victim_logical_page_id] = kRemotePageBlockId;
          state.row_snapshot[remap.logical_page_id] = remap.target_block_id;
          if (ctrace) c_mirrored += 2;
        } else {
          if (ctrace) ++c_out_of_range;
          state.has_snapshot = false;
        }
      } else if (ctrace) {
        ++c_no_snapshot;
      }
    }
    if (ctrace && c_remaps >= kTraceEvery * 10) {
      std::fprintf(stderr,
                   "ukv-admission commit mirror: remaps=%lld mirrored=%lld "
                   "(expect 2x remaps) | state_missing=%lld no_snapshot=%lld "
                   "out_of_range=%lld\n",
                   static_cast<long long>(c_remaps),
                   static_cast<long long>(c_mirrored),
                   static_cast<long long>(c_state_missing),
                   static_cast<long long>(c_no_snapshot),
                   static_cast<long long>(c_out_of_range));
      c_remaps = c_state_missing = c_no_snapshot = c_out_of_range = c_mirrored =
          0;
    }
  }

 public:
  void clear_request(const std::string& request_id,
                     std::optional<int64_t> request_generation) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = states_.begin(); it != states_.end();) {
      const NsKey& key = it->first;
      if (key.request_id == request_id &&
          (!request_generation.has_value() ||
           key.generation == *request_generation)) {
        it = states_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    states_.clear();
  }

  int64_t num_states() {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int64_t>(states_.size());
  }

  // Diagnostics mirror of the Python WorkerLRUState fields, for tests and
  // integration adapters. Runs with the GIL held.
  py::object debug_state(const std::string& request_id,
                         int64_t request_generation,
                         const std::string& layer_name, int64_t group_idx) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = states_.find(
        NsKey{request_id, request_generation, layer_name, group_idx});
    if (it == states_.end()) {
      return py::none();
    }
    const NsState& state = it->second;
    py::dict logical_to_block;
    py::dict last_access_step;
    py::dict frequency;
    state.pages.for_each([&](int64_t page, const PageEntry& entry) {
      logical_to_block[py::int_(page)] = py::int_(entry.block_id);
      last_access_step[py::int_(page)] = py::int_(entry.last_access);
      frequency[py::int_(page)] = py::int_(entry.frequency);
    });
    py::dict out;
    out["logical_to_block"] = std::move(logical_to_block);
    out["last_access_step"] = std::move(last_access_step);
    out["frequency"] = std::move(frequency);
    // Materialized on demand: the state stores the range, not the set.
    std::unordered_set<int64_t> protected_pages;
    for (int64_t page = 0; page < state.protected_sink_count; ++page) {
      protected_pages.insert(page);
    }
    if (state.protected_tail_page >= 0) {
      protected_pages.insert(state.protected_tail_page);
    }
    out["protected_pages"] = py::cast(protected_pages);
    out["prompt_logical_pages"] = py::int_(state.prompt_logical_pages);
    out["logical_page_count"] = py::int_(state.logical_page_count);
    out["version"] = py::int_(state.version);
    if (state.has_snapshot) {
      out["row_snapshot"] = py::cast(state.row_snapshot);
    } else {
      out["row_snapshot"] = py::none();
    }
    out["synced_prompt_len"] = py::int_(state.synced_prompt_len);
    out["synced_tokens_per_page"] = py::int_(state.synced_tokens_per_page);
    py::dict heat;
    py::dict heat_clock;
    for (size_t page = 0; page < state.heat_clock.size(); ++page) {
      if (state.heat_clock[page] != 0) {
        heat[py::int_(page)] = py::float_(state.heat[page]);
        heat_clock[py::int_(page)] = py::int_(state.heat_clock[page]);
      }
    }
    out["heat"] = std::move(heat);
    out["heat_clock"] = std::move(heat_clock);
    out["clock"] = py::int_(state.clock);
    if (state.heat_started) {
      out["heat_last_step"] = py::int_(state.heat_last_step);
    } else {
      out["heat_last_step"] = py::none();
    }
    return std::move(out);
  }

 private:
  int64_t protected_sink_pages_;
  bool token_staging_ = false;
  bool hot_ = false;
  HotPolicy hot_policy_;
  std::vector<double> decay_table_;
  std::unordered_map<NsKey, NsState, NsKeyHash> states_;
  std::mutex mutex_;
  std::atomic<const char*> mutex_owner_{nullptr};
  std::atomic<int64_t> mutex_owner_tid_{0};
};

#ifdef USE_CUDA

static inline void ukv_nvtx_push(const char* name);
static inline void ukv_nvtx_pop();
static bool ukv_nvtx_resolve();

struct WritebackNvtxRange {
  explicit WritebackNvtxRange(const char* name) { ukv_nvtx_push(name); }
  ~WritebackNvtxRange() { ukv_nvtx_pop(); }
};

struct WritebackPatch {
  int64_t offset;
  int32_t value;
};

__global__ void ukv_writeback_patch_kernel(int32_t* table,
                                           const WritebackPatch* patches,
                                           int count) {
  // A remap batch is at most 2 * UKV_WRITEBACK_MAX_ENTRIES cells. Preserve
  // last-write-wins order even when two remaps touch the same cell; one writer
  // per cell would race.
  for (int i = 0; i < count; ++i) table[patches[i].offset] = patches[i].value;
}

// Typical batches (a few hot swaps per request) ride in the launch itself,
// sparing the executor an H2D call that contends with the model thread's
// launches for the driver. Larger ones still stage through device_patches.
constexpr int kInlineWritebackPatches = 256;
struct InlineWritebackPatches {
  WritebackPatch patches[kInlineWritebackPatches];
};
static_assert(sizeof(InlineWritebackPatches) + sizeof(int32_t*) + sizeof(int) <=
                  32764,
              "inline writeback patches exceed the kernel parameter limit");

__global__ void ukv_writeback_patch_inline_kernel(int32_t* table,
                                                  InlineWritebackPatches batch,
                                                  int count) {
  for (int i = 0; i < count; ++i) {
    table[batch.patches[i].offset] = batch.patches[i].value;
  }
}

// One launch moves every page of one layer: gather the victim into scratch,
// then scatter the staged page onto that same persistent slot. Slot lists are
// passed by value (at most UKV_WRITEBACK_MAX_ENTRIES) so the executor does
// not stage another host buffer or issue one driver call per page.
//
// Geometry matches the previous per-page memcpy: a contiguous suffix is a
// byte span, the next dimension is a pitched row, and any outer dimensions
// are enumerated. `fully_contiguous` is that span covering the whole page.
struct UkvPageCopyGeom {
  int64_t width = 0;
  int64_t rows = 1;
  int64_t src_pitch = 0;
  int64_t dst_pitch = 0;
  int64_t outer = 1;
  int64_t src_stride0 = 0;
  int64_t dst_stride0 = 0;
  int32_t nouter = 0;
  int32_t fully_contiguous = 0;
  int64_t outer_sizes[6] = {};
  int64_t outer_src_stride[6] = {};
  int64_t outer_dst_stride[6] = {};
};

struct UkvWritebackCopyArgs {
  uint8_t* scratch = nullptr;
  uint8_t* persistent = nullptr;
  const uint8_t* staging = nullptr;
  int32_t n = 0;
  int32_t scratch_slots[ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES] = {};
  int32_t target_slots[ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES] = {};
  int32_t source_slots[ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES] = {};
  UkvPageCopyGeom backup;
  UkvPageCopyGeom install;
};

// Past 4 KiB this needs the CUDA 12.1+ (sm70+, driver r530+) parameter limit.
static_assert(sizeof(UkvWritebackCopyArgs) <= 32764,
              "writeback copy arguments exceed the CUDA parameter limit");

__device__ void ukv_copy_span(uint8_t* dst, const uint8_t* src, int64_t n) {
  if (n <= 0) return;
  const uintptr_t addr =
      reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  if ((addr & 15) == 0 && (n & 15) == 0) {
    auto* d4 = reinterpret_cast<uint4*>(dst);
    const auto* s4 = reinterpret_cast<const uint4*>(src);
    const int64_t nvec = n >> 4;
    for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) d4[i] = s4[i];
    return;
  }
  if ((addr & 3) == 0 && (n & 3) == 0) {
    auto* d4 = reinterpret_cast<uint32_t*>(dst);
    const auto* s4 = reinterpret_cast<const uint32_t*>(src);
    const int64_t nvec = n >> 2;
    for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) d4[i] = s4[i];
    return;
  }
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

__device__ void ukv_row_offsets(const UkvPageCopyGeom& geom, int64_t linear,
                                int64_t& src_off, int64_t& dst_off) {
  const int64_t outer_index = linear / geom.rows;
  const int64_t row = linear - outer_index * geom.rows;
  src_off = row * geom.src_pitch;
  dst_off = row * geom.dst_pitch;
  int64_t remaining = outer_index;
  for (int d = 0; d < geom.nouter; ++d) {
    const int64_t size = geom.outer_sizes[d];
    const int64_t coord = remaining % size;
    remaining /= size;
    src_off += coord * geom.outer_src_stride[d];
    dst_off += coord * geom.outer_dst_stride[d];
  }
}

// Every thread in the block participates. The caller places the backup/install
// barrier outside this function.
__device__ void ukv_apply_page(const UkvPageCopyGeom& geom,
                               const uint8_t* src_base, uint8_t* dst_base,
                               int32_t src_slot, int32_t dst_slot) {
  const uint8_t* src =
      src_base + static_cast<int64_t>(src_slot) * geom.src_stride0;
  uint8_t* dst = dst_base + static_cast<int64_t>(dst_slot) * geom.dst_stride0;
  if (geom.fully_contiguous) {
    ukv_copy_span(dst, src, geom.width);
    return;
  }
  const int64_t nrows = geom.outer * geom.rows;
  if (geom.width >= 64) {
    for (int64_t linear = 0; linear < nrows; ++linear) {
      int64_t src_off = 0, dst_off = 0;
      ukv_row_offsets(geom, linear, src_off, dst_off);
      ukv_copy_span(dst + dst_off, src + src_off, geom.width);
    }
    return;
  }
  for (int64_t linear = threadIdx.x; linear < nrows; linear += blockDim.x) {
    int64_t src_off = 0, dst_off = 0;
    ukv_row_offsets(geom, linear, src_off, dst_off);
    uint8_t* out = dst + dst_off;
    const uint8_t* in = src + src_off;
    for (int64_t b = 0; b < geom.width; ++b) out[b] = in[b];
  }
}

__global__ void ukv_writeback_copy_pages(UkvWritebackCopyArgs args) {
  const int page = static_cast<int>(blockIdx.x);
  if (page >= args.n) return;
  ukv_apply_page(args.backup, args.persistent, args.scratch,
                 args.target_slots[page], args.scratch_slots[page]);
  // The install overwrites the victim slot the backup just read.
  __syncthreads();
  ukv_apply_page(args.install, args.staging, args.persistent,
                 args.source_slots[page], args.target_slots[page]);
}

static UkvPageCopyGeom ukv_page_copy_geom(const at::Tensor& dst,
                                          const at::Tensor& src) {
  UkvPageCopyGeom geom;
  const int64_t elem = src.element_size();
  TORCH_CHECK(elem > 0 && elem == static_cast<int64_t>(dst.element_size()),
              "writeback page element sizes differ");
  geom.src_stride0 = src.stride(0) * elem;
  geom.dst_stride0 = dst.stride(0) * elem;
  int64_t width = elem;
  int64_t dim = src.dim() - 1;
  while (dim >= 1 &&
         (src.size(dim) == 1 || (src.stride(dim) * elem == width &&
                                 dst.stride(dim) * elem == width))) {
    width *= src.size(dim);
    --dim;
  }
  geom.width = width;
  if (dim == 0) {
    geom.fully_contiguous = 1;
    geom.rows = 1;
    geom.outer = 1;
    return geom;
  }
  geom.rows = src.size(dim);
  geom.src_pitch = src.stride(dim) * elem;
  geom.dst_pitch = dst.stride(dim) * elem;
  geom.outer = 1;
  for (int64_t d = dim - 1; d >= 1; --d) {
    TORCH_CHECK(geom.nouter < 6, "writeback page rank exceeds the copy kernel");
    geom.outer_sizes[geom.nouter] = src.size(d);
    geom.outer_src_stride[geom.nouter] = src.stride(d) * elem;
    geom.outer_dst_stride[geom.nouter] = dst.stride(d) * elem;
    geom.outer *= src.size(d);
    ++geom.nouter;
  }
  return geom;
}

static void ukv_enqueue_writeback_copies(const at::Tensor& scratch,
                                         const int32_t* scratch_slots,
                                         const at::Tensor& persistent,
                                         const int32_t* target_slots,
                                         const at::Tensor& staging,
                                         const int32_t* source_slots, int32_t n,
                                         cudaStream_t stream) {
  if (n == 0) return;
  TORCH_CHECK(n > 0 && n <= ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES,
              "writeback copy batch exceeds descriptor capacity");
  UkvWritebackCopyArgs args;
  args.scratch = static_cast<uint8_t*>(scratch.data_ptr());
  args.persistent = static_cast<uint8_t*>(persistent.data_ptr());
  args.staging = static_cast<const uint8_t*>(staging.const_data_ptr());
  args.n = n;
  args.backup = ukv_page_copy_geom(scratch, persistent);
  args.install = ukv_page_copy_geom(persistent, staging);
  for (int32_t i = 0; i < n; ++i) {
    args.scratch_slots[i] = scratch_slots[i];
    args.target_slots[i] = target_slots[i];
    args.source_slots[i] = source_slots[i];
  }
  ukv_writeback_copy_pages<<<n, 256, 0, stream>>>(args);
  ukv_writeback::check_cuda(cudaGetLastError());
}

// The ledger is host-only. Its transition methods consume facts established by
// the executor; they do not record events, copy bytes, or poll the producer.
struct WritebackTicket {
  int64_t incarnation = 0;
  int64_t sequence = 0;
};

// Spin-on-own-stream edge for "this fetch landed", published by the peer-fetch
// extension and already used by the admission worker. The writeback copies take
// it so they stop inheriting the caller's stream queue.
using FetchLandedSpinFn = void (*)(int64_t control_ptr, int64_t fetch_seq,
                                   int64_t timeout_iters, int64_t stream);

int64_t ukv_completion_wait_iters() {
  static const int64_t iters = [] {
    const char* env = std::getenv("VLLM_UKV_PEER_FETCH_COMPLETION_WAIT_ITERS");
    if (env != nullptr) {
      try {
        return static_cast<int64_t>(std::stoll(env));
      } catch (const std::exception&) {
      }
    }
    return static_cast<int64_t>(200000000);
  }();
  return iters;
}

struct WritebackTaskSpec {
  std::string layer_name;
  int64_t group_idx = 0;
  int64_t required_fetch_seq = 0;
  int64_t staging_slot_base = 0;
  int64_t staging_slot_count = 0;
  bool compact_slots = true;
  std::vector<std::string> request_ids;
  std::vector<int64_t> request_generations, producer_ids, row_indices, row_lens;
  std::vector<std::vector<int64_t>> warm_pins;
  at::Tensor table_cpu, source_cache, persistent_cache;
  // Fetch-landed identity, copied into the job by submit_native. Zero means
  // the caller supplied none and the worker keeps its stream-ordering edge.
  int64_t control_ptr = 0;
  int64_t fetch_seq = 0;
  // MissRecorder step stamped at submission; -1 outside the recording window.
  int64_t record_step = -1;
};

struct WritebackPlanSpec {
  at::Tensor page_ids, remote_pages, token_to_req, is_valid;
  int64_t num_requests = 0;
  std::vector<int64_t> request_ordinals, prompt_lens, access_steps;
  int64_t tokens_per_page = 0;
  int64_t staging_partition = 0;
  // copy_mode 9: by compact staging position (CUDA uint8), 1 where the page
  // was staged whole; only such a page may be admitted. Undefined: every page
  // is whole.
  at::Tensor whole_pages;
  // The grouping already produced on the main stream (unified_kv_peer_fetch
  // publish_and_map), in ukv_group_pages_packed_on_device_c's layout with the
  // given pages cap, token counts and flag length; 0 when absent.
  int64_t fused_packed = 0;
  int64_t fused_packed_pages_cap = 0;
  int64_t fused_packed_flag_len = 0;
  bool fused_packed_counts = false;
};

struct PreparedWritebackGroup {
  WritebackTaskSpec spec;
  WritebackPlanSpec plan;
  at::Tensor table_gpu;
};

using WritebackGroupInput =
    std::tuple<std::string, int64_t, int64_t, at::Tensor, at::Tensor,
               at::Tensor, at::Tensor>;

py::list prepare_writeback_step(
    const std::vector<std::string>& request_ids,
    const std::vector<int64_t>& generations,
    const std::vector<int64_t>& producer_ids,
    const std::vector<int64_t>& ordinals,
    const std::optional<std::vector<int64_t>>& prompt_lens,
    const std::vector<int64_t>& access_steps, int64_t num_requests,
    const py::dict& requests, const py::dict& row_map,
    const py::dict& archive_registry, const py::dict& warm_pins,
    const std::vector<WritebackGroupInput>& inputs) {
  const size_t n = request_ids.size();
  TORCH_CHECK(generations.size() == n && producer_ids.size() == n &&
                  ordinals.size() == n && access_steps.size() == n &&
                  (!prompt_lens || prompt_lens->size() == n) &&
                  num_requests >= static_cast<int64_t>(n),
              "invalid step request metadata");
  std::vector<int64_t> indices;
  std::vector<py::object> block_ids;
  // Each request id keys several dicts per group; convert it once.
  std::vector<py::str> rids;
  indices.reserve(n);
  block_ids.reserve(n);
  rids.reserve(n);
  py::dict archives;
  std::set<std::string> seen;
  for (size_t i = 0; i < n; ++i) {
    const py::str& rid = rids.emplace_back(request_ids[i]);
    TORCH_CHECK(seen.insert(request_ids[i]).second && requests.contains(rid) &&
                    row_map.contains(rid),
                "native writeback request identity changed");
    py::object request = requests[rid];
    TORCH_CHECK(
        py::cast<int64_t>(request.attr("request_generation")) == generations[i],
        "native writeback request identity changed");
    indices.push_back(py::cast<int64_t>(row_map[rid]));
    block_ids.push_back(request.attr("block_ids"));
    archives[rid] = archive_registry.contains(rid)
                        ? py::object(archive_registry[rid])
                        : py::none();
  }
  // Pre-resolve warm_pins once in O(|warm_pins|) instead of constructing O(G*n)
  // Python 3-tuples and unboxing thousands of PyLongs per group under the GIL.
  const bool has_warm_pins = !warm_pins.empty();
  std::unordered_map<std::string, size_t> active_req_idx;
  std::unordered_map<uint64_t, at::Tensor> pin_tensors;
  std::unordered_map<uint64_t, std::vector<int64_t>> pin_vecs;
  if (has_warm_pins) {
    active_req_idx.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      active_req_idx.emplace(request_ids[i], i);
    }
    for (auto item : warm_pins) {
      if (!py::isinstance<py::tuple>(item.first)) continue;
      py::tuple key_tup = py::reinterpret_borrow<py::tuple>(item.first);
      if (key_tup.size() != 3) continue;
      const std::string rid_s = py::cast<std::string>(key_tup[0]);
      auto it = active_req_idx.find(rid_s);
      if (it == active_req_idx.end()) continue;
      const size_t ord_i = it->second;
      if (py::cast<int64_t>(key_tup[1]) != generations[ord_i]) continue;
      const int64_t g_idx = py::cast<int64_t>(key_tup[2]);
      if (g_idx < 0) continue;
      const uint64_t flat_key =
          (static_cast<uint64_t>(g_idx) << 32) | static_cast<uint64_t>(ord_i);
      if (THPVariable_Check(item.second.ptr())) {
        at::Tensor t = THPVariable_Unpack(item.second.ptr());
        TORCH_CHECK(t.is_cpu() && t.dim() == 1 &&
                        t.scalar_type() == at::kLong && t.is_contiguous(),
                    "warm_pins tensor must be 1D contiguous CPU int64");
        pin_tensors.emplace(flat_key, std::move(t));
      } else {
        pin_vecs.emplace(flat_key,
                         py::cast<std::vector<int64_t>>(item.second));
      }
    }
  }

  std::vector<std::shared_ptr<PreparedWritebackGroup>> groups;
  groups.reserve(inputs.size());
  {
    py::gil_scoped_release release;
    for (const auto& [layer, group, page_size, table_cpu, table_gpu, lengths,
                      cache] : inputs) {
      TORCH_CHECK(
          group >= 0 && page_size > 0 && table_cpu.is_cpu() &&
              table_cpu.dim() == 2 && table_cpu.scalar_type() == at::kInt &&
              table_gpu.sizes() == table_cpu.sizes() && lengths.is_cpu() &&
              lengths.dim() == 1 && lengths.stride(0) > 0 &&
              (lengths.scalar_type() == at::kInt ||
               lengths.scalar_type() == at::kLong),
          "invalid step block table metadata");
      auto entry = std::make_shared<PreparedWritebackGroup>();
      auto& spec = entry->spec;
      auto& plan = entry->plan;
      spec.layer_name = layer;
      spec.group_idx = group;
      spec.request_ids = request_ids;
      spec.request_generations = generations;
      spec.producer_ids = producer_ids;
      spec.row_indices = indices;
      spec.table_cpu = table_cpu;
      spec.persistent_cache = cache;
      entry->table_gpu = table_gpu;
      plan.num_requests = num_requests;
      plan.request_ordinals = ordinals;
      plan.access_steps = access_steps;
      plan.tokens_per_page = page_size;
      spec.row_lens.reserve(n);
      spec.warm_pins.resize(n);
      plan.prompt_lens.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        TORCH_CHECK(indices[i] >= 0 && indices[i] < table_cpu.size(0) &&
                        indices[i] < lengths.size(0) && ordinals[i] >= 0 &&
                        ordinals[i] < num_requests && access_steps[i] >= 0,
                    "native admission row index is out of range");
        const int64_t offset = indices[i] * lengths.stride(0);
        const int64_t length = lengths.scalar_type() == at::kInt
                                   ? lengths.data_ptr<int32_t>()[offset]
                                   : lengths.data_ptr<int64_t>()[offset];
        TORCH_CHECK(length >= 0 && length <= table_cpu.size(1),
                    "native admission row length is out of range");
        spec.row_lens.push_back(length);
        plan.prompt_lens.push_back(prompt_lens ? (*prompt_lens)[i]
                                               : length * page_size);
        if (has_warm_pins) {
          const uint64_t flat_key =
              (static_cast<uint64_t>(group) << 32) | static_cast<uint64_t>(i);
          auto tit = pin_tensors.find(flat_key);
          if (tit != pin_tensors.end()) {
            const at::Tensor& t = tit->second;
            const int64_t* ptr = t.const_data_ptr<int64_t>();
            spec.warm_pins[i].assign(ptr, ptr + t.numel());
          } else {
            auto vit = pin_vecs.find(flat_key);
            if (vit != pin_vecs.end()) {
              spec.warm_pins[i] = vit->second;
            }
          }
        }
      }
      groups.push_back(std::move(entry));
    }
  }
  py::list result;
  for (const auto& entry : groups) {
    auto& spec = entry->spec;
    const py::int_ group_key(spec.group_idx);
    py::dict rows, spans;
    for (size_t i = 0; i < n; ++i) {
      TORCH_CHECK(spec.group_idx < static_cast<int64_t>(py::len(block_ids[i])),
                  "native writeback request identity changed");
      py::object row = block_ids[i][group_key];
      TORCH_CHECK(py::isinstance<py::list>(row) &&
                      static_cast<int64_t>(py::len(row)) == spec.row_lens[i],
                  "native writeback request identity changed");
      const py::str& rid = rids[i];
      rows[rid] = row;
      spans[rid] = py::make_tuple(indices[i], spec.row_lens[i]);
    }
    result.append(py::make_tuple(entry, py::make_tuple(rows, spans, archives)));
  }
  return result;
}

struct WritebackSubmission {
  WritebackTicket ticket;
  std::string status;
  WritebackTicket predecessor;
  std::string wait_phase;
};

struct WritebackBatch {
  WritebackTicket ticket;
  int64_t order = 0;
  int64_t descriptor_slot = -1;
  int64_t writeback_seq = 0;
  int64_t layer_index = -1;
  int64_t required_fetch_seq = 0;
  std::vector<RemapEntry> remaps;
  std::vector<int64_t> source_slots, scratch_slots, access_steps, row_indices;
  std::vector<std::array<int64_t, 5>> entries;
  std::vector<AdmitPlanResult> results;
  size_t request_applied = 0;
  size_t archive_applied = 0;
  bool terminal = false;
  bool cancelled = false;
  bool published = false;
  bool failed = false;
  std::string error;
};

// What one ``release_finished_bulk`` sweep reports: the sequences that left the
// table, and the first error among failed records. A failed task never
// releases its resources, so it never turns terminal; it stays for coordinated
// shutdown to quarantine and is reported again on every sweep.
struct ReleasedWritebacks {
  std::vector<int64_t> released;
  std::string error;
};

// Frees plain host containers on a background thread. Only for payloads whose
// destruction needs neither the GIL nor any lock a GIL holder may wait on:
// every tensor, Python-facing owner and exception must be dropped before push.
template <typename T>
class BackgroundReclaimer {
 public:
  BackgroundReclaimer() = default;
  BackgroundReclaimer(const BackgroundReclaimer&) = delete;
  BackgroundReclaimer& operator=(const BackgroundReclaimer&) = delete;

  ~BackgroundReclaimer() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_one();
    if (thread_.joinable()) thread_.join();
  }

  void push(T payload) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
      queue_.push_back(std::move(payload));
    }
    cv_.notify_one();
  }

 private:
  void run() {
    pthread_setname_np(pthread_self(), "ukv-reclaim");
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;
      std::deque<T> batch;
      batch.swap(queue_);
      lock.unlock();
      batch.clear();
      lock.lock();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<T> queue_;
  std::thread thread_;
  bool stop_ = false;
};

using WritebackPin =
    std::tuple<std::string, int64_t, std::string, int64_t, int64_t>;

struct WritebackSnapshot {
  std::map<std::string, int64_t> metrics;
  std::set<std::string> pending_request_ids;
  std::set<WritebackPin> pins;
  std::map<std::pair<int64_t, int64_t>, int64_t> descriptors;
  int64_t free_scratch_slots = 0;
  int64_t queued_jobs = 0;
  int64_t unreplayed_records = 0;
  // Ready records the caller has nothing left to apply to, still held because
  // the peer has not acked. Occupies a task slot without being actionable.
  int64_t stranded_records = 0;
  int64_t execution_slots = 0;
  int64_t next_seq = 0;
  bool has_inflight = false;
  bool ready = false;
  bool closed = false;
  std::string failure;
};

class WritebackLedger {
  friend class WritebackWorker;
  struct Task {
    WritebackTaskSpec spec;
    // Keep the final TensorImpl references until caller-side result replay.
    at::Tensor table_gpu;
    // The caller releases the planner's input owners with the durable result.
    std::shared_ptr<void> planner_owner;
    bool plan_delivered = false;
    bool grouping_retired = false;
    std::vector<std::vector<int64_t>> rows, plan_pins;
    std::vector<AdmitPlanResult> plans;
    std::vector<int64_t> sources;
    WritebackBatch batch;
    bool plan_ready = false;
    bool armed = false;
    bool inputs_retired = false;
    bool reserved = false;
    bool started = false;
    bool host_enqueued = false;
    bool gpu_retired = false;
    // The next writer of this task's staging is ordered behind its copies on
    // the device (order_staging_reuse_on_stream), so staging overlap no
    // longer makes it a predecessor.
    bool staging_fenced = false;
    bool ack = false;
    bool resources_released = false;
    bool failed = false;
    bool result_ready = false;
    bool execution_slot = true;
  };

 public:
  using TaskNode = std::map<int64_t, Task>::node_type;

  WritebackLedger(at::Tensor scratch_cache, int64_t descriptor_ptr,
                  int64_t descriptor_slots, int64_t entries_per_descriptor,
                  int64_t task_capacity = 32, int64_t completion_capacity = 64,
                  int64_t max_pending = -1)
      : scratch_(std::move(scratch_cache)),
        descriptor_ptr_(descriptor_ptr),
        descriptor_slots_(descriptor_slots),
        entries_per_desc_(entries_per_descriptor),
        task_capacity_(task_capacity),
        completion_capacity_(completion_capacity) {
    TORCH_CHECK(scratch_.defined() && scratch_.dim() == 3 &&
                    scratch_.size(0) > 0 && scratch_.size(1) > 0 &&
                    scratch_.size(2) > 0,
                "scratch must be a nonempty page tensor");
    TORCH_CHECK(descriptor_ptr > 0, "descriptor address must be positive");
    TORCH_CHECK(scratch_.size(0) <= std::numeric_limits<uint32_t>::max(),
                "scratch page count must fit uint32");
    ukv_writeback::validate_descriptor(descriptor_ptr, descriptor_slots, 0, 0,
                                       0, 1);
    TORCH_CHECK(
        entries_per_desc_ > 0 &&
            entries_per_desc_ <= ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES,
        "descriptor entry capacity must be in [1, ",
        ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES, "], got ", entries_per_desc_);
    TORCH_CHECK(task_capacity_ > 0 && task_capacity_ <= 4096 &&
                    completion_capacity_ > 0 && completion_capacity_ <= 4096,
                "task and completion capacities must be in [1, 4096]");
    max_pending_ = max_pending == -1 ? scratch_.size(0) : max_pending;
    TORCH_CHECK(max_pending_ > 0 && max_pending_ <= scratch_.size(0),
                "max_pending must fit scratch capacity");
    failure_.reserve(1024);
    static std::atomic<int64_t> next_incarnation{0};
    incarnation_ = ++next_incarnation;
    for (int64_t i = 0; i < scratch_.size(0); ++i) free_slots_.insert(i);
  }

  int64_t incarnation() const { return incarnation_; }

  void activate(const std::map<std::string, int64_t>& layers) {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(!bound_, "bound writeback ledger cannot renegotiate layers");
    check_accepting();
    TORCH_CHECK(!layers.empty(), "READY requires negotiated layers");
    std::set<int64_t> ordinals;
    for (const auto& [name, index] : layers) {
      TORCH_CHECK(!name.empty() && index >= 0 &&
                      index <= std::numeric_limits<uint32_t>::max() &&
                      ordinals.insert(index).second,
                  "invalid negotiated layer identity");
    }
    TORCH_CHECK(!ready_ || layers_ == layers, "negotiated layers changed");
    layers_ = layers;
    ready_ = true;
  }

  // Capacity denial is not a transient page decision. The executor must wait
  // outside the ledger lock, or return to its caller to replay completions.
  WritebackSubmission try_submit(
      WritebackTaskSpec spec,
      const std::vector<AdmitPlanResult>* prepared = nullptr,
      const std::vector<int64_t>& absolute_sources = {},
      at::Tensor table_gpu = {}, bool execution_available = true,
      bool registering_plan = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    // register_plan's phase split put 86-90% of its wall time in here, so this
    // is the level that has to be broken down: the in-flight scan compares
    // request ids pairwise, the pin set is rebuilt per call, and the pin match
    // rescans that whole set once per request. All three grow with in-flight
    // tasks and batch size, which is why the cost only shows up at bs=32.
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    TORCH_CHECK(!bound_ || prepared != nullptr || registering_plan,
                "bound writeback ledger requires submit_native");
    check_accepting();
    TORCH_CHECK(ready_, "writeback ledger is not READY");
    TORCH_CHECK(layers_.count(spec.layer_name), "unknown negotiated layer");
    validate_spec(spec);
    const int64_t t_validated = trace ? now_ns() : 0;
    // A request id must not be live under two different (generation, producer)
    // tuples: block-table rows and peer-fetch identities are handed out by
    // request id alone, so two incarnations of one id would silently share them
    // instead of failing. The registry answers this in one lookup per incoming
    // request; the cross-product scan it replaced cost
    // tasks x reqs x reqs string comparisons (0.65 ms per call at bs=128).
    check_live_identity(spec);
    for (const auto& [id, old] : tasks_) {
      // Check before copying CPU rows or pins. Shared backing alone does not
      // conflict: stacked tables and packed pages can occupy disjoint bytes.
      if (!old.host_enqueued &&
          (!old.batch.cancelled ||
           (old.planner_owner && !old.inputs_retired)) &&
          (old.spec.layer_name == spec.layer_name ||
           views_may_overlap(old.spec.table_cpu, spec.table_cpu) ||
           views_may_overlap(old.table_gpu, table_gpu) ||
           views_may_overlap(old.spec.persistent_cache,
                             spec.persistent_cache))) {
        return {{},
                "predecessor_pending",
                old.batch.ticket,
                old.batch.cancelled ? "inputs_retired" : "host_enqueued"};
      }
      if ((registering_plan || old.planner_owner) && !old.inputs_retired &&
          ((!old.staging_fenced && staging_overlaps(old.spec, spec)) ||
           aliases(old.spec.persistent_cache, spec.source_cache) ||
           aliases(old.spec.source_cache, spec.persistent_cache))) {
        return {{}, "predecessor_pending", old.batch.ticket, "inputs_retired"};
      }
    }
    if (tasks_.size() >= static_cast<size_t>(completion_capacity_)) {
      return {{}, "replay_required"};
    }
    if (execution_slots_ >= task_capacity_ || !execution_available) {
      return {{}, "task_capacity"};
    }
    const int64_t t_scanned = trace ? now_ns() : 0;
    Task item;
    item.spec = spec;
    // Pages this submission must not touch, gathered per incoming request.
    //
    // This used to materialise one deduplicated ordered set of (request,
    // generation, layer, group, page) keys across every in-flight task and
    // then walk the whole thing once per request, keeping the keys whose first
    // four fields matched. Neither property that shape paid for was used: the
    // ordering was never queried, only iterated, and the deduplication was
    // redundant because the per-request page list collapses repeats anyway.
    // What it did cost was an ordered container keyed on two strings, so every
    // key insertion ran a logarithmic number of string comparisons and one
    // allocation, for keys that were then discarded by the identity filter.
    //
    // Gathering straight into per-request page lists keeps the result
    // identical and skips the intermediate entirely. Most in-flight tasks
    // belong to other layers, so the layer and group test rejects them with a
    // single comparison before any page is examined.
    std::vector<std::vector<int64_t>> pin_pages(spec.request_ids.size());
    for (size_t i = 0; i < spec.request_ids.size(); ++i) {
      if (!spec.warm_pins.empty()) {
        pin_pages[i].assign(spec.warm_pins[i].begin(), spec.warm_pins[i].end());
      }
    }
    const int64_t t_pins_built = trace ? now_ns() : 0;
    // Counted to settle whether this scan ever finds anything in production.
    // The step boundary drains and clears the ledger before any layer runs, so
    // within a step the in-flight entries can only belong to earlier layers,
    // and the layer test below rejects those on the first comparison. If that
    // reasoning holds, the count stays at zero for the whole run and the scan
    // is dead work rather than merely cheap work.
    int64_t found_pages = 0;
    for (const auto& [sequence, inflight] : tasks_) {
      if (inflight.resources_released) continue;
      for (const auto& r : inflight.batch.remaps) {
        if (r.group_idx != spec.group_idx || r.layer_name != spec.layer_name) {
          continue;
        }
        for (size_t i = 0; i < spec.request_ids.size(); ++i) {
          if (r.request_generation == spec.request_generations[i] &&
              r.request_id == spec.request_ids[i]) {
            pin_pages[i].push_back(r.logical_page_id);
            pin_pages[i].push_back(r.victim_logical_page_id);
            found_pages += 2;
          }
        }
      }
      if (inflight.spec.group_idx != spec.group_idx ||
          inflight.spec.layer_name != spec.layer_name) {
        continue;
      }
      for (size_t j = 0; j < inflight.spec.warm_pins.size(); ++j) {
        for (size_t i = 0; i < spec.request_ids.size(); ++i) {
          if (inflight.spec.request_generations[j] ==
                  spec.request_generations[i] &&
              inflight.spec.request_ids[j] == spec.request_ids[i]) {
            pin_pages[i].insert(pin_pages[i].end(),
                                inflight.spec.warm_pins[j].begin(),
                                inflight.spec.warm_pins[j].end());
            found_pages +=
                static_cast<int64_t>(inflight.spec.warm_pins[j].size());
          }
        }
      }
    }
    if (found_pages > 0) {
      static thread_local bool reported = false;
      inflight_pin_calls().fetch_add(1, std::memory_order_relaxed);
      inflight_pin_pages().fetch_add(found_pages, std::memory_order_relaxed);
      if (!reported) {
        // Printed once per thread so the first occurrence can be traced back to
        // a code path. A nonzero count means a same-layer entry was still in
        // the ledger, which the step-boundary drain is supposed to prevent.
        reported = true;
        std::fprintf(stderr,
                     "ukv-admission inflight pins FOUND: layer=%s group=%lld "
                     "reqs=%zu tasks=%zu pages=%lld\n",
                     spec.layer_name.c_str(),
                     static_cast<long long>(spec.group_idx),
                     spec.request_ids.size(), tasks_.size(),
                     static_cast<long long>(found_pages));
      }
    }
    for (auto& pages : pin_pages) {
      std::sort(pages.begin(), pages.end());
      pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
      item.plan_pins.push_back(std::move(pages));
    }
    const int64_t t_pins_matched = trace ? now_ns() : 0;
    if (replay_old_pin_cost()) {
      // Byte for byte the two steps the rewrite deleted: materialise the
      // ordered set of keys across every in-flight task, then walk it once per
      // request keeping the ones whose identity matches. The result is summed
      // into a sink and dropped, so the only thing this switch changes is how
      // long the ledger lock is held.
      const auto pins = pending_pins();
      int64_t total = 0;
      for (size_t i = 0; i < spec.request_ids.size(); ++i) {
        std::set<int64_t> pages;
        if (!spec.warm_pins.empty()) {
          pages.insert(spec.warm_pins[i].begin(), spec.warm_pins[i].end());
        }
        for (const auto& key : pins) {
          if (std::get<0>(key) == spec.request_ids[i] &&
              std::get<1>(key) == spec.request_generations[i] &&
              std::get<2>(key) == spec.layer_name &&
              std::get<3>(key) == spec.group_idx) {
            pages.insert(std::get<4>(key));
          }
        }
        total += static_cast<int64_t>(pages.size());
      }
      pin_cost_sink().fetch_add(total, std::memory_order_relaxed);
    }
    if (check_pin_gather()) {
      // Proof, not inspection, that the gather above is equivalent to the
      // shape it replaced. Losing a pin here would let the planner move a page
      // an in-flight task still reads, and nothing downstream would report it:
      // the warm-pin intersection check in validate_plan only gets weaker when
      // a pin goes missing. So the old formulation is kept alive and compared
      // against, behind an environment switch, and any divergence throws with
      // both lists in the message.
      const auto reference = pending_pins();
      for (size_t i = 0; i < spec.request_ids.size(); ++i) {
        std::set<int64_t> expected;
        if (!spec.warm_pins.empty()) {
          expected.insert(spec.warm_pins[i].begin(), spec.warm_pins[i].end());
        }
        for (const auto& key : reference) {
          if (std::get<0>(key) == spec.request_ids[i] &&
              std::get<1>(key) == spec.request_generations[i] &&
              std::get<2>(key) == spec.layer_name &&
              std::get<3>(key) == spec.group_idx) {
            expected.insert(std::get<4>(key));
          }
        }
        const std::vector<int64_t> want(expected.begin(), expected.end());
        if (want != item.plan_pins[i]) {
          std::string message = "pin gather diverged for request " +
                                spec.request_ids[i] + " want";
          for (int64_t page : want) message += " " + std::to_string(page);
          message += " got";
          for (int64_t page : item.plan_pins[i]) {
            message += " " + std::to_string(page);
          }
          TORCH_CHECK(false, message);
        }
      }
    }
    const int32_t* const table = spec.table_cpu.data_ptr<int32_t>();
    const int64_t row_stride = spec.table_cpu.stride(0);
    const int64_t col_stride = spec.table_cpu.stride(1);
    for (size_t i = 0; i < spec.request_ids.size(); ++i) {
      const int32_t* const begin = table + spec.row_indices[i] * row_stride;
      std::vector<int64_t> row;
      if (col_stride == 1) {
        // One widening pass over a contiguous row instead of an index
        // computation per page. submit_plan's sibling snapshot already reads
        // rows this way, so the layout assumption is not new here; the strided
        // loop below stays for any table that is not row-contiguous.
        row.assign(begin, begin + spec.row_lens[i]);
      } else {
        row.reserve(spec.row_lens[i]);
        for (int64_t j = 0; j < spec.row_lens[i]; ++j) {
          row.push_back(begin[j * col_stride]);
        }
      }
      item.rows.push_back(std::move(row));
    }
    const int64_t t_rows_copied = trace ? now_ns() : 0;
    TORCH_CHECK(next_ticket_ < std::numeric_limits<int64_t>::max(),
                "writeback ticket exhausted");
    item.batch.ticket = {incarnation_, next_ticket_ + 1};
    item.batch.layer_index = layers_.at(spec.layer_name);
    item.batch.required_fetch_seq = spec.required_fetch_seq;
    item.batch.remaps.reserve(entries_per_desc_);
    item.batch.source_slots.reserve(entries_per_desc_);
    item.batch.scratch_slots.reserve(entries_per_desc_);
    item.batch.access_steps.reserve(entries_per_desc_);
    item.batch.row_indices.reserve(entries_per_desc_);
    item.batch.entries.reserve(entries_per_desc_);
    item.batch.error.reserve(1024);
    item.table_gpu = std::move(table_gpu);
    if (prepared != nullptr) {
      item.sources = validate_plan(item, *prepared, absolute_sources);
      item.plans = *prepared;
      prepare_results(item);
      item.plan_ready = true;
      item.armed = true;
    }
    const WritebackTicket ticket = item.batch.ticket;
    track_live_identity(item.spec);
    tasks_.emplace(ticket.sequence, std::move(item));
    ++next_ticket_;
    ++execution_slots_;
    if (trace) {
      // Reported only on the accepted path, so the count lines up with
      // register_plan's. `rest` is the residual: ticket bookkeeping, the
      // reserves, and the prepared-plan validation when one is supplied.
      static thread_local PhaseStats s_validate, s_scan, s_pins_build,
          s_pins_match, s_rows, s_rest, s_total, s_tasks;
      const int64_t t_end = now_ns();
      s_validate.add(t_validated - t_enter);
      s_scan.add(t_scanned - t_validated);
      s_pins_build.add(t_pins_built - t_scanned);
      s_pins_match.add(t_pins_matched - t_pins_built);
      s_rows.add(t_rows_copied - t_pins_matched);
      s_rest.add(t_end - t_rows_copied);
      s_total.add(t_end - t_enter);
      // Not a duration: scaled by 1e6 so PhaseStats::p50_ms divides it back to
      // a plain median in-flight task count, which is the multiplier both the
      // predecessor scan and the pin gather are linear in.
      s_tasks.add(static_cast<int64_t>(tasks_.size()) * 1000000);
      if (s_total.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission try_submit: n=%lld total_p50=%.3fms "
                     "p99=%.3f max=%.3f | validate=%.3f inflight_scan=%.3f "
                     "pins_seed=%.3f pins_gather=%.3f rows=%.3f rest=%.3f "
                     "| reqs=%zu tasks_p50=%.0f "
                     "| inflight_pin_calls=%lld inflight_pin_pages=%lld\n",
                     static_cast<long long>(s_total.count), s_total.p50_ms(),
                     s_total.p99_ms(), s_total.max_ms(), s_validate.p50_ms(),
                     s_scan.p50_ms(), s_pins_build.p50_ms(),
                     s_pins_match.p50_ms(), s_rows.p50_ms(), s_rest.p50_ms(),
                     spec.request_ids.size(), s_tasks.p50_ms(),
                     static_cast<long long>(
                         inflight_pin_calls().load(std::memory_order_relaxed)),
                     static_cast<long long>(
                         inflight_pin_pages().load(std::memory_order_relaxed)));
        for (PhaseStats* stat :
             {&s_validate, &s_scan, &s_pins_build, &s_pins_match, &s_rows,
              &s_rest, &s_total, &s_tasks}) {
          stat->reset_window();
        }
      }
    }
    return {ticket, "accepted"};
  }

  std::vector<std::vector<int64_t>> block_rows(WritebackTicket ticket) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return task(ticket).rows;
  }

  std::vector<std::vector<int64_t>> planning_pins(
      WritebackTicket ticket) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return task(ticket).plan_pins;
  }

  void set_plan(WritebackTicket ticket, std::vector<AdmitPlanResult> plans,
                const std::vector<int64_t>& absolute_source_slots = {}) {
    // This call is the whole cost of the executor's plan-delivery segment, so
    // split it: waiting on mutex_, the per-request validation, the per-request
    // result copy, and the install.
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t t_locked = trace ? now_ns() : 0;
    check_executor();
    check_accepting();
    Task& item = task(ticket);
    TORCH_CHECK(!item.plan_ready && !item.batch.cancelled,
                "plan already supplied or task cancelled");
    const int64_t t_checked = trace ? now_ns() : 0;
    auto sources = validate_plan(item, plans, absolute_source_slots);
    const int64_t t_validated = trace ? now_ns() : 0;
    item.plans = std::move(plans);
    prepare_results(item);
    const int64_t t_prepared = trace ? now_ns() : 0;
    item.sources = std::move(sources);
    item.plan_ready = true;
    if (trace) {
      const int64_t t_end = now_ns();
      static thread_local PhaseStats s_wait, s_check, s_validate, s_prepare,
          s_install, s_total;
      s_wait.add(t_locked - t_enter);
      s_check.add(t_checked - t_locked);
      s_validate.add(t_validated - t_checked);
      s_prepare.add(t_prepared - t_validated);
      s_install.add(t_end - t_prepared);
      s_total.add(t_end - t_enter);
      if (s_total.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission set_plan: n=%lld | p99: wait=%.3f "
                     "check=%.3f validate=%.3f prepare=%.3f install=%.3f "
                     "total=%.3f | max: wait=%.3f validate=%.3f prepare=%.3f "
                     "install=%.3f total=%.3f\n",
                     static_cast<long long>(s_total.count), s_wait.p99_ms(),
                     s_check.p99_ms(), s_validate.p99_ms(), s_prepare.p99_ms(),
                     s_install.p99_ms(), s_total.p99_ms(), s_wait.max_ms(),
                     s_validate.max_ms(), s_prepare.max_ms(),
                     s_install.max_ms(), s_total.max_ms());
        for (PhaseStats* stat : {&s_wait, &s_check, &s_validate, &s_prepare,
                                 &s_install, &s_total}) {
          stat->reset_window();
        }
      }
    }
  }

  void mark_armed(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    Task& item = task(ticket);
    TORCH_CHECK(!item.batch.cancelled && !item.armed,
                "task already armed or cancelled");
    item.armed = true;
  }

  void mark_inputs_retired(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    Task& item = task(ticket);
    item.inputs_retired = true;
    settle(item);
  }

  WritebackBatch reserve(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    check_accepting();
    Task& item = task(ticket);
    TORCH_CHECK(item.plan_ready && item.armed && !item.reserved &&
                    !item.batch.cancelled,
                "reserve requires a ready, armed, unreserved task");
    validate_live_rows(item);
    // Recheck pins from reservations that arrived after this plan snapshot.
    //
    // A pin only conflicts with a remap when every part of the identity
    // agrees: same request, same generation, same layer, same group, same
    // page. An entry from another layer names a different place entirely and
    // can never match however its page number reads. So walking the ledger and
    // rejecting on layer and group before looking at any page reaches exactly
    // the same verdict as materialising every pin into one ordered set and
    // querying it, which is what this used to do.
    //
    // That set was measured at 344 to 364 entries and 85 to 93 us to build,
    // against 3 us to query, roughly 31700 times per rank, all under the
    // ledger lock. Nearly every entry in it belonged to another layer, so the
    // old shape copied each one into a sorted, string-keyed structure only to
    // reject it. The submission path was relieved of the same pattern earlier.
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    bool conflict = false;
    for (const auto& plan : item.plans) {
      for (const auto& remap : plan.remaps) {
        for (const auto& [sequence, other] : tasks_) {
          if (other.resources_released) continue;
          for (const auto& r : other.batch.remaps) {
            if (r.group_idx != remap.group_idx ||
                r.request_generation != remap.request_generation ||
                r.layer_name != remap.layer_name ||
                r.request_id != remap.request_id) {
              continue;
            }
            conflict = conflict || r.logical_page_id == remap.logical_page_id ||
                       r.logical_page_id == remap.victim_logical_page_id ||
                       r.victim_logical_page_id == remap.logical_page_id ||
                       r.victim_logical_page_id == remap.victim_logical_page_id;
          }
          if (other.spec.group_idx != remap.group_idx ||
              other.spec.layer_name != remap.layer_name) {
            continue;
          }
          for (size_t j = 0; j < other.spec.warm_pins.size(); ++j) {
            if (other.spec.request_generations[j] != remap.request_generation ||
                other.spec.request_ids[j] != remap.request_id) {
              continue;
            }
            for (const int64_t page : other.spec.warm_pins[j]) {
              conflict = conflict || page == remap.logical_page_id ||
                         page == remap.victim_logical_page_id;
            }
          }
        }
      }
    }
    TORCH_CHECK(!conflict, "writeback remap intersects pending pins");
    if (check_pin_gather()) {
      // Same discipline as the submission-path rewrite: keep the old
      // formulation alive behind a switch and require the two to agree, so
      // equivalence is demonstrated rather than argued.
      const auto pins = pending_pins();
      bool reference = false;
      for (const auto& plan : item.plans) {
        for (const auto& remap : plan.remaps) {
          reference = reference ||
                      pins.count(pin(remap, remap.logical_page_id)) > 0 ||
                      pins.count(pin(remap, remap.victim_logical_page_id)) > 0;
        }
      }
      TORCH_CHECK(reference == conflict,
                  "reserve conflict check diverged: set says ", reference,
                  " scan says ", conflict);
    }
    if (trace) {
      static thread_local PhaseStats s_scan;
      s_scan.add(now_ns() - t_enter);
      if (s_scan.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission reserve recheck: n=%lld scan_p50=%.3fms "
                     "p99=%.3f max=%.3f | tasks=%zu\n",
                     static_cast<long long>(s_scan.count), s_scan.p50_ms(),
                     s_scan.p99_ms(), s_scan.max_ms(), tasks_.size());
        s_scan.reset_window();
      }
    }
    auto& batch = item.batch;
    const bool record = item.spec.record_step >= 0;
    const int64_t pending_before = pending_;
    const int64_t free_before = static_cast<int64_t>(free_slots_.size());
    // (staging source slot, scratch slot, kSwap* outcome) per planned remap.
    std::vector<std::array<int64_t, 3>> outcomes;
    size_t source_index = 0;
    for (size_t i = 0; i < item.plans.size(); ++i) {
      const auto& plan = item.plans[i];
      for (const auto& remap : plan.remaps) {
        const int64_t source = item.sources[source_index++];
        if (batch.descriptor_slot < 0) {
          const int64_t slot = batch.layer_index % descriptor_slots_;
          if (descriptors_.count(slot)) {
            ++descriptor_fallbacks_;
            batch.results[i].fallback.push_back(remap.logical_page_id);
            if (record) outcomes.push_back({source, -1, kSwapDescriptorBusy});
            continue;
          }
          TORCH_CHECK(next_seq_ < std::numeric_limits<int64_t>::max(),
                      "writeback sequence exhausted");
          batch.descriptor_slot = slot;
          batch.writeback_seq = ++next_seq_;
          descriptors_[slot] = ticket.sequence;
        }
        if (batch.remaps.size() >= static_cast<size_t>(entries_per_desc_)) {
          ++descriptor_fallbacks_;
          batch.results[i].fallback.push_back(remap.logical_page_id);
          if (record) outcomes.push_back({source, -1, kSwapDescriptorFull});
          continue;
        }
        if (pending_ >= max_pending_ || free_slots_.empty()) {
          ++transient_fallbacks_;
          batch.results[i].fallback.push_back(remap.logical_page_id);
          if (batch.remaps.empty()) {
            descriptors_.erase(batch.descriptor_slot);
            batch.descriptor_slot = -1;
          }
          if (record) outcomes.push_back({source, -1, kSwapNoScratch});
          continue;
        }
        const int64_t scratch_slot = *free_slots_.begin();
        if (record) outcomes.push_back({source, scratch_slot, kSwapReserved});
        free_slots_.erase(free_slots_.begin());
        batch.remaps.push_back(remap);
        batch.source_slots.push_back(source);
        batch.scratch_slots.push_back(scratch_slot);
        batch.access_steps.push_back(plan.access_step);
        batch.row_indices.push_back(item.spec.row_indices[i]);
        batch.entries.push_back({item.spec.producer_ids[i],
                                 remap.request_generation,
                                 remap.victim_logical_page_id,
                                 remap.logical_page_id, scratch_slot});
        batch.results[i].remaps.push_back(remap);
        ++pending_;
      }
    }
    if (record) {
      record_reserve(item, ticket, pending_before, free_before, outcomes);
    }
    item.reserved = true;
    item.ack = batch.remaps.empty();
    return batch;
  }

  // MissRecorder RESERVE record: every remap the plan proposed for this layer
  // and whether the descriptor and scratch capacity let it through.
  void record_reserve(
      const Task& item, const WritebackTicket& ticket, int64_t pending_before,
      int64_t free_before,
      const std::vector<std::array<int64_t, 3>>& outcomes) const {
    const auto& spec = item.spec;
    const auto& batch = item.batch;
    MissRecordWriter rec(kMissRecordReserveMagic,
                         32 + 24 * item.plans.size() + 6 * outcomes.size());
    rec.i64(spec.record_step);
    rec.i64(now_ns());
    rec.i64(ticket.sequence);
    rec.str(spec.layer_name);
    rec.i32(spec.group_idx);
    rec.i32(batch.layer_index);
    rec.i32(batch.descriptor_slot);
    rec.i64(batch.writeback_seq);
    rec.i64(spec.required_fetch_seq);
    rec.i64(spec.staging_slot_base);
    rec.i32(pending_before);
    rec.i32(free_before);
    rec.i32(max_pending_);
    rec.i32(entries_per_desc_);
    rec.i32(static_cast<int64_t>(item.plans.size()));
    size_t k = 0;
    for (size_t i = 0; i < item.plans.size(); ++i) {
      const auto& plan = item.plans[i];
      rec.str(plan.request_id);
      rec.i64(i < spec.producer_ids.size() ? spec.producer_ids[i] : -1);
      rec.i32(static_cast<int64_t>(plan.remaps.size()));
      for (const auto& remap : plan.remaps) {
        const auto& [source, scratch, status] = outcomes[k++];
        rec.i32(remap.victim_logical_page_id);
        rec.i32(remap.logical_page_id);
        rec.i32(remap.target_block_id);
        rec.i32(source);
        rec.i32(scratch);
        rec.i32(status);
      }
    }
    MissRecorder::instance().append(rec.finish());
  }

  void mark_started(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    check_accepting();
    Task& item = task(ticket);
    TORCH_CHECK(item.reserved && !item.started && !item.batch.cancelled,
                "execution requires an unstarted reservation");
    validate_live_rows(item);
    item.started = true;
  }

  void mark_host_enqueued(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    Task& item = task(ticket);
    TORCH_CHECK(item.started && !item.host_enqueued, "invalid host completion");
    item.host_enqueued = true;
    publish_result(item);
    settle(item);
  }

  void mark_gpu_retired(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    Task& item = task(ticket);
    TORCH_CHECK(item.started, "GPU retirement requires started work");
    item.gpu_retired = true;
    settle(item);
  }

  bool observe_ack(int64_t incarnation, int64_t slot, int64_t expected_seq,
                   int64_t ready, int64_t completion_seq,
                   int64_t fault_code = 0, int64_t fault_detail = 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    if (incarnation != incarnation_) return false;
    TORCH_CHECK(slot >= 0 && slot < descriptor_slots_, "ACK slot out of range");
    const auto found = descriptors_.find(slot);
    if (found == descriptors_.end()) return false;
    Task& item = tasks_.at(found->second);
    if (item.failed || !item.started ||
        item.batch.writeback_seq != expected_seq || ready != 0 ||
        completion_seq < expected_seq)
      return false;
    if (completion_seq != expected_seq || fault_code != 0) {
      failure_ =
          "writeback ACK mismatch or fault: slot=" + std::to_string(slot) +
          " expected=" + std::to_string(expected_seq) +
          " completion=" + std::to_string(completion_seq) +
          " fault=" + std::to_string(fault_code) + "/" +
          std::to_string(fault_detail);
      accepting_ = false;
      item.failed = true;
      item.batch.failed = true;
      item.batch.error.assign(failure_.data(),
                              std::min<size_t>(failure_.size(), 1024));
      publish_result(item);
      TORCH_CHECK(false, failure_);
    }
    item.ack = true;
    settle(item);
    return true;
  }

  void cancel(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_executor();
    cancel_locked(task(ticket));
  }

  // ``pending_only`` drops ready records the caller has already fully applied.
  // Such a record lingers only until the peer acks, so re-offering it costs a
  // whole batch copy plus a no-op cursor confirmation on every poll. Defaults
  // off so the unqualified call keeps returning every ready record; shutdown
  // in particular must leave it off, because it reclaims a published-but-
  // unreturned ticket out of the result set itself.
  std::vector<WritebackBatch> results(bool pending_only = false) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<WritebackBatch> out;
    for (const auto& [sequence, item] : tasks_) {
      if (!item.result_ready) continue;
      if (pending_only && !replay_pending(item)) continue;
      out.push_back(item.batch);
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.order < b.order; });
    return out;
  }

  void confirm_result(int64_t order, int64_t request_applied,
                      int64_t archive_applied, bool terminal_consumed = false) {
    // Node destruction (including TensorImpl/Python ownership) is outside
    // locks.
    decltype(tasks_)::node_type reclaimed;
    std::lock_guard<std::mutex> lock(mutex_);
    auto found =
        std::find_if(tasks_.begin(), tasks_.end(), [&](const auto& entry) {
          return order > 0 && entry.second.result_ready &&
                 entry.second.batch.order == order;
        });
    TORCH_CHECK(found != tasks_.end(), "unknown completion order");
    Task& item = found->second;
    auto& batch = item.batch;
    const int64_t n = applied_target(batch);
    TORCH_CHECK(
        request_applied >= static_cast<int64_t>(batch.request_applied) &&
            request_applied <= n &&
            archive_applied >= static_cast<int64_t>(batch.archive_applied) &&
            archive_applied <= request_applied,
        "invalid completion replay cursor");
    for (const auto& [sequence, previous_item] : tasks_) {
      const auto& previous = previous_item.batch;
      if (previous.order == 0 || previous.order >= order) continue;
      const size_t count = static_cast<size_t>(applied_target(previous));
      TORCH_CHECK(previous.request_applied == count &&
                      previous.archive_applied == count,
                  "completion replay must confirm a published prefix");
    }
    TORCH_CHECK(!terminal_consumed || (batch.terminal && request_applied == n &&
                                       archive_applied == n),
                "terminal completion is not ready for consumption");
    batch.request_applied = static_cast<size_t>(request_applied);
    batch.archive_applied = static_cast<size_t>(archive_applied);
    if (terminal_consumed) {
      untrack_live_identity(found->second.spec);
      reclaimed = tasks_.extract(found);
    }
  }

  // Drop every record the executor has finished with, and report what went.
  //
  // This replaces the per-remap ``confirm_result`` round trip for callers that
  // read the block table itself rather than the returned remap list. Such a
  // caller owes the ledger exactly one thing: this release. The reason it
  // cannot be done by the executor is ownership, not consumption -- a record
  // pins the caller's tensors and the planner's inputs so the executor's
  // asynchronous copies cannot read freed memory, and dropping the last
  // reference may run Python teardown, which only the calling thread may do.
  //
  // The dropped records land in ``reclaimed`` instead of being destroyed here:
  // destruction must stay outside the lock, because the last reference can
  // need the GIL while a GIL holder is already blocked on this mutex.
  ReleasedWritebacks release_finished_bulk(std::vector<TaskNode>& reclaimed) {
    ReleasedWritebacks out;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = tasks_.begin(); it != tasks_.end();) {
      Task& item = it->second;
      if (item.failed) {
        if (out.error.empty()) out.error = item.batch.error;
        ++it;
        continue;
      }
      if (!item.batch.terminal) {
        ++it;
        continue;
      }
      out.released.push_back(item.batch.ticket.sequence);
      untrack_live_identity(item.spec);
      reclaimed.push_back(tasks_.extract(it++));
    }
    return out;
  }

  // Drop a released record's own tensor references on the calling thread; the
  // last one can need the GIL. The planner owner is typed by the admission
  // worker, which strips it through ``planner_owner``.
  static void release_tensors(TaskNode& node) {
    Task& item = node.mapped();
    item.spec.table_cpu.reset();
    item.spec.source_cache.reset();
    item.spec.persistent_cache.reset();
    item.table_gpu.reset();
  }

  static std::shared_ptr<void>& planner_owner(TaskNode& node) {
    return node.mapped().planner_owner;
  }

  // Hand stripped records to the background reclaimer: at a few hundred small
  // host allocations per record, freeing them was most of the release cost.
  void reclaim(std::vector<TaskNode> stripped) {
    if (!stripped.empty()) reclaimer_.push(std::move(stripped));
  }

  WritebackSnapshot snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    WritebackSnapshot out;
    out.metrics = {{"pending", pending_},
                   {"committed", committed_},
                   {"transient_fallbacks", transient_fallbacks_},
                   {"descriptor_fallbacks", descriptor_fallbacks_},
                   {"bounded_wait_count", bounded_wait_count_},
                   {"bounded_wait_time_ns", bounded_wait_time_ns_}};
    out.free_scratch_slots = static_cast<int64_t>(free_slots_.size());
    out.next_seq = next_seq_;
    out.execution_slots = execution_slots_;
    out.has_inflight = !tasks_.empty();
    out.ready = ready_;
    out.closed = closed_;
    out.failure = failure_;
    for (const auto& [sequence, item] : tasks_) {
      if (!item.result_ready) continue;
      ++out.unreplayed_records;
      if (!replay_pending(item)) ++out.stranded_records;
    }
    out.pins = pending_pins();
    for (const auto& [sequence, item] : tasks_) {
      out.pending_request_ids.insert(item.spec.request_ids.begin(),
                                     item.spec.request_ids.end());
      if (!item.reserved && !item.batch.cancelled) ++out.queued_jobs;
    }
    for (const auto& [slot, sequence] : descriptors_) {
      const auto& batch = tasks_.at(sequence).batch;
      out.descriptors[{slot, batch.writeback_seq}] = batch.remaps.size();
    }
    return out;
  }

  void record_bounded_wait(int64_t elapsed_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++bounded_wait_count_;
    bounded_wait_time_ns_ += elapsed_ns;
    // Cumulative and never reset, so a caller can difference it across a step
    // boundary and learn how much of that step the model thread spent parked
    // here. The bounded_wait_* pair above is cumulative too, but it counts only
    // the waits; without a boundary reading there is no way to tell whether
    // they are a few percent of a step or the whole of it, and that is exactly
    // the question that decides whether shortening them is worth anything.
    blocked_ns_ += elapsed_ns;
  }

  // Nanoseconds this caller's thread has spent inside a blocking wait for the
  // life of the ledger. Read at two step boundaries and difference.
  int64_t blocked_time_ns() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return blocked_ns_;
  }

  std::map<std::string, bool> task_state(WritebackTicket ticket) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const Task& item = task(ticket);
    return {{"plan_ready", item.plan_ready},
            {"armed", item.armed},
            {"plan_delivered", item.plan_delivered},
            {"grouping_retired", item.grouping_retired},
            {"inputs_retired", item.inputs_retired},
            {"reserved", item.reserved},
            {"started", item.started},
            {"host_enqueued", item.host_enqueued},
            {"gpu_retired", item.gpu_retired},
            {"staging_fenced", item.staging_fenced},
            {"ack", item.ack},
            {"resources_released", item.resources_released},
            {"terminal", item.batch.terminal},
            {"cancelled", item.batch.cancelled},
            {"failed", item.failed}};
  }

  void close(bool remote_stopped = false) {
    at::Tensor reclaimed;
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(!bound_,
                "bound writeback ledger must close through its worker");
    if (closed_) return;
    accepting_ = false;
    TORCH_CHECK(tasks_.empty(),
                "writeback ledger close has in-flight work or replay");
    TORCH_CHECK(remote_stopped,
                "writeback ledger close requires verified remote stop");
    reclaimed = std::move(scratch_);
    descriptor_ptr_ = 0;
    ready_ = false;
    closed_ = true;
  }

 private:
  static std::optional<uintptr_t> view_bytes(const at::Tensor& tensor) {
    const auto limit = std::numeric_limits<uintptr_t>::max();
    uintptr_t last = 0;
    for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
      if (tensor.stride(dim) < 0) return std::nullopt;
      const auto count = static_cast<uintptr_t>(tensor.size(dim) - 1);
      const auto stride = static_cast<uintptr_t>(tensor.stride(dim));
      if (stride && count > (limit - last) / stride) return std::nullopt;
      last += count * stride;
    }
    const auto element = static_cast<uintptr_t>(tensor.element_size());
    if (last >= limit / element) return std::nullopt;
    return (last + 1) * element;
  }

  // Only recognize pages that are contiguous internally, separated by one
  // positive block stride. Unknown layouts retain the conservative dependency.
  static std::optional<std::pair<uintptr_t, uintptr_t>> packed_page_bytes(
      const at::Tensor& tensor) {
    if (tensor.dim() != 3 || tensor.stride(0) <= 0) return std::nullopt;
    const auto limit = std::numeric_limits<uintptr_t>::max();
    uintptr_t width = tensor.element_size();
    for (int64_t dim = 2; dim > 0; --dim) {
      if (tensor.size(dim) > 1 && (tensor.stride(dim) < 0 ||
                                   static_cast<uintptr_t>(tensor.stride(dim)) !=
                                       width / tensor.element_size()))
        return std::nullopt;
      const auto count = static_cast<uintptr_t>(tensor.size(dim));
      if (count > limit / width) return std::nullopt;
      width *= count;
    }
    const auto stride = static_cast<uintptr_t>(tensor.stride(0));
    if (stride > limit / tensor.element_size()) return std::nullopt;
    const auto step = stride * tensor.element_size();
    if (width > step) return std::nullopt;
    return std::make_pair(step, width);
  }

  static bool views_may_overlap(const at::Tensor& a, const at::Tensor& b) {
    if (!a.defined() || !b.defined() || a.device() != b.device() ||
        a.numel() == 0 || b.numel() == 0)
      return false;
    if (a.layout() != at::kStrided || b.layout() != at::kStrided) return true;
    const auto a_bytes = view_bytes(a), b_bytes = view_bytes(b);
    if (!a_bytes || !b_bytes) return true;
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    const auto limit = std::numeric_limits<uintptr_t>::max();
    if (*a_bytes > limit - pa || *b_bytes > limit - pb) return true;
    if (pa <= pb ? pb - pa >= *a_bytes : pa - pb >= *b_bytes) return false;
    const auto a_page = packed_page_bytes(a), b_page = packed_page_bytes(b);
    if (!a_page || !b_page || a_page->first != b_page->first) return true;
    const auto step = a_page->first;
    const auto delta = (pa <= pb ? pb - pa : pa - pb) % step;
    const auto first_width = pa <= pb ? a_page->second : b_page->second;
    const auto second_width = pa <= pb ? b_page->second : a_page->second;
    // Prove disjointness even for infinitely repeated pages. This also checks
    // the neighboring block, not merely the two pages at their first address.
    return !(delta >= first_width && second_width <= step - delta);
  }

  static bool aliases(const at::Tensor& a, const at::Tensor& b) {
    if (!a.defined() || !b.defined() || a.device() != b.device()) return false;
    const auto& sa = a.storage();
    const auto& sb = b.storage();
    if (sa.is_alias_of(sb)) return true;
    // External buffers can have distinct StorageImpls over overlapping bytes.
    if (sa.nbytes() == 0 || sb.nbytes() == 0) return false;
    const auto pa = reinterpret_cast<uintptr_t>(sa.data());
    const auto pb = reinterpret_cast<uintptr_t>(sb.data());
    return pa <= pb ? pb - pa < sa.nbytes() : pa - pb < sb.nbytes();
  }

  static bool staging_overlaps(const WritebackTaskSpec& a,
                               const WritebackTaskSpec& b) {
    if (!aliases(a.source_cache, b.source_cache)) return false;
    if (a.source_cache.data_ptr() != b.source_cache.data_ptr() ||
        a.source_cache.strides() != b.source_cache.strides())
      return true;
    return a.staging_slot_base < b.staging_slot_base + b.staging_slot_count &&
           b.staging_slot_base < a.staging_slot_base + a.staging_slot_count;
  }

  void check_accepting() const {
    TORCH_CHECK(failure_.empty(), failure_);
    TORCH_CHECK(accepting_ && !closed_,
                "writeback ledger is closed to submissions");
  }

  Task& task(WritebackTicket ticket) {
    TORCH_CHECK(ticket.incarnation == incarnation_,
                "stale writeback incarnation");
    auto found = tasks_.find(ticket.sequence);
    TORCH_CHECK(found != tasks_.end(), "unknown writeback ticket");
    return found->second;
  }
  const Task& task(WritebackTicket ticket) const {
    return const_cast<WritebackLedger*>(this)->task(ticket);
  }

  void validate_spec(const WritebackTaskSpec& spec) const {
    const size_t n = spec.request_ids.size();
    TORCH_CHECK(spec.group_idx >= 0 && spec.required_fetch_seq >= 0 &&
                    spec.request_generations.size() == n &&
                    spec.producer_ids.size() == n &&
                    spec.row_indices.size() == n && spec.row_lens.size() == n &&
                    (spec.warm_pins.empty() || spec.warm_pins.size() == n),
                "invalid writeback request arrays");
    TORCH_CHECK(spec.table_cpu.defined() && spec.table_cpu.is_cpu() &&
                    spec.table_cpu.dim() == 2 &&
                    spec.table_cpu.scalar_type() == at::kInt &&
                    spec.table_cpu.stride(0) > 0 &&
                    spec.table_cpu.stride(1) > 0,
                "writeback table must be a positive-stride CPU int32 matrix");
    for (const auto* cache : {&spec.source_cache, &spec.persistent_cache}) {
      TORCH_CHECK(cache->defined() && cache->dim() == 3 && cache->size(0) > 0 &&
                      cache->device() == scratch_.device() &&
                      cache->scalar_type() == scratch_.scalar_type() &&
                      cache->sizes().slice(1) == scratch_.sizes().slice(1),
                  "writeback cache geometry mismatch");
    }
    TORCH_CHECK(spec.staging_slot_base >= 0 && spec.staging_slot_count >= 0 &&
                    spec.staging_slot_base <= spec.source_cache.size(0) &&
                    spec.staging_slot_count <=
                        spec.source_cache.size(0) - spec.staging_slot_base,
                "writeback staging partition out of range");
    std::set<std::string> ids;
    std::set<int64_t> rows, producers;
    for (size_t i = 0; i < n; ++i) {
      TORCH_CHECK(!spec.request_ids[i].empty() &&
                      ids.insert(spec.request_ids[i]).second &&
                      spec.request_generations[i] >= 0 &&
                      spec.request_generations[i] <=
                          std::numeric_limits<uint32_t>::max() &&
                      spec.producer_ids[i] > 0 &&
                      producers.insert(spec.producer_ids[i]).second,
                  "invalid request identity or generation");
      TORCH_CHECK(spec.row_indices[i] >= 0 &&
                      spec.row_indices[i] < spec.table_cpu.size(0) &&
                      rows.insert(spec.row_indices[i]).second &&
                      spec.row_lens[i] >= 0 &&
                      spec.row_lens[i] <= spec.table_cpu.size(1),
                  "writeback row index or length out of range");
      if (!spec.warm_pins.empty()) {
        for (int64_t page : spec.warm_pins[i]) {
          TORCH_CHECK(page >= 0 && page < spec.row_lens[i],
                      "warm pin outside row");
        }
      }
    }
  }

  // UNIFIED_KV_VALIDATE_PLAN controls the per-request plan checks that run on
  // the ukv-writeback thread. They are OFF by default: they cost ~1.8 ms per
  // call (7 ms peak) inside WritebackWorker::State::mutex, which is what
  // arm_native and deliver_plan queue behind, and a bs=128 proof run over
  // 147k calls per rank recorded zero failures. Nothing downstream reads a
  // value computed only by a check, and everything asserted here is covered
  // by tests/v1/unified_kv/test_worker_lru_cpp.py, which re-enables them.
  //
  //   unset / "0" / "off" -> skip the checks (default)
  //   "1"                 -> validate and throw
  //   "count"             -> validate, count failures, do NOT throw
  //
  // Set it to "1" or "count" when chasing an accuracy problem or any other
  // writeback anomaly: a failure here means a plan disagreed with the ledger's
  // live row / pin state, which is otherwise silent.
  static int plan_validate_mode() {
    static const int mode = [] {
      const char* env = std::getenv("UNIFIED_KV_VALIDATE_PLAN");
      if (env == nullptr || *env == '\0') return 0;
      const std::string value(env);
      if (value == "0" || value == "off") return 0;
      if (value == "count") return 2;
      return 1;
    }();
    return mode;
  }

  struct PlanCheckStats {
    std::atomic<int64_t> calls{0};
    std::atomic<int64_t> failures{0};
  };
  static PlanCheckStats& plan_check_stats() {
    static PlanCheckStats s;
    return s;
  }

  std::vector<int64_t> validate_plan(
      const Task& item, const std::vector<AdmitPlanResult>& plans,
      const std::vector<int64_t>& absolute_sources) const {
    const int mode = plan_validate_mode();
    PlanCheckStats& stats = plan_check_stats();
    const int64_t call =
        mode == 0 ? 0 : stats.calls.fetch_add(1, std::memory_order_relaxed) + 1;
    // The predicate is evaluated only when the checks are on, so skipping them
    // also skips the ordered-set insertions that made this call expensive.
    auto guard = [&](auto&& ok, const char* msg) {
      if (mode == 0 || ok()) return;
      const int64_t n =
          stats.failures.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 5) {
        std::fprintf(stderr, "ukv-admission plan_check FAILURE: %s\n", msg);
      }
      if (mode == 1) TORCH_CHECK(false, "%s", msg);
    };
    const auto& spec = item.spec;
    guard([&] { return plans.size() == spec.request_ids.size(); },
          "plan request count mismatch");
    std::vector<int64_t> sources;
    std::set<int64_t> targets, source_slots;
    std::set<WritebackPin> pages;
    for (size_t i = 0; i < plans.size(); ++i) {
      const auto& plan = plans[i];
      guard(
          [&] {
            return plan.request_id == spec.request_ids[i] &&
                   plan.request_generation == spec.request_generations[i] &&
                   plan.row_index == spec.row_indices[i] &&
                   plan.row_length == spec.row_lens[i] && plan.access_step >= 0;
          },
          "plan identity, generation or row changed");
      for (const auto& r : plan.remaps) {
        guard(
            [&] {
              return r.request_id == plan.request_id &&
                     r.request_generation == plan.request_generation &&
                     r.layer_name == spec.layer_name &&
                     r.group_idx == spec.group_idx;
            },
            "remap identity or generation mismatch");
        guard(
            [&] {
              return r.victim_logical_page_id >= 0 && r.logical_page_id >= 0 &&
                     r.victim_logical_page_id != r.logical_page_id &&
                     r.victim_logical_page_id < plan.row_length &&
                     r.logical_page_id < plan.row_length &&
                     r.target_block_id >= 0 &&
                     r.target_block_id < spec.persistent_cache.size(0) &&
                     r.target_block_id <= std::numeric_limits<int32_t>::max();
            },
            "remap page or target block out of range");
        const auto& row = item.rows[i];
        guard(
            [&] {
              return row[r.victim_logical_page_id] == r.target_block_id &&
                     row[r.logical_page_id] == kRemotePageBlockId;
            },
            "remap expected-old mapping mismatch");
        guard(
            [&] {
              return targets.insert(r.target_block_id).second &&
                     pages.insert(pin(r, r.logical_page_id)).second &&
                     pages.insert(pin(r, r.victim_logical_page_id)).second;
            },
            "overlapping writeback remaps");
        if (!item.plan_pins[i].empty()) {
          const auto& warm = item.plan_pins[i];
          guard(
              [&] {
                return std::find(warm.begin(), warm.end(), r.logical_page_id) ==
                           warm.end() &&
                       std::find(warm.begin(), warm.end(),
                                 r.victim_logical_page_id) == warm.end();
              },
              "remap intersects warm pins");
        }
        int64_t slot;
        if (spec.compact_slots) {
          guard(
              [&] {
                return absolute_sources.empty() && r.compact_slot >= 0 &&
                       r.compact_slot < spec.staging_slot_count;
              },
              "invalid compact source offset");
          slot = spec.staging_slot_base + r.compact_slot;
        } else {
          guard([&] { return sources.size() < absolute_sources.size(); },
                "missing absolute source slot");
          slot = absolute_sources.at(sources.size());
          guard(
              [&] {
                return slot >= spec.staging_slot_base &&
                       slot - spec.staging_slot_base < spec.staging_slot_count;
              },
              "absolute source slot outside partition");
        }
        const int64_t fields[] = {spec.producer_ids[i], r.request_generation,
                                  r.victim_logical_page_id, r.logical_page_id,
                                  0};
        (void)ukv_writeback::make_entry(fields);
        guard([&] { return source_slots.insert(slot).second; },
              "duplicate writeback source slot");
        sources.push_back(slot);
      }
      for (int64_t page : plan.fallback) {
        guard([&] { return page >= 0 && page < plan.row_length; },
              "fallback page outside row");
      }
    }

    guard(
        [&] {
          return spec.compact_slots ||
                 sources.size() == absolute_sources.size();
        },
        "absolute source slot count mismatch");
    if (mode != 0 && call % kTraceEvery == 0) {
      std::fprintf(
          stderr,
          "ukv-admission plan_check: calls=%lld failures=%lld mode=%d\n",
          static_cast<long long>(stats.calls.load(std::memory_order_relaxed)),
          static_cast<long long>(
              stats.failures.load(std::memory_order_relaxed)),
          mode);
    }
    return sources;
  }

  static WritebackPin pin(const RemapEntry& r, int64_t page) {
    return {r.request_id, r.request_generation, r.layer_name, r.group_idx,
            page};
  }

  std::set<WritebackPin> pending_pins() const {
    std::set<WritebackPin> pins;
    for (const auto& [sequence, item] : tasks_) {
      if (item.resources_released) continue;
      for (const auto& r : item.batch.remaps) {
        pins.insert(pin(r, r.logical_page_id));
        pins.insert(pin(r, r.victim_logical_page_id));
      }
      for (size_t i = 0; i < item.spec.warm_pins.size(); ++i) {
        for (int64_t page : item.spec.warm_pins[i]) {
          pins.emplace(item.spec.request_ids[i],
                       item.spec.request_generations[i], item.spec.layer_name,
                       item.spec.group_idx, page);
        }
      }
    }
    return pins;
  }

  void validate_live_rows(const Task& item) const {
    const auto& spec = item.spec;
    const int32_t* table = spec.table_cpu.data_ptr<int32_t>();
    for (size_t i = 0; i < item.plans.size(); ++i) {
      const int64_t base = spec.row_indices[i] * spec.table_cpu.stride(0);
      for (const auto& r : item.plans[i].remaps) {
        TORCH_CHECK(
            table[base + r.victim_logical_page_id * spec.table_cpu.stride(1)] ==
                    r.target_block_id &&
                table[base + r.logical_page_id * spec.table_cpu.stride(1)] ==
                    kRemotePageBlockId,
            "live expected-old mapping mismatch");
      }
    }
  }

  static void prepare_results(Task& item) {
    std::vector<AdmitPlanResult> results;
    results.reserve(item.plans.size());
    for (const auto& plan : item.plans) {
      results.push_back(AdmitPlanResult{plan.request_id,
                                        plan.request_generation,
                                        plan.access_step,
                                        {},
                                        plan.fallback,
                                        plan.row_index,
                                        plan.row_length});
    }
    item.batch.results = std::move(results);
  }

  void cancel_locked(Task& item) {
    TORCH_CHECK(!item.started, "cannot cancel started writeback");
    if (item.batch.cancelled) return;
    item.batch.cancelled = true;
    publish_result(item);
    settle(item);
  }

  // How many remaps the caller is expected to replay. A cancelled batch, and a
  // failed one that never published, expose none: their pages never moved.
  int64_t applied_target(const WritebackBatch& batch) const {
    return batch.cancelled || (batch.failed && !batch.published && bound_)
               ? 0
               : static_cast<int64_t>(batch.remaps.size());
  }

  // Whether handing this record to the caller can still change anything. Once
  // every remap is applied, a record lingers only until the peer acks, and
  // re-offering it costs a full batch copy plus a no-op cursor confirmation on
  // every reap. Failed and terminal records stay visible: the caller raises
  // from the former and releases the task slot through the latter.
  bool replay_pending(const Task& item) const {
    const WritebackBatch& batch = item.batch;
    if (batch.terminal || batch.failed) return true;
    const int64_t target = applied_target(batch);
    return static_cast<int64_t>(batch.request_applied) < target ||
           static_cast<int64_t>(batch.archive_applied) < target;
  }

  void publish_result(Task& item) {
    // The task's durable result storage was allocated before acceptance.
    if (item.batch.order == 0) item.batch.order = ++next_order_;
    item.result_ready = true;
  }

  int64_t reserve_result_order(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& batch = task(ticket).batch;
    if (batch.order == 0) batch.order = ++next_order_;
    return batch.order;
  }

  void mark_published(WritebackTicket ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& item = task(ticket);
    item.batch.published = true;
    publish_result(item);
  }

  void check_executor() const {
    TORCH_CHECK(!bound_ || executor_thread_ == std::this_thread::get_id(),
                "bound writeback ledger transitions belong to its worker");
  }

  void fail(WritebackTicket ticket, const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    accepting_ = false;
    if (failure_.empty())
      failure_.assign(message.data(), std::min<size_t>(message.size(), 1024));
    auto mark_failed = [&](Task& item) {
      item.failed = true;
      item.batch.failed = true;
      item.batch.error.assign(message.data(),
                              std::min<size_t>(message.size(), 1024));
      publish_result(item);
    };
    if (ticket.sequence != 0) {
      mark_failed(task(ticket));
    } else {
      for (auto& [sequence, item] : tasks_) {
        if (!item.batch.terminal) mark_failed(item);
      }
    }
  }

  bool phase_reached(WritebackTicket ticket, const std::string& phase) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& item = task(ticket);
    if (phase == "terminal") return item.batch.terminal;
    if (phase == "host_enqueued") return item.host_enqueued;
    if (phase == "gpu_retired") return item.gpu_retired;
    if (phase == "plan_ready") return item.plan_ready;
    if (phase == "plan_delivered") return item.plan_delivered;
    if (phase == "grouping_retired") return item.grouping_retired;
    if (phase == "armed") return item.armed;
    if (phase == "inputs_retired") return item.inputs_retired;
    return item.ack;
  }

  void settle(Task& item) {
    const bool local_done = item.host_enqueued && item.gpu_retired;
    if (!item.resources_released && !item.failed &&
        ((item.batch.cancelled && item.inputs_retired) ||
         (local_done && item.ack))) {
      for (int64_t slot : item.batch.scratch_slots) free_slots_.insert(slot);
      pending_ -= static_cast<int64_t>(item.batch.remaps.size());
      if (!item.batch.cancelled) committed_ += item.batch.remaps.size();
      if (item.batch.descriptor_slot >= 0)
        descriptors_.erase(item.batch.descriptor_slot);
      item.resources_released = true;
    }
    if (item.execution_slot && item.inputs_retired &&
        (local_done || item.batch.cancelled)) {
      item.execution_slot = false;
      --execution_slots_;
      // Tensor ownership is reclaimed by confirm_result on the caller thread.
    }
    item.batch.terminal = item.resources_released && !item.execution_slot;
  }

  at::Tensor scratch_;
  int64_t descriptor_ptr_, descriptor_slots_, entries_per_desc_;
  int64_t task_capacity_, completion_capacity_, max_pending_, incarnation_;
  int64_t next_ticket_ = 0, next_seq_ = 0, next_order_ = 0,
          execution_slots_ = 0;
  int64_t pending_ = 0, committed_ = 0, transient_fallbacks_ = 0;
  int64_t descriptor_fallbacks_ = 0;
  // Caller-side bounded waits on a native water mark, in the same units the
  // Python reference coordinator reports: a call that found the phase already
  // reached is not a wait, so it is not counted.
  int64_t bounded_wait_count_ = 0, bounded_wait_time_ns_ = 0;
  int64_t blocked_ns_ = 0;
  bool ready_ = false, accepting_ = true, closed_ = false;
  std::string failure_;
  std::map<std::string, int64_t> layers_;
  std::set<int64_t> free_slots_;
  std::map<int64_t, Task> tasks_;
  // Live request identities, keyed by request id. One id spans every in-flight
  // task of its cohort (one task per layer group per step), so entries are
  // reference-counted. It exists so the identity invariant in try_submit can be
  // answered with one lookup per incoming request instead of a cross-product
  // scan over every in-flight task's request list.
  struct LiveIdentity {
    int64_t generation = 0;
    int64_t producer = 0;
    int64_t refs = 0;
  };
  std::unordered_map<std::string, LiveIdentity> live_identity_;

  void track_live_identity(const WritebackTaskSpec& spec) {
    for (size_t i = 0; i < spec.request_ids.size(); ++i) {
      auto& slot = live_identity_[spec.request_ids[i]];
      if (slot.refs == 0) {
        slot.generation = spec.request_generations[i];
        slot.producer = spec.producer_ids[i];
      }
      ++slot.refs;
    }
  }

  void untrack_live_identity(const WritebackTaskSpec& spec) {
    for (const auto& rid : spec.request_ids) {
      auto found = live_identity_.find(rid);
      if (found == live_identity_.end()) continue;
      if (--found->second.refs <= 0) live_identity_.erase(found);
    }
  }

  void check_live_identity(const WritebackTaskSpec& spec) const {
    for (size_t i = 0; i < spec.request_ids.size(); ++i) {
      auto found = live_identity_.find(spec.request_ids[i]);
      if (found == live_identity_.end()) continue;
      TORCH_CHECK(found->second.generation == spec.request_generations[i] &&
                      found->second.producer == spec.producer_ids[i],
                  "request identity changed while writeback is in flight");
    }
  }
  std::map<int64_t, int64_t> descriptors_;
  bool bound_ = false;
  std::thread::id executor_thread_;
  mutable std::mutex mutex_;
  BackgroundReclaimer<std::vector<TaskNode>> reclaimer_;
};

// Jobs own only native values and tensors. Host completion means all work,
// including the completion event, was enqueued; GPU retirement is separate.
class WritebackWorker {
  friend class AdmissionWorker;
  using Clock = std::chrono::steady_clock;
  using Descriptor = ukv_writeback::WritebackDescriptor;
  static constexpr size_t kMaxEntries =
      ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES;

  struct Payload {
    Descriptor descriptor;
    WritebackPatch patches[kMaxEntries * 2];
  };

  enum class NativePhase {
    free,
    waiting,
    queued,
    executing,
    retiring,
    cancelled,
    held
  };

  struct Job {
    int64_t ticket = 0;
    WritebackTicket native_ticket;
    NativePhase native_phase = NativePhase::free;
    bool done_recorded = false;
    bool input_recorded = false;
    bool native_host_pending = false;
    int64_t native_host_order = 0;
    bool native_gpu_done = false;
    bool native_started = false;
    bool native_planning = false;
    bool plan_delivered = false;
    bool plan_processed = false;
    bool grouping_retired = false;
    bool grouping_recorded = false;
    std::vector<AdmitPlanResult> native_plans;
    std::exception_ptr plan_error;
    at::Tensor source, persistent, scratch, table_cpu, table_gpu;
    std::vector<RemapEntry> remaps;
    std::vector<int64_t> source_slots, scratch_slots, access_steps;
    std::vector<int64_t> row_indices, row_lens;
    // Fetch-landed identity for the staged copies. When both are set the
    // copies order behind "this fetch landed" on the worker's own stream
    // instead of behind a point on the caller's stream.
    int64_t control_ptr = 0;
    int64_t fetch_seq = 0;
    std::string edge_trace_layer;
    Descriptor* destination = nullptr;
    cudaEvent_t inputs_ready = nullptr;
    cudaEvent_t grouping_ready = nullptr;
    cudaEvent_t done = nullptr;
    Payload* payload = nullptr;
    WritebackPatch* device_patches = nullptr;

    Job() {
      remaps.reserve(kMaxEntries);
      source_slots.reserve(kMaxEntries);
      scratch_slots.reserve(kMaxEntries);
      access_steps.reserve(kMaxEntries);
      row_indices.reserve(kMaxEntries);
    }

    void release_tensors() {
      source.reset();
      persistent.reset();
      scratch.reset();
      table_cpu.reset();
      table_gpu.reset();
    }
  };

  struct State {
    explicit State(std::shared_ptr<WorkerLru> owner, int ordinal)
        : lru(std::move(owner)), device(ordinal) {}
    std::shared_ptr<WorkerLru> lru;
    int device;
    cudaStream_t stream = nullptr;
    // Peer-fetch "fetch landed" spinner, taken from the constructor. The
    // executor loop and process() are static, so this lives on State rather
    // than as a member reference they cannot name.
    FetchLandedSpinFn fetch_landed_spin = nullptr;
    Payload* payloads = nullptr;
    WritebackPatch* device_patches = nullptr;
    std::vector<std::unique_ptr<Job>> jobs;
    std::thread thread;
    std::mutex mutex;
    std::atomic<const char*> mutex_owner{nullptr};
    std::atomic<int64_t> mutex_owner_tid{0};
    std::condition_variable cv;
    int64_t submitted = 0;
    int64_t host_done = 0;
    int64_t gpu_retired = 0;
    int64_t consumed = 0;
    int64_t capacity_waiters = 0;
    // Cadence control for the executor loop. Callers parked on a phase only
    // this loop publishes raise phase_waiters; the loop then polls at
    // poll_period_us, doubling towards kPollIdleUs on each expiry so a wait
    // that is doomed cannot hold the fast rate for its whole timeout. Both are
    // read and written only under `mutex`, like every other member here.
    int64_t phase_waiters = 0;
    int64_t poll_period_us = kPollIdleUs;
    bool accepting = true;
    bool stopping = false;
    bool exited = false;
    bool closed = false;
    bool local_quiescent = false;
    bool paused = false;
    int64_t before_process_ms = 0;
    int64_t before_record_ms = 0;
    bool fail_before_publish = false;
    bool fail_after_publish = false;
    bool fail_before_process = false;
    bool pause_status_apply = false;
    bool pause_gpu_retirement = false;
    bool pause_host_completion = false;
    std::shared_ptr<WritebackLedger> ledger;
    at::Tensor descriptor_owner;
    static constexpr size_t kHeaderBytes = offsetof(Descriptor, entries);
    static_assert(kHeaderBytes == 48, "writeback header ABI changed");
    struct AckIdentity {
      int64_t incarnation = 0, slot = -1, sequence = 0;
      WritebackTicket ticket;
    };
    uint8_t* status_headers = nullptr;
    std::vector<AckIdentity> status_identity;
    cudaStream_t status_stream = nullptr;
    cudaEvent_t status_event = nullptr;
    size_t status_count = 0;
    int64_t status_first_slot = 0;
    bool status_inflight = false;
    bool status_event_recorded = false;
    bool native_abort = false;
    bool joining = false;
    int64_t status_issued = 0;
    int64_t status_completed = 0;
    std::exception_ptr failure;

    Job& job(int64_t ticket) {
      return *jobs[static_cast<size_t>(ticket - 1) % jobs.size()];
    }

    void check_failure() const {
      if (failure) std::rethrow_exception(failure);
    }

    void retire(std::vector<at::Tensor>& reclaimed) {
      while (gpu_retired < host_done) {
        Job& item = job(gpu_retired + 1);
        const cudaError_t result = cudaEventQuery(item.done);
        if (result == cudaErrorNotReady) return;
        ukv_writeback::check_cuda(result);
        // The caller releases these owners after unlocking, even on failure.
        reclaimed.emplace_back(std::move(item.source));
        reclaimed.emplace_back(std::move(item.persistent));
        reclaimed.emplace_back(std::move(item.scratch));
        reclaimed.emplace_back(std::move(item.table_cpu));
        reclaimed.emplace_back(std::move(item.table_gpu));
        ++gpu_retired;
      }
    }

    // Only called after the thread has exited and stream completion was
    // positively established. Failed/timeout shutdowns retain this storage.
    void destroy_resources() {
      for (auto& item : jobs) {
        item->release_tensors();
        if (item->inputs_ready) cudaEventDestroy(item->inputs_ready);
        if (item->grouping_ready) cudaEventDestroy(item->grouping_ready);
        if (item->done) cudaEventDestroy(item->done);
        item->inputs_ready = item->grouping_ready = item->done = nullptr;
      }
      if (status_event) cudaEventDestroy(status_event);
      if (status_stream) cudaStreamDestroy(status_stream);
      if (status_headers) cudaFreeHost(status_headers);
      status_event = nullptr;
      status_stream = nullptr;
      status_headers = nullptr;
      descriptor_owner.reset();
      if (payloads) cudaFreeHost(payloads);
      if (device_patches) cudaFree(device_patches);
      if (stream) cudaStreamDestroy(stream);
      payloads = nullptr;
      device_patches = nullptr;
      stream = nullptr;
    }
  };

 public:
  WritebackWorker(std::shared_ptr<WorkerLru> lru, int64_t device,
                  int64_t capacity = 32, int64_t fetch_landed_addr = 0)
      : fetch_landed_spin_(
            fetch_landed_addr == 0
                ? nullptr
                : reinterpret_cast<FetchLandedSpinFn>(fetch_landed_addr)) {
    TORCH_CHECK(lru != nullptr, "WritebackWorker requires an LRU");
    TORCH_CHECK(device >= 0 && device <= std::numeric_limits<int>::max(),
                "invalid writeback device");
    TORCH_CHECK(capacity > 0 && capacity <= 4096,
                "writeback capacity must be in [1, 4096]");
    state_ = std::make_unique<State>(lru, static_cast<int>(device));
    State& s = *state_;
    s.fetch_landed_spin = fetch_landed_spin_;
    c10::cuda::CUDAGuard guard(s.device);
    Descriptor* warm = nullptr;
    try {
      // Defaults to the device's highest priority so a staged copy does not
      // queue behind the model's long kernels; 0 keeps the default priority.
      const char* priority_env =
          std::getenv("UNIFIED_KV_WRITEBACK_HIGH_PRIORITY");
      TORCH_CHECK(priority_env == nullptr ||
                      std::strcmp(priority_env, "0") == 0 ||
                      std::strcmp(priority_env, "1") == 0,
                  "UNIFIED_KV_WRITEBACK_HIGH_PRIORITY must be 0 or 1");
      if (priority_env == nullptr || std::strcmp(priority_env, "1") == 0) {
        int least_priority = 0, greatest_priority = 0;
        ukv_writeback::check_cuda(cudaDeviceGetStreamPriorityRange(
            &least_priority, &greatest_priority));
        ukv_writeback::check_cuda(cudaStreamCreateWithPriority(
            &s.stream, cudaStreamNonBlocking, greatest_priority));
        if (writeback_edge_trace_enabled()) {
          std::fprintf(stderr, "ukv-edge stream_priority=%d range=[%d,%d]\n",
                       greatest_priority, greatest_priority, least_priority);
        }
      } else {
        ukv_writeback::check_cuda(
            cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
      }
      ukv_writeback::check_cuda(cudaMallocHost(
          reinterpret_cast<void**>(&s.payloads), sizeof(Payload) * capacity));
      std::memset(s.payloads, 0, sizeof(Payload) * capacity);
      ukv_writeback::check_cuda(
          cudaMalloc(reinterpret_cast<void**>(&s.device_patches),
                     sizeof(WritebackPatch) * kMaxEntries * 2 * capacity));
      s.jobs.reserve(capacity);
      for (int64_t i = 0; i < capacity; ++i) {
        s.jobs.push_back(std::make_unique<Job>());
        Job& item = *s.jobs.back();
        item.payload = s.payloads + i;
        item.device_patches = s.device_patches + i * kMaxEntries * 2;
        ukv_writeback::check_cuda(cudaEventCreateWithFlags(
            &item.inputs_ready, cudaEventDisableTiming));
        ukv_writeback::check_cuda(cudaEventCreateWithFlags(
            &item.grouping_ready, cudaEventDisableTiming));
        ukv_writeback::check_cuda(
            cudaEventCreateWithFlags(&item.done, cudaEventDisableTiming));
        ukv_writeback::check_cuda(cudaEventRecord(item.inputs_ready, s.stream));
        ukv_writeback::check_cuda(cudaEventRecord(item.done, s.stream));
      }
      // Load the publication kernel and exercise the runtime before live
      // decode, where lazy module loading / allocation can synchronize streams.
      ukv_writeback::check_cuda(
          cudaMalloc(reinterpret_cast<void**>(&warm), sizeof(Descriptor)));
      ukv_writeback::publish(warm, s.payloads[0].descriptor, s.stream);
      ukv_writeback::check_cuda(cudaMemcpyAsync(
          s.device_patches, s.payloads[0].patches, sizeof(WritebackPatch),
          cudaMemcpyHostToDevice, s.stream));
      ukv_writeback_patch_kernel<<<1, 1, 0, s.stream>>>(
          reinterpret_cast<int32_t*>(warm), s.device_patches, 1);
      ukv_writeback::check_cuda(cudaGetLastError());
      ukv_writeback::check_cuda(cudaMemcpy2DAsync(
          warm->entries, sizeof(ukv_writeback::WritebackEntry),
          warm->entries + 2, sizeof(ukv_writeback::WritebackEntry),
          sizeof(ukv_writeback::WritebackEntry), 1, cudaMemcpyDeviceToDevice,
          s.stream));
      ukv_writeback::check_cuda(cudaStreamSynchronize(s.stream));
      ukv_writeback::check_cuda(cudaFree(warm));
      warm = nullptr;
      s.thread = std::thread([state = &s] { run(*state); });
    } catch (...) {
      if (s.stream) cudaStreamSynchronize(s.stream);
      if (warm) cudaFree(warm);
      s.destroy_resources();
      throw;
    }
  }

  ~WritebackWorker() {
    if (!state_) return;
    auto finish = [this] {
      try {
        close(30.0);
      } catch (...) {
        State& s = *state_;
        std::unique_lock<std::mutex> lock(s.mutex);
        s.accepting = false;
        s.stopping = true;
        s.native_abort = true;
        s.paused = false;
        s.cv.notify_all();
        const bool exited = s.cv.wait_until(lock, deadline_after(1.0),
                                            [&] { return s.exited; });
        lock.unlock();
        if (exited && s.thread.joinable()) s.thread.join();
        // No remote-stop proof, fault, or timeout: quarantine all native
        // owners. The thread captures State, not this, and State also owns the
        // LRU.
        if (!s.closed) (void)state_.release();
      }
    };
    if (PyGILState_Check()) {
      PyThreadState* thread_state = PyEval_SaveThread();
      finish();
      PyEval_RestoreThread(thread_state);
    } else {
      finish();
    }
  }

  void bind_ledger(std::shared_ptr<WritebackLedger> ledger,
                   const at::Tensor& descriptor_tensor) {
    TORCH_CHECK(ledger, "bind_ledger requires a ledger");
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    std::lock_guard<std::mutex> lock(s.mutex);
    s.check_failure();
    TORCH_CHECK(s.accepting && s.submitted == 0 && !s.ledger,
                "bind_ledger must precede every submission and is single-use");
    std::lock_guard<std::mutex> ledger_lock(ledger->mutex_);
    ledger->check_accepting();
    TORCH_CHECK(!ledger->bound_ && ledger->tasks_.empty() &&
                    ledger->next_ticket_ == 0 && ledger->ready_,
                "binding requires an unused READY ledger");
    validate_cache(ledger->scratch_, "scratch_cache", s.device);
    TORCH_CHECK(
        descriptor_tensor.defined() && descriptor_tensor.is_cuda() &&
            descriptor_tensor.get_device() == s.device &&
            descriptor_tensor.is_contiguous() &&
            reinterpret_cast<int64_t>(descriptor_tensor.data_ptr()) ==
                ledger->descriptor_ptr_,
        "descriptor tensor must cover the ledger address on its device");
    // An exact size also catches a peer-fetch build with another descriptor
    // capacity, whose slot stride would silently disagree with this one.
    TORCH_CHECK(
        descriptor_tensor.nbytes() ==
            sizeof(Descriptor) * static_cast<size_t>(ledger->descriptor_slots_),
        "descriptor tensor must be ", ledger->descriptor_slots_, " slots of ",
        sizeof(Descriptor), " bytes, got ", descriptor_tensor.nbytes(),
        "; rebuild unified_kv_lru and unified_kv_peer_fetch together");
    try {
      s.status_identity.resize(ledger->descriptor_slots_);
      ukv_writeback::check_cuda(
          cudaMallocHost(reinterpret_cast<void**>(&s.status_headers),
                         sizeof(Descriptor) * s.status_identity.size()));
      ukv_writeback::check_cuda(
          cudaStreamCreateWithFlags(&s.status_stream, cudaStreamNonBlocking));
      ukv_writeback::check_cuda(
          cudaEventCreateWithFlags(&s.status_event, cudaEventDisableTiming));
    } catch (...) {
      if (s.status_event) cudaEventDestroy(s.status_event);
      if (s.status_stream) cudaStreamDestroy(s.status_stream);
      if (s.status_headers) cudaFreeHost(s.status_headers);
      s.status_event = nullptr;
      s.status_stream = nullptr;
      s.status_headers = nullptr;
      throw;
    }
    ledger->executor_thread_ = s.thread.get_id();
    ledger->bound_ = true;
    // An external from_blob tensor does not own its IPC allocation; the session
    // must separately retain that allocator until verified remote stop.
    s.descriptor_owner = descriptor_tensor;
    s.ledger = std::move(ledger);
    s.cv.notify_all();
  }

  WritebackSubmission submit_native(
      WritebackTaskSpec spec, const std::vector<AdmitPlanResult>& plans,
      const at::Tensor& table_gpu, int64_t stream,
      const std::vector<int64_t>& absolute_source_slots = {}) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    std::unique_lock<std::mutex> lock(s.mutex);
    s.check_failure();
    TORCH_CHECK(s.ledger && s.accepting,
                "native writeback worker is not accepting");
    validate_cache(spec.source_cache, "source_cache", s.device);
    validate_cache(spec.persistent_cache, "persistent_cache", s.device);
    TORCH_CHECK(spec.table_cpu.defined() && table_gpu.defined() &&
                    table_gpu.is_cuda() && table_gpu.get_device() == s.device &&
                    table_gpu.scalar_type() == at::kInt &&
                    table_gpu.dim() == 2 &&
                    table_gpu.sizes() == spec.table_cpu.sizes() &&
                    table_gpu.stride(0) > 0 && table_gpu.stride(1) > 0,
                "native writeback requires matching CPU/CUDA int32 tables");
    Job* available = nullptr;
    for (auto& item : s.jobs) {
      if (item->native_phase == NativePhase::free) {
        available = item.get();
        break;
      }
    }
    auto submission = s.ledger->try_submit(spec, &plans, absolute_source_slots,
                                           table_gpu, available != nullptr);
    if (submission.status != "accepted") return submission;
    Job& item = *available;
    item.native_ticket = submission.ticket;
    item.source = spec.source_cache;
    item.persistent = spec.persistent_cache;
    item.scratch = s.ledger->scratch_;
    item.control_ptr = spec.control_ptr;
    item.fetch_seq = spec.fetch_seq;
    item.table_cpu = spec.table_cpu;
    item.table_gpu = table_gpu;
    if (writeback_edge_trace_enabled()) {
      item.edge_trace_layer = spec.layer_name;
    }
    item.done_recorded = false;
    item.input_recorded = false;
    item.native_host_pending = false;
    item.native_gpu_done = false;
    item.native_started = false;
    item.native_planning = false;
    item.plan_delivered = item.plan_processed = false;
    item.grouping_retired = item.grouping_recorded = false;
    item.plan_error = nullptr;
    item.native_phase = NativePhase::held;
    try {
      ukv_writeback::check_cuda(cudaEventRecord(
          item.inputs_ready, reinterpret_cast<cudaStream_t>(stream)));
      if (writeback_edge_trace_enabled()) {
        std::fprintf(stderr,
                     "ukv-edge arm ns=%lld ticket=%lld:%lld layer=%s "
                     "event=%p stream=%p kind=direct\n",
                     static_cast<long long>(now_ns()),
                     static_cast<long long>(submission.ticket.incarnation),
                     static_cast<long long>(submission.ticket.sequence),
                     item.edge_trace_layer.c_str(),
                     static_cast<void*>(item.inputs_ready),
                     reinterpret_cast<void*>(stream));
      }
      item.input_recorded = true;
      item.native_phase = NativePhase::queued;
      ++s.submitted;
    } catch (...) {
      latch_native_failure(s, submission.ticket, std::current_exception());
      s.cv.notify_all();
      throw;
    }
    s.cv.notify_all();
    return submission;
  }

  void arm_native(WritebackTicket ticket, int64_t stream) {
    State& s = *state_;
    // Same shape as register_plan: this call's wall time is not something the
    // profiler can name. It takes two locks, and the interesting question is
    // which of them the caller is parked on, so time the two separately.
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    c10::cuda::CUDAGuard guard(s.device);
    const int64_t t_guard = trace ? now_ns() : 0;
    std::lock_guard<std::mutex> lock(s.mutex);
    TraceLockOwner owner(s.mutex_owner, s.mutex_owner_tid, "arm_native");
    const int64_t t_locked = trace ? now_ns() : 0;
    s.check_failure();
    TORCH_CHECK(s.ledger && s.accepting,
                "native writeback worker is not accepting");
    Job& item = native_job(s, ticket);
    TORCH_CHECK(item.native_planning &&
                    item.native_phase == NativePhase::waiting &&
                    !item.input_recorded,
                "task already armed, cancelled or started");
    int64_t t_recorded = 0, t_ledger = 0;
    try {
      ukv_writeback::check_cuda(cudaEventRecord(
          item.inputs_ready, reinterpret_cast<cudaStream_t>(stream)));
      if (writeback_edge_trace_enabled()) {
        std::fprintf(stderr,
                     "ukv-edge arm ns=%lld ticket=%lld:%lld layer=%s "
                     "event=%p stream=%p\n",
                     static_cast<long long>(now_ns()),
                     static_cast<long long>(ticket.incarnation),
                     static_cast<long long>(ticket.sequence),
                     item.edge_trace_layer.c_str(),
                     static_cast<void*>(item.inputs_ready),
                     reinterpret_cast<void*>(stream));
      }
      if (trace) t_recorded = now_ns();
      item.input_recorded = true;
      std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
      if (trace) t_ledger = now_ns();
      s.ledger->task(ticket).armed = true;
      if (item.plan_processed) item.native_phase = NativePhase::queued;
    } catch (...) {
      item.native_phase = NativePhase::held;
      latch_native_failure(s, ticket, std::current_exception());
      throw;
    }
    const int64_t t_notify = trace ? now_ns() : 0;
    s.cv.notify_all();
    if (trace) {
      const int64_t t_end = now_ns();
      static thread_local PhaseStats s_guard, s_lock, s_pre, s_ledger, s_notify,
          s_hold, s_total;
      s_total.add(t_end - t_enter);
      s_guard.add(t_guard - t_enter);
      s_lock.add(t_locked - t_guard);
      s_pre.add(t_recorded - t_locked);
      s_ledger.add(t_ledger - t_recorded);
      s_notify.add(t_end - t_notify);
      s_hold.add(t_end - t_locked);
      if (t_end - t_locked >= 1000000) {
        std::fprintf(stderr,
                     "ukv-admission state_holder: dev=%d path=arm_native "
                     "tid=%lld hold=%.3fms ns=%lld\n",
                     s.device, static_cast<long long>(syscall(SYS_gettid)),
                     (t_end - t_locked) / 1e6,
                     static_cast<long long>(t_locked));
      }
      if (s_total.count % kTraceEvery == 0) {
        // Per-segment p99, not p50: arm is bimodal (most calls are ~3 us, the
        // tail is 1-2 ms), so a p50 per segment hides exactly the calls we
        // want to attribute.
        std::fprintf(
            stderr,
            "ukv-admission arm_native: n=%lld total_p50=%.3fms p99=%.3f "
            "max=%.3f | p99: guard=%.3f worker_lock=%.3f to_record=%.3f "
            "ledger_lock=%.3f notify=%.3f | max: guard=%.3f "
            "worker_lock=%.3f to_record=%.3f ledger_lock=%.3f "
            "notify=%.3f | hold_p99=%.3f hold_max=%.3f\n",
            static_cast<long long>(s_total.count), s_total.p50_ms(),
            s_total.p99_ms(), s_total.max_ms(), s_guard.p99_ms(),
            s_lock.p99_ms(), s_pre.p99_ms(), s_ledger.p99_ms(),
            s_notify.p99_ms(), s_guard.max_ms(), s_lock.max_ms(),
            s_pre.max_ms(), s_ledger.max_ms(), s_notify.max_ms(),
            s_hold.p99_ms(), s_hold.max_ms());
        for (PhaseStats* stat : {&s_guard, &s_lock, &s_pre, &s_ledger,
                                 &s_notify, &s_hold, &s_total}) {
          stat->reset_window();
        }
      }
    }
  }

  void cancel_native(WritebackTicket ticket,
                     std::optional<int64_t> retirement_stream = std::nullopt) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(s.ledger, "cancel_native requires a bound ledger");
    const auto state = s.ledger->task_state(ticket);
    if (state.at("cancelled") && state.at("inputs_retired")) return;
    Job& item = native_job(s, ticket);
    if (state.at("cancelled") && item.input_recorded) return;
    TORCH_CHECK(
        item.native_phase == NativePhase::queued ||
            item.native_phase == NativePhase::waiting ||
            item.native_phase == NativePhase::cancelled ||
            (item.native_phase == NativePhase::held && !item.native_started),
        "cannot cancel started writeback");
    const bool failed = item.native_phase == NativePhase::held;
    if (!item.input_recorded) {
      TORCH_CHECK(
          retirement_stream.has_value(),
          "unarmed cancellation requires an attention retirement stream");
      try {
        ukv_writeback::check_cuda(cudaEventRecord(
            item.inputs_ready,
            reinterpret_cast<cudaStream_t>(*retirement_stream)));
        item.input_recorded = true;
      } catch (...) {
        item.native_phase = NativePhase::held;
        latch_native_failure(s, ticket, std::current_exception());
        throw;
      }
    }
    {
      std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
      s.ledger->cancel_locked(s.ledger->task(ticket));
    }
    item.native_phase = failed ? NativePhase::held : NativePhase::cancelled;
    s.cv.notify_all();
  }

  void wait_native(WritebackTicket ticket,
                   const std::string& phase = "terminal",
                   double timeout_s = 30.0) {
    TORCH_CHECK(phase == "terminal" || phase == "host_enqueued" ||
                    phase == "gpu_retired" || phase == "ack" ||
                    phase == "plan_ready" || phase == "plan_delivered" ||
                    phase == "grouping_retired" || phase == "armed" ||
                    phase == "inputs_retired",
                "unknown native writeback wait phase");
    State& s = *state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    TORCH_CHECK(s.ledger, "wait_native requires a bound ledger");
    // Same units as the reference coordinator (see
    // PendingRemapCoordinator.drain): a call that has to block is one bounded
    // wait even if it then times out, while a call that finds the phase already
    // reached is not a wait at all. Recorded under the worker lock, keeping the
    // worker->ledger order close() already establishes. Announces, for as long
    // as it is alive, that this thread is parked on a phase only the executor
    // loop publishes. The loop polls at the floor while the count is nonzero,
    // and the notify hands it the first look now rather than leaving it to
    // finish the sleep it is already inside -- the answer is often already
    // sitting in a header snapshot it has taken but not yet read.
    //
    // Scoped rather than the bare ++/-- used for capacity_waiters below: those
    // waits carry no predicate and cannot throw out of the wait, whereas this
    // one's predicate reaches task(), which validates the ticket. A leaked
    // count would pin the loop to its floor for the life of the process.
    struct BlockedOnPhase {
      State* s = nullptr;
      BlockedOnPhase(State& state, int64_t floor_us) {
        if (floor_us <= 0) return;
        s = &state;
        ++s->phase_waiters;
        s->poll_period_us = floor_us;
        s->cv.notify_all();
      }
      ~BlockedOnPhase() {
        if (s != nullptr) --s->phase_waiters;
      }
      BlockedOnPhase(const BlockedOnPhase&) = delete;
      BlockedOnPhase& operator=(const BlockedOnPhase&) = delete;
    };

    const bool already = s.ledger->phase_reached(ticket, phase);
    // Resolve the knob before touching any state: a malformed value throws,
    // and a throw from the guard's constructor would strand the count it had
    // already taken.
    const int64_t floor_us = already ? 0 : writeback_poll_floor_us();
    const auto started = Clock::now();
    const auto deadline = deadline_after(timeout_s);
    const BlockedOnPhase announced(s, floor_us);
    const bool signalled = s.cv.wait_until(lock, deadline, [&] {
      return s.ledger->phase_reached(ticket, phase) || s.failure || s.exited;
    });
    if (!already) {
      const int64_t waited_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                               started)
              .count();
      s.ledger->record_bounded_wait(waited_ns);
      if (writeback_wait_trace()) {
        // Benefit and cost on one line: how long the barrier actually cost,
        // against how many header snapshots the loop issued to shorten it and
        // which cadence it was running. The cadence also proves which arm ran,
        // which is the defence against a knob that never took effect.
        //
        // Kept per phase, because the phases have different publishers and
        // pooling them would report a mixture under whichever name happened to
        // reach the reporting interval. Keyed by device as well because the
        // stderr of all four ranks lands in one file with no rank prefix --
        // this fprintf bypasses the per-worker log decoration, which only
        // wraps Python logging.
        struct WaitTrace {
          PhaseStats stats;
          int64_t snapshots_at_report = 0;
        };
        static std::map<std::string, WaitTrace> by_phase;
        WaitTrace& entry = by_phase[phase];
        entry.stats.add(waited_ns);
        if (entry.stats.count % kWaitTraceEvery == 0) {
          std::fprintf(stderr,
                       "ukv-writeback wait dev=%d phase=%s: n=%lld p50=%.3fms "
                       "p99=%.3fms max=%.3fms | snapshots=%lld period_us=%lld "
                       "floor_us=%lld\n",
                       s.device, phase.c_str(),
                       static_cast<long long>(entry.stats.count),
                       entry.stats.p50_ms(), entry.stats.p99_ms(),
                       entry.stats.max_ms(),
                       static_cast<long long>(s.status_issued -
                                              entry.snapshots_at_report),
                       static_cast<long long>(s.poll_period_us),
                       static_cast<long long>(floor_us));
          entry.snapshots_at_report = s.status_issued;
          entry.stats.reset_window();
        }
      }
    }
    TORCH_CHECK(signalled, "WritebackWorker timed out waiting for native ",
                phase);
    // A successfully completed prefix remains observable after a later fault.
    if (s.ledger->phase_reached(ticket, phase)) return;
    s.check_failure();
    TORCH_CHECK(false, "native writeback stopped before requested phase");
  }

  // Blocks the caller until both readers of the staging partition this task
  // owns are done with it: the host-side copy thread (inputs_retired) and the
  // GPU copy stream (gpu_retired). The caller is the model thread, and the
  // call site is the boundary where a later fetch re-claims that partition.
  void wait_staging_both_readers_done(WritebackTicket ticket,
                                      double timeout_s = 30.0) {
    const auto deadline = deadline_after(timeout_s);
    const auto remaining = [&] {
      return std::max(
          0.0, std::chrono::duration<double>(deadline - Clock::now()).count());
    };
    wait_native(ticket, "inputs_retired", remaining());
    {
      State& s = *state_;
      std::lock_guard<std::mutex> lock(s.mutex);
      TORCH_CHECK(s.ledger,
                  "wait_staging_both_readers_done requires a bound ledger");
      std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
      const auto& item = s.ledger->task(ticket);
      if (item.batch.cancelled) return;
      TORCH_CHECK(item.armed, "native writeback task still needs arm");
    }
    wait_native(ticket, "gpu_retired", remaining());
  }

  // Device-ordered counterpart of wait_staging_both_readers_done. Once the
  // executor has enqueued the task (host_enqueued: planning, the host table
  // patch and the copy launch are done), the only remaining staging readers
  // are the copies on the executor stream, all before `done`. `stream` is
  // made to wait on `done` instead of blocking the caller until it lands.
  // Returns false, leaving the host wait to the caller, for a cancelled or
  // failed task.
  bool order_staging_reuse_on_stream(WritebackTicket ticket, int64_t stream,
                                     double timeout_s = 30.0) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    {
      std::lock_guard<std::mutex> lock(s.mutex);
      TORCH_CHECK(s.ledger,
                  "order_staging_reuse_on_stream requires a bound ledger");
      std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
      const auto& item = s.ledger->task(ticket);
      if (item.batch.cancelled || item.failed) return false;
      if (item.gpu_retired) return true;
      TORCH_CHECK(item.armed, "native writeback task still needs arm");
    }
    wait_native(ticket, "host_enqueued", timeout_s);
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.failure) return false;
    std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
    auto& item = s.ledger->task(ticket);
    if (item.batch.cancelled || item.failed) return false;
    if (item.gpu_retired) return true;
    // Not yet GPU-retired, so the slot still holds this task and `done` still
    // carries its recording: only the executor recycles slots, under s.mutex.
    Job& job = native_job(s, ticket);
    if (!job.native_started || !job.done_recorded) return false;
    ukv_writeback::check_cuda(cudaStreamWaitEvent(
        reinterpret_cast<cudaStream_t>(stream), job.done, 0));
    item.staging_fenced = true;
    return true;
  }

  void wait_native_holding_gil_for_test(WritebackTicket ticket,
                                        const std::string& phase = "terminal",
                                        double timeout_s = 30.0) {
    pause_for_test(false);
    wait_native(ticket, phase, timeout_s);
  }

  int64_t submit(
      const at::Tensor& source_cache, const at::Tensor& persistent_cache,
      const at::Tensor& scratch_cache, const std::vector<RemapEntry>& remaps,
      const std::vector<int64_t>& source_slots,
      const std::vector<int64_t>& scratch_slots,
      const std::vector<int64_t>& access_steps,
      const std::vector<int64_t>& row_indices, const at::Tensor& table_cpu,
      const at::Tensor& table_gpu, const std::vector<int64_t>& row_lens,
      const std::vector<std::array<int64_t, 5>>& entries,
      int64_t descriptor_ptr, int64_t descriptor_slots, int64_t descriptor_slot,
      int64_t layer_index, int64_t required_fetch_seq, int64_t writeback_seq,
      int64_t stream) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    std::vector<at::Tensor> reclaimed;
    reclaimed.reserve(s.jobs.size() * 5);
    std::unique_lock<std::mutex> lock(s.mutex);
    s.check_failure();
    TORCH_CHECK(!s.ledger, "bound writeback worker requires submit_native");
    TORCH_CHECK(s.accepting, "WritebackWorker is closed to submissions");
    const size_t n = remaps.size();
    TORCH_CHECK(n <= kMaxEntries && source_slots.size() == n &&
                    scratch_slots.size() == n && access_steps.size() == n &&
                    row_indices.size() == n && entries.size() == n,
                "writeback arrays must have equal lengths <= ", kMaxEntries);
    Descriptor descriptor{};
    if (n != 0) {
      validate_cache(source_cache, "source_cache", s.device);
      validate_cache(persistent_cache, "persistent_cache", s.device);
      validate_cache(scratch_cache, "scratch_cache", s.device);
      TORCH_CHECK(
          source_cache.scalar_type() == persistent_cache.scalar_type() &&
              scratch_cache.scalar_type() == persistent_cache.scalar_type(),
          "writeback cache dtypes must match");
      TORCH_CHECK(
          source_cache.sizes().slice(1) == persistent_cache.sizes().slice(1) &&
              scratch_cache.sizes().slice(1) ==
                  persistent_cache.sizes().slice(1),
          "writeback cache page shapes must match");
      ukv_writeback::validate_descriptor(descriptor_ptr, descriptor_slots,
                                         descriptor_slot, layer_index,
                                         required_fetch_seq, writeback_seq);
      TORCH_CHECK(table_cpu.is_cpu() && table_cpu.scalar_type() == at::kInt &&
                      table_cpu.dim() == 2 && table_gpu.is_cuda() &&
                      table_gpu.get_device() == s.device &&
                      table_gpu.scalar_type() == at::kInt &&
                      table_gpu.dim() == 2 &&
                      table_gpu.sizes() == table_cpu.sizes(),
                  "writeback tables must be matching CPU/CUDA int32 matrices");
      TORCH_CHECK(row_lens.size() == static_cast<size_t>(table_cpu.size(0)),
                  "row_lens must cover every table row");
      for (int64_t len : row_lens) {
        TORCH_CHECK(len >= 0 && len <= table_cpu.size(1),
                    "writeback row length out of range");
      }
      for (const at::Tensor* table : {&table_cpu, &table_gpu}) {
        TORCH_CHECK(table->stride(0) > 0 && table->stride(1) > 0,
                    "writeback tables require positive strides");
      }
      descriptor.entry_count = static_cast<uint32_t>(n);
      descriptor.layer_index = static_cast<uint32_t>(layer_index);
      descriptor.required_fetch_seq = static_cast<uint64_t>(required_fetch_seq);
      descriptor.writeback_seq = static_cast<uint64_t>(writeback_seq);
      for (size_t i = 0; i < n; ++i) {
        const RemapEntry& r = remaps[i];
        TORCH_CHECK(r.group_idx == remaps[0].group_idx &&
                        r.layer_name == remaps[0].layer_name,
                    "one writeback job must belong to one layer and group");
        TORCH_CHECK(
            source_slots[i] >= 0 && source_slots[i] < source_cache.size(0) &&
                scratch_slots[i] >= 0 &&
                scratch_slots[i] < scratch_cache.size(0) &&
                r.target_block_id >= 0 &&
                r.target_block_id < persistent_cache.size(0) &&
                r.target_block_id <= std::numeric_limits<int32_t>::max(),
            "writeback cache slot out of range");
        TORCH_CHECK(r.victim_logical_page_id >= 0 && r.logical_page_id >= 0 &&
                        r.victim_logical_page_id != r.logical_page_id,
                    "invalid writeback logical pages");
        TORCH_CHECK(entries[i][1] == r.request_generation &&
                        entries[i][2] == r.victim_logical_page_id &&
                        entries[i][3] == r.logical_page_id &&
                        entries[i][4] == scratch_slots[i],
                    "writeback entry does not match its remap");
        descriptor.entries[i] = ukv_writeback::make_entry(entries[i].data());
        const int64_t row = row_indices[i];
        TORCH_CHECK(row >= -1 && row < table_cpu.size(0),
                    "writeback row index out of range");
        if (row >= 0) {
          TORCH_CHECK(r.victim_logical_page_id < row_lens[row] &&
                          r.logical_page_id < row_lens[row],
                      "writeback logical page exceeds row length");
        }
        for (size_t j = 0; j < i; ++j) {
          TORCH_CHECK(scratch_slots[j] != scratch_slots[i],
                      "writeback scratch slots must be distinct");
        }
      }
    }
    const auto deadline = deadline_after(30.0);
    while (s.submitted - s.gpu_retired >= static_cast<int64_t>(s.jobs.size())) {
      try {
        s.retire(reclaimed);
      } catch (...) {
        s.failure = std::current_exception();
        s.accepting = false;
        s.stopping = true;
        s.cv.notify_all();
        throw;
      }
      s.check_failure();
      TORCH_CHECK(s.accepting, "WritebackWorker is closed to submissions");
      if (s.submitted - s.gpu_retired < static_cast<int64_t>(s.jobs.size()))
        break;
      TORCH_CHECK(Clock::now() < deadline,
                  "WritebackWorker capacity wait timed out");
      ++s.capacity_waiters;
      s.cv.notify_all();
      s.cv.wait_until(
          lock,
          std::min(deadline, Clock::now() + std::chrono::milliseconds(1)));
      --s.capacity_waiters;
    }
    // Closing can retire every slot while a capacity waiter releases the lock.
    s.check_failure();
    TORCH_CHECK(s.accepting, "WritebackWorker is closed to submissions");
    const int64_t ticket = s.submitted + 1;
    Job& item = s.job(ticket);
    item.source = source_cache;
    item.persistent = persistent_cache;
    item.scratch = scratch_cache;
    item.table_cpu = table_cpu;
    item.table_gpu = table_gpu;
    item.remaps = remaps;
    item.source_slots = source_slots;
    item.scratch_slots = scratch_slots;
    item.access_steps = access_steps;
    item.row_indices = row_indices;
    item.row_lens = row_lens;
    item.payload->descriptor = descriptor;
    item.destination = n == 0 ? nullptr
                              : reinterpret_cast<Descriptor*>(descriptor_ptr) +
                                    descriptor_slot;
    item.ticket = ticket;
    try {
      ukv_writeback::check_cuda(cudaEventRecord(
          item.inputs_ready, reinterpret_cast<cudaStream_t>(stream)));
    } catch (...) {
      s.failure = std::current_exception();
      s.accepting = false;
      s.stopping = true;
      s.cv.notify_all();
      throw;
    }
    s.submitted = ticket;
    s.cv.notify_all();
    return ticket;
  }

  void drain(int64_t ticket = 0, double timeout_s = 30.0) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    std::vector<at::Tensor> reclaimed;
    reclaimed.reserve(s.jobs.size() * 5);
    std::unique_lock<std::mutex> lock(s.mutex);
    TORCH_CHECK(!s.ledger, "bound writeback worker requires wait_native");
    wait_host(s, lock, ticket, deadline_after(timeout_s));
    try {
      s.retire(reclaimed);
    } catch (...) {
      s.failure = std::current_exception();
      s.accepting = false;
      s.stopping = true;
      s.cv.notify_all();
      throw;
    }
  }

  void wait_on_stream(int64_t stream, int64_t ticket = 0,
                      double timeout_s = 30.0) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    std::vector<at::Tensor> reclaimed;
    reclaimed.reserve(s.jobs.size() * 5);
    std::unique_lock<std::mutex> lock(s.mutex);
    TORCH_CHECK(!s.ledger, "bound writeback worker requires wait_native");
    ticket = wait_host(s, lock, ticket, deadline_after(timeout_s));
    // Keep the slot locked until the wait captures this event's recording.
    // A later re-record cannot change an already enqueued stream wait.
    try {
      s.retire(reclaimed);
      if (ticket <= s.gpu_retired) return;
      ukv_writeback::check_cuda(cudaStreamWaitEvent(
          reinterpret_cast<cudaStream_t>(stream), s.job(ticket).done, 0));
    } catch (...) {
      s.failure = std::current_exception();
      s.accepting = false;
      s.stopping = true;
      s.cv.notify_all();
      throw;
    }
  }

  std::vector<int64_t> completed() {
    State& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(!s.ledger, "bound writeback results belong to its ledger");
    // Preserve successful results even if the next job failed. The wait and
    // submit APIs deliver the failure after callers can replay this prefix.
    std::vector<int64_t> result;
    result.reserve(static_cast<size_t>(s.host_done - s.consumed));
    for (int64_t i = s.consumed + 1; i <= s.host_done; ++i) result.push_back(i);
    s.consumed = s.host_done;
    return result;
  }

  int64_t last_submitted() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->submitted;
  }

  void close(double timeout_s = 30.0, bool remote_stopped = false) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    const auto deadline = deadline_after(timeout_s);
    at::Tensor reclaimed_scratch;
    std::unique_lock<std::mutex> lock(s.mutex);
    TORCH_CHECK(s.cv.wait_until(lock, deadline, [&] { return !s.joining; }),
                "WritebackWorker close timed out behind another closer");
    if (s.closed) {
      s.check_failure();
      return;
    }
    s.accepting = false;
    TORCH_CHECK(!s.ledger || remote_stopped,
                "native writeback close requires verified remote stop");
    // Own the entire close operation, including the wait that releases mutex.
    s.joining = true;
    try {
      s.stopping = true;
      s.paused = false;
      s.pause_status_apply = false;
      s.pause_gpu_retirement = false;
      s.pause_host_completion = false;
      s.cv.notify_all();
      TORCH_CHECK(s.cv.wait_until(lock, deadline, [&] { return s.exited; }),
                  "WritebackWorker close timed out waiting for host work");
      lock.unlock();
      // Exit is established before joining; no mutex or GIL is held here.
      if (s.thread.joinable()) s.thread.join();
      lock.lock();
      for (;;) {
        const cudaError_t local = cudaStreamQuery(s.stream);
        const cudaError_t status =
            s.status_stream ? cudaStreamQuery(s.status_stream) : cudaSuccess;
        if (local == cudaSuccess && status == cudaSuccess) break;
        if (local != cudaErrorNotReady) ukv_writeback::check_cuda(local);
        if (status != cudaErrorNotReady) ukv_writeback::check_cuda(status);
        TORCH_CHECK(
            Clock::now() < deadline,
            "WritebackWorker close timed out waiting for GPU retirement");
        s.cv.wait_until(
            lock,
            std::min(deadline, Clock::now() + std::chrono::milliseconds(1)));
      }
      // Faulted ledgers may retain resources, but this proves the executor and
      // both DMA streams no longer touch an externally owned IPC allocation.
      for (const auto& item : s.jobs) {
        TORCH_CHECK(!item->native_planning ||
                        item->native_phase == NativePhase::free ||
                        item->native_gpu_done,
                    "native planner or attention inputs are not retired");
      }
      s.local_quiescent = true;
      if (!s.ledger) s.gpu_retired = s.host_done;
      if (s.ledger) {
        s.check_failure();
        std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
        TORCH_CHECK(s.ledger->tasks_.empty(),
                    "native writeback close has in-flight work or replay");
        reclaimed_scratch = std::move(s.ledger->scratch_);
        s.ledger->descriptor_ptr_ = 0;
        s.ledger->accepting_ = false;
        s.ledger->ready_ = false;
        s.ledger->closed_ = true;
      }
      // Last-reference destruction must not hold a mutex needed by a GIL owner.
      lock.unlock();
      s.destroy_resources();
      lock.lock();
      s.closed = true;
      s.joining = false;
      s.cv.notify_all();
      s.check_failure();
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      s.joining = false;
      s.cv.notify_all();
      throw;
    }
  }

  bool local_quiescent() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->local_quiescent;
  }

  bool closed() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->closed;
  }

  void pause_for_test(bool paused) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->paused = paused;
    state_->cv.notify_all();
  }

  void set_delays_for_test(int64_t before_process_ms,
                           int64_t before_record_ms) {
    TORCH_CHECK(before_process_ms >= 0 && before_process_ms <= 30000 &&
                    before_record_ms >= 0 && before_record_ms <= 30000,
                "test delays must be in [0, 30000] milliseconds");
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->before_process_ms = before_process_ms;
    state_->before_record_ms = before_record_ms;
  }

  void fail_before_publish_for_test(bool fail) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->fail_before_publish = fail;
  }

  void fail_before_process_for_test(bool fail) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->fail_before_process = fail;
  }

  void fail_after_publish_for_test(bool fail) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->fail_after_publish = fail;
  }

  void pause_status_apply_for_test(bool paused) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->pause_status_apply = paused;
    state_->cv.notify_all();
  }

  void pause_gpu_retirement_for_test(bool paused) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->pause_gpu_retirement = paused;
    state_->cv.notify_all();
  }

  void pause_host_completion_for_test(bool paused) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->pause_host_completion = paused;
    state_->cv.notify_all();
  }

  int64_t wait_status_snapshot_for_test(int64_t after = 0,
                                        double timeout_s = 5.0) {
    State& s = *state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    TORCH_CHECK(s.ledger, "status snapshots require a bound ledger");
    TORCH_CHECK(s.cv.wait_until(lock, deadline_after(timeout_s),
                                [&] {
                                  return s.status_completed > after ||
                                         s.failure || s.exited;
                                }),
                "WritebackWorker timed out waiting for a status snapshot");
    s.check_failure();
    TORCH_CHECK(s.status_completed > after,
                "native writeback stopped before a status snapshot");
    return s.status_completed;
  }

  void wait_capacity_waiter_for_test(double timeout_s = 5.0) {
    State& s = *state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    TORCH_CHECK(s.cv.wait_until(lock, deadline_after(timeout_s),
                                [&] { return s.capacity_waiters > 0; }),
                "WritebackWorker timed out waiting for capacity waiter");
  }

  // Deliberately bound WITHOUT gil_scoped_release. Opening the native gate
  // and waiting in this call proves the worker never needs a Python callback.
  void wait_host_done_holding_gil_for_test(int64_t ticket,
                                           double timeout_s = 30.0) {
    State& s = *state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    TORCH_CHECK(!s.ledger, "bound writeback worker requires wait_native");
    s.paused = false;
    s.cv.notify_all();
    // Observe host completion without retiring the Tensor owners under test.
    wait_host(s, lock, ticket, deadline_after(timeout_s));
  }

 private:
  static Clock::time_point deadline_after(double timeout_s) {
    TORCH_CHECK(
        std::isfinite(timeout_s) && timeout_s >= 0 && timeout_s <= 86400,
        "timeout_s must be finite and in [0, 86400]");
    return Clock::now() + std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double>(timeout_s));
  }

  static int64_t wait_host(State& s, std::unique_lock<std::mutex>& lock,
                           int64_t ticket, Clock::time_point deadline) {
    s.check_failure();
    if (ticket == 0) ticket = s.submitted;
    TORCH_CHECK(ticket >= 0 && ticket <= s.submitted,
                "invalid writeback ticket: ", ticket);
    TORCH_CHECK(
        s.cv.wait_until(lock, deadline,
                        [&] { return s.failure || s.host_done >= ticket; }),
        "WritebackWorker timed out waiting for ticket ", ticket);
    s.check_failure();
    return ticket;
  }

  static Job& native_job(State& s, WritebackTicket ticket) {
    for (auto& item : s.jobs) {
      if (item->native_phase != NativePhase::free &&
          item->native_ticket.incarnation == ticket.incarnation &&
          item->native_ticket.sequence == ticket.sequence)
        return *item;
    }
    TORCH_CHECK(false, "unknown or retired native job");
  }

  WritebackSubmission register_plan(const WritebackTaskSpec& spec,
                                    const at::Tensor& table_gpu,
                                    const std::shared_ptr<void>& owner,
                                    int64_t stream, double timeout_s,
                                    std::vector<std::vector<int64_t>>& rows,
                                    std::vector<std::vector<int64_t>>& pins,
                                    cudaEvent_t& grouping_ready) {
    State& s = *state_;
    c10::cuda::CUDAGuard guard(s.device);
    const auto deadline = deadline_after(timeout_s);
    // This call is on the model thread's per-layer critical path and its wall
    // time is not explained by anything the profiler can name: it holds the
    // executor's state mutex for its whole body, and inside that it registers
    // with the ledger and hands out a copy of every request's block row and
    // pin list. Time the three separately so the next run says which one it
    // is instead of leaving it to inference.
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    std::unique_lock<std::mutex> lock(s.mutex);
    TraceLockOwner lock_owner(s.mutex_owner, s.mutex_owner_tid,
                              "register_plan");
    const int64_t t_locked = trace ? now_ns() : 0;
    s.check_failure();
    TORCH_CHECK(s.ledger && s.accepting,
                "native writeback worker is not accepting");
    TORCH_CHECK(spec.compact_slots,
                "native planner requires compact staging slots");
    validate_cache(spec.source_cache, "source_cache", s.device);
    validate_cache(spec.persistent_cache, "persistent_cache", s.device);
    TORCH_CHECK(spec.table_cpu.defined() && table_gpu.defined() &&
                    table_gpu.is_cuda() && table_gpu.get_device() == s.device &&
                    table_gpu.scalar_type() == at::kInt &&
                    table_gpu.dim() == 2 &&
                    table_gpu.sizes() == spec.table_cpu.sizes() &&
                    table_gpu.stride(0) > 0 && table_gpu.stride(1) > 0,
                "native writeback requires matching CPU/CUDA int32 tables");
    for (;;) {
      s.check_failure();
      TORCH_CHECK(s.accepting, "native writeback worker is not accepting");
      Job* available = nullptr;
      bool unarmed = false;
      for (auto& item : s.jobs) {
        if (item->native_phase == NativePhase::free)
          available = item.get();
        else if (!item->input_recorded)
          unarmed = true;
      }
      const int64_t t_before_submit = trace ? now_ns() : 0;
      auto submission = s.ledger->try_submit(spec, nullptr, {}, table_gpu,
                                             available != nullptr, true);
      const int64_t t_after_submit = trace ? now_ns() : 0;
      if (submission.status != "accepted") {
        // Never wait for replay or an arm that this very caller still owes.
        if (submission.status != "task_capacity" || unarmed || timeout_s == 0) {
          return submission;
        }
        ++s.capacity_waiters;
        s.cv.notify_all();
        if (trace) s.mutex_owner.store(nullptr, std::memory_order_release);
        const auto status = s.cv.wait_until(lock, deadline);
        if (trace)
          s.mutex_owner.store("register_plan", std::memory_order_release);
        --s.capacity_waiters;
        TORCH_CHECK(status != std::cv_status::timeout,
                    "WritebackWorker timed out waiting for native capacity");
        continue;
      }
      Job& item = *available;
      item.native_ticket = submission.ticket;
      item.source = spec.source_cache;
      item.persistent = spec.persistent_cache;
      item.scratch = s.ledger->scratch_;
      item.table_cpu = spec.table_cpu;
      item.table_gpu = table_gpu;
      if (writeback_edge_trace_enabled()) {
        item.edge_trace_layer = spec.layer_name;
        std::fprintf(stderr,
                     "ukv-edge submit ns=%lld ticket=%lld:%lld layer=%s "
                     "event=%p\n",
                     static_cast<long long>(now_ns()),
                     static_cast<long long>(submission.ticket.incarnation),
                     static_cast<long long>(submission.ticket.sequence),
                     item.edge_trace_layer.c_str(),
                     static_cast<void*>(item.inputs_ready));
      }
      item.done_recorded = item.input_recorded = false;
      item.native_host_pending = item.native_gpu_done = item.native_started =
          false;
      item.native_planning = true;
      item.plan_delivered = item.plan_processed = false;
      item.grouping_retired = item.grouping_recorded = false;
      item.plan_error = nullptr;
      item.native_plans.clear();
      item.native_phase = NativePhase::waiting;
      {
        std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
        s.ledger->task(submission.ticket).planner_owner = owner;
      }
      int64_t t_after_handout = 0;
      try {
        rows = s.ledger->block_rows(submission.ticket);
        pins = s.ledger->planning_pins(submission.ticket);
        if (trace) t_after_handout = now_ns();
        ukv_writeback::check_cuda(cudaEventRecord(
            item.grouping_ready, reinterpret_cast<cudaStream_t>(stream)));
        item.grouping_recorded = true;
        grouping_ready = item.grouping_ready;
        ++s.submitted;
      } catch (...) {
        item.native_phase = NativePhase::held;
        latch_native_failure(s, submission.ticket, std::current_exception());
        throw;
      }
      if (trace) {
        // `other` is the residual: everything between acquiring the mutex and
        // returning that none of the named segments covers. A large residual
        // means the cost is somewhere these names do not reach, which is the
        // failure mode this line exists to expose. lock_wait is only
        // meaningful on the first pass; a capacity retry re-enters the loop
        // with the mutex already held.
        static thread_local PhaseStats s_lock, s_submit, s_handout, s_hold,
            s_total;
        const int64_t t_end = now_ns();
        s_lock.add(t_locked - t_enter);
        s_submit.add(t_after_submit - t_before_submit);
        s_handout.add(t_after_handout - t_after_submit);
        s_hold.add(t_end - t_locked);
        s_total.add(t_end - t_enter);
        if (t_end - t_locked >= 1000000) {
          std::fprintf(stderr,
                       "ukv-admission state_holder: dev=%d path=register_plan "
                       "tid=%lld hold=%.3fms ns=%lld\n",
                       s.device, static_cast<long long>(syscall(SYS_gettid)),
                       (t_end - t_locked) / 1e6,
                       static_cast<long long>(t_locked));
        }
        if (s_total.count % kTraceEvery == 0) {
          const double total = s_total.p50_ms(), lock_ms = s_lock.p50_ms();
          const double submit_ms = s_submit.p50_ms();
          const double handout_ms = s_handout.p50_ms();
          std::fprintf(stderr,
                       "ukv-admission register_plan: n=%lld total_p50=%.3fms "
                       "p99=%.3f max=%.3f | lock_wait=%.3f ledger_submit=%.3f "
                       "row_handout=%.3f other=%.3f | hold_p99=%.3f "
                       "hold_max=%.3f\n",
                       static_cast<long long>(s_total.count), total,
                       s_total.p99_ms(), s_total.max_ms(), lock_ms, submit_ms,
                       handout_ms, total - lock_ms - submit_ms - handout_ms,
                       s_hold.p99_ms(), s_hold.max_ms());
          for (PhaseStats* stat :
               {&s_lock, &s_submit, &s_handout, &s_hold, &s_total}) {
            stat->reset_window();
          }
        }
      }
      s.cv.notify_all();
      return submission;
    }
  }

  void deliver_plan(WritebackTicket ticket, std::vector<AdmitPlanResult> plans,
                    bool inputs_retired, std::exception_ptr error,
                    std::shared_ptr<void> owner) {
    State& s = *state_;
    // The other candidate holder of State::mutex: the planning thread parks
    // arm_native here if this run is slow, and the plan move is pure CPU under
    // the lock. Split waiting on the lock from holding it.
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    std::lock_guard<std::mutex> lock(s.mutex);
    TraceLockOwner lock_owner(s.mutex_owner, s.mutex_owner_tid, "deliver_plan");
    const int64_t t_locked = trace ? now_ns() : 0;
    Job& item = native_job(s, ticket);
    TORCH_CHECK(item.native_planning && !item.plan_delivered,
                "native plan delivered more than once");
    // Replace the registration hold with the planner's last reference before
    // exposing completion. No TensorImpl is destroyed on the planning thread.
    {
      std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
      s.ledger->task(ticket).planner_owner = std::move(owner);
    }
    item.native_plans = std::move(plans);
    item.grouping_retired = inputs_retired;
    item.plan_error = std::move(error);
    item.plan_delivered = true;
    if (writeback_edge_trace_enabled()) {
      std::fprintf(stderr, "ukv-edge plan ns=%lld ticket=%lld:%lld layer=%s\n",
                   static_cast<long long>(now_ns()),
                   static_cast<long long>(ticket.incarnation),
                   static_cast<long long>(ticket.sequence),
                   item.edge_trace_layer.c_str());
    }
    s.cv.notify_all();
    if (trace) {
      const int64_t t_end = now_ns();
      if (t_end - t_locked >= 1000000) {
        std::fprintf(stderr,
                     "ukv-admission state_holder: dev=%d path=deliver_plan "
                     "tid=%lld hold=%.3fms ns=%lld\n",
                     s.device, static_cast<long long>(syscall(SYS_gettid)),
                     (t_end - t_locked) / 1e6,
                     static_cast<long long>(t_locked));
      }
      static thread_local PhaseStats s_wait, s_hold, s_total;
      s_wait.add(t_locked - t_enter);
      s_hold.add(t_end - t_locked);
      s_total.add(t_end - t_enter);
      if (s_total.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission deliver_plan: n=%lld | p99: lock_wait=%.3f "
                     "hold=%.3f total=%.3f | max: lock_wait=%.3f hold=%.3f "
                     "total=%.3f\n",
                     static_cast<long long>(s_total.count), s_wait.p99_ms(),
                     s_hold.p99_ms(), s_total.p99_ms(), s_wait.max_ms(),
                     s_hold.max_ms(), s_total.max_ms());
        for (PhaseStats* stat : {&s_wait, &s_hold, &s_total}) {
          stat->reset_window();
        }
      }
    }
  }

  static void validate_cache(const at::Tensor& cache, const char* name,
                             int device) {
    TORCH_CHECK(
        cache.is_cuda() && cache.get_device() == device && cache.dim() >= 2,
        name, " must be a CUDA tensor with a leading slot dimension");
    for (int64_t i = 0; i < cache.dim(); ++i) {
      TORCH_CHECK(cache.size(i) > 0 && cache.stride(i) > 0, name,
                  " must have nonempty dimensions and positive strides");
    }
  }

  // One kernel per layer. Victim pages are gathered into the writeback
  // scratch buffer, then staged pages are scattered onto those persistent
  // slots. The two directions stay ordered inside the launch (block barrier),
  // so the executor does not submit one memcpy per page.
  static void enqueue_copies(const Job& item, cudaStream_t stream) {
    const int n = static_cast<int>(item.remaps.size());
    if (n == 0) return;
    TORCH_CHECK(n <= static_cast<int>(kMaxEntries) &&
                    item.scratch_slots.size() == item.remaps.size() &&
                    item.source_slots.size() == item.remaps.size(),
                "writeback copy batch is inconsistent");
    int32_t scratch_slots[kMaxEntries];
    int32_t target_slots[kMaxEntries];
    int32_t source_slots[kMaxEntries];
    for (int i = 0; i < n; ++i) {
      const int64_t scratch_slot = item.scratch_slots[static_cast<size_t>(i)];
      const int64_t target =
          item.remaps[static_cast<size_t>(i)].target_block_id;
      const int64_t source_slot = item.source_slots[static_cast<size_t>(i)];
      TORCH_CHECK(scratch_slot >= 0 &&
                      scratch_slot <= std::numeric_limits<int32_t>::max() &&
                      target >= 0 &&
                      target <= std::numeric_limits<int32_t>::max() &&
                      source_slot >= 0 &&
                      source_slot <= std::numeric_limits<int32_t>::max(),
                  "writeback copy slot exceeds int32");
      scratch_slots[i] = static_cast<int32_t>(scratch_slot);
      target_slots[i] = static_cast<int32_t>(target);
      source_slots[i] = static_cast<int32_t>(source_slot);
    }
    ukv_enqueue_writeback_copies(item.scratch, scratch_slots, item.persistent,
                                 target_slots, item.source, source_slots, n,
                                 stream);
  }

  static void delay(State& s, int64_t milliseconds) {
    if (milliseconds == 0) return;
    std::unique_lock<std::mutex> lock(s.mutex);
    s.cv.wait_for(lock, std::chrono::milliseconds(milliseconds),
                  [&] { return s.stopping; });
  }

  static void process(State& s, Job& item, int64_t record_delay,
                      bool fail_publish, bool fail_after_publish = false) {
    char edge_range_name[192];
    const bool edge_trace = writeback_edge_trace_enabled();
    if (edge_trace) {
      std::snprintf(edge_range_name, sizeof(edge_range_name),
                    "ukv/writeback ticket=%lld:%lld layer=%s",
                    static_cast<long long>(item.native_ticket.incarnation),
                    static_cast<long long>(item.native_ticket.sequence),
                    item.edge_trace_layer.c_str());
    }
    WritebackNvtxRange range(edge_trace ? edge_range_name : "ukv/writeback");
    // The copies read the staging arena, which the peer process fills over IPC.
    // The edge they need is "this fetch landed", not "the caller's stream
    // reached the handoff point": ordering behind the latter drags them through
    // a full layer of model GPU work they share no bytes with. Prefer the
    // peer-fetch spin on our own stream, which expresses exactly that edge and
    // nothing more; fall back to the stream edge when no fetch identity was
    // supplied (test doubles, non-peer-fetch providers).
    //
    // A victim the current step reads (hot policy) is the exception: its
    // install overwrites a block that this layer's local attention may still
    // be reading, so the copies must also wait for inputs_ready, which arm
    // records on the model stream after the layer's attention.
    const bool victim_read_this_step =
        std::any_of(item.remaps.begin(), item.remaps.end(),
                    [](const RemapEntry& r) { return r.victim_selected; });
    const bool spin_on_fetch =
        s.fetch_landed_spin != nullptr && item.control_ptr != 0;
    if (spin_on_fetch) {
      if (edge_trace) {
        std::fprintf(stderr,
                     "ukv-edge wait ns=%lld ticket=%lld:%lld layer=%s "
                     "kind=fetch seq=%lld stream=%p\n",
                     static_cast<long long>(now_ns()),
                     static_cast<long long>(item.native_ticket.incarnation),
                     static_cast<long long>(item.native_ticket.sequence),
                     item.edge_trace_layer.c_str(),
                     static_cast<long long>(item.fetch_seq),
                     static_cast<void*>(s.stream));
      }
      s.fetch_landed_spin(item.control_ptr, item.fetch_seq,
                          ukv_completion_wait_iters(),
                          reinterpret_cast<int64_t>(s.stream));
    }
    if (!spin_on_fetch || victim_read_this_step) {
      if (edge_trace) {
        const cudaError_t ready = cudaEventQuery(item.inputs_ready);
        std::fprintf(stderr,
                     "ukv-edge wait ns=%lld ticket=%lld:%lld layer=%s "
                     "kind=event event=%p ready=%d stream=%p\n",
                     static_cast<long long>(now_ns()),
                     static_cast<long long>(item.native_ticket.incarnation),
                     static_cast<long long>(item.native_ticket.sequence),
                     item.edge_trace_layer.c_str(),
                     static_cast<void*>(item.inputs_ready),
                     static_cast<int>(ready), static_cast<void*>(s.stream));
        TORCH_CHECK(
            ready == cudaSuccess || ready == cudaErrorNotReady,
            "writeback edge event query failed: ", cudaGetErrorString(ready));
      }
      ukv_writeback::check_cuda(
          cudaStreamWaitEvent(s.stream, item.inputs_ready, 0));
    }
    // State::mutex is not held. native_iteration drops it before
    // prepare/process so this launch, and the host patch below, cannot stall
    // register or wait.
    enqueue_copies(item, s.stream);
    if (edge_trace && !item.remaps.empty()) {
      std::fprintf(stderr,
                   "ukv-edge copy_enqueued ns=%lld ticket=%lld:%lld layer=%s "
                   "stream=%p pages=%zu\n",
                   static_cast<long long>(now_ns()),
                   static_cast<long long>(item.native_ticket.incarnation),
                   static_cast<long long>(item.native_ticket.sequence),
                   item.edge_trace_layer.c_str(), static_cast<void*>(s.stream),
                   item.remaps.size());
    }
    int patch_count = 0;
    for (size_t i = 0; i < item.remaps.size(); ++i) {
      const int64_t row = item.row_indices[i];
      if (row < 0) continue;
      const auto& r = item.remaps[i];
      const int64_t columns[2] = {r.victim_logical_page_id, r.logical_page_id};
      const int32_t values[2] = {static_cast<int32_t>(kRemotePageBlockId),
                                 static_cast<int32_t>(r.target_block_id)};
      for (int j = 0; j < 2; ++j) {
        const int64_t cpu_offset = row * item.table_cpu.stride(0) +
                                   columns[j] * item.table_cpu.stride(1);
        const int64_t gpu_offset = row * item.table_gpu.stride(0) +
                                   columns[j] * item.table_gpu.stride(1);
        item.table_cpu.data_ptr<int32_t>()[cpu_offset] = values[j];
        item.payload->patches[patch_count++] = {gpu_offset, values[j]};
      }
    }
    if (patch_count != 0 && patch_count <= kInlineWritebackPatches) {
      InlineWritebackPatches batch;
      std::memcpy(batch.patches, item.payload->patches,
                  sizeof(WritebackPatch) * patch_count);
      ukv_writeback_patch_inline_kernel<<<1, 1, 0, s.stream>>>(
          item.table_gpu.data_ptr<int32_t>(), batch, patch_count);
      ukv_writeback::check_cuda(cudaGetLastError());
    } else if (patch_count != 0) {
      ukv_writeback::check_cuda(
          cudaMemcpyAsync(item.device_patches, item.payload->patches,
                          sizeof(WritebackPatch) * patch_count,
                          cudaMemcpyHostToDevice, s.stream));
      ukv_writeback_patch_kernel<<<1, 1, 0, s.stream>>>(
          item.table_gpu.data_ptr<int32_t>(), item.device_patches, patch_count);
      ukv_writeback::check_cuda(cudaGetLastError());
    }
    const bool trace = admission_trace_enabled();
    const int64_t t_commit = trace ? now_ns() : 0;
    s.lru->commit_batch(item.remaps, item.access_steps);
    const int64_t t_committed = trace ? now_ns() : 0;
    TORCH_CHECK(!fail_publish, "injected writeback publication failure");
    int64_t t_state_locked = t_committed;
    int64_t t_published = t_committed;
    const char* state_holder = nullptr;
    int64_t state_holder_tid = 0;
    if (item.destination != nullptr) {
      if (s.ledger) {
        // Cancellation cannot overtake publication's durable ordering point.
        if (trace) {
          state_holder = s.mutex_owner.load(std::memory_order_acquire);
          state_holder_tid = s.mutex_owner_tid.load(std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lock(s.mutex);
        t_state_locked = trace ? now_ns() : 0;
        TraceLockOwner owner(s.mutex_owner, s.mutex_owner_tid, "publish");
        ukv_writeback::publish(item.destination, item.payload->descriptor,
                               s.stream);
        s.ledger->mark_published(item.native_ticket);
        t_published = trace ? now_ns() : 0;
      } else {
        ukv_writeback::publish(item.destination, item.payload->descriptor,
                               s.stream);
      }
    }
    if (trace && item.destination != nullptr && s.ledger) {
      static thread_local PhaseStats s_commit, s_state_wait, s_state_hold;
      s_commit.add(t_committed - t_commit);
      s_state_wait.add(t_state_locked - t_committed);
      s_state_hold.add(t_published - t_state_locked);
      if (t_state_locked - t_committed >= 1000000) {
        std::fprintf(
            stderr,
            "ukv-admission writeback_lock slow: dev=%d ticket=%lld:%lld "
            "layer=%s state_wait=%.3fms holder=%s holder_tid=%lld "
            "commit=%.3fms ns=%lld\n",
            s.device, static_cast<long long>(item.native_ticket.incarnation),
            static_cast<long long>(item.native_ticket.sequence),
            item.edge_trace_layer.c_str(), (t_state_locked - t_committed) / 1e6,
            state_holder ? state_holder : "unmarked",
            static_cast<long long>(state_holder_tid),
            (t_committed - t_commit) / 1e6,
            static_cast<long long>(t_committed));
      }
      if (s_commit.count % kTraceEvery == 0) {
        std::fprintf(
            stderr,
            "ukv-admission writeback_lock: dev=%d n=%lld p99_commit=%.3fms "
            "p99_state_wait=%.3fms p99_state_hold=%.3fms "
            "max_commit=%.3fms max_state_wait=%.3fms "
            "max_state_hold=%.3fms\n",
            s.device, static_cast<long long>(s_commit.count), s_commit.p99_ms(),
            s_state_wait.p99_ms(), s_state_hold.p99_ms(), s_commit.max_ms(),
            s_state_wait.max_ms(), s_state_hold.max_ms());
        for (PhaseStats* stat : {&s_commit, &s_state_wait, &s_state_hold}) {
          stat->reset_window();
        }
      }
    }
    TORCH_CHECK(!fail_after_publish,
                "injected writeback post-publication failure");
    delay(s, record_delay);
    ukv_writeback::check_cuda(cudaEventRecord(item.done, s.stream));
  }

  static void latch_native_failure(State& s, WritebackTicket ticket,
                                   std::exception_ptr failure) {
    if (!s.failure) s.failure = failure;
    s.accepting = false;
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      s.ledger->fail(ticket, error.what());
    } catch (...) {
      s.ledger->fail(ticket, "unknown native writeback failure");
    }
    s.cv.notify_all();
  }

  static void prepare_native(State& s, Job& item) {
    const auto batch = s.ledger->reserve(item.native_ticket);
    item.remaps = batch.remaps;
    item.source_slots = batch.source_slots;
    item.scratch_slots = batch.scratch_slots;
    item.access_steps = batch.access_steps;
    item.row_indices = batch.row_indices;
    Descriptor descriptor{};
    descriptor.entry_count = static_cast<uint32_t>(batch.entries.size());
    descriptor.layer_index = static_cast<uint32_t>(batch.layer_index);
    descriptor.required_fetch_seq =
        static_cast<uint64_t>(batch.required_fetch_seq);
    descriptor.writeback_seq = static_cast<uint64_t>(batch.writeback_seq);
    for (size_t i = 0; i < batch.entries.size(); ++i) {
      descriptor.entries[i] =
          ukv_writeback::make_entry(batch.entries[i].data());
    }
    item.payload->descriptor = descriptor;
    item.destination =
        batch.descriptor_slot < 0
            ? nullptr
            : reinterpret_cast<Descriptor*>(s.ledger->descriptor_ptr_) +
                  batch.descriptor_slot;
    s.ledger->mark_started(item.native_ticket);
    item.native_started = true;
  }

  // A delivered plan takes WritebackLedger::mutex_ twice: once here for the
  // delivery flags, once inside set_plan(). Split them so a run can say which
  // of the two the executor's critical section is actually paying for.
  static void accept_delivered_plans(State& s, bool trace, int64_t& flags_ns,
                                     int64_t& install_ns) {
    for (auto& pointer : s.jobs) {
      Job& item = *pointer;
      if (!item.native_planning || !item.plan_delivered || item.plan_processed)
        continue;
      item.plan_processed = true;
      {
        const int64_t t0 = trace ? now_ns() : 0;
        std::lock_guard<std::mutex> ledger_lock(s.ledger->mutex_);
        auto& task = s.ledger->task(item.native_ticket);
        task.plan_delivered = true;
        task.grouping_retired = item.grouping_retired;
        if (trace) flags_ns += now_ns() - t0;
      }
      try {
        TORCH_CHECK(item.grouping_retired, "native plan inputs not retired");
        if (item.native_phase == NativePhase::cancelled) continue;
        if (item.plan_error) std::rethrow_exception(item.plan_error);
        if (s.failure) continue;
        const int64_t t1 = trace ? now_ns() : 0;
        s.ledger->set_plan(item.native_ticket, std::move(item.native_plans));
        if (trace) install_ns += now_ns() - t1;
        if (item.input_recorded) item.native_phase = NativePhase::queued;
      } catch (...) {
        item.native_phase = NativePhase::held;
        latch_native_failure(s, item.native_ticket, std::current_exception());
      }
    }
  }

  // Four-segment split of one retirement pass, on the ukv-writeback thread.
  // executor_iter says the whole pass is the expensive part; this says which
  // part of it. Times are accumulated per pass, not per slot, because a pass
  // touches many slots.
  struct RetireSplit {
    PhaseStats flags, install, deliver, host, query, retire, whole;
  };
  static RetireSplit& retire_split() {
    static thread_local RetireSplit s;
    return s;
  }

  static void report_retire_split(int64_t flags, int64_t install,
                                  int64_t deliver, int64_t host, int64_t query,
                                  int64_t retire, int64_t whole) {
    RetireSplit& st = retire_split();
    st.flags.add(flags);
    st.install.add(install);
    st.deliver.add(deliver);
    st.host.add(host);
    st.query.add(query);
    st.retire.add(retire);
    st.whole.add(whole);
    if (st.whole.count % kTraceEvery != 0) return;
    std::fprintf(stderr,
                 "ukv-admission retire_split: n=%lld | p99: flags=%.3f "
                 "install=%.3f deliver=%.3f host=%.3f query=%.3f retire=%.3f "
                 "whole=%.3f | max: flags=%.3f install=%.3f deliver=%.3f "
                 "host=%.3f query=%.3f retire=%.3f whole=%.3f\n",
                 static_cast<long long>(st.whole.count), st.flags.p99_ms(),
                 st.install.p99_ms(), st.deliver.p99_ms(), st.host.p99_ms(),
                 st.query.p99_ms(), st.retire.p99_ms(), st.whole.p99_ms(),
                 st.flags.max_ms(), st.install.max_ms(), st.deliver.max_ms(),
                 st.host.max_ms(), st.query.max_ms(), st.retire.max_ms(),
                 st.whole.max_ms());
    for (PhaseStats* stat : {&st.flags, &st.install, &st.deliver, &st.host,
                             &st.query, &st.retire, &st.whole}) {
      stat->reset_window();
    }
  }

  // Executor side of the staging handoff: scans the job slots for the ones
  // whose CUDA events have landed and publishes the retirement signals
  // (mark_host_enqueued / mark_inputs_retired) that the model thread is parked
  // on in wait_staging_both_readers_done. Never blocks on the model thread.
  static void publish_ready_signal_for_staging(State& s) {
    const bool trace = admission_trace_enabled();
    const int64_t t_start = trace ? now_ns() : 0;
    int64_t deliver_ns = 0, host_ns = 0, query_ns = 0, retire_ns = 0;
    int64_t flags_ns = 0, install_ns = 0;
    int64_t t_mark = t_start;
    accept_delivered_plans(s, trace, flags_ns, install_ns);
    if (trace) {
      deliver_ns = now_ns() - t_start;
      t_mark = now_ns();
    }
    while (!s.pause_host_completion) {
      Job* first = nullptr;
      for (auto& pointer : s.jobs) {
        if (pointer->native_host_pending &&
            (!first || pointer->native_host_order < first->native_host_order)) {
          first = pointer.get();
        }
      }
      if (!first) break;
      s.ledger->mark_host_enqueued(first->native_ticket);
      first->native_host_pending = false;
      ++s.host_done;
    }
    if (trace) {
      host_ns = now_ns() - t_mark;
      t_mark = now_ns();
    }
    for (auto& pointer : s.jobs) {
      Job& item = *pointer;
      if ((item.native_phase == NativePhase::queued ||
           item.native_phase == NativePhase::waiting) &&
          s.failure) {
        const int64_t t0 = trace ? now_ns() : 0;
        s.ledger->cancel(item.native_ticket);
        if (trace) retire_ns += now_ns() - t0;
        item.native_phase = NativePhase::cancelled;
      }
      const bool cancelled = item.native_phase == NativePhase::cancelled;
      const bool failed = item.native_phase == NativePhase::held;
      if (!s.pause_gpu_retirement && !item.native_gpu_done &&
          (cancelled || item.native_phase == NativePhase::retiring || failed)) {
        if (item.native_planning) {
          if (!item.plan_processed || !item.grouping_retired ||
              !item.grouping_recorded)
            continue;
          const int64_t tq = trace ? now_ns() : 0;
          const cudaError_t grouped = cudaEventQuery(item.grouping_ready);
          if (trace) query_ns += now_ns() - tq;
          if (grouped == cudaErrorNotReady) continue;
          ukv_writeback::check_cuda(grouped);
        }
        // A failed record is never replaced by querying the previous ring use.
        const bool use_done = item.native_started;
        if (!(use_done ? item.done_recorded : item.input_recorded)) continue;
        const int64_t tq = trace ? now_ns() : 0;
        const cudaError_t status =
            cudaEventQuery(use_done ? item.done : item.inputs_ready);
        if (trace) query_ns += now_ns() - tq;
        if (status == cudaErrorNotReady) continue;
        ukv_writeback::check_cuda(status);
        // The task still owns these tensors: terminal cannot be confirmed yet.
        item.release_tensors();
        const int64_t tr = trace ? now_ns() : 0;
        s.ledger->mark_inputs_retired(item.native_ticket);
        if (use_done) s.ledger->mark_gpu_retired(item.native_ticket);
        if (trace) retire_ns += now_ns() - tr;
        item.native_gpu_done = true;
        ++s.gpu_retired;
      }
      if (item.native_gpu_done && !item.native_host_pending && !failed) {
        item.native_phase = NativePhase::free;
      }
    }
    if (trace) {
      report_retire_split(flags_ns, install_ns, deliver_ns, host_ns, query_ns,
                          retire_ns, now_ns() - t_start);
    }
  }

  static bool poll_native_status(State& s, std::unique_lock<std::mutex>& lock) {
    if (s.status_inflight) {
      if (!s.status_event_recorded) return true;
      const cudaError_t status = cudaEventQuery(s.status_event);
      if (status == cudaErrorNotReady) return true;
      ukv_writeback::check_cuda(status);
      s.status_completed = s.status_issued;
      if (s.pause_status_apply) return true;
      for (size_t i = 0; i < s.status_count; ++i) {
        const auto identity = s.status_identity[i];
        Descriptor header{};
        const size_t offset =
            (identity.slot - s.status_first_slot) * sizeof(Descriptor);
        std::memcpy(&header, s.status_headers + offset, State::kHeaderBytes);
        try {
          TORCH_CHECK(
              header.completion_seq <=
                  static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
              "writeback ACK sequence exceeds signed ledger range");
          s.ledger->observe_ack(identity.incarnation, identity.slot,
                                identity.sequence, header.ready,
                                static_cast<int64_t>(header.completion_seq),
                                header.fault_code, header.fault_detail);
        } catch (...) {
          // Preserve other successful descriptors even if this slot faults.
          latch_native_failure(s, identity.ticket, std::current_exception());
        }
      }
      s.status_inflight = false;
      s.status_event_recorded = false;
    }
    s.status_count = 0;
    s.status_first_slot = static_cast<int64_t>(s.status_identity.size());
    int64_t last_slot = -1;
    {
      std::lock_guard<std::mutex> lock(s.ledger->mutex_);
      for (const auto& [slot, sequence] : s.ledger->descriptors_) {
        const auto& task = s.ledger->tasks_.at(sequence);
        if (!task.started || task.ack || task.failed) continue;
        s.status_identity[s.status_count++] = {s.ledger->incarnation_, slot,
                                               task.batch.writeback_seq,
                                               task.batch.ticket};
        s.status_first_slot = std::min(s.status_first_slot, slot);
        last_slot = std::max(last_slot, slot);
      }
    }
    if (s.status_count == 0) return false;
    s.status_inflight = true;
    // The snapshot D2H is executor-private. Drop State::mutex across the
    // driver call so a model thread blocked in register/wait is not stalled
    // on the copy submission itself.
    const auto* descriptors =
        reinterpret_cast<const Descriptor*>(s.ledger->descriptor_ptr_);
    // Headers only, at their slot offsets: the entry arrays in between are
    // never read here and scale with UKV_WRITEBACK_MAX_ENTRIES.
    const size_t rows =
        static_cast<size_t>(last_slot - s.status_first_slot + 1);
    uint8_t* const headers = s.status_headers;
    const auto* const src = descriptors + s.status_first_slot;
    cudaStream_t status_stream = s.status_stream;
    cudaEvent_t status_event = s.status_event;
    if (admission_trace_enabled()) {
      s.mutex_owner.store(nullptr, std::memory_order_release);
    }
    lock.unlock();
    try {
      ukv_writeback::check_cuda(cudaMemcpy2DAsync(
          headers, sizeof(Descriptor), src, sizeof(Descriptor),
          State::kHeaderBytes, rows, cudaMemcpyDeviceToHost, status_stream));
      ukv_writeback::check_cuda(cudaEventRecord(status_event, status_stream));
    } catch (...) {
      // Even a partially issued snapshot owns the pinned destination.
      const bool recorded =
          cudaEventRecord(status_event, status_stream) == cudaSuccess;
      lock.lock();
      if (admission_trace_enabled()) {
        s.mutex_owner.store("executor_iteration", std::memory_order_release);
      }
      s.status_event_recorded = recorded;
      throw;
    }
    lock.lock();
    if (admission_trace_enabled()) {
      s.mutex_owner.store("executor_iteration", std::memory_order_release);
    }
    s.status_event_recorded = true;
    ++s.status_issued;
    return true;
  }

  // Executor-loop timing (UNIFIED_KV_ADMISSION_TRACE). The loop holds
  // State::mutex for its whole body except while a job executes, and
  // arm_native's tail is parked on exactly that lock, so the question is which
  // part of one iteration holds it long enough to matter.
  struct IterStats {
    PhaseStats locked, process, after, retire, poll, select;
    int64_t idle = 0;
  };
  static IterStats& iter_stats() {
    static thread_local IterStats s;
    return s;
  }

  static void report_native_iteration(bool trace) {
    if (!trace) return;
    IterStats& st = iter_stats();
    if (st.locked.count == 0 || st.locked.count % kTraceEvery != 0) return;
    std::fprintf(stderr,
                 "ukv-admission executor_iter: n=%lld idle=%lld | p99: "
                 "locked=%.3f retire=%.3f poll=%.3f select=%.3f process=%.3f "
                 "after=%.3f | max: locked=%.3f retire=%.3f poll=%.3f "
                 "select=%.3f process=%.3f after=%.3f\n",
                 static_cast<long long>(st.locked.count),
                 static_cast<long long>(st.idle), st.locked.p99_ms(),
                 st.retire.p99_ms(), st.poll.p99_ms(), st.select.p99_ms(),
                 st.process.p99_ms(), st.after.p99_ms(), st.locked.max_ms(),
                 st.retire.max_ms(), st.poll.max_ms(), st.select.max_ms(),
                 st.process.max_ms(), st.after.max_ms());
    for (PhaseStats* stat : {&st.locked, &st.process, &st.after, &st.retire,
                             &st.poll, &st.select}) {
      stat->reset_window();
    }
    st.idle = 0;
  }

  static void record_iteration(bool trace, int64_t t_enter, int64_t t_retired,
                               int64_t t_polled, int64_t t_selected,
                               int64_t t_released, int64_t t_relocked,
                               int64_t t_end, bool executed) {
    if (!trace) return;
    IterStats& st = iter_stats();
    st.retire.add(t_retired - t_enter);
    st.poll.add(t_polled - t_retired);
    st.select.add(t_selected - t_polled);
    if (executed) {
      st.locked.add((t_released - t_enter) + (t_end - t_relocked));
      st.process.add(t_relocked - t_released);
      st.after.add(t_end - t_relocked);
    } else {
      st.locked.add(t_released - t_enter);  // t_released == pre-wait stamp
      ++st.idle;
    }
    report_native_iteration(trace);
  }

  static bool native_iteration(State& s, std::unique_lock<std::mutex>& lock) {
    if (s.native_abort) return false;
    TraceLockOwner owner(s.mutex_owner, s.mutex_owner_tid,
                         "executor_iteration");
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    bool status_pending = false;
    int64_t t_retired = t_enter;
    try {
      publish_ready_signal_for_staging(s);
      t_retired = trace ? now_ns() : 0;
      status_pending = poll_native_status(s, lock);
    } catch (...) {
      latch_native_failure(s, {}, std::current_exception());
      // CUDA status is no longer trustworthy; retain the complete native state.
      s.native_abort = true;
      return false;
    }
    const int64_t t_polled = trace ? now_ns() : 0;
    s.cv.notify_all();
    Job* next = nullptr;
    bool local_pending = false;
    for (auto& pointer : s.jobs) {
      Job& item = *pointer;
      if (item.native_phase == NativePhase::queued && !s.failure &&
          (!s.paused || s.stopping) &&
          (!next ||
           item.native_ticket.sequence < next->native_ticket.sequence)) {
        next = &item;
      }
      if (item.native_phase != NativePhase::free &&
          ((item.native_planning && !item.native_gpu_done) ||
           item.native_phase != NativePhase::held ||
           (!item.native_gpu_done &&
            (item.native_started ? item.done_recorded
                                 : item.input_recorded)))) {
        local_pending = true;
      }
    }
    const int64_t t_selected = trace ? now_ns() : 0;
    if (next != nullptr) {
      next->native_phase = NativePhase::executing;
      const bool fail_before = s.fail_before_process;
      const bool fail_publish = s.fail_before_publish;
      const bool fail_after = s.fail_after_publish;
      // Native test gates are nonblocking; legacy artificial delays stay
      // legacy.
      if (trace) s.mutex_owner.store(nullptr, std::memory_order_release);
      lock.unlock();
      const int64_t t_released = trace ? now_ns() : 0;
      std::exception_ptr failure;
      try {
        TORCH_CHECK(!fail_before, "injected writeback pre-execution failure");
        prepare_native(s, *next);
        process(s, *next, 0, fail_publish, fail_after);
        next->done_recorded = true;
      } catch (...) {
        failure = std::current_exception();
        // Copy/CPU patch/LRU commit may already have happened before
        // publication. A recovery event proves local retirement, never remote
        // safety.
        if (next->native_started) {
          next->done_recorded =
              cudaEventRecord(next->done, s.stream) == cudaSuccess;
        }
      }
      lock.lock();
      if (trace)
        s.mutex_owner.store("executor_iteration", std::memory_order_release);
      const int64_t t_relocked = trace ? now_ns() : 0;
      if (failure) {
        next->native_phase = NativePhase::held;
        latch_native_failure(s, next->native_ticket, failure);
      } else {
        next->native_phase = NativePhase::retiring;
        next->native_host_order =
            s.ledger->reserve_result_order(next->native_ticket);
        next->native_host_pending = true;
      }
      s.cv.notify_all();
      const int64_t t_end = trace ? now_ns() : 0;
      record_iteration(trace, t_enter, t_retired, t_polled, t_selected,
                       t_released, t_relocked, t_end, true);
      return true;  // One job per turn; always revisit retirement and ACKs.
    }
    const int64_t t_prewait = trace ? now_ns() : 0;
    if (s.stopping && !local_pending && !status_pending) return false;
    if (local_pending || status_pending) {
      // Nothing wakes this loop when a CUDA event lands or when the producer
      // writes its acknowledgement, so this sleep is the discovery latency for
      // both. With a caller parked on one of those facts that latency is the
      // whole of its wait, so poll at the floor and back off from there: the
      // drain timeout is seconds, and a wait that cannot be satisfied must not
      // hold the fast rate for its length.
      const int64_t period_us =
          s.phase_waiters > 0 ? s.poll_period_us : kPollIdleUs;
      if (trace) s.mutex_owner.store(nullptr, std::memory_order_release);
      const auto waited =
          s.cv.wait_for(lock, std::chrono::microseconds(period_us));
      if (trace)
        s.mutex_owner.store("executor_iteration", std::memory_order_release);
      // Back off on elapsed time, never on wakeup count. This wait carries no
      // predicate, so it also returns on notifications that have nothing to do
      // with the waiter -- its own announcement, and the admission lane
      // publishing a plan from another thread -- and counting those as periods
      // would let cross-thread traffic set the cadence.
      if (waited == std::cv_status::timeout && s.phase_waiters > 0) {
        s.poll_period_us = std::min<int64_t>(s.poll_period_us * 2, kPollIdleUs);
      }
    } else {
      // Durable but unreplayed results are not GPU work and cannot need
      // polling.
      if (trace) s.mutex_owner.store(nullptr, std::memory_order_release);
      s.cv.wait(lock);
      if (trace)
        s.mutex_owner.store("executor_iteration", std::memory_order_release);
    }
    record_iteration(trace, t_enter, t_retired, t_polled, t_selected, t_prewait,
                     t_prewait, t_prewait, false);
    return true;
  }

  static void run(State& s) noexcept {
    try {
      pthread_setname_np(pthread_self(), "ukv-writeback");
      ukv_nvtx_resolve();
      c10::cuda::CUDAGuard guard(s.device);
      for (;;) {
        std::unique_lock<std::mutex> lock(s.mutex);
        if (s.ledger) {
          if (!native_iteration(s, lock)) break;
          continue;
        }
        s.cv.wait(lock, [&] {
          return s.ledger || s.failure ||
                 (s.stopping && s.host_done == s.submitted) ||
                 ((!s.paused || s.stopping) && s.host_done < s.submitted);
        });
        if (s.ledger) continue;
        if (s.failure || (s.stopping && s.host_done == s.submitted)) break;
        Job& item = s.job(s.host_done + 1);
        const int64_t process_delay = s.before_process_ms;
        const int64_t record_delay = s.before_record_ms;
        const bool fail_publish = s.fail_before_publish;
        lock.unlock();
        delay(s, process_delay);
        process(s, item, record_delay, fail_publish);
        lock.lock();
        s.host_done = item.ticket;
        s.cv.notify_all();
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(s.mutex);
      if (!s.failure) s.failure = std::current_exception();
      s.accepting = false;
      s.stopping = true;
    }
    {
      std::lock_guard<std::mutex> lock(s.mutex);
      s.exited = true;
    }
    s.cv.notify_all();
  }

  std::unique_ptr<State> state_;
  FetchLandedSpinFn fetch_landed_spin_ = nullptr;
};

// Background admission pipeline. One worker thread owns the whole per-layer
// admission chain (page grouping D2H, LRU plan, staged copies, commit) so the
// main thread only pays one queue handoff per layer. The main thread's single
// synchronization point is wait_result, called when the next layer's fetch
// needs the staging arena handed over.
//
// Ordering into the staged copies. The copies read the staging arena, so the
// edge they need is "the peer fetch landed" — NOT "the attention that also
// reads staging finished". Both are readers of the same bytes; ordering one
// behind the other is a false dependency that stalls the copies by a full
// layer. The real edge cannot be a CUDA event: the arena is filled by the
// peer process's persistent kernel over IPC, which sits on no stream of ours
// and never exits, so completion is only observable by polling the shared
// completion_seq word. The worker therefore spins for it on its own stream
// (fetch_landed_fn, borrowed from the peer-fetch extension) and the two
// readers proceed concurrently.
//
// The consumed event remains the fallback for callers that supply no fetch
// identity (unit-test doubles, non-peer-fetch providers), where attention
// completion is the only edge available.
//
// inputs_ready (selection kernels queued) still orders the grouping D2H.
// Reuse of an arena partition by a later layer is ordered by the main
// thread's cudaStreamWaitEvent on the per-partition copies_done event, so
// relaxing the edge above cannot let a fetch overwrite bytes still being
// copied.
// NVTX range annotations for the admission worker thread. The functions are
// resolved lazily via dlopen/dlsym: weak-undefined references would let the
// linker relax the guard to a constant false (LE relaxation drops the dynamic
// relocation), which silently compiles every marker out on modern binutils.
// libnvtx3interop is probed with RTLD_NOLOAD first so the markers only ever
// activate when a profiler (or DT_NEEDED) already pulled the library in.
// The dl* prototypes are redeclared with default visibility because this TU
// builds with -fvisibility=hidden, which would otherwise mark the imports
// hidden and make them unresolvable at link time.
extern "C" {
__attribute__((visibility("default"))) void* dlopen(const char*, int);
__attribute__((visibility("default"))) void* dlsym(void*, const char*);
}
  #ifndef RTLD_NOW
    #define RTLD_NOW 2
  #endif
  #ifndef RTLD_NOLOAD
    #define RTLD_NOLOAD 4
  #endif

using UkvNvtxPushFn = unsigned int (*)(const char*);
using UkvNvtxPopFn = unsigned int (*)(void);

static UkvNvtxPushFn nvtx_push_fn = nullptr;
static UkvNvtxPopFn nvtx_pop_fn = nullptr;

static bool ukv_nvtx_resolve() {
  static bool resolved = [] {
    void* handle = dlopen("libnvtx3interop.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
      handle = dlopen("libnvtx3interop.so.1", RTLD_NOW);
    }
    if (handle == nullptr) {
      return false;
    }
    nvtx_push_fn =
        reinterpret_cast<UkvNvtxPushFn>(dlsym(handle, "nvtxRangePushA"));
    nvtx_pop_fn = reinterpret_cast<UkvNvtxPopFn>(dlsym(handle, "nvtxRangePop"));
    return nvtx_push_fn != nullptr && nvtx_pop_fn != nullptr;
  }();
  return resolved;
}

static inline void ukv_nvtx_push(const char* name) {
  if (ukv_nvtx_resolve()) nvtx_push_fn(name);
}
static inline void ukv_nvtx_pop() {
  if (ukv_nvtx_resolve()) nvtx_pop_fn();
}

  #define UKV_NVTX_PUSH(name) ukv_nvtx_push(name)
  #define UKV_NVTX_POP() ukv_nvtx_pop()

class AdmissionWorker {
  using Clock = std::chrono::steady_clock;

 public:
  // Signature of the borrowed peer-fetch waiter (see the header comment):
  // enqueue a completion_seq spin for `fetch_seq` on `stream_ptr`.
  using FetchLandedFn = void (*)(int64_t control_ptr, int64_t fetch_seq,
                                 int64_t timeout_iters, int64_t stream_ptr);

  // Signature of the borrowed device-grouping launcher. Also published by the
  // peer-fetch extension, for the same reason: that module owns the kernels and
  // this one is a separate .so that cannot link it. Raw pointers, not
  // at::Tensor, so the two builds are not coupled to an identical ATen ABI.
  //
  // The out_* pointers receive DEVICE addresses into the peer-fetch module's
  // buffer ring, valid until that ring wraps (4 calls). Returns 0 on success.
  using GroupPagesFn = int (*)(
      const int32_t* page_ids, const int32_t* remote_pages,
      const bool* is_valid, const int32_t* token_to_request, int num_tokens,
      int width, int num_requests, int device_index, int64_t stream_ptr,
      const int32_t** out_selected_offsets, const int32_t** out_selected_pages,
      const int32_t** out_miss_offsets, const int32_t** out_miss_pages);
  // GroupPagesFn plus the selected CSR's value array (top-k slots per page),
  // used when the planner scores pages by token count.
  using GroupPagesCountsFn = int (*)(
      const int32_t* page_ids, const int32_t* remote_pages,
      const bool* is_valid, const int32_t* token_to_request, int num_tokens,
      int width, int num_requests, int device_index, int64_t stream_ptr,
      const int32_t** out_selected_offsets, const int32_t** out_selected_pages,
      const int32_t** out_selected_token_counts,
      const int32_t** out_miss_offsets, const int32_t** out_miss_pages);
  // Both groupings plus the whole-page flags in one device block laid out like
  // group_pages_on_device's pinned block (ukv_group_pages_packed_on_device_c).
  using GroupPagesPackedFn = int (*)(
      const int32_t* page_ids, const int32_t* remote_pages,
      const bool* is_valid, const int32_t* token_to_request, int num_tokens,
      int width, int num_requests, int device_index, int64_t stream_ptr,
      int with_counts, const uint8_t* flags, int flag_len, int pages_cap,
      const int32_t** out_packed);

  // Number of admission lanes. One thread, queue, and CUDA stream per staging
  // arena partition, so consecutive layers' admissions run concurrently
  // instead of queueing behind a single server whose service time (824us at
  // bs=32) exceeded the main thread's per-layer cost (680us) and therefore set
  // the pipeline's throughput.
  //
  // Cross-partition ordering is not a correctness requirement: partition p's
  // grouping D2H reads only partition p's staging bytes, and each layer's
  // copies target its own persistent cache, so the single stream's implicit
  // layer-to-layer ordering carried no dependency. Reuse of partition p by a
  // later layer stays ordered by the main thread's wait on p's copies-done
  // event, which a per-partition stream keeps recording in program order
  // exactly as the shared stream did.
  //
  // 1 (the default) reproduces the single-worker control flow verbatim: one
  // lane, the same stream, the same pin target.
  static int configured_lanes() {
    static const int lanes = [] {
      const char* env = std::getenv("UNIFIED_KV_ADMISSION_WORKERS");
      if (env == nullptr) {
        return 1;
      }
      int value = 1;
      try {
        value = std::stoi(env);
      } catch (const std::exception&) {
        return 1;
      }
      return std::max(1, std::min(value, 8));
    }();
    return lanes;
  }

  // `fetch_landed_addr` is the address the peer-fetch extension published via
  // completion_waiter_address(); zero (or an unset waiter) keeps every task on
  // the consumed-event fallback. `group_pages_addr` likewise comes from
  // group_pages_waiter_address(); zero keeps the host-side bitmap grouping.
  static std::shared_ptr<AdmissionWorker> create(
      std::shared_ptr<WorkerLru> lru, int64_t fetch_landed_addr = 0,
      int64_t group_pages_addr = 0, int64_t group_pages_counts_addr = 0,
      int64_t group_pages_packed_addr = 0) {
    auto worker = std::shared_ptr<AdmissionWorker>(
        new AdmissionWorker(std::move(lru), fetch_landed_addr, group_pages_addr,
                            group_pages_counts_addr, group_pages_packed_addr),
        &AdmissionWorker::dispose);
    // A partially started worker uses the same bounded/quarantining deleter.
    worker->start_lanes();
    return worker;
  }

  ~AdmissionWorker() {
    if (thread_exit_key_created_) pthread_key_delete(thread_exit_key_);
  }
  AdmissionWorker(const AdmissionWorker&) = delete;
  AdmissionWorker& operator=(const AdmissionWorker&) = delete;

  void submit(int64_t tag, at::Tensor page_ids, at::Tensor remote_pages,
              at::Tensor token_to_req, at::Tensor is_valid,
              at::Tensor staging_cache, at::Tensor persistent_cache,
              std::string layer_name, int64_t group_idx,
              std::vector<std::optional<std::string>> request_ids,
              std::optional<std::vector<int64_t>> request_generations,
              std::optional<std::vector<int64_t>> prompt_lens,
              std::vector<int64_t> access_steps, int64_t tokens_per_page,
              int64_t num_requests, int64_t staging_slot_base,
              int64_t staging_partition, at::Tensor block_table_cpu,
              at::Tensor block_table_gpu, at::Tensor block_table_row_lens,
              py::object row_index_map, py::object mirror_requests,
              py::object on_complete, int64_t control_ptr, int64_t fetch_seq,
              std::optional<std::vector<std::vector<int64_t>>> pinned_by_req,
              int64_t request_key, int64_t pins_key) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(!stop_, "admission worker stopped");
    }
    TORCH_CHECK(
        persistent_cache.dim() == 3,
        "persistent cache must have shape [blocks, storage, token_bytes]");
    TORCH_CHECK(staging_cache.sizes().slice(1).vec() ==
                    persistent_cache.sizes().slice(1).vec(),
                "staging and persistent page shapes must match");
    // Step-invariant inputs keyed by the caller: a repeated nonzero key reuses
    // the request identity (and its resolved batch rows) or one group's pins
    // from the previous submit instead of re-converting them. Only the
    // submitting thread touches these caches.
    const bool reuse_request =
        request_key != 0 && request_key == request_cache_.key;
    if (reuse_request) {
      request_ids = request_cache_.request_ids;
      request_generations = request_cache_.request_generations;
      prompt_lens = request_cache_.prompt_lens;
      access_steps = request_cache_.access_steps;
    }
    if (pins_key != 0) {
      auto& cached = pins_cache_[group_idx];
      if (pinned_by_req.has_value()) {
        cached.key = pins_key;
        cached.pins = *pinned_by_req;
      } else {
        TORCH_CHECK(cached.key == pins_key,
                    "pins_key ", pins_key, " is not cached for group ",
                    group_idx);
        pinned_by_req = cached.pins;
      }
    }
    TORCH_CHECK(static_cast<int64_t>(request_ids.size()) == num_requests,
                "request_ids must have num_requests entries");
    TORCH_CHECK(!pinned_by_req.has_value() ||
                    static_cast<int64_t>(pinned_by_req->size()) == num_requests,
                "pinned_by_req must have num_requests entries");
    auto task = std::make_shared<AdmissionTask>();
    task->tag = tag;
    task->page_ids = std::move(page_ids);
    task->remote_pages = std::move(remote_pages);
    task->token_to_req = std::move(token_to_req);
    task->is_valid = std::move(is_valid);
    task->staging_cache = std::move(staging_cache);
    task->persistent_cache = std::move(persistent_cache);
    task->layer_name = std::move(layer_name);
    task->group_idx = group_idx;
    task->request_ids = std::move(request_ids);
    task->request_generations = std::move(request_generations);
    task->prompt_lens = std::move(prompt_lens);
    task->access_steps = std::move(access_steps);
    task->pinned_by_req = std::move(pinned_by_req);
    task->tokens_per_page = tokens_per_page;
    task->num_requests = num_requests;
    task->staging_slot_base = staging_slot_base;
    task->staging_partition = staging_partition;
    // Only usable together, and only when the peer-fetch waiter resolved.
    if (fetch_landed_fn_ != nullptr && control_ptr != 0) {
      task->control_ptr = control_ptr;
      task->fetch_seq = fetch_seq;
    }
    task->block_table_cpu = std::move(block_table_cpu);
    task->block_table_gpu = std::move(block_table_gpu);
    task->block_table_row_lens = std::move(block_table_row_lens);
    if (reuse_request) {
      task->row_indices = request_cache_.row_indices;
    } else if (!row_index_map.is_none()) {
      // Resolve row indices under the GIL: the dict maps request_id -> row.
      task->row_indices.reserve(task->request_ids.size());
      for (const auto& rid : task->request_ids) {
        if (rid.has_value()) {
          py::object row = row_index_map.attr("__getitem__")(*rid);
          task->row_indices.push_back(row.cast<int64_t>());
        } else {
          task->row_indices.push_back(-1);
        }
      }
    } else {
      task->row_indices.assign(task->request_ids.size(), -1);
    }
    if (request_key != 0 && !reuse_request) {
      request_cache_.key = request_key;
      request_cache_.request_ids = task->request_ids;
      request_cache_.request_generations = task->request_generations;
      request_cache_.prompt_lens = task->prompt_lens;
      request_cache_.access_steps = task->access_steps;
      request_cache_.row_indices = task->row_indices;
    }
    // Steal the pybind reference (submit runs with the GIL held). With the
    // replay deferred to the main thread the worker never touches the mirror,
    // so no reference is taken at all: acquiring the GIL merely to drop one
    // would reintroduce exactly the contention the deferral removes.
    if (!mirror_requests.is_none() && !mirror_replay_deferred_ &&
        mirror_replay_enabled()) {
      task->mirror_requests = mirror_requests.release().ptr();
    }
    task->wants_mirror_replay =
        !mirror_requests.is_none() && mirror_replay_enabled();
    // Same steal for the completion callback: invoked on the worker thread
    // under a fresh GIL once the copies are known complete (drain offload).
    if (!on_complete.is_none()) {
      task->on_complete = on_complete.release().ptr();
    }
    task->inputs_ready = take_marked_inputs_ready(task->layer_name);
    if (task->inputs_ready == nullptr) {
      // No early mark for this layer: record the edge here, as before. The
      // event still comes from the ring, so nothing is created or destroyed
      // per task on either path.
      task->inputs_ready = next_ring_event();
      const c10::cuda::CUDAGuard guard(task->page_ids.device());
      record(task->inputs_ready);
      marks_self_recorded_.fetch_add(1, std::memory_order_relaxed);
    } else {
      marks_claimed_.fetch_add(1, std::memory_order_relaxed);
    }
    std::unique_lock<std::mutex> lock(mutex_);
    if (stop_) {
      lock.unlock();
      // submit still holds the GIL; release stolen references outside mutex_.
      Py_XDECREF(task->mirror_requests);
      task->mirror_requests = nullptr;
      Py_XDECREF(task->on_complete);
      task->on_complete = nullptr;
      throw std::runtime_error("admission worker stopped");
    }
    inflight_[tag] = task;
    if (admission_trace_enabled()) {
      task->submit_ns = now_ns();
    }
    // Route by arena partition, so a partition's tasks always land on the same
    // lane (hence the same stream) and never overtake each other. The arena
    // rotates strictly and a partition with a pending task is rejected, so a
    // lane never holds two tasks for one partition anyway.
    Lane& lane = *lanes_[static_cast<size_t>(
        std::max<int64_t>(0, task->staging_partition) %
        static_cast<int64_t>(lanes_.size()))];
    lane.queue.push_back(std::move(task));
    cv_.notify_all();
  }

  void submit_plan(
      int64_t tag, at::Tensor page_ids, at::Tensor remote_pages,
      at::Tensor token_to_req, at::Tensor is_valid, std::string layer_name,
      int64_t group_idx, std::vector<std::optional<std::string>> request_ids,
      std::optional<std::vector<int64_t>> request_generations,
      std::optional<std::vector<int64_t>> prompt_lens,
      std::vector<int64_t> access_steps, int64_t tokens_per_page,
      int64_t num_requests, int64_t staging_partition,
      const at::Tensor& block_table_cpu, const at::Tensor& block_table_row_lens,
      const py::object& row_index_map,
      std::optional<std::vector<std::vector<int64_t>>> pinned_by_req) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      check_plan_tag_locked(tag);
    }
    const size_t n = request_ids.size();
    TORCH_CHECK(num_requests >= 0 && static_cast<size_t>(num_requests) == n,
                "request_ids must have num_requests entries");
    TORCH_CHECK(access_steps.size() == n &&
                    (!request_generations.has_value() ||
                     request_generations->size() == n) &&
                    (!prompt_lens.has_value() || prompt_lens->size() == n) &&
                    (!pinned_by_req.has_value() || pinned_by_req->size() == n),
                "per-request metadata must match request_ids length");
    TORCH_CHECK(
        block_table_cpu.defined() && block_table_cpu.device().is_cpu() &&
            block_table_cpu.scalar_type() == at::kInt &&
            block_table_cpu.dim() == 2 &&
            block_table_cpu.layout() == at::kStrided &&
            block_table_cpu.stride(1) == 1,
        "block_table_cpu must be a CPU int32 2D table with row stride 1");
    TORCH_CHECK(
        block_table_row_lens.defined() &&
            block_table_row_lens.device().is_cpu() &&
            block_table_row_lens.scalar_type() == at::kInt &&
            block_table_row_lens.dim() == 1 &&
            block_table_row_lens.layout() == at::kStrided &&
            block_table_row_lens.size(0) == block_table_cpu.size(0),
        "block_table_row_lens must be CPU int32 with one length per row");
    TORCH_CHECK(py::isinstance<py::dict>(row_index_map),
                "row_index_map must be a request-id to row-index dict");
    TORCH_CHECK(page_ids.defined() && page_ids.is_cuda(),
                "plan detection inputs must be CUDA tensors");
    for (const at::Tensor* input :
         {&page_ids, &remote_pages, &token_to_req, &is_valid}) {
      TORCH_CHECK(input->defined() && input->device() == page_ids.device() &&
                      input->layout() == at::kStrided,
                  "plan detection inputs must be strided tensors "
                  "on one CUDA device");
    }
    TORCH_CHECK(page_ids.numel() == remote_pages.numel() &&
                    token_to_req.numel() == is_valid.numel() &&
                    (token_to_req.numel() == 0 ||
                     page_ids.numel() % token_to_req.numel() == 0),
                "plan detection input element counts do not match");

    auto task = std::make_shared<AdmissionTask>();
    task->kind = TaskKind::PLAN_ONLY;
    task->tag = tag;
    task->page_ids = std::move(page_ids);
    task->remote_pages = std::move(remote_pages);
    task->token_to_req = std::move(token_to_req);
    task->is_valid = std::move(is_valid);
    task->layer_name = std::move(layer_name);
    task->group_idx = group_idx;
    task->request_ids = std::move(request_ids);
    task->request_generations = std::move(request_generations);
    task->prompt_lens = std::move(prompt_lens);
    task->access_steps = std::move(access_steps);
    task->pinned_by_req = std::move(pinned_by_req);
    task->tokens_per_page = tokens_per_page;
    task->num_requests = num_requests;
    task->staging_partition = staging_partition;
    task->row_indices.assign(n, -1);
    task->row_lengths.assign(n, 0);
    task->block_rows.resize(n);
    const py::dict rows = py::reinterpret_borrow<py::dict>(row_index_map);
    const int32_t* const table = block_table_cpu.const_data_ptr<int32_t>();
    const int32_t* const lengths =
        block_table_row_lens.const_data_ptr<int32_t>();
    std::set<std::pair<std::string, int64_t>> identities;
    for (size_t i = 0; i < n; ++i) {
      if (!task->request_ids[i].has_value()) {
        continue;  // Preserve this ordinal in the grouping and CSR bases.
      }
      const std::string& rid = *task->request_ids[i];
      const int64_t generation = task->request_generations.has_value()
                                     ? (*task->request_generations)[i]
                                     : 0;
      TORCH_CHECK(identities.emplace(rid, generation).second,
                  "duplicate request namespace in plan batch");
      TORCH_CHECK(rows.contains(rid), "row_index_map is missing request ", rid);
      const py::object row = rows[py::str(rid)];
      TORCH_CHECK(py::isinstance<py::int_>(row),
                  "row_index_map values must be integers");
      const int64_t row_index = row.cast<int64_t>();
      TORCH_CHECK(row_index >= 0 && row_index < block_table_cpu.size(0),
                  "row_index_map row is out of range");
      const int64_t length =
          lengths[row_index * block_table_row_lens.stride(0)];
      TORCH_CHECK(length >= 0 && length <= block_table_cpu.size(1),
                  "block table row length is out of range");
      task->row_indices[i] = row_index;
      task->row_lengths[i] = length;
      if (length > 0) {
        const int32_t* const begin =
            table + row_index * block_table_cpu.stride(0);
        task->block_rows[i].assign(begin, begin + length);
      }
    }
    // Only vectors escape this GIL-held snapshot; the worker never receives
    // references to the live CPU table, lengths, or Python row map.
    const c10::cuda::CUDAGuard guard(task->page_ids.device());
    task->inputs_ready = take_marked_inputs_ready(task->layer_name);
    if (task->inputs_ready == nullptr) {
      task->inputs_ready = next_ring_event();
      record(task->inputs_ready);
      marks_self_recorded_.fetch_add(1, std::memory_order_relaxed);
    } else {
      marks_claimed_.fetch_add(1, std::memory_order_relaxed);
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      check_plan_tag_locked(tag);
      Lane& lane =
          *lanes_[static_cast<size_t>(std::max<int64_t>(0, staging_partition) %
                                      static_cast<int64_t>(lanes_.size()))];
      // No potentially throwing operation follows a successful enqueue.
      // Keep our local reference until after unlocking on either outcome.
      plans_.emplace(tag, task);
      try {
        lane.queue.push_back(task);
      } catch (...) {
        plans_.erase(tag);
        throw;
      }
      last_plan_tag_ = tag;
      task->submit_ns = admission_trace_enabled() ? now_ns() : 0;
    }
    cv_.notify_all();
  }

  WritebackSubmission submit_prepared_writeback(
      std::shared_ptr<WritebackWorker> worker,
      const PreparedWritebackGroup& prepared, const at::Tensor& source_cache,
      int64_t fetch_seq, int64_t slot_base, int64_t slot_count,
      const at::Tensor& page_ids, const at::Tensor& remote_pages,
      const at::Tensor& token_to_req, const at::Tensor& is_valid,
      int64_t partition, int64_t stream, double timeout_s = 0.0,
      const std::optional<at::Tensor>& whole_pages = std::nullopt,
      int64_t control_ptr = 0, int64_t landed_fetch_seq = 0,
      int64_t fused_packed = 0, int64_t fused_packed_pages_cap = 0,
      int64_t fused_packed_flag_len = 0, bool fused_packed_counts = false) {
    WritebackTaskSpec spec = prepared.spec;
    WritebackPlanSpec plan = prepared.plan;
    plan.fused_packed = fused_packed;
    plan.fused_packed_pages_cap = fused_packed_pages_cap;
    plan.fused_packed_flag_len = fused_packed_flag_len;
    plan.fused_packed_counts = fused_packed_counts;
    spec.control_ptr = control_ptr;
    spec.fetch_seq = landed_fetch_seq;
    plan.whole_pages = whole_pages.has_value() ? *whole_pages : at::Tensor();
    TORCH_CHECK(!plan.whole_pages.defined() ||
                    (plan.whole_pages.is_cuda() &&
                     plan.whole_pages.scalar_type() == at::kByte &&
                     plan.whole_pages.dim() == 1 &&
                     plan.whole_pages.is_contiguous()),
                "whole_pages must be a contiguous 1D CUDA uint8 tensor");
    spec.source_cache = source_cache;
    spec.required_fetch_seq = fetch_seq;
    spec.staging_slot_base = slot_base;
    spec.staging_slot_count = slot_count;
    plan.page_ids = page_ids;
    plan.remote_pages = remote_pages;
    plan.token_to_req = token_to_req;
    plan.is_valid = is_valid;
    plan.staging_partition = partition;
    return submit_writeback(std::move(worker), std::move(spec),
                            prepared.table_gpu, std::move(plan), stream,
                            timeout_s);
  }

  WritebackSubmission submit_writeback(std::shared_ptr<WritebackWorker> worker,
                                       WritebackTaskSpec spec,
                                       const at::Tensor& table_gpu,
                                       WritebackPlanSpec plan, int64_t stream,
                                       double timeout_s = 30.0) {
    // register_plan already reports its own cost. This covers the ring around
    // it, which no counter reached: the argument validation, building the task
    // record at padded-batch width, and the handover into a lane queue.
    const bool trace = admission_trace_enabled();
    const int64_t t_enter = trace ? now_ns() : 0;
    spec.record_step = MissRecorder::instance().step();
    TORCH_CHECK(worker && worker->state_->lru == lru_,
                "planner and writeback worker must share the same LRU");
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(!stop_, "admission worker stopped");
    }
    const size_t n = spec.request_ids.size();
    TORCH_CHECK(
        plan.num_requests >= 0 && static_cast<size_t>(plan.num_requests) >= n &&
            plan.request_ordinals.size() == n && plan.prompt_lens.size() == n &&
            plan.access_steps.size() == n &&
            spec.request_generations.size() == n &&
            spec.row_indices.size() == n && spec.row_lens.size() == n &&
            plan.tokens_per_page > 0 && plan.staging_partition >= 0,
        "invalid native planner request metadata");
    std::set<int64_t> ordinals;
    for (size_t i = 0; i < n; ++i) {
      TORCH_CHECK(
          plan.request_ordinals[i] >= 0 &&
              plan.request_ordinals[i] < plan.num_requests &&
              ordinals.insert(plan.request_ordinals[i]).second &&
              plan.prompt_lens[i] >= 0 && plan.access_steps[i] >= 0,
          "invalid native planner ordinal, prompt length or access step");
    }
    TORCH_CHECK(
        plan.page_ids.defined() && plan.page_ids.is_cuda() &&
            plan.page_ids.get_device() == worker->state_->device,
        "plan detection inputs must be CUDA tensors on the worker device");
    for (const at::Tensor* input : {&plan.page_ids, &plan.remote_pages,
                                    &plan.token_to_req, &plan.is_valid}) {
      TORCH_CHECK(
          input->defined() && input->device() == plan.page_ids.device() &&
              input->layout() == at::kStrided,
          "plan detection inputs must be strided tensors on one CUDA device");
    }
    TORCH_CHECK(plan.page_ids.numel() == plan.remote_pages.numel() &&
                    plan.token_to_req.numel() == plan.is_valid.numel() &&
                    (plan.token_to_req.numel() == 0 ||
                     plan.page_ids.numel() % plan.token_to_req.numel() == 0),
                "plan detection input element counts do not match");
    const int64_t t_validated = trace ? now_ns() : 0;
    auto task = std::make_shared<AdmissionTask>();
    task->kind = TaskKind::PLAN_ONLY;
    task->record_step = spec.record_step;
    task->page_ids = std::move(plan.page_ids);
    task->remote_pages = std::move(plan.remote_pages);
    task->token_to_req = std::move(plan.token_to_req);
    task->is_valid = std::move(plan.is_valid);
    task->layer_name = spec.layer_name;
    task->group_idx = spec.group_idx;
    task->num_requests = plan.num_requests;
    task->tokens_per_page = plan.tokens_per_page;
    task->staging_partition = plan.staging_partition;
    task->whole_pages = std::move(plan.whole_pages);
    task->fused_packed = plan.fused_packed;
    task->fused_packed_pages_cap = plan.fused_packed_pages_cap;
    task->fused_packed_flag_len = plan.fused_packed_flag_len;
    task->fused_packed_counts = plan.fused_packed_counts;
    task->native_ordinals = std::move(plan.request_ordinals);
    task->native_results.reserve(n);
    task->request_ids.resize(plan.num_requests);
    task->request_generations.emplace(plan.num_requests, 0);
    task->prompt_lens.emplace(plan.num_requests, 0);
    task->access_steps.resize(plan.num_requests, 0);
    task->row_indices.resize(plan.num_requests, -1);
    task->row_lengths.resize(plan.num_requests, 0);
    task->block_rows.resize(plan.num_requests);
    task->pinned_by_req.emplace(plan.num_requests);
    for (size_t i = 0; i < n; ++i) {
      const size_t r = static_cast<size_t>(task->native_ordinals[i]);
      task->request_ids[r] = spec.request_ids[i];
      (*task->request_generations)[r] = spec.request_generations[i];
      (*task->prompt_lens)[r] = plan.prompt_lens[i];
      task->access_steps[r] = plan.access_steps[i];
      task->row_indices[r] = spec.row_indices[i];
      task->row_lengths[r] = spec.row_lens[i];
    }
    const int64_t t_task_built = trace ? now_ns() : 0;
    std::vector<std::vector<int64_t>> rows, pins;
    auto submission =
        worker->register_plan(spec, table_gpu, task, stream, timeout_s, rows,
                              pins, task->inputs_ready);
    // A rejected registration leaves the remaining segments unexecuted, so
    // recording it would mix two different code paths into one distribution.
    if (submission.status != "accepted") return submission;
    const int64_t t_registered = trace ? now_ns() : 0;
    task->native_ticket = submission.ticket;
    task->tag = submission.ticket.sequence;
    for (size_t i = 0; i < n; ++i) {
      const size_t r = static_cast<size_t>(task->native_ordinals[i]);
      task->block_rows[r] = std::move(rows[i]);
      (*task->pinned_by_req)[r] = std::move(pins[i]);
    }
    const int64_t t_rows_moved = trace ? now_ns() : 0;
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(!stop_, "admission worker stopped");
      Lane& lane =
          *lanes_[static_cast<size_t>(plan.staging_partition) % lanes_.size()];
      task->native_worker = worker;
      task->submit_ns = admission_trace_enabled() ? now_ns() : 0;
      lane.queue.push_back(task);
    } catch (...) {
      const auto error = std::current_exception();
      task->native_worker.reset();
      // The caller has not returned to launch attention. The supplied stream
      // therefore also retires this failed registration's detection inputs.
      worker->cancel_native(submission.ticket, stream);
      worker->deliver_plan(submission.ticket, {}, true, error, std::move(task));
      throw;
    }
    cv_.notify_all();
    if (trace) {
      // `other` is the residual: total minus every named segment. The point of
      // printing it is that a large residual means the cost is somewhere these
      // names do not reach. `register` should reproduce the existing
      // register_plan line, which makes it a built-in cross-check.
      static thread_local PhaseStats s_validate, s_build, s_register, s_rows,
          s_enqueue, s_total;
      const int64_t t_end = now_ns();
      s_validate.add(t_validated - t_enter);
      s_build.add(t_task_built - t_validated);
      s_register.add(t_registered - t_task_built);
      s_rows.add(t_rows_moved - t_registered);
      s_enqueue.add(t_end - t_rows_moved);
      s_total.add(t_end - t_enter);
      if (s_total.count % kTraceEvery == 0) {
        const double total = s_total.p50_ms();
        const double validate = s_validate.p50_ms(), build = s_build.p50_ms();
        const double reg = s_register.p50_ms(), rows_ms = s_rows.p50_ms();
        const double enqueue = s_enqueue.p50_ms();
        std::fprintf(stderr,
                     "ukv-admission submit_writeback: n=%lld total_p50=%.3fms "
                     "p99=%.3f max=%.3f | validate=%.3f task_build=%.3f "
                     "register=%.3f rows_move=%.3f enqueue=%.3f other=%.3f | "
                     "reqs=%lld pad=%lld\n",
                     static_cast<long long>(s_total.count), total,
                     s_total.p99_ms(), s_total.max_ms(), validate, build, reg,
                     rows_ms, enqueue,
                     total - validate - build - reg - rows_ms - enqueue,
                     static_cast<long long>(n),
                     static_cast<long long>(plan.num_requests));
        for (PhaseStats* stat : {&s_validate, &s_build, &s_register, &s_rows,
                                 &s_enqueue, &s_total}) {
          stat->reset_window();
        }
      }
    }
    return submission;
  }

  std::vector<AdmitPlanResult> wait_plan(int64_t tag) {
    auto task = consume_plan(tag);
    if (task->plan_error != nullptr) {
      std::rethrow_exception(task->plan_error);
    }
    return std::move(task->plan_results);
  }

  void discard_plan(int64_t tag) {
    // Cleanup must not mask an attention/fetch error with a retired planning
    // error. Unknown tags and unretired inputs still fail in consume_plan.
    auto task = consume_plan(tag);
  }

  bool has_plan(int64_t tag) {
    std::lock_guard<std::mutex> lock(mutex_);
    return plans_.count(tag) != 0;
  }

  int64_t plan_completed_count() const {
    return plan_completed_count_.load(std::memory_order_relaxed);
  }

  int64_t plan_worker_tid() const {
    return plan_worker_tid_.load(std::memory_order_relaxed);
  }

  void pause_plans_for_test(bool paused) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      plans_paused_ = paused;
    }
    cv_.notify_all();
  }

  void wait_plan_started_for_test(int64_t tag) {
    std::unique_lock<std::mutex> lock(mutex_);
    TORCH_CHECK(plans_.count(tag) != 0, "unknown or consumed plan tag ", tag);
    cv_.wait(lock, [&] {
      auto it = plans_.find(tag);
      return it == plans_.end() || it->second->plan_started;
    });
    TORCH_CHECK(plans_.count(tag) != 0, "unknown or consumed plan tag ", tag);
  }

  void wait_plan_input_reads_started_for_test(int64_t tag,
                                              double timeout_s = 5.0) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto it = plans_.find(tag);
    TORCH_CHECK(it != plans_.end(), "unknown or consumed plan tag ", tag);
    // Re-find the monotonic tag after each wake; a concurrent consumer may
    // remove it, so this waiter keeps no final Tensor owner under mutex_.
    TORCH_CHECK(cv_.wait_until(lock, deadline_after(timeout_s),
                               [&] {
                                 auto current = plans_.find(tag);
                                 return current == plans_.end() ||
                                        current->second->input_reads_started ||
                                        current->second->plan_done ||
                                        thread_failure_;
                               }),
                "AdmissionWorker timed out waiting for plan input reads");
    it = plans_.find(tag);
    TORCH_CHECK(it != plans_.end() && it->second->input_reads_started,
                "plan stopped or was consumed before input reads");
  }

  void set_thread_exit_tensor_for_test(at::Tensor tensor,
                                       double timeout_s = 5.0,
                                       bool use_pthread_key = false) {
    TORCH_CHECK(tensor.defined(), "thread-exit test tensor must be defined");
    std::unique_lock<std::mutex> lock(mutex_);
    TORCH_CHECK(!stop_ && !thread_exit_tensor_set_,
                "thread-exit tensor must be set once before shutdown");
    if (use_pthread_key) {
      const int error =
          pthread_key_create(&thread_exit_key_, [](void* pointer) {
            auto* worker = static_cast<AdmissionWorker*>(pointer);
            // Gate the second destructor pass, after every first-pass callback
            // (including a future's at-thread-exit notification) has run.
            if (!worker->thread_exit_key_rearmed_) {
              worker->thread_exit_key_rearmed_ = true;
              if (pthread_setspecific(worker->thread_exit_key_, worker) != 0)
                std::terminate();
              return;
            }
            worker->thread_exit_tensor_.reset();
          });
      TORCH_CHECK(error == 0, "cannot create thread-exit test key: ", error);
      thread_exit_key_created_ = true;
    }
    thread_exit_tensor_ = std::move(tensor);
    thread_exit_tensor_set_ = true;
    cv_.notify_all();
    TORCH_CHECK(
        cv_.wait_until(
            lock, deadline_after(timeout_s),
            [&] { return thread_exit_tensor_installed_ || thread_failure_; }) &&
            thread_exit_tensor_installed_,
        "thread-exit tensor installation timed out");
  }

  void wait_shutdown_started_for_test(double timeout_s = 5.0) {
    std::unique_lock<std::mutex> lock(mutex_);
    TORCH_CHECK(cv_.wait_until(lock, deadline_after(timeout_s),
                               [&] { return joining_; }),
                "AdmissionWorker timed out waiting for shutdown to start");
  }

  void shutdown(double timeout_s = 30.0) {
    const auto deadline = deadline_after(timeout_s);
    std::unique_lock<std::mutex> lock(mutex_);
    shutdown_attempted_ = true;
    stop_ = true;
    cv_.notify_all();
    TORCH_CHECK(cv_.wait_until(lock, deadline, [&] { return !joining_; }),
                "AdmissionWorker shutdown timed out behind another closer");
    if (closed_) return;
    for (const auto& lane : lanes_) {
      TORCH_CHECK(!lane->started ||
                      lane->joined.load(std::memory_order_acquire) ||
                      !pthread_equal(lane->thread, pthread_self()),
                  "AdmissionWorker cannot join its own lane; retain worker");
    }
    joining_ = true;
    cv_.notify_all();
    try {
      lock.unlock();
      for (const auto& lane : lanes_) {
        if (!lane->started || lane->joined.load(std::memory_order_acquire))
          continue;
        for (;;) {
          // A C++ TLS notification can precede pthread-key destructors. Only
          // a successful nonblocking join proves all thread cleanup finished.
          const int error = pthread_tryjoin_np(lane->thread, nullptr);
          if (error == 0) {
            lane->joined.store(true, std::memory_order_release);
            break;
          }
          TORCH_CHECK(error == EBUSY, "AdmissionWorker join failed: ", error);
          TORCH_CHECK(
              Clock::now() < deadline,
              "AdmissionWorker shutdown timed out waiting for thread exit");
          lock.lock();
          cv_.wait_until(
              lock,
              std::min(deadline, Clock::now() + std::chrono::milliseconds(1)));
          lock.unlock();
        }
      }
      lock.lock();
      if (thread_failure_) std::rethrow_exception(thread_failure_);
      TORCH_CHECK(!inputs_unretired_,
                  "plan inputs not retired after shutdown; retain worker");
      for (const auto& item : plans_) {
        TORCH_CHECK(item.second->inputs_retired,
                    "plan inputs not retired after shutdown; retain plan tag ",
                    item.first);
      }
      local_quiescent_ = true;
      closed_ = true;
      joining_ = false;
      cv_.notify_all();
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      joining_ = false;
      cv_.notify_all();
      throw;
    }
  }

  bool threads_exited() const {
    for (const auto& lane : lanes_) {
      if (lane->started && !lane->joined.load(std::memory_order_acquire))
        return false;
    }
    return true;
  }

  bool local_quiescent() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return local_quiescent_;
  }

  bool closed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_;
  }

  // Record the grouping D2H's ordering edge NOW, on the caller's stream.
  //
  // The D2H only consumes the miss-detection outputs, but submit() runs after
  // the peer-fetch publish has queued four more kernels (mark / count /
  // publish / map_staging_token_indices). Recording the edge in submit()
  // therefore made the worker wait out ~46us of GPU work per layer that it has
  // no dependency on. Called right after the detect kernel is queued, this
  // pulls the edge back to the actual dependency.
  //
  // Marking without a following submit() is harmless: the next mark simply
  // takes the next ring slot and the stale one is never waited on. The layer
  // name scopes the mark so a submit() can never adopt another layer's edge,
  // which would be an edge recorded *before* its own detect.
  void mark_inputs_ready(std::string layer_name) {
    cudaEvent_t event = next_ring_event();
    record(event);
    std::lock_guard<std::mutex> lock(mutex_);
    marked_inputs_ready_ = event;
    marked_inputs_ready_layer_ = std::move(layer_name);
  }

  // How many submits adopted an early mark, and how many recorded their own
  // edge instead. Exposed so a test can assert the claim contract directly
  // rather than inferring it from a phase timing that the GPU lag dominates.
  int64_t marks_claimed() const {
    return marks_claimed_.load(std::memory_order_relaxed);
  }
  int64_t marks_self_recorded() const {
    return marks_self_recorded_.load(std::memory_order_relaxed);
  }
  int64_t fused_groupings() const {
    return fused_groupings_.load(std::memory_order_relaxed);
  }

  // Record that the staging-consuming kernels (attention) have been queued on
  // the calling thread's stream; the worker's copies order behind this.
  // The event is caller-owned (a reused ring slot on the Python side): it
  // arrives already recorded on the consuming stream, and this worker never
  // destroys it.
  void signal_consumed(int64_t tag, int64_t consumed_event) {
    cudaEvent_t event = reinterpret_cast<cudaEvent_t>(consumed_event);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = inflight_.find(tag);
    if (it == inflight_.end()) {
      // The task already finished without needing the event.
      return;
    }
    it->second->consumed = event;
    it->second->consumed_set = true;
    cv_.notify_all();
  }

  // Block until the layer's admission is fully done: copies complete on the
  // device, LRU committed, and return the applied remaps for the caller to
  // patch the block table. This is the pipeline's only host synchronization.
  // The device-side wait happened on the worker thread (B-2), so this is a
  // pure condition-variable wait.
  std::vector<RemapEntry> wait_result(int64_t tag) {
    Done done;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return done_.count(tag) > 0; });
      done = std::move(done_[tag]);
      done_.erase(tag);
    }
    if (done.error != nullptr) {
      std::rethrow_exception(done.error);
    }
    return std::move(done.applied);
  }

  // Same wait, but discards the remaps: used when the block table was
  // already patched and the Python mirror replayed on the worker thread.
  void wait_result_discard(int64_t tag) {
    Done done;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return done_.count(tag) > 0; });
      done = std::move(done_[tag]);
      done_.erase(tag);
    }
    if (done.error != nullptr) {
      std::rethrow_exception(done.error);
    }
  }

  // Bind the caller's current stream behind this task's admission copies
  // WITHOUT waiting out the device. Waits (host-side, on recorded_cv_) only
  // until the worker has ENQUEUED the copies and recorded the per-partition
  // event; the cudaStreamWaitEvent then carries completion on the device
  // timeline. A task that already left inflight_ is complete on the device
  // (done_ was published after the worker's own eventSync), so no wait is
  // bound — but a stored error is rethrown so drain still propagates worker
  // failures. Entries the worker self-consumed via its completion callback
  // never reach done_, so a missing entry means success.
  void wait_copies_on_stream(int64_t tag) {
    cudaEvent_t copies_done = nullptr;
    std::exception_ptr error = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      recorded_cv_.wait(lock, [&] {
        auto it = inflight_.find(tag);
        return it == inflight_.end() || it->second->copies_done_recorded;
      });
      auto it = inflight_.find(tag);
      if (it != inflight_.end()) {
        copies_done = it->second->copies_done_event;
      } else {
        auto dit = done_.find(tag);
        if (dit != done_.end()) {
          if (dit->second.error != nullptr) {
            error = dit->second.error;
          }
          done_.erase(dit);
        }
      }
    }
    if (error != nullptr) {
      std::rethrow_exception(error);
    }
    if (copies_done != nullptr) {
      C10_CUDA_CHECK(cudaStreamWaitEvent(
          c10::cuda::getCurrentCUDAStream().stream(), copies_done, 0));
    }
  }

  // Full rendezvous for the step boundary: wait until the task's completion
  // callback actually ran (mirror replay + commit included — they follow the
  // copies record, so wait_copies_on_stream does not cover them). A task
  // that failed before its callback still lands in done_; rethrow that.
  void wait_callback_done(int64_t tag) {
    std::exception_ptr error = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] {
        return callback_done_.count(tag) > 0 || done_.count(tag) > 0;
      });
      auto cit = callback_done_.find(tag);
      if (cit != callback_done_.end()) {
        callback_done_.erase(cit);
        return;
      }
      auto dit = done_.find(tag);
      if (dit != done_.end()) {
        if (dit->second.error != nullptr) {
          error = dit->second.error;
        }
        done_.erase(dit);
      }
    }
    if (error != nullptr) {
      std::rethrow_exception(error);
    }
  }

  // Hand the main thread every remap staged since the last call, in the order
  // the workers applied them, and clear the staging area. Ordering matters:
  // two remaps may touch the same (request, page), and the mirror must end up
  // agreeing with the block table, which the workers wrote in this same order.
  std::vector<RemapEntry> take_pending_mirror_replay() {
    std::vector<RemapEntry> out;
    std::lock_guard<std::mutex> lock(replay_mutex_);
    out.swap(pending_replay_);
    return out;
  }

  // Apply every staged remap into the runner's Python block-id mirror and
  // return how many landed. Called on the main thread (the caller holds the
  // GIL), replacing an equivalent Python loop that cost ~2.1us per remap
  // against ~0.7us here.
  //
  // Two properties carry the speedup:
  //
  //   * the target row depends only on (request_id, group_idx) — never on the
  //     layer — so remaps are grouped by row and each row's Python objects are
  //     resolved once instead of once per remap. The staging order is by
  //     layer, which interleaves rows and defeats any single-slot cache;
  //   * the grouping is a STABLE sort, so within one row the workers' original
  //     application order survives. Two remaps touching the same page must
  //     land in that order or the mirror disagrees with the block table.
  int64_t replay_mirror_patches(py::object mirror_requests) {
    const bool trace = admission_trace_enabled();
    const int64_t t0 = trace ? now_ns() : 0;
    std::vector<RemapEntry> remaps;
    std::vector<uint32_t> order;
    {
      // Staging fetch and grouping are pure integer/string work. Holding the
      // interpreter across them would block every other thread for no reason,
      // so only the apply loop below runs under the GIL.
      py::gil_scoped_release release;
      remaps = take_pending_mirror_replay();
      order.resize(remaps.size());
      for (uint32_t i = 0; i < order.size(); ++i) {
        order[i] = i;
      }
      std::stable_sort(order.begin(), order.end(),
                       [&remaps](uint32_t a, uint32_t b) {
                         const RemapEntry& ra = remaps[a];
                         const RemapEntry& rb = remaps[b];
                         if (ra.group_idx != rb.group_idx) {
                           return ra.group_idx < rb.group_idx;
                         }
                         return ra.request_id < rb.request_id;
                       });
    }
    if (remaps.empty() || mirror_requests.is_none()) {
      return 0;
    }
    const int64_t t_sorted = trace ? now_ns() : 0;

    const py::dict mirror = py::cast<py::dict>(mirror_requests);
    int64_t applied = 0;
    int64_t dropped_no_row = 0, dropped_victim_range = 0,
            dropped_incoming_range = 0;
    std::string_view row_rid;
    int64_t row_group = -1;
    bool row_valid = false;
    bool row_is_list = false;
    py::object row;
    int64_t row_len = 0;
    for (const uint32_t idx : order) {
      const RemapEntry& remap = remaps[idx];
      const std::string_view rid(remap.request_id);
      if (!row_valid || row_rid != rid || row_group != remap.group_idx) {
        row_rid = rid;
        row_group = remap.group_idx;
        row_valid = false;
        // The scheduler drops finished requests, so a staged patch may have
        // no live mirror entry left. The block table is already correct.
        if (mirror.contains(remap.request_id)) {
          py::object entry = mirror[py::str(remap.request_id)];
          py::object block_ids = entry.attr("block_ids");
          if (remap.group_idx >= 0 &&
              remap.group_idx < static_cast<int64_t>(py::len(block_ids))) {
            row = block_ids.attr("__getitem__")(remap.group_idx);
            row_is_list = PyList_Check(row.ptr());
            row_len = row_is_list
                          ? static_cast<int64_t>(PyList_GET_SIZE(row.ptr()))
                          : static_cast<int64_t>(py::len(row));
            row_valid = true;
          }
        }
      }
      if (!row_valid) {
        // Dropped: the request is gone from the mirror, or its group index no
        // longer resolves. The comment above says "the block table is already
        // correct", which holds for the TABLE -- but the LRU's row_snapshot
        // still carries this remap, so a drop here is exactly a place where the
        // two accounts diverge. Counted so the drop rate can be compared
        // against the ~33 symmetric mismatches sync_row observes.
        if (trace) ++dropped_no_row;
        continue;
      }
      // Out-of-range halves are also silent divergences: commit mirrored both
      // ends into row_snapshot, but only the in-range end reaches the mirror.
      if (trace) {
        if (remap.victim_logical_page_id < 0 ||
            remap.victim_logical_page_id >= row_len) {
          ++dropped_victim_range;
        }
        if (remap.logical_page_id < 0 || remap.logical_page_id >= row_len) {
          ++dropped_incoming_range;
        }
      }
      // PyList_SetItem rather than row.attr("__setitem__"): the latter costs an
      // attribute lookup plus a bound-method call and a tuple build per write.
      // row_is_list was checked when the row was resolved.
      if (remap.victim_logical_page_id >= 0 &&
          remap.victim_logical_page_id < row_len) {
        set_row_item(row, remap.victim_logical_page_id, kRemotePageBlockId,
                     row_is_list);
      }
      if (remap.logical_page_id >= 0 && remap.logical_page_id < row_len) {
        set_row_item(row, remap.logical_page_id, remap.target_block_id,
                     row_is_list);
      }
      ++applied;
    }
    if (trace) {
      static PhaseStats s_sort, s_apply, s_count;
      s_sort.add(t_sorted - t0);
      s_apply.add(now_ns() - t_sorted);
      s_count.add(applied);
      if (s_sort.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-replay batch: n=%lld sort=%.3fms(no GIL) "
                     "apply=%.3fms(GIL) remaps=%.0f | staged=%zu "
                     "dropped_no_row=%lld dropped_victim=%lld "
                     "dropped_incoming=%lld\n",
                     static_cast<long long>(s_sort.count), s_sort.p50_ms(),
                     s_apply.p50_ms(), s_count.p50_ms() * 1e6, remaps.size(),
                     static_cast<long long>(dropped_no_row),
                     static_cast<long long>(dropped_victim_range),
                     static_cast<long long>(dropped_incoming_range));
        for (PhaseStats* s : {&s_sort, &s_apply, &s_count}) {
          s->reset_window();
        }
      }
    }
    return applied;
  }

  // One row-slot write. Lists take the direct C-API path; anything else falls
  // back to the generic protocol so a non-list mirror still works.
  static void set_row_item(const py::object& row, int64_t index, int64_t value,
                           bool row_is_list) {
    if (row_is_list) {
      // PyList_SetItem steals the value reference.
      PyList_SetItem(row.ptr(), static_cast<Py_ssize_t>(index),
                     PyLong_FromLongLong(value));
      return;
    }
    row.attr("__setitem__")(static_cast<ssize_t>(index), py::int_(value));
  }

  bool mirror_replay_deferred() const { return mirror_replay_deferred_; }
  // Whether the per-step Python mirror replay runs at all; see
  // mirror_replay_enabled(). Exposed so tests branch on the live mode instead
  // of assuming one.
  bool mirror_replay_active() const { return mirror_replay_enabled(); }

  // Test hook: stage remaps as if a worker had produced them, so the replay's
  // ordering contract can be exercised without driving a real admission.
  void stage_mirror_replay_for_test(const std::vector<RemapEntry>& remaps) {
    std::lock_guard<std::mutex> lock(replay_mutex_);
    pending_replay_.insert(pending_replay_.end(), remaps.begin(), remaps.end());
  }

  // Drop a released plan owner's tensor, worker and error references on the
  // calling thread, where the last of them may run Python teardown. Only
  // plain host containers stay behind. An owner someone else still holds
  // (the quarantine self-hold) just loses this reference.
  static void release_owner_references(std::shared_ptr<void>& owner) {
    if (!owner) return;
    if (owner.use_count() != 1) {
      owner.reset();
      return;
    }
    auto* task = static_cast<AdmissionTask*>(owner.get());
    for (at::Tensor* tensor :
         {&task->page_ids, &task->remote_pages, &task->token_to_req,
          &task->is_valid, &task->staging_cache, &task->persistent_cache,
          &task->block_table_cpu, &task->block_table_gpu,
          &task->block_table_row_lens}) {
      tensor->reset();
    }
    task->grouping_keepalive.clear();
    task->native_worker.reset();
    task->plan_error = nullptr;
  }

 private:
  enum class TaskKind { AUTOMATIC, PLAN_ONLY };

  struct AdmissionTask {
    TaskKind kind = TaskKind::AUTOMATIC;
    int64_t tag = 0;
    at::Tensor page_ids, remote_pages, token_to_req, is_valid;
    at::Tensor staging_cache, persistent_cache;
    std::string layer_name;
    int64_t group_idx = 0;
    std::vector<std::optional<std::string>> request_ids;
    std::optional<std::vector<int64_t>> request_generations;
    std::optional<std::vector<int64_t>> prompt_lens;
    std::vector<int64_t> access_steps;
    std::vector<std::vector<int64_t>> block_rows;
    std::optional<std::vector<std::vector<int64_t>>> pinned_by_req;
    std::vector<int64_t> row_lengths;
    // The map owns the result until wait/discard consumes it. Only the worker
    // writes retirement fields; readers inspect them after plan_done under
    // mutex_. No Python objects are accessed by the planning thread.
    std::vector<AdmitPlanResult> plan_results;
    std::shared_ptr<WritebackWorker> native_worker;
    WritebackTicket native_ticket;
    std::vector<int64_t> native_ordinals;
    std::vector<AdmitPlanResult> native_results;
    std::exception_ptr plan_error;
    bool plan_started = false;
    bool plan_done = false;
    bool input_reads_started = false;
    bool inputs_retired = false;
    cudaStream_t input_stream = nullptr;
    std::vector<at::Tensor> grouping_keepalive;
    // See WritebackPlanSpec::whole_pages.
    at::Tensor whole_pages;
    // See WritebackPlanSpec::fused_packed.
    int64_t fused_packed = 0;
    int64_t fused_packed_pages_cap = 0;
    int64_t fused_packed_flag_len = 0;
    bool fused_packed_counts = false;
    // Fatal CUDA errors can leave reads unprovably retired. This self-hold
    // deliberately quarantines their storage even beyond worker destruction.
    std::shared_ptr<AdmissionTask> unretired_hold;
    int64_t tokens_per_page = 0;
    int64_t num_requests = 0;
    int64_t staging_slot_base = 0;
    cudaEvent_t inputs_ready = nullptr;
    cudaEvent_t consumed = nullptr;
    bool consumed_set = false;
    // Fetch-landed edge inputs (peer-fetch path). When control_ptr is
    // non-zero the worker spins on completion_seq == fetch_seq on its own
    // stream instead of waiting for the consumed event.
    int64_t control_ptr = 0;
    int64_t fetch_seq = 0;
    // Block-table patch inputs: the authoritative CPU table, its GPU mirror,
    // per-row valid lengths, per-request row indices, and the optional Python
    // block-id mirror dict for on-thread replay.
    at::Tensor block_table_cpu;
    at::Tensor block_table_gpu;
    at::Tensor block_table_row_lens;
    std::vector<int64_t> row_indices;
    PyObject* mirror_requests = nullptr;  // stolen reference (eager mode only)
    // Whether the caller supplied a mirror at all. In deferred mode no
    // reference is held, so this is what selects the staging path.
    bool wants_mirror_replay = false;
    PyObject* on_complete = nullptr;  // stolen reference, None if unset
    int64_t staging_partition = 0;
    // The per-partition persistent copies-done event once recorded; the main
    // thread's drain reads these under mutex_ to bind its stream wait.
    cudaEvent_t copies_done_event = nullptr;
    bool copies_done_recorded = false;
    // Trace-only: when submit() queued this task, so the lane can report the
    // cv wakeup latency it actually paid.
    int64_t submit_ns = 0;
    // MissRecorder step stamped at submission; -1 outside the window.
    int64_t record_step = -1;
  };

  struct Done {
    std::vector<RemapEntry> applied;
    cudaEvent_t copies_done = nullptr;
    std::exception_ptr error;
  };

  // One lane per staging arena partition. `queue` is guarded by mutex_ and
  // signaled by cv_ (shared, so the task maps stay under one lock); `thread`
  // and `index` are set once at construction and read-only after.
  struct Lane {
    std::deque<std::shared_ptr<AdmissionTask>> queue;
    AdmissionWorker* worker = nullptr;
    pthread_t thread{};
    bool started = false;
    std::atomic<bool> joined{false};
    int index = 0;
  };

  explicit AdmissionWorker(std::shared_ptr<WorkerLru> lru,
                           int64_t fetch_landed_addr, int64_t group_pages_addr,
                           int64_t group_pages_counts_addr = 0,
                           int64_t group_pages_packed_addr = 0)
      : lru_(std::move(lru)),
        fetch_landed_fn_(reinterpret_cast<FetchLandedFn>(fetch_landed_addr)),
        group_pages_fn_(reinterpret_cast<GroupPagesFn>(group_pages_addr)),
        group_pages_counts_fn_(
            reinterpret_cast<GroupPagesCountsFn>(group_pages_counts_addr)),
        group_pages_packed_fn_(
            reinterpret_cast<GroupPagesPackedFn>(group_pages_packed_addr)) {
    TORCH_CHECK(lru_, "AdmissionWorker requires a WorkerLru");
    const int lanes = configured_lanes();
    lanes_.reserve(static_cast<size_t>(lanes));
    for (int i = 0; i < lanes; ++i) {
      lanes_.push_back(std::make_unique<Lane>());
      lanes_.back()->index = i;
    }
  }

  void start_lanes() {
    for (auto& owner : lanes_) {
      Lane* lane = owner.get();
      lane->worker = this;
      const int error = pthread_create(
          &lane->thread, nullptr,
          [](void* pointer) -> void* {
            auto* lane = static_cast<Lane*>(pointer);
            AdmissionWorker* worker = lane->worker;
            try {
              worker->run(*lane);
            } catch (...) {
              std::lock_guard<std::mutex> lock(worker->mutex_);
              if (!worker->thread_failure_)
                worker->thread_failure_ = std::current_exception();
              worker->stop_ = true;
              worker->cv_.notify_all();
            }
            return nullptr;
          },
          lane);
      TORCH_CHECK(error == 0, "cannot start AdmissionWorker lane: ", error);
      lane->started = true;
    }
  }

  static void dispose(AdmissionWorker* worker) noexcept {
    auto finish = [worker] {
      // Never add another timeout after an explicit failed shutdown. Keeping
      // this entire allocation also preserves raw this, lanes, LRU and tasks.
      if (!worker->shutdown_attempted_.load(std::memory_order_acquire)) {
        try {
          worker->shutdown(30.0);
        } catch (...) {
        }
      }
      if (worker->closed_.load(std::memory_order_acquire)) delete worker;
    };
    if (PyGILState_Check()) {
      PyThreadState* state = PyEval_SaveThread();
      finish();
      PyEval_RestoreThread(state);
    } else {
      finish();
    }
  }

  static Clock::time_point deadline_after(double timeout_s) {
    TORCH_CHECK(
        std::isfinite(timeout_s) && timeout_s >= 0 && timeout_s <= 86400,
        "timeout_s must be finite and in [0, 86400]");
    return Clock::now() + std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double>(timeout_s));
  }

  void check_plan_tag_locked(int64_t tag) const {
    TORCH_CHECK(!stop_, "admission worker stopped");
    TORCH_CHECK(!last_plan_tag_.has_value() || tag > *last_plan_tag_,
                "plan tags must increase monotonically and cannot be reused");
  }

  std::shared_ptr<AdmissionTask> consume_plan(int64_t tag) {
    std::shared_ptr<AdmissionTask> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      auto it = plans_.find(tag);
      TORCH_CHECK(it != plans_.end(), "unknown or consumed plan tag ", tag);
      task = it->second;
      cv_.wait(lock, [&] { return task->plan_done; });
      TORCH_CHECK(plans_.count(tag) != 0, "unknown or consumed plan tag ", tag);
      TORCH_CHECK(task->inputs_retired,
                  "plan inputs not retired; retain buffers for plan tag ", tag);
      plans_.erase(tag);
    }
    cv_.notify_all();
    // TensorImpl destruction may acquire the GIL: never drop the final task
    // reference while holding mutex_, including on an error/duplicate wait.
    return task;
  }

  static void retire_failed_plan_inputs(AdmissionTask& task) {
    if (task.inputs_retired) {
      return;
    }
    if (!task.input_reads_started) {
      task.inputs_retired = true;
      return;
    }
    try {
      const c10::cuda::CUDAGuard guard(task.page_ids.device());
      task.inputs_retired =
          cudaStreamSynchronize(task.input_stream) == cudaSuccess;
    } catch (...) {
      // A failed guard/sync does not prove that the device stopped reading.
    }
  }

  static cudaEvent_t make_event() {
    cudaEvent_t event;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
  }

  // Ring of inputs-ready events, created once and never destroyed.
  //
  // A per-task create/destroy pair used to sit on the main thread's submit and
  // the worker's dequeue. A ring removes both, and it is what lets
  // mark_inputs_ready() hand an event to a submit() that may never come: an
  // unclaimed slot is just skipped on the next wrap. Sized far above the
  // in-flight bound (one task per arena partition, three today), so a slot is
  // long since waited on before it comes round again.
  cudaEvent_t next_ring_event() {
    std::lock_guard<std::mutex> lock(ring_mutex_);
    if (inputs_ready_ring_.empty()) {
      inputs_ready_ring_.resize(kInputsReadyRing, nullptr);
    }
    cudaEvent_t& slot = inputs_ready_ring_[ring_cursor_];
    ring_cursor_ = (ring_cursor_ + 1) % kInputsReadyRing;
    if (slot == nullptr) {
      slot = make_event();
    }
    return slot;
  }

  // Claim the event mark_inputs_ready() left behind, or null when this layer
  // did not mark one. A mark from a different layer is discarded rather than
  // adopted: it predates this layer's detect, so waiting on it would let the
  // grouping D2H race the kernel that writes its inputs.
  cudaEvent_t take_marked_inputs_ready(const std::string& layer_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    cudaEvent_t event = marked_inputs_ready_;
    marked_inputs_ready_ = nullptr;
    if (marked_inputs_ready_layer_ != layer_name) {
      return nullptr;
    }
    return event;
  }

  // Persistent per-partition copies-done event (lazy, never destroyed: the
  // main thread's cudaStreamWaitEvent binds to it on its own schedule, and
  // destroying an event after a wait bound is legal but binding after
  // destroy is not).
  //
  // Its own mutex: lanes reach it concurrently, and while each lane only ever
  // looks up its own partitions, the map's insert is not concurrency-safe on
  // any key. Kept off mutex_ so recording the edge never queues behind a lane
  // planning under the LRU lock.
  cudaEvent_t partition_copies_done_event(int64_t partition) {
    std::lock_guard<std::mutex> lock(partition_events_mutex_);
    auto it = partition_copies_done_.find(partition);
    if (it != partition_copies_done_.end()) {
      return it->second;
    }
    cudaEvent_t event = make_event();
    partition_copies_done_[partition] = event;
    return event;
  }

  static void record(cudaEvent_t event) {
    C10_CUDA_CHECK(
        cudaEventRecord(event, c10::cuda::getCurrentCUDAStream().stream()));
  }

  // The worker's own stream, one per (device, lane), created outside torch's
  // stream pool and reused for every task the lane runs.
  //
  // getStreamFromPool would hand back one of the 32 shared streams, which the
  // main thread also draws from: a trace showed the worker's copies landing on
  // the main thread's busiest stream, where they queue behind a whole layer of
  // attention work instead of overlapping it. Owning the stream also keeps it
  // stable across the layers a lane runs, which the per-partition copies-done
  // events assume — re-drawing from the pool changed the recording stream every
  // task. Keying on the lane preserves that: submit routes a partition to a
  // fixed lane, so a partition's event is always recorded on one stream.
  //
  // Non-blocking so it never implicitly synchronizes with the legacy default
  // stream. Leaked deliberately: the streams live as long as the process, and
  // destroying one while the main thread still holds an event bound to it
  // would be undefined.
  static c10::cuda::CUDAStream dedicated_stream(c10::DeviceIndex device,
                                                int lane) {
    static std::mutex mutex;
    static std::map<std::pair<int, int>, cudaStream_t> streams;
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(static_cast<int>(device), lane);
    auto it = streams.find(key);
    if (it == streams.end()) {
      const c10::cuda::CUDAGuard guard(device);
      cudaStream_t stream = nullptr;
      C10_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      it = streams.emplace(key, stream).first;
    }
    return c10::cuda::getStreamFromExternal(it->second, device);
  }

  // Spin bound for the fetch-landed wait, matching the consumer-side default
  // in peer_fetch.py. A bound exists so a lost producer surfaces as a fault
  // instead of a hung stream; the fault is then observed through the ordinary
  // control-block path (the kernel returns rather than trapping).
  static int64_t completion_wait_iters() {
    static const int64_t iters = [] {
      const char* env =
          std::getenv("VLLM_UKV_PEER_FETCH_COMPLETION_WAIT_ITERS");
      if (env != nullptr) {
        try {
          return static_cast<int64_t>(std::stoll(env));
        } catch (const std::exception&) {
        }
      }
      return static_cast<int64_t>(200000000);
    }();
    return iters;
  }

  void run(Lane& lane) {
    // Name the thread so /proc sampling and py-spy can distinguish it from
    // the python main thread when checking CPU-core placement.
    if (lane.index == 0) {
      pthread_setname_np(pthread_self(), "ukv-admission");
    } else {
      char name[16];
      std::snprintf(name, sizeof(name), "ukv-admit-%d", lane.index);
      pthread_setname_np(pthread_self(), name);
    }
    // Pin to the core the Python topology-aware selector chose. "off"
    // disables; a comma-separated list assigns one core per lane (lane k takes
    // the k-th entry, and a lane past the end of the list stays unpinned rather
    // than doubling up: two admission threads time-sharing one core is the
    // failure mode that made every allreduce wait on the straggling rank).
    // An unset variable auto-selects by PID hash so sibling workers spread
    // across the allowed set.
    {
      const char* core_env = std::getenv("UNIFIED_KV_ADMISSION_CORE");
      int target = -1;
      if (core_env != nullptr && std::string(core_env) == "off") {
        target = -1;  // explicitly disabled
      } else if (core_env != nullptr) {
        const std::string spec(core_env);
        size_t begin = 0;
        int field = 0;
        while (begin <= spec.size()) {
          const size_t comma = spec.find(',', begin);
          const size_t end = comma == std::string::npos ? spec.size() : comma;
          if (field == lane.index) {
            try {
              target = std::stoi(spec.substr(begin, end - begin));
            } catch (const std::exception&) {
              target = -1;
            }
            break;
          }
          if (comma == std::string::npos) {
            break;
          }
          begin = comma + 1;
          ++field;
        }
      } else {
        // Auto-select: hash PID to a core within the allowed set, then step by
        // the lane index so a process's lanes never share one core.
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
          int count = CPU_COUNT(&allowed);
          if (count > 1) {
            target = static_cast<int>((static_cast<uint64_t>(getpid()) +
                                       static_cast<uint64_t>(lane.index)) %
                                      static_cast<uint64_t>(count));
            // Map the hash to the nth allowed core.
            int seen = 0;
            for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
              if (CPU_ISSET(cpu, &allowed)) {
                if (seen == target) {
                  target = cpu;
                  break;
                }
                ++seen;
              }
            }
          }
        }
      }
      if (target >= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(target, &mask);
        sched_setaffinity(0, sizeof(mask), &mask);
      }
    }
    while (true) {
      std::shared_ptr<AdmissionTask> task;
      int64_t depth_at_dequeue = 0;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] {
          return stop_ || !lane.queue.empty() ||
                 (lane.index == 0 && thread_exit_tensor_set_ &&
                  !thread_exit_tensor_installed_);
        });
        if (lane.index == 0 && thread_exit_tensor_set_ &&
            !thread_exit_tensor_installed_) {
          if (thread_exit_key_created_) {
            const int error = pthread_setspecific(thread_exit_key_, this);
            TORCH_CHECK(error == 0,
                        "cannot install thread-exit test key: ", error);
          } else {
            static thread_local at::Tensor exit_tensor;
            exit_tensor = std::move(thread_exit_tensor_);
          }
          thread_exit_tensor_installed_ = true;
          cv_.notify_all();
        }
        if (stop_) {
          // Preserve the automatic path's stop policy, but publish a safe
          // terminal result for every queued plan-only input owner.
          auto next = std::find_if(lane.queue.begin(), lane.queue.end(),
                                   [](const auto& queued) {
                                     return queued->kind == TaskKind::PLAN_ONLY;
                                   });
          if (next == lane.queue.end()) {
            return;
          }
          task = *next;
          lane.queue.erase(next);
        } else if (lane.queue.empty()) {
          continue;
        } else {
          task = lane.queue.front();
          lane.queue.pop_front();
        }
        depth_at_dequeue = static_cast<int64_t>(lane.queue.size()) + 1;
      }
      if (task->kind == TaskKind::PLAN_ONLY) {
        try {
          {
            std::lock_guard<std::mutex> lock(mutex_);
            task->plan_started = true;
            plan_worker_tid_.store(static_cast<int64_t>(syscall(SYS_gettid)),
                                   std::memory_order_relaxed);
          }
          cv_.notify_all();
          {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !plans_paused_; });
            TORCH_CHECK(!stop_,
                        "admission worker stopped before plan input reads");
          }
          process(*task, lane.index);
        } catch (...) {
          task->plan_error = std::current_exception();
          retire_failed_plan_inputs(*task);
        }
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!task->inputs_retired) {
            task->unretired_hold = task;
            // Native handoffs are not kept in plans_; latch their uncertainty
            // before transferring ownership to the writeback executor.
            inputs_unretired_ = true;
          }
          if (task->plan_error == nullptr) {
            plan_completed_count_.fetch_add(1, std::memory_order_relaxed);
          }
          task->plan_done = true;
        }
        cv_.notify_all();
        if (task->native_worker) {
          if (!task->plan_error) {
            for (int64_t ordinal : task->native_ordinals) {
              task->native_results.push_back(
                  std::move(task->plan_results[ordinal]));
            }
          }
          auto worker = std::move(task->native_worker);
          const auto ticket = task->native_ticket;
          const bool retired = task->inputs_retired;
          auto error = task->plan_error;
          auto results = std::move(task->native_results);
          // process() has released the LRU lock; mutex_ is also not held.
          worker->deliver_plan(ticket, std::move(results), retired,
                               std::move(error), std::move(task));
        }
        continue;
      }
      // Handoff cost of the cv rendezvous: submit -> this thread holding the
      // task. This is the entire quantity a spin-wait lane could reduce, and
      // `depth` says whether the lane was even idle when the task arrived (a
      // depth above 1 means the wakeup was not on the critical path at all,
      // because the lane was still busy with the previous task).
      if (admission_trace_enabled()) {
        static thread_local PhaseStats handoff;
        static thread_local int64_t depth_sum = 0, depth_max = 0, idle_hits = 0;
        handoff.add(now_ns() - task->submit_ns);
        depth_sum += depth_at_dequeue;
        depth_max = std::max(depth_max, depth_at_dequeue);
        idle_hits += (depth_at_dequeue == 1) ? 1 : 0;
        if (handoff.count % kTraceEvery == 0) {
          // wake_* is the cv rendezvous cost -- the entire quantity a spin
          // lane could remove. idle_frac is how often the lane was actually
          // waiting when the task arrived; the rest of the time the wakeup
          // was never on the critical path, so a spin would buy nothing.
          std::fprintf(stderr,
                       "ukv-admission handoff: n=%lld wake_p50=%.3fms "
                       "wake_p99=%.3f wake_max=%.3f | depth_mean=%.2f "
                       "depth_max=%lld idle_frac=%.2f\n",
                       static_cast<long long>(handoff.count), handoff.p50_ms(),
                       handoff.p99_ms(), handoff.max_ms(),
                       static_cast<double>(depth_sum) / kTraceEvery,
                       static_cast<long long>(depth_max),
                       static_cast<double>(idle_hits) / kTraceEvery);
          handoff.reset_window();
          depth_sum = 0;
          depth_max = 0;
          idle_hits = 0;
        }
      }
      Done done;
      try {
        done = process(*task, lane.index);
      } catch (...) {
        done.error = std::current_exception();
      }
      // The copies event is the persistent per-partition one: nothing to
      // synchronize or destroy here, even on the error path.
      // Release the mirror reference if process() didn't consume it.
      if (task->mirror_requests != nullptr) {
        // A layer without applied remaps leaves the reference unconsumed. The
        // mirror is the runner's live request dict, whose refcount the main
        // thread mutates concurrently, so the release needs the GIL.
        py::gil_scoped_acquire acquire;
        Py_DECREF(task->mirror_requests);
        task->mirror_requests = nullptr;
      }
      // A consumed event that arrived after process() stopped needing it is
      // still referenced by this task; the ring owns it, so just drop the
      // reference here.
      if (task->consumed_set) {
        task->consumed = nullptr;
      }
      // Drain offload: on success the worker itself runs the completion
      // callback (partition-release bookkeeping) before publishing done_,
      // so the main thread's drain is a pure flag read in steady state. The
      // callback needs the GIL; its failure is routed into done.error like a
      // process() failure so the main thread still observes it.
      bool callback_ran = false;
      if (task->on_complete != nullptr) {
        if (done.error == nullptr) {
          try {
            py::gil_scoped_acquire acquire;
            py::object callback =
                py::reinterpret_steal<py::object>(task->on_complete);
            task->on_complete = nullptr;
            callback();
            callback_ran = true;
          } catch (const py::error_already_set& error) {
            done.error = std::make_exception_ptr(std::runtime_error(
                std::string("Unified KV admission completion callback "
                            "failed: ") +
                error.what()));
          }
        }
        if (task->on_complete != nullptr) {
          // Error path: never invoked; release the stolen reference. The task
          // holds the only reference, so this deallocates and needs the GIL.
          py::gil_scoped_acquire acquire;
          Py_DECREF(task->on_complete);
          task->on_complete = nullptr;
        }
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        // A task whose completion callback ran has self-consumed its result;
        // it lands in callback_done_ (the step boundary's full rendezvous
        // waits there), everyone else publishes done_.
        if (callback_ran && done.error == nullptr) {
          callback_done_.insert(task->tag);
        } else {
          done_[task->tag] = std::move(done);
        }
        inflight_.erase(task->tag);
      }
      cv_.notify_all();
      // wait_copies_on_stream's "left inflight" branch must also wake.
      recorded_cv_.notify_all();
    }
  }

  // Tier 2 grouping: run the bitmap on the device and copy back only the two
  // CSRs. Returns false when the launcher rejected the arguments, in which case
  // the caller falls back to the host path (the CSR buffers are untouched).
  //
  // Both CSRs come back in ONE D2H of a contiguous pinned block: offsets and
  // page ids for selected and miss are four separate device buffers, but the
  // page-id extents are not known on the host until the offsets land, so the
  // copy is sized at the batch's worst case (num_requests * width) rather than
  // paying a round trip to learn the exact length. At bs=32 that is 64KB of
  // page ids versus the 128KB the old path moved, and the offsets add 264B.
  bool group_pages_on_device(AdmissionTask& task,
                             const c10::cuda::CUDAStream& stream,
                             PageLists& selected_out, PageLists& missed_out,
                             PageLists* counts_out = nullptr,
                             std::vector<uint8_t>* whole_out = nullptr) {
    const int64_t num_requests = task.num_requests;
    const int64_t num_tokens = task.token_to_req.numel();
    const int64_t total = task.page_ids.numel();
    if (num_requests <= 0 || num_tokens <= 0 || total % num_tokens != 0) {
      return false;
    }
    const int64_t width = total / num_tokens;
    // The kernels require int32 contiguous inputs, which is what the detect
    // path already produces; anything else goes to the host fallback rather
    // than being silently converted (a conversion would launch kernels of its
    // own and defeat the point).
    if (task.page_ids.scalar_type() != at::kInt ||
        task.remote_pages.scalar_type() != at::kInt ||
        task.token_to_req.scalar_type() != at::kInt ||
        !task.page_ids.is_contiguous() || !task.remote_pages.is_contiguous() ||
        !task.token_to_req.is_contiguous()) {
      return false;
    }
    if (task.kind == TaskKind::PLAN_ONLY &&
        (task.is_valid.scalar_type() != at::kBool ||
         !task.is_valid.is_contiguous())) {
      return false;  // The host path normalizes validity rather than ignoring
                     // it.
    }
    const bool* valid_ptr = nullptr;
    if (task.is_valid.defined() && task.is_valid.numel() == num_tokens &&
        task.is_valid.scalar_type() == at::kBool &&
        task.is_valid.is_contiguous()) {
      valid_ptr = task.is_valid.const_data_ptr<bool>();
    }

    const bool with_counts = counts_out != nullptr;
    if (with_counts && group_pages_counts_fn_ == nullptr) {
      return false;  // The host path counts tokens itself.
    }
    const int64_t offs_len = num_requests + 1;
    // Under MTP (num_tokens > num_requests) and smaller pages (e.g. 16 tokens),
    // multiple query tokens of the same request can select up to `total`
    // (num_tokens * width) distinct pages; bound by UKV_MAX_MISS_PAGES (262144).
    const int64_t pages_cap = std::min<int64_t>(262144, total);
    // The whole-page flags (one byte per compact page) ride in the same
    // block: the miss lists never exceed pages_cap, nor the flag buffer.
    const int64_t flag_len =
        whole_out != nullptr ? std::min<int64_t>(task.whole_pages.numel(),
                                                 pages_cap)
                             : 0;
    const int64_t flag_words = (flag_len + 3) / 4;
    const auto stream_raw = stream.stream();

    // Packed grouping: the device lays both CSRs, the counts and the flags out
    // like the pinned block below, behind two overflow words, so all of it
    // comes back in ONE D2H. Every driver call this lane issues contends with
    // the model thread's launches, and on a rank whose GPU is not behind (so
    // the grouping's inputs are ready the moment it is queued) those calls
    // land right among the launches.
    const int32_t* packed = nullptr;
    if (task.fused_packed != 0 && task.fused_packed_pages_cap == pages_cap &&
        task.fused_packed_flag_len == flag_len &&
        task.fused_packed_counts == with_counts) {
      // Already grouped on the main stream, ordered before inputs_ready.
      packed = reinterpret_cast<const int32_t*>(task.fused_packed);
      fused_groupings_.fetch_add(1, std::memory_order_relaxed);
    } else if (group_pages_packed_fn_ != nullptr) {
      const int rc = group_pages_packed_fn_(
          task.page_ids.const_data_ptr<int32_t>(),
          task.remote_pages.const_data_ptr<int32_t>(), valid_ptr,
          task.token_to_req.const_data_ptr<int32_t>(),
          static_cast<int>(num_tokens), static_cast<int>(width),
          static_cast<int>(num_requests), task.page_ids.device().index(),
          reinterpret_cast<int64_t>(stream_raw), with_counts ? 1 : 0,
          flag_len > 0 ? task.whole_pages.const_data_ptr<uint8_t>() : nullptr,
          static_cast<int>(flag_len), static_cast<int>(pages_cap), &packed);
      if (rc == 2) {
        return false;  // Launched and failed: nothing to fall back onto.
      }
      if (rc != 0) {
        packed = nullptr;  // Rejected before launching: per-array path.
      }
    }
    const int32_t* sel_off = nullptr;
    const int32_t* sel_pages = nullptr;
    const int32_t* sel_counts = nullptr;
    const int32_t* mis_off = nullptr;
    const int32_t* mis_pages = nullptr;
    if (packed == nullptr) {
      const int rc =
          with_counts
              ? group_pages_counts_fn_(
                    task.page_ids.const_data_ptr<int32_t>(),
                    task.remote_pages.const_data_ptr<int32_t>(), valid_ptr,
                    task.token_to_req.const_data_ptr<int32_t>(),
                    static_cast<int>(num_tokens), static_cast<int>(width),
                    static_cast<int>(num_requests),
                    task.page_ids.device().index(),
                    reinterpret_cast<int64_t>(stream_raw), &sel_off,
                    &sel_pages, &sel_counts, &mis_off, &mis_pages)
              : group_pages_fn_(
                    task.page_ids.const_data_ptr<int32_t>(),
                    task.remote_pages.const_data_ptr<int32_t>(), valid_ptr,
                    task.token_to_req.const_data_ptr<int32_t>(),
                    static_cast<int>(num_tokens), static_cast<int>(width),
                    static_cast<int>(num_requests),
                    task.page_ids.device().index(),
                    reinterpret_cast<int64_t>(stream_raw), &sel_off,
                    &sel_pages, &mis_off, &mis_pages);
      if (rc != 0) {
        return false;
      }
    }

    // One pinned block for all four arrays (five with token counts), so the
    // whole grouping is one D2H (packed) or one batch of async copies,
    // followed by one event sync. Persistent per lane: sized at the worst case
    // once, never shrunk. The leading two words are the packed overflows.
    const int64_t header = 2;
    const int64_t needed =
        header + 2 * offs_len + (with_counts ? 3 : 2) * pages_cap + flag_words;
    static thread_local at::Tensor pinned;
    static thread_local bool pinned_inflight = false;
    if (pinned_inflight) {
      pinned.reset();
      pinned_inflight = false;
    }
    if (!pinned.defined() || pinned.numel() < needed) {
      pinned = at::empty(
          {needed}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
    }
    int32_t* const host = pinned.data_ptr<int32_t>();
    int32_t* const h_overflow = host;
    int32_t* const h_sel_off = host + header;
    int32_t* const h_mis_off = h_sel_off + offs_len;
    int32_t* const h_sel_pages = h_mis_off + offs_len;
    int32_t* const h_mis_pages = h_sel_pages + pages_cap;
    int32_t* const h_sel_counts = h_mis_pages + pages_cap;
    uint8_t* const h_flags = reinterpret_cast<uint8_t*>(
        h_sel_counts + (with_counts ? pages_cap : 0));
    if (task.kind == TaskKind::PLAN_ONLY) {
      task.grouping_keepalive.push_back(pinned);
    }
    pinned_inflight = true;
    if (packed != nullptr) {
      C10_CUDA_CHECK(cudaMemcpyAsync(host, packed, needed * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream_raw));
    } else {
      C10_CUDA_CHECK(cudaMemcpyAsync(h_sel_off, sel_off,
                                     offs_len * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream_raw));
      C10_CUDA_CHECK(cudaMemcpyAsync(h_mis_off, mis_off,
                                     offs_len * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream_raw));
      C10_CUDA_CHECK(cudaMemcpyAsync(h_sel_pages, sel_pages,
                                     pages_cap * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream_raw));
      C10_CUDA_CHECK(cudaMemcpyAsync(h_mis_pages, mis_pages,
                                     pages_cap * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream_raw));
      if (with_counts) {
        C10_CUDA_CHECK(cudaMemcpyAsync(h_sel_counts, sel_counts,
                                       pages_cap * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_raw));
      }
      if (flag_len > 0) {
        C10_CUDA_CHECK(cudaMemcpyAsync(
            h_flags, task.whole_pages.const_data_ptr<uint8_t>(), flag_len,
            cudaMemcpyDeviceToHost, stream_raw));
      }
    }
    // Wait mode (park vs spin) per grouping_event_flags(). This is the site
    // that matters now: the device grouping made the wait short, which is what
    // reopened the park-versus-spin question.
    static thread_local cudaEvent_t landed = nullptr;
    if (landed == nullptr) {
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&landed, grouping_event_flags()));
    }
    C10_CUDA_CHECK(cudaEventRecord(landed, stream_raw));
    C10_CUDA_CHECK(cudaEventSynchronize(landed));
    pinned_inflight = false;
    if (packed != nullptr && (h_overflow[0] != 0 || h_overflow[1] != 0)) {
      return false;  // The device grouping overflowed pages_cap: host path.
    }
    if (whole_out != nullptr) {
      whole_out->assign(h_flags, h_flags + flag_len);
    }

    // Materialize the per-request lists. The device guarantees each range is
    // ascending and distinct; an out-of-range offset would mean the emit
    // kernel overflowed, which it reports by zeroing every offset.
    selected_out.assign(static_cast<size_t>(num_requests), {});
    missed_out.assign(static_cast<size_t>(num_requests), {});
    const auto fill = [&](const int32_t* offs, const int32_t* pages,
                          PageLists& out) -> bool {
      for (int64_t r = 0; r < num_requests; ++r) {
        const int32_t begin = offs[r];
        const int32_t end = offs[r + 1];
        if (begin < 0 || end < begin || end > pages_cap) {
          return false;
        }
        out[static_cast<size_t>(r)].assign(pages + begin, pages + end);
      }
      return true;
    };
    if (!fill(h_sel_off, h_sel_pages, selected_out) ||
        !fill(h_mis_off, h_mis_pages, missed_out)) {
      // Malformed CSR: fail over to the host path rather than planning against
      // a grouping we cannot trust.
      return false;
    }
    if (with_counts) {
      counts_out->assign(static_cast<size_t>(num_requests), {});
      fill(h_sel_off, h_sel_counts, *counts_out);
    }
    return true;
  }

  // MissRecorder PLAN record: per request, the grouped selection and miss
  // lists exactly as the planner saw them and the LRU plan made from them. The
  // block row (local block per logical page, -1 when remote) is written only
  // the first time a (request, layer) appears, as the replay's initial state.
  static void record_plan(const AdmissionTask& task, const PageLists& selected,
                          const PageLists& missed) {
    MissRecorder& recorder = MissRecorder::instance();
    const size_t n = task.request_ids.size();
    size_t words = 16;
    for (size_t r = 0; r < n; ++r) {
      words += 32 + selected[r].size() + missed[r].size() +
               4 * task.plan_results[r].remaps.size() +
               task.plan_results[r].fallback.size();
    }
    MissRecordWriter rec(kMissRecordPlanMagic, words);
    rec.i64(task.record_step);
    rec.i64(now_ns());
    rec.str(task.layer_name);
    rec.i32(task.group_idx);
    rec.i32(task.num_requests);
    rec.i32(task.tokens_per_page);
    rec.i32(static_cast<int64_t>(
        std::count_if(task.request_ids.begin(), task.request_ids.end(),
                      [](const auto& rid) { return rid.has_value(); })));
    for (size_t r = 0; r < n; ++r) {
      if (!task.request_ids[r].has_value()) continue;
      const std::string& rid = *task.request_ids[r];
      const AdmitPlanResult& result = task.plan_results[r];
      rec.i32(static_cast<int64_t>(r));
      rec.str(rid);
      rec.i64(task.request_generations ? (*task.request_generations)[r] : 0);
      rec.i64(task.access_steps[r]);
      rec.i64(task.prompt_lens ? (*task.prompt_lens)[r] : -1);
      rec.i32(task.row_lengths[r]);
      rec.list(selected[r]);
      rec.list(missed[r]);
      rec.i32(static_cast<int64_t>(result.remaps.size()));
      for (const RemapEntry& remap : result.remaps) {
        rec.i32(remap.victim_logical_page_id);
        rec.i32(remap.logical_page_id);
        rec.i32(remap.target_block_id);
        rec.i32(remap.compact_slot);
      }
      rec.list(result.fallback);
      if (recorder.first_sighting(rid, task.layer_name)) {
        rec.list(task.block_rows[r]);
      } else {
        rec.i32(0);
      }
    }
    recorder.append(rec.finish());
  }

  // Per request, which miss pages copy_mode 9 staged whole. The miss lists are
  // the staged plan's CSR in order, so request i's j-th miss page sits at
  // compact position (sum of earlier list sizes) + j. Runs on the worker
  // stream, which already waited for the publish that wrote the masks.
  static std::vector<std::vector<uint8_t>> whole_staged_pages(
      const std::vector<uint8_t>& whole, const PageLists& missed) {
    std::vector<std::vector<uint8_t>> out(missed.size());
    size_t position = 0;
    for (size_t i = 0; i < missed.size(); ++i) {
      out[i].resize(missed[i].size());
      for (size_t j = 0; j < missed[i].size(); ++j, ++position) {
        out[i][j] = position < whole.size() ? whole[position] : 0;
      }
    }
    return out;
  }

  // Host-grouping fallback: the flags are not folded into a grouping copy, so
  // fetch them on their own.
  static std::vector<uint8_t> copy_whole_pages(const at::Tensor& whole_pages,
                                               const PageLists& missed) {
    size_t total = 0;
    for (const auto& list : missed) {
      total += list.size();
    }
    const int64_t staged =
        std::min<int64_t>(static_cast<int64_t>(total), whole_pages.numel());
    std::vector<uint8_t> flags(static_cast<size_t>(staged));
    if (staged > 0) {
      const auto stream = c10::cuda::getCurrentCUDAStream();
      C10_CUDA_CHECK(cudaMemcpyAsync(flags.data(),
                                     whole_pages.const_data_ptr<uint8_t>(),
                                     staged, cudaMemcpyDeviceToHost,
                                     stream.stream()));
      C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    }
    return flags;
  }

  Done process(AdmissionTask& task, int lane) {
    UKV_NVTX_PUSH("ukv/admission_process");
    const c10::cuda::CUDAGuard device_guard(task.page_ids.device());
    const auto worker_stream =
        dedicated_stream(task.page_ids.device().index(), lane);
    const c10::cuda::CUDAStreamGuard stream_guard(worker_stream);
    // GIL acquisition wait of this task's mirror replay, subtracted from the
    // replay phase below. Per-task and lane-local: a shared member would be a
    // data race the moment a second lane exists.
    int64_t gil_wait_ns = 0;
    // Phase split for UNIFIED_KV_ADMISSION_TRACE.
    const bool trace = admission_trace_enabled();
    const int64_t t_start = trace ? now_ns() : 0;
    int64_t t_after_group = t_start;
    int64_t t_after_rows = t_start;
    int64_t t_after_widen = t_start;
    int64_t t_after_plan = t_start;
    int64_t t_after_wait = t_start;
    int64_t t_after_enqueue = t_start;
    int64_t t_after_commit = t_start;
    // Sub-split of the wait->enqueue window, which lumps four unrelated
    // things: the staging->persistent copy enqueue, the host-side assembly of
    // the patch vectors, the CPU mirror table stores, and the GPU table
    // scatter. Only the last two are ordering-constrained against the copy,
    // so the attribution decides whether moving the host patch past the
    // copies-done record is worth anything.
    int64_t ns_copy_enqueue = 0;
    int64_t ns_patch_build = 0;
    int64_t ns_patch_host = 0;
    int64_t ns_patch_gpu = 0;

    // Order the worker stream behind the selection kernels, then group and
    // plan while the main thread is still launching this layer's attention.
    C10_CUDA_CHECK(
        cudaStreamWaitEvent(worker_stream.stream(), task.inputs_ready, 0));
    // Ring-owned: never destroyed here (see next_ring_event).
    task.inputs_ready = nullptr;
    UKV_NVTX_PUSH("ukv/d2h");
    // Tier 2: let the GPU do the grouping. The host bitmap pass rebuilt, per
    // layer, a per-request bitmap the device can produce directly -- 91us of
    // host time (group_set 41 + group_emit 50) plus a 2x64KB D2H of the full
    // page tensors, replaced by two small CSR copies. It also removes the
    // second implementation of an algorithm whose output the compact-slot
    // contract requires to be bit-identical to the first
    // (tests/v1/unified_kv/test_gpu_csr_matches_host.py pins that equality).
    //
    // Falls back to the host path when the peer-fetch module did not publish
    // the launcher, or via UNIFIED_KV_ADMISSION_GPU_GROUPING=0.
    PageLists selected32, missed32, counts32;
    std::vector<uint8_t> whole_flags;
    PageLists* const counts_out =
        lru_->wants_token_counts() ? &counts32 : nullptr;
    if (task.kind == TaskKind::PLAN_ONLY) {
      std::lock_guard<std::mutex> lock(mutex_);
      task.input_stream = worker_stream.stream();
      // Past cancellation: grouping may launch normalization kernels before
      // D2H.
      task.input_reads_started = true;
      cv_.notify_all();
    }
    bool grouped_on_device = false;
    if (group_pages_fn_ != nullptr && gpu_grouping_enabled()) {
      grouped_on_device = group_pages_on_device(
          task, worker_stream, selected32, missed32, counts_out,
          task.whole_pages.defined() ? &whole_flags : nullptr);
    }
    if (!grouped_on_device) {
      std::tie(selected32, missed32) = group_pages_by_request(
          task.page_ids, task.remote_pages, task.token_to_req, task.is_valid,
          task.num_requests,
          task.kind == TaskKind::PLAN_ONLY ? &task.grouping_keepalive : nullptr,
          counts_out);
    }
    std::optional<std::vector<std::vector<uint8_t>>> admissible;
    if (task.whole_pages.defined()) {
      if (!grouped_on_device) {
        whole_flags = copy_whole_pages(task.whole_pages, missed32);
      }
      admissible = whole_staged_pages(whole_flags, missed32);
    }
    if (task.kind == TaskKind::PLAN_ONLY) {
      // Both grouping paths synchronize their device work and D2H before
      // returning. No subsequent plan operation reads device inputs.
      task.inputs_retired = true;
    }
    UKV_NVTX_POP();
    if (trace) {
      t_after_group = now_ns();
    }
    const auto widen = [](const PageLists& lists) {
      std::vector<std::vector<int64_t>> out;
      out.reserve(lists.size());
      for (const auto& list : lists) {
        out.emplace_back(list.begin(), list.end());
      }
      return out;
    };
    std::optional<std::vector<std::vector<int64_t>>> counts64;
    if (counts_out != nullptr) {
      counts64 = widen(counts32);
    }
    if (task.kind == TaskKind::PLAN_ONLY) {
      auto selected64 = widen(selected32);
      auto missed64 = widen(missed32);
      task.plan_results = lru_->admit_plan(
          task.layer_name, task.group_idx, task.request_ids,
          task.request_generations, task.prompt_lens, task.access_steps,
          task.block_rows, selected64, missed64, task.tokens_per_page,
          /*want_fallback=*/true, task.pinned_by_req, counts64, admissible);
      for (size_t i = 0; i < task.plan_results.size(); ++i) {
        task.plan_results[i].row_index = task.row_indices[i];
        task.plan_results[i].row_length = task.row_lengths[i];
      }
      if (task.record_step >= 0) {
        record_plan(task, selected32, missed32);
      }
      UKV_NVTX_POP();  // ukv/admission_process
      return {};
    }
    // Block-table row reading: skip entirely when no table was provided.
    const bool has_block_table =
        task.block_table_cpu.defined() && task.block_table_cpu.size(0) > 0;
    int32_t* const table =
        has_block_table ? task.block_table_cpu.data_ptr<int32_t>() : nullptr;
    const int32_t* const row_lens =
        has_block_table ? task.block_table_row_lens.data_ptr<int32_t>()
                        : nullptr;
    const int64_t table_width =
        has_block_table ? task.block_table_cpu.size(1) : 0;
    std::vector<std::vector<int64_t>> block_rows;
    block_rows.reserve(task.request_ids.size());
    for (size_t i = 0; i < task.request_ids.size(); ++i) {
      std::vector<int64_t> row;
      const int64_t row_idx = static_cast<size_t>(i) < task.row_indices.size()
                                  ? task.row_indices[i]
                                  : -1;
      if (row_idx >= 0 && row_idx < task.block_table_cpu.size(0)) {
        const int64_t row_len = row_idx < task.block_table_row_lens.size(0)
                                    ? static_cast<int64_t>(row_lens[row_idx])
                                    : table_width;
        for (int64_t j = 0; j < row_len && j < table_width; ++j) {
          row.push_back(static_cast<int64_t>(table[row_idx * table_width + j]));
        }
      }
      block_rows.push_back(std::move(row));
    }
    if (trace) {
      t_after_rows = now_ns();
    }
    // Widened copies of the grouping output, measured apart from the plan:
    // both are fresh int32->int64 vector-of-vectors per layer.
    UKV_NVTX_PUSH("ukv/widen");
    auto selected64 = widen(selected32);
    auto missed64 = widen(missed32);
    UKV_NVTX_POP();
    if (trace) {
      t_after_widen = now_ns();
    }
    UKV_NVTX_PUSH("ukv/plan");
    // Postponed per-request bookkeeping (touch + plan tail); replayed after
    // copies_done is recorded, i.e. after the drain has been released.
    std::vector<DeferredPlanTail> deferred_plan;
    auto results = lru_->admit_plan_with_deferred(
        task.layer_name, task.group_idx, task.request_ids,
        task.request_generations, task.prompt_lens, task.access_steps,
        block_rows, selected64, missed64, task.tokens_per_page,
        /*want_fallback=*/false, &deferred_plan, task.pinned_by_req, counts64,
        admissible);
    UKV_NVTX_POP();
    if (trace) {
      t_after_plan = now_ns();
    }

    // Per-lane index upload staging, shared by the copy indices below and the
    // block-table patch further down. Released once this task's copies are
    // known complete, at the end of process().
    static thread_local IndexUploader uploader;
    std::vector<int64_t> slots;
    std::vector<int64_t> blocks;
    Done done;
    std::vector<int64_t> steps;
    for (const AdmitPlanResult& result : results) {
      for (const RemapEntry& remap : result.remaps) {
        if (remap.compact_slot < 0) {
          continue;  // defensive; plan only emits pages from the miss list
        }
        // Compact positions are event-relative; shift them into this event's
        // arena partition before indexing the (possibly double-buffered)
        // staging view.
        slots.push_back(task.staging_slot_base + remap.compact_slot);
        blocks.push_back(remap.target_block_id);
        steps.push_back(result.access_step);
        done.applied.push_back(remap);
      }
    }

    if (slots.empty() && task.control_ptr != 0) {
      // Nothing below orders copies_done behind the fetch, yet the completion
      // callback releases the staging partition on that edge, so a copy-free
      // layer must still observe the bytes landing first.
      fetch_landed_fn_(task.control_ptr, task.fetch_seq,
                       completion_wait_iters(),
                       reinterpret_cast<int64_t>(worker_stream.stream()));
    }
    if (!slots.empty()) {
      // Bounds-check on the host: a bad index would otherwise trip a
      // device-side assert and poison the whole CUDA context.
      const auto [min_slot, max_slot] =
          std::minmax_element(slots.begin(), slots.end());
      TORCH_CHECK(*min_slot >= 0 && *max_slot < task.staging_cache.size(0),
                  "compact slot out of staging range");
      const auto [min_block, max_block] =
          std::minmax_element(blocks.begin(), blocks.end());
      TORCH_CHECK(*min_block >= 0 && *max_block < task.persistent_cache.size(0),
                  "target block out of persistent cache range");
      // Order the copies behind the arrival of the staging bytes. The
      // peer-fetch path spins on the shared completion_seq directly on this
      // stream: the copies then run concurrently with the attention that
      // reads the same bytes, instead of behind it. Neither the spin nor the
      // enqueue touches the main thread, so this whole tail is off its
      // critical path.
      //
      // A victim the current step reads (hot policy) also needs the
      // consuming-attention edge: its block is overwritten by these copies
      // while this layer's local attention may still be reading it.
      const bool victim_read_this_step =
          std::any_of(done.applied.begin(), done.applied.end(),
                      [](const RemapEntry& r) { return r.victim_selected; });
      if (task.control_ptr != 0) {
        UKV_NVTX_PUSH("ukv/wait_fetch_landed");
        fetch_landed_fn_(task.control_ptr, task.fetch_seq,
                         completion_wait_iters(),
                         reinterpret_cast<int64_t>(worker_stream.stream()));
        UKV_NVTX_POP();
        if (trace) {
          t_after_wait = now_ns();
        }
      }
      if (task.control_ptr == 0 || victim_read_this_step) {
        // Fallback: no fetch identity was supplied, so the only available
        // edge is the consuming attention. Host-blocks until the main thread
        // reports those kernels queued.
        cudaEvent_t consumed;
        {
          UKV_NVTX_PUSH("ukv/wait_consumed");
          std::unique_lock<std::mutex> lock(mutex_);
          cv_.wait(lock, [&] { return stop_ || task.consumed_set; });
          UKV_NVTX_POP();
          if (stop_) {
            throw std::runtime_error("admission worker stopped mid-task");
          }
          consumed = task.consumed;
        }
        if (trace) {
          t_after_wait = now_ns();
        }
        C10_CUDA_CHECK(
            cudaStreamWaitEvent(worker_stream.stream(), consumed, 0));
      }
      UKV_NVTX_PUSH("ukv/enqueue");
      const int64_t t_copy0 = trace ? now_ns() : 0;
      // The index upload used to go through at::tensor(std::vector, cuda),
      // whose non-pinned source forces PyTorch to insert a
      // cudaStreamSynchronize (8.9us x2 per task on this thread). It now
      // stages through persistent pinned buffers, which makes the H2D async.
      //
      // History worth knowing: this was tried and reverted twice (2026-08-27,
      // 2026-08-31) because the drain got 57% worse -- the reasoning being that
      // the worker then reaches its GPU wait earlier and the saving is
      // reabsorbed by a longer `sync`. That reasoning rested on `sync`
      // dominating the task; the 2026-09-01 attribution measured host CPU at
      // 70% of the latency and `sync` at only 24%, so it is being retested
      // under the corrected picture. UNIFIED_KV_ADMISSION_ASYNC_UPLOAD=0
      // restores the synchronous form.
      const auto index_opts =
          at::TensorOptions().dtype(at::kLong).device(worker_stream.device());
      at::Tensor src, dst;
      if (async_upload_enabled()) {
        src = uploader.upload(slots, IndexUploader::kSlots_, at::kLong,
                              worker_stream.device());
        dst = uploader.upload(blocks, IndexUploader::kBlocks_, at::kLong,
                              worker_stream.device());
      } else {
        src = at::tensor(slots, index_opts);
        dst = at::tensor(blocks, index_opts);
      }
      task.persistent_cache.index_copy_(
          0, dst, task.staging_cache.index_select(0, src));
      UKV_NVTX_POP();
      if (trace) {
        ns_copy_enqueue = now_ns() - t_copy0;
      }
    }
    // Block-table patch: victims go remote, admitted pages point at their
    // target blocks. Each remap names its owning request; resolve the block
    // table row by request id (not by remap index — one request may have
    // several remaps).
    // request_id -> batch row, built once for the two consumers below (the
    // block-table patch and the Python mirror replay). Both used to scan
    // task.request_ids linearly per remap, which is O(remaps * batch).
    // string_view keys borrow task.request_ids, which outlives both uses.
    const int64_t t_build0 = trace ? now_ns() : 0;
    std::unordered_map<std::string_view, int64_t> row_of_request;
    if (!done.applied.empty()) {
      row_of_request.reserve(task.request_ids.size());
      for (size_t i = 0; i < task.request_ids.size(); ++i) {
        if (task.request_ids[i].has_value()) {
          row_of_request.emplace(
              std::string_view(*task.request_ids[i]),
              i < task.row_indices.size() ? task.row_indices[i] : -1);
        }
      }
    }
    const auto row_for = [&row_of_request](const std::string& rid) -> int64_t {
      const auto it = row_of_request.find(std::string_view(rid));
      return it == row_of_request.end() ? -1 : it->second;
    };

    std::vector<int64_t> patch_pos;
    // int32 to match the block table's dtype: the values are uploaded as-is,
    // so the GPU-side .to(kInt) conversion (an extra kernel plus its output
    // allocation) disappears along with the widening.
    std::vector<int32_t> patch_val;
    if (!done.applied.empty() && table != nullptr) {
      for (const auto& remap : done.applied) {
        const int64_t row_idx = row_for(remap.request_id);
        if (row_idx < 0 || row_idx >= task.block_table_cpu.size(0)) {
          continue;
        }
        if (remap.victim_logical_page_id >= 0 &&
            remap.victim_logical_page_id < table_width) {
          patch_pos.push_back(row_idx * table_width +
                              remap.victim_logical_page_id);
          patch_val.push_back(static_cast<int32_t>(kRemotePageBlockId));
        }
        if (remap.logical_page_id >= 0 && remap.logical_page_id < table_width) {
          patch_pos.push_back(row_idx * table_width + remap.logical_page_id);
          patch_val.push_back(static_cast<int32_t>(remap.target_block_id));
        }
      }
    }
    if (!patch_pos.empty()) {
      UKV_NVTX_PUSH("ukv/patch_table");
      const int64_t t_host0 = trace ? now_ns() : 0;
      // Host mirror-of-record table first; mid-forward nothing on the main
      // thread reads it (only step-boundary commit/condense do).
      for (size_t k = 0; k < patch_pos.size(); ++k) {
        table[patch_pos[k]] = patch_val[k];
      }
      if (trace) {
        ns_patch_host = now_ns() - t_host0;
        ns_patch_build = t_host0 - t_build0;
      }
      const int64_t t_gpu0 = trace ? now_ns() : 0;
      // GPU table: one scatter on this worker stream, strictly after the
      // persistent copies above so an entry never points at a block before
      // its KV payload landed. copies_done is recorded below, after this
      // write, so wait_result's host sync publishes the whole patch.
      const auto index_opts =
          at::TensorOptions().dtype(at::kLong).device(worker_stream.device());
      at::Tensor pos;
      at::Tensor val;
      if (async_upload_enabled()) {
        pos = uploader.upload(patch_pos, IndexUploader::kPatchPos_, at::kLong,
                              worker_stream.device());
        // patch_val is already int32 (the block table's dtype), so this upload
        // carries no .to(kInt) conversion kernel and no output allocation.
        val = uploader.upload(patch_val, IndexUploader::kPatchVal_, at::kInt,
                              worker_stream.device());
      } else if (patch_val_int32_enabled()) {
        pos = at::tensor(patch_pos, index_opts);
        val = at::tensor(patch_val, at::TensorOptions().dtype(at::kInt).device(
                                        worker_stream.device()));
      } else {
        // Control arm: widen to int64 and convert on the device, as before.
        pos = at::tensor(patch_pos, index_opts);
        std::vector<int64_t> wide(patch_val.begin(), patch_val.end());
        val = at::tensor(wide, index_opts).to(at::kInt);
      }
      task.block_table_gpu.view(-1).index_copy_(0, pos, val);
      UKV_NVTX_POP();
      if (trace) {
        ns_patch_gpu = now_ns() - t_gpu0;
      }
    } else if (trace) {
      // No patch to apply: the build cost still belongs to this window.
      ns_patch_build = now_ns() - t_build0;
    }
    // Ring-owned consumed event: waited on above, never destroyed here.
    task.consumed = nullptr;
    task.consumed_set = false;
    // The copies-done edge is recorded on a persistent per-partition event:
    // the main thread's drain binds a cudaStreamWaitEvent to it (device-side
    // partition-reuse ordering, no host sync), so this event must outlive
    // the binding. The wait is published to the main thread the moment the
    // copies are ENQUEUED — the device event carries completion, so commit,
    // mirror replay, and the eventSync below no longer gate the drain.
    cudaEvent_t copies_done =
        partition_copies_done_event(task.staging_partition);
    C10_CUDA_CHECK(cudaEventRecord(copies_done, worker_stream.stream()));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task.copies_done_event = copies_done;
      task.copies_done_recorded = true;
    }
    recorded_cv_.notify_all();
    done.copies_done = copies_done;
    if (trace) {
      t_after_enqueue = now_ns();
    }
    // Drain is released above, so the postponed touch + plan tail runs here,
    // off the window the main thread waits on. It must precede commit_batch:
    // commit reads the incoming pages' frequency.
    if (!deferred_plan.empty()) {
      UKV_NVTX_PUSH("ukv/plan_tail");
      lru_->finish_deferred_plan(deferred_plan);
      UKV_NVTX_POP();
    }
    if (!done.applied.empty()) {
      UKV_NVTX_PUSH("ukv/commit");
      lru_->commit_batch(done.applied, steps);
      UKV_NVTX_POP();
    }
    // Rebuild each request's victim ordering for the next step now that commit
    // has settled the resident set. Still off the drain's critical path.
    if (!deferred_plan.empty()) {
      UKV_NVTX_PUSH("ukv/prebuild_victims");
      lru_->prebuild_victim_orders(deferred_plan);
      UKV_NVTX_POP();
    }
    if (trace) {
      t_after_commit = now_ns();
    }
    if (mirror_replay_deferred_ && task.wants_mirror_replay &&
        !done.applied.empty()) {
      // Deferred mirror replay: stage the patch as plain C++ data and let the
      // main thread apply it at the next step's drain. Doing it here would
      // mean holding the GIL for the whole pybind loop, which (a) is time the
      // interpreter is unavailable to the main thread, and (b) is a hard
      // serialization point between admission workers — a second worker could
      // never overlap it. Staging is a lock plus a vector append.
      UKV_NVTX_PUSH("ukv/stage_replay");
      {
        std::lock_guard<std::mutex> lock(replay_mutex_);
        pending_replay_.insert(pending_replay_.end(), done.applied.begin(),
                               done.applied.end());
      }
      UKV_NVTX_POP();
    } else if (task.mirror_requests != nullptr && !done.applied.empty()) {
      UKV_NVTX_PUSH("ukv/gil_replay");
      // Replay the same patch into the Python block-id mirror right here:
      // the target is a Python list, so this brief section needs the GIL,
      // but it costs the main thread neither the remap conversion at
      // wait_result nor a mirror loop at the drain. No internal mutex_ is
      // held here and wait_result releases the GIL, so the acquire cannot
      // deadlock against the main thread. Python exceptions are translated
      // to std::runtime_error to keep the worker thread alive.
      try {
        // Split the GIL wait from the replay work: the wait is time the main
        // thread is holding the interpreter (so it also measures contention
        // this thread inflicts), the rest is pybind call overhead. They call
        // for different fixes, so they are attributed separately.
        const int64_t t_gil0 = trace ? now_ns() : 0;
        py::gil_scoped_acquire acquire;
        if (trace) {
          gil_wait_ns = now_ns() - t_gil0;
        }
        py::object mirror =
            py::reinterpret_steal<py::object>(task.mirror_requests);
        task.mirror_requests = nullptr;
        // Rows are cached per (request, group): consecutive remaps of one
        // request previously re-walked dict -> entry -> block_ids -> row on
        // every entry, five pybind round trips each.
        const py::dict mirror_dict = py::cast<py::dict>(mirror);
        std::string_view cached_rid;
        py::object cached_row;
        int64_t cached_group = -1;
        int64_t cached_len = 0;
        for (const auto& remap : done.applied) {
          const int64_t row_idx = row_for(remap.request_id);
          if (row_idx < 0) continue;
          const std::string_view rid(remap.request_id);
          if (cached_row.ptr() == nullptr || cached_rid != rid ||
              cached_group != remap.group_idx) {
            // The request may have finished between this layer's detect and
            // this replay — the scheduler drops finished requests from the
            // runner dict. The persistent table is already patched; a missing
            // mirror entry just means there is nothing live left to update.
            if (!mirror_dict.contains(remap.request_id)) {
              cached_row = py::object();
              cached_rid = rid;
              cached_group = remap.group_idx;
              continue;
            }
            py::object entry = mirror_dict[py::str(remap.request_id)];
            py::object block_ids = entry.attr("block_ids");
            cached_row = block_ids.attr("__getitem__")(remap.group_idx);
            cached_len = static_cast<int64_t>(py::len(cached_row));
            cached_rid = rid;
            cached_group = remap.group_idx;
          }
          if (cached_row.ptr() == nullptr) {
            continue;  // known-missing request, resolved above
          }
          if (remap.victim_logical_page_id >= 0 &&
              remap.victim_logical_page_id < cached_len) {
            cached_row.attr("__setitem__")(
                static_cast<ssize_t>(remap.victim_logical_page_id),
                py::int_(kRemotePageBlockId));
          }
          if (remap.logical_page_id >= 0 &&
              remap.logical_page_id < cached_len) {
            cached_row.attr("__setitem__")(
                static_cast<ssize_t>(remap.logical_page_id),
                py::int_(remap.target_block_id));
          }
        }
      } catch (const py::error_already_set& error) {
        throw std::runtime_error(
            std::string("Unified KV python mirror update failed: ") +
            error.what());
      }
    }
    if (trace) {
      // Per-lane windows: with more than one lane a shared `static` would be
      // concurrently push_back'd, and the aggregate would mix lanes anyway.
      static thread_local PhaseStats d2h, rows, widen_stat, plan, wait, enqueue,
          commit, replay, gil_wait, total;
      const int64_t t_end = now_ns();
      d2h.add(t_after_group - t_start);
      rows.add(t_after_rows - t_after_group);
      widen_stat.add(t_after_widen - t_after_rows);
      plan.add(t_after_plan - t_after_widen);
      wait.add(t_after_wait - t_after_plan);
      enqueue.add(t_after_enqueue - t_after_wait);
      commit.add(t_after_commit - t_after_enqueue);
      replay.add(t_end - t_after_commit - gil_wait_ns);
      gil_wait.add(gil_wait_ns);
      total.add(t_end - t_start);
      if (total.count % kTraceEvery == 0) {
        // p50 of the last kTraceEvery tasks; p99/max expose the outliers.
        std::fprintf(
            stderr,
            "ukv-admission process: n=%lld total_p50=%.3fms p99=%.3f "
            "max=%.3f | d2h=%.3f rows=%.3f widen=%.3f plan=%.3f wait=%.3f "
            "enqueue=%.3f commit=%.3f gil_wait=%.3f replay=%.3f "
            "| early=%lld/%lld lanes=%d\n",
            static_cast<long long>(total.count), total.p50_ms(), total.p99_ms(),
            total.max_ms(), d2h.p50_ms(), rows.p50_ms(), widen_stat.p50_ms(),
            plan.p50_ms(), wait.p50_ms(), enqueue.p50_ms(), commit.p50_ms(),
            gil_wait.p50_ms(), replay.p50_ms(),
            static_cast<long long>(marks_claimed_.load()),
            static_cast<long long>(marks_claimed_.load() +
                                   marks_self_recorded_.load()),
            static_cast<int>(lanes_.size()));
        for (PhaseStats* s : {&d2h, &rows, &widen_stat, &plan, &wait, &enqueue,
                              &commit, &replay, &gil_wait, &total}) {
          s->reset_window();
        }
      }
      // Sub-split of the enqueue window. Separate windows (not folded into the
      // line above) so the aggregate line's format stays stable for the
      // existing summary scripts.
      static thread_local PhaseStats copy_enq, patch_build, patch_host,
          patch_gpu;
      copy_enq.add(ns_copy_enqueue);
      patch_build.add(ns_patch_build);
      patch_host.add(ns_patch_host);
      patch_gpu.add(ns_patch_gpu);
      if (copy_enq.count % kTraceEvery == 0) {
        std::fprintf(stderr,
                     "ukv-admission enqueue sub: n=%lld copy_enq=%.3fms "
                     "patch_build=%.3fms patch_host=%.3fms (max %.3f) "
                     "patch_gpu=%.3fms\n",
                     static_cast<long long>(copy_enq.count), copy_enq.p50_ms(),
                     patch_build.p50_ms(), patch_host.p50_ms(),
                     patch_host.max_ms(), patch_gpu.p50_ms());
        for (PhaseStats* s :
             {&copy_enq, &patch_build, &patch_host, &patch_gpu}) {
          s->reset_window();
        }
      }
    }
    // B-2 (plan §7): this thread — the domain that trails the GPU by design —
    // absorbs the copies-completion wait for the done_ channel (the
    // step-boundary rendezvous still needs full completion). The drain path
    // no longer waits for this: it binds a device-side wait to the
    // per-partition event, which is persistent — sync here, never destroy.
    if (done.copies_done != nullptr) {
      C10_CUDA_CHECK(cudaEventSynchronize(done.copies_done));
      done.copies_done = nullptr;
      // The uploads issued above are now complete on the device, so their
      // pinned staging is safe for the next task on this lane to overwrite.
      // Reaching here is what makes the buffers reusable; an exception on the
      // way leaves them marked in-flight and the next upload reallocates.
      uploader.release();
    }
    UKV_NVTX_POP();  // ukv/admission_process
    return done;
  }

  std::shared_ptr<WorkerLru> lru_;
  // Borrowed from the peer-fetch extension; null when it was unavailable.
  FetchLandedFn fetch_landed_fn_ = nullptr;
  // Borrowed device-grouping launcher; null when unavailable, which keeps the
  // host bitmap path in service.
  GroupPagesFn group_pages_fn_ = nullptr;
  GroupPagesCountsFn group_pages_counts_fn_ = nullptr;
  GroupPagesPackedFn group_pages_packed_fn_ = nullptr;
  // Groupings taken from the main stream's fused publish instead of launched.
  std::atomic<int64_t> fused_groupings_{0};
  // Inputs-ready event ring and the slot the last mark_inputs_ready() armed.
  static constexpr int kInputsReadyRing = 16;
  std::mutex ring_mutex_;
  std::vector<cudaEvent_t> inputs_ready_ring_;
  int ring_cursor_ = 0;
  cudaEvent_t marked_inputs_ready_ = nullptr;  // guarded by mutex_
  std::string marked_inputs_ready_layer_;      // guarded by mutex_
  // Trace-only: how many submits adopted an early mark versus recorded their
  // own edge. A zero claimed count means the mark never reached submit, which
  // is otherwise indistinguishable from "the early edge bought nothing".
  std::atomic<int64_t> marks_claimed_{0};
  std::atomic<int64_t> marks_self_recorded_{0};
  std::atomic<int64_t> plan_completed_count_{0};
  std::atomic<int64_t> plan_worker_tid_{0};
  // Deferred mirror replay (default): the worker stages remaps here instead of
  // touching Python, and the main thread applies them at the next step's
  // drain. Its own mutex, held only for the append and the swap-out, so it
  // never orders against the admission state lock.
  const bool mirror_replay_deferred_ =
      std::getenv("UNIFIED_KV_MIRROR_REPLAY_ON_WORKER") == nullptr;
  std::mutex replay_mutex_;
  std::vector<RemapEntry> pending_replay_;
  // submit()'s keyed step-invariant inputs (submitting thread only).
  struct RequestContextCache {
    int64_t key = 0;
    std::vector<std::optional<std::string>> request_ids;
    std::optional<std::vector<int64_t>> request_generations;
    std::optional<std::vector<int64_t>> prompt_lens;
    std::vector<int64_t> access_steps;
    std::vector<int64_t> row_indices;
  };
  struct PinsCache {
    int64_t key = 0;
    std::vector<std::vector<int64_t>> pins;
  };
  RequestContextCache request_cache_;
  std::unordered_map<int64_t, PinsCache> pins_cache_;
  std::vector<std::unique_ptr<Lane>> lanes_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  // Signaled when a task's copies_done event has been RECORDED (enqueue
  // complete) — much earlier than done_ (which waits out the device). The
  // main thread's drain waits on this, then binds a device-side stream wait.
  std::condition_variable recorded_cv_;
  std::unordered_map<int64_t, std::shared_ptr<AdmissionTask>> inflight_;
  std::unordered_map<int64_t, Done> done_;
  std::unordered_map<int64_t, std::shared_ptr<AdmissionTask>> plans_;
  std::optional<int64_t> last_plan_tag_;
  bool plans_paused_ = false;
  std::atomic<bool> shutdown_attempted_{false};
  std::atomic<bool> closed_{false};
  bool joining_ = false;
  bool local_quiescent_ = false;
  bool inputs_unretired_ = false;
  std::exception_ptr thread_failure_;
  bool thread_exit_tensor_set_ = false;
  bool thread_exit_tensor_installed_ = false;
  bool thread_exit_key_created_ = false;
  bool thread_exit_key_rearmed_ = false;
  pthread_key_t thread_exit_key_{};
  at::Tensor thread_exit_tensor_;
  // Tags whose completion callback ran; the step boundary's full rendezvous
  // (wait_callback_done) waits on these.
  std::unordered_set<int64_t> callback_done_;
  // Persistent per-partition copies-done events: never destroyed, because the
  // main thread's cudaStreamWaitEvent binds to them on its own schedule.
  std::mutex partition_events_mutex_;
  std::unordered_map<int64_t, cudaEvent_t> partition_copies_done_;
  bool stop_ = false;
};

#endif  // USE_CUDA

// Apply the D-side writeback-remap flips to one group's block table. The
// patched cells land in the pinned CPU table first, then every touched row
// is DMA'd to the device on the caller-provided stream (the main forward
// stream), so the copy is stream-ordered ahead of every kernel the main
// thread enqueues afterwards — the same visibility contract as the inline
// set_entries row copy this replaces. Inputs are per-cell (two per remap:
// victim -> -1, incoming -> target) so the extension stays free of
// remap-shape knowledge.
void ukv_apply_remap_patches(const at::Tensor& table_cpu,
                             const at::Tensor& table_gpu,
                             const at::Tensor& row_lens, const at::Tensor& rows,
                             const at::Tensor& cols, const at::Tensor& vals,
                             int64_t stream_handle) {
  TORCH_CHECK(table_cpu.is_cpu() && table_cpu.scalar_type() == at::kInt &&
                  table_cpu.is_contiguous(),
              "table_cpu must be a contiguous CPU int32 tensor");
  TORCH_CHECK(table_gpu.is_cuda() && table_gpu.scalar_type() == at::kInt &&
                  table_gpu.is_contiguous(),
              "table_gpu must be a contiguous CUDA int32 tensor");
  TORCH_CHECK(table_gpu.sizes() == table_cpu.sizes(),
              "table_cpu and table_gpu shapes must match");
  TORCH_CHECK(row_lens.is_cpu() && row_lens.is_contiguous() &&
                  row_lens.scalar_type() == at::kLong,
              "row_lens must be a contiguous CPU int64 tensor");
  for (const at::Tensor* t : {&rows, &cols, &vals}) {
    TORCH_CHECK(
        t->is_cpu() && t->is_contiguous() && t->scalar_type() == at::kLong,
        "patch arrays must be contiguous CPU int64 tensors");
  }
  TORCH_CHECK(rows.numel() == cols.numel() && rows.numel() == vals.numel(),
              "patch arrays must have equal lengths");
  const int64_t height = table_cpu.size(0);
  const int64_t width = table_cpu.size(1);
  TORCH_CHECK(row_lens.numel() == height, "row_lens must cover every row");

  int32_t* cpu_ptr = table_cpu.data_ptr<int32_t>();
  int32_t* gpu_ptr = table_gpu.data_ptr<int32_t>();
  const int64_t* lens_ptr = row_lens.data_ptr<int64_t>();
  const int64_t* rows_ptr = rows.data_ptr<int64_t>();
  const int64_t* cols_ptr = cols.data_ptr<int64_t>();
  const int64_t* vals_ptr = vals.data_ptr<int64_t>();

  for (int64_t i = 0; i < rows.numel(); ++i) {
    const int64_t row = rows_ptr[i];
    const int64_t col = cols_ptr[i];
    TORCH_CHECK(row >= 0 && row < height, "patch row out of range: ", row);
    TORCH_CHECK(col >= 0 && col < width, "patch column out of range: ", col);
    TORCH_CHECK(lens_ptr[row] >= 0 && lens_ptr[row] <= width,
                "row length out of range: ", lens_ptr[row]);
    cpu_ptr[row * width + col] = static_cast<int32_t>(vals_ptr[i]);
  }

  // One DMA per distinct patched row; a publish batch touches few rows, so
  // a linear dedupe beats a set.
  std::vector<int64_t> touched;
  for (int64_t i = 0; i < rows.numel(); ++i) {
    const int64_t row = rows_ptr[i];
    if (std::find(touched.begin(), touched.end(), row) == touched.end()) {
      touched.push_back(row);
    }
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  for (int64_t row : touched) {
    const int64_t n = lens_ptr[row];
    if (n <= 0) {
      continue;
    }
    cudaMemcpyAsync(gpu_ptr + row * width, cpu_ptr + row * width,
                    static_cast<size_t>(n) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream);
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Unified KV worker placement hot path (host C++)";

  m.def(
      "group_pages_by_request",
      [](const at::Tensor& page_ids, const at::Tensor& remote_pages,
         const at::Tensor& token_to_req, const at::Tensor& is_valid,
         int64_t num_requests, bool with_counts) -> py::object {
        std::pair<PageLists, PageLists> grouped;
        PageLists counts;
        {
          py::gil_scoped_release release;
          grouped = group_pages_by_request(page_ids, remote_pages, token_to_req,
                                           is_valid, num_requests, nullptr,
                                           with_counts ? &counts : nullptr);
        }
        if (with_counts) {
          return py::make_tuple(grouped.first, grouped.second, counts);
        }
        return py::cast(grouped);
      },
      py::arg("page_ids"), py::arg("remote_pages"), py::arg("token_to_req"),
      py::arg("is_valid"), py::arg("num_requests"),
      py::arg("with_counts") = false);

  m.def("apply_remap_patches", &ukv_apply_remap_patches, py::arg("table_cpu"),
        py::arg("table_gpu"), py::arg("row_lens"), py::arg("rows"),
        py::arg("cols"), py::arg("vals"), py::arg("stream"),
        py::call_guard<py::gil_scoped_release>());

  m.def(
      "miss_record_set_step",
      [](int64_t step) { MissRecorder::instance().set_step(step); },
      py::arg("step"));
  m.def(
      "miss_record_dump",
      [](const std::string& path) {
        return MissRecorder::instance().dump(path);
      },
      py::arg("path"), py::call_guard<py::gil_scoped_release>());
  m.def(
      "miss_record_stats", [] { return MissRecorder::instance().stats(); },
      py::call_guard<py::gil_scoped_release>());

  m.def("writeback_max_entries", [] {
    return static_cast<int64_t>(ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES);
  });
  m.def("writeback_descriptor_bytes", [] {
    return static_cast<int64_t>(sizeof(ukv_writeback::WritebackDescriptor));
  });

  // The writeback executor's two device-side steps, exposed for offline replay
  // of a miss record (no ledger, no LRU): the backup/install copy kernel, and
  // the descriptor publish from a caller-owned pinned payload, which must stay
  // untouched until the producer acknowledges the descriptor.
  m.def(
      "enqueue_writeback_copies",
      [](const at::Tensor& scratch, const std::vector<int32_t>& scratch_slots,
         const at::Tensor& persistent, const std::vector<int32_t>& target_slots,
         const at::Tensor& staging, const std::vector<int32_t>& source_slots,
         int64_t stream) {
        TORCH_CHECK(scratch_slots.size() == target_slots.size() &&
                        scratch_slots.size() == source_slots.size(),
                    "writeback copy slot lists differ in length");
        TORCH_CHECK(scratch.is_cuda() && persistent.is_cuda() &&
                        staging.is_cuda() &&
                        scratch.device() == persistent.device() &&
                        staging.device() == persistent.device(),
                    "writeback copy tensors must share one CUDA device");
        const c10::cuda::CUDAGuard guard(persistent.device());
        ukv_enqueue_writeback_copies(scratch, scratch_slots.data(), persistent,
                                     target_slots.data(), staging,
                                     source_slots.data(),
                                     static_cast<int32_t>(scratch_slots.size()),
                                     reinterpret_cast<cudaStream_t>(stream));
      },
      py::arg("scratch"), py::arg("scratch_slots"), py::arg("persistent"),
      py::arg("target_slots"), py::arg("staging"), py::arg("source_slots"),
      py::arg("stream"));
  m.def(
      "publish_writeback_descriptor",
      [](int64_t descriptor_ptr, int64_t descriptor_slots,
         int64_t descriptor_slot, int64_t layer_index,
         int64_t required_fetch_seq, int64_t writeback_seq,
         const at::Tensor& entries, const at::Tensor& payload, int64_t stream) {
        using ukv_writeback::WritebackDescriptor;
        ukv_writeback::validate_descriptor(descriptor_ptr, descriptor_slots,
                                           descriptor_slot, layer_index,
                                           required_fetch_seq, writeback_seq);
        TORCH_CHECK(
            entries.device().is_cpu() && entries.is_contiguous() &&
                entries.scalar_type() == at::kLong && entries.dim() == 2 &&
                entries.size(1) == 5 && entries.size(0) > 0 &&
                entries.size(0) <= ukv_writeback::UKV_WRITEBACK_MAX_ENTRIES,
            "entries must be a contiguous CPU int64 [1..max_entries, 5] "
            "tensor");
        TORCH_CHECK(
            payload.is_pinned() && payload.is_contiguous() &&
                payload.nbytes() >= sizeof(WritebackDescriptor) &&
                reinterpret_cast<uintptr_t>(payload.data_ptr()) %
                        alignof(WritebackDescriptor) ==
                    0,
            "payload must be a 128-byte aligned pinned buffer of at least ",
            sizeof(WritebackDescriptor), " bytes");
        auto* host = static_cast<WritebackDescriptor*>(payload.data_ptr());
        *host = WritebackDescriptor{};
        host->entry_count = static_cast<uint32_t>(entries.size(0));
        host->layer_index = static_cast<uint32_t>(layer_index);
        host->writeback_seq = static_cast<uint64_t>(writeback_seq);
        host->required_fetch_seq = static_cast<uint64_t>(required_fetch_seq);
        const int64_t* fields = entries.const_data_ptr<int64_t>();
        for (int64_t i = 0; i < entries.size(0); ++i) {
          host->entries[i] = ukv_writeback::make_entry(fields + i * 5);
        }
        ukv_writeback::publish(
            reinterpret_cast<WritebackDescriptor*>(descriptor_ptr) +
                descriptor_slot,
            *host, reinterpret_cast<cudaStream_t>(stream));
      },
      py::arg("descriptor_ptr"), py::arg("descriptor_slots"),
      py::arg("descriptor_slot"), py::arg("layer_index"),
      py::arg("required_fetch_seq"), py::arg("writeback_seq"),
      py::arg("entries"), py::arg("payload"), py::arg("stream"));

  py::class_<RemapEntry>(m, "WorkerLRURemapEntry")
      .def(py::init<>())
      .def_readwrite("request_id", &RemapEntry::request_id)
      .def_readwrite("request_generation", &RemapEntry::request_generation)
      .def_readwrite("layer_name", &RemapEntry::layer_name)
      .def_readwrite("group_idx", &RemapEntry::group_idx)
      .def_readwrite("victim_logical_page_id",
                     &RemapEntry::victim_logical_page_id)
      .def_readwrite("logical_page_id", &RemapEntry::logical_page_id)
      .def_readwrite("target_block_id", &RemapEntry::target_block_id)
      .def_readwrite("compact_slot", &RemapEntry::compact_slot)
      .def_readwrite("victim_selected", &RemapEntry::victim_selected)
      .def("__repr__", [](const RemapEntry& r) {
        return "WorkerLRURemapEntry(request_id=" + r.request_id +
               ", logical_page_id=" + std::to_string(r.logical_page_id) +
               ", victim_logical_page_id=" +
               std::to_string(r.victim_logical_page_id) +
               ", target_block_id=" + std::to_string(r.target_block_id) + ")";
      });

  py::class_<AdmitPlanResult>(m, "AdmitPlanResult")
      .def(py::init([](std::string request_id, int64_t generation,
                       int64_t access_step, std::vector<RemapEntry> remaps,
                       std::vector<int64_t> fallback, int64_t row_index,
                       int64_t row_length) {
             return AdmitPlanResult{std::move(request_id),
                                    generation,
                                    access_step,
                                    std::move(remaps),
                                    std::move(fallback),
                                    row_index,
                                    row_length};
           }),
           py::arg("request_id"), py::arg("request_generation"),
           py::arg("access_step"), py::arg("remaps"), py::arg("fallback"),
           py::arg("row_index"), py::arg("row_length"))
      .def_readonly("request_id", &AdmitPlanResult::request_id)
      .def_readonly("request_generation", &AdmitPlanResult::request_generation)
      .def_readonly("access_step", &AdmitPlanResult::access_step)
      .def_readonly("remaps", &AdmitPlanResult::remaps)
      .def_readonly("fallback", &AdmitPlanResult::fallback)
      .def_readonly("row_index", &AdmitPlanResult::row_index)
      .def_readonly("row_length", &AdmitPlanResult::row_length);

  py::class_<WorkerLru, std::shared_ptr<WorkerLru>>(m, "WorkerLru")
      .def(py::init<int64_t, const std::string&, double, int64_t,
                    const std::string&, double, bool, bool>(),
           py::arg("protected_sink_pages") = 10,
           py::arg("eviction_policy") = "lru", py::arg("hot_decay") = 0.7,
           py::arg("hot_max_swaps") = 4,
           py::arg("hot_threshold_mode") = "relative",
           py::arg("hot_threshold") = 1.5, py::arg("hot_evict_selected") = true,
           py::arg("token_staging") = false)
      .def("wants_token_counts", &WorkerLru::wants_token_counts)
      .def_property_readonly("token_staging", &WorkerLru::token_staging)
      .def("sync_row", &WorkerLru::sync_row, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("block_row"), py::arg("prompt_len"),
           py::arg("tokens_per_page"), py::arg("access_step"),
           py::call_guard<py::gil_scoped_release>())
      .def("touch", &WorkerLru::touch, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("logical_page_ids"),
           py::arg("access_step"), py::call_guard<py::gil_scoped_release>())
      .def("plan", &WorkerLru::plan, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("miss_page_ids"),
           py::arg("selected_page_ids"), py::arg("access_step"),
           py::arg("pinned_page_ids") = std::vector<int64_t>{},
           py::arg("selected_token_counts") = std::nullopt,
           py::call_guard<py::gil_scoped_release>())
      .def("commit", &WorkerLru::commit, py::arg("remaps"),
           py::arg("access_step"), py::call_guard<py::gil_scoped_release>())
      .def("commit_batch", &WorkerLru::commit_batch, py::arg("remaps"),
           py::arg("access_steps"), py::call_guard<py::gil_scoped_release>())
      .def("admit_plan", &WorkerLru::admit_plan, py::arg("layer_name"),
           py::arg("group_idx"), py::arg("request_ids"),
           py::arg("request_generations"), py::arg("prompt_lens"),
           py::arg("access_steps"), py::arg("block_rows"),
           py::arg("selected_by_req"), py::arg("miss_by_req"),
           py::arg("tokens_per_page"), py::arg("want_fallback") = true,
           py::arg("pinned_by_req") = std::nullopt,
           py::arg("selected_counts_by_req") = std::nullopt,
           py::arg("admissible_by_req") = std::nullopt,
           py::call_guard<py::gil_scoped_release>())
      .def("clear_request", &WorkerLru::clear_request, py::arg("request_id"),
           py::arg("request_generation") = std::nullopt,
           py::call_guard<py::gil_scoped_release>())
      .def("clear", &WorkerLru::clear, py::call_guard<py::gil_scoped_release>())
      .def("num_states", &WorkerLru::num_states)
      .def("debug_state", &WorkerLru::debug_state, py::arg("request_id"),
           py::arg("request_generation"), py::arg("layer_name"),
           py::arg("group_idx"));

#ifdef USE_CUDA
  py::class_<WritebackTicket>(m, "WritebackTicket")
      .def_readonly("incarnation", &WritebackTicket::incarnation)
      .def_readonly("sequence", &WritebackTicket::sequence);
  py::class_<WritebackPlanSpec>(m, "WritebackPlanSpec")
      .def(py::init<>())
      .def(py::init([](at::Tensor page_ids, at::Tensor remote_pages,
                       at::Tensor token_to_req, at::Tensor is_valid,
                       int64_t num_requests,
                       std::vector<int64_t> request_ordinals,
                       std::vector<int64_t> prompt_lens,
                       std::vector<int64_t> access_steps,
                       int64_t tokens_per_page, int64_t staging_partition) {
             return WritebackPlanSpec{std::move(page_ids),
                                      std::move(remote_pages),
                                      std::move(token_to_req),
                                      std::move(is_valid),
                                      num_requests,
                                      std::move(request_ordinals),
                                      std::move(prompt_lens),
                                      std::move(access_steps),
                                      tokens_per_page,
                                      staging_partition};
           }),
           py::arg("page_ids"), py::arg("remote_pages"),
           py::arg("token_to_req"), py::arg("is_valid"),
           py::arg("num_requests"), py::arg("request_ordinals"),
           py::arg("prompt_lens"), py::arg("access_steps"),
           py::arg("tokens_per_page"), py::arg("staging_partition"))
      .def_readwrite("page_ids", &WritebackPlanSpec::page_ids)
      .def_readwrite("remote_pages", &WritebackPlanSpec::remote_pages)
      .def_readwrite("token_to_req", &WritebackPlanSpec::token_to_req)
      .def_readwrite("is_valid", &WritebackPlanSpec::is_valid)
      .def_readwrite("whole_pages", &WritebackPlanSpec::whole_pages)
      .def_readwrite("num_requests", &WritebackPlanSpec::num_requests)
      .def_readwrite("request_ordinals", &WritebackPlanSpec::request_ordinals)
      .def_readwrite("prompt_lens", &WritebackPlanSpec::prompt_lens)
      .def_readwrite("access_steps", &WritebackPlanSpec::access_steps)
      .def_readwrite("tokens_per_page", &WritebackPlanSpec::tokens_per_page)
      .def_readwrite("staging_partition",
                     &WritebackPlanSpec::staging_partition);
  py::class_<PreparedWritebackGroup, std::shared_ptr<PreparedWritebackGroup>>(
      m, "PreparedWritebackGroup");
  m.def("prepare_writeback_step", &prepare_writeback_step,
        py::arg("request_ids"), py::arg("generations"), py::arg("producer_ids"),
        py::arg("ordinals"), py::arg("prompt_lens"), py::arg("access_steps"),
        py::arg("num_requests"), py::arg("requests"), py::arg("row_map"),
        py::arg("archive_registry"), py::arg("warm_pins"), py::arg("groups"));
  py::class_<WritebackSubmission>(m, "WritebackSubmission")
      .def_readonly("ticket", &WritebackSubmission::ticket)
      .def_readonly("status", &WritebackSubmission::status)
      .def_readonly("predecessor", &WritebackSubmission::predecessor)
      .def_readonly("wait_phase", &WritebackSubmission::wait_phase);
  py::class_<WritebackTaskSpec>(m, "WritebackTaskSpec")
      .def(py::init<>())
      .def(py::init([](std::string layer_name, int64_t group_idx,
                       int64_t required_fetch_seq, int64_t staging_slot_base,
                       int64_t staging_slot_count, bool compact_slots,
                       std::vector<std::string> request_ids,
                       std::vector<int64_t> request_generations,
                       std::vector<int64_t> producer_ids,
                       std::vector<int64_t> row_indices,
                       std::vector<int64_t> row_lens,
                       std::vector<std::vector<int64_t>> warm_pins,
                       at::Tensor table_cpu, at::Tensor source_cache,
                       at::Tensor persistent_cache) {
             return WritebackTaskSpec{
                 std::move(layer_name),      group_idx,
                 required_fetch_seq,         staging_slot_base,
                 staging_slot_count,         compact_slots,
                 std::move(request_ids),     std::move(request_generations),
                 std::move(producer_ids),    std::move(row_indices),
                 std::move(row_lens),        std::move(warm_pins),
                 std::move(table_cpu),       std::move(source_cache),
                 std::move(persistent_cache)};
           }),
           py::arg("layer_name"), py::arg("group_idx"),
           py::arg("required_fetch_seq"), py::arg("staging_slot_base"),
           py::arg("staging_slot_count"), py::arg("compact_slots"),
           py::arg("request_ids"), py::arg("request_generations"),
           py::arg("producer_ids"), py::arg("row_indices"), py::arg("row_lens"),
           py::arg("warm_pins"), py::arg("table_cpu"), py::arg("source_cache"),
           py::arg("persistent_cache"))
      .def_readwrite("layer_name", &WritebackTaskSpec::layer_name)
      .def_readwrite("group_idx", &WritebackTaskSpec::group_idx)
      .def_readwrite("required_fetch_seq",
                     &WritebackTaskSpec::required_fetch_seq)
      .def_readwrite("staging_slot_base", &WritebackTaskSpec::staging_slot_base)
      .def_readwrite("staging_slot_count",
                     &WritebackTaskSpec::staging_slot_count)
      .def_readwrite("compact_slots", &WritebackTaskSpec::compact_slots)
      .def_readwrite("control_ptr", &WritebackTaskSpec::control_ptr)
      .def_readwrite("fetch_seq", &WritebackTaskSpec::fetch_seq)
      .def_readwrite("request_ids", &WritebackTaskSpec::request_ids)
      .def_readwrite("request_generations",
                     &WritebackTaskSpec::request_generations)
      .def_readwrite("producer_ids", &WritebackTaskSpec::producer_ids)
      .def_readwrite("row_indices", &WritebackTaskSpec::row_indices)
      .def_readwrite("row_lens", &WritebackTaskSpec::row_lens)
      .def_readwrite("warm_pins", &WritebackTaskSpec::warm_pins)
      .def_readwrite("table_cpu", &WritebackTaskSpec::table_cpu)
      .def_readwrite("source_cache", &WritebackTaskSpec::source_cache)
      .def_readwrite("persistent_cache", &WritebackTaskSpec::persistent_cache);
  py::class_<WritebackBatch>(m, "WritebackBatch")
      .def_readonly("ticket", &WritebackBatch::ticket)
      .def_readonly("order", &WritebackBatch::order)
      .def_readonly("descriptor_slot", &WritebackBatch::descriptor_slot)
      .def_readonly("writeback_seq", &WritebackBatch::writeback_seq)
      .def_readonly("layer_index", &WritebackBatch::layer_index)
      .def_readonly("required_fetch_seq", &WritebackBatch::required_fetch_seq)
      .def_readonly("remaps", &WritebackBatch::remaps)
      .def_readonly("source_slots", &WritebackBatch::source_slots)
      .def_readonly("scratch_slots", &WritebackBatch::scratch_slots)
      .def_readonly("access_steps", &WritebackBatch::access_steps)
      .def_readonly("row_indices", &WritebackBatch::row_indices)
      .def_readonly("entries", &WritebackBatch::entries)
      .def_readonly("results", &WritebackBatch::results)
      .def_readonly("request_applied", &WritebackBatch::request_applied)
      .def_readonly("archive_applied", &WritebackBatch::archive_applied)
      .def_readonly("terminal", &WritebackBatch::terminal)
      .def_readonly("cancelled", &WritebackBatch::cancelled)
      .def_readonly("published", &WritebackBatch::published)
      .def_readonly("failed", &WritebackBatch::failed)
      .def_readonly("error", &WritebackBatch::error);
  py::class_<WritebackSnapshot>(m, "WritebackSnapshot")
      .def_readonly("metrics", &WritebackSnapshot::metrics)
      .def_readonly("pending_request_ids",
                    &WritebackSnapshot::pending_request_ids)
      .def_readonly("pins", &WritebackSnapshot::pins)
      .def_readonly("descriptors", &WritebackSnapshot::descriptors)
      .def_readonly("free_scratch_slots",
                    &WritebackSnapshot::free_scratch_slots)
      .def_readonly("queued_jobs", &WritebackSnapshot::queued_jobs)
      .def_readonly("unreplayed_records",
                    &WritebackSnapshot::unreplayed_records)
      .def_readonly("stranded_records", &WritebackSnapshot::stranded_records)
      .def_readonly("execution_slots", &WritebackSnapshot::execution_slots)
      .def_readonly("next_seq", &WritebackSnapshot::next_seq)
      .def_readonly("has_inflight", &WritebackSnapshot::has_inflight)
      .def_readonly("ready", &WritebackSnapshot::ready)
      .def_readonly("closed", &WritebackSnapshot::closed)
      .def_readonly("failure", &WritebackSnapshot::failure);
  py::class_<WritebackLedger, std::shared_ptr<WritebackLedger>>(
      m, "WritebackLedger")
      .def(py::init<at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t,
                    int64_t>(),
           py::arg("scratch_cache"), py::arg("descriptor_ptr"),
           py::arg("descriptor_slots"), py::arg("entries_per_descriptor"),
           py::arg("task_capacity") = 32, py::arg("completion_capacity") = 64,
           py::arg("max_pending") = -1)
      .def_property_readonly("incarnation", &WritebackLedger::incarnation)
      .def_property_readonly("blocked_time_ns",
                             &WritebackLedger::blocked_time_ns)
      .def("activate", &WritebackLedger::activate, py::arg("layers"),
           py::call_guard<py::gil_scoped_release>())
      .def(
          "try_submit",
          [](WritebackLedger& self, const WritebackTaskSpec& spec) {
            // Copy mutable pybind fields while Python setters are excluded.
            WritebackTaskSpec snapshot = spec;
            py::gil_scoped_release release;
            return self.try_submit(std::move(snapshot));
          },
          py::arg("spec"))
      .def("block_rows", &WritebackLedger::block_rows, py::arg("ticket"),
           py::call_guard<py::gil_scoped_release>())
      .def("planning_pins", &WritebackLedger::planning_pins, py::arg("ticket"),
           py::call_guard<py::gil_scoped_release>())
      .def("set_plan", &WritebackLedger::set_plan, py::arg("ticket"),
           py::arg("plans"),
           py::arg("absolute_source_slots") = std::vector<int64_t>{},
           py::call_guard<py::gil_scoped_release>())
      .def("mark_armed", &WritebackLedger::mark_armed, py::arg("ticket"),
           py::call_guard<py::gil_scoped_release>())
      .def("mark_inputs_retired", &WritebackLedger::mark_inputs_retired,
           py::arg("ticket"), py::call_guard<py::gil_scoped_release>())
      .def("reserve", &WritebackLedger::reserve, py::arg("ticket"),
           py::call_guard<py::gil_scoped_release>())
      .def("mark_started", &WritebackLedger::mark_started, py::arg("ticket"),
           py::call_guard<py::gil_scoped_release>())
      .def("mark_host_enqueued", &WritebackLedger::mark_host_enqueued,
           py::arg("ticket"), py::call_guard<py::gil_scoped_release>())
      .def("mark_gpu_retired", &WritebackLedger::mark_gpu_retired,
           py::arg("ticket"), py::call_guard<py::gil_scoped_release>())
      .def("observe_ack", &WritebackLedger::observe_ack, py::arg("incarnation"),
           py::arg("slot"), py::arg("expected_seq"), py::arg("ready"),
           py::arg("completion_seq"), py::arg("fault_code") = 0,
           py::arg("fault_detail") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("cancel", &WritebackLedger::cancel, py::arg("ticket"),
           py::call_guard<py::gil_scoped_release>())
      .def("results", &WritebackLedger::results,
           py::arg("pending_only") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("confirm_result", &WritebackLedger::confirm_result, py::arg("order"),
           py::arg("request_applied"), py::arg("archive_applied"),
           py::arg("terminal_consumed") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("release_finished_bulk",
           [](WritebackLedger& self) {
             std::vector<WritebackLedger::TaskNode> reclaimed;
             ReleasedWritebacks out;
             {
               py::gil_scoped_release release;
               out = self.release_finished_bulk(reclaimed);
             }
             // Only references can run Python teardown, so only they are
             // dropped here, under one GIL hold instead of a reacquire per
             // tensor. The ledger mutex is no longer held, so no GIL-waiting
             // holder can block.
             for (auto& node : reclaimed) {
               WritebackLedger::release_tensors(node);
               AdmissionWorker::release_owner_references(
                   WritebackLedger::planner_owner(node));
             }
             self.reclaim(std::move(reclaimed));
             return py::make_tuple(std::move(out.released),
                                   std::move(out.error));
           })
      .def("snapshot", &WritebackLedger::snapshot,
           py::call_guard<py::gil_scoped_release>())
      .def("task_state", &WritebackLedger::task_state, py::arg("ticket"),
           py::call_guard<py::gil_scoped_release>())
      .def("close", &WritebackLedger::close, py::arg("remote_stopped") = false,
           py::call_guard<py::gil_scoped_release>());

  py::class_<WritebackWorker, std::shared_ptr<WritebackWorker>>(
      m, "WritebackWorker")
      .def(py::init<std::shared_ptr<WorkerLru>, int64_t, int64_t, int64_t>(),
           py::arg("lru"), py::arg("device"), py::arg("capacity") = 32,
           py::arg("fetch_landed_addr") = 0, py::keep_alive<1, 2>())
      .def("bind_ledger", &WritebackWorker::bind_ledger, py::arg("ledger"),
           py::arg("descriptor_tensor"),
           py::call_guard<py::gil_scoped_release>())
      .def(
          "submit_native",
          [](WritebackWorker& self, const WritebackTaskSpec& spec,
             const std::vector<AdmitPlanResult>& plans,
             const at::Tensor& table_gpu, int64_t stream,
             const std::vector<int64_t>& absolute_source_slots) {
            WritebackTaskSpec snapshot = spec;
            py::gil_scoped_release release;
            return self.submit_native(std::move(snapshot), plans, table_gpu,
                                      stream, absolute_source_slots);
          },
          py::arg("spec"), py::arg("plans"), py::arg("table_gpu"),
          py::arg("stream"),
          py::arg("absolute_source_slots") = std::vector<int64_t>{})
      .def("arm_native", &WritebackWorker::arm_native, py::arg("ticket"),
           py::arg("stream"), py::call_guard<py::gil_scoped_release>())
      .def("cancel_native", &WritebackWorker::cancel_native, py::arg("ticket"),
           py::arg("retirement_stream") = std::nullopt,
           py::call_guard<py::gil_scoped_release>())
      .def("wait_native", &WritebackWorker::wait_native, py::arg("ticket"),
           py::arg("phase") = "terminal", py::arg("timeout_s") = 30.0,
           py::call_guard<py::gil_scoped_release>())
      .def("wait_staging_both_readers_done",
           &WritebackWorker::wait_staging_both_readers_done, py::arg("ticket"),
           py::arg("timeout_s") = 30.0,
           py::call_guard<py::gil_scoped_release>())
      .def("order_staging_reuse_on_stream",
           &WritebackWorker::order_staging_reuse_on_stream, py::arg("ticket"),
           py::arg("stream"), py::arg("timeout_s") = 30.0,
           py::call_guard<py::gil_scoped_release>())
      .def("wait_native_holding_gil_for_test",
           &WritebackWorker::wait_native_holding_gil_for_test,
           py::arg("ticket"), py::arg("phase") = "terminal",
           py::arg("timeout_s") = 30.0)
      .def("submit", &WritebackWorker::submit, py::arg("source_cache"),
           py::arg("persistent_cache"), py::arg("scratch_cache"),
           py::arg("remaps"), py::arg("source_slots"), py::arg("scratch_slots"),
           py::arg("access_steps"), py::arg("row_indices"),
           py::arg("table_cpu"), py::arg("table_gpu"), py::arg("row_lens"),
           py::arg("entries"), py::arg("descriptor_ptr"),
           py::arg("descriptor_slots"), py::arg("descriptor_slot"),
           py::arg("layer_index"), py::arg("required_fetch_seq"),
           py::arg("writeback_seq"), py::arg("stream"),
           py::call_guard<py::gil_scoped_release>())
      .def("drain", &WritebackWorker::drain, py::arg("ticket") = 0,
           py::arg("timeout_s") = 30.0,
           py::call_guard<py::gil_scoped_release>())
      .def("wait_on_stream", &WritebackWorker::wait_on_stream,
           py::arg("stream"), py::arg("ticket") = 0,
           py::arg("timeout_s") = 30.0,
           py::call_guard<py::gil_scoped_release>())
      .def("completed", &WritebackWorker::completed,
           py::call_guard<py::gil_scoped_release>())
      .def("close", &WritebackWorker::close, py::arg("timeout_s") = 30.0,
           py::arg("remote_stopped") = false,
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("last_submitted", &WritebackWorker::last_submitted)
      .def_property_readonly("local_quiescent",
                             &WritebackWorker::local_quiescent)
      .def_property_readonly("closed", &WritebackWorker::closed)
      .def("pause_for_test", &WritebackWorker::pause_for_test,
           py::arg("paused"))
      .def("set_delays_for_test", &WritebackWorker::set_delays_for_test,
           py::arg("before_process_ms"), py::arg("before_record_ms"))
      .def("fail_before_publish_for_test",
           &WritebackWorker::fail_before_publish_for_test, py::arg("fail"))
      .def("fail_before_process_for_test",
           &WritebackWorker::fail_before_process_for_test, py::arg("fail"))
      .def("fail_after_publish_for_test",
           &WritebackWorker::fail_after_publish_for_test, py::arg("fail"))
      .def("pause_status_apply_for_test",
           &WritebackWorker::pause_status_apply_for_test, py::arg("paused"))
      .def("pause_gpu_retirement_for_test",
           &WritebackWorker::pause_gpu_retirement_for_test, py::arg("paused"))
      .def("pause_host_completion_for_test",
           &WritebackWorker::pause_host_completion_for_test, py::arg("paused"))
      .def("wait_status_snapshot_for_test",
           &WritebackWorker::wait_status_snapshot_for_test,
           py::arg("after") = 0, py::arg("timeout_s") = 5.0,
           py::call_guard<py::gil_scoped_release>())
      .def("wait_capacity_waiter_for_test",
           &WritebackWorker::wait_capacity_waiter_for_test,
           py::arg("timeout_s") = 5.0, py::call_guard<py::gil_scoped_release>())
      .def("wait_host_done_holding_gil_for_test",
           &WritebackWorker::wait_host_done_holding_gil_for_test,
           py::arg("ticket"), py::arg("timeout_s") = 30.0);

  py::class_<AdmissionWorker, std::shared_ptr<AdmissionWorker>>(
      m, "AdmissionWorker")
      .def(py::init(&AdmissionWorker::create), py::arg("lru"),
           py::arg("fetch_landed_addr") = 0, py::arg("group_pages_addr") = 0,
           py::arg("group_pages_counts_addr") = 0,
           py::arg("group_pages_packed_addr") = 0, py::keep_alive<1, 2>())
      .def("submit", &AdmissionWorker::submit, py::arg("tag"),
           py::arg("page_ids"), py::arg("remote_pages"),
           py::arg("token_to_req"), py::arg("is_valid"),
           py::arg("staging_cache"), py::arg("persistent_cache"),
           py::arg("layer_name"), py::arg("group_idx"), py::arg("request_ids"),
           py::arg("request_generations"), py::arg("prompt_lens"),
           py::arg("access_steps"), py::arg("tokens_per_page"),
           py::arg("num_requests"), py::arg("staging_slot_base") = 0,
           py::arg("staging_partition") = 0,
           py::arg("block_table_cpu") = py::none(),
           py::arg("block_table_gpu") = py::none(),
           py::arg("block_table_row_lens") = py::none(),
           py::arg("row_index_map") = py::none(),
           py::arg("mirror_requests") = py::none(),
           py::arg("on_complete") = py::none(), py::arg("control_ptr") = 0,
           py::arg("fetch_seq") = 0, py::arg("pinned_by_req") = std::nullopt,
           py::arg("request_key") = 0, py::arg("pins_key") = 0)
      .def("submit_prepared_writeback",
           &AdmissionWorker::submit_prepared_writeback, py::arg("worker"),
           py::arg("prepared"), py::arg("source_cache"), py::arg("fetch_seq"),
           py::arg("slot_base"), py::arg("slot_count"), py::arg("page_ids"),
           py::arg("remote_pages"), py::arg("token_to_req"),
           py::arg("is_valid"), py::arg("partition"), py::arg("stream"),
           py::arg("timeout_s") = 0.0, py::arg("whole_pages") = std::nullopt,
           py::arg("control_ptr") = 0, py::arg("landed_fetch_seq") = 0,
           py::arg("fused_packed") = 0, py::arg("fused_packed_pages_cap") = 0,
           py::arg("fused_packed_flag_len") = 0,
           py::arg("fused_packed_counts") = false,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "submit_writeback",
          [](AdmissionWorker& self, std::shared_ptr<WritebackWorker> worker,
             const WritebackTaskSpec& spec, const at::Tensor& table_gpu,
             const WritebackPlanSpec& plan, int64_t stream, double timeout_s) {
            // This is the span a Python-level profile attributes to the call,
            // so timing it here is what makes the profiled figure comparable
            // with a probe-free one. The two copies exist so the caller may
            // keep mutating its own spec objects; they are separated out
            // because they were previously guessed to be the dominant cost.
            const bool trace = admission_trace_enabled();
            const int64_t t_enter = trace ? now_ns() : 0;
            WritebackTaskSpec snapshot = spec;
            WritebackPlanSpec plan_snapshot = plan;
            const int64_t t_copied = trace ? now_ns() : 0;
            py::gil_scoped_release release;
            auto submission = self.submit_writeback(
                std::move(worker), std::move(snapshot), table_gpu,
                std::move(plan_snapshot), stream, timeout_s);
            if (trace) {
              static thread_local PhaseStats s_copy, s_call, s_total;
              const int64_t t_end = now_ns();
              s_copy.add(t_copied - t_enter);
              s_call.add(t_end - t_copied);
              s_total.add(t_end - t_enter);
              if (s_total.count % kTraceEvery == 0) {
                std::fprintf(
                    stderr,
                    "ukv-admission submit_entry: n=%lld total_p50=%.3fms "
                    "p99=%.3f max=%.3f | arg_copy=%.3f call=%.3f\n",
                    static_cast<long long>(s_total.count), s_total.p50_ms(),
                    s_total.p99_ms(), s_total.max_ms(), s_copy.p50_ms(),
                    s_call.p50_ms());
                for (PhaseStats* stat : {&s_copy, &s_call, &s_total}) {
                  stat->reset_window();
                }
              }
            }
            return submission;
          },
          py::arg("worker"), py::arg("spec"), py::arg("table_gpu"),
          py::arg("plan"), py::arg("stream"), py::arg("timeout_s") = 30.0)
      .def("submit_plan", &AdmissionWorker::submit_plan, py::arg("tag"),
           py::arg("page_ids"), py::arg("remote_pages"),
           py::arg("token_to_req"), py::arg("is_valid"), py::arg("layer_name"),
           py::arg("group_idx"), py::arg("request_ids"),
           py::arg("request_generations"), py::arg("prompt_lens"),
           py::arg("access_steps"), py::arg("tokens_per_page"),
           py::arg("num_requests"), py::arg("staging_partition"),
           py::arg("block_table_cpu"), py::arg("block_table_row_lens"),
           py::arg("row_index_map"), py::arg("pinned_by_req") = std::nullopt)
      .def("wait_plan", &AdmissionWorker::wait_plan, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("discard_plan", &AdmissionWorker::discard_plan, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("has_plan", &AdmissionWorker::has_plan, py::arg("tag"))
      .def_property_readonly("plan_completed_count",
                             &AdmissionWorker::plan_completed_count)
      .def_property_readonly("plan_worker_tid",
                             &AdmissionWorker::plan_worker_tid)
      .def("pause_plans_for_test", &AdmissionWorker::pause_plans_for_test,
           py::arg("paused"))
      .def("wait_plan_started_for_test",
           &AdmissionWorker::wait_plan_started_for_test, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("wait_plan_input_reads_started_for_test",
           &AdmissionWorker::wait_plan_input_reads_started_for_test,
           py::arg("tag"), py::arg("timeout_s") = 5.0,
           py::call_guard<py::gil_scoped_release>())
      .def("set_thread_exit_tensor_for_test",
           &AdmissionWorker::set_thread_exit_tensor_for_test, py::arg("tensor"),
           py::arg("timeout_s") = 5.0, py::arg("use_pthread_key") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("wait_shutdown_started_for_test",
           &AdmissionWorker::wait_shutdown_started_for_test,
           py::arg("timeout_s") = 5.0, py::call_guard<py::gil_scoped_release>())
      .def("shutdown", &AdmissionWorker::shutdown, py::arg("timeout_s") = 30.0,
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("threads_exited", &AdmissionWorker::threads_exited)
      .def_property_readonly("local_quiescent",
                             &AdmissionWorker::local_quiescent)
      .def_property_readonly("closed", &AdmissionWorker::closed)
      .def("mark_inputs_ready", &AdmissionWorker::mark_inputs_ready,
           py::arg("layer_name"))
      .def_property_readonly("marks_claimed", &AdmissionWorker::marks_claimed)
      .def_property_readonly("fused_groupings",
                             &AdmissionWorker::fused_groupings)
      .def_property_readonly("marks_self_recorded",
                             &AdmissionWorker::marks_self_recorded)
      .def("signal_consumed", &AdmissionWorker::signal_consumed, py::arg("tag"),
           py::arg("consumed_event"))
      .def("wait_result", &AdmissionWorker::wait_result, py::arg("tag"),
           py::call_guard<py::gil_scoped_release>())
      .def("wait_result_discard", &AdmissionWorker::wait_result_discard,
           py::arg("tag"), py::call_guard<py::gil_scoped_release>())
      .def("wait_copies_on_stream", &AdmissionWorker::wait_copies_on_stream,
           py::arg("tag"), py::call_guard<py::gil_scoped_release>())
      .def("wait_callback_done", &AdmissionWorker::wait_callback_done,
           py::arg("tag"), py::call_guard<py::gil_scoped_release>())
      .def("take_pending_mirror_replay",
           &AdmissionWorker::take_pending_mirror_replay,
           py::call_guard<py::gil_scoped_release>())
      // No gil_scoped_release: this one drives the CPython API throughout.
      .def("replay_mirror_patches", &AdmissionWorker::replay_mirror_patches,
           py::arg("mirror_requests"))
      .def("stage_mirror_replay_for_test",
           &AdmissionWorker::stage_mirror_replay_for_test, py::arg("remaps"))
      .def_property_readonly("mirror_replay_deferred",
                             &AdmissionWorker::mirror_replay_deferred)
      .def_property_readonly("mirror_replay_active",
                             &AdmissionWorker::mirror_replay_active);
#endif
}
