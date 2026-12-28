# Route 2: NVLS Hardware Multicast Peer-Fetch Remodel

Date: 2026-11-23 · Gate: `UNIFIED_KV_NVLS_MULTICAST=1` · Tree: `wt-ukv-glm51-dp4`

## 1. Principle

Unicast P→D fan-out pays **K×** bytes on the Prefill TX port for K identical
Decode TP replicas. Hopper NVSwitch multicast (`cuMulticast*` + `multimem.st`)
collapses that to **1×** on the wire: one store is hardware-replicated into every
bound member's physical memory.

Microbench on 8×H20-3e (NV18) showed:

| Path | CTAs | Effective unique GB/s | vs 12-SM unicast baseline |
|------|------|----------------------|---------------------------|
| Unicast 4-stream | 12 | ~baseline | 1.0× |
| Route 1 register fan-out | 3–4 | loses | 2.0–2.4× slower |
| **Route 2 NVLS multimem.st** | **3** | **beats baseline** | **and breaks the 112.5 GB/s unicast wall under skew** |

Iron rules from that probe (must hold in production):

1. **Every member GPU binds local physical memory**, including Prefill scratch.
   Sender-unbound falls back to a ~43 GB/s path.
2. **Writer uses `multimem.st` into the MC VA**, never TMA into the MC VA
   (TMA hung in probe).
3. **One control protocol**, with gather + bitwise plan agree → MC path;
   partial / divergent → per-consumer unicast fallback (already in the CUDA
   kernel).
4. **POSIX FD** shareable handles only (FABRIC unsupported on this stack).
5. Prefill/Decode run with **disjoint `CUDA_VISIBLE_DEVICES`** (0–3 vs 4–7),
   so each process can only `cuMulticastAddDevice` its own GPU; the MC object
   is created with `numDevices=1+K` and completed across processes.

## 2. Target topology

```
Prefill DP rank i (GPU P_i)                 Decode TP=K (GPU D_0..D_{K-1})
┌─────────────────────────────┐            ┌──────────────────────────────┐
│ MPS child                   │            │ per-rank VMM staging (phys)  │
│  3–4 CTA NVLS persistent    │ multimem.st│  bound into MC object M_i    │
│  kernel (no writeback CTA)  │───────────►│  FlashMLA reads unicast VA   │
│  mc_va → M_i                │  1× bytes  │  control/request still IPC   │
└─────────────────────────────┘            └──────────────────────────────┘
```

- One MC object **per Prefill DP rank**: members `{P_i, D_0, …, D_{K-1}}`.
- Decode keeps **one** VMM staging buffer, bound into every Prefill's MC
  (multi-producer). Offsets stay the existing multi-session layout.
- Unicast cudaIpc staging mappings remain as **fallback** destinations when
  the gather window misses or plans diverge.

## 3. Component map

| Layer | Change |
|-------|--------|
| CUDA ext (mostly done) | Split `create` / `add_device` for multi-process; keep single-process helper. Kernel `ukv_peer_fetch_nvls_persistent_kernel` + `prefill_start_nvls_worker` already present. |
| Config | `UNIFIED_KV_NVLS_MULTICAST`, `UNIFIED_KV_NVLS_CTAS` (default 3), `UNIFIED_KV_NVLS_GATHER_GRACE_US` (default 200). |
| Decode staging | `WorkerStagingWorkspace` allocates via `alloc_vmm_staging` when NVLS on. |
| FD broker | Same-host Unix socket + `SCM_RIGHTS` to move MC POSIX FDs (NIXL cannot carry FDs). |
| Negotiation | Buffer all K Decode TP `UKV_GPU_REGISTER`s for one consumer engine; run FD protocol; start **one** NVLS worker instead of K unicast workers. |
| MPS child | `init_nvls` payload: open K×{control,request,unicast_staging} + import MC FD → `bind_producer_and_map` → `prefill_start_nvls_worker`. |
| SM budget | Default 3 CTAs, **no writeback CTA** (Stage B). Conservation writeback deferred / host path while gated. |

## 4. Setup sequence (one Prefill × K Decode)

```
Decode TP ranks                     Prefill parent / MPS child
──────────────                     ─────────────────────────
alloc_vmm_staging(bytes, mc_devs)
listen UDS nvls_fd_socket
REGISTER{…, nvls{sock, alloc_bytes,
         tp_rank, tp_size, uuid}}
                                   wait until K regs for engine_id
                                   create_multicast(alloc_bytes, 1+K)
                                   add_device(P_i)
                                   send MC FD → each Decode sock
import_multicast(fd) + add_device
ACK added
                                   wait K ACKs
                                   BIND_GO
bind_staging(mc, staging_ptr)
ACK bound
                                   recv_handle(MC fd) in MPS child
                                   import + bind_producer_and_map
                                   open K unicast IPC stagings
                                   prefill_start_nvls_worker(K, mc_va, …)
                                   READY → each Decode TP
```

## 5. Runtime data path

Unchanged publish/wait on Decode: each TP still publishes its `FetchRequest` /
`FetchControl` and waits on `completion_seq`.

Prefill NVLS kernel (leader CTA):

1. Spin until ≥1 consumer `request_ready`.
2. Gather up to `gather_grace_us` for the full K-mask.
3. If all arrived and plans match bitwise → `multimem.st` into `mc_staging_base`,
   release all K `completion_seq`.
4. Else → unicast fallback into `consumer_unicast_staging[c]` per arrived
   consumer (idle ones untouched).

## 6. Rollout gates

1. **Unit**: VMM alloc + single-process 2-GPU MC bind + multimem store bit-exact.
2. **FD broker**: Decode listener ↔ Prefill sender round-trip on localhost.
3. **MPS**: child import MC FD, `bind_producer_and_map`, 3-CTA kernel, bit-exact
   vs unicast baseline on 1P→4D.
4. **PD smoke**: `UNIFIED_KV_NVLS_MULTICAST=1` on existing DP4→TP4 script;
   compare TPOT / `prefill_nvls_stats` (mc / mismatch / partial / total).
5. **Default off** until (4) is green; SM cut `UNIFIED_KV_NVLS_CTAS=3` aligned
   with Stage B reserve.

## 7. Non-goals (v1)

- Cross-host NVLS (same-host `host_identity` remains mandatory).
- Writeback CTA inside the NVLS persistent grid.
- Route 1 register fan-out (kept as historical alternative only).
- Changing FlashMLA to read MC VA (unicast VA of bound staging is enough).

## 8. Failure / reject policy

Reject NVLS (fall back to today's K unicast workers) when any of:

- `nvls_supported(device)` false, or extension missing symbols.
- Decode staging not VMM-backed / alloc_bytes disagree across TP ranks.
- FD protocol timeout or incomplete AddDevice set.
- `writeback_enabled` required by a path that cannot yet run without the
  writeback CTA **and** operator did not accept host writeback — v1 simply
  starts NVLS with writeback descriptor ptrs omitted (conservation row
  metadata still allowed); if that is unacceptable, reject the NVLS pairing.

Fail closed on ABI / geometry mismatches exactly as today's peer-fetch.
