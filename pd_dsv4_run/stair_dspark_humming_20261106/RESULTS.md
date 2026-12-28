# Decode staircase: Humming W4A8 and DSpark on a TP8 D (2026-11-06)

Single TP8 D (8 × H20-3e), DeepSeek-V4-Pro b5968e91 (+ DSpark module from
DeepSeek-V4-Pro-DSpark 7c09739f, same main weights), vLLM cc1d020 + fixes ①–⑥
(`/dockerdata/vllm_main_ab`), Model Runner V2 on every instance, P → D over
MooncakeConnector (no store), D without prefix caching, D
`--max-num-batched-tokens 2048`, FULL_DECODE_ONLY cudagraphs. Workload: the L6
staircase driver (`staircase_driver_mc.py`, proxy mode): 81,920-token shared
LongBench-v2 prefix + unique suffix, temperature 0, ignore_eos, max_tokens 8192
(contexts 82–90K), lanes +4 per stair, 3 s settle, 15 s window; throughput from
the D's generation counter.

| D config | host | KV tokens (log) | P |
| --- | --- | ---: | --- |
| base: Marlin | 27.103 | 2,723,846 | 27.241 (plain) |
| Humming W4A8, auto (grouped) GEMM | 130.9 | 1,674,541 | 27.241 |
| Humming W4A8, indexed GEMM (`VLLM_HUMMING_MOE_GEMM_TYPE=1`) | 130.9 | 2,723,700 | 27.241 |
| DSpark k=7, Marlin | 25.175 | 2,083,163 | 24.230 (DSpark, retention 2048) |
| DSpark k=7 + Humming W4A8 indexed | 131.87 | 2,082,726 | 24.230 |

Output tok/s per D (ratio to base):

| bs | base | Humming grouped | Humming indexed | DSpark | Humming indexed + DSpark |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 208 | 0.98× | 1.13× | 3.40× | 4.22× |
| 8 | 335 | 0.96× | 1.16× | 2.70× | 4.01× |
| 12 | 383 | 0.93× | 1.18× | 2.75× | 3.62× |
| 16 | 494 | 0.92× | 1.22× | 1.64× | 2.97× |
| 20 | 554 | 0.85× | 1.23× | 1.52× | 3.13× |
| 24 | 639 | 0.87× | 1.28× | 1.54× | 2.91× |
| 28 | 663 | 0.84× | 1.28× | 1.24× | 2.72× |
| 32 | 753 | 0.84× | 1.29× | 1.24× | 2.58× |
| 36 | 798 | — | 1.27× | 1.16× | 2.38× |
| 48 | 950 | — | 1.28× | — | — |
| 52 | 970 | — | 1.23× | — | — |

DSpark mean acceptance length on this workload: 6.9 (Marlin) / 6.8 (Humming)
out of 8 (k + 1), i.e. ~85% of drafts accepted — long-document continuation at
temperature 0 is far easier to draft than agentic traffic; treat the DSpark
columns as an upper bound.

DSpark acceptance on the AgentX workload (AIPerf `inferencex-agentx-mvp`,
thinking=high injected by the proxy, concurrency 16, same DSpark P/D pair; D
counters): whole run 9,896 draft rounds, 19,715 accepted → acceptance length
2.99 (k + 1 = 8), draft acceptance 28%. Mid-run snapshot (2,355 rounds):
per-position acceptance 0.70, 0.51, 0.37, 0.25, 0.16, 0.10, 0.06 → expected
acceptance length for shorter drafts: k=3 ≈ 2.58, k=2 ≈ 2.21.
AIPerf builds AgentX prompts from token-count traces (hash ids), so this is the
acceptance of the AgentX benchmark as run, not of real agent traffic.

Estimated AgentX-acceptance throughput with k=7 (staircase verify-round time ×
acceptance 2.99 instead of ~6.9), ratio to base / to Humming indexed alone:

| bs | DSpark (Marlin) | Humming indexed + DSpark |
| ---: | ---: | ---: |
| 4 | 1.47× | 1.84× / 1.63× |
| 8 | 1.17× | 1.75× / 1.51× |
| 16 | 0.71× | 1.29× / 1.06× |
| 24 | 0.66× | 1.27× / 0.99× |
| 36 | 0.50× | 1.04× / 0.82× |

See `report_humming_dspark_decode.html` (built by `build_report.py`) for the full write-up.

Data: `data/*.jsonl` (driver `stairs.jsonl` per run). Raw logs on each host under
`/dockerdata/ukv3m/agentx_repro/stair_dsh/runs/{r1,r1b,r2}/`.

Notes:
- D KV capacity depends strongly on `--max-num-batched-tokens`: the base D has
  1,068,193 tokens at 8192 (the formal AgentX setting) vs 2,723,846 at 2048.
- Humming's auto GEMM choice (grouped) costs 39% of KV and 2–16% step time;
  indexed GEMM is faster than Marlin at every batch and costs no KV.
- vLLM cc1d020 V2 + MooncakeConnector asserts in
  `Scheduler._update_from_kv_xfer_finished` (`assert req_id in self.requests`)
  when a KV transfer completes for a request already aborted (client
  disconnect while the request waits for P's KV); seen three times here.
- The DSpark P needed `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048`: with 16384
  its prefix hit was 78% (vs 99% on the plain P) and replacements starved the D.
