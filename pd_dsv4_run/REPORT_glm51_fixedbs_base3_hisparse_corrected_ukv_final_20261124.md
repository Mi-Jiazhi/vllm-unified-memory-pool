# GLM-5.1-FP8（78 层, No-MTP）：Base3 / HiSparse / UKV Final / UKV NVLS v3 最终数据与执行脚本

- **整理日期**：2026-11-24
- **统一基准口径**：`zai-org/GLM-5.1-FP8`（78 层，双端 No-MTP，`humming 0.1.18`，`72,000` token 唯一冷 Prompt，D 端 `--watermark 0.05`，`ignore_eos=True`）

---

## 1. 78 层固定 `bs` 单 D（8 卡）最终吞吐与 ITL 数据

> 表中每格格式：`单 D 吞吐 (tok/s) / 平均 ITL (ms) / D_kv%`。

| `bs` | `Base3` (`PP2×TP4`, `u=0.90`) | `HiSparse` (`TP8`, `u=0.93`) | `UKV Final` (`CTA=3`, `r=0.20`) | `UKV NVLS v3` (`CTA=4`, `r=0.20`) |
| :---: | :---: | :---: | :---: | :---: |
| **1** | — | — | `51.1` / `19.56` / `2.8%` | — |
| **2** | `111.3` / `17.97` / `13.4%` | — | — | — |
| **4** | `202.7` / `19.73` / `26.7%` | `187.3` / `21.36` / `10.7%` | `185.0` / `21.63` / `11.1%` | — |
| **6** | `255.5` / `23.48` / `40.0%` | — | — | — |
| **8** | `340.7` / `23.48` / `53.3%` | `281.8` / `28.39` / `21.4%` | `318.7` / `25.10` / `22.1%` | `303.3` / `26.38` / `21.3%` |
| **12** | `406.1` / `29.55` / `79.6%` | `345.3` / `34.75` / `32.1%` | — | — |
| **14** | `447.8` / `31.26` / `93.7%` | — | — | — |
| **16** | — | `377.3` / `42.41` / `42.7%` | `495.1` / `32.32` / `44.0%` | `482.7` / `33.15` / `42.4%` |
| **20** | — | `410.7` / `48.70` / `53.3%` | — | — |
| **24** | — | `429.2` / `55.91` / `64.0%` | `630.4` / `38.07` / `65.8%` | `619.6` / `38.73` / `63.3%` |
| **28** | — | `451.8` / `61.97` / `74.6%` | — | — |
| **32** | — | `470.0` / `68.08` / `85.2%` | `719.8` / `44.46` / `87.4%` | `711.0` / `45.01` / `84.2%` |
| **35** | — | `458.4` / `76.40` / `93.1%` | — | — |

### 原始结果路径
- `Base3`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_tier1_hg18_vs_base_c2_20261122/A4_base3_pp2_4038_nomtp_prof8/summary.json`
- `HiSparse`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_gates_20261121/N5_hs_nomtp/summary.json`（`bs=35` 对齐窗口取自 `28.12.130.156` 上 `N5_hs_nomtp/decode.log`）
- `UKV Final`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_tier1_hg18_vs_base_c2_20261122/P9b_lever123_post_moe_overlap_cta3_prof24/summary.json`
- `UKV NVLS v3`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_nvls_78l_d_itl_v3_20261123/D_nvls_v3_cta4_fork_prof24/summary.json`

---

## 2. 64 卡 `4P4D` AgentX 稳态参考数据（`prof-rel [900, 1800)s`）

| 系统 / 档位 | Warmup (`s`) | 服务端 4D 稳态 (`tok/s`) | 客户端稳态 (`tok/s`) | 稳态 `D_run` (`每D`) | 稳态 ITL 均/p50 (`ms`) | 稳态 TTFT p50 (`s`) | 稳态 `D_kv` / `P_kv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HiSparse A8p2 P192` | `1,132.7` | `1,718.7` | `1,600.2` | `121.2` (`30.3`) | `71.09 / 70.12` | `19.88` | `88.6%` / `62.1%` |
| `HiSparse A8dp8 P192` | `750.2` | `1,775.7` | `1,668.6` | `123.8` (`31.0`) | `69.95 / 68.43` | `14.49` | `91.5%` / `20.0%` |
| `HiSparse A8dp8 P256` | `879.5` | `1,784.7` | `1,672.4` | `134.0` (`33.5`) | `75.93 / 78.04` | `48.96` | `93.4%` / `55.9%` |
| `UKV Final (CTA=3) P192` | `998.5` | `1,731.5` | `1,680.7` | `78.8` (`19.7`) | `48.34 / 47.94` | `26.33` | `67.2%` / `59.6%` |
| `UKV NVLS v3 (CTA=4) P192` | `612.6` | `1,920.4` | `1,877.5` | `100.1` (`25.0`) | `54.59 / 53.79` *(ICL p50 `43.55`)* | `16.40` | `82.1%` / `56.8%` |
| `UKV NVLS v3 (CTA=4) P256` | `808.1` | `2,075.3` | `1,985.8` | `115.1` (`28.8`) | `57.09 / 56.26` *(ICL p50 `44.72`)* | `47.03` | `90.2%` / `79.2%` |

---

## 3. 执行脚本与复现命令

### 3.1 78 层固定 `bs` 单 D 基准脚本

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
BENCH_C2=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_tier1_hg18_vs_base_c2.py
BENCH_HS=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_glm51_1p1d.py

# 1) Base3 (PP2xTP4, UKV=0, u=0.90)
$PY -u "$BENCH_C2" \
  --mode base3_pp2 \
  --host-a 28.12.25.88 --host-b 28.12.130.121 \
  --proxy-port 18404 \
  --tag A4_base3_pp2_4038_nomtp_prof8 \
  --pp-partition 40,38 \
  --levels 2,4,6,8,12,16 \
  --profile-bs 8

# 2) HiSparse (TP8, u=0.93, 256 GiB Host, No-MTP)
$PY -u "$BENCH_HS" \
  --mode hisparse_nomtp \
  --host-a 28.12.27.89 --host-b 28.12.130.156 \
  --proxy-port 18205 \
  --tag N5_hs_nomtp \
  --run-root /dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_gates_20261121 \
  --levels 4,8,12,16,20,24,28,32,36 \
  --no-profile

# 3) UKV Final (CTA=3, r=0.20, u=0.90)
$PY -u "$BENCH_C2" \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.128.166 --host-b 28.12.131.87 \
  --proxy-port 18405 \
  --tag P9b_lever123_post_moe_overlap_cta3_prof24 \
  --pp-partition 40,38 \
  --levels 1,4,8,16,24,32 \
  --p0p1 --persistent-ctas 3 --profile-bs 24 \
  --accuracy-check

# 4) UKV NVLS v3 (CTA=4, r=0.20, u=0.90)
$PY -u "$BENCH_C2" \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.25.175 --host-b 28.12.25.81 \
  --proxy-port 18412 \
  --tag D_nvls_v3_cta4_fork_prof24 \
  --run-root /dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_nvls_78l_d_itl_v3_20261123 \
  --pp-partition 40,38 \
  --levels 8,16,24,32 \
  --p0p1 --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1 \
  --profile-bs 24 --accuracy-check
```

### 3.2 64 卡 `4P4D` AgentX 脚本（UKV NVLS v3）

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
RUN_SCRIPT=/dockerdata/ukv3m/agentx_repro/scripts3m/run_4p4d_glm51_dp4.py
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs4p4d

COMMON_ARGS="--pp-partition 40,38 --ratio 0.20 --p-util 0.94 --d-util 0.90 \
  --p-chunk 4096 --no-mtp --c4a-permute 1 --ws-mult 2 --warm-read-chunk 2048 \
  --warm-max-inflight 2 --hg18-decode-opts 1 --max-new-reqs-per-decode-step 2 \
  --decode-token-soft-cap 2350000 --dp-kv-token-soft-cap 880000 \
  --handoff-inflight-soft-cap 10 --duration 1800 --grace 600 \
  --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1"

# Cluster 2 (h1..h4): P192
$PY -u "$RUN_SCRIPT" --tag glm51_ukv_nvls_v3_cta4_4038_p192_20261124 --parallel 192 --front-port 8300 $COMMON_ARGS \
  --pairs h1:28.12.25.175:28.12.25.81 h2:28.12.128.166:28.12.131.87 h3:28.12.25.88:28.12.130.121 h4:28.12.129.189:28.12.24.101

# Cluster 1 (g1..g4): P256
$PY -u "$RUN_SCRIPT" --tag glm51_ukv_nvls_v3_cta4_4038_p256_20261124 --parallel 256 --front-port 8301 $COMMON_ARGS \
  --pairs g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237 g3:28.12.131.123:28.12.24.176 g4:28.12.129.138:28.12.26.16
```
