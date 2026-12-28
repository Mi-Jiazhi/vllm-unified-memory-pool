# GLM-5.1-FP8（78 层, No-MTP）：UKV (`NVLS v3 CTA=4`) / Base3 / HiSparse 固定 `bs`–ITL 与吞吐曲线报告

- **测试日期**：2026-11-25
- **统一基准口径**：`zai-org/GLM-5.1-FP8`（78 层, block FP8 `[128,128]`, 双端 No-MTP, `humming 0.1.18`, `72,000` token 唯一冷 Prompt, `ignore_eos=True`, `temperature=0.6`, D 端 `--watermark 0.05`, 每测点稳定 `5 s` + 干净窗口采样 `20 s`, 全部测点 `0` 抢占 / `0` 错误）
- **对比图表**：`pd_dsv4_run/glm51_fixedbs_ukv_base3_hisparse_curve_20261125.png`

![GLM-5.1-FP8 UKV NVLS v3 vs Base3 vs HiSparse bs-ITL/Throughput/Pareto Curve](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/glm51_fixedbs_ukv_base3_hisparse_curve_20261125.png)

---

## 1. 核心结论

1. **小中并发（`bs ≤ 14`）：`UKV` 逼近纯显存驻留 `Base3`，并自 `bs=8` 起全面反超 `HiSparse`**
   - `Base3`（`PP2×TP4, u=0.90`, 无冷页卸载）在 `bs=14`（`D_kv = 93.6%`）处即触及单 D 显存上限，峰值单 D 吞吐为 **`482.2 tok/s`**（`29.04 ms`）；
   - `UKV NVLS v3 (CTA=4, r=0.20)` 在 `bs=12` 仅比 `Base3` 慢 `+2.31 ms`（`29.70` vs `27.39 ms`），并自 **`bs=8`** 起即开始全面领先 `HiSparse`（`bs=8`: `26.46` vs `28.23 ms`；`bs=12`: `29.70` vs `34.63 ms`，快 **`-14.2%`**）。
2. **中高并发（`bs = 16 ~ 36`）：`UKV` 打破 `Base3` 容量上限，大幅碾压 `HiSparse`**
   - `UKV` 与 `HiSparse` 均可将 `72K` 冷 Prompt 并发扩展至 `bs=35–36`（`2.5×` 于 `Base3`），但 78 层模型下 `HiSparse` 的 PCIe Host 拉取压力更重，ITL 随 `bs` 陡峭抬升；而 `UKV` 依托机内 NVLink 4.0 + NVLS 硬件组播优势持续放大：
     - **`bs=16`**：UKV **`478.6 tok/s` / `33.43 ms`** vs HiSparse `382.1 tok/s` / `41.87 ms` → 吞吐 **`+25.3%`**、ITL **`-8.44 ms (-20.2%)`**；
     - **`bs=24`**：UKV **`619.0 tok/s` / `38.77 ms`** vs HiSparse `438.9 tok/s` / `54.69 ms` → 吞吐 **`+41.0%`**、ITL **`-15.92 ms (-29.1%)`**；
     - **`bs=32`（同口径满批）**：UKV **`711.0 tok/s` / `45.01 ms`** vs HiSparse `471.6 tok/s` / `67.85 ms` → 吞吐 **`+50.8%`**、ITL **`-22.84 ms (-33.7%)`**；
     - **峰值吞吐对比**：UKV 峰值 **`711.0 tok/s`（`@ bs=32`）** 领先 `Base3` 峰值（`482.2 tok/s @ bs=14`）**`+47.4%`**，领先 `HiSparse` 同口径 `bs=32`（`471.6 tok/s`）**`+50.8%`**、领先 `HiSparse` 顶墙稳态点 `bs=35*`（`536.8 tok/s`）**`+32.5%`**。
3. **Pareto 前沿主导性**：
   - 在 `ITL ≤ 29 ms` 极低延迟区间，`Base3` 保持无卸载理论下界；一旦越过 `Base3` 容量边界（`ITL > 30 ms` 或 `bs > 14`），`UKV` 全面主导全局 Pareto 最优前沿——在同等 `~45 ms` ITL 下，UKV（`711.0 tok/s @ bs=32`）比 HiSparse（`~398 tok/s @ bs=18`）高出 **`+78%`** 吞吐。

---

## 2. 78 层 GLM-5.1-FP8 单 D（8 卡）固定 `bs` 完整实测数据

> 表中每格格式：`单 D 吞吐 (tok/s) / 平均 ITL (ms) / D_kv%`。

| `bs` (`d_running`) | `Base3` (`PP2×TP4`, `u=0.90`, 无卸载) | `HiSparse` (`TP8`, `u=0.93`, `256G Host`) | `UKV NVLS v3` (`CTA=4`, `r=0.20`, `u=0.90`) | UKV vs Base3 (ITL) | UKV vs HiSparse (吞吐 / ITL) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `57.1` / `17.52` / `6.7%` | `62.7` / `15.95` / `2.7%` | `47.8` / `20.90` / `2.7%` | `+3.38 ms` | `-23.8%` / `+4.95 ms` |
| **2** | `111.6` / `17.92` / `13.5%` | — | — | — | — |
| **4** | `203.0` / `19.70` / `26.9%` | `187.3` / `21.36` / `10.8%` | `172.8` / `23.15` / `10.8%` | `+3.45 ms` | `-7.7%` / `+1.79 ms` |
| **6** | `277.3` / `21.64` / `40.3%` | — | — | — | — |
| **8** | `340.5` / `23.50` / `53.6%` | `283.4` / `28.23` / `21.4%` | **`302.3` / `26.46` / `21.4%`** | `+2.96 ms` | **`+6.7%` / `-1.77 ms`** |
| **10** | `386.9` / `25.85` / `67.0%` | — | — | — | — |
| **12** | `438.2` / `27.39` / `80.3%` | `346.5` / `34.63` / `32.1%` | **`404.0` / `29.70` / `32.0%`** | `+2.31 ms` | **`+16.6%` / `-4.93 ms`** |
| **14** *(Base3 上限)* | **`482.2` / `29.04` / `93.6%`** | — | — | — | — |
| **16** | *(显存顶墙, `bs=14`)* | `382.1` / `41.87` / `42.8%` | **`478.6` / `33.43` / `42.5%`** | — | **`+25.3%` / `-8.44 ms`** |
| **20** | — | `411.7` / `48.58` / `53.4%` | **`548.8` / `36.44` / `53.0%`** | — | **`+33.3%` / `-12.14 ms`** |
| **24** | — | `438.9` / `54.69` / `64.0%` | **`619.0` / `38.77` / `63.5%`** | — | **`+41.0%` / `-15.92 ms`** |
| **28** | — | `454.7` / `61.58` / `74.7%` | **`676.7` / `41.38` / `74.0%`** | — | **`+48.8%` / `-20.20 ms`** |
| **32** | — | `471.6` / `67.85` / `85.3%` | **`711.0` / `45.01` / `84.5%`** | — | **`+50.8%` / `-22.84 ms`** |
| **35 / 36** *(上限)* | — | `536.8` / `65.20` / `93.6%` *(bs=35\*)* | **`700.0` / `51.43` / `94.8%`** *(bs=36)* | — | **`+30.4%` / `-13.77 ms`** |

> *注*：
> 1. `HiSparse bs=35*`（`target_bs=36`, `d_running=35, d_waiting=1`）触发了脚本 20 s 的容量顶墙检测等待，因此该点在采样前比其它 `d_wait=0` 测点多解码约 20 s，使 HiSparse 热页缓存命中率进一步爬升，导致其 ITL（`65.20 ms`）略低于 `bs=32`（`67.85 ms`）；若严格按同等待窗口对齐（仅 5 s 稳定），`bs=35` ITL 位于 ~`74–76 ms`（参考前序对齐实测 `458.4 tok/s / 76.40 ms`）。
> 2. `UKV` 在 `bs=36`（`D_kv=94.8%`）处达到满批容量边界（`target_bs=40` 顶墙在 `d_run=36, d_wait=4`），吞吐最优工作点在 `bs=32`（`711.0 tok/s, 45.01 ms`）。

---

## 3. 与 DeepSeek-V3.2（61L）曲线的横向简评

- **层数效应**：GLM-5.1（78L）比 DeepSeek-V3.2（61L）多 17 层（`+27.9%`），单 token KV 占用更高，因此三者显存容量上限同步缩减约 `~36%`（`Base3: 22 → 14`；`UKV/HiSparse: 56/55 → 36/35`）。
- **UKV 相对 HiSparse 优势在 78L 更显著**：在 DeepSeek-V3.2 上 `UKV` 相对 `HiSparse` 峰值吞吐领先 `+19.7%`（`947.5` vs `791.4 tok/s`），而在层数更深、每步 Host PCIe 冷页拉取流量更大的 GLM-5.1 上，`UKV` 的 NVLink + NVLS 硬件组播优势进一步扩大至 **`+50.8%`**（同口径 `bs=32`：`711.0` vs `471.6 tok/s`，ITL `-33.7%`）。

---

## 4. 原始产物路径与复现命令

### 4.1 原始结果目录
- `UKV NVLS v3 (CTA=4)`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_fixedbs_curve_20261125/glm51_ukv_nvls_v3_cta4/summary.json`
- `Base3 (PP2×TP4)`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_fixedbs_curve_20261125/glm51_base3_pp2/summary.json`
- `HiSparse (TP8, 256G Host)`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_fixedbs_curve_20261125/glm51_hisparse_tp8/summary.json`

### 4.2 复现脚本命令

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
BENCH_C2=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_glm51_curve_c2.py
BENCH_HS=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_glm51_hisparse_curve.py
OUT=/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_fixedbs_curve_20261125

# 1) UKV NVLS v3 (CTA=4, PP 40,38, r=0.20, u_d=0.90)
$PY -u "$BENCH_C2" \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.25.175 --host-b 28.12.25.81 \
  --proxy-port 18420 --tag glm51_ukv_nvls_v3_cta4 --run-root "$OUT" \
  --pp-partition 40,38 --ratio 0.20 --p-util 0.94 --d-util 0.90 \
  --p0p1 --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1 \
  --levels 1,4,8,12,16,20,24,28,32,36,40 --measure-s 20 --no-profile

# 2) Base3 (PP2xTP4, UNIFIED_KV=0, PP 40,38, u=0.90)
$PY -u "$BENCH_C2" \
  --mode base3_pp2 \
  --host-a 28.12.25.88 --host-b 28.12.130.121 \
  --proxy-port 18421 --tag glm51_base3_pp2 --run-root "$OUT" \
  --pp-partition 40,38 \
  --levels 1,2,4,6,8,10,12,14,16 --measure-s 20 --no-profile

# 3) HiSparse (TP8, u=0.93, 256 GiB Host Pool, No-MTP)
$PY -u "$BENCH_HS" \
  --mode hisparse_nomtp \
  --host-a 28.12.129.189 --host-b 28.12.24.101 \
  --proxy-port 18422 --tag glm51_hisparse_tp8 \
  --levels 1,4,8,12,16,20,24,28,32,36,40 --measure-s 20 --no-profile
```
