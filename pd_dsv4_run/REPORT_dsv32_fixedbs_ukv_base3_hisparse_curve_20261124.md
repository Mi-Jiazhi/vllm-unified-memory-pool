# DeepSeek-V3.2（61 层, No-MTP）：UKV (`NVLS v3 CTA=4`) / Base3 / HiSparse 固定 `bs`–ITL 与吞吐曲线报告

- **测试日期**：2026-11-24
- **统一基准口径**：`deepseek-ai/DeepSeek-V3.2`（61 层, block FP8 `[128,128]`, 双端 No-MTP, `humming 0.1.18`, `72,000` token 唯一冷 Prompt, `ignore_eos=True`, `temperature=0.6`, D 端 `--watermark 0.05`, 每测点稳定 `5 s` + 干净窗口采样 `20 s`, 全部测点 `0` 抢占 / `0` 错误）
- **对比图表**：`pd_dsv4_run/dsv32_fixedbs_ukv_base3_hisparse_curve_20261124.png`

![DeepSeek-V3.2 UKV NVLS v3 vs Base3 vs HiSparse bs-ITL/Throughput/Pareto Curve](/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/dsv32_fixedbs_ukv_base3_hisparse_curve_20261124.png)

---

## 1. 核心结论

1. **中小并发（`bs ≤ 20`）：UKV 单步 ITL 几乎追平纯显存驻留的 `Base3`，并全面反超 `HiSparse`**
   - 在 `bs=16` 和 `bs=20` 上，UKV (`NVLS v3 CTA=4, r=0.20`) 的平均 ITL 分别为 **`29.08 ms`** 与 **`31.81 ms`**，相比完全无冷页拉取的 `Base3`（`28.14 ms` / `31.58 ms`）差距已收窄至仅 **`+0.94 ms`** 与 **`+0.23 ms`**；
   - 而在 `bs=12` 起，UKV 已全面反超 `HiSparse`（`bs=12`: `25.40` vs `26.65 ms`；`bs=20`: `31.81` vs `35.80 ms`，快 **`-11.1%`**）。
2. **中大并发（`bs = 24 ~ 56`）：UKV 突破 `Base3` 显存天花板，相对 `HiSparse` 优势持续扩大**
   - `Base3` 受限于单 D 全量 KV 显存（`1.72M tok`），在 **`bs=22`**（`D_kv=94.1%`）处即触发显存上限，峰值吞吐止步于 **`652.1 tok/s`**；
   - `UKV` 与 `HiSparse` 均可将 `72K` 冷 Prompt 并发扩展至 **`bs=55–56`**（`2.5×` 于 `Base3`），但在大并发区间两者性能急剧拉开：
     - **`bs=32`**：UKV **`779.0 tok/s` / `41.08 ms`** vs HiSparse `665.1 tok/s` / `48.11 ms` → 吞吐 **`+17.1%`**、ITL **`-7.03 ms (-14.6%)`**；
     - **`bs=48`**：UKV **`896.1 tok/s` / `53.57 ms`** vs HiSparse `748.3 tok/s` / `64.15 ms` → 吞吐 **`+19.8%`**、ITL **`-10.58 ms (-16.5%)`**；
     - **满载峰值（`bs=56` vs `bs=55`）**：UKV **`947.5 tok/s` / `59.10 ms`** vs HiSparse `791.4 tok/s` / `69.50 ms` → 峰值单 D 吞吐领先 HiSparse **`+19.7%`**、领先 Base3 **`+45.3%`**，同时 ITL 比 HiSparse 快 **`-10.40 ms (-15.0%)`**！
3. **Pareto 前沿主导性**：
   - 在 `ITL ≤ 32 ms` 的低延迟区，UKV 紧贴 `Base3` 无卸载理论前沿；在 `ITL > 33 ms` 的高吞吐区，UKV 独占全局 Pareto 最优前沿——在同等 `~59 ms` ITL 约束下，UKV（`947.5 tok/s @ bs=56`）比 HiSparse（`~725 tok/s @ bs=43`）高出 **`+30%+`** 吞吐。

---

## 2. 61 层 DeepSeek-V3.2 单 D（8 卡）固定 `bs` 完整实测数据

> 表中每格格式：`单 D 吞吐 (tok/s) / 平均 ITL (ms) / D_kv%`。

| `bs` (`d_running`) | `Base3` (`PP2×TP4`, `u=0.90`, 无卸载) | `HiSparse` (`TP8`, `u=0.93`, `256G Host`) | `UKV NVLS v3` (`CTA=4`, `r=0.20`, `u=0.90`) | UKV vs Base3 (ITL) | UKV vs HiSparse (吞吐 / ITL) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `68.9` / `14.52` / `4.3%` | `77.3` / `12.94` / `1.7%` | `59.7` / `16.76` / `1.8%` | `+2.24 ms` | `-22.8%` / `+3.82 ms` |
| **2** | `135.4` / `14.77` / `8.6%` | — | — | — | — |
| **4** | `241.9` / `16.53` / `17.1%` | `238.8` / `16.75` / `6.9%` | `213.4` / `18.74` / `7.0%` | `+2.21 ms` | `-10.6%` / `+1.99 ms` |
| **8** | `391.9` / `20.41` / `34.0%` | `362.5` / `22.07` / `13.8%` | `359.3` / `22.27` / `13.9%` | `+1.86 ms` | `-0.9%` / `+0.20 ms` |
| **12** | `496.7` / `24.16` / `50.9%` | `450.3` / `26.65` / `20.7%` | **`472.4` / `25.40` / `20.8%`** | `+1.24 ms` | **`+4.9%` / `-1.25 ms`** |
| **16** | `568.6` / `28.14` / `67.7%` | `510.8` / `31.32` / `27.5%` | **`550.2` / `29.08` / `27.6%`** | **`+0.94 ms`** | **`+7.7%` / `-2.24 ms`** |
| **20** | `633.3` / `31.58` / `84.5%` | `558.6` / `35.80` / `34.4%` | **`628.8` / `31.81` / `34.5%`** | **`+0.23 ms`** | **`+12.6%` / `-3.99 ms`** |
| **22** *(Base3 上限)* | **`652.1` / `33.74` / `94.1%`** | — | — | — | — |
| **24** | *(显存顶墙)* | `600.8` / `39.95` / `41.2%` | **`692.8` / `34.64` / `41.2%`** | — | **`+15.3%` / `-5.31 ms`** |
| **28** | — | `637.9` / `43.89` / `48.0%` | **`746.0` / `37.53` / `48.0%`** | — | **`+16.9%` / `-6.36 ms`** |
| **32** | — | `665.1` / `48.11` / `54.9%` | **`779.0` / `41.08` / `54.8%`** | — | **`+17.1%` / `-7.03 ms`** |
| **40** | — | `709.5` / `56.38` / `68.5%` | **`807.7` / `49.53` / `68.2%`** | — | **`+13.8%` / `-6.85 ms`** |
| **48** | — | `748.3` / `64.15` / `82.2%` | **`896.1` / `53.57` / `81.8%`** | — | **`+19.8%` / `-10.58 ms`** |
| **55 / 56** *(上限)* | — | `791.4` / `69.50` / `94.5%` *(bs=55)* | **`947.5` / `59.10` / `95.3%`** *(bs=56)* | — | **`+19.7%` / `-10.40 ms`** |

> 注：在 `bs=1~4` 极小批量区间，HiSparse 采用 `PP1×TP8` 单阶段无 PP 通信与流水气泡，因此最低延迟为 `12.94 ms`（`Base3` `PP2×TP4` 为 `14.52 ms`，UKV 多出 ~`2.2 ms` 远端探测/组播固定开销）。随着 `bs ≥ 12`，PCIe Host 拉取带宽迅速成为 HiSparse 的主要瓶颈，而 UKV 依托机内 NVLink 4.0 + NVLS 硬件组播（4 路 TP 折叠为 `1×`），单步延迟增幅远低于 HiSparse，从而在中高并发区间实现全面反超。

---

## 3. 原始产物路径与复现命令

### 3.1 原始结果目录
- `UKV NVLS v3 (CTA=4)`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_fixedbs_curve_20261124/dsv32_ukv_nvls_v3_cta4/summary.json`
- `Base3 (PP2×TP4)`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_fixedbs_curve_20261124/dsv32_base3_pp2/summary.json`
- `HiSparse (TP8, 256G Host)`：`/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_fixedbs_curve_20261124/dsv32_hisparse_tp8/summary.json`

### 3.2 复现脚本命令

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
BENCH_C2=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_dsv32_1p1d.py
BENCH_HS=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_dsv32_hisparse.py
OUT=/dockerdata/ukv3m/agentx_repro/runs4p4d/dsv32_fixedbs_curve_20261124

# 1) UKV NVLS v3 (CTA=4, PP 31,30, r=0.20, u_d=0.90)
$PY -u "$BENCH_C2" \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.25.175 --host-b 28.12.25.81 \
  --proxy-port 18410 --tag dsv32_ukv_nvls_v3_cta4 --run-root "$OUT" \
  --pp-partition 31,30 --ratio 0.20 --p-util 0.94 --d-util 0.90 \
  --p0p1 --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1 \
  --levels 1,4,8,12,16,20,24,28,32,40,48,56 --measure-s 20 --no-profile

# 2) Base3 (PP2xTP4, UNIFIED_KV=0, PP 31,30, u=0.90)
$PY -u "$BENCH_C2" \
  --mode base3_pp2 \
  --host-a 28.12.25.88 --host-b 28.12.130.121 \
  --proxy-port 18411 --tag dsv32_base3_pp2 --run-root "$OUT" \
  --pp-partition 31,30 \
  --levels 1,2,4,8,12,16,20,24 --measure-s 20 --no-profile

# 3) HiSparse (TP8, u=0.93, 256 GiB Host Pool, No-MTP)
$PY -u "$BENCH_HS" \
  --mode hisparse_nomtp \
  --host-a 28.12.129.189 --host-b 28.12.24.101 \
  --proxy-port 18412 --tag dsv32_hisparse_tp8 \
  --levels 1,4,8,12,16,20,24,28,32,40,48,56,64 --measure-s 20 --no-profile
```
