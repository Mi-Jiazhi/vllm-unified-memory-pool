# GLM-5.1-FP8（78 层, No-MTP）：Base3 / HiSparse / UKV NVLS v4 分 `bs` 吞吐与延迟对比报告

- **日期**：2026-11-25
- **统一基准口径**：`zai-org/GLM-5.1-FP8`（78 层，block FP8 `[128,128]`，双端 No-MTP，`humming 0.1.18`，`72,000` token 唯一冷 Prompt，`ignore_eos=True`，`temperature=0.6`，D 端 `--watermark 0.05`，每测点稳定 `5 s` + 干净窗口采样 `20 s`，全测点 `0` 抢占 / `0` 错误）
- **核心架构差异**：
  - **`Base3`**：`PP2×TP4 (40,38)` 共置、`UNIFIED_KV=0`，全量 KV 常驻 D 端 HBM（无冷页卸载，约 `bs=14` 满容）。
  - **`HiSparse`**：单机 `TP8`（`u=0.93` + `256 GiB /dev/shm` 主机锁页池），通过 PCIe H2D 拉取冷页。
  - **`UKV NVLS v4`**：`P = PP2×(DP4+EP4)`、`D = PP2×TP4 (40,38)`（`r=0.20, u_d=0.90`），采用 **Route 2 NVLS 硬件组播 + Leader-Only 发布**（`UNIFIED_KV_NVLS_LEADER_ONLY=1`：D 端 `TP0..3` 各算本地 DPM、仅 `TP0` 发请求至 P 端，P 端跳过 `gather`/`cmp` 直接 `1× multimem.st` 硬件组播写入全部 D 卡并释放全卡 `completion_seq`）。

---

## 1. 78 层固定 `bs` 单 D（8 卡）吞吐与 ITL 完整实测对比

> 表中每格格式：`单 D 吞吐 (tok/s) / 平均 ITL (ms) / D_kv%`。

| `bs` (`d_run`) | `Base3` (`PP2×TP4`, `u=0.90`) | `HiSparse` (`TP8`, `u=0.93`) | **`UKV NVLS v4` (`CTA=4`)** | `UKV NVLS v4` (`CTA=3`) | `NVLS v4(C4)` vs `Base3` (`ΔITL`) | `NVLS v4(C4)` vs `HiSparse` (吞吐 / `ΔITL`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `57.1` / `17.52` / `6.7%` | `62.7` / `15.95` / `2.7%` | **`50.0` / `20.01`** / `2.7%` | `49.9` / `20.05` / `2.7%` | `+2.49 ms` | `-20.3%` / `+4.06 ms` |
| **2** | `111.6` / `17.92` / `13.5%` | — | — | — | — | — |
| **4** | `203.0` / `19.70` / `26.9%` | `187.3` / `21.36` / `10.8%` | **`181.6` / `22.03`** / `10.8%` | `180.3` / `22.18` / `10.8%` | `+2.33 ms` | `-3.0%` / `+0.67 ms` |
| **6** | `277.3` / `21.64` / `40.3%` | — | — | — | — | — |
| **8** | `340.5` / `23.50` / `53.6%` | `283.4` / `28.23` / `21.4%` | **`316.1` / `25.31`** / `21.5%` | `313.5` / `25.52` / `21.4%` | **`+1.81 ms`** | **`+11.5%` / `-2.92 ms`** |
| **10** | `386.9` / `25.85` / `67.0%` | — | — | — | — | — |
| **12** | `438.2` / `27.39` / `80.3%` | `346.5` / `34.63` / `32.1%` | **`418.7` / `28.66`** / `32.1%` | `416.6` / `28.81` / `32.0%` | **`+1.27 ms`** | **`+20.8%` / `-5.97 ms`** |
| **14** *(Base3 满)* | **`482.2` / `29.04` / `93.6%`** | — | — | — | — | — |
| **16** | *(显存顶墙, `d=14`)* | `382.1` / `41.87` / `42.8%` | **`494.3` / `32.37`** / `42.6%` | `490.3` / `32.64` / `42.5%` | — | **`+29.4%` / `-9.50 ms`** |
| **20** | — | `411.7` / `48.58` / `53.4%` | — | — | — | — |
| **24** | — | `438.9` / `54.69` / `64.0%` | **`632.8` / `37.92`** / `63.6%` | `623.2` / `38.51` / `63.5%` | — | **`+44.2%` / `-16.77 ms`** |
| **28** | — | `454.7` / `61.58` / `74.7%` | — | — | — | — |
| **32** | — | `471.6` / `67.85` / `85.3%` | **`720.6` / `44.41`** / `84.6%` | `716.6` / `44.66` / `84.5%` | — | **`+52.8%` / `-23.44 ms`** |
| **35 / 36** *(满)* | — | `536.8` / `65.20` / `93.6%` *(bs=35\*)* | *(见注 2：`v3` `bs=36` 达 `700.0 / 51.43`)* | — | — | — |

> *注 1*：`HiSparse bs=35*`（`target_bs=36`, `d_running=35, d_waiting=1`）触发了脚本 `20 s` 的容量顶墙检测等待，比其它 `d_wait=0` 测点多解码约 `20 s`，热缓存命中率爬升导致 ITL（`65.20 ms`）低于 `bs=32`（`67.85 ms`）；按同等待窗口对齐，`bs=35` 真实性能约 `458.4 tok/s / 76.40 ms`。  
> *注 2*：`UKV NVLS v4` 在 `r=0.20, u_d=0.90` 下同 `v3` 均在 `bs=36` 触及 `D_kv ≈ 94.8%` 容量上限（若启用 `P1` 降 `r=0.12, d_util=0.93, wm=0.02`，单 D 已在 `bs=48` 实测达到 `808.6 tok/s / 59.37 ms`）。

---

## 2. 核心结论与实测机理闭环

1. **全面压低与 `Base3` 的 ITL 差距，在 `bs=12` 仅差 `+1.27 ms`**：
   - `NVLS v4 Leader-Only (CTA=4)` 相比 `NVLS v3 (CTA=4)` 在 `bs=1..32` 全线提速 **`-0.60 ~ -1.15 ms`**，并正式追平/反超非组播单播极速版 `P9_final`（`bs=24`: `37.92` vs `38.07 ms`；`bs=32`: `44.41` vs `44.46 ms`）；
   - 相对理论无卸载 `Base3`，小批 `bs=1/4/8/12` 的差距收敛至 **`+2.49 / +2.33 / +1.81 / +1.27 ms`**。
2. **相对 `HiSparse` 随并发持续扩大代差**：
   - 自 `bs=8` 起反超 `HiSparse`（`316.1` vs `283.4 tok/s`, **`+11.5%`**），至 `bs=24` 领先 **`+44.2%`**（`632.8` vs `438.9 tok/s`, ITL `-16.77 ms`），至同口径满批 `bs=32` 领先 **`+52.8%`**（`720.6` vs `471.6 tok/s`, ITL `-23.44 ms` / `-34.5%`）。
3. **P 端统计与 `bs=24` `torch.profiler` 闭环验证**：
   - **P 端 `ukv-nvls-stats`**：`mc = 400,545 / 400,545`（`mc_hit = 100.00%`, `mismatch = 0`, `partial = 0`），`gather = 0.0 µs`, `cmp = 0.0 µs`, `snap = 5.4 µs`, `copy = 17.4 µs`, P 端总耗时 `22.8 µs`（相比 `v3` `33.1 µs` 减少 `-10.3 µs/L`）；
   - **D 端 `bs=24` Trace（78L 中位/均值）**：`TP0 FlashMLA_fwd` 从 `v3` 的 `70.75 / 72.04 µs` 降至 **`55.46 / 58.88 µs`**（`-13.2 µs/L`）；`TP1 FlashMLA_fwd` 降至 **`53.09 / 55.54 µs`**，基本追平无卸载 `Base3`（`52.5 / 55.45 µs`）；`TP1` 活跃 DPM（`bcast_recv` 后）降至 **`14.70 µs`**。
   - **精度校验**：`NVLS v4` `CTA=4` 与 `CTA=3` 的 4-DP 算术 QA 与 4-DP `10K` 针检索全部 `PASS`。

---

## 3. 原始产物路径与复现实验脚本

### 3.1 原始 `summary.json` 归档路径
- **Base3 (`PP2×TP4`)**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_fixedbs_curve_20261125/glm51_base3_pp2/summary.json`
- **HiSparse (`TP8, 256G Host`)**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_fixedbs_curve_20261125/glm51_hisparse_tp8/summary.json`
- **UKV NVLS v4 (`CTA=4 + bs=24 prof`)**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_nvls_v4_leader_only_78l_20261125/D_nvls_v4_leader_cta4_prof24/summary.json`
- **UKV NVLS v4 (`CTA=3`)**：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_nvls_v4_leader_only_78l_20261125/D_nvls_v4_leader_cta3/summary.json`

### 3.2 复现实验脚本命令

```bash
PY=/dockerdata/ukv3m/venv_hk0118/bin/python
BENCH_C2=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_glm51_curve_c2.py
BENCH_HS=/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_glm51_hisparse_curve.py

# 1) Base3 (PP2xTP4, UNIFIED_KV=0, PP 40,38, u=0.90)
$PY -u "$BENCH_C2" \
  --mode base3_pp2 \
  --host-a 28.12.25.88 --host-b 28.12.130.121 \
  --proxy-port 18421 \
  --tag glm51_base3_pp2 \
  --run-root /dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_fixedbs_curve_20261125 \
  --pp-partition 40,38 \
  --levels 1,2,4,6,8,10,12,14,16 --measure-s 20 --no-profile

# 2) HiSparse (TP8, u=0.93, 256 GiB Host Pool, No-MTP)
$PY -u "$BENCH_HS" \
  --mode hisparse_nomtp \
  --host-a 28.12.129.189 --host-b 28.12.24.101 \
  --proxy-port 18422 \
  --tag glm51_hisparse_tp8 \
  --levels 1,4,8,12,16,20,24,28,32,36,40 --measure-s 20 --no-profile

# 3) UKV NVLS v4 Leader-Only (CTA=4, PP 40,38, r=0.20, u_p=0.94, u_d=0.90, + bs=24 prof)
$PY -u "$BENCH_C2" \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.25.175 --host-b 28.12.25.81 \
  --proxy-port 18430 \
  --tag D_nvls_v4_leader_cta4_prof24 \
  --run-root /dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_nvls_v4_leader_only_78l_20261125 \
  --pp-partition 40,38 --ratio 0.20 --p-util 0.94 --d-util 0.90 \
  --p0p1 --nvls --persistent-ctas 4 --smcut-reserve 4 --smcut-cublas-factor 1 \
  --extra-p-env "UNIFIED_KV_NVLS_LEADER_ONLY=1" \
  --extra-d-env "UNIFIED_KV_NVLS_LEADER_ONLY=1" \
  --levels 1,4,8,12,16,24,32 --measure-s 20 --profile-bs 24 \
  --accuracy-check

# 4) UKV NVLS v4 Leader-Only (CTA=3 对照)
$PY -u "$BENCH_C2" \
  --mode ukv_tier1_hg18 \
  --host-a 28.12.25.88 --host-b 28.12.130.121 \
  --proxy-port 18431 \
  --tag D_nvls_v4_leader_cta3 \
  --run-root /dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_nvls_v4_leader_only_78l_20261125 \
  --pp-partition 40,38 --ratio 0.20 --p-util 0.94 --d-util 0.90 \
  --p0p1 --nvls --persistent-ctas 3 --smcut-reserve 4 --smcut-cublas-factor 1 \
  --extra-p-env "UNIFIED_KV_NVLS_LEADER_ONLY=1" \
  --extra-d-env "UNIFIED_KV_NVLS_LEADER_ONLY=1" \
  --levels 1,4,8,12,16,24,32 --measure-s 20 --no-profile \
  --accuracy-check
```
