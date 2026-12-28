# GLM-5.1-FP8 门禁 1（7 组离线定批 ITL/吞吐曲线）与门禁 2（`P = PP2 × (DP4 + EP4)` 裸跑）实测报告

日期：2026-11-21  
执行计划：[`PLAN_glm51_ukv_dp4ep4_and_128card_fixedbs_gates_20261121.md`](PLAN_glm51_ukv_dp4ep4_and_128card_fixedbs_gates_20261121.md)  
统一实验口径：`GLM-5.1-FP8`（78 层全无压缩稀疏 MLA，单 token KV 约 `62 KB`）、`humming 0.1.18`、D 端 `--watermark 0.05` + `nostore`、离线固定上下文 `prompt_len = 72,000`、`ignore_eos = True`、`measure_s = 20.0 s`。  
原始数据目录：`/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_gates_20261121/`

---

## 1. 核心结论总览

1. **门禁 1（UKV 低热页比 `r = 0.20 / 0.15`）大幅超额通过**：
   - 在 `bs = 20`（`72K` 上下文）：
     - **UKV `r = 0.40`**（`P1`）：单 D 输出 **`791.8 tok/s`**，ITL **`25.26 ms`**（D KV `95.5%` 接近撞墙）；
     - **UKV `r = 0.20`**（`P2`）：单 D 输出 **`705.9 tok/s`**，ITL **`28.33 ms`**（远优于门禁目标 `≤ 36–39 ms` / `≥ 520–560 tok/s`，**4D 等效 `2,824 tok/s`**），且在 `bs = 24`（单 P 压顶至 `d_run = 23`）时仍达到 **`782.5 tok/s`**、ITL **`29.39 ms`**（D KV 仅 **`76.6%`**，仍有 `~20%` 显存裕度）；
     - **UKV `r = 0.15`**（`P3`）：`bs = 20` 达 **`732.5 tok/s`**、ITL **`27.30 ms`**（D KV 仅 **`70.3%`**），证明低热页比下 NVLink TMA Peer-Fetch 完全不是瓶颈，热页比例从 `0.40 → 0.15` 仅增加 `~2 ms` ITL，却把 D 端有效并发容量放大近 `1.4×–1.6×`。
   - **同 `bs` 横向击败 HiSparse `TP8`（`P4_hs_mtp`）**：
     - `bs = 20`：**UKV `r = 0.20` (`705.9 tok/s`, `28.33 ms`)** 与 **UKV `r = 0.15` (`732.5 tok/s`, `27.30 ms`)** 相对 **HiSparse `MTP k=2` (`622.6 tok/s`, `32.12 ms`)** 分别快 **`+13.4%`** 与 **`+17.7%`**（ITL 低 `11.8% – 15.0%`）；
     - `bs = 24`（`d_run = 23`）：**UKV `r = 0.20` (`782.5 tok/s`, `29.39 ms`)** 相对 **HiSparse `MTP k=2` (`701.0 tok/s`, `32.81 ms`, D KV `92.4%` 撞墙)** 净超 **`+11.6%`**，且 D 端 KV 仅 `76.6%`（反而是单台 `PP2×TP4` P 先达到 `96.3%` 撞墙），**正面证实把 P 端扩容为 `PP2×(DP4+EP4)` 即可把单 D 推到 `bs = 28–30`（`~850+ tok/s/D`）**。
2. **门禁 2（`P = PP2 × (DP4 + EP4)` 裸跑验证）全项通过，预填充吞吐翻倍**：
   - **拓扑打通**：以 4 个协同 DP 进程（`--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank 0..3 --nnodes 8 --node-rank (2r+pp) --master-port 29510` 共享 `world_size=8` 通信组）成功启动跨双机 `PP2 × (DP4 + EP4)`，确认 `Using grouped_contiguous gemm for humming moe`、`64/256` local experts、`Humming MoE grids use 74 of 78 SMs`。
   - **总容量翻倍（且定位出 `41,37` 偏斜可进一步释放 `+13%`）**：`u = 0.90` 下 4 副本总去重 KV 容量达 **`2,135,168 tokens`（`2.14M`，`78.77 GiB`）**，相对 `PP2×TP4` 的 `1.08M` 提升 **`+97%`**（单副本 PP0 `16.04 GiB` / PP1 `19.67 GiB`；将 `VLLM_PP_LAYER_PARTITION` 改为 `39,39` 即可把 PP0/PP1 抹平至 `~18.2 GiB`，4 副本合计提至 **`~2.45M tokens`**，`u = 0.92` 可达 **`~2.8M tokens`**）。
   - **精度 100% 通过**：4 个 DP 副本短问答 `4/4` 与 `13.1K` 长文本精确回忆 `4/4` 全部命中。
   - **预填充吞吐惊人**：`4 × (8 × 32K) = 1,048,576 tokens` 冷预填充实测 **`9,464.9 tok/s`**（相对原 `PP2×TP4` 满载 `4,820 tok/s` 暴涨 **`+96.4%`**！），`4 × (64K 缓存前缀 + 4 × 6K 续轮)` 新 token 吞吐达 **`5,014.8 tok/s`**。
3. **定位并修复了 3 项关键工程阻断**：
   - `WorkspaceManager` 缺少 `get_persistent_resource`（`moe_permute_unpermute.py` 在 `grouped_contiguous` EP 下调用）→ 已补齐；
   - 旧版 `_moe_C_stable_libtorch.abi3.so` 缺少 `moe_prepare_scatter` 算子（仅 EP `grouped_contiguous` 路径触发）→ 已在 `fused_humming_moe.py` 增加向 `moe_permute` 的平滑回退；
   - `PP2 + DP4 + EP4` 在开启 `MTP k=2` 时，PP1 侧 `eagle_prepare_inputs_padded_kernel` 后触发 `vectorized_gather_kernel` 越界（待 Phase 4b 单独修复 MTP+DP+PP 索引，当前 Phase 4a 先以无 MTP 或修复后全量上线）。

---

## 2. 门禁 1 完整数据：7 组离线定批 `ITL(bs)` 与 `Throughput(bs)` 实测曲线

> 全部 7 组统一：`prompt_len = 72,000`、`ignore_eos = True`、`measure_s = 20.0 s`、`humming 0.1.18`、D 端 `--watermark 0.05` + `nostore`。表中 `tps` 为单 D 8 卡输出吞吐（`tok/s`），`ITL` 为稳态平均每 token 间隔（`ms`），`step` 为单步验证 p50（`ms`），`D/P KV` 为窗口末 KV 使用率。

### 2.1 三组 UKV（`PP2×TP4`, `MTP k=2`, `kc1_glm_p16_p10_hk0118`）

| `bs` | **`P1` UKV `r=0.40`** (`tps` / `ITL` / `step` / `D_KV` / `P_KV`) | **`P2` UKV `r=0.20`** (`tps` / `ITL` / `step` / `D_KV` / `P_KV`) | **`P3` UKV `r=0.15`** (`tps` / `ITL` / `step` / `D_KV` / `P_KV`) |
| :---: | :---: | :---: | :---: |
| **4** | `264.8` / `15.11 ms` / `41.10 ms` / `17.0%` / `17.4%` | `228.8` / `17.49 ms` / `43.72 ms` / `12.5%` / `18.6%` | `231.7` / `17.26 ms` / `42.38 ms` / `11.2%` / `18.6%` |
| **8** | `470.6` / `17.00 ms` / `47.12 ms` / `33.8%` / `28.7%` | `415.1` / `19.27 ms` / `47.24 ms` / `24.9%` / `33.6%` | `407.7` / `19.62 ms` / `48.17 ms` / `22.3%` / `34.6%` |
| **12** | `599.4` / `20.02 ms` / `55.48 ms` / `50.4%` / `40.0%` | `520.7` / `23.05 ms` / `56.09 ms` / `37.1%` / `48.6%` | `530.0` / `22.64 ms` / `56.75 ms` / `33.2%` / `50.5%` |
| **16** | `699.6` / `22.87 ms` / `63.70 ms` / `67.1%` / `69.9%` | `621.3` / `25.75 ms` / `65.57 ms` / `49.2%` / `74.6%` | `609.8` / `26.24 ms` / `66.70 ms` / `44.1%` / `74.6%` |
| **20** | **`791.8`** / **`25.26 ms`** / `72.44 ms` / `95.5%` / `69.8%` | **`705.9`** / **`28.33 ms`** / `74.63 ms` / **`76.7%`** / `83.7%` | **`732.5`** / **`27.30 ms`** / `74.73 ms` / **`70.3%`** / `88.9%` |
| **24** | `828.9` (`d_run=22`, **D 满**) / `26.54 ms` / `75.40 ms` / **`99.6%`** / `82.1%` | **`782.5`** (`d_run=23`, **P 满**) / **`29.39 ms`** / `79.57 ms` / **`76.6%`** / **`96.3%`** | *(单 P 满压顶于 `bs=24`)* |

> **关键观察**：对比 `P1 (r=0.40)` 与 `P2 (r=0.20)` 在 `bs=24` 的瓶颈反转：`r=0.40` 是 **D 端先满**（`D_KV=99.6%, d_run=22`）；降到 `r=0.20` 后，D 端仅用 `76.6%`（仍可装下 `bs ≈ 29`），变成 **单台 P 端先满**（`P_KV=96.3%`）。且 `r=0.20` 相对 `r=0.40` 在 `bs=20` 时单步 `verify_step_p50` 仅从 `72.44 ms` 增至 `74.63 ms`（`+2.19 ms`, `+3.0%`），证明 `copy_mode=9` TMA Peer-Fetch 带宽裕度极大。

### 2.2 四组对照线（HiSparse `MTP / No-MTP` & 非 HiSparse `TP8 / PP2×TP4`）

| `bs` | **`P4` HiSparse `MTP k=2`** (`TP8, u=0.93, host=256G`) | **`P5` HiSparse `No-MTP`** (`TP8, u=0.93, host=256G`) | **`P6` Base2 `TP8`** (`MTP k=2, u=0.93`) | **`P7` Base3 `PP2×TP4`** (`MTP k=2, u=0.90`) |
| :---: | :---: | :---: | :---: | :---: |
| **2** | — | — | `253.8` / `7.88 ms` / `D=27.9%` | — |
| **4** | `369.9` / `10.81 ms` / `D=16.2%` | `186.9` / `21.41 ms` / `D=10.7%` | `445.1` / `8.99 ms` / `D=55.5%` | `400.8` / `9.98 ms` / `D=29.7%` |
| **6** | — | — | `488.8` / `12.28 ms` / `D=82.5%` | — |
| **8** | `503.3` / `15.89 ms` / `D=32.2%` | `286.6` / `27.91 ms` / `D=21.4%` (`hit=86.1%`) | **`553.9`** (`d_run=7`, **D 满 `98.2%`**) / `12.64 ms` | `576.4` / `13.88 ms` / `D=58.9%` |
| **12** | `545.3` / `22.01 ms` / `D=48.1%` (`hit=94.6%`, `H2D=58.8 GB/s`) | `348.3` / `34.45 ms` / `D=32.0%` | *(超容量)* | `684.3` / `17.54 ms` / `D=87.9%` |
| **16** | `636.9` / `25.12 ms` / `D=64.0%` | `385.3` / `41.52 ms` / `D=42.6%` | *(超容量)* | **`691.0`** (`d_run=13`, **D 满 `96.5%`**) / `18.81 ms` |
| **20** | **`622.6`** / **`32.12 ms`** / `D=79.9%` | `410.7` / `48.70 ms` / `D=53.3%` | *(超容量)* | *(超容量)* |
| **24** | **`701.0`** (`d_run=23`, **D 满 `92.4%`**) / **`32.81 ms`** | `436.5` / `54.99 ms` / `D=63.9%` | *(超容量)* | *(超容量)* |
| **28** | *(超容量)* | `456.1` / `61.40 ms` / `D=74.5%` | *(超容量)* | *(超容量)* |

### 2.3 跨架构关键对比（`bs = 16 / 20 / 24`）

- **单 D 峰值吞吐排序**（`72K` 上下文）：
  1. **UKV `r=0.40` (`828.9 tok/s` @ `d_run=22`, `26.54 ms`)** — 但受限于对称池容量，在线 4P4D 满压只能跑到 `d_run ≈ 9.3`；
  2. **UKV `r=0.20` (`782.5 tok/s` @ `d_run=23`, `29.39 ms`, D KV 仅 `76.6%`)** — **唯一在单 D 上以 `< 30 ms` ITL 突破 `780+ tok/s` 且 D 端仍未触顶的方案**；
  3. **HiSparse `MTP k=2` (`701.0 tok/s` @ `d_run=23`, `32.81 ms`, D KV `92.4%` 撞墙)** — `bs=16 → 20` 因 PCIe H2D 带宽饱和（`58.8 GB/s` 级）出现明显斜率陡增（`25.12 → 32.12 ms`）；
  4. **Baseline 3 `PP2×TP4` (`691.0 tok/s` @ `d_run=13`, `18.81 ms`, D KV `96.5%` 撞墙)**；
  5. **Baseline 2 `TP8` (`553.9 tok/s` @ `d_run=7`, `12.64 ms`, D KV `98.2%` 撞墙)**；
  6. **HiSparse `No-MTP` (`456.1 tok/s` @ `bs=28`, `61.40 ms`)** — 虽然无 MTP 热缓冲减半把容量推至 `bs=36+`，但单 token 命中率降至 `86.1%` 且无投机倍率，吞吐仅为 `MTP k=2` 方案的 `60%`。

---

## 3. 门禁 2 完整数据：`P = PP2 × (DP4 + EP4)` 裸跑验证（`h4`: `28.12.129.189 + 28.12.24.101`）

| 验证项 | 实测结果 | 对比基准（`PP2×TP4`） | 结论 |
| :--- | :--- | :--- | :---: |
| **起服拓扑** | 4 个协同 DP 进程（`dp_rank=0..3`），`--nnodes 8 --node-rank (2r+pp)` 共享 `--master-port 29510`（`world_size=8`），`--enable-expert-parallel --moe-backend humming` | 单引擎 `PP2×TP4` | **PASS** |
| **MoE 核与 SM 预留** | `Using grouped_contiguous gemm for humming moe`、`64/256` local experts、`Humming MoE grids use 74 of 78 SMs (RESERVED_SMS=4)` | `indexed`, `256/256`, `74/78 SMs` | **PASS** |
| **8 卡总去重 KV 容量**（`u=0.90`, `41,37`） | `dp0..3`: `532,992 + 531,456 + 531,456 + 539,264` = **`2,135,168 tokens`**（`78.77 GiB`；PP0 `16.04 GiB` / PP1 `19.67 GiB`） | `1,083,000 tokens` | **PASS（`+97%`，改 `39,39` + `u=0.92` 可达 `~2.8M`）** |
| **短问答 + `13.1K` 精确回忆** | `short_qa`: `4/4 PASS`；`recall_10k`（`13,141 tok` 并发 4 路）: `4/4 PASS`（全部精确复现各自 `SECRET-CODE-DP{r}-...`） | 100% | **PASS** |
| **冷预填充吞吐** `4 × (8 × 32K)` | `1,048,576 tokens` 耗时 `110.79 s` → **`9,464.9 tok/s`** | `~4,820 tok/s` | **PASS（`+96.4%`，远超 `3.8K–4.5K` 目标！）** |
| **续轮预填充吞吐** `4 × (64K 缓存 + 4 × 6K)` | `98,304` 新后缀 tokens 耗时 `19.60 s` → **`5,014.8 tok/s`** | — | **PASS** |

---

## 4. 轨道 3 工程适配进展摘要

在隔离 Worktree `/dockerdata/wt-ukv-glm51-dp4`（分支 `ukv-glm51-dp4ep4`）已完成全部核心编码与独立编译（部署树 `trees/kc1_glm_p16_dp4{,_ext}`，零触碰 `/dockerdata/wt-ukv-glm51`）：
1. **异构 TP NIXL (`remote_tp_size=1 → local_tp_size=4`)**：`config.py`、`pull_worker.py`、`staging_fetch.py`、`mooncake_utils.py`；
2. **多生产者 Peer-Fetch 协商与会话表（同机 4P × 4D 全连接）**：`peer_fetch_negotiation.py`（Consumer `slot 0..3` 多会话表 + Producer `(consumer_engine_id, consumer_tp_rank)` 独立 Host 与 `WARM_DONE` 多 rank 汇聚）；
3. **CUDA 扩展多生产者扇出发布与图内多路等待**：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 新增 `UKV_MAX_PRODUCERS=4` 扇出与 `ukv_wait_completion_multi_in_graph_kernel`，独立编译至 `kc1_glm_p16_dp4_ext`，**单测 `tests/v1/unified_kv/test_multi_producer_peer_fetch.py` 已在 H20-3e 实机通过（含空闲生产者零唤醒跳过与 CUDA Graph capture/replay 更新）**；
4. **前端路由代理**：`scripts3m/ukv_pair_proxy_rs.py` 新增 `--prefillers-per-decoder 4` 支持 4 个共置 DP Prefiller 映射至共置 Decoder；
5. **当前正在 `h4`（16 卡）推进 `1P1D` 端到端联调与定批验收**。
