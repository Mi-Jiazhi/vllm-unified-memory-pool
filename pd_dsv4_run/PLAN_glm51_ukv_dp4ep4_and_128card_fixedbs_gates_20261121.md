# GLM-5.1-FP8 三轨并行计划：128 卡 8 对离线定批 ITL/门禁压测 + UKV `P = PP2×(DP4+EP4)` 工程适配

生成日期：2026-11-21  
前置实测基线：[`REPORT_glm51_ukv_humming0118_and_r60_4p4d_p128_20261121.md`](REPORT_glm51_ukv_humming0118_and_r60_4p4d_p128_20261121.md) · [`REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md`](REPORT_glm51_4p4d_p128_hisparse_base2_ukv_20261120.md) · [`BASELINE_NIXL_SPEC_glm51_20261120.md`](BASELINE_NIXL_SPEC_glm51_20261120.md)  
目标执行方式：**交付新 Session 直接按本计划三轨并行执行**（128 卡 16 台 `H20-3e` 全部已确认空闲且 SSH `-p 36022` 就绪）。

---

## 0. 背景与立项结论

在 2026-11-21 完成的 GLM-5.1-FP8（78 层主干 + 1 层 MTP = 79 层全无压缩稀疏 MLA，`index_topk=2048`，单 token KV `~62 KB`，其中 MLA 占 `83.2%`）64 卡 `4P4D P128` 同核对齐（`humming 0.1.18`）实测中：

| 版本（均 `humming 0.1.18`，D `--watermark 0.05`） | `[900, 1800)s` 输出 (`tok/s`) | 稳态 ITL 均 / p50 (`ms`) | `D_run` (`合计 / 单 D`) | D KV 均 / 峰 | P KV 均 / 峰 |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **Baseline 2** (`PP1×TP8`, HiSparse 关) | `1,141.2` | `12.42 / 12.59` | `13.7` (`3.4/D`) | `53.1% / 100.0%` | `77.9% / 100.0%` |
| **UKV `p10 + hk0.1.18`** (`r = 0.4`, `PP2×TP4`) | `1,426.8` | **`27.95 / 27.32`** | `37.1` (`9.3/D`) | `48.4% / 95.0%` | **`93.1% / 100.0%`** |
| **UKV `p10 + hk0.1.18`** (`r = 0.6`, `PP2×TP4`) | `1,410.1` | `29.49 / 28.87` | `38.8` (`9.7/D`) | **`64.9% / 95.2%`** | **`92.3% / 100.0%`** |
| **HiSparse `A8p2`** (P `PP2×TP4` / D `TP8`, `host=256G`) | **`1,986.5`** | `36.64 / 36.70` | `65.9` (`16.5/D`) | `71.7% / 94.7%` | `28.0% / 99.4%` |

**核心诊断**：
1. `humming 0.1.18` + P10 使 UKV 解码速度达到 **`27.95 ms`**（比 HiSparse 快 `23.7%`），证明 UKV 解码数据面本身健康；
2. 调高 `r = 0.4 → 0.6` 吞吐不变且 P/D 双端同时触顶，证实**纯对称 `PP2×TP4` 守恒池总量 \(C_P + C_D \approx 2.15\text{M}\) tokens 已锁死在 `~1,420 tok/s`，靠调参无法突破**；
3. **破局架构**：在纯 HBM 守恒框架下，唯一能打破容量墙、同时利用 UKV 低 ITL 优势反超 HiSparse 的路径是 **非对称预填充扩容 `P = PP2 × (DP4 + EP4)` + `D = PP2 × TP4` 低热页比（`r = 0.15–0.20`）**：
   - GLM-5.1-FP8 总权重 `704.23 GiB`，路由专家占 `684.0 GiB`（`97.1%`），非路由权重仅 `19.7 GiB`；
   - `P = PP2 × (DP4 + EP4)` 下，每卡路由专家仍为 `85.5 GiB`、非路由权重仅 `~10 GiB`，单卡留 `~22–24 GiB` KV，4 路去重把单 P 有效 KV 池从 `1.08M` 放大 **`~2.9×` 至 `~3.0M tokens`**；
   - 且 DP 按请求粒度切分，**每条请求完整归属 1 张 P 卡**（避免 CP 的请求内 `1-to-4` 撕裂与木桶等待），`humming 0.1.18` 原生支持 `use_ep`（`grouped_contiguous` GEMM）；
   - 同时利用空闲的 128 卡一次性跑齐 **7 组离线固定 `bs` ITL 曲线（UKV `r=0.40/0.20/0.15`、HiSparse `MTP/No-MTP`、非 HiSparse `TP8` 与 `PP2×TP4`）+ 1 组 P 端 `PP2×(DP4+EP4)` 裸跑门禁**，在等待实验结果的窗口期内于新 Git Worktree 中并行完成工程适配。

---

## 1. 128 卡（16 机）并行资源拓扑与前置校验

全部 16 台 `8×H20-3e 141 GB` 节点均已完成 `taiji-gpu-access` 引导（SSH `-p 36022` 免密就绪，8-NIC RDMA，且已实测全部 `busy=0, vllm=0`）。正好划分为 **8 对 `1P1D`（16 台 = 128 卡）全并行执行**：

| 轨道 | Pair 标签 | Host A（P / PP0） | Host B（D / PP1） | 实验配置（均 `GLM-5.1-FP8`, `humming 0.1.18`, D `--watermark 0.05`, `nostore`） | 代理端口（本机） |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **轨道 1A（门禁 1：UKV 低 `r`）** | `P1_ukv_r40` (`h1`) | `28.12.25.175` | `28.12.25.81` | UKV `kc1_glm_p16_p10_hk0118`，`PP2×TP4`，**`r = 0.40`**，`TOKEN_BUFFER=256`，`MTP k=2`（基线） | `18101` |
| **轨道 1A（门禁 1：UKV 低 `r`）** | `P2_ukv_r20` (`h2`) | `28.12.128.166` | `28.12.131.87` | UKV `kc1_glm_p16_p10_hk0118`，`PP2×TP4`，**`r = 0.20`**，`TOKEN_BUFFER=1024`，`STAGING_ROWS=48`，`MTP k=2` | `18102` |
| **轨道 1A（门禁 1：UKV 低 `r`）** | `P3_ukv_r15` (`h3`) | `28.12.25.88` | `28.12.130.121` | UKV `kc1_glm_p16_p10_hk0118`，`PP2×TP4`，**`r = 0.15`**，`TOKEN_BUFFER=1024`，`STAGING_ROWS=48`，`MTP k=2` | `18103` |
| **轨道 1B（HiSparse 对照）** | `P4_hs_mtp` | `28.12.27.89` | `28.12.130.156` | **HiSparse `TP8`**（`trees/hisparse_pp_pull`），P `PP2×TP4` / D `TP8`，`u=0.93`，`host=256G`，**`MTP k=2`** | `18104` |
| **轨道 1B（HiSparse 对照）** | `P5_hs_nomtp` | `28.12.25.24` | `28.12.131.237` | **HiSparse `TP8`**（`trees/hisparse_pp_pull`），P `PP2×TP4` / D `TP8`，`u=0.93`，`host=256G`，**`No-MTP`** | `18105` |
| **轨道 1B（非 HiSparse 对照）** | `P6_base2_tp8` | `28.12.131.123` | `28.12.24.176` | **非 HiSparse Baseline 2（`PP1×TP8`）**（`trees/hisparse_pp_pull`, `HISPARSE=0`），`u=0.93`，**`MTP k=2`** | `18106` |
| **轨道 1B（非 HiSparse 对照）** | `P7_base3_pp2` | `28.12.129.138` | `28.12.26.16` | **非 HiSparse Baseline 3（`PP2×TP4`）**（`kc1_glm_p16_p10_hk0118`, `UNIFIED_KV=0`），`u=0.90`，**`MTP k=2`** | `18107` |
| **轨道 2（门禁 2：P DP4+EP4）** | `P8_p_dp4ep4` (`h4`) | `28.12.129.189` | `28.12.24.101` | **裸跑 `P = PP2 × (DP4 + EP4)`**（`kc1_glm_p16_p10_hk0118`, `UNIFIED_KV=0`, `humming 0.1.18`）起服/容量/精度/吞吐验证 | `18108` |

### 1.1 启动前唯一必需的环境同步动作
实测探针已核验：
- Cluster 2 全部 8 台（`h1..h4`）：`GLM-5.1-FP8`、`venv_hk0118`、`trees/kc1_glm_p16_p10_hk0118`、`trees/kc1_glm_p16_p10_hk0118_ext`、`scripts3m` 全部就绪；
- Cluster 1 全部 8 台：`GLM-5.1-FP8`、`venv_hk0118`、`.vllm_hisparse`、`trees/hisparse_pp_pull`、`scripts3m`、`scripts12n` 全部就绪；
- **唯一缺口**：`P7_base3_pp2` 的两台机器（`28.12.129.138` 和 `28.12.26.16`）尚未同步 `kc1_glm_p16_p10_hk0118` 与其扩展目录。启动前在开发机/头节点（或从 `28.12.128.166`）执行一次同步即可：

```bash
SSH_OPT="-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 36022"
for h in 28.12.129.138 28.12.26.16; do
  rsync -a -e "ssh $SSH_OPT" /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118/ root@$h:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118/ &
  rsync -aL -e "ssh $SSH_OPT" /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118_ext/ root@$h:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118_ext/ &
done
wait
```
*(注意使用 `rsync -aL` 跟随软链，避免目标机缺 `kc1_glm_p16_p10bubbleopt_ext` 造成悬空软链。)*

---

## 2. 轨道 1A & 1B：7 组离线定批 ITL 曲线压测详细规范

### 2.1 脚本派生：`scripts3m/bench_fixed_bs_glm51_1p1d.py`
以现有已验证的 `/dockerdata/ukv3m/agentx_repro/scripts3m/bench_fixed_bs_itl_1p1d.py` 为模板，复制并派生 GLM-5.1 专用版 `bench_fixed_bs_glm51_1p1d.py`，严格修正以下 **9 项 GLM-5.1 专属约束**（对照 [`BASELINE_NIXL_SPEC_glm51_20261120.md`](BASELINE_NIXL_SPEC_glm51_20261120.md)）：

1. **模型与长度**：
   - `MODEL_PATH = "/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db"`
   - `MODEL = "glm-5.1"`
   - `--max-model-len 202752`、`--reasoning-parser glm45`、`--kv-cache-dtype fp8_ds_mla`；
2. **禁止 DSv4 专属参数**：
   - 彻底移除 `--prefix-cache-retention-interval`（GLM-5.1 无滑窗组，传非零值会拒绝启动）；
   - 彻底移除 `--attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}'`（不指定 backend，自动走 `FLASHMLA_SPARSE`）；
   - `build_unique_prompt` 中移除 DSv4 的 `'chat_template_kwargs': {'thinking': True}`（GLM-5.1 模板默认开启 `<think>`）；
3. **Mooncake Store 租约与带宽**：
   - `mooncake_master` **必须加 `--default_kv_lease_ttl 60000`**（否则 72K 回读易触发 `-707 LEASE_EXPIRED`）；
   - `pool_gb = 256`，`devs = 'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'`（8-NIC 加速 prewarm）；
4. **D 端统一防抢占与无 Store 口径**：
   - 所有 7 组 D 端统一 `--watermark 0.05` 且 **不包含 `MooncakeStoreConnector`**（仅 `NixlConnector`，HiSparse 额外加 `HiSparseConnector`），彻底杜绝此前 Baseline 3 的同步 `lookup_exists` RPC 污染；
5. **HiSparse 组 P 端布局与 `BLHNC` 约束（`P4_hs_mtp` / `P5_hs_nomtp`）**：
   - 沿用 `trees/hisparse_pp_pull`，P 端跑单机 `PP2×TP4` + **`VLLM_PP_LAYER_PARTITION=41,37` + `VLLM_KV_CACHE_LAYOUT=BLHNC`**（必设，否则与 HiSparse D 握手报 `compat_hash mismatch`）；
   - `P5_hs_nomtp` 去掉 P 和 D 端的 `--speculative-config`，D 端 CUDA Graph 捕获桶改为 `[1,2,4,8,12,16,20,24,28,32,48,64]`；
6. **Baseline 2（`P6_base2_tp8`）与 Baseline 3（`P7_base3_pp2`）精确配置**：
   - `P6_base2_tp8`：同 `trees/hisparse_pp_pull`（`humming 0.1.18`, V2 Runner, `FULL_DECODE_ONLY`），P/D 均单机 `PP1×TP8`，D `u=0.93` + `--watermark 0.05` + 无 `HiSparseConnector` + 无 D Store；
   - `P7_base3_pp2`：同 `trees/kc1_glm_p16_p10_hk0118` + `_ext` + `/dockerdata/ukv3m/venv_hk0118/bin/python`（`humming 0.1.18`, V1 Runner），跨双机共置 `PP2×TP4`（`VLLM_PP_LAYER_PARTITION=41,37`、`VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2`、`UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0`、`VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1`），D `u=0.90` + `--watermark 0.05` + 无 D Store，CUDA Graph 捕获桶 `[3,6,9,12,15,18,21,24,30,36,42,48,60,72,84,96]`；
7. **轨道 1A（`P1/P2/P3` UKV 低 `r`）关键防踩坑参数**：
   - 离线 `1P1D` 仅用 1 台 `PP2×TP4` P 喂 `r=0.20 / 0.15` 的 D 时，单条 `72K` 请求在 P 上需钉扎 `48K–51K` tokens，`bs=24` 需 `~1.15M–1.22M` tokens，会略超 `u=0.90` 单 P 的 `1.08M` 容量；
   - 因此 **仅在轨道 1A 离线定批探针中**，将 `UKV_P_GPU_MEM_UTIL` 临时放宽至 **`0.95`**（单 P 容量提至 `~1.28M` tokens，且离线解码态无并发 Prefill，足够装下 `bs=24`），D 端严格保持 **`UKV_DECODE_GPU_MEM_UTIL=0.90`**；同时按各组覆写 `UNIFIED_KV_RESIDENT_PAGE_RATIO`、`UNIFIED_KV_TOKEN_BUFFER_SLOTS`、`UNIFIED_KV_STAGING_MAX_DECODE_ROWS`；
8. **每组扫参档位（统一 `prompt_len = 72000`、`ignore_eos = True`、`measure_s = 20.0`）**：
   - `P6_base2_tp8`：`--levels 2,4,6,8`（TP8 单 D 容量 `559K`，约在 `bs=6–7` 撞墙）；
   - `P7_base3_pp2`：`--levels 4,8,12,16,20`（PP2×TP4 单 D 容量 `1.12M`，约在 `bs=14–15` 撞墙）；
   - `P1_ukv_r40` / `P2_ukv_r20` / `P3_ukv_r15`：`--levels 4,8,12,16,20,24`（`--profile-bs 16`）；
   - `P4_hs_mtp`：`--levels 4,8,12,16,20,24`（`--profile-bs 16`）；
   - `P5_hs_nomtp`：`--levels 4,8,12,16,20,24,28`（热缓冲减半，可测更高并发下的 PCIe 拐点，`--profile-bs 20`）；
9. **补充指标采集**：
   - `parse_metrics` 与 `compute_stats` 增加采集 `vllm:hisparse_cache_hits_total`、`vllm:hisparse_cache_misses_total`，自动计算每档 `hisparse_hit_rate` 与 **8 卡总 H2D 带宽（`GB/s`）**（`misses × 656 B × 8 / dt / 1e9`，注意核对单卡 vs 8 卡聚合口径）；
   - 同步采集 `P0` 与 `D0` 的 `vllm:kv_cache_usage_perc`，确认撞墙时是 P 端还是 D 端先到顶。

### 2.2 门禁 1 验收判据
- `P2_ukv_r20` 在 `bs=20` 时有效 ITL **`≤ 36–39 ms`**（单 D 吞吐 **`≥ 520–560 tok/s`**，4D 等效 `≥ 2,100–2,250 tok/s`），且同 `bs` 显著优于 `P4_hs_mtp`；
- 拿到完整的 **7 条 `ITL(bs)` 与 `Throughput(bs)` 实测曲线**（UKV `r=0.40/0.20/0.15`、HiSparse `MTP/No-MTP`、非 HiSparse `TP8` 与 `PP2×TP4`），直接核实前序推演模型的斜率与截距。

---

## 3. 轨道 2（门禁 2）：`P = PP2 × (DP4 + EP4)` 裸跑验证方案（`h4`: `28.12.129.189 + 28.12.24.101`）

### 3.1 目标与核心验证点
在不动任何 UKV 代码的前提下，用 `trees/kc1_glm_p16_p10_hk0118` + `/dockerdata/ukv3m/venv_hk0118/bin/python` 关闭 UKV（`UNIFIED_KV=0`），单独验证 `P = PP2 × (DP4 + EP4)` + `humming 0.1.18` 的四大可行性问题：

1. **起服与进程组拓扑**：跨双机 `PP2 × (DP4 + EP4)`（`129.189` GPU `0,1,2,3` 跑 PP0 的 `DP0..3`，`24.101` GPU `0,1,2,3` 跑 PP1 的 `DP0..3`）在 V1 Runner 下是否能直接正常启动；
   - 启动关键参数：
     ```bash
     export PYTHONPATH="/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118:/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_p10_hk0118_ext"
     export UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
     export VLLM_PP_LAYER_PARTITION=41,37 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2
     export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
     export VLLM_HUMMING_MOE_GEMM_TYPE=auto   # EP 下自动选 grouped_contiguous；若需强制显式设 grouped_contiguous
     export VLLM_HUMMING_MOE_RESERVED_SMS=4
     export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
     # A 机 (129.189, node-rank 0) & B 机 (24.101, node-rank 1):
     # --pipeline-parallel-size 2 --tensor-parallel-size 1 \
     # --data-parallel-size 4 --data-parallel-size-local 4 --data-parallel-address 28.12.129.189 --data-parallel-rpc-port 29550 \
     # --enable-expert-parallel --moe-backend humming --device-ids 0,1,2,3 \
     # --nnodes 2 --node-rank <0|1> --master-addr 28.12.129.189 --master-port 29510 \
     # --kv-cache-dtype fp8_ds_mla --max-model-len 202752 --max-num-batched-tokens 8192 --enable-chunked-prefill \
     # --enable-prefix-caching --gpu-memory-utilization 0.90 --enforce-eager --no-async-scheduling
     ```
   - *备选踩坑排查*：vLLM V1 多机 `DP + PP` 启动时 `--data-parallel-size-local` 与 `--nnodes 2` 的交互方式需在日志中确认（vLLM 默认 DP 跨节点与 PP 跨节点有不同的 launcher 约定——若 `vllm serve` 原生 `--nnodes 2 --data-parallel-size 4` 映射 GPU 索引有冲突，需检查 `vllm/entrypoints/cli/serve.py` / `vllm/v1/engine/utils.py` 中 `DP` 与 `PP` 组合逻辑，或者改用 **4 个协同 `dp_rank` 独立进程共享 `data_parallel_address`、每个 `dp_rank` 跨 2 机 `PP2×TP1`**，在门禁 2 日志中立刻定位）。
2. **8 卡去重总 KV 容量核验**：从 4 个 DP 副本启动日志读取每副本 `Available KV cache memory` 与 `GPU KV cache size (tokens)`，求和核验是否达到 **`~2.8M – 3.0M tokens`**（对比当前 `PP2×TP4` 的 `1.083M` 提升 `~2.7×–2.9×`）。
3. **精度冒烟**：确认 `Using grouped_contiguous gemm for humming moe`、`num_local_experts=64`、`Humming MoE grids use 74 of 78 SMs`，短问答与 10K 长回忆 100% 精准。
4. **并发预填充吞吐摸底**：对 4 路并发发送 `4 × (8 × 32K)` 全新冷预填充 与 `4 × (64K 共享/独立前缀 + 6K 新后缀)` 续轮预填充，测得总预填充实算吞吐（`tok/s`），核对是否达到 **`≥ 3.8K – 4.5K tok/s/P`**（与历史 `PP2×TP4` 满载 `4.82K tok/s` 对标，评估 EP4 lockstep padding 损耗）。

---

## 4. 轨道 3：新 Git Worktree (`/dockerdata/wt-ukv-glm51-dp4`) 全栈工程适配蓝图

### 4.1 Step 0：创建隔离 Git Worktree（严格遵循 `copy_diff`，不触碰 `/dockerdata/wt-ukv-glm51`）
在开发机（`28.12.128.166`）上执行：

```bash
# 1. 从 /dockerdata/wt-ukv-glm51 的当前 HEAD (42ad134263) 创建新 worktree 与分支
git -C /dockerdata/wt-ukv-glm51 worktree add -b ukv-glm51-dp4ep4 /dockerdata/wt-ukv-glm51-dp4 42ad134263

# 2. 将 /dockerdata/wt-ukv-glm51 工作区全部未提交改动（含 P7/P9/P10 + humming 0.1.18 迁移与新增文件）同步到新 worktree
#    保持 /dockerdata/wt-ukv-glm51 零改动！
rsync -a --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' \
  /dockerdata/wt-ukv-glm51/vllm/ /dockerdata/wt-ukv-glm51-dp4/vllm/
rsync -a --exclude='__pycache__' --exclude='build' \
  /dockerdata/wt-ukv-glm51/csrc/ /dockerdata/wt-ukv-glm51-dp4/csrc/
rsync -a /dockerdata/wt-ukv-glm51/cmake/ /dockerdata/wt-ukv-glm51-dp4/cmake/
rsync -a /dockerdata/wt-ukv-glm51/tests/ /dockerdata/wt-ukv-glm51-dp4/tests/

# 3. 在新 worktree 打一个本地基线 commit，便于后续精准 diff 评审与回滚
git -C /dockerdata/wt-ukv-glm51-dp4 add -A
git -C /dockerdata/wt-ukv-glm51-dp4 commit -m "chore: snapshot wt-ukv-glm51 p10 + humming 0.1.18 baseline for dp4+ep4 work"
```

---

### 4.2 Step 1：放开 NIXL 异构 TP (`remote_tp_size=1 → local_tp_size=4`) 交接与 Warm-Release

**核心设计**：在 `P = PP2 × (DP4 + EP4)` 下，每个 DP 副本是独立的 NIXL Producer 引擎（`tp_size=1, tp_rank=0`，拥有独立 `engine_id` 与 `side_channel_port`）。D 端每阶段为 `tp_size=4, tp_rank ∈ {0,1,2,3}`。因 MLA KV 在 TP 间全量复制，4 张 D 卡全部从该 DP 副本的 `remote_rank = 0` 拉取即可（`tp_mapping.py:84` 已支持 `attn_ranks = [tp_rank * remote_tp_size // tp_size]`）。

需修改文件与精确锚点（相对 `/dockerdata/wt-ukv-glm51-dp4`）：
1. `vllm/v1/unified_kv/config.py`（约 line 1036）：
   - 放宽 `producer_tp_size != consumer_tp_size` 拒绝条件：当 `producer_tp_size == 1`（DP Producer）且全组均为复制型 MLA 缓存时允许启用 Peer-Fetch 与 NIXL 交接。
2. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py`（line 1269–1274）：
   - 移除 `if remote_info.remote_tp_size != self.world_size: raise RuntimeError(...)` 的强断言（改为允许 `remote_info.remote_tp_size == 1` 或等于 `self.world_size`）；
   - 将 `remote_rank = self.tp_rank` 替换为 `remote_rank = 0 if remote_info.remote_tp_size == 1 else self.tp_rank`（并在 `_build_static_warm_desc_ids`、`_can_coalesce_group_as_whole_frames`、`_queue_initial_handoff_release` 中保持使用同一个 `remote_rank`）。
3. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/staging_fetch.py`（line 269–275）：
   - 同上，允许 `remote_info.remote_tp_size == 1` 并映射 `remote_rank = 0`。
4. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/archive_worker.py`（line 274）：
   - 核验 `plan.tp_rank` 校验在 `remote_tp_size == 1` 下兼容。
5. `vllm/v1/unified_kv/warm_metadata.py`（line 232, 289–310）与 Producer 侧 `WARM_DONE` / `RETIRE` 聚合：
   - 验证当 `producer_tp_size = 1` 接收来自 `consumer_tp_rank ∈ {0,1,2,3}`（`expected_tp_size = 4`）的 4 条释放通知时，正确等待 4 张 D 卡全部到达后再释放 Producer 块引用（不提前释放导致其他 D 卡读野块）。

---

### 4.3 Step 2：多生产者 Peer-Fetch 协商与会话表（同机 4P × 4D 全连接）

**核心设计**：每张 D 卡与同机同一 PP 阶段的 4 张 P 卡（`dp_rank = 0..3`）各自建立 1 条 `PeerFetchSession`，共享同一份 D 端 `staging_buffer` 的 CUDA IPC 句柄，各自维护独立的 `(FetchRequest*, FetchControl*, fetch_seq)`。

需修改文件与精确锚点：
1. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py`：
   - **Consumer 侧**（line 128–132, 175–210, 355–362, 485–522）：
     - 将单会话 `self._session / self._session_engine_id` 升级为槽位表：
       - `self._sessions_by_engine: dict[str, tuple[int, PeerFetchSession]]`（槽位 `slot ∈ [0, UKV_MAX_PRODUCERS)`，上限 `4`）；
       - `self._sessions_by_slot: list[PeerFetchSession | None]`（长度 `4`）；
     - 向任意同机 Producer 发起 `UKV_GPU_REGISTER` 时，`agent_name = agents.get(remote_rank)`（`remote_rank = 0` 当 `remote_tp_size == 1`，而非写死 `self._worker.tp_rank`），并在载荷中显式携带 `"consumer_tp_rank": self._worker.tp_rank` 与 `"consumer_tp_size": self._worker.world_size`；
     - 保留向后兼容：当 `len(self._sessions_by_engine) == 1` 且 `producer_tp_size == consumer_tp_size` 时退化为原单会话行为。
   - **Producer 侧**（line 653–660, 780–799, 1086, 1327, 1676）：
     - 当 `self._worker.world_size == 1`（DP 副本，`tp_size == 1`）时，允许任意 `consumer_tp_rank ∈ [0, consumer_tp_size)` 注册到本 P 卡；
     - 将 `self._hosts` / `self._building` / `self._ready_payloads` 的键从 `consumer_engine_id` 细化为 `(consumer_engine_id, consumer_tp_rank)`（或拼接串 `f"{consumer_engine_id}:tp{consumer_tp_rank}"`），使 1 张 P 卡上的持久化拷贝核能够并发托管同机全部 4 张 D 卡的 4 组 `(FetchRequest*, FetchControl*, staging_ipc)`！
     - 检查 P 卡 `PeerFetchProducerHost` 持久化核资源：确认是 **4 个消费者共用 1 个持久化拷贝核循环轮询 4 条 `FetchRequest` 槽位**，还是启动 **4 个轻量持久化核（各占 1 CTA / 共 4 CTA，仍在 `RESERVED_SMS=4` 内）**——**推荐 4 个独立 `PeerFetchProducerHost` 各跑 `1` 个 CTA（`UKV_PERSISTENT_CTAS=1` 或 `2`，通过环境变量可配），零改 P 端持久核内部逻辑、只需保证总 CTA 数 ≤ 预留 SM 的并发槽位**！
2. `vllm/v1/unified_kv/staging_provider.py`（line 919, 1020, 1158, 2060, 2141–2580）与 `staging_registry.py`（line 808–891）：
   - `StagingProvider` 支持注册会话表 `set_peer_fetch_sessions(sessions_by_slot, request_slot_lookup)`；
   - 维护锁页张量 `_peer_fetch_producer_slot_bufs`（`int32[max_batch_requests]`），在 `_peer_fetch_stage_publish_inputs` 中将每条请求的 `request_id → (producer_slot_idx ∈ {0..3}, prefill_request_id)` 一并异步 H2D 传给发布核。

---

### 4.4 Step 3：CUDA 扩展 `csrc/unified_kv_peer_fetch` 支持 `kMaxProducers = 4` 扇出发布与图内等待

**核心原则**：**不改动 P 端 `copy_mode=9` TMA 持久核的拷贝循环**；只扩展 D 端发布核与图内等待核，保持 100% 兼容 `LayoutGraphCache` 静态图捕获。

需修改文件：`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` 及对应 Python 绑定 `vllm/v1/unified_kv/fused_publish.py`、`peer_fetch.py`：

1. **多生产者参数结构体**：
   - 定义 `constexpr int UKV_MAX_PRODUCERS = 4;`；
   - 在 `UkvFusedPublishArgs` 中新增：
     ```cpp
     int num_producers;                           // 1 = 原单生产者快路径; 2..4 = 多生产者模式
     const int32_t* req_producer_slots;           // [num_requests], 值域 [0, num_producers)
     FetchRequest* multi_requests[UKV_MAX_PRODUCERS];
     FetchControl* multi_controls[UKV_MAX_PRODUCERS];
     uint32_t multi_fetch_seqs[UKV_MAX_PRODUCERS];
     ```
2. **D 端发布核 `ukv_publish_and_group_token_rows_kernel` 改造**：
   - 保持全局缺页扫描与 `staging_rows[i]` 前缀和分配**完全不变**——因此 4 张 P 卡各自拿到的目标 `staging_rows` 区间天然严格互不相交，写入同一份 D 端 `staging_base` 零写冲突；
   - 当 `num_producers > 1` 时，写线载荷阶段按 `p = req_producer_slots[req]` 对 4 个生产者各自维护局部计数器 `(p_req_cnt[p], p_page_off[p])`：
     - 将属于 `p` 的每条请求的 `prefill_request_id`、`logical_page_ids`、`row_masks`、`staging_rows` 紧凑写入 `multi_requests[p]`；
     - 在最后由主线程检查各 `p` 的 `p_page_off[p]`：若 `p_page_off[p] > 0`（或为简化图内状态一律发布含 0 页空帧），写入 `multi_requests[p]->fetch_seq = multi_fetch_seqs[p]` 并 release store 到 `multi_controls[p]->publish_seq`（注：**跳过 0 页生产者的空发布可避免无谓唤醒空闲 P 卡**，同时把 `multi_requests[p]->fetch_seq` 维持在旧值即可让 `ukv_wait_completion_in_graph_kernel` 对该路瞬间返回！）。
3. **D 端图内等待核 `ukv_wait_completion_in_graph_kernel` 扩展**：
   - 新增 `ukv_wait_completion_multi_in_graph_kernel(FetchControl* controls[4], const FetchRequest* requests[4], int num_producers, int timeout_iters)`；
   - 单线程循环轮询所有 `p ∈ [0, num_producers)`，当全部 `p` 均满足 `ukv_completion_reached(controls[p]->completion_seq, requests[p]->fetch_seq)` 时退出（零额外 kernel launch，无缝进 `LayoutGraphCache`）。
4. **独立编译输出（严禁覆盖现有扩展）**：
   ```bash
   cd /dockerdata/wt-ukv-glm51-dp4/csrc/unified_kv_peer_fetch
   /dockerdata/ukv3m/venv_hk0118/bin/python setup.py build_ext --inplace
   # 将生成的 unified_kv_peer_fetch*.so 与既有 lru/detect .so 汇聚至隔离目录：
   # /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext/
   ```

---

### 4.5 Step 4：分两阶段打通 Writeback 与 P 端简化策略

- **Phase 4a（快速 MVP 验收，优先跑通端到端与性能摸高）**：
  - P 端设置 **`UNIFIED_KV_PRODUCER_C4A_PERMUTE=0`**（单 P 已扩容至 `~3.0M`，无需重排回收即足够容纳 `30+` 并发，且原生兼容 `UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1` 单段复合键）；
  - D 端先设 **`UNIFIED_KV_EVICTION_POLICY=none`** + **`UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024`**（或 `2048`）+ **`UNIFIED_KV_RESIDENT_PAGE_RATIO=0.20`**，先跳过多生产者热页写回路径，快速跑通 `1P1D` 精度门禁与 `bs=20/24/32` 吞吐验收。
- **Phase 4b（补齐多生产者 Writeback 恢复 `hot` 策略）**：
  - 在 `vllm/v1/unified_kv/worker_placement.py`（line 342, 869–920, 1451）中，将 `_WritebackStepCohort` 的单 `session` 改为按 `producer_slot_idx` 对 `WritebackEntry` 分桶，分别提交给对应 `sessions[p]` 并追踪各自的 `(control_ptr, fetch_seq)` 屏障。

---

### 4.6 Step 5：前端路由代理与跨 DP 副本 MooncakeStore 适配

1. **MooncakeStore Key 一致性校验**：
   - 验证 `PP2 × (DP4 + EP4)` 下 `dp_rank = 0,1,2,3` 写入共享 MooncakeStore 的复合键格式完全一致（均含 `@store_tp:1@store_pp:2` 且不含 `dp_rank`），确保 `dp_rank=0` 导出的前缀可被 `dp_rank=1/2/3` 100% 跨副本复用。
2. **前端代理 `ukv_pair_proxy_rs.py` 扩展**：
   - 支持每个 Pair 绑定 4 个共置 P DP 端点（如 `h1 -> [P0_dp0:8100, P0_dp1:8101, P0_dp2:8102, P0_dp3:8103] → D0:8200`，或经 vLLM DP API Server 统一入口转发）；
   - 保持 `token_aware` 背压均衡与会话亲和（同一 session 优先粘在同一 `dp_rank` 吃本地 HBM 前缀，溢出时切同 Pair 其他空闲 `dp_rank` 走 Store 复用），并将实际命中的 `dp_rank` 返回的 `kv_transfer_params` 原样透传给共置 D。

---

## 5. 新 Session 执行顺序与端到端验收门禁

### 阶段 1：立刻拉起 128 卡并行实验（第 0–10 分钟）
1. 同步 `kc1_glm_p16_p10_hk0118{,_ext}` 至 `28.12.129.138` 与 `28.12.26.16`；
2. 创建 `scripts3m/bench_fixed_bs_glm51_1p1d.py`；
3. **一次性后台并行启动 8 组任务**（`P1..P7` 跑离线定批曲线 + `P8` 跑门禁 2 `PP2×(DP4+EP4)` 裸跑验证），日志全部落盘 `/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_gates_20261121/`；
4. **立刻切入轨道 3**（无需傻等实验结束）：按 §4.1 创建 `/dockerdata/wt-ukv-glm51-dp4`，开始 Step 1–Step 3 编码。

### 阶段 2：门禁 1 & 门禁 2 汇总与决策（约第 45–60 分钟）
1. 汇总 `P1..P7` 全部 7 条 `ITL(bs)` 与 `Throughput(bs)` 实测曲线，输出定量报告 `REPORT_glm51_fixedbs_7arms_and_dp4_gate_20261121.md`；
2. 验收门禁 1（`r=0.20` 在 `bs=20–24` 的 ITL 与吞吐）与门禁 2（`PP2×(DP4+EP4)` 的起服、3M 容量、精度与预填充吞吐）；
3. 若门禁 2 暴露出 vLLM `PP2 + DP4 + EP4` 启动参数或进程组问题，立刻吸收到 `/dockerdata/wt-ukv-glm51-dp4` 同步修复。

### 阶段 3：轨道 3 逐级代码门禁与全量验收
1. **单测门禁**：编写并跑通 `tests/v1/unified_kv/test_multi_producer_peer_fetch.py`（单机多卡验证 4 路 `publish_and_group_token_rows` + `wait_completion_multi_in_graph` 零冲突拷贝与 bit-exact 一致性）；
2. **`1P1D` 端到端联调（`h4` 16 卡）**：
   - `smoke_3m.py` 跨 4 个 DP 副本全项 `failures=[]`（含 Store 跨 DP 副本前缀命中）；
   - 用 `bench_fixed_bs_glm51_1p1d.py` 复测 `P = PP2×(DP4+EP4) → D = PP2×TP4 (r=0.20)` 在 `bs = 8/16/20/24/32` 下的真实 ITL 与单 D 吞吐；
3. **`4P4D` 64 卡正式压测（Cluster 2，对齐 `BASELINE_NIXL_SPEC_glm51_20261120.md`）**：
   - 跑 `P128` 与 `P192`（`MTP k=2` + 可选 `No-MTP`），与同核 `HiSparse A8p2`（`1,986.5 tok/s`, ITL `36.64 ms`, TTFT p50 `6.06 s`）正面验收；
   - **终极验收目标**：P 端 KV 水位 `< 60%`、TTFT p50 `< 15 s`、稳态 4D 输出吞吐 **`≥ 2,300–2,600 tok/s`**（相对 HiSparse 净超 `+15% ~ +30%`）且 `0` 错误、`0` 抢占。

---

## 6. 操作卫生与安全红线（新 Session 必守）
- **严禁改动 `/dockerdata/wt-ukv-glm51` 工作区及 `trees/kc1_glm_p16_p10_hk0118` 既有部署树**；所有新代码仅在 `/dockerdata/wt-ukv-glm51-dp4` 开发并部署至新树 `trees/kc1_glm_p16_dp4{,_ext}`；
- 严禁使用系统 `python3` / 裸 `pip`，所有 Python 命令统一走 `/dockerdata/ukv3m/venv_hk0118/bin/python`（HiSparse 组走 `/dockerdata/.vllm_hisparse/bin/python`）；
- 远程清理进程只用 `/tmp/killvllm.sh`，严禁在 SSH 命令中用 `pkill -f` / `pgrep -f` 误杀 SSH 自身；远程后台启动必须使用 `(setsid nohup ... > LOG 2>&1 < /dev/null &)`；
- 严禁在报告、代码或回复中打印任何 `/root/.taiji_creds/` 中的口令；不操作太极网页端的停止/重启按钮。
