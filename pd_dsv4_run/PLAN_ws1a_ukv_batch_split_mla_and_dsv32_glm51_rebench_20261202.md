# 执行方案与交接计划：UKV TP4 `WS-1A`（Batch-Split MLA）实现与 `DeepSeek-V3.2` / `GLM-5.1` 全量复测

- **文档日期**：2026-12-02
- **目标**：在 UKV 生产代码树（`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`）上落地 **`WS-1A`（Attention-Only Batch-Split MLA + SM90 P2P `All-to-All`）**，在不改动 Route 2 NVLS Multicast / DPM / Token Buffer / 调度器的前提下，消除 `TP4` 解码端 `FlashMLA_Sparse` 的 **`4×` KV 访存冗余**与 **`75%`（GLM-5.1）/ `50%`（DS-V3.2）头补零算力浪费**，将中高并发 Decode ITL 压低 **`~1.5–3.0 ms`**，随后对 **`DeepSeek-V3.2`（`P32–P96`）** 与 **`GLM-5.1`（`P32–P64`）** 做全量 32 卡复测，彻底消除 `Throughput–ITL` 帕累托图中的交叉点并拉开纯解码优势。
- **前置参考文档**：
  - 解码优化总分析：`pd_dsv4_run/PLAN_tp_decode_itl_opt_batch_split_mla_and_beyond_20261201.md`
  - `Opt v1` 验收报告：`pd_dsv4_run/REPORT_ukv_p96_step_inflation_and_l3_hol_rootcause_fix_20261201.md`
  - `GLM-5.1` 扫点报告：`pd_dsv4_run/REPORT_2p2d_32card_glm51_p32_to_p64_isl149k_sweep_20261129.md`
- **关键路径与环境**：
  - UKV 代码树（运行环境 `/dockerdata/ukv3m/venv_hk0118`）：`/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4`
  - 既有 P2P/NVLS 核参考：`/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull_tp_idx_ext/tp_indexer_nvls_ag.cu`
  - 既有 `Opt v1` 启动脚本：
    - `DS-V3.2`：`/dockerdata/ukv3m/agentx_repro/scripts3m/run_dsv32_isl135k_ukv_opt_v1_point.sh`
    - `GLM-5.1`：`/dockerdata/ukv3m/agentx_repro/scripts3m/run_glm51_isl149k_ukv_opt_v1_point.sh`
  - 既有 4 组 32 卡太极集群凭据：`/root/.taiji_creds/`（详见 `taiji-gpu-access` skill，SSH 端口 `36022`）
  - **执行纪律**：所有 GPU 单测、离线基准、32 卡在线压测**必须**在独立 `tmux` 会话中运行并 `tee` 落盘日志；所有代码改动必须全集群 MD5 同步校验。

---

## 1. 架构设计与核心精简决策（为什么只做 Attention-Only WS-1A）

### 1.1 UKV 现有解码路径（已核实源码）
在 `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/vllm/v1/unified_kv/sparse_mla_split.py`（L2045–2228）中，UKV `TP4` 解码在 `UNIFIED_KV_FULL_STEP_GRAPH=1` + `UNIFIED_KV_MLA_SINGLE_PASS=1` + `--nvls --nvls-leader-only` 下的单层执行链为：
1. `front.launch()` + `fused_launch.launch()`（DPM 检测 + TP0 发起 RDMA/NVLS 组播，将缺失远端 KV 页一次写入 4 张 TP 卡对称 `staging` 显存）**与** 侧流 `io.pre()`（计算本卡 `q: (T, H_local, 576)`）并行；
2. `join_nvls_p2p_bcast(q.device.index)` 等待 Indexer `topk_indices` 广播完毕；
3. `self._attend_single(q_padded, local_cache, local_indices, local_lengths, staging, prepared.remote_indices, remote_lengths, single_wait, merged)`：
   - **当前瓶颈**：全部 4 张 TP 卡均对**全部 `T` 个 Token**（`T = B × (1 + MTP)`）调用 `flash_mla_with_kvcache`（`b = T, s_q = 1, h_q = 64`）：
     - `GLM-5.1`（`H = 64, TP4 → H_local = 16`）：`16 → 64` 补零浪费 **`75%`** 算力 + **`4×`** 重复读取 `local_cache` 与 `staging`；
     - `DeepSeek-V3.2`（`H = 128, TP4 → H_local = 32`）：`32 → 64` 补零浪费 **`50%`** 算力 + **`4×`** 重复读取 `local_cache` 与 `staging`。
4. `tokbuf_fill(...)` 与 `io.post(result)`（`_v_up_proj` + `o_proj` `RowParallelLinear` + `AllReduce`）。

### 1.2 Attention-Only WS-1A 插入点（零风险、与 Full-Step Graph & NVLS 100% 正交）
**不改动** Route 2 NVLS Leader-Only 组播、DPM、`staging`、`tokbuf_fill`、`BlockPool` 或调度器，仅在 `sparse_mla_split.py:2190`（`join_nvls_p2p_bcast` 之后、`io.post` 之前）围绕 `self._attend_single`（及 fallback 两趟 `_attend`）插入 **Head-to-Batch / Batch-to-Head 对称 P2P `All-to-All`**：

```
io.pre() ──► q: (T, H_local, 576)
                │
   [1] Forward P2P All-to-All (Head → Batch, ~3–5 µs/layer on NVSwitch)
                ▼
       q_local: (T_r, 1, H_group, 576)     # GLM-5.1: T_r ≈ T/4, H_group = 64 (0% 补零!)
                │                          # DS-V3.2: 方案A T_r ≈ T/4, H_group = 128
                │                          #          方案B 2×TP2分组 T_r ≈ T/2, H_group = 64
   [2] Sharded _attend_single (仅处理 [tok_start_r : tok_end_r) 切片!)
       - local_indices[tok_start_r:tok_end_r], local_lengths[tok_start_r:tok_end_r]
       - remote_indices[tok_start_r:tok_end_r], remote_lengths[tok_start_r:tok_end_r]
       - single_wait (复用原 NVLS 完成字，无需修改!)
                ▼
       out_local: (T_r, 1, H_group, 512)
                │
   [3] Reverse P2P All-to-All (Batch → Head, ~3–5 µs/layer)
                ▼
       result: (T, H_local, 512) ──► tokbuf_fill (不变) ──► io.post(result) (不变)
```

- **分片函数**：直接复用 `vllm/v1/unified_kv/nvls_p2p_bcast.py:404` 的 `compute_decode_tp_shard(T, group_rank, group_size, min_reqs=min_tokens, enabled=True)`（或按请求 `B` 分片后乘 `S`；由于 `_attend_single` 按 token 维 `b = T, s_q = 1` 执行，直接按 `T` 均匀切分最均衡，连变长 MTP 也能天然对齐）。
- **通信开销估算**：`2P2D` 在线单 D 实例 `T ≤ 32`、`TP4` 下单卡每次 `All-to-All` 发送仅 `3 × 8 × 16 × 576 × 2 B = 442 KB`（`GLM-5.1`）或 `884 KB`（`DS-V3.2`），在 H20-3e NVSwitch 上单次约 `4–7 µs`，78 层 × 2 次总通信仅 **`~0.6–1.0 ms`**，而 `FlashMLA_Sparse` 计算与 HBM 访存预计节省 **`~2.2–4.0 ms`**，净收益 **`-1.5 ~ -3.0 ms` ITL**。
- **跳过 `WS-1B / WS-2 / WS-3`**：当前 `2P2D` 在线单 D 实例批大小 \(B_{\text{per-D}} = 5\text{–}15\)（\(T \le 32\)），`WS-2` 收益 `< 0.5 ms`、`WS-3` 小批下可能负收益、`WS-1B` 需重构跨秩 `block_table` 不在本次范围。

---

## 2. 分阶段实施清单与硬验收门禁

### Stage 0：环境体检与 `FlashMLA_Sparse` `h_q = 128` 实测摸底（预计 0.5 小时）
1. **检查可用 GPU 节点**：用 `taiji-gpu-access` 检查 16 台主机 `36022` SSH 与 GPU 空闲状态，选定 1 台 8×H20-3e 开发节点（不抢占其他运行中任务）。
2. **必做探测（决定 DS-V3.2 走 4-way `h_q=128` 还是 2×2-way `h_q=64`）**：
   在开发机上使用 `/dockerdata/ukv3m/venv_hk0118/bin/python` 跑 30 秒微基准脚本，实测 `flash_mla_with_kvcache(..., is_fp8_kvcache=True, extra_kv_wait=...)` 在：
   - **GLM-5.1 (`H=64`)**：对比基线 `(T, 1, 64, 576)` vs `TP4` 分片 `(T/4, 1, 64, 576)`（覆盖 `T ∈ {8, 12, 16, 20, 24, 32, 48, 64}`），记录单层耗时与 78 层总收益；
   - **DS-V3.2 (`H=128`)**：对比基线 `(T, 1, 64, 576)`（单卡 32 头补零到 64）vs：
     - **方案 A**：`(T/4, 1, 128, 576)`（检查该 FlashMLA 二进制是否支持 `h_q=128` + `extra_kv_wait` 且单层耗时更优）；
     - **方案 B**：`(T/2, 1, 64, 576)`（`TP4` 内分两个 `TP2` 子组 `(0,1)` 和 `(2,3)`，每卡 `32×2=64` 头 0% 补零、`2×` KV 降载，通信只跨 2 卡）；
     - **方案 C**：`(T/4, 1, 64, 576)` 连续调两次（前 64 头 + 后 64 头，0% 补零、`4×` KV 降载）。
   - **决策门禁**：选定 `DS-V3.2` 实测单层净耗时最低的方案固化进 Stage 1–2（优先方案 A；若 `h_q=128` 不支持或比方案 B/C 慢，选更快的方案）。

---

### Stage 1：独立 SM90 P2P `All-to-All` CUDA 扩展开发与单测（预计 0.5 天）
**新建独立扩展目录**（不修改庞大的 `unified_kv_peer_fetch.cu`，编译仅需 ~8 秒）：
- `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/csrc/tp_mla_p2p_a2a/tp_mla_p2p_a2a.cu`
- `/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/csrc/tp_mla_p2p_a2a/setup.py`
- 编译产物安装至 `/dockerdata/ukv3m/venv_hk0118/lib/python3.12/site-packages/tp_mla_p2p_a2a*.so`（或直接放进树内 `vllm/v1/unified_kv/_tp_mla_p2p_a2a.so` 随代码树同步，**推荐放树内**以便 16 机零依赖 MD5 同步）。

#### 1.1 CUDA 核函数接口与设计要点
参考 `/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull_tp_idx_ext/tp_indexer_nvls_ag.cu` 的对称 IPC P2P 环：
- **核心数据结构（每卡 4-slot 对称 Ring Buffer，约 `4–8 MB/卡`）**：
  ```cpp
  constexpr int MLA_A2A_SLOTS = 4;
  constexpr int MLA_A2A_MAX_PEERS = 8;
  struct alignas(128) MlaA2aControl {
    unsigned long long step_ticket;              // GPU 侧原子自增，100% Full-Step CUDA Graph 安全
    uint32_t _pad0[30];
    uint32_t ready_seq[MLA_A2A_MAX_PEERS][32];   // peer p 写完发给本卡的数据后 st.release.sys
    uint32_t done_seq[MLA_A2A_MAX_PEERS][32];    // 本卡读完 peer p 数据后 st.release.sys
  };
  ```
- **两个核心 kernel（支持任意 `bf16` `D ∈ {576, 512}`，支持 `group_size ∈ {2, 4, 8}` 与非均匀分片）**：
  1. `p2p_mla_head_to_batch_bf16(src, dst, shard_starts, H_local, D, rank, world_size, local_ctrl, peer_ctrls, local_buf, peer_bufs, slot_stride_bytes, use_pdl)`
     - 输入 `src`：形状 `(T, H_local, D)`（支持 `stride(0) >= H_local * D` 非连续切片，直接兼容 `padded_q_target`）；
     - 输出 `dst`：形状 `(T_r, H_local * world_size, D)`（连续，直接 `view(T_r, 1, H_total, D)` 喂给 `flash_mla_with_kvcache`）；
     - Phase 1（P2P Push）：按 `int4`（16B 向量化）将 `src[shard_starts[p] : shard_starts[p+1], :, :]` 写入 `peer_bufs[p][slot][rank]`；本地 `p == rank` 直接拷入 `dst[:, rank*H_local : (rank+1)*H_local, :]`；`__threadfence_system()` 后发 `ready_seq`；
     - Phase 2（Local Gather）：等待 `ready_seq[p] >= step32`，将 `local_buf[slot][p]` 拷入 `dst[:, p*H_local : (p+1)*H_local, :]`，发 `done_seq`。
  2. `p2p_mla_batch_to_head_bf16(src, dst, shard_starts, H_local, D, rank, world_size, ...)`
     - 输入 `src`：形状 `(T_r, H_local * world_size, D)`（`flash_mla` 输出）；
     - 输出 `dst`：形状 `(T, H_local, D)`（直接写入 `result` 缓冲，支持 `dst.stride(0)` 步长）；
     - Phase 1 将 `src[:, p*H_local : (p+1)*H_local, :]` 推给 peer `p`；Phase 2 拼回 `dst[shard_starts[p] : shard_starts[p+1], :, :]`。
- **空分片安全**：当 `T_r == 0`（如 `T = 2, TP4` 的 rank `2, 3`）时，Phase 1/2 跳过数据拷贝但**仍严格执行 `ready_seq` / `done_seq` 握手**，杜绝死锁。
- **CUDA Graph 流控**：每次 kernel 入口由 thread 0 执行 `step = atomicAdd(&local_ctrl->step_ticket, 1ULL) + 1ULL`，当 `step > MLA_A2A_SLOTS` 时先等所有 peer `done_seq[p] >= step - MLA_A2A_SLOTS` 再写 `slot = step % MLA_A2A_SLOTS`；全层 80 次连续重放零 Host 同步。

#### 1.2 Stage 1 独立验收单测（在 `tmux` 中用 `torchrun --nproc_per_node=4` 跑通）
1. **Bitwise 精度单测**：覆盖 `world_size ∈ {2, 4}`、`T ∈ {2, 3, 4, 5, 7, 8, 12, 16, 20, 24, 31, 32, 48, 64}`、`H_local ∈ {16, 32}`、`D ∈ {576, 512}`，与 `torch.distributed.all_to_all_single` 参考实现 **bitwise 精确相等（0 ULP 误差）**；
2. **Full-Step CUDA Graph 压力单测**：在单张 CUDA Graph 内连续捕获 **80 次** `head_to_batch + batch_to_head`（模拟 40 层 PP0），连续重放 **2,000 次**（共 `160,000` 次 ring wrap），校验输出 bitwise 正确、无死锁；
3. **P2P 微基准**：实测 4×H20-3e 上 `T = 16 / 32, H_local = 16, D = 576` 单次延迟 **`≤ 6 µs`**（`H_local = 32` **`≤ 9 µs`**）。

---

### Stage 2：接入 UKV 解码主线（`kc1_glm_p16_dp4`）与端到端正确性验证（预计 0.5–1 天）

#### 2.1 代码修改清单（全部默认关闭，环境变量门控，保证向后 100% 兼容）
1. **新增 `vllm/v1/unified_kv/mla_batch_split.py`**：
   - 管理 P2P IPC 通道初始化（`ensure_mla_a2a_channel(tp_group, group_size=...)`，支持 `TP4` 全组或 `2×TP2` 子组，自动检测 P2P 可用性并回退 NCCL）；
   - 暴露 `head_to_batch_a2a(...)`、`batch_to_head_a2a(...)` 与预分配持久化工作缓冲（`q_a2a_buf`, `out_a2a_buf` 按 `(T_r, 1, H_group, 576/512)` 缓存，保证 CUDA Graph 捕获地址不变）。
2. **修改 `vllm/v1/unified_kv/config.py`**：
   - 新增开关（默认关闭）：
     - `UNIFIED_KV_MLA_BATCH_SPLIT=0|1`（总开关）
     - `UNIFIED_KV_MLA_BATCH_SPLIT_MIN_TOKENS=4`（低于该 token 数直接旁路，保护 `bs=1, 2` 极低截距零回归）
     - `UNIFIED_KV_MLA_BATCH_SPLIT_GROUP_SIZE=0`（`0` 自动匹配 Stage 0 最优：`GLM-5.1` 用 `4`，`DS-V3.2` 按 Stage 0 结果用 `4` 或 `2`）
     - `UNIFIED_KV_MLA_BATCH_SPLIT_P2P=1`（`1` 走自定义 SM90 P2P，`0` 走 NCCL 调试对照）
3. **修改 `vllm/v1/unified_kv/sparse_mla_split.py`**：
   - 在 `_finish()` 中（L2045–2228）：
     - 当 `mla_batch_split` 激活且 `T >= min_tokens` 时：
       - **捕获前**：在 `ensure_mla_a2a_channel()` 确保 P2P 通道就绪；若 `T_r > 0`，按 `(T_r, H_group, K, device, extra_K)` 预初始化 `_shared_sched_meta`（避免图捕获期间分配）；
       - **在 `segment()` 内部**：
         1. `io.pre()` 产出 `q` 后，**跳过 `self._padded_q(q)` 的零填充拷贝**（`q` 直接作为 `head_to_batch_a2a` 输入）；
         2. `join_nvls_p2p_bcast(q.device.index)` 后执行 `head_to_batch_a2a(q, q_a2a)`；
         3. 若 `T_r > 0`：调用 `self._attend_single(q_a2a, local_cache, local_indices[tok_start:tok_end], local_lengths[tok_start:tok_end], staging, prepared.remote_indices[tok_start:tok_end], remote_lengths[tok_start:tok_end], single_wait, out_a2a)`（及非 `single_wait` fallback 分支同步切分）；
         4. 执行 `batch_to_head_a2a(out_a2a, result)`；
         5. `tokbuf_fill` 与 `io.post(result)` 保持原样不变；
     - **Full-Step Graph 兼容性检查**：确认 `FullStepUKVGraphManager`（`full_step_graph.py`）与 `LayoutGraphCache` 捕获时：
       - 预初始化阶段不落入捕获流；
       - `q_a2a` / `out_a2a` 为稳定地址静态缓冲；
       - 没有任何隐式 Host 同步或动态张量分配（检查启动日志确认 `Full-Step Graph` 命中率 `100%`、`0` fallback）。
4. **同步检查 `vllm/v1/attention/backends/mla/flashmla_sparse.py`**：
   - 核对 `forward_mqa_fused` / `unified_kv_decode_q_target`（L1319–1495），确保 `io.pre()` 写入的 `q` 缓冲地址与 `sparse_mla_split.py` 传入 `head_to_batch_a2a` 的 `q` 一致（若 `q` 原本是 `(T, 64, 576)` 的切片视图，确保传入正确 `stride(0)` 或改为连续 `(T, H_local, 576)`）。

#### 2.2 Stage 2 正确性与离线定批 ITL 验收门禁（1 组 16 卡 / 1P1D 上先验）
1. **精度门禁（必须 100% 通过后方可进 Stage 3）**：
   - 分别对 **`GLM-5.1`（78L, 196K, MTP=1）** 与 **`DeepSeek-V3.2`（61L, 160K, MTP=1）** 启动 `1P1D` UKV `TP4`（开 `UNIFIED_KV_MLA_BATCH_SPLIT=1`）：
     - 短 QA / 数学题输出确定性校验（`temperature=0` 与开关关闭基线逐 token 对齐，或 `accept_len` 一致）；
     - 多并发（`bs = 1, 4, 8, 16`）长上下文 Needle-in-a-Haystack Recall **`100%`** 通过；
     - 检查日志确认：`Full-Step Graph` 捕获与重放正常（无 `fell back to non-in-graph wait`）、`FSG=100%`、`0` CUDA error、`0` hang。
2. **离线定批 / 短跑 A/B 性能门禁（开 vs 关 `UNIFIED_KV_MLA_BATCH_SPLIT`）**：
   - **`DeepSeek-V3.2` 定批（或 `P80` 600s 短跑）**：
     - `bs = 1..2`：`ITL` 零回归（`±0.1 ms`）；
     - `P80`（\(B_{\text{per-D}} \approx 14\)）：中位 `ITL` 实测下降 **`≥ 1.5 ms`**（目标从 `22.3 ms` 压至 **`≤ 20.5 ms`**，冲刺 `≤ 20.0 ms`）；
   - **`GLM-5.1` 定批（或 `P48 / P56` 600s 短跑）**：
     - `bs = 1..2`：`ITL` 零回归（`±0.1 ms`）；
     - `P48 / P56`（\(B_{\text{per-D}} \approx 9\text{–}10.5\)）：中位 `ITL` 实测下降 **`≥ 1.2 ms`**（目标 `P48` 从 `21.4 ms` 压至 **`≤ 20.0 ms`**，`P56` 从 `22.7 ms` 压至 **`≤ 21.0 ms`**）。
   - **Fail-Fast 检查**：若短跑净收益 `< 1.0 ms`，立即抓 3 秒 `torch.profiler` 核查：
     - `p2p_mla_*_bf16` 核实际耗时（是否误回退到 NCCL 或 P2P 未打通）；
     - `flash_mla_with_kvcache` 核实际耗时是否如期下降；
     - `tokbuf_fill` 或 `single_wait` 是否掩盖了注意力缩短收益。

---

### Stage 3：全集群同步与 `DS-V3.2` + `GLM-5.1` 全量 32 卡复测（预计 2–2.5 小时）

1. **全 16 机代码与 `.so` 严格同步**：
   - 将修改的 Python 文件 + 编译好的 `_tp_mla_p2p_a2a.so` 同步到 4 组 32 卡集群的全部 16 台 H20-3e 节点，并跑全节点 MD5 一致性校验（100% match）。
2. **新增 `Opt v2 (WS-1A)` 统一启动脚本**（不覆盖原 `opt_v1` 产物，新 Tag 为 `*_opt_v2_bsmla`）：
   - `run_dsv32_isl135k_ukv_opt_v2_bsmla_point.sh`（在 `run_dsv32_isl135k_ukv_opt_v1_point.sh` 基础上仅追加 `--extra-d-env` 中的 `UNIFIED_KV_MLA_BATCH_SPLIT=1 UNIFIED_KV_MLA_BATCH_SPLIT_MIN_TOKENS=4 UNIFIED_KV_MLA_BATCH_SPLIT_P2P=1`，以及 Stage 0 确定的 `GROUP_SIZE`）；
   - `run_glm51_isl149k_ukv_opt_v2_bsmla_point.sh`（同上，基于 `run_glm51_isl149k_ukv_opt_v1_point.sh`）。
3. **4 组 32 卡集群并行压测排期**（每点 `Warmup + 1800s + 600s` 约 45–50 分钟，全部在独立 `tmux` 会话执行，严格复用与 `Opt v1` 相同的语料、随机种子与 `drop_caches` 流程）：
   - **Wave 1（4 组并行，~50 min）**：`DeepSeek-V3.2` — **`P48`、`P64`、`P80`、`P96`**
   - **Wave 2（4 组并行，~50 min）**：`DeepSeek-V3.2` **`P32`** + `GLM-5.1` — **`P40`、`P48`、`P56`**
   - **Wave 3（2 组并行，~50 min）**：`GLM-5.1` — **`P32`、`P64`**
   *(总耗时仅 ~2.5 小时即可全部补齐 10 个满时长 `1800s + 600s` 点！)*
4. **每点必查硬门控**：
   - `status == completed`、`errs == 0`、`preemptions == 0`、`accept_len` 与 `Base DP8 / Opt v1` 严格对齐（`±0.02`）、`Full-Step Graph` 无回退。

---

### Stage 4：数据汇总、图表重绘与论文验证（预计 0.5 小时）

1. **生成 `Opt v2 (WS-1A)` 统一汇总 JSON**（`analyze_12n.py` 口径，含 `full [0, 1800)s` 与 `steady [900, 1800)s`）：
   - `combined_5sla_metrics_p32_p48_p64_p80_p96_opt_v2_bsmla.json`（`DS-V3.2`）
   - `combined_5sla_metrics_p32_to_p64_opt_v2_bsmla.json`（`GLM-5.1`）
2. **重绘全套论文主图（沿用 *Aegaeon* 极简 ACM/SOSP 风格，300 DPI PNG + Type-42 PDF）**：
   - **主图 1**：`fig_paper_fig1_goodput_3models.{png,pdf}`（`DS-V3.2 Opt v2` + `GLM-5.1 Opt v2` + `Mistral-4 Opt v1`，统一 **`25 ms / 15 s`** 或对比 `20 ms / 15 s`）；
   - **图 2（关键验收图！）**：`fig_paper_fig2_decode_pareto_3models.{png,pdf}`（`Throughput vs. Median ITL` 及 `P90 ITL` 核查）——验证：
     - **`DS-V3.2`**：蓝线（`UKV Opt v2`）中高并发段整体左移 **`2–3 ms`**，**彻底消除与 `vLLM Base` 橙线的交叉点**，全程稳居左上方；
     - **`GLM-5.1`**：蓝线（`UKV Opt v2`）整体左移 **`1.5–2.5 ms`**，与 `HiSparse` 绿线拉开 **`5–6 ms`** 显著带隙，且 `P48` 拉进 `≤ 20 ms` 区间；
   - **图 3（Sensitivity）**：重绘 `0.75× / 1.0× / 1.25× / 1.5× basic`（`basic = 25 ms / 15 s`）缩放敏感性网格；
   - **Ablation 专项表**：对比 `UKV Opt v1` vs `UKV Opt v2 (+WS-1A)` 的 `Median/P90 ITL`、纯解码 `ITL ≤ 20 ms` Goodput（剥离 TTFT）与 `Full-Step Graph` 耗时拆解。
3. **归档最终报告**：产出 `pd_dsv4_run/REPORT_ws1a_batch_split_mla_dsv32_glm51_20261202.md`。

---

## 3. 新 Session 一键启动指令

在新对话中直接发送以下提示词即可全自动推进：
> 请阅读 `pd_dsv4_run/PLAN_ws1a_ukv_batch_split_mla_and_dsv32_glm51_rebench_20261202.md`，严格按 Stage 0 → Stage 1 → Stage 2 → Stage 3 → Stage 4 的顺序推进：先完成 Stage 0 的 `FlashMLA_Sparse` `h_q=128` 实测摸底与 Stage 1 的独立 SM90 P2P `All-to-All` 核单测，再接入 `kc1_glm_p16_dp4` 通过精度与短跑 ITL 门禁，最后在 4 组 32 卡集群上并行复测 `DeepSeek-V3.2 (P32–P96)` 与 `GLM-5.1 (P32–P64)` 并重绘论文图 1 与图 2。
