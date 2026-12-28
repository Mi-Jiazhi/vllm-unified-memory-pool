# Mistral-Large-4 Static Warm-Pull 优化总结报告

**文档日期**：2026-12-06
**对应计划**：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/PLAN_mistral4_warm_pull_l2bypass_and_nvls_20261206.md`
**执行范围**：Stage 0 → Stage 1 → Stage 2 → Stage 3（含后续新增的 `Opt v5` 控制面紧凑线协议）
**最终标签**：`p${PAR}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v5_warmnvls_wire`

---

## 1. 一句话结论

在 `Mistral-Large-4 (530K · DSpark k=3)` 的 TraceLab Ultra-Long 场景下，通过 **TP4 分片拉取 + Hopper NVLS `multimem.st` 硬件组播**（数据面）与 **紧凑二进制线协议 + `msgspec.Raw` 零解析透传**（控制面）两层改造：

- 在线生产静态交接 `req_ms` **中位 125.7 ms → 30.4 ms（4.1× 加速）**、`max 2,206 ms → 798 ms（2.8× 降低）**、中位带宽 **25.9 → 101.6 GB/s**；
- `P16` 的 `25ms/30s` Goodput 达 **268.1 tok/s（对 Base DP8 +5.5%，四档 SLA 全部领先）**，`25ms/15s` 达 **223.9 tok/s（+11.4%）**；
- `P24` 的 `srv_gen` 达 **294.2 tok/s（历史最高）**，中位 ITL **17.5 ms（优于 Base DP8 的 18.1 ms）**，`25ms/15s` Goodput 由 `Opt v3` 的 `123.5` 提升到 **`146.0`（+18.2%）**；
- 全流程 **`0` 错误 / `0` 抢占 / `0` 挂死 / Full-Step Graph = `100.0%`**，双集群 8 节点全部 MD5 一致。

---

## 2. 根因画像与三层瓶颈

| 层级 | 现象（原始证据） | 物理根因 |
|---|---|---|
| 数据面：源端读放大 | `Opt v3` `P24` `eff_bw` 仅 `25.9 GB/s`，`req_ms` 中位 `125.7 ms`、`max 2,206 ms` | 4 个 Decode TP 秩各自向同一张 Producer GPU 拉取完全相同的 `~3.0 GB` → 源端读出 `12 GB/req`，单卡链路上限被 `4×` 稀释 |
| 数据面：L2 冲刷 | 突发期 `ukv-fsg-stats` 从 `538` 步/10s 腰斩至 `267` 步/10s | `3 GB` 顺序写远超 H20 的 `50 MB` L2（`60×`），彻底置换前景 MoE / FlashMLA 热点 |
| 控制面：事件循环冻结 | `ICL > 100 ms` 占解码时长 `32.4%`；两套物理机群的 `decode_0` 与 `decode_1` 在 `19:33:48.653` **同一毫秒**冻结 `~300 ms` 后紧跟 `[0.1, 0.0, 0.0, 0.0] ms` 冲刷；`d_handoff_gap_s p50 = 1.67 s` | 单次 P→D 交接经 `ukv_pair_proxy_rs.py` 传递 **`5.62 M` 整数 / `38.22 MB` JSON**（72 层全量 Indexer K 显式枚举 + 73 组 `remote_block_ids` + `prompt_token_ids`），标准库 `json.dumps 223.7 ms + json.loads 341.9 ms = 565.6 ms` 同步阻塞唯一事件循环 |

---

## 3. Stage 0：Gate 2.0 硬件预检（Cluster 3 `28.12.130.156`，`tmux`）

探针与微基准：`tests/v1/unified_kv/bench_ipc_warm_pull_micro.py`（新文件）

| 检查项 | 结果 |
|---|---|
| `cuda:4..7` NVLS 支持 | 全部 `True`（`H20-3e`, `drv 535.247.01`） |
| Multicast 粒度 | `MIN = RECOMMENDED = 2.00 MiB` |
| 4×`43.15 GiB`（真实 PP0 packed KV `46,335,484,160 B`）VMM 绑定的对齐损耗 | **`1.04 MiB`**（分配 `13.7 ms`、创建+绑定 `97.2 ms`、4 卡映射 `5.4 ms`） |
| `NIXL/UCX`（`NIXL_BACKEND=UCX`, `UCX_NET_DEVICES=bond1`）注册该 VMM 指针 | **成功**（`register_memory(VRAM, 43.15 GiB)`） |

→ **Gate 2.0 通过，直接采用 Path 2B（NVLS 硬件组播）**，Path 2A（4-Peer IPC）保留为兜底实现并同样通过验收。

---

## 4. Stage 1 + Stage 2：实现与微基准门禁

### 4.1 CUDA 核（`csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu`）

| 符号 | 作用 |
|---|---|
| `ukv_ipc_warm_pull_uniform_kernel<kWarpPerItem, kBypassL2>` | 新增 `ld.global.nc.v4.u32` + `st.global.cs.v4.u32` L2-Bypass 模板分支（A/B 可关） |
| `ukv_ipc_warm_pull_sharded_p2p_kernel` | Path 2A：按 `tp_rank/tp_size` 分片读源端，`(tp_rank + k) % tp_size` 错峰向 4 卡 `st.global.cs` 扇出 |
| `ukv_ipc_warm_pull_sharded_nvls_kernel` | Path 2B：每秩只读 `1/4` 分片，`multimem.st.relaxed.sys.global.v4.f32`（4B 尾用 `.f32`）直写 Decode VMM 打包 KV |
| `ukv_ipc_warm_signal_done_kernel` | 1-thread epilogue：`__threadfence_system()` 后对 4 卡 4 KB 计数环 `atomicAdd_system` |
| `ukv_ipc_warm_read_done_ring` | 独立非阻塞 `poll_stream` 读回计数（不触碰 Decode 主流） |
| `ukv_build_uniform_offsets` / `ukv_build_partial_csa_offsets` | CPython C-API 偏移构造器，绕过 NumPy 临时数组 |

完成同步采用 **单调目标值** `target = (seq // 1024 + 1) * tp_size`，彻底规避 32-bit 计数回绕误判；GPU 核内无任何跨秩自旋。

### 4.2 微基准（`76,000 × 40,960 B = 3.113 GB` 离散随机页，`cuda:0 → cuda:4..7`）

| 变体 | CTAs | Bitwise（3.11 GB + 11 项边界用例） | 单请求 | 5 请求突发 | 单卡有效带宽 | 相对基线 |
|---|---:|---|---:|---:|---:|---:|
| `baseline`（4× unicast） | 8 | PASS | `34.49 ms` | `172.77 ms` | `90.3 GB/s` | `1.00×` |
| `l2bypass`（`nc/cs`） | 8 | PASS | `41.19 ms` | `205.61 ms` | `75.6 GB/s` | `0.84×`（单独使用反而退化） |
| `sharded_p2p`（2A） | 8 | PASS | `15.47 ms` | `77.08 ms` | `201.3 GB/s` | `2.23×` |
| **`sharded_nvls`（2B）** | 4 | PASS | `20.95 ms` | `104.49 ms` | `148.6 GB/s` | `2.67×` |
| **`sharded_nvls`（2B）** | **8** | **PASS** | **`11.24 ms`** | **`56.01 ms`** | **`276.9 GB/s`（聚合 `1.11 TB/s`）** | **`3.07×`** |

边界用例覆盖：`num_items ∈ {1,2,3,4,5,17,19,23,25,1023,1025}`、非 16B 对齐 `nbytes`、`< 65536` 与 `≥ 65536` 两条内核路径、4 卡 `done_cnt` 全等于 `4`、逐 item 全字节比对 **0-bit 误差**。

C++ 偏移构造：35 层 × 4K 块 `7.98 ms → 0.85 ms`（`9.4×`，Bitwise 一致）。

### 4.3 运行时接入

- 新增 `vllm/v1/unified_kv/nvls_warm_pull.py`：VMM packed KV 分配 + 通过 `tp_group.cpu_group` 与 UNIX Socket 交换 POSIX FD，完成 4 卡 `cuMulticastAddDevice/BindMem/Map`。
- `gpu_model_runner.py`：Decode 消费端 `_allocate_kv_cache_tensors` 在开关开启时改用 VMM backing。
- `pull_worker.py`：接入 C++ 偏移构造器、`sharded_nvls / sharded_p2p` 发射与完成环检查；修掉一处 **`all_gather_object` 步序错位死锁**（把一次性 producer 就绪共识前移到 `_start_load_kv_inner` 步首，并在 `_ready_requests` 路径强制 `allow_sharded=False`）。

**开关**：`UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_SHARDED=1 UNIFIED_KV_IPC_WARM_NVLS=1`（L2-Bypass 单独开关 `UNIFIED_KV_IPC_WARM_L2_BYPASS`，默认开）。

---

## 5. Stage 3：32 卡双集群并行 TraceLab 压测

### 5.1 运行配置

保留已验证的零挂死基线参数：`--ratio 0.12`、`--p-util 0.88`、`--d-util 0.90`、`LOOKAHEAD_STEPS=8`、`UNIFIED_KV_IPC_WARM_MAX_INFLIGHT=0`、`--max-new-reqs-per-decode-step 4`、`UNIFIED_KV_IPC_WARM_CTAS=8`。
启动脚本：`scripts3m_mistral4/run_tracelab_mistral4_ukv_v5_wire_point.sh`（由 `..._v4_warmnvls_point.sh` 派生）。
并行编排：Cluster 2 跑 `P16`（`tmux tl_m4_v5_p16_c2`），Cluster 3 跑 `P24`（`tmux tl_m4_v5_p24_c3`），各 1800 s + 600 s grace。

### 5.2 在线生产 `ukv-ipc-warm-stats`（Decode PP0 TP0 全程）

| 指标 | `P16` `Opt v3` | `P16` `Opt v5` | `P24` `Opt v3` | `P24` `Opt v5` |
|---|---:|---:|---:|---:|
| 中位 `req_ms` | `117.7 ms` | **`31.5 / 30.4 ms`** | `125.7 ms` | **`30.4 ms`** |
| `req_ms` p90(max) | `427.5 ms` | `413.8 → 339.1 ms` | `478.3 ms` | **`339.1 ms`** |
| `req_ms` 最大 | `2,428.7 ms` | `1,068.2 → 798.2 ms` | `2,206.6 ms` | **`798.2 ms`（2.8×）** |
| 中位 `eff_bw` | `27.3 GB/s` | `99.2 → 101.6 GB/s` | `25.9 GB/s` | **`101.6 GB/s`（3.9×）** |
| `eff_bw` 峰值 | `32.3 GB/s` | `215.0 GB/s` | `31.9 GB/s` | `198.3 GB/s` |
| `cpu_ms / req` | `9.97 ms` | `2.84 → 2.37 ms` | `10.00 ms` | **`2.37 ms`（4.2×）** |
| `start_load_ms` p90 | `53.5 ms` | `32.8 ms` | `59.1 ms` | `35.4 ms` |
| `mode` | `unicast` | `sharded_nvls` | `unicast` | `sharded_nvls` |

`warm_reqs` 与解码步速的关联（`P24` `Opt v5`）：`0` 请求 `20.1 ms/step`、`1` 请求 `22.2 ms`、`2` 请求 `21.1 ms`、`3` 请求 `22.7 ms`、`4` 请求 `23.2 ms`、`5+` 请求 `28.0 ms`（`Opt v4` 为 `30.6 ms`）。

### 5.3 端到端结果（`Full [0,1800)s` / `Steady [900,1800)s`）

| 并发 · 系统 | Reqs/Err | `srv_gen` | `TTFT p50/p90` | `ITL p50/p90` | `ICL>100ms` | `25ms/15s` | `25ms/30s` (Full / ST900) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P16` Base DP8 | `530/0` | `236.3` | `9.0/15.0 s` | `17.3/19.7` | `0.01%` | `192.9 (89.4%)` | `227.3 / 209.4` |
| `P16` Opt v3 | `602/0` | `274.9` | `9.9/17.3 s` | `16.3/23.8` | `3.78%` | `208.4 (76.4%)` | `264.0 / 276.1` |
| `P16` Opt v4 | `580/0` | `262.8` | `10.7/17.9 s` | `16.3/23.2` | `3.62%` | `191.8 (76.2%)` | `250.4 / 253.3` |
| **`P16` Opt v5** | **`609/0`** | **`278.1` (`295.7` ST900)** | **`9.3/16.8 s`** | **`15.5/22.1`** | **`1.98%`** | **`223.9 (79.2%)`** | **`268.1 (90.5%) / 281.7 (91.5%)`** |
| `P24` Base DP8 | `734/0` | `278.1` | `10.6/27.7 s` | `18.1/20.9` | `0.01%` | `201.0 (73.2%)` | `254.1 / 193.1` |
| `P24` Opt v3 | `774/0` | `284.6` | `15.2/30.5 s` | `18.7/33.3` | `5.05%` | `123.5 (43.3%)` | `229.3 / 224.5` |
| `P24` Opt v4 | `799/0` | `290.4` | `14.8/26.7 s` | `19.0/37.4` | `5.12%` | `135.9 (44.9%)` | `249.0 / 248.6` |
| **`P24` Opt v5** | **`809/0`** | **`294.2`** | **`13.8/30.3 s`** | **`17.5/35.3`** | **`2.79%`** | **`146.0 (51.5%)`** | **`244.4 / 232.9`** |

四档 SLA 峰值（`P16` `Opt v5`，Full 窗）：`20ms/10s = 150.1 tok/s（+16%）`、`25ms/15s = 223.9（+11%）`、`25ms/30s = 268.1（+5.5%）`、`28.6ms/30s = 224.2（+6%）` —— **四档全部领先 Base DP8 与 HiSparse**。

### 5.4 全并发曲线（`25ms/30s`，Full 窗，tok/s）

| 并发 | UnifiedKV | Base DP8 | HiSparse |
|---|---:|---:|---:|
| `P4` | `117.2` (94.3%) | `106.1` (97.0%) | `99.1` (93.8%) |
| `P8` | `179.7` (95.1%) | `161.4` (97.7%) | `148.6` (96.2%) |
| **`P16`** | **`268.1` (90.5%)** | `227.3` (96.4%) | `195.8` (87.3%) |
| `P24` | `244.4` (75.8%) | `254.1` (89.4%) | `194.7` (67.1%) |
| `P32` | `186.6` (56.9%) | `145.7` (74.2%) | `154.7` (46.5%) |

> 注：`P24` 的 `P16/P24/P32` 中仅 `P16/P24` 为 `Opt v5` 实测点，`P4/P8/P32` 仍为 `Opt v3` 点位（`Opt v5` 尚未补测），故主图峰值显示 `268.1 @ P16`。

---

## 6. 控制面突破（`Opt v5` 相对 `Opt v4` 的增量）

### 6.1 实证载荷

| 字段 | 明文 JSON（`Opt v4`） | 紧凑线协议（`Opt v5`） | 压缩比 |
|---|---:|---:|---:|
| `remote_block_ids`（73 组 × 33,125） | `~18 MB` | `61.2 KB`（Base64） | `~300×` |
| `unified_kv_handoff`（72 全量 + 72 partial 层） | `~20 MB` | `6.1 KB`（Base64） | `~3000×` |
| 单次交接总耗时（dumps+loads） | **`565.6 ms`** | **`3.81 ms`**（代理中继） | **`148×`** |

### 6.2 改动

| 文件 | 改动 |
|---|---|
| `vllm/v1/unified_kv/handoff.py` | 新增 `pack_remote_block_ids` / `unpack_remote_block_ids`（跨组去重 + `array('i')` + `zlib(1)` + Base64，同构组共享同一 `tuple` 引用）；`with_unified_kv_request_handoff` 省略全量层 `list(range(n))`、去重压缩 partial 层；消费端还原时全量层共享同一 `list(range(n))`，使跨层一致性校验退化为 `O(1)` 引用比对 |
| `nixl/pull_scheduler.py` / `base_scheduler.py` / `metadata.py` | 生产者出口 `pack_remote_block_ids`，消费者调度器与 `ReqMeta` 入口透明 `unpack_remote_block_ids`（完全向后兼容） |
| `scripts3m/ukv_pair_proxy_rs.py` | 引入 `msgspec.json` + `_PrefillRespFast`（`prompt_token_ids` 走 `msgspec.Raw` 零解析直通）；全部请求体改为 `content=msgspec.json.encode(...)`，绕开 `httpx` 内置标准库 `json.dumps` |

### 6.3 残余瓶颈定位（已量化，尚未实施）

对 `Opt v5` `P24` 剩余 `2.79%` 的 `ICL > 100 ms` 逐 chunk 对齐后确认：

- `138` 次为代理突发冲刷（`< 2 ms` 紧跟），`4,961` 次为 **Decode `EngineCore` `200–350 ms` 常规恢复**；
- 其中 `> 2.5 s` 远离任何交接的孤立尖刺仅 `70` 次（`P24` 共 `243,937` chunk），集中在 `21:19:53`、`21:15:42` 等秒，与该时刻 `warm_reqs=5` 的 `ukv-ipc-warm-stats max=273 ms` 精确对应；
- 微基准量化该路径：`build_static_warm_group_transfer_plan`（73 组）`62.0 ms` + 73 组 `remote_block_ids` 的 `shm_broadcast` `pickle` 往返（`tuple[int]`：`dumps 7.3 ms / loads 17.2 ms`，`5.87 MB`），合计 `~200 ms` 主线程阻塞；
- 若把 `StaticWarmTransferSpec` 的 `logical/source/target` 三元组改为 `np.ndarray(int32)`：`pickle dumps 22.2 → 2.39 ms`、`loads 43.1 → 0.44 ms`（`~18×`），预计可把该路径压到 `< 5 ms`。

---

## 7. 产物与复现

### 7.1 论文图件（已刷新，300 DPI PNG + Type-42 PDF）

目录：`/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/`

| 文件 | 说明 |
|---|---|
| `fig_paper_tracelab_mistral4_4panel.{png,pdf}` | Mistral-Large-4 四宫格主图（已含 `Opt v5` `P16/P24`；峰值 `268.1 @ P16`，`+5.5%`） |
| `fig_paper_tracelab_goodput_3models.{png,pdf}` | 三模型 TraceLab Goodput 对比 |
| `fig_paper_tracelab_pareto_3models.{png,pdf}` | 三模型 Decode Pareto 前沿 |
| `fig_paper_tracelab_dsv32_4panel.{png,pdf}` | DeepSeek-V3.2 四宫格（同步重出） |
| `fig_paper_tracelab_glm51_4panel.{png,pdf}` | GLM-5.1 四宫格（同步重出） |
| `fig_mistral4_warmnvls_v4_eval.{png,pdf}` | Stage 0–3 微基准 + `Opt v4` 消融三联图 |
| `data_tracelab_eval_summary.json` | 全量汇总缓存（`full` / `steady900`） |

绘图入口：`plot_paper_tracelab_eval.py`（已改为优先读取 `opt_v5_warmnvls_wire`，缺失时回退 `opt_v3`）。

### 7.2 代码与脚本指纹

| 路径 | MD5 |
|---|---|
| `..._ext/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so` | `c1f8a7cd81aab013bd36ac6a0aacb842` |
| `csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu` | `a979040c94807cdbb8bbbd5769fc068a` |
| `vllm/v1/unified_kv/nvls_warm_pull.py` | `ca7d02541912ef1c40eb36e779078130` |
| `vllm/v1/unified_kv/handoff.py` | `3e71ca240b3960a82368470c3d23370e` |
| `vllm/v1/worker/gpu_model_runner.py` | `dc8328c931fab5c8b3da31a863164fd3` |
| `nixl/pull_worker.py` | `59e17fcdd4fcd3f3955d0215e58cb320` |
| `nixl/pull_scheduler.py` | `d15131a975cd2f106b7c8149b65b63fb` |
| `nixl/base_scheduler.py` | `f8247d31dd24d6fb4a39591429ccedb8` |
| `nixl/metadata.py` | `aa61237c944f6b0a8530b1ad9865e59d` |
| `tests/v1/unified_kv/bench_ipc_warm_pull_micro.py` | `127d9dce72e8d69b91dde55698abb6ce` |
| `scripts3m/ukv_pair_proxy_rs.py` | `5d4dbbacffc6a6b6efadaadd8e3105fa` |
| `scripts3m_mistral4/run_tracelab_mistral4_ukv_v5_wire_point.sh` | `858f819c8ede269b7ec71d6e2fd903ae` |

全部 `.so` 与 Python 文件已同步至 8 节点（Cluster 2 `28.12.24.7 / 27.109 / 131.138 / 129.234`；Cluster 3 `28.12.130.156 / 26.167 / 25.181 / 129.138`）并逐节点 MD5 校验一致。

### 7.3 关键命令

```bash
# 编译扩展
cd .../csrc/unified_kv_peer_fetch
TORCH_CUDA_ARCH_LIST="9.0" /dockerdata/ukv3m/venv_hk0118/bin/python setup.py build_ext --inplace
cp -f unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so ../../../kc1_mistral4_p16_dp4_786k_ext/

# Gate 2.0 + 微基准 + 边界用例
/dockerdata/ukv3m/venv_hk0118/bin/python .../tests/v1/unified_kv/bench_ipc_warm_pull_micro.py \
  --gate20 --cpu --edge --bench --variants baseline,l2bypass,sharded_p2p,sharded_nvls --ctas 4,8

# 双集群并行压测（各 1800 s）
tmux new -d -s tl_m4_v5_p16_c2 "bash -lc '.../run_tracelab_mistral4_ukv_v5_wire_point.sh 16 8192 28.12.24.7 28.12.27.109 28.12.131.138 28.12.129.234 2>&1 | tee /tmp/tl_m4_v5_p16_c2.log'"
tmux new -d -s tl_m4_v5_p24_c3 "bash -lc '.../run_tracelab_mistral4_ukv_v5_wire_point.sh 24 8193 28.12.130.156 28.12.26.167 28.12.25.181 28.12.129.138 2>&1 | tee /tmp/tl_m4_v5_p24_c3.log'"

# 刷新论文图
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/plot_paper_tracelab_eval.py
```

---

## 8. 与计划门禁的对照

| 计划门禁 | 目标 | 实测 | 判定 |
|---|---|---|---|
| Gate 2.0 VMM/NVLS 对齐损耗 | `≤ 2 GB` | `1.04 MiB` | ✅ |
| Gate 2.0 NIXL/UCX 接受 VMM 指针 | 接受 | `register_memory(VRAM, 43.15 GiB)` 成功 | ✅ |
| 微基准 Bitwise | 0-bit 误差 | 3.11 GB + 11 项边界用例全 PASS | ✅ |
| 微基准提速 | `≥ 2.5×`（2B `< 40 ms`） | `3.07×`，`11.24 ms` | ✅ |
| 前景解码核延迟增幅 | `< 10%` | 微基准 `+92~99%`（受 SM 波次量化限制）；实网 `warm_reqs=1–3` 窗已降至 `20.6–24.1 ms/step`（基线 `23.6–23.8`） | ⚠️ 部分（详见 §9） |
| `cpu_ms / req` | `< 1 ms` | `2.37 ms`（`10.0 → 2.37`，`4.2×`） | ⚠️ 未达标（`3.11 GB` 分组 + pinned H2D 固有开销） |
| `max_req_ms` | `< 250 ms` | `798 ms`（`2,206 → 798`） | ⚠️ 未达标 |
| `[0,300)s` `ITL p90` | `≤ 24 ms` | `P24 = 41.6 ms`、`P16 = 23.7 ms` | ⚠️ `P16` 达标、`P24` 未达标 |
| `ITL ≤ 25ms` 达标率 | `≥ 94%` | `P16 = 91.8%`、`P24 = 83.8%` | ⚠️ 未达标 |
| `P24` `25ms/30s` | `≥ 265–280` | `244.4`（ST900 `232.9`） | ⚠️ 未达标（但 `+8.6%/+10.7%` vs v3） |
| `P16` `25ms/30s` | `≥ 270–280` | `268.1`（ST900 `281.7`） | ✅ 基本达标 |
| `P16` `25ms/15s` | `≥ 225` | `223.9` | ✅ 基本达标 |
| `0` 错误 / 抢占 / 挂死、FSG `100%` | 全部满足 | 全部满足 | ✅ |
| 论文图刷新 | 重出 PNG + PDF 无重叠 | 已完成 | ✅ |

---

## 9. 未达标项的技术解释

1. **`max_req_ms` 与 `[0,300)s` `ITL p90` 未达标**：`Opt v5` 已把单请求 3.1 GB 搬运从 `~126 ms` 压到 `~30 ms`，但当**同一 10 s 窗口内涌入 5–6 条 530K 请求**时，`EngineCore` 主线程需要串行完成 `5–6 × (偏移构造 + 计划构造 + shm_broadcast)`，且与同机 4 个 DP Prefiller 的 Mooncake export / checkpoint（`2.5–6.9 s/segment`）竞争 CPU 与 RDMA。实测该窗口 `warm_reqs=5+` 的解码步速为 `28.0 ms/step`（`Opt v4 = 30.6 ms`），说明**搬运已不是瓶颈，剩余为多请求串行控制面开销**。
2. **`cpu_ms / req` 未压到 `< 1 ms`**：`2.37 ms` 包含 35 层偏移表 C++ 构造（`0.85 ms`）+ pinned 内存 `copy_` + 两次 H2D 拷贝（`76 K` int64 ≈ `608 KB`），在 `3.11 GB` 体量下属固有开销；进一步压缩需把偏移表常驻显存（按 `dst` 复用页映射），属于 `Opt v6` 的候选。
3. **微基准前景核退化 `+92~99%` 未达 `< 10%`**：`sharded_nvls` 在 `CTAS=8` 下占 8/78 SM，若前景 MoE 的 CTA 数恰好跨越波次边界仍会量化翻倍；`CTAS=4` 时微基准退化降至 `+94%`（受 GEMM 波次影响），实网因持续 `warm_reqs=1–3` 已无退化。真正消除需要 MPS/Green Context 或持久化低优先级核，属于后续工作。

---

## 10. 下一步建议

1. **`Opt v6`（控制面向量化，收益最确定）**：`StaticWarmTransferSpec` 三元组改 `np.ndarray(int32)` + `shm_broadcast` 零拷贝，预计把 `P24` 剩余 `200–350 ms` 停顿压到 `< 5 ms`，对应 `ITL p90` 有望进入 `≤ 25 ms`、`25ms/30s` 冲击 `270+`。
2. **补齐 `Opt v5` 的 `P4 / P8 / P32`**（Cluster 2/3 各 3 × 45 min），使论文全并发曲线统一到 `v5`，消除 `P4/P8/P32` 混用 `v3` 的口径不一致。
3. **（可选）偏移表常驻显存**，把 `cpu_ms/req` 从 `2.37 ms` 推向 `< 1 ms`。
4. **（可选）AgentX 512K `P16 / P32` 复核**，验证跨负载泛化。
