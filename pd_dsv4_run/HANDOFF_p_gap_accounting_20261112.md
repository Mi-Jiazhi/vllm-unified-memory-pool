# UKV 的 P 与原生：实测记录与已证伪清单（2026-11-12）

## 0. 这份文件怎么用

**本文件只记录两样东西：实测数字（§2，每个数都标了来源文件、代码树、机器、命令），
和已经被证伪的结论（§5，8 条，含为什么死）。**

因果解释一条都没留。原因写在 §5：11-11 到 11-12 这两天我给出过 7 条「差距是因为 X」的解释，
**全部被后续实测推翻**，其中 5 条的错法是同一个——把几个没按时间加权的比例相加去凑那个待解释的数。
所以这份文件里凡是没有「来源」一栏的说法，都不要引用。

本文件的前一版（同名）写满了这类解释，已整体作废。

---

## 1. 环境记录

### 1.1 代码树：三棵都没有 git 元数据，只能用内容指纹标定

指纹算法（可复现）：

```bash
cd <tree> && find vllm -name '*.py' -type f | sort | xargs md5sum | md5sum | cut -c1-12
```

| 树 | 位置（机器） | 指纹 | py 文件数 | 哪些测量用它 |
| --- | --- | --- | ---: | --- |
| `hg7`（UKV） | `28.12.27.241:/dockerdata/ukv3m/agentx_repro/trees/hg7` | `9cd531485c54` | 2135 | §2.1 的 UKV 两臂、§2.4 |
| `vllm_main_ab`（原生，**无 MTP**） | `28.12.27.241:/dockerdata/vllm_main_ab` | `3daee04389c4` | 2143 | §2.1 的原生臂 |
| `vllm_main_ab12`（原生，**带 MTP**） | `28.12.27.241:/dockerdata/vllm_main_ab12` | `437db97511d6` | 2143 | §2.2 的原生吞吐基线 |
| `kc1`（UKV） | `.241:…/agentx_repro/trees/kc1` | `790e7592a2c4` | 2133 | §2.2 的 `ukvkc1` / `ukvkc2` |
| `hk1`（UKV） | `.241:…/agentx_repro/trees/hk1` | `67f29d675050` | 2132 | §1.2 组间可比性用的 `ukvfair` / `ukvfairhalo2` |
| 当前工作仓库 | 本机 `/dockerdata/vllm-unified-memory-pool` | `c2332d517462` | 2131 | 分支 `unified_kv_deepseekV4_flash`，HEAD `d91328a160`，工作区 88 个未提交改动 |

**三个必须知道的树差异（都是实测的文件级比对）：**

1. **两棵原生树只差 4 个文件**，而且正好就是投机解码相关的：

   `vllm/config/speculative.py`、`vllm/models/deepseek_v4/nvidia/mtp.py`、
    `vllm/v1/worker/gpu/model_runner.py`、`vllm/v1/worker/gpu/pp_utils.py`。
    即 `vllm_main_ab12` = `vllm_main_ab` + MTP 支持，**除 MTP 外无差异**。
2. `hg7` 相对当前 HEAD：**4 个文件只在 hg7 有**

   （`v1/core/sched/ukv_req_trace.py`、`v1/unified_kv/ctrl_channel.py`、
    `v1/unified_kv/step_report.py`、`v1/worker/side_rpc.py`），**38 个文件内容不同**
    （分布：`v1/worker` 4、`v1/core` 4、`models/deepseek_v4/common/ops` 4、
    `kv_connector/v1/nixl` 4、其余 1~2 个一处）。
3. ⚠️ **本机** `/dockerdata/ppbubble_val/tree_frozen_hg7` **不是跑的那棵树**：

   指纹 `bdf6be752cc9`、1978 个 py 文件，对不上远端 hg7 的 `9cd531485c54` / 2135。
    **引用代码请用远端那份，或按指纹自行核对。**

### 1.2 机器

| 组 | 机器 | 用在哪 |
| --- | --- | --- |
| S（对 s2） | `28.12.27.241`（PP stage 0）+ `28.12.27.103`（PP stage 1），各 8×H20-3e，**78 个 SM/卡** | §2.1 全部三臂、§2.4 |
| S（四对） | `.241 .103 .130.9 .24.230` 等 8 台 | §2.2 的 UKV kc1/kc2/hg7 |
| R（四对） | `28.12.128.59 .129.54 .129.189 .24.137 .25.24 .129.138 .128.93 .130.4` | §2.2 的原生基线与 UKV bopt2/fair |

组间可比性：同树 hk1、同配置下组 S（`ukvfairhalo2` 2,451）比组 R（`ukvfair` 2,265）**快 8%**。
所以跨组比较时组 S 不吃亏，但 §2.2 里原生与 kc1/kc2 是**跨组**比的，这一点必须随数字一起引用。

### 1.3 原始数据位置（全部已镜像到本机，绝对路径）

| 数据 | 本机绝对路径 | 远端原件 |
| --- | --- | --- |
| 原生单请求 prefill（无 MTP） | `/dockerdata/ppbubble_val/ctb/native_ref/H_smoke_p16/` | `.241:/dockerdata/ukv3m/agentx_repro/runs12n/main4_smoke/hyb_N/H_smoke_p16` |
| UKV 单请求 prefill，预留=4 | `/dockerdata/ppbubble_val/ctb/remote/runs/t1_s2_prof/` | `.241:…/runs4p4d/t1_s2_prof` |
| UKV 单请求 prefill，预留=0 | `/dockerdata/ppbubble_val/ctb/remote/runs/t2_s2_nocut/` | `.241:…/runs4p4d/t2_s2_nocut` |
| 原生四对 p256 吞吐基线 | `/dockerdata/ppbubble_val/ctb/native_ref/E8m_4p4d_b_p256/`（82 MB） | — |
| UKV 四对 p256 各轮 | `/dockerdata/ppbubble_val/ctb/remote/runs/ukv{b,bopt,bopt2,fair,fairhalo2,kc1,kc2,hg7}_p256/` | — |
| P 侧逐 kernel trace（8 个 rank） | `/dockerdata/ppbubble_val/ctb/remote/runs/t1_s2_prof/traces/*.pt.trace.json.gz` | — |

每个运行目录里最权威的配置证据是 **捕获的启动环境**，不是脚本默认值：
原生为 `parts/env_p*_r*.sh`，UKV 单对为 `p128/ukv_store_p128/env_b.sh`，
UKV 四对为 `pair_*/p*/*/env_b.sh`。

---

## 2. 实测数字

### 2.1 单请求纯 prefill（零负载、零复用、串行）

**口径**：请求直连 P，`max_tokens=1`，不带 KV 传输参数，所以请求耗时 = prefill 耗时。
prompt 是全新随机 token（`BENCH_SEED` 默认 1234，三臂同种子），因此**前缀复用为零**。
每个形状先 warmup 1 次（JIT 编译不计），再冷测 3 次取中位数。

三臂的共同配置（均从各自 `env_*.sh` 与引擎日志核对过）：
**同两台机器**（.241 + .103）、**PP2×TP4**、`max_num_batched_tokens=8192`、
P 显存占用 0.92、专家层后端 `auto` 实际落到 **Marlin**、P 均 `enforce_eager`。

| prompt | 原生（无 MTP） | UKV 预留=4 | UKV 预留=0 |
| --- | ---: | ---: | ---: |
| 16K | **5.043 s** (±0.15%) | **5.398 s** (±0.19%) | **7.505 s** (±0.11%) |
| 64K | **15.908 s** (±0.36%) | **16.984 s** (±0.05%) | **23.706 s** (±0.05%) |
| 128K | **31.652 s** (±0.19%) | **33.902 s** (±0.28%) | **47.397 s** (±0.22%) |
| 64K 前缀 + 6K 新 | 2.959 s | 3.271 s | 4.522 s |

来源文件（三份都可直接 `cat`）：

```
/dockerdata/ppbubble_val/ctb/native_ref/H_smoke_p16/chunk_bench.json
/dockerdata/ppbubble_val/ctb/remote/runs/t1_s2_prof/chunk_bench.json
/dockerdata/ppbubble_val/ctb/remote/runs/t2_s2_nocut/p128/ukv_store_p128/chunk_bench.json
```

派生比值（只是上表相除）：

- UKV 预留=4 对 原生：**+7.05% / +6.77% / +7.11%**（16K / 64K / 128K）
- UKV 预留=0 对 预留=4：**+39.0% / +39.6% / +39.8%**
- 跑间波动 0.05~0.36%，远小于上述差异。

**三臂之间已知的、未被消除的差异（引用上表时必须一起引用）：**

| | 原生臂 | UKV 两臂 |
| --- | --- | --- |
| 树 | `vllm_main_ab` (`3daee04389c4`) | `hg7` (`9cd531485c54`) |
| 投机解码 | **无**（引擎自报 `speculative_config=None`） | **有**（`num_speculative_tokens: 2`） |
| 运行日期 | 2026-11-05 20:02 | 11-11 / 11-12 |

所以 **+7.05~7.11% 这个数里混着「我们多一层 MTP 草稿层」**。
原生之所以没开，不是取舍：那是 11-05 为 12 节点布局比较跑的一轮冒烟（`label: H_smoke`），
恰好是盘上唯一一份原生单请求 prefill 计时数据。**同配置下的差距尚未测量。**

预留生效性核验（否则这组 A/B 无意义）：
预留=4 臂的 12 个 worker 都打印 `total_sms=78 reserve=4` 与 `cublasSetSmCountTarget(70)`、
`cublaslt_carveout=8`；预留=0 臂**无该打印**，与
`diag_smcut/sitecustomize.py:137` 的 `if _RESERVE > 0:` 短路一致。

```bash
grep -ohE 'total_sms=[0-9]+ reserve=[0-9]+|cublasSetSmCountTarget\([0-9]+\)' \
  /dockerdata/ppbubble_val/ctb/remote/runs/t1_s2_prof/prefill*.log | sort | uniq -c
```

### 2.2 四对 p256 端到端吞吐

**口径**：客户端 AIPerf 报告的输出 tok/s，窗口按客户端时间轴取。
**窗口必须一致**——原生在这一轮里越跑越快，混用窗口会放大差距。

| 运行               | 组   | 树                       | `[300,1800)` s | `[900,2700)` s   |
| ---------------- | --- | ----------------------- | -------------: | ---------------: |
| 原生 E8m 4P4D p256 | R   | `vllm_main_ab12`（带 MTP） | **2,698**      | **3,018**        |
| `ukvkc1_p256`    | S   | `kc1` (`790e7592a2c4`) | 2,419（−10.3%）  | 2,567（−14.9%）    |
| `ukvkc2_p256`    | S   | `kc1`，**与上行同配置重跑** | 2,402（−11.0%）  | 2,533（−16.1%）    |
| `ukvbopt2_p256`  | R   | —                       | —              | **3,087（+2.3%）** |

⚠️ **`ukvkc1` 与 `ukvkc2` 是同一配置连跑两遍，不是两个不同的改动。** 同树 `kc1`
（指纹 `790e7592a2c4`，2133 个 py）、同模式 `common_mtp_burst_fairhalokc.env`，
四对的 `env_b.sh` **逐字相同**（`diff` 全过），只差开跑时间（11-10 12:57 与 14:42）。
名字里的 1/2 是第一次/第二次。**所以这两行的差值就是跑间噪声的量度**：
输出 tok/s 只差 1.3%，但**每请求实际算的 token 差 11%**（6.23K 对 5.61K）——
后者跑间漂移很大，**任何单轮的该数值都不能单独用来下结论**。

**原生基线与 UKV 都开着 MTP**（原生 `parts/env_p0_r0.sh` 有 `MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2`，
P 日志自报 `num_speculative_tokens': 2`）。所以 §2.1 里那个 MTP 混杂**不影响本表**。

`ukvbopt2` 比原生快，它与「公平基线」线的唯一差别（同机对照）：

```
UKV_P_NO_EP=1                                 # P 的专家层改 TP 切分
UKV_P_EXTRA_ARGS += --moe-backend humming     # P 的专家层换 Humming
VLLM_HUMMING_INPUT_QUANT_CONFIG=.../w4a8_input.json   # 数值 W4A16 -> W4A8
VLLM_HUMMING_MOE_RESERVED_SMS=4
```

这些被「公平基线」刻意排除，理由写在 `scripts3m/common_mtp_burst_fair.env` 的注释里：
原生的 P 也走 Marlin W4A16 + EP。**所以 kc1/kc2 用 fair 线对比原生是正确的口径**，
而 bopt2 的 3,087 回答的是另一个问题（上线能跑多快）；它的 W4A8 质量评测**尚未做**。

### 2.3 显存层前缀复用：单变量 A/B

同树、同一对机器、单对运行，只改 `UNIFIED_KV_RESIDENT_PAGE_RATIO`：

| 运行目录 | 常驻比例 | 显存命中 | store 命中 | 要现算 | 输出 tok/s | P 每秒算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `remote/runs/c1_s0_kcr10` | 1.0 | **43.8K** | 48.9K | **5.06K** | 635 | 3,761 |
| `remote/runs/c5_s2_kc` | 0.4 | **0.0K** | 93.5K | **5.19K** | **659** | **3,875** |

显存命中从每请求 43.8K token 掉到 0，**要现算只多 2.6%，吞吐反而高 3.8%**。

两个命中率的分母不同，**不能直接比**（源码已核）：
`Prefix cache hit rate` 分母是整个 prompt（`vllm/v1/core/kv_cache_manager.py:278`），
`External prefix cache hit rate` 分母是扣掉显存命中后的剩余
（`vllm/v1/core/sched/scheduler.py:1036`）。总复用 = `X + (1−X)·Y`。按此折算：

| | 显存 | store | 总复用 | 要现算 |
| --- | ---: | ---: | ---: | ---: |
| 原生 P0 / P1 / P2 / P3 | 25.4 / 38.0 / 19.7 / 16.3% | 91.9 / 89.5 / 94.5 / 93.6% | 93.96 / 93.49 / 95.58 / 94.64% | 6.04 / 6.51 / 4.42 / 5.36% |
| `ukvkc1` / `ukvkc2` | 1.5 / ≈0% | 93.4 / 93.7% | 93.50 / 93.70% | 6.50 / 6.30% |

**UKV 的 6.30~6.50% 落在原生四台自己的区间（4.42~6.51%）之内。**

该指标是**每引擎最近 1000 个请求的滑动窗口**（`vllm/v1/metrics/loggers.py:109` 的
`CachingMetrics()`，默认 `max_recent_requests=1000`，见 `vllm/v1/metrics/stats.py:42`），
一台 P 约 0.7 req/s ⇒ 窗口约 24 分钟。**只有收尾值是稳态**，中途任何时刻的值不可引用。

### 2.4 prefill 显卡时间按 kernel 家族分布

来源：`t1_s2_prof/traces` 的 8 个 rank trace，12 个 8192-token 满步。
stage 0 四张卡平均，`busy/tok = 232.9 us`：

| kernel 家族 | us/tok | 占 prefill 时间 | 被告知有多少 SM | 由谁设置 |
| --- | ---: | ---: | ---: | --- |
| 专家层 Marlin | 103.84 | **44.6%** | 74 | `smcut_shim.so`（`SMCUT_MARLIN_RESERVE`） |
| DeepGEMM 稠密 | 29.42 | 12.6% | 74 | `deep_gemm.set_num_sms(78-4)` |
| **cuBLASLt（nvjet）** | 7.96 | **3.4%** | **70** | `cublasSetSmCountTarget(78-2*4)` |
| DSA 索引器 | 11.60 | 5.0% | 74 | 垫片改写 `num_compute_units` |
| NCCL AllReduce | 37.50 | 16.1% | 78（没人告知） | — |
| 稀疏注意力 | 27.65 | 11.9% | 78（没人告知） | — |
| 其他 | 14.92 | 6.4% | 78（没人告知） | — |

stage 1 的分布几乎相同（`busy/tok = 228.4 us`，Marlin 43.6%、cuBLASLt 3.4%）。

**这些占比是实测。但不要把它们换算成「损失百分比」**——那需要假设「kernel 耗时与 SM 数成反比」，
而线程块是按轮铺到 SM 上的，是台阶不是斜坡（例：网格 740 个块时，74 个 SM 要 10 轮，
78 个 SM 是 9.49 轮也还是 10 轮，从 74 加到 78 一分钱不省）。
**该假设未验证，用它算出来的数不是测量**（见 §5 第 8 条）。

一个由此得到的、确定的负结论：被扣双倍的只有 cuBLASLt 那 3.4%，
所以把 `SMCUT_CUBLAS_FACTOR` 从 2 改成 1 的收益上限约 **0.2%**，低于 0.05~0.36% 的噪声地板的量级，
**不值得跑**。

另：`SMCUT_RESERVE` / `SMCUT_CUBLAS_FACTOR` 都是**我们自己的诊断垫片**里的变量
（`28.12.27.241:/dockerdata/ukv3m/agentx_repro/diag_smcut/sitecustomize.py`，11-02 写，
仓库里没有这个目录）。cuBLAS 的接口只收一个 SM 数，**没有「倍数」这个概念**；
倍数 2 是垫片第 26 行的硬编码默认值，依据写在它的 docstring 里（那些 kernel 按 2 个线程块一组
发射，占掉一个 SM 会连带废掉搭档），**该依据未在本硬件上验证**。

仓库自带的另一条 carveout 路径 `LSERVE_TORCH_COMPILE_SM_CARVEOUT`
（`vllm/compilation/sm_carveout.py:145`）在这些运行里是空挡：未设置，且只在 torch.compile
期间生效，而 P 是 eager。

---

## 3. 复现命令

### 3.1 单请求 prefill 的三臂（§2.1）

UKV 两臂（远端 `.241` 驱动，B 侧 `.103` 自动带起）：

```bash
S="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
   -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
R=/dockerdata/ukv3m/agentx_repro/runs4p4d/<新目录名>

# 预留=4 用 common_pprof_kcprobeasrsaps2if4prof.env
# 预留=0 用 common_pprof_kcprobeasrsaps2if4profnocut.env
$S root@28.12.27.241 "mkdir -p $R && cd /dockerdata/ukv3m/agentx_repro/scripts3m && \
  (setsid nohup env UKV_TREE_NAME=hg7 \
     UKV_MODE_ENV=common_pprof_kcprobeasrsaps2if4profnocut.env \
     bash pair_up.sh pair_s2.env $R $R/STOP > $R.log 2>&1 < /dev/null &)"

# 等 $R/p128/ukv_store_p128/READY 出现（约 5 分钟），然后：
$S root@28.12.27.241 "cd /dockerdata/ukv3m/agentx_repro/scripts3m && \
  P_URL=http://127.0.0.1:8100 CASE_DIR=$R/p128/ukv_store_p128 \
  /dockerdata/ukv3m/venv/bin/python bench_prefill_chunk.py"

$S root@28.12.27.241 "touch $R/STOP"     # 收尾，不 touch 会一直占着两台机器
```

`pair_up.sh` 自带 store / MPS / proxy 的起停，**不需要手工 mps-reset**。
`pair_up.sh <pair>.env <run_dir> <stop_file>` 的 case 是 `128:0`——
第二个数字是 AgentX 负载秒数，0 即完全不发负载。

env 文件（`common_pprof_kcprobeasrsaps2if4profnocut.env`，md5 `db632f0b15cc1c8b9abc52c02344ed8e`，
三处一致）：本机 `/dockerdata/ppbubble_val/ctb/scripts3m_S/`，
远端两台 `/dockerdata/ukv3m/agentx_repro/scripts3m/`。它只在上游链末尾追加一行：

```sh
export UKV_EXTRA_ENV="$UKV_EXTRA_ENV SMCUT_RESERVE=0 SMCUT_MARLIN_RESERVE=0"
```

原生臂的启动命令**没有现成的单实例配方**：§2.1 那一臂是 11-05 由 12 节点编排器
（`scripts12n/run_case_12n.py`，`MAIN_STACK=1` 走 `scripts12n/start_main.sh`）顺带跑出来的，
不是单独起的。要重测原生单请求 prefill（例如补上 MTP 以消除 §2.1 的混杂），
**需要先把** `scripts12n` **的单实例保持模式摸出来**，这一步尚未做。

### 3.2 留痕

两次单请求 prefill 实验的完整命令、参数逐项解释与结果，都在
`/dockerdata/vllm-unified-memory-pool/history_command`，搜 `t1_s2_prof` 与
`2026-11-12 00:42:49`。

---

## 4. 分析脚本

全部在 `/dockerdata/ppbubble_val/ctb/`，用
`/dockerdata/vllm-unified-memory-pool/.venv/bin/python` 跑（不要用系统 python）。
大多接受**一个或多个运行目录**作为位置参数。

| 脚本                    | 调用                                                        | 输出什么                                   |
| --------------------- | --------------------------------------------------------- | -------------------------------------- |
| `gapcmp/smtax.py`     | `smtax.py <trace 目录>`                                     | §2.4 那张表（按 kernel 家族的时间占比与被告知的 SM 数）   |
| `torch_steps.py`      | `torch_steps.py <一个 trace.json.gz> --by-kernel --top 200` | 单 rank 的逐 kernel us/tok 与分类小计          |
| `gapcmp/decomp.py`    | `decomp.py <run_dir> [...]`                               | 同窗口拆账：输出 tok/s = P 每秒算 ÷ 每请求实算 × 每请求输出 |
| `gapcmp/matched2.py`  | `matched2.py <run_dir> [...]`                             | **按完成顺序**对齐会话进度后比较                     |
| `gapcmp/intrinsic.py` | `intrinsic.py <run_dir> [...]`                            | 工作负载「必算下界」对实际算的                        |
| `gapcmp/hitsplit.py`  | `hitsplit.py <run_dir> <窗口起点秒>`                           | 两个命中率按分母折算后的总复用（§2.3 下表）               |
| `gapcmp/where.py`     | `where.py <run_dir> <窗口起点秒>`                              | 逐请求按「首轮/续轮/分叉/变短」拆计算量                  |
| `gapcmp/phases.py`    | `phases.py <run_dir> <pair 名>`                            | 按运行阶段（启动+冒烟 / 预热 / 正式）比较分段前向耗时         |
| `gapcmp/stagework.py` | `stagework.py <run_dir> [...]`                            | 按 PP 段的满步前向时间与不均衡度                     |
| `gapcmp/gapsplit.py`  | `gapsplit.py <run_dir> [...]`                             | 把显卡空隙分成「等主机」与「等上游」，按段                  |
| `gapcmp/rankkern.py`  | `rankkern.py <trace 目录>`                                  | 逐 rank 的头部 kernel 耗时                   |
| `gapcmp/kerncount.py` | `kerncount.py <trace 目录>`                                 | 逐 rank 的 kernel **调用次数**（必须和耗时一起看）     |
| `gapcmp/storeops.py`  | `storeops.py <run_dir> [...]`                             | store 读写字节与池子占用                        |
| `gapcmp/sizetail.py`  | —                                                         | **作废**，见 §5 第 6 条                      |

`decomp.py` 的口径已核对：在 UKV 上与逐请求 trace 的 token 数比值 1.00~1.03，
在原生上与 Prometheus 的 `prompt_tokens_by_source{local_compute}` 差 4% 以内。

---

## 5. 已证伪的结论（不要重新推导）

| # | 曾经的说法 | 实测结果 | 错因 |
| --- | --- | --- | --- |
| 1 | PP 层切分 `[31,30]` 不均 8.4% 是我们比原生多付的，改 `30,31` 可拿 2.4% | 原生同为 PP2×TP4、**同样没设** `VLLM_PP_LAYER_PARTITION`、同样带 MTP ⇒ 这是**共有**的，不构成差距 | 没查原生配置就归因 |
| 2 | 层切分不均 + stage 0 等主机「加起来正好覆盖 7%」 | §2.1 的串行单请求里流水线是空的、等主机只 8.7 ms，这两项都不存在，**7% 照样全部出现** | 凑到目标数就停 |
| 3 | SM 预留花掉 4~5%（后改口 10.3%） | §2.1：把预留关掉**慢 39~40%**。预留是补偿而非成本；那 4 个 SM 无论如何都不可用 | 把 `4÷78` 的算术当成测量 |
| 4 | 「稠密 70/78 + Marlin 74/78 混合约 7%，与实测严丝合缝」 | §2.4：被扣双倍的只有 3.4% 的时间；且该换算本身建立在未验证的假设上（见第 8 条） | 没按时间加权 |
| 5 | 把 `SMCUT_CUBLAS_FACTOR` 改成 1 可拿 4~5% | §2.4：收益上限约 **0.2%**，低于噪声地板量级 | 没先算收益上限 |
| 6 | 子任务首轮的跨会话复用可省回 20% 的 P 计算量 | `gapcmp/sizetail.py` 用 `min(自身 prompt, 父 prompt)` 当共享前缀上界；实测子任务自身 prompt 中位 3.7K 对父 143K（比值中位 0.05，78% 低于 0.2），该上界无效 | 上界假设未检验 |
| 7 | 原生没开 MTP（故我们多付这一层） | §2.2：**原生吞吐基线开着** MTP。没开的是 11-05 另一轮冒烟，我拿它当对照却未声明 | 混用了两个不同的运行 |
| 8 | SM 税 3.7%（本文件前一版当作实测给出） | 时间占比是实测，但换算成「税」用了「耗时与 SM 数成反比」这一**未验证**假设；线程块按轮铺开是台阶函数，真值可能显著更低甚至为 0 | 把模型输出当测量 |

另外三条在 11-11 已撤回、不要重做的：
原生保留间隔的数值我前后改口三次，最终从运行目录捕获的 env 确认**这一轮原生是 2048**
（`native_ref/E8m_4p4d_b_p256/parts/env_p*.sh` 八个进程一致；16384 只是脚本未设时的默认值）；
「62% 的导出丢掉尾部 = 损失」已撤回（按步写是开着的，`phase=step` 出现 9,410 次，
98.6% 的请求其最后一个保存点落在 prompt 末尾 4096 以内）；
「71 次缓存被清」已撤回（真正清缓存只有 1 次，在 burst 窗口之前；其余是滑动窗口稀释）。

---

## 6. 仍然未知

明确标注：以下全部**没有**实测支撑。

1. **同配置下单请求 prefill 的真实差距。** §2.1 的 +7.05~7.11% 混着 MTP。

   要消除需要把原生臂补上 MTP 重测（`vllm_main_ab12` 这棵树就是为此存在的），
    前置工作是摸出 `scripts12n` 的单实例保持模式（§3.1 末尾）。
2. **常驻取数 CTA 到底占掉多少性能。** 无法直接测：`UNIFIED_KV_PEER_FETCH=0`

   被配置拒绝（`vllm/v1/unified_kv/config.py:656`，
    "pool conservation requires UNIFIED_KV_PEER_FETCH=1"），即它是容量收益的地基，不可关。
    可间接测的方向是减少 CTA 数（4→2），前置工作是补 1/2/4 个 CTA 的取数带宽曲线
    （现有数据只有 4 个 CTA 时 119 GB/s 这一个点）。
3. **满载窗口 `[900,2700)` 实测 −15~16%，比 §2.1 的单请求差距 ×（每请求实算的增量）

   乘出来的 −10.6~13.1% 还差 2~3 个点。** 这 2~3 点落在串行单请求测不到的地方
    （满载下 stage 0 等主机从 8.7 ms/步涨到 93 ms/步、四台 P 排队不均 1~3%），
    但没有任何单变量验证。
4. **MTP 在这个负载里是否划算。** P 每请求要算 5.25K token，D 每请求只生成约 883 个；

   MTP 的成本记在 P（瓶颈）、收益落在 D。净值未算过。对原生与 UKV 同样适用。
5. `ukvbopt2` **那套 W4A8 的输出质量。** `RESULTS_ukv_p_side_opt2_20261109.md` §0

   写明上线前建议做质量评测，尚未做。

---

## 7. 方法学（这两天真正交过学费的）

1. **出任何「因为 X」的结论之前，先去量基线有没有 X。** §5 第 1、7 条都是这么错的。
2. **把几个比例相加去凑待解释的数，是拟合不是归因。** §5 第 2、4 条。

   做法上的对策：先算「这一项占总时间多少」，再谈它的影响。
3. **区分「实测」与「模型算出来的」，并在文档里分栏写。** §5 第 3、8 条。

   `4÷78`、`total/told−1` 这类都是模型。
4. **提优化之前先算收益上限。** §5 第 5 条花了一次往返才发现上限是 0.2%。
5. **引用任何命中率/占用率之前，grep 出算它的源码确认分母和窗口。** §2.3。
6. **配置证据只认运行目录里捕获的 env**（`parts/env_*.sh`、`*/env_b.sh`），不认脚本默认值。
7. **代码树没有 git 时必须留内容指纹**，否则半天后就说不清测的是哪份（§1.1 第 3 条就是这么发现

   本机镜像对不上远端的）。
8. **零负载探针测不了需要并发才出现的东西**：串行发请求时 PP 流水线从不填满，

   测流水线平衡必须保持 ≥3~4 个请求在飞。
