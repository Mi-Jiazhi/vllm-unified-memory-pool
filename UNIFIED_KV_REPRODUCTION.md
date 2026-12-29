# UnifiedKV / UnifiedSparse：分支索引与论文实验复现手册

复现实验要同时固定**运行源码、启动参数、回放输入和统计窗口**。只切换到一个名字相近的分支，
可能跑出另一版系统；只重画已经汇总的曲线，也不能验证原始测量。本手册把这两件事分开。

**基准日期：2026-12-29。** 分支清单按 `origin` 的 58 个真实分支核对，排除符号引用 `origin/HEAD`。
依据是本地 12 月 3 日的论文草稿、随后更新的实验报告、当前绘图程序和归档运行目录。
草稿不是终稿，图号和系统名有过调整；以下用**实验主题、图件名、数据目录和 tag** 对齐。
凡属补充实验或只有近似入口的项目，单独标明，不推断它已经进入终稿。

## 从哪里开始

- **只复核一个数字**：先看[统计口径与 GLM P40 样例](#metrics)。有归档即可，不需要 GPU。
- **从空机器重跑**：按[获取代码与环境](#setup)、[工作负载](#inputs)、[安全启动](#launch)准备。
  先完成一个 [AgentX 单点](#agentx)，校验无误再扫全矩阵。
- **按图找脚本**：[论文图件导航](#figures)、[TraceLab](#tracelab)、[动机与容量](#motivation)、
  [缓存、传输及内核消融](#ablation)、[LEASH 与 KV-Balanced](#leash)、[历史及补充实验](#extra)。
- **按分支找实现**：[全部分支及用途](#branches)、[部署树与扩展](#trees)。
- **准备交接**：[哪些材料仍需单独保存](#handoff)。尤其注意只存在于 `/tmp` 的微基准。

<a id="figures"></a>

## 1. 论文图件导航

下文的 `E` 编号是本手册的索引，不是投稿 PDF 中的 Figure 编号。脚本名链接指向开发分支；
启动脚本通常在另一个分支，需要先恢复。已生成的 PDF/PNG 可以查看，但不能代替原始输入。

### 1.1 主要图件

- **E1 · GLM 128K 容量墙和每卡吞吐**：草稿 `motivation_128k_v2_with_muted_curves.pdf`。
  [固定 BS 扫描](#fixed)的四条实测曲线加 TP8 外推；最终美化脚本不在两个快照中。
- **E2 · 本地 KV 占用与背压**：GLM 149K 的
  [P40 三联图](pd_dsv4_run/plot_paper_glm51_p40_kv_backpressure_3panel.py)
  → `fig_paper_glm51_p40_kv_backpressure_3panel.pdf`；[池组成与本地时间线](#occupancy)。
  草稿中 V4-Pro 的同类图不是这组 GLM 测量。
- **E3 · 互联带宽是否适合按需取回**：
  [GLM 互联图](pd_dsv4_run/plot_paper_fig5_glm51_interconnect.py)
  → `fig_glm51_asymmetric_offloading_motivation.pdf`；[实测与拟合条件](#interconnect)。
- **E4 · 三模型端到端 Goodput**：
  [绘图入口](pd_dsv4_run/plot_paper_fig1_goodput_3models.py)
  → `fig_paper_fig1_goodput_3models.pdf`。用 [AgentX 四系统矩阵](#agentx)，
  [重算图件输入](#recompute)。Mistral 的首字预算是 **30 秒**，不是 15 秒。
- **E5 · 延迟和吞吐的 Pareto 前沿**：
  [绘图入口](pd_dsv4_run/plot_paper_fig2_decode_pareto_3models.py)
  → `fig_paper_fig2_decode_pareto_3models.pdf`。沿用 E4，但这张图只画 UKV、Base、HiSparse。
- **E6 · SLO 敏感性**：[GLM 四档](pd_dsv4_run/plot_paper_fig3_slo_scale_glm51.py)
  → `fig_paper_fig3_slo_scale_glm51.pdf`；[Mistral 四档](pd_dsv4_run/plot_paper_fig3_mistral4_slo_scale_1x4.py)
  和[三模型五档](pd_dsv4_run/plot_paper_slo_scale_5x3_basic25ms15s.py)的基准并不相同。
  复用逐请求导出即可，不必为每个阈值重跑 GPU。
- **E7 · 跨工作负载泛化**：[TraceLab 绘图入口](pd_dsv4_run/plot_paper_tracelab_eval.py)
  → `fig_paper_tracelab_{goodput_3models,pareto_3models,dsv32_4panel,glm51_4panel,mistral4_4panel}.pdf`。
  [32 卡重跑](#tracelab)中 Mistral 取 **v7**。
- **E8 · 页缓存与 token buffer 消融**：
  [三联图](pd_dsv4_run/plot_paper_glm51_149k_cache_ablation_3panel.py)
  → `fig_glm51_149k_cache_ablation_20261204.pdf`；[双机、4 条长提示](#cache)。
- **E9 · NVLS 与 HiSparse 传输开销**：
  [传输对比](pd_dsv4_run/plot_ukv_vs_hisparse_transfer.py) → `fig_ukv_vs_hisparse_transfer_20261204.pdf`；
  [NVLS 消融](pd_dsv4_run/plot_ukv_nvls_micro_ablation.py) → `fig_ukv_nvls_micro_ablation_20261204.pdf`。
  [微基准、临时文件和固定参数](#transfer)。
- **E10 · 非对称部署与调度**：[GLM 仿真和真机](pd_dsv4_run/plot_paper_leash_3p2d_validation.py)
  → `fig_paper_leash_3p2d_validation_20261205.pdf`；
  [Mistral 40 卡对照](pd_dsv4_run/plot_paper_leash_mistral4_512k_20261207.py)
  → `figures_leash_3p2d/fig_paper_leash_m4_*.pdf`。见 [3P2D 复现](#leash)。

### 1.2 怎样辨认旧图

同一图号有多套程序。旧的 [DS 单模型](pd_dsv4_run/plot_paper_dsv32_isl135k.py)、
[两模型端到端](pd_dsv4_run/plot_paper_fig1_e2e_2models.py)、
[3×3](pd_dsv4_run/plot_paper_fig1_3x3_slo_grid.py) 和 [5×3 固定档](pd_dsv4_run/plot_paper_fig1_5x3_slo_grid.py)
分别消费早期 `combined_*` 或 `data_{3x3,5x3}_slo_grid_full1800.json`。
它们不是 E4/E6 的同义入口。旧[绘图规范](pd_dsv4_run/SPEC_paper_eval_figures_and_sla_goodput_20261201.md)
里有 `steady900` 和严格 90% 口径；以目标图实际读取的窗口为准。
系统架构、页布局或算法示意图不产生 benchmark 点，没有对应的压测命令。

<a id="setup"></a>

## 2. 从空环境恢复

### 2.1 两份分别固定的 checkout

- [开发与报告快照 `228139734a84`](https://github.com/Mi-Jiazhi/vllm-unified-memory-pool/tree/228139734a841d94e057ea7f1a289c7fa6a819b7)
  提供 `pd_dsv4_run/`、论文图、分析、历史报告。**GitHub 默认分支为 `lserve`**，普通 `git clone` 不会自动选对。
- [运行源码快照 `7089cf8a5983`](https://github.com/Mi-Jiazhi/vllm-unified-memory-pool/tree/7089cf8a598315963c53c1e26e77166460f23846)
  提供 `restore.py`、`build_extensions.py`、`payload/`、`environment/`、`manifest.json`。
  其[根 README](https://github.com/Mi-Jiazhi/vllm-unified-memory-pool/blob/7089cf8a598315963c53c1e26e77166460f23846/README.md)
  和本分支的 [README_UNIFIED_KV.md](README_UNIFIED_KV.md) 用途不同。`common/` 是去重基线，不是可直接运行的系统。

以下是在**新目录**执行的 Bash 示例。已有环境只做版本检查，不要覆盖旧实验目录。原始脚本大量写死
`/dockerdata`，建议在新容器里将下方 `OUT` 映射为 `/dockerdata`，在各节点保持同样路径。

```bash
URL=https://github.com/Mi-Jiazhi/vllm-unified-memory-pool.git
OUT="$HOME/ukv-restored-20261229"
SNAP="$HOME/ukv-repro-20261229"
git clone --single-branch -b repro/ukv3m-20261229 "$URL" "$SNAP"
git -C "$SNAP" switch --detach 7089cf8a598315963c53c1e26e77166460f23846
cd "$SNAP"
uv venv --python 3.12 .venv
.venv/bin/python restore.py --list
.venv/bin/python restore.py --dest "$OUT" \
  --tree kc1_glm_p16_dp4 --tree kc1_glm_p16_dp4_leash \
  --tree kc1_mistral4_p16_dp4_786k --tree kc1_mistral4_p16_dp4_786k_leash \
  --tree hisparse_pp_pull --tree hisparse_pp_pull_tp_idx
git clone --single-branch -b unified_kv_deepseekV4_flash "$URL" "$OUT/vllm-unified-memory-pool"
git -C "$OUT/vllm-unified-memory-pool" switch --detach 228139734a841d94e057ea7f1a289c7fa6a819b7
git clone --single-branch -b worktree/qwen38-hisparse "$URL" "$OUT/vllm_qwen38_hisparse"
git -C "$OUT/vllm_qwen38_hisparse" switch --detach 439d7c79d2
```

不指定 `--tree` 可恢复所有 38 个变体。`--dest` 必须不存在。上述命令只恢复 HiSparse **覆盖文件**；
如已准备好对应的 HiSparse 安装包，首次 `restore.py` 时追加
`--hisparse-package /path/to/site-packages/vllm`，否则先准备基线再在另一新目录还原。
校验通过只表示源文件、相对路径和可执行位正确，不代表 CUDA 扩展已生成。

<a id="trees"></a>

### 2.2 分支不等于部署树

为了隔离实验，过去将文件复制到独立目录，再用 `PYTHONPATH` 指定副本与扩展。
例如 [LEASH 方案 WP2](pd_dsv4_run/PLAN_leash_3p2d_mistral4_512k_20261206.md)
要求复制生产树后移植补丁。`git status` 无法发现别的目录里改过的文件。
**选择系统时以启动器最终导出的 `PYTHONPATH` 为准**，分支只提供代码来源或开发历史。

- E4/E7 的 DSV3.2、GLM UKV 与同布局 non-UKV：`kc1_glm_p16_dp4` +
  `kc1_glm_p16_dp4_ext`；DSV3.2 也用这棵树，区别在模型和分层参数。
- Mistral UKV 与同布局 non-UKV：`kc1_mistral4_p16_dp4_786k` + 同名 `_ext`。
  检查 `MISTRAL_TREE_OVERRIDE`，避免残留指向诊断树。
- E10：上述两棵树各自的 `_leash` 变体，配**不带 `_leash`** 的 `_ext`。
  Mistral 两份 `unified_kv_peer_fetch.cu` 内容不同，不能擅自交换扩展。
- DSV3.2/GLM 的 DP8 Base 与 HiSparse 共用 `hisparse_pp_pull`，D 端开关不同；
  部分 TP/固定 BS 实验用 `hisparse_pp_pull_tp_idx` 和 `hisparse_pp_pull_tp_idx_ext`。
- Mistral DP8 的 `v2_upstream` 默认使用 `/dockerdata/vllm_qwen38_hisparse` 与
  `/dockerdata/.vllm_qwen38_hs/bin/python`，并非上述 GLM 环境。这个额外环境需单独提供。
- 早期变体：`ctb_new2`、`hg9` 至 `hg13`、`hg15` 至 `hg20`、`popt1` 至 `popt5`、
  `pprof1` 对应早期流水线、主机开销和生产端实验；`headrb1_dec1` 只有 `vllm/` 覆盖。
  GLM 的 `kc1_glm_p16*` 中 `p1opt`、`p2opt`、`p3kvopt`、`storeopt`、
  `p4route`、`p6cg3x`、`p7grpopt`、`p9hostopt`、`p10bubbleopt`、`p10_hk0118`、
  `opt12` 是逐阶段快照。`kc1_mistral4_p16_dp4` 是较早的 Mistral 版本。
  精确名称、类型和 SHA-256 以 `restore.py --list`、`manifest.json` 为准。

### 2.3 编译与软件环境

1. Linux、Python 3.12、`uv`、匹配 Hopper 的 CUDA 编译工具链、NVLink/NVSwitch、
   可用的 CUDA MPS、RDMA/NIXL、Mooncake Store 和 `tmux`。先核对 GPU/NUMA/NIC 拓扑，
   `mlx5_bond_1..8` 是历史设备名，不能假定新节点相同。为各实例留足主存和共享内存。
2. 快照 `environment/` 是**版本清单，不是通用安装锁**。主服务 `server-hk0118.txt`：
   Torch `2.11.0+cu130`、Triton `3.6.0`、Humming `0.1.18`、NIXL `1.3.0`、
   Mooncake `0.3.13.post1`；较早 `server.txt` 的 Humming 是 `0.1.6`。
   客户端按 `aiperf.txt` 建 `aiperf-venv`，AIPerf `0.12.0` 并应用
   `environment/aiperf-0.12.0.patch`，以支持 `AIPERF_BENCHMARK_ID`。
   绘图环境要有 NumPy、Matplotlib 等；仓库 `.venv` 不能默认替代客户端环境。
3. HiSparse 使用[上游变体](https://github.com/vllm-project/vllm/pull/53592)
   `e75ab15c59cf29b5d37ac7dc53b31970e517bb32`，按 `environment/hisparse.txt`
   单独构建，覆盖 `environment/hisparse-base/vllm/` 的 7 个文件，再叠加实验树。
   TP 索引变体还需编译 `hisparse_pp_pull_tp_idx_ext/tp_indexer_nvls_ag.cu`。
   原环境用 SM90a、C++20、`-O3`、`-lcuda`。注意 `/dockerdata/hisparse_run` 的外部运行库。
4. 先在**已准备好依赖**的独立服务器环境按下面示例构建，再分发至每个实验节点。
   示例中的 `SNAP` 必须在构建容器中可见。无 `.git` 的源码树要按 `manifest.json` 指定版本。
   另一种模型用自己的构建环境或构建副本，避免不同 editable 安装互相覆盖。

```bash
TREE=kc1_glm_p16_dp4
SRC="$OUT/ukv3m/agentx_repro/trees/$TREE"
SERVER="$OUT/ukv3m/venv_hk0118/bin/python"
export TORCH_CUDA_ARCH_LIST=9.0
export VLLM_VERSION_OVERRIDE=0.1.dev15520+g1266fb636.d20261029
uv pip install --python "$SERVER" --no-deps --no-build-isolation -e "$SRC"
"$SERVER" "$SNAP/build_extensions.py" --dest "$OUT" --tree "$TREE" --dry-run
# 核实命令后，在独立构建会话中去掉 --dry-run；另一主树同理。
CLIENT_SITE="$OUT/ukv3m/agentx_repro/aiperf-venv/lib/python3.12/site-packages"
patch --dry-run -d "$CLIENT_SITE" -p1 < "$SNAP/environment/aiperf-0.12.0.patch"
# 仅在新建且未打补丁的客户端执行一次：
patch -d "$CLIENT_SITE" -p1 < "$SNAP/environment/aiperf-0.12.0.patch"
```

`build_extensions.py` 只构建 `unified_kv_detect`、`unified_kv_lru`、`unified_kv_peer_fetch`，
不能代替完整 vLLM、FlashMLA、FlashAttention 等构建。额外的 `tp_mla_p2p_a2a`
按需到相应 `csrc` 目录执行 `"$SERVER" setup.py build_ext --inplace`。
启用 SMCUT 时在 `diag_smcut/` 下构建 `cc -O2 -shared -fPIC smcut_shim.c -o smcut_shim.so -ldl`。
注意 `.so` 与 Python 的 ABI 必须配套；记录所有节点的源码版本、扩展哈希与加载路径。

<a id="inputs"></a>

## 3. 运行约定与数据准备

以下示例使用 Bash，数据根固定为 `/dockerdata`。**每个独立会话先设置这些变量**。
`P` 在 `P40` 中是客户端并发，不是 prefill 节点数；`2P2D` 指两个 prefill 实例和两个 decode 实例。
`BS` 是固定批量实验的目标 batch size；在线并发不能当作 decode 实际批量。

```bash
W=/dockerdata/vllm-unified-memory-pool
F="$W/pd_dsv4_run"
A=/dockerdata/ukv3m/agentx_repro
S="$A/scripts3m"
M="$A/scripts3m_mistral4"
SC="$A/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n"
R="$A/runs12n"
B="$A/runs4p4d"
T="$A/trees"
PY="$A/aiperf-venv/bin/python"
SV=/dockerdata/ukv3m/venv_hk0118/bin/python
DS="$R/agentx_2p2d_mtp1_20261129_isl135k/dsv32"
GL="$R/agentx_2p2d_mtp1_20261128_isl149k/glm51"
MR="$R/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4"
TLDS="$R/tracelab_2p2d_mtp1_20261205_isl135k/dsv32"
TLGL="$R/tracelab_2p2d_mtp1_20261205_isl149k/glm51"
TLMR="$R/tracelab_2p2d_mistral4_nvfp4_dspark3_isl512k_20261205/mistral4"
TLN="$R/native_pp2tp4_tracelab_20261207"
export MPLBACKEND=Agg
```

### 3.1 模型、回放文件和校验

模型路径以相应驱动的 `MODEL_PATH` 为准。DSV3.2 权重版本 `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`，
GLM-5.1-FP8 版本 `f396cf805182f4ca10fa675e1a99815b3ca384db`，默认在
`/dockerdata/.cache/huggingface/hub/`。Mistral 在 `/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4`。
另备 tokenizer 与对应 MTP/DSpark 权重。Git 复现分支不分发模型、数据集、实验输出或虚拟环境。

每个工作负载目录只放对应的 `traces.jsonl`。以下是本次对本机输入逐文件计算的指纹。
路径中的 160K、196K、750K 是裁剪/最大上下文设置，135K、149K、512K 是实验标签，非等长合成输入。

```bash
(
  cd "$A/datasets" || exit 1
  sha256sum -c - <<'SUMS'
b47e0e474ad4788854c09969f2796da743ef724041cf2d79a61977ec557a945e  cc-traces-weka-062126-160k-win-isl135k/traces.jsonl
69b71b16ea82268d8789c4da4ac5c925078636185f8d24d28538a834e0bb094a  cc-traces-weka-062126-196k-clip-isl149k/traces.jsonl
62f136a8baa2f258d9114ce25676824d378a29fe57ea34f25a478e0362886104  cc-traces-weka-062126-750k-win-isl512k/traces.jsonl
3b0153e1f4c791b5b9cd49b42b06da02a3d43880c0a6408631082e5fe295de28  tracelab-codex-160k-v2-isl135k/traces.jsonl
8f201879bb37fee966c2e57b49c763740415895648e4a06daa47cb1c936f63a6  tracelab-codex-196k-v2-isl149k/traces.jsonl
518d94af8ab0ea99672346ec90db8f70119fd1814e7499fff711e5e310fd3236  tracelab-750k-v2-isl512k/traces.jsonl
SUMS
)
```

- **AgentX**：优先取已裁剪的三份 Weka 回放文件。不要换成原始 256K 数据或随机同长度 prompts。
  原始会话选择、前缀共享和输出长度都会改变命中率。仅有模型和 Git 时不能保证重建这三份字节相同的输入。
- **TraceLab**：若有授权原始 `tracelab_raw/syfi_coding_trace.jsonl.gz`，从
  `$S/build_tracelab_datasets.py` 重建。它会清理目标目录中的其他文件，只能在独立数据目录操作。
  生成名为 `-win-`，驱动读取 `-v2-`。先核对哈希再复制或建立新别名；本机两套名称内容一致。
  切换工作负载要隔离旧 mmap 缓存。

<a id="launch"></a>

### 3.2 启动前的安全边界

历史驱动不是通用部署器：部分会清理整机服务、共享内存、文件缓存或同名结果，有些跳过已存在的
summary，另有脚本用 `|| true` 掩盖错误。**不要在原始归档或共享生产机上原样运行。**

1. 仅使用授权的独占节点和全新的可写结果根；保留只读历史副本。检查脚本里写死的地址、SSH
   端口、远端用户、主机校验、清理逻辑、网卡、Store 分片和占用端口。把旧组号重映射到实际分配的机器。
2. 全部 GPU 服务、压测与长任务必须在各自的 `tmux` 内启动并落日志。
   有的旧驱动内嵌远端 `nohup`/`setsid`；**先把这些远端服务启动段也改成远端容器内的
   `tmux new-session -d -s ...` 并保存日志**。仅在本机套一层 tmux 不会托管远端进程。
   以下均为完成适配后的调用模板，不会自动安装依赖、修复远端托管或修改主机配置。
3. 每个点使用新的 run ID 和独立 profiling benchmark ID；不要复用已完成 profiling 的
   Mooncake 前缀命名空间。若复用 warmup，必须能证明初始缓存状态一致。不要重复执行同 tag。
4. 每次只在同一组主机上跑一个点。基础连通、模型短 QA、长上下文及 KV 交接门禁通过后再压测。
   保存启动配置、门禁输出、退出状态和完整日志；失败时先保留现场。下列 `run` **默认只打印**
   命令，不执行。完成适配后，在当前 Bash 中设置 `UKV_LAUNCH=1` 才会启动独立会话。
   它不会等上一个任务结束，以下每次只选一条 `run`，切换点前先看日志和状态。

```bash
LOGROOT="$HOME/ukv-logs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGROOT"
run() {
  local name=$1 cmd log
  shift
  [[ $name =~ ^[a-zA-Z0-9_-]+$ ]] || return 2
  log="$LOGROOT/$name.log"
  [[ ! -e $log ]] || { echo "已有日志：$log" >&2; return 1; }
  printf -v cmd '%q ' "$@"
  if [[ ${UKV_LAUNCH:-0} != 1 ]]; then
    printf '[仅预览] %s: %s\n' "$name" "$cmd"
    return 0
  fi
  printf -v cmd '%s >%q 2>&1; rc=$?; echo "$rc" >%q; exit "$rc"' \
    "$cmd" "$log" "$log.rc"
  tmux new-session -d -s "$name" -c "$PWD" bash -c "$cmd"
}
```

仅当启动四机实验时，先在当前 Bash 中用实际节点地址设置 `H0 H1 H2 H3`，再建立数组。
若更换机器或角色顺序，重新执行这一行。`UKV_LAUNCH` 只约束 `run`，不约束直接运行的离线程序。

```bash
H=("${H0:?缺少节点0}" "${H1:?缺少节点1}" "${H2:?缺少节点2}" "${H3:?缺少节点3}")
```

日志在 `$LOGROOT/<name>.log`，进程退出码在同名 `.log.rc`；也可 `tmux capture-pane -pt <name>`。
`run` 传递的是已展开的命令参数，额外环境变量请用 `run 名称 env KEY=value ...` 显式传入。
只重算数据时无需定义主机数组。

<a id="agentx"></a>

## 4. E4–E6：AgentX 三模型主实验

一次一个配置，占四台各 8 张 H20-3e，共 32 卡。2P2D 共置组的 `H0,H1` 和 `H2,H3`
分别是一对 PP0/PP1；每台 4 卡做 prefill、4 卡做 decode。DP8 则整机分工。
两种布局的控制器节点顺序不同。**文件名 `run_4p4d_*` 并不等于本次用了 64 卡**：
源码允许传入两对 `--pairs`。

- **DSV3.2**：`P=32 40 48 56 64 72 80 88 96`，MTP 1，PP `31,30`，BS-MLA 起点 12 tokens。
- **GLM-5.1**：`P=8 16 24 32 40 48 56 64`，MTP 1，PP `40,38`，BS-MLA 起点 10 tokens。
- **Mistral-Large-4**：`P=4 8 12 16 20 24 28 32`，DSpark 3，PP `35,37`，CSA 页大小 16。
- **系统**：UKV（P: PP2×DP4，D: PP2×TP4）；相同并行布局关闭 UKV 的 non-UKV；
  原生 Base DP8×EP8；HiSparse DP8×EP8（每个 D rank 64 GiB 主存池）。
  四系统完整扫描为 `(9+8+8)×4=100` 点，每点 1800 秒发送、600 秒排空，另计启动与 warmup。

### 4.1 第一条建议跑的命令：GLM 149K、P40、UKV

```bash
P=40
C="$GL/ukv_tp4/p${P}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla"
test ! -e "$C" && run ax_glm_ukv_p40 \
  bash "$S/run_glm51_isl149k_ukv_opt_v2_bsmla_point.sh" "$P" 8340 "${H[@]}"
```

入口调用 `$S/run_4p4d_glm51_dp4.py`。应看到 `ratio=0.12`、`p_chunk=2048`、
`nvls_leader_only=true`、`persistent_ctas=4`、`pp_partition=40,38`、MTP 1。
确认 `$C/status.json`、`metrics_timeline.jsonl`、`perf_out/aiperf/profile_export.jsonl`
和 `summary_full.json`。先按[第 5 节](#metrics)验证这个点，再选其他并发和系统。

### 4.2 其他 UKV 单点

```bash
P=64
run ax_ds_ukv_p64 bash "$S/run_dsv32_isl135k_ukv_opt_v2_bsmla_point.sh" "$P" 8342 "${H[@]}"
```

DSV3.2 在 `$DS/ukv_tp4/`，GLM 在 `$GL/ukv_tp4/`，两者 tag 结构相同。
历史 `opt_v1` 脚本仅用于早期版本或消融。详见 [WS-1A 报告](pd_dsv4_run/REPORT_ws1a_batch_split_mla_dsv32_glm51_20261202.md)。

```bash
P=24
TAG="p${P}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v2_opta"
run ax_m4_ukv_p24 env TAG="$TAG" ELASTIC_MAX=0 DURATION=1800 GRACE=600 \
  bash "$M/run_mistral4_2p2d_ukv_tp4_dspark3_opt_v2_point.sh" "$P" 8375 "${H[@]}"
```

Mistral 由 `$M/run_4p4d_mistral4_dp4.py` 执行，输出 `$MR/ukv_tp4/$TAG`。
原 shell 默认 tag **不带** `_opta`，默认 `ELASTIC_MAX=0.40`。上例为关闭弹性比例的
Opt A 配置推导；历史 `status.json` 未记录这个环境变量，不能只凭目录名证明其值。
主图读取 `_opt_v2_opta`，不是 `_opt_v3` 或 TraceLab 的 `_opt_v7_ecfast`。

### 4.3 Base / HiSparse：DSV3.2 与 GLM

在 D0 控制节点执行。以下将四机按 **D0、D1、P0、P1** 排序。`TL3` 是 `run_case_12n.py`
允许、且该版 `common12n.env` 未写死的一组；若本地有覆盖，逐项核对 `GROUP_TL3_HOSTS`。
`run_2p2d_dp8_mtp1.sh` 默认指向 **256K**，必须显式传裁剪后的目录和指纹。

```bash
model=glm51                 # 或 dsv32
sys=base_dp8                # 另一次改为 hisparse_dp8
P=40
case "$model" in
  glm51) B0=$GL; K=GLM ;;
  dsv32) B0=$DS; K=DSV ;;
esac
CFG="$S/run_t1_c1_base_dp8.sh"
DATA=$(awk -F= -v k="${K}_DS" '$1==k {print $2}' "$CFG")
SHA=$(awk -F= -v k="${K}_SHA" '$1==k {print $2}' "$CFG")
PARENT="$B0/$sys/p$P"
C="$PARENT/${sys}_p$P"
test -n "$SHA" && test -f "$DATA/traces.jsonl" && test ! -e "$C" &&
  run "ax_${model}_${sys}_p${P}" env GROUP_TL3_HOSTS="${H[*]}" \
    DATASET_DIR="$DATA" AGX_DATASET_SHA256="$SHA" AGX_STORE_POOL_PORT=19554 \
    bash "$S/run_2p2d_dp8_mtp1.sh" "$model" "$sys" "$PARENT" "$sys" "$P:1800" 600 0 TL3
```

调用链：`run_2p2d_dp8_mtp1.sh` → `$SC/run_group.sh` → `$SC/run_case_12n.py`
的 `A4dp8d` 布局。Base 和 HiSparse 使用相同的解释器与 `hisparse_pp_pull`，
由 `MAIN_D_HISPARSE` 区分。确认 `orchestrator.log` 中解析出的主机、模型、数据集和启动栈。
这一组不要假定已经生成两份 summary。

### 4.4 Base / HiSparse：Mistral

这里改为 **P0、P1、D0、D1**。历史归档显示 Base 的 P16 选 `_clean`、P32 也用更长上限；
其余 Base 不是这一参数。HiSparse 全部使用 786432 和 0.97。不要混用旧 no-MTP suite。

```bash
P=16
sys=base_dp8                # 或 hisparse_dp8
L=786432; U=0.97; G=64; suffix=
if [[ $sys == base_dp8 ]]; then
  G=0
  if [[ $P == 16 ]]; then suffix=_clean
  elif [[ $P != 32 ]]; then L=768000; U=0.955
  fi
fi
C="$MR/$sys/p$P/${sys}_dspark3_p${P}${suffix}"
test ! -e "$C" && run "ax_m4_${sys}_p${P}" "$PY" -u "$M/run_2p2d_mistral4_dp8_agentx.py" \
  --sys-tag "$sys" --run-dir "$C" --runner-branch v2_upstream \
  --dataset-dir "$A/datasets/cc-traces-weka-062126-750k-win-isl512k" \
  --p-hosts "$H0" "$H1" --d-hosts "$H2" "$H3" --parallel "$P" \
  --duration 1800 --grace 600 --max-context-length 750000 --max-model-len "$L" \
  --p-util 0.97 --d-util "$U" --d-watermark 0.05 --p-chunk 2048 --d-chunk 2048 \
  --host-pool-gib-per-dp "$G" --spec-method dspark --spec-k 3 \
  --store-shard-gb 600 --lease-ttl 60000
```

### 4.5 同布局 non-UKV 对照

```bash
model=glm51                 # dsv32、glm51 或 mistral4
P=40
run "ax_${model}_native_p${P}" bash "$S/run_t2_model_sweep.sh" \
  "$model" 8360 50061 "${H[@]}" "$P"
```

四机恢复 PP 配对顺序。前两个端口分别为前端和 Store master。
调用 `run_2p2d_nonukv_pp2dp4_pp2tp4.py`，输出模型根下
`nonukv_pp2dp4_pp2tp4/p${P}_nonukv_pp2dp4_pp2tp4/`。
可一次传多个并发；不传时会默认扫全档，但连续两档 `steady900` 的 25 ms/15 s
Goodput 为零时可能提前停。完整矩阵必须按目录核对，不能按调度脚本结束判断。

<a id="metrics"></a>

## 5. 从一次运行到论文中的一个点

### 5.1 输出、时间窗和验收

`C` 表示**一个并发点的叶目录**，直接包含 `status.json`，不是上一级的 `p40/`。
统一用 `$SC/analyze_12n.py`；`$A/scripts12n/` 和开发分支里同名的早期脚本没有
`JOINT_SLA_TIERS`，不能互换。下面的函数只适合新的输出目录；若要复核历史数据，
把 `--output` 指向单独位置，避免覆盖原始汇总。

```bash
summarize() {
  local case_dir=$1 skip=${2:-900}
  test -s "$case_dir/status.json" && test -s "$case_dir/perf_out/aiperf/profile_export.jsonl" || return 1
  "$PY" "$SC/analyze_12n.py" --output "$case_dir/summary_full.json" "$case_dir" &&
  "$PY" "$SC/analyze_12n.py" --skip-seconds "$skip" \
    --output "$case_dir/summary_steady${skip}.json" "$case_dir"
}
C="$GL/ukv_tp4/p40_r12_popt_c2k_minl512_sticky_opt_v2_bsmla"
# 新跑的 2P2D 档位如果缺汇总：summarize "$C" 900
"$PY" -B - "$C" <<'PY'
import json, sys
from pathlib import Path
c = Path(sys.argv[1])
st = json.loads((c / "status.json").read_text())
r = json.loads((c / "summary_full.json").read_text())[0]
w = r["profiling_window"]
print(st["status"], st.get("client_returncode", st.get("client_rc")))
print("requests/errors/seconds:", r["profile_requests"], r["error_records"],
      round(w["sent_end"] - w["start"], 2))
print(r["joint_sla"]["standard_25ms_15s"])
print("server tok/s, p50 ITL ms:", r["send_window"]["decode"]["server_gen_tok_s"],
      r["itl_ms"]["p50"])
PY
```

本机归档这个点的核验样例：`completed`、客户端退出码 0，1256 个请求、0 条错误，
1100 个联合达标，达标率 87.58%，Goodput **700.68 tok/s**，服务端生成速率约
806.22 tok/s，ITL p50 约 20.04 ms。图 E4 中 `glm51.ukv[4]` 和图 E6 的
`glm51.data["1.0x"].ukv[4]` 都是 700.68。它是检查统计链的参照，不是新实验的硬性通过阈值。

- `summary_full.json` 用 profiling 发送窗口 `[0,1800)`；`summary_steady900.json`
  用 `[900,1800)`；3P2D 的 600 秒实验对应 `[0,600)` 与 `[300,600)`。
  `sent_end` 不是最后一个请求完成时刻，不能把 grace 加入分母。
- **Goodput**：先按单请求 TTFT 和 ITL 联合筛选，再按 decode 时间区间与发送窗口的重叠比例
  分摊输出 token，除以窗口秒数。读 `joint_goodput_tok_s`，不是 `started_goodput_tok_s`，
  也不是 `吞吐 × 达标率`。后半窗计算时，跨过窗口起点的请求仍可贡献 token。
- **达标率**：用窗口内开始的请求数作分母。E4 不要求全批 ≥90% 才统计，否则上面这个点会被误删。
  Pareto 图看 `itl_ms.p50` 与 `send_window.decode.server_gen_tok_s`，延迟更低、吞吐更高为优。
- **完成状态不是准确性证明**：要同时看 `status.json`、客户端返回码、`error_records`、超长跳过、
  取消、抢占和 gate 结果。保留 `perf_out/aiperf/`、客户端日志、`requests.jsonl`、
  `handoff.jsonl`、`metrics.jsonl` 或 `metrics_timeline.jsonl` 以及每个 rank 日志。
  分析器从日志恢复窗口，并读取首份匹配的 profile，不要把多次运行的导出混入同一目录。
- 置信判断：同一测试栈、相同输入和统计窗口，约 ±2% 视为单次波动；绝对相对变化超过 3%
  再下性能结论，临界点按需重测。运行失败、错误率或协议不一致先排查，不算作正常波动。

<a id="recompute"></a>

### 5.2 不依赖旧图缓存，重新计算 E4、E5 和 GLM 的 E6

**仅有 Git 不能直接运行绘图程序**。E4 优先读 `data_fig1_updated_20261202.json`；
无缓存时 DSV/GLM 会回退到 v1，Mistral 的两条 DP8 曲线还会读旧的
`data_5x3_slo_grid_full1800.json`。E5 依赖 Mistral 三系统汇总，E6 的 GLM 脚本仅加载 JSON。
不想混入旧数据时，用下方独立示例从第 4 节的 100 个点生成最小输入。它**不会**重建
旧的全量 5×3 网格或旧汇总中的其他实验；也不会修改脚本、历史目录或已有缓存。

先执行第 3 节路径变量。`CACHE` 取全新目录。示例读取每点的 full 汇总，Mistral 和 GLM
额外按当前分析器的 `_joint_sla` 重算非默认阈值。历史错误点如实打印，不自动剔除或补零。

```bash
CACHE=$(mktemp -d)
"$PY" -B - "$SC" "$DS" "$GL" "$MR" "$CACHE" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import analyze_12n as a
ds, gl, mr, out = map(Path, sys.argv[2:])
arms = ("ukv", "base", "hs", "nonukv")
factors = (0.5, 0.75, 1.0, 1.25, 1.5)
tiers = [(f"{x}x", 25 * x, 15 * x) for x in factors]
grid = {k: {a: [] for a in arms} for k, _, _ in tiers}
mis = {"base_dp8": {}, "hisparse_dp8": {}}
fig = {}
for model, root, pars in (("dsv32", ds, range(32, 97, 8)),
                          ("glm51", gl, range(8, 65, 8)),
                          ("mistral4", mr, range(4, 33, 4))):
    m4 = model == "mistral4"
    tier = "25ms_30s" if m4 else "25ms_15s"
    result = {"pars": list(pars), "tier": tier, **{key: [] for key in arms}}
    for p in pars:
        tag = (f"p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v2_opta" if m4
               else f"p{p}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla")
        cases = {"ukv": root / "ukv_tp4" / tag,
                 "nonukv": root / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4"}
        for key, system in (("base", "base_dp8"), ("hs", "hisparse_dp8")):
            suffix = "_clean" if m4 and key == "base" and p == 16 else ""
            name = f"{system}_dspark3_p{p}{suffix}" if m4 else f"{system}_p{p}"
            cases[key] = root / system / f"p{p}" / name
        for key, case in cases.items():
            row = json.loads((case / "summary_full.json").read_text())[0]
            if row["status"] != "completed" or row["parallel"] != p:
                raise ValueError(f"invalid point: {case}")
            if row["error_records"]:
                print("REVIEW", case, row["error_records"])
            if m4 or model == "glm51":
                a.JOINT_SLA_TIERS = [(tier, 25, 30)] if m4 else tiers
                with (case / "perf_out/aiperf/profile_export.jsonl").open() as f:
                    records = (json.loads(line) for line in f if line.strip())
                    profile = [r for r in records if r["metadata"].get("benchmark_phase") == "profiling"]
                if not profile:
                    raise ValueError(f"empty profile: {case}")
                sla = a._joint_sla(profile, profile, row["profiling_window"])
                if m4 and key in ("base", "hs"):
                    mis[{"base": "base_dp8", "hs": "hisparse_dp8"}[key]][str(p)] = row
                if model == "glm51":
                    for k in grid:
                        grid[k][key].append(sla[k]["joint_goodput_tok_s"])
                value = sla[tier if m4 else "1.0x"]["joint_goodput_tok_s"]
            else:
                value = row["joint_sla"]["standard_25ms_15s"]["joint_goodput_tok_s"]
            if value is None:
                raise ValueError(f"missing goodput: {case}")
            result[key].append(value)
    fig[model] = result
for name, obj in (("data_fig1_updated_20261202.json", fig),
                  ("data_5x3_scaled_basic_full1800.json",
                   {"glm51": {"pars": fig["glm51"]["pars"], "data": grid}}),
                  ("sweep_3sys_p4_to_p32_dspark3_isl512k.json", {"full_0_1800": mis})):
    with (out / name).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
print(out)
PY
```

在**隔离的绘图副本**中，把前两个 JSON 放到 `$F`，第三个放到 `$MR`。
若有完整的旧缓存，不要用最小输入覆盖。以下使用 `cp -n`，已有同名文件时不覆盖，
须自己核对目标内容；绘图代码会重写对应 PNG/PDF。

```bash
cp -n "$CACHE"/data_*.json "$F/"
cp -n "$CACHE"/sweep_*.json "$MR/"
"$PY" "$F/plot_paper_fig1_goodput_3models.py"
"$PY" "$F/plot_paper_fig2_decode_pareto_3models.py"
"$PY" "$F/plot_paper_fig3_slo_scale_glm51.py"
```

核验范围：本机历史 E4 的 100 个值、GLM 的 5×8×4 个值均与上述取数方式一致。
其中 9 个 AgentX full 运行点 `error_records` 非零；数字对齐不代表这些点均满足零错误门禁。
GLM 图只展示 0.75、1、1.25、1.5 倍；基础 ITL/TTFT 为 25 ms/15 s。
Mistral 单独四档基础为 25 ms/30 s；旧五档缓存的 `meta.mistral4_ukv` 标注为 `opt_v1`。
不要把新旧缓存合并后当成同一版本。

<a id="tracelab"></a>

## 6. E7：TraceLab 跨工作负载

同样的 32 卡四系统和 9/8/8 档并发；工作负载改成第 3 节的 TraceLab v2。
在全新数据根中可运行 `"$PY" "$S/build_tracelab_datasets.py"`；使用 SyFi
TraceLab v0.0.2，按会话和轮次构造前缀、切段和选窗，校验链条后再比较哈希。
数据集标签不等于实际回放的 ISL，请报告 `input_tokens` 的实测分布。

1. 先重映射三个 sweep 里的硬编码主机和 `$SC/common12n.env` 的 `TL1/TL2`。
   DS、GLM sweep 各跑 UKV v2 和两条 DP8。下面显式列全档，脚本默认只跑子集。
2. Mistral 的普通 sweep 会额外跑 **v3**，可在实验副本中只保留 `run_dp8` 两条调用；
   它产生的 UKV 结果**不是**这里的主图输入。按主图对每一档再跑一次 v7。
3. 每个模型、每档还需单独跑 native（non-UKV），不要假设批量调度器的 `all` 包含所有模型。
   下方是独立任务清单；同一资源组串行执行，不能把五行一起启动。

```bash
run tl_ds bash "$S/run_tracelab_dsv32_c1_sweep.sh" 32 40 48 56 64 72 80 88 96
run tl_gl bash "$S/run_tracelab_glm51_c2_sweep.sh" 8 16 24 32 40 48 56 64
run tl_m4_dp8 bash "$M/run_tracelab_mistral4_c3_sweep.sh" 4 8 12 16 20 24 28 32
P=24
run "tl_m4_v7_p$P" bash "$M/run_tracelab_mistral4_ukv_v7_ecfast_point.sh" \
  "$P" 8193 "${H[@]}" 1800
model=mistral4              # 另跑 dsv32 / glm51 各自的 P 档
run "tl_${model}_native_p$P" bash "$M/run_tracelab_native_pp2tp4_point.sh" \
  "$model" "$P" 8360 "${H[@]}" 1800
```

选点规则从 [collect_all](pd_dsv4_run/plot_paper_tracelab_eval.py) 核实：

- `$TLDS`、`$TLGL`：UKV 用 `opt_v2_bsmla`。DP8 的相对路径与 AgentX 相同。
- `$TLMR`：UKV 用 `p${P}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v7_ecfast`。
  DP8 无 `_clean` 特例，Base 为 768000/0.955，HiSparse 为 786432/0.97。
- `$TLN/$model/p${P}_nonukv_pp2dp4_pp2tp4`：三模型相同布局基线。
- 归档 v5 的 [Warm Pull 报告](pd_dsv4_run/REPORT_mistral4_warm_pull_l2bypass_nvls_20261206.md)
  早于当前图。要核对 v5 或 v6，分别换成 `run_tracelab_mistral4_ukv_v5_wire_point.sh`
  或 `run_tracelab_mistral4_ukv_v6_vec_point.sh`，参数顺序同 v7，**不替换 v7 的 tag**。

执行 `"$PY" "$F/plot_paper_tracelab_eval.py"` 会重建 `data_tracelab_eval_summary.json`
和五组图。脚本为两种窗口建缓存，默认画 `full`；额外的 25 ms/30 s 和 28.6 ms/30 s
依赖逐请求导出。核对 `full`、`steady900` 各模型各系统点数应为 9/8/8；
缺 summary 或 `status != completed` 可能直接少点。现存 `full` 缓存 100 个点中
55 个有非零 `errs`，应核查失败原因与过滤策略，不能据此宣称全套无错。

<a id="motivation"></a>

## 7. 动机、容量和访问局部性

<a id="fixed"></a>

### 7.1 E1 · GLM 128K：实测上界与反事实外推

`$S/bench_glm51_tp8_vs_dp8_unified.py`，1P1D 两台各 8 卡，`H0` 为 P，`H1` 为 D。
性能图只统计单个 **8 卡 D 节点**。131072-token 冷提示，无在线扫并发的含义。
示例为 78 层 DP8 基线，其余点按下列清单替换；历史输出位于 `$B/glm51_128k_5way_20261130`。

```bash
FIX="$B/glm51_128k_5way_20261130"
arm=baseline_dp8_ep8
run "fixed_${arm}" "$PY" "$S/bench_glm51_tp8_vs_dp8_unified.py" \
  --arm "$arm" --host-a "$H0" --host-b "$H1" --proxy-port 8195 \
  --tag "$arm" --run-root "$FIX" --prompt-len 131072 --num-layers 78 \
  --levels 1,4,8,12,16,20 --d-util 0.93
```

- `baseline_tp8`：`1,2,4,6`；`baseline_dp8_ep8`：`1,4,8,12,16,20`。
- `hisparse_tp8`：`1,4,8,12,16,20,24`；`hisparse_dp8_ep8`：
  `1,4,8,12,16,20,24,28,32,40,48,64,80`。检查 `summary.json` 的实际运行和等待数，
  撞墙后的目标 BS 不是实际满批。
- 外推：`--arm baseline_tp8 --num-layers N --tag baseline_tp8_NL`，将 `N` 换为 6、12、18、30。
  `bs≤28` 用 18/30，32–48 用 12/18，64–80 用 6/12；保留重叠档，DP8 另测
  18/30 层的 `1,8,16` 作校验。原始差分为 `T78=Ta+(78-a)×(Tb-Ta)/(b-a)`，
  另有重叠区和 Gate 校准，详见 [128K 报告 §2–3](pd_dsv4_run/REPORT_glm51_128k_5way_tp8_vs_dp8_20261130.md)。
  虚线是估计，不能写成 78 层真机吞吐。草稿动机图按 `1000/ITL_ms` 和 `总 tok/s ÷ 8`，
  限 ITL≤50 ms，外推到 BS48，区别于 E5 的在线中位延迟。
- DCP 扩展：替换入口为 `$S/bench_glm51_dcp_arms.py`，分别使用
  `--arm dp2_tp4_dcp4_ep8` 和 `--arm tp8_dcp8_ep8`，删除 `--num-layers`，
  其余同上，BS 上探至 32 和 40。`/tmp/plot_glm51_128k_7way_with_dcp.py`
  是本机补充绘图程序，**不是**草稿第一张图的原始排版程序。

<a id="occupancy"></a>

### 7.2 E2 · 背压、KV 组成和本地占用

复用 E4 的 GLM 149K 运行，不另造短请求。P40 三联图需要同一点的多系统数据，
而 DP8 动机时间线只要 `$GL/base_dp8/p40/base_dp8_p40`，展示 250–410 秒。
保留 `metrics.jsonl` / `metrics_timeline.jsonl`、requests、handoff、summary 和 AIPerf 导出。

```bash
"$PY" "$F/plot_paper_glm51_p40_kv_backpressure_3panel.py"
"$PY" "$F/plot_paper_glm51_p40_pd_kv_usage_bar.py"
"$PY" "$F/plot_paper_motiv_dp8_backpressure_trace.py"
"$PY" "$F/plot_paper_glm51_kv_composition_p_mean_d_high.py"
"$PY" "$F/plot_paper_glm51_kv_composition_p_high_d_high.py"
"$PY" "$F/figs_ukv_p_kv_timeline/plot_pair_g3_prefill_own_paper.py"
```

- [P40 三联图](pd_dsv4_run/plot_paper_glm51_p40_kv_backpressure_3panel.py) 优先用
  `data_glm51_p40_kv_backpressure_3panel.json`。在没有旧缓存的副本中才能从新测量重算。
  [占用柱图](pd_dsv4_run/plot_paper_glm51_p40_pd_kv_usage_bar.py) 和
  [DP8 时间线](pd_dsv4_run/plot_paper_motiv_dp8_backpressure_trace.py) 不是同一统计窗口。
- [P 均值/D 高位](pd_dsv4_run/plot_paper_glm51_kv_composition_p_mean_d_high.py) 与
  [P 高位/D 高位](pd_dsv4_run/plot_paper_glm51_kv_composition_p_high_d_high.py)
  都展示 P16/32/48/64，后者也会优先读缓存。每 rank 容量和部分 pinned 拆分是脚本估计，
  改模型或显存预算需重新标定。
- [V4-Pro 4P4D、P320、g3 本地占用图](pd_dsv4_run/figs_ukv_p_kv_timeline/plot_pair_g3_prefill_own_paper.py)
  读取同目录 `ukvhg10_oobnp_4p4d_p320_pair_g3_prefill_own.npz`，稳态 `[300,1800]`，
  每卡池 20.21 GiB。`--rebuild-cache` 还需 `/tmp/` 下的 `ukv_oobnp_extracted.json`、
  `ukv_route_join.json`、`ukv_oobnp_pins.json`、`p320_resubmits.jsonl`。
  详见 [PD KV 时间线指南](pd_dsv4_run/GUIDE_ukv_pd_kv_timeline.md)。
- 草稿的 `decode_batch_scaling_inset.pdf`、V4-Pro P128–384 的
  `kv_composition_revised_p_mean_d_high_en_grouped.pdf` 尚未找到一一对应的最终生成器。
  上述 GLM 版本不可直接替代。

### 7.3 跨层页释放与稀疏局部性

跨层耦合分配要求同一页序号在全部稀疏层都可释放。每层迁走 74/185 页不等于能回收
40% 的多层物理块；历史记录中 21 层交集仅 14/185。参考
[C4A 置换方案](pd_dsv4_run/PLAN_producer_c4a_prefill_permutation.md)。
以下使用早期 `exp/unified-kv-miss-rate-study`，它包含 `trace_b1.npz`、`lru_replay.py`
和调度器回放，不能直接在当前分支假设路径存在。

```bash
MISS="$HOME/ukv-miss-study"
git clone --single-branch -b exp/unified-kv-miss-rate-study "$URL" "$MISS"
git -C "$MISS" switch --detach 65bcc106af
Q="$MISS/profile_analysis/trace128-12k-f542"
run c4a_bundle env PYTHONPATH="$MISS" "$SV" \
  "$Q/prefix-cache-conserve-repro-20261016/repro_producer_prefix_hit.py" \
  --trace "$Q/csa-topk-record-20261010/trace_b1.npz" --request 0 --steps 50 --layout bundle
```

另跑 `--layout namespace` 比较分配方式；该版本没有 `--permute`。若要验证新置换，
在开发分支的匹配构建环境中运行 `tests/v1/unified_kv/test_c4a_permutation.py`
和 `test_c4a_permutation_manager.py`。不要把 namespace 与置换策略混为同一实现。

对另行记录的 `miss_trace.jsonl` **和同名 `.jsonl.bin`**，使用
[页局部性](pd_dsv4_run/analyze_page_locality.py)、[token 身份](pd_dsv4_run/analyze_page_token_identity.py)
及[解码缺页分析](pd_dsv4_run/analyze_decode_miss_trace.py)：

```bash
TRACE=${TRACE:?指向完整的 miss_trace.jsonl}
test -s "$TRACE.bin" || exit 1
"$PY" "$F/analyze_page_locality.py" "$TRACE" --output "$LOGROOT/page_locality.json"
"$PY" "$F/analyze_page_token_identity.py" "$TRACE" --output "$LOGROOT/token_identity.json"
"$PY" "$F/analyze_decode_miss_trace.py" "$TRACE" --output-dir "$LOGROOT/misses"
```

这些脚本分别研究页级访问、奇偶步交叉覆盖和缺页分布。奇偶步覆盖率不等于相邻步集合
Jaccard；草稿中“最热 40% 页覆盖 85%”“Jaccard 0.65”的原始归约程序尚未确认。

<a id="interconnect"></a>

### 7.4 E3 · 一次性前缀加载与逐层远端访存

GLM 版 [绘图脚本](pd_dsv4_run/plot_paper_fig5_glm51_interconnect.py) 仅读取
`$F/data_fig5_glm51_interconnect.json`。下列采集脚本目前只在本机 `/tmp`，不在远程快照。

- Panel A：8 进程，默认 160 GiB segment。在配置好 Store master 的一端预建 `HOLD` 文件，
  启动 `populate_and_get`；待填充完成在另一端用相同 `--tag`、`--master` 和布局跑 `get`。
  读端完成后释放该次专用标志文件。两端分别在本机 tmux 内执行，`LOCAL` 为各自本地地址。
- Panel B：`bench_glm51_fig5_panel_b_dp8_96.py` 取 `miss10`，BS16–96；
  需要转换采集字段、拟合启动开销和带宽。不能把原始 JSON 直接改名喂给绘图程序。

```bash
run fig5a_writer "$SV" /tmp/bench_glm51_fig5_panel_a.py --mode populate_and_get \
  --layout full_78l --local-ip "${LOCAL:?}" --master "${MASTER:?}" --tag paper1 \
  --hold-file "${HOLD:?}" --out-json "$LOGROOT/local.json"
run fig5a_reader "$SV" /tmp/bench_glm51_fig5_panel_a.py --mode get \
  --layout full_78l --local-ip "${LOCAL:?}" --master "${MASTER:?}" --tag paper1 \
  --out-json "$LOGROOT/remote.json"
run fig5b "$SV" /tmp/bench_glm51_fig5_panel_b_dp8_96.py --out-json "$LOGROOT/fig5b.json"
run fig5_prefill "$PY" "$S/bench_prefill_tp8_vs_dp8_base3.py" --model glm51 \
  --parallel dp8 --host "$H0" --tag glm_8k --run-root "$LOGROOT/fig5" \
  --lengths 8192 --batch-sizes 1 --p-chunk 4096 --gpu-util .95
```

汇总完成后 `"$PY" "$F/plot_paper_fig5_glm51_interconnect.py"`。
草稿 `asymmetric_offloading_motivation.pdf` 标注的是 V4-Pro、MTP 2、4 卡 lockstep，
不能用 GLM 78 层 DP8 结果直接验证其具体数值。

<a id="ablation"></a>

## 8. 缓存、内核与传输消融

<a id="cache"></a>

### 8.1 E8 · GLM-5.1 149K 双粒度缓存

入口保存在复现分支
[缓存消融目录](https://github.com/Mi-Jiazhi/vllm-unified-memory-pool/tree/7089cf8a598315963c53c1e26e77166460f23846/payload/ukv3m/agentx_repro/runs4p4d/glm51_cache_ablation_20261204)。
虽然在 `runs4p4d` 下，单组 UKV 是**两台共 16 卡**、BS4、无 MTP、关闭 NVLS。
在隔离副本中修改主机分组；每组同时运行时必须有独立资源。需另备同一批 4 条 LongBench-v2 长提示
`prompts_149k.json`，不是 AgentX 的 `traces.jsonl`。

```bash
AB="$B/glm51_cache_ablation_20261204"
test -s "$AB/prompts_149k.json" && run cache_ukv "$PY" "$AB/run_ablation.py" --rounds 1,2,3,4
# 等 UKV 结束、保存结果且资源释放后，再运行 HiSparse
run cache_hs "$PY" "$AB/run_hisparse_ablation.py"
```

- `--rounds` 默认只有 `1,2`；只测单组可追加 `--arms A5_hot_r12_tb1024`，
  其所在轮必须被选中。A0/A9 为静态不换入，A1 为 LRU，A2–A5 固定 12% 驻留，
  Hot 策略分别用 0/256/512/1024 个 token 槽；A5b/A5/A6/A7/A8 固定 1024 槽，
  扫 10/12/20/30/40%。
- UKV 记录 200 步，检查 rank 0/4 的 `meta.json`、`topk.npy`、`remote.npy`、
  `nonresident.npy`、`native.bin`、每组 `summary.json` 和 `all_summaries.json`。
  HiSparse 用计数器差分，H1 为 4096 槽、H2 为 18944 槽，汇总到 `hisparse_summaries.json`。
  两者测量方法不同，不直接对比未归一化的原始计数。
- `"$PY" "$F/plot_paper_glm51_149k_cache_ablation_3panel.py"` 读
  `deep_analysis_11arms.json` 与 `hisparse_summaries.json`。图上策略对比取 H1，
  驻留率曲线只画 12/20/30/40%。`max_bs_est_d_hbm` 为容量估算，不是实测最大并发。
  **缺口**：`all_summaries.json` 不等于深度汇总；未找到完整生成
  `fetch_mb_per_req_step`、`wb_mb_per_req_step`、`max_bs_est_d_hbm` 的归档程序。
  原图可用旧深度汇总重绘，新实验不能直接把前者改名代替。

<a id="transfer"></a>

### 8.2 E9 · NVLS、写回与传输同步

一台 8 卡 H20，P 用 0–3、D 用 4–7。以下三个采集程序目前都只存在于 `/tmp`。
它们从 `/dockerdata/wt-ukv-nvls-opt/csrc/unified_kv_peer_fetch` 导入扩展。本机该 worktree
实际对应 `ukv-nvls-hot-wb`，**不是**名称相近的 `ukv-nvls-opt`。
在新机器取 `2bfd9b3163`，按对应目录的 `setup.py build_ext --inplace` 构建，
确认 `EXT_DIR` 后依次执行，不与其他压测共卡。

```bash
run nvls_cta4 "$SV" /tmp/bench_paper_nvls_ablation.py
run nvls_wb "$SV" /tmp/bench_ukv_hotwb_vs_hisparse_p40.py
run nvls_syncmax "$SV" /tmp/bench_ukv_syncmax_p40.py
# 完成后在有三个 JSON 的主机重绘
"$PY" "$F/plot_ukv_nvls_micro_ablation.py"
"$PY" "$F/plot_ukv_vs_hisparse_transfer.py"
```

1. `/tmp/paper_nvls_ablation_20261204.json`：固定 CTA4，比较基线、快速核、快速核加
   P-local push ring。分开记录 1P、4P 和 GEMM 共跑条件；按实际字节数核对带宽。
2. `/tmp/hotwb_vs_hisparse_p40.json`：Hot writeback 对照。
3. `/tmp/ukv_syncmax_vs_hisparse_p40.json`：每轮先在四个 P 上取最大时长，再跨轮平均；
   按 78 层折算。不能改成先平均后取最大。

注意传输图把部分 HiSparse 参考参数（7.64 µs、41.3 GB/s、1.835 ms）写在源文件中，
NVLS 图也有固定标注。新实验要用新的基线测量或明确沿用旧参数。参考
[P40 命中率与传输内核拆解](pd_dsv4_run/REPORT_ukv_vs_hisparse_miss_rate_and_fetch_kernel_breakdown_20261204.md)。

### 8.3 Mistral · DPM、IPC Warm Pull、NVLS handoff

**DPM**：用两份独立编译的扩展目录，分进程运行以免复用 Python 已加载的模块。
基线先生成参考，优化版用 `--check-ref` 检查 46 例逐位一致；`--mode all` 本身不会比较两版。
只有当前快照而没有基线源码/构建时，只能测当前版本，不能声称复现历史加速比。

```bash
MT="$T/kc1_mistral4_p16_dp4_786k"
DPM="$MT/tests/v1/unified_kv/bench_dpm_kernel_micro.py"
run dpm_ref "$SV" "$DPM" --mode all --ext-dir "${BASE_EXT:?基线扩展目录}" \
  --iters 500 --save-ref "$LOGROOT/dpm_ref.pt" --json-out "$LOGROOT/baseline.json"
# 基线成功后
test -s "$LOGROOT/dpm_ref.pt" && run dpm_new "$SV" "$DPM" --mode all \
  --ext-dir "${MT}_ext" --iters 500 --check-ref "$LOGROOT/dpm_ref.pt" --json-out "$LOGROOT/opt.json"
```

单独拆分用 `--mode ablate`。参考 [DPM 报告](pd_dsv4_run/REPORT_ukv_dpm_kernel_opt_20261203.md)。
Warm Pull 测试使用实际树及同名 `_ext`，默认生产卡 0、解码卡 4–7，检查 Gate 2.0、
CPU offset 表开销、边界逐位一致和四种 GPU 路径：

```bash
run warm_ipc "$SV" "$MT/tests/v1/unified_kv/bench_ipc_warm_pull_micro.py" \
  --gate20 --cpu --edge --bench --variants baseline,l2bypass,sharded_p2p,sharded_nvls --ctas 4,8
```

**P12 handoff 诊断**：`$M/run_mistral4_2p2d_ukv_tp4_dspark3_opt_v1_nvlstrace_p12.sh`
需要手工映射主机及 `kc1_mistral4_p16_dp4_786k_nvlstrace{,_ext}`，后者未在 38 变体中；
从 `ukv-mistral4-nvls-trace` 独立构建。记录全部 rank 的二进制 trace 后，用：

```bash
run m4_p12_trace bash "$M/run_mistral4_2p2d_ukv_tp4_dspark3_opt_v1_nvlstrace_p12.sh"
# 采集完成后，NVCASE 指向包含 status.json 和 trace 的目录
"$PY" "$M/analyze_nvls_handoff_breakdown.py" "${NVCASE:?}" \
  --out-prefix "$F/fig_mistral4_p12_nvls_handoff_breakdown_20261202"
"$PY" "$F/plot_paper_fig2_mistral4_deepdive.py"
```

[深度分析图](pd_dsv4_run/plot_paper_fig2_mistral4_deepdive.py) 还需要 Mistral
`sweep_3sys_p4_to_p32_dspark3_isl512k.json` 的 `full_0_1800` 和 `steady_900_1800`，
以及 UKV Opt A、非 UKV 两个时间窗的汇总。第 5 节的最小输入不够。

### 8.4 固定 BS8：哪些阶段贡献了 ITL

GLM 双机，常规 72K 的三个 `--arm` 为 `baseline_tp8`、`baseline_dp8_ep8`、
`hisparse_dp8_ep8`，标签与 arm 同名。128K 用 131072 tokens；两个 DP8 跑完整 78 层，
TP8 另用 18/30 层估算，分别叫 `baseline_tp8_18L`、`baseline_tp8_30L`。

```bash
run glm_72k_bs8 "$PY" "$S/bench_glm51_bs8_profile.py" --arm baseline_dp8_ep8 \
  --tag baseline_dp8_ep8 --run-root "$B/glm51_bs8_breakdown_20261203" \
  --host-a "$H0" --host-b "$H1" --proxy-port 8195 --levels 8 \
  --prompt-len 72000 --num-layers 78 --measure-s 20 --profile-s 1
run glm_128k_bs8_18l "$PY" "$S/bench_glm51_bs8_profile.py" --arm baseline_tp8 \
  --tag baseline_tp8_18L --run-root "$B/glm51_128k_bs8_breakdown_20261203" \
  --host-a "$H0" --host-b "$H1" --proxy-port 8195 --levels 8 \
  --prompt-len 131072 --num-layers 18 --measure-s 15 --profile-s 0.4
```

128K DP8 的 profile 是 1 秒。收齐 `summary.json` 与每组 8 份压缩 trace，分别运行
`"$PY" "$S/analyze_glm51_bs8_breakdown.py"`、`"$PY" "$S/analyze_glm51_128k_bs8_breakdown.py"`，
再运行同目录 `plot_glm51_bs8_paper_simple.py`、`plot_glm51_128k_bs8_paper_simple.py`。
128K TP8 采用 `T18 + 5 × (T30 − T18)`，不是实测 78 层。

```bash
run m4_bs8 "$SV" "$M/prof_m4_512k_4sys_breakdown.py" --mode ukv \
  --tag ukv_pp2tp4_512k_bs8 --host-a "$H0" --host-b "$H1" --front-port 8195 \
  --prompt-len 524288 --bs 8 --measure-s 20 --profile-s 2
```

Mistral 对应目录 `$R/m4_512k_4sys_prof_20261203/`。另测 `nonukv`、`base_dp8`、`hisparse_dp8`，
tag 分别为 `nonukv_pp2tp4_512k_bs8`、`base_dp8_512k_bs8`、`hisparse_dp8_512k_bs8`。
运行 `"$PY" "$F/analyze_m4_512k_bs8_4sys_breakdown.py"` 前还要补
`ukv_pp2tp4_512k_bs8_optA`。`--mode` 仍是 `ukv`，要核对原 Opt A 的 `--extra-d-env`；
仅改 tag 不构成消融。输出 `data_m4_512k_bs8_decode_breakdown_4sys.json` 和同主题图件。

<a id="leash"></a>

## 9. E10：LEASH 仿真、硬契约和动态 KV 路由

三种实验回答不同问题。仿真扫描共享比例和路由阈值；GLM 真机验证静态契约；
Mistral 的 `kv_bal` 方案不使用相同的静态借出比例。**不要把模拟器的最优阈值直接当作真机结果。**

### 9.1 CPU 模拟器

入口在开发分支 [leash_sim](pd_dsv4_run/leash_sim/)。在新的工作副本中准备原始
`cc-traces-weka-062126-256k/traces.jsonl`，不是第 3 节三种裁剪版。
模拟器预热 1800 秒、统计 3600 秒、排空 900 秒，3P2D 默认 lanes
32/48/64/80/96/128/160/192。16 seeds × 5 策略 × 7 比例 × 8 lanes = 4480 点。

```bash
cd "$F/leash_sim"
"$PY" workload.py "${WEKA256:?需指向原始 traces.jsonl}"
run leash_sim "$PY" sweep.py --topology 3p2d --seeds 16 --procs 32 \
  --tag _smcut_v2_dv2 --policies lwg ftg:10 ftg:15 ftg:20 ftg:50 \
  --lends .5 .6 .7 .75 .8 .85 .9 \
  --set pp_mode=v2 lender_speed=1.36 free_speed=2.07 tail_scale=1.28 itl0_ms=41.6 itl1_ms=.89
```

等 sweep 完成后，检查 `wc -l` 应为 4480。脚本新写的是 `.jsonl`；若从旧归档恢复则用 `.jsonl.gz`。

```bash
cd "$F/leash_sim"
SIM=results/sweep_3p2d_smcut_v2_dv2.jsonl
"$PY" bootstrap.py "$SIM" --boot 300 --ttft 100 --itl 80 --json results/boot_3p2d_smcut_v2_dv2.json
"$PY" analysis/constraints.py "$SIM" lwg:5 ftg:20 --json results/constraints_3p2d_smcut_v2_dv2.json
```

`bootstrap.py` 的 TTFT/ITL 限制用于选择可持续点，与 E4 的逐请求联合 SLO 不同。
`workload.py` 生成本地缓存；切换 trace 时重新构建，不复用上一组缓存。

### 9.2 GLM 149K：40 卡 3P2D

两对 P/D 共置实例占 4 台 32 卡，独立 helper P 跨另两台各占 4 卡，合计 **6 台、40 卡**。
不是每台用满。先配置 `run_3p2d_glm51_leash.py` 的 lender 和 helper 主机，运行 `--gate-only`
的独立测试标签。正式组 P64、600+240 秒，`x` 依次取 60/70/75/80，对比 `lwg` 与 `ftg`。

```bash
LR="$R/leash_3p2d_v4_20261205"
x=75
run "glm_lwg_x$x" "$PY" "$S/run_3p2d_glm51_leash.py" --run-root "$LR" \
  --tag "x${x}_p64_lwg" --parallel 64 --duration 600 --grace 240 \
  --lend-frac "0.$x" --leash-policy lwg --leash-theta 75
run "glm_ftg_x$x" "$PY" "$S/run_3p2d_glm51_leash.py" --run-root "$LR" \
  --tag "x${x}_p64_leash_th75" --parallel 64 --duration 600 --grace 240 \
  --lend-frac "0.$x" --leash-policy ftg --leash-theta 75
```

另外补 `x75_p64_leash_th20`（仅将对应 ftg 的 theta 改为 20）。对每个新 case 运行
`summarize "$LR/x75_p64_leash_th75" 300` 等，核实 `summary_steady300.json` 不缺失，
否则绘图会回退 full。准备好模拟器的 `boot_3p2d_smcut_v2_dv2.json` 后运行
`"$PY" "$F/plot_paper_leash_3p2d_validation.py"`。
**已知异常**：本地历史 `x75_p64_lwg/status.json` 是 `failed_rc_1`，但绘图缓存有该组。
重新报告前需单独复核或重跑，不能仅凭有汇总就认定成功。

### 9.3 Mistral 512K：从无约束到 KV-Balanced

单组仍为 6 台 40 卡；历史 A/B 并行方案共享两台 helper 的不同 GPU 半区，合计 10 台 80 卡。
单组复跑即可。`--cluster A/B` 指向硬编码主机表，需适配，不能让两组清理彼此的进程。
下面是 `kv_bal` 样例。传 `--gate-only` 时换独立 tag；正式回放使用新的 benchmark ID。

```bash
LM="$R/leash_3p2d_mistral4_512k_20261206"
TAG=ab_p32_leash_kvbal_g48_p8_fastcpv2
test ! -e "$LM/$TAG" && run m4_kvbal "$SV" "$M/run_3p2d_mistral4_leash.py" \
  --cluster B --tag "$TAG" --run-root "$LM" --parallel 32 --duration 600 --grace 240 \
  --max-model-len 786432 --max-context-length 750000 --mtp-k 3 --pp-partition 35,37 \
  --lend-frac 0 --leash-policy kv_bal --leash-theta 20 --leash-local-kv-guard .48 \
  --leash-spill-kv-cap .88 --leash-import-kv-cap .96 --leash-import-probe-timeout 8 \
  --import-max-reserve-blocks 8192 --metrics-poll-interval .2 --also-run-20k-gate \
  --benchmark-id "m4_kvbal_$(date +%s)"
```

主对照按 [TAGS](pd_dsv4_run/plot_paper_leash_mistral4_512k_20261207.py) 替换下列项，
其余参数与历史 `status.json` 核对。`guard / spill / probe` 分别代表上例三个开关，
probe 单位是秒。

- `ab_p32_baseline_lwfree_fastcpv2_r3`：`lw_free`，A，`0.55 / 0.85 / 0`。
- `ab_p32_leash_atlive_guard55_fastcpv2_r2`：`at_live`，B，`0.55 / 0.85 / 20`。
- `ab_p32_leash_kvbal_g48_p8_fastcpv2`：`kv_bal`，B，`0.48 / 0.88 / 8`。
- 脚本还加载 `ab_p32_baseline_lwfree`、`ab_p32_rootA_fastcp_guard55` 做早期对照。
  这两个点使用过较早的控制面实现，不能给新结果改名来补。参见
  [LEASH 交接](pd_dsv4_run/HANDOFF_leash_3p2d_mistral4_512k_optimization_20261206.md)
  和[控制面优化报告](pd_dsv4_run/REPORT_leash_3p2d_mistral4_rootA_and_controlplane_opt_20261206.md)。

```bash
"$PY" "$M/inspect_leash_run.py" --skip 60 "$LM/$TAG"
"$PY" "$F/plot_paper_leash_mistral4_512k_20261207.py"
"$PY" "$F/plot_baseline_kv_stall.py"
```

图件包括 `slo_goodput_2panel`、`stall_timeline_2panel`、`stall_spin_2panel`、
`kv_oversub_2panel`、`rank0_chunk_kv_2panel`、`ablation_2panel`。脚本还依赖 AIPerf 导出、
`metrics_timeline.jsonl`、`requests.jsonl`、`handoff.jsonl` 和 rank 日志。
当前 `at_live` 缺 `pair_g2/prefill_dp0_pp0.log`，控制面消融回退到源码中的固定耗时。
要重算该柱，必须从对应机器收回日志。`gate_passed=true` 与 `gate_exact_match=true` 不等价。

额外的 [idle-fit A/B 控制器](pd_dsv4_run/run_leash_idle_fit_ab_20261207.sh) 是另一个实验。
先离线 `bash "$F/run_leash_idle_fit_ab_20261207.sh" check` 和 `plan` 核对源码契约。
准备专用拓扑、可信 `LEASH_KNOWN_HOSTS` 和已有服务条件后，才可在独立 tmux 中用
`start RUN_ID`；用 `review RUN_ID` 或 `review-archive RUN_DIRECTORY` 复核。
这是 `at_live` 的开关对照，不是 `kv_bal` 主结果。

<a id="extra"></a>

## 10. 补充实验与早期版本

以下用于追溯演化、定位性能原因或核对旧图，不能直接混入 E4。先看各自报告的资源条件。

- **首 token 延迟**：[三模型均值](pd_dsv4_run/plot_paper_ttft_mean_3models.py)
  `"$PY" "$F/plot_paper_ttft_mean_3models.py"` 的 Mistral 读取 `opt_v1`。
  [原始吞吐 Pareto](pd_dsv4_run/plot_paper_mistral4_raw_throughput_pareto.py)
  读取 `sweep_3sys_p4_to_p32_dspark3_isl512k_opt_v1.json`，与 E5 输入不同。
- **Mistral P24 严格 TTFT 诊断**：[报告](pd_dsv4_run/REPORT_mistral4_p24_15s_ukv_vs_dp8_20261207.md)。
  [采集器](pd_dsv4_run/run_mistral4_p24_reqtrace.py) 给 TraceLab v5 增加请求跟踪，固定 4 节点并校验
  v5 脚本指纹；审查并适配主机与托管方式后，`run reqtrace "$PY" "$F/run_mistral4_p24_reqtrace.py"`。
  用[配对分析](pd_dsv4_run/analyze_mistral4_p24_reqtrace.py) `--ukv` 指向 `$TLMR/ukv_tp4/`
  下的 `p24_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v5_warmnvls_wire_reqtrace_20261207a`，
  `--base` 指向 `$TLMR/base_dp8/p24/base_dp8_dspark3_p24`，标准输出保存为 `paired_reqtrace.json`。
  此处为 25 ms/15 s，不能用带计时版本替代正式吞吐。
- **Indexer / MLA / MTP**：[Indexer WP1/WP2](pd_dsv4_run/REPORT_decode_batch_split_indexer_wp1_wp2_20261127.md)、
  [MTP 整步图](pd_dsv4_run/REPORT_ukv_mtp_full_step_graph_and_dpm_20261127.md)。
  `run bsi "$PY" "$S/bench_bsi_ab_dsv32.py" --mode ukv_tier1_hg18 --model-family dsv32 --host-a "$H0" --host-b "$H1" --proxy-port 8195 --tag bsi_ukv`，
  `--mode` 另选 `base2_tp8`、`base3_pp2`。WP2 改用 `bench_hisparse_wp2_20261127.py`
  加 `--model glm51 --mode ukv_dp4 --run-root "$B/wp2" --levels 1,4,8,16` 及同类主机、端口、tag；
  对应 `analyze_bsi_profile.py`、`analyze_wp2_pareto.py`。主图的 BS-MLA 是后续 WS-1A。
- **MoE offload**：[报告](pd_dsv4_run/REPORT_glm51_moe_offload_p_node_prefetch_vs_uva_20261124.md)。
  `run moe_prefetch "$PY" "$S/bench_moe_offload_p_node.py" --host "$H0" --tag moe_prefetch --mode prefetch`；
  另选 `baseline`、`uva`。这是 P 节点权重路径，不是 E3 的 KV 互联对照。
- **大集群 4P4D/5P3D**：[DSV3.2 对比](pd_dsv4_run/REPORT_dsv32_ukv_hisparse_base3_4p4d_agentx_20261126.md)、
  [GLM NVLS](pd_dsv4_run/REPORT_glm51_ukv_nvls_v3_cta4_128card_agentx_20261124.md)、
  [V4-Pro 5P3D](pd_dsv4_run/REPORT_hg18_prefill_oob_and_decode_host_opt_64card_20261119.md)。
  分别以 `$S/run_4p4d_{dsv32,glm51}_dp4.py` 的四对 `--pairs` 和
  `$S/run_64card_5p3d_hg16_k1_20261118.sh` 为入口参考；HG16 不等于 HG18。
  旧 8 NIC P320 可按[基线逐步复现说明](pd_dsv4_run/REPRO_nonukv_e8m_8nic_p320_20261118.md)
  重建；从 `pd_dsv4_run/scripts3m_p2imp/launch_5p3d_p320_p2imp_v3_nixlspec.sh`
  追踪 0-token 辅助回导。报告标题里的 128 卡可能是两组各 64 卡并行，按单个 case 的主机表核算。
- **P2 Import 独立验证**：取 `p2-import` 的 `f90a8b2452`，在该 checkout 的
  `pd_dsv4_run/p2import/` 内先核对 `group_g.env`、`common.env` 和 `queue_p2i.sh` 的 hooks。
  `run p2i bash ./run_p2i.sh group_g.env "$LOGROOT/p2i" 32:1800` 是一个并发 32 的调用示例，
  不是历史论文选点。`CASE` 格式为 `并发:秒数`，`0` 秒只执行 hooks；用 `analyze_p2i.py`
  核查交接，设计与报告见该分支 `pd_dsv4_run/DESIGN_zero_token_import.md` 和 `REPORT_p2_import_handoff.html`。
- **早期 V4 传输**：匹配 `transfer_opt` 的编译环境和 recorder 目录后，
  `run rows "$SV" "$F/bench_peer_fetch_rows.py" --record "$RECORD" --ctas 4 --configs mode6,mode9-page,mode9-token --verify`。
  [系统 README](README_UNIFIED_KV.md) 中的长上下文、MPS、PP 和精度检查属于这一开发线。
- **Qwen 探索**：[Phase 0 报告](pd_dsv4_run/REPORT_qwen38_phase0_hisparse_gate_20261124.md)。
  `run qwen "$PY" "$F/bench_fixed_bs_qwen38_1p1d.py" --mode hisparse --host-a "$H0" --host-b "$H1" --proxy-port 8195 --tag qwen_hs --kv-cache-dtype bfloat16`，
  对照 `--mode non_hisparse`。Qwen 不属于 E4 的三个模型。

<a id="branches"></a>

## 11. Git 分支逐一索引

下面的 SHA 是日期快照，不是“这个分支的一切实验都由该提交生成”的声明。50 个本地分支
均有同名远端，另有 8 个远端独有分支（标注为“仅远端”）。同 SHA 的引用不是不同实现。
在完整 clone 中可执行 `git show --no-patch origin/分支名` 或
`git diff --stat origin/分支甲 origin/分支乙 -- vllm csrc`。若按 §2 单分支克隆，
需为要对比的分支另取 checkout；不要切换正在服务的树。

### 11.1 复现起点与基线

- `repro/ukv3m-20261229` · `7089cf8a59`：独立历史；E1–E10 的部署源码、实验驱动、依赖修改和还原工具。**先从这里恢复**。
- `unified_kv_deepseekV4_flash` · `228139734a`：DeepSeek V4 开发主线、论文图件、分析、复现报告和控制脚本。不是最终多模型部署树的全集。
- `main` · `cc1d020d01`：fork 保存的上游基线，MRV2 双向前缀支持阶段。不是在线实验脚本中 `Base` 的通用版本。
- `lserve` · `e367fe46e3`：远端默认分支，早期 LServe P/D 分离、阻塞推理首 token 正确性基线。
- `worktree/agentx-repro-upstream` · `e8871ad9f6`：上游复现副本，修正 V4/V4.1 `wo_a` BF16 和 connector 指标兼容。
- `worktree/qwen38-hisparse` · `439d7c79d2`：Qwen HiSparse、Mooncake、NUMA 和卸载适配，也是 Mistral DP8 的 `v2_upstream` 路径来源。
- `exp/unified-kv-miss-rate-study` · `65bcc106af`：缺页 recorder、局部性、writeback batch 分析和 §7.3 的历史 trace 回放。
- `worktree-mooncake-store-report` · `a240410226`：Mooncake Store 实验 HTML 报告快照，不是新服务实现。

### 11.2 传输、流水线与推测解码

- `transfer_opt` · `45aa992b85`：按行 copy mode 9、token 编址 staging、部分 checkpoint。历史上游配置指向别的分支，取同名远端时写全 `origin/transfer_opt`。
- `unified_kv_deepseekV4_mode9_atrex` · `1e586b5741`：A2 v42 行搬运引擎候选，默认 3+1 CTA 网格，用于与早期 mode 9 比较。
- `ukv-q2opt-1103` · `8d6ee6ee9c`：消费者 decode 路径优化，跳过冗余 restore、分段 warm READ。
- `ukv-q2opt-1103-pre-squash` · `c4f846814f`：上述优化压缩提交前的逐步版本，适合逐项归因。
- `ukv-q2opt-ppbubble` · `759f03d5aa`：PP 相位均衡、稳态元数据批量刷新和异步发送，排查流水线空泡。
- `ukv-ppb-atrex` · `37f1f55f37`：PP 与 ATREX 组合，消费者加载准入脱离引擎关键路径并记录阶段时间。
- `ukv-ppb-atrex-pre-rebase` · `60b0bde075`：上述组合变基前的历史，供比对提交与回归。
- `ukv-ppb-mtp` · `f505df65b3`：V1 PP 解码节拍下的 MTP 草稿生成和验证，生产端省略不需要的取回。
- `ukv-mtp-c4a-tokbuf` · `024f79c2c0`：MTP 下 C4A、token buffer、稀疏 SWA、准入重叠和草稿读取。
- `ukv-hg16-decode-opt` · `77c3dc6aba`：从 HG16 延伸到 HG18–20 的 decode/host 路径、单缓存远端尾部、图池生命周期；不是冻结的 HG16。
- `ukv-hg20-1m` · `f31593fd73`：在前者之上将页上限扩展到 16384，并修正 1M 长上下文记录顺序。

### 11.3 Prefill、KV 容量与辅助调度

- `ukv-p-profile` · `38c71fd5c3`：P 端准入失败诊断、KV census、按空闲块裁剪 prefill chunk。
- `ukv-p-host-gap` · `8843bf901f`：主机空洞、非阻塞控制通道、多层 warm READ 合并、5P3D 路由与 UCX 修复。
- `ukv-p-host-gap-unsquashed` · `51ddc94763`：主机时间线与 step report 调度实验的细粒度历史。
- `ukv-p-warm-release` · `6574cb6f06`：warm release 开发阶段；允许等待设备时处理带外 RPC，改变释放信息返回时机。
- `ukv-compressor-halo` · `dcf52b5204`：只保留 V4 compressor 窗口尾部，降低 P 端瞬态 KV 占用。
- `ukv-p-kv-capacity` · `b3b203e005`：按 cache 类型拆分 P 端 KV、SWA 尾部保留、跨 PP stage 平衡。
- `ukv-p-close-gap` · `e0b986e748`：在容量诊断版本上避免生产端最后一个 prefill chunk 被错分成 decode。
- `ukv-d-preempt-resubmit` · `5c036e68e3`：D 端抢占后的 handoff 请求重新由 P 提交。
- `ukv-d-preempt-resubmit-presquash` · `ffd4f5d727`：重提机制压缩提交前的代理、流式结束与调度细节。
- `ukv-p-opt-dfix-combo` · `c9b352d72b`：P 端优化加 D 端抢占请求结束及流式 finish 修复；区别于完整重提链。
- `p2-import` · `f90a8b2452`：零 token 跨 connector 导入和交接，`pd_dsv4_run/p2import/` 有代理、驱动、环境及分析。
- `leash` · `5c4f242c49`：早期 ledger、调度器、代理与指标原型。E10 真机请用快照的两棵 `_leash` 树。

### 11.4 模型适配和测量专用分支

- `ukv-glm51-adapt` · `2422f74e73`：GLM-5.1 适配、Humming、调度和传输链整合。
- `ukv-glm51-dp4ep4` · `08f1b1b938`：DP4/EP4、NVLS、warm pull、PP token ring，以及 Mistral/MiniMax 评估材料。
- `ukv-glm51-p40-bd` · `facafbf740`：GLM P40 的逐轮 NVLS trace ring、两级 miss 统计；用于拆解，不代替无追踪的主实验。
- `ukv-mistral4-nvfp4` · `dd9c336d49`：Mistral-Large-4 NVFP4、稀疏注意力和 DSpark 支持；参考移植历史。
- `ukv-mistral4-attn-trace` · `f08a7fe1e3`：在 Mistral 适配中加入逐轮 fetch 追踪，便于对照常规版本。
- `ukv-mistral4-nvls-trace` · `e0a5a7d8ec`：基于 786K Opt v1 的 P 侧 trace ring、D 侧时间戳和 token-buffer 命中统计，参见 §8.3。
- `ukv-nvls-opt` · `c098013de6`：256 线程、三级流水的 NVLS 快速核和 P 本地 push ring。
- `ukv-nvls-hot-wb` · `2bfd9b3163`：在快速核基础上增加 GPU 常驻热页写回，§8.2 对应 worktree 的分支。

### 11.5 变基与工作树恢复锚点

- `ukv/rebased` · `c4b4216bd0`：把 UKV 迁到 `transfer_opt` 后在 DeepSeek V4 Pro 上验证的快照。
- `ukv/squashed` · `90be87d590`：合并历史后的 PP 开发快照，用于比较整理前后的变化。
- `tmp/merge-oracle` · `a610f19dfe`：变基时对照合并结果的临时参照，不作为实验基线。
- `backup/mode9_atrex-pre-rebase-20261106` · `1e586b5741`：ATREX 变基前备份，当前与 mode9_atrex 同 SHA。
- `backup/ukv-dsv4-flash-pre-rebase-20261019` · `54056d134a`：10 月 19 日变基前的前缀缓存、恢复及 C4A 实验。
- `backup/ukv-dsv4-flash-pre-rebase-20261030` · `1c8f3cbb55`：10 月 30 日变基前的 PP 工作版。
- `backup/ukv-q2opt-1103-pre-rebase-20261105` · `33aa8d8046`：Q2 优化 11 月 5 日变基前的提交链。
- `worktree/pcfix-base` · `7df816aa60`：原 detached 基线，native writeback ledger、步末回收与 host 路径优化。
- `worktree/ukv-old` · `1c8f3cbb55`：原 `wt-ukv-old` 的恢复引用，等同于 10 月 30 日备份。
- `worktree/ukv-q2opt-base` · `ba12e7a79b`：`headrb1_leakfix`，PP 版本加 scheduler 与 pull worker 泄漏修复。
- `worktree/ukv-up` · `45aa992b85`：原 `wt-ukv-up` 的恢复引用，当前与 `transfer_opt` 同 SHA。

### 11.6 仅远端的历史线与自动维护

- `unified_kv_deepseekV4_flash-20261105` · `8d6ee6ee9c`：11 月 5 日冻结点，与 `ukv-q2opt-1103` 同 SHA。
- `simulate_unified_memory_pool` · `fb2be1f1f7`：早期 LServe 统一池模拟、D 侧 LRU 与 TMA 取回、资源基准。
- `optimize_performance` · `c04a3b2ccb`：早期 LServe 非阻塞推理、GPU 指针表和部分 top-k CUDA Graph 优化。
- `ye_vLLM` · `53e1debab9`：LServe decode 分配优化和 LongBench 运行说明的历史线。
- `dependabot/github_actions/actions/checkout-7.0.1` · `669f25ff64`：CI checkout 动作升级。
- `dependabot/github_actions/actions/github-script-9.0.0` · `7f20f28eac`：CI github-script 动作升级。
- `dependabot/github_actions/actions/setup-python-7.0.0` · `f30a8a85e3`：CI Python 环境动作升级。
- `dependabot/github_actions/actions/stale-10.4.0` · `8cd5c9aab1`：CI stale 动作升级。四个自动维护分支均不用于论文实验。

<a id="handoff"></a>

## 12. 交接、缺失项与复现边界

**不要把 Git 备份、运行数据备份和可运行的集群环境混为一件事。**

1. **可由 Git 恢复**：上面两个固定提交的代码和脚本、38 个变体的源码或覆盖、版本清单、
   AIPerf 补丁、各实验汇总和绘图程序中的已跟踪部分。已验证快照还原，不代表已重编全部扩展或复跑 GPU。
2. **需要单独保存**：数据集、模型版本、每点 `status.json` 和客户端日志、AIPerf 请求导出、
   summary、rank 日志、trace、`.npz`、`data_*.json`、环境镜像和主机拓扑。
   当前仓库 `.gitignore` 会过滤多数 `.json`、`.jsonl`、`.csv`、`.log` 和 `.json.gz`。
   本机先前的 `/dockerdata/.archives/dockerdata-20261229.tar.xz` 是**同盘**备份；
   另有同名 `.sha256`。在持久化副本上先用 `sha256sum -c dockerdata-20261229.tar.xz.sha256`，
   再解到全新目录。它不含隐藏目录、模型权重、动态库、VM 镜像，也不会包含 `/tmp`。
3. **临时依赖**：§7.1 的 7-way 图、§7.4 的两个采集程序、§8.2 的三个 benchmark，
   已按内容核对，快照日期的 `origin` 分支历史里都没有相同文件。`/tmp` 下的原始归约输入、
   集群清理工具以及旧环境路径也不能依赖 Git 自动重建。若要迁机，应优先补存这些自研脚本；
   数据与日志继续私有存放，不把凭据、真实主机清单或原始请求写进公开文档。
4. **仍待确认**：终稿图号与部分早期动机图的精确对应、E8 深度汇总程序、历史 `.so` 与
   当前源码是否逐一一致。现存 Mistral v5 目录里有源码已不同于 12 月 6 日报告的指纹。
   重跑时记录新指纹，不把当前目录名或旧 tag 当成版本证明。

建议每次新实验附一份私有清单，最少包括：图件和实验 ID、分支和完整 SHA、
`manifest.json` 变体名、实际加载的 Python 和扩展摘要、环境版本、输入 SHA-256、启动参数、
拓扑与缓存初始状态、窗口和 seed、成功/失败及原因、原始数据位置、分析脚本版本与输出文件名。
这样既能从新机器发起实验，也能在不占用 GPU 的情况下复查已发表数字。
