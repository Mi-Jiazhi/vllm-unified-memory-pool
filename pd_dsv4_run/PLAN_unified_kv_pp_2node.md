# 双机验证计划：Unified KV + PP + Mooncake store（M4 Flash、M5b 完整 Pro）

> 写于 2026-10-29，由单机阶段的执行者整理，交给第二台机器（下文的 **A**）上的执行者独立完成。
> 前序计划：`pd_dsv4_run/PLAN_unified_kv_pipeline_parallel.md`（§7.3、§8 的 M4 / M5b）。
> 单机阶段的全部结果：`pd_dsv4_run/PLAN_mooncake_store_unified_kv.md` §9.17（含 "M5p：半 Pro × PP2"）。
> 本文的路径、端口、环境变量都在 2026-10-29 于 B 上核实过；凡是 A 上的情况，都要在 N0 阶段实测。

---

## 0. 执行须知

- **两台机器的角色**：A = `28.12.25.181`，执行本计划的机器（用户口中的"P 节点"），做头节点；B = `28.12.128.166`，
  即单机阶段的实验机，所有冻结代码与产物都在 B 上。**两台机器都同时运行 P 和 D**（各承载一段），
  原因见 §1。"P 节点"只是执行入口，不代表它只跑 P。
- 遵守仓库根目录的 `AGENTS.md`：Python 一律用 `/dockerdata/vllm-unified-memory-pool/.venv/bin/python`；
  **不提交任何代码**；向用户解释时先讲通用原理、再讲仓库映射。
- 执行过的命令按 `history_command` 现有格式追加记录（A 上那份，结束时回传，见 §9）。
- 不要编辑正在运行的 bash 脚本（bash 是边读边执行的）；要改先停掉，改完再启动。
- 等待进程用 PID（`while kill -0 <pid>`），不要用 `pgrep -f "<含自身命令行的字符串>"`，它会匹配到等待进程自己。
- 两台机器此前都和别的实验共用过。**每个用例开跑前，两台机器的 8 张 GPU 都必须空闲**；
  发现别人的进程，停下来问用户，不要杀。
- 遇到 §10 列出的停止条件，停下来向用户汇报，不要自行绕过。

---

## 1. 原理（为什么这样部署）

**显存约束决定了必须流水线切分。** 完整 DeepSeek V4 Pro 的 checkpoint 约 806 GiB；一台 8 卡 H20（每卡约 141 GB）
放不下一个 P 引擎加一个 D 引擎各一份完整权重。流水线并行把每个引擎按层切成两段，每段只放一半的层，
每台机器放 P 的一段和 D 的同一段，权重显存刚好每卡约 103 GiB。

**数据面必须留在机器内。** Unified KV 的 D 不复制 P 的 KV，而是在解码时直接读 P 显存里的页（GPU 之间的
进程间显存共享，加上同卡多进程共享执行单元的服务），这只能在同一台机器内成立。因此只能让 D 的第 k 段与
P 的第 k 段配对，且两者放在同一台机器上：第 0 段在 A，第 1 段在 B。这样所有 KV 读取、写回、restore
都是机内的。

**跨机流量只有三类**：
1. 流水线相邻段之间的激活传输，以及末段把采样出的 token 广播回首段（集合通信，走 RDMA）；
2. 控制面：分布式进程组的初始化、头节点向远端 worker 分发调度结果的消息队列、KV 传输握手时
   获取对端元数据的控制通道（TCP）；
3. 外部 KV store 的读写（RDMA），因为 store 的内存池在 A 上，B 上第 1 段的读写要跨机。

**一致性要求**：调度器只有一个块池，一个块号同时指代两段里的对应位置，所以块的释放、restore 提交、
导出放钉都必须等**所有段、所有 TP 的 worker（共 8 个）**确认；store 的 key 按段区分命名空间，
并带上切分指纹，避免不同切分方式的数据互相命中。

单机阶段已经分别验证了"Pro 的模型形状"（半模型，PP=1，以及 PP2 × TP2）与"PP 机制"（Flash PP2 × TP2），
本计划补上**真正跨两台机器**的部署（M4，Flash）和**完整 61 层 Pro**（M5b）。

---

## 2. 拓扑与仓库映射

| | A（头节点，执行本计划） | B（`28.12.128.166`） |
|---|---|---|
| P 引擎 | 第 0 段，GPU 0–3，`--node-rank 0`，API `:8100` | 第 1 段，GPU 0–3，`--node-rank 1 --headless` |
| D 引擎 | 第 0 段，GPU 4–7，`--node-rank 0`，API `:8200` | 第 1 段，GPU 4–7，`--node-rank 1 --headless` |
| 其他 | 代理 `:8192`、驱动、Mooncake master `:50051` 与 pool owner `:50052`、MPS daemon、AgentX 客户端 | MPS daemon |

- 每个引擎 PP2 × TP4，world size 8。vLLM 多机 mp 的全局 rank = 节点号 × 4 + 本地 rank
  （`vllm/v1/executor/multiproc_executor.py` 中 `global_start_rank = local_world_size * node_rank_within_dp`），
  而 PP 下 worker 的 rank = 段号 × TP + TP 号，所以 rank 0–3 = 第 0 段在 A，rank 4–7 = 第 1 段在 B，
  正好满足"第 k 段在第 k 台机器"。多机参数：`--nnodes 2 --node-rank k --master-addr <A_IP> --master-port <port>`，
  非 0 节点加 `--headless`（`vllm/entrypoints/cli/serve.py` 的 `run_headless`）。
- **headless 节点不启动 worker 健康监控**（`multiproc_executor.py`，"if not in headless mode"）。
  头节点先死时，B 上的 worker 可能卡在集合通信里成为孤儿；每个用例结束都要清理并检查 B（§5.4），
  并专门做一次"杀头节点"的故障测试（M4_fault_head）。
- Unified KV 的全局 worker 号 = 段号 × TP + TP 号（`nixl/base_worker.py` 的 `unified_kv_worker_rank`），
  warm release 的 quorum 日志在 P 的 EngineCore（A）上，应为 `ranks=[0, 1, 2, 3, 4, 5, 6, 7] expected=8`。
- peer fetch 配对：D(k, i)（主机 k 的 GPU 4+i）↔ P(k, i)（主机 k 的 GPU i）。两台机器 boot id 不同，
  **不要设置** `UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP`（那是单机模拟用的）。
- 冻结代码：`/dockerdata/agentx_repro/trees/headpp4`（vLLM 包，含全部编译产物）+ `headpp4_ext`
  （→ `headfix_ext`：`unified_kv_{detect,lru,peer_fetch}` 三个扩展）。`headpp4` = HEAD + PP 支持（Phase 0–4）
  + `wo_a` FP8 修复 + warm release 追踪日志 + worker 退出兜底（`alarm`）。说明见 `trees/README.md`。

---

## 3. 参照数据（单机，B 上）

| 项目 | 参照 | 位置 |
|---|---|---|
| Flash 原生 P/D | PP1 × TP4：单流 16K TTFT 1.75 s / TPOT 8.2 ms，32 × 16K 墙钟 53.8 s；PP2 × TP2：1.68 s / 9.2 ms，52.8 s；跨启动 TV 0.072 / 0.077 | §9.17 M1 |
| Flash Unified KV | PP1：2.07 s / 10.5 ms，62.8 s；PP2 × TP2：1.96 s / 12.9 ms，78.8 s；第二次请求 restore 命中 12,032 / 31,232 / 44,032 | §9.17 M2 |
| Flash store | S1：0 差异；关闸门（2,048 token）：只在第 1–21 组（21 个 C4A 组）有差异；中间分叉命中 16,384 / 20,480 | §9.17 M3 |
| Flash 压测（32 客户端 30 min） | PP2 × TP2：约 1,000 请求 0 错误，约 142 tok/s，TTFT p50 53.6 s，TPOT 15.2 ms；PP1：1,203 请求，166.8 tok/s | §9.17 M2 压测表 |
| AgentX ukv-store p128（PP1 × TP4，`headck4` final，按步写开） | 总复用 **92.1% / 92.1%**（本地 38.5 + store 53.6；36.2 + 55.9），0 致命，restore / 导出 100%；r2：897 请求，316 tok/s，TTFT 均值 33.7 s，ITL 均值 206 ms | B：`/dockerdata/agentx_repro/runs/sweep_headck4_final_ck1_20261025_2346_r{1,2}` |
| 半 Pro（31 层 ≈ 完整 Pro 第 0 段） | PP1 × TP4：每卡权重 103.1 GiB，P / D KV 20.1 / 13.6 GiB（Unified KV）；PP2 × TP2：105.0 GiB；store 三项通过；压测 0 错误 | §9.17 M5a、M5p |
| 多轮对话（Flash PP1） | chat / tools 第二轮 store 命中到回答边界（如 12K：12,544），thinking 只到 prompt 边界 | `PLAN_mooncake_store_unified_kv.md` 多轮对话表 |

---

## 4. N0：环境准备（全部在 A 上执行，约 1 小时）

**2026-10-29 已从 B 实测的 A 的情况**（执行时再核对一遍）：

| 项目 | A（`28.12.25.181`） | 处理 |
|---|---|---|
| GPU / 驱动 / CUDA / RDMA / 临时端口 | 8 × H20-3e 空闲，`535.247.01`，CUDA 13.0，`mlx5_bond_1..8`，`32768 60999`，与 B 相同 | 无 |
| SSH | sshd 与客户端默认端口都是 36000；A ↔ B 双向免密已通 | 无 |
| 时钟 | 与 B 相差约 3 ms | 无 |
| 两个模型 snapshot | **已存在且与 B 一致**（文件清单 + 大小指纹、`config.json`、`model.safetensors.index.json` 哈希都相同） | **不拷**，只做 §4.4 的复核 |
| uv / Python | `uv 0.11.26`（B 0.11.25），`cpython-3.12.13`，链接结构与 B 相同 | 不同步 |
| `/dockerdata/.vllm` | **另一套环境**：vLLM `0.23.1rc1`（precompiled）、torch `2.11.0+cu129`、nixl `1.4.1`（B 是 vLLM dev15501、torch `2.11.0+cu130`、nixl `1.3.0`） | **不要动它**；B 的环境拷到 `/dockerdata/.vllm_ukvpp`（§4.3） |
| 仓库、AgentX、冻结树、LongBench 数据 | 都不存在 | 从 B 同步 |
| `rsync` | **两台机器都没有** | 一律用 `tar` 经 SSH 管道传输 |
| 磁盘 | `/dockerdata` 所在卷剩余约 2.2 TB | 足够 |

两台机器的 `/dockerdata` 是各自本地的 xfs 卷（不是共享存储）。`df /dockerdata` 只显示几百 MB 已用，
那是目录配额的统计口径，不是卷的真实占用。

### 4.1 地址与 SSH

两台机器都没有 `ip` 命令，用 net-tools 的 `ifconfig` 取 `bond1` 地址（`bond1` 走 TCP，
`bond2`–`bond9` 是 8 张 RDMA 网卡，地址在 28.11.x 网段）：

```bash
ifconfig bond1 | awk '/inet /{print $2}'     # A 应为 28.12.25.181
```

`A_IP=28.12.25.181`，`B_IP=28.12.128.166`。两台机器的 sshd 都监听 36000，`/etc/ssh/ssh_config` 也都把默认端口设成了
36000，所以 ssh / scp 不用再加 `-p`。复核双向免密：

```bash
ssh -o BatchMode=yes root@$B_IP hostname
ssh -o BatchMode=yes root@$B_IP "ssh -o BatchMode=yes root@$A_IP hostname"
```

之后所有脚本用 `SSH_B="ssh -o BatchMode=yes -o ServerAliveInterval=30 root@$B_IP"`。

### 4.2 两机空闲

```bash
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
pgrep -fa "vllm|mooncake_master|mooncake_client|nvidia-cuda-mps" | grep -v pgrep
$SSH_B 'nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; pgrep -fa "vllm|mooncake_|nvidia-cuda-mps" | grep -v pgrep'
```

8 卡都应是个位数 MiB。B 上有一个 Claude Code 会话进程，命令行里带 "mooncake" 字样，它不匹配
`mooncake_master` / `mooncake_client`，不要动它。

### 4.3 同步（从 B 拉到 A，路径与 B 一致；用 tar 经 SSH 管道）

两台机器都没有 rsync。下面的 `pull` 在 B 上打包、在 A 上解包（`-p` 保留权限，`-h` 时解引用符号链接）：

```bash
pull() {  # pull <B 上的父目录> <A 上的父目录> [tar 选项与成员...]
  local src=$1 dst=$2; shift 2
  mkdir -p "$dst"
  $SSH_B "tar -C '$src' -cf - $*" | tar -C "$dst" -xpf -
}
# 1) 虚拟环境（约 12 GB）拷到新路径，A 原有的 /dockerdata/.vllm 不动
test -e /dockerdata/.vllm_ukvpp && { echo "/dockerdata/.vllm_ukvpp 已存在，停下来问用户"; false; }
mkdir -p /dockerdata/.vllm_ukvpp
$SSH_B "tar -C /dockerdata/.vllm -cf - ." | tar -C /dockerdata/.vllm_ukvpp -xpf -
# B 的环境里有 65 个控制台脚本的 shebang 和 5 个 activate 脚本写死了 /dockerdata/.vllm（其余文件没有）；
# 在 A 上这条路径是另一套环境，改成经仓库 .venv 链接（mooncake_master 等 21 个脚本本来就是这么写的）
cd /dockerdata/.vllm_ukvpp/bin
grep -l '^#!/dockerdata/\.vllm/bin/' * | xargs -r sed -i '1s|^#!/dockerdata/\.vllm/bin/|#!/dockerdata/vllm-unified-memory-pool/.venv/bin/|'
sed -i 's|/dockerdata/\.vllm\b|/dockerdata/.vllm_ukvpp|g' activate activate.csh activate.fish activate.nu activate.bat
grep -rIl --exclude-dir=__pycache__ '/dockerdata/\.vllm\([^_]\|$\)' /dockerdata/.vllm_ukvpp | head   # 应无输出
cd -

# 2) 仓库：只要代码和小文件（运行产物约 21 GB，不要）
pull /dockerdata /dockerdata --exclude=.git --exclude=runs --exclude=sha --exclude=profiles \
  --exclude='*.npz' --exclude='*.pt' --exclude='*.log' --exclude='*.jsonl' --exclude='*.tsv' \
  vllm-unified-memory-pool
# 仓库里的 .venv 是指向 /dockerdata/.vllm 的符号链接，原样带过来了；在 A 上必须改指新路径
ln -sfn /dockerdata/.vllm_ukvpp /dockerdata/vllm-unified-memory-pool/.venv
readlink -f /dockerdata/vllm-unified-memory-pool/.venv                     # 应为 /dockerdata/.vllm_ukvpp
/dockerdata/vllm-unified-memory-pool/.venv/bin/python -c \
  "import sys, torch, nixl; print(sys.prefix, torch.__version__)"           # 应为 .../.venv 与 2.11.0+cu130
head -1 /dockerdata/vllm-unified-memory-pool/.venv/bin/mooncake_master      # 应指向 .venv/bin/python

# 3) 单机参照用例的输出（精度、性能对比要用；只拷小文件）
R=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027/runs
mkdir -p $R
$SSH_B "cd $R && find . \( -name outputs.jsonl -o -name perf.jsonl \) -print0 | tar --null -T - -cf -" | tar -C $R -xpf -

# 4) 冻结树与扩展（headpp4 在 B 上与其他树共享硬链接；打包时只取这两棵，自动转成实体文件）
pull /dockerdata/agentx_repro/trees /dockerdata/agentx_repro/trees headpp4 headfix_ext README.md
ln -sfn /dockerdata/agentx_repro/trees/headfix_ext /dockerdata/agentx_repro/trees/headpp4_ext

# 5) AgentX 框架（脚本、env.sh、aiperf 客户端 venv 约 785 MB；不要 runs / trees / vllm-venv）
pull /dockerdata /dockerdata --exclude=agentx_repro/runs --exclude=agentx_repro/trees \
  --exclude=agentx_repro/vllm-venv agentx_repro
mkdir -p /dockerdata/agentx_repro/runs

# 6) 数据集（HF 目录里是指向 blobs 的符号链接，-h 拷实体到同一路径）
pull /dockerdata/.cache/huggingface /dockerdata/.cache/huggingface -h \
  datasets/THUDM/LongBench-v2 \
  hub/datasets--semianalysisai--cc-traces-weka-062126-256k
```

**模型不拷**：Flash（274 GB）与 Pro（806 GB）的 snapshot 在 A 上已存在且与 B 一致，只复核：

```bash
for s in /dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17 \
         /dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1; do
  c="cd $s && find -L . -type f -printf '%p %s\n' | sort | sha256sum | cut -c1-16; sha256sum config.json model.safetensors.index.json | cut -c1-12"
  echo "$s"; echo "A: $(bash -c "$c" | tr '\n' ' ')"; echo "B: $($SSH_B "$c" | tr '\n' ' ')"
done
# 2026-10-29 实测（两边相同）：Flash e7e595f3df0751d2 / 52b5a1aa8760 / 7e975ba3bef8；Pro e835932ddff888d7 / 5fe4568daee5 / a3a39b9ccb4e
```

### 4.4 一致性校验

```bash
# 文件内容指纹；跳过 __pycache__，运行目录只比脚本（A 上没有 runs/）
manifest() {
  (cd "$1" && find . -maxdepth "${2:-99}" -path '*/__pycache__' -prune -o \
     \( -type f -o -type l \) \( -name '*.py' -o -name '*.sh' -o -name '*.so' -o -name '*.json' \
     -o -name '*.diff' -o -name '*.md' -o -name 'COMMIT' \) -print0 | sort -z | xargs -0 sha256sum) | sha256sum
}
R=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run
for spec in "/dockerdata/agentx_repro/trees/headpp4 99" "/dockerdata/agentx_repro/trees/headfix_ext 99" \
            "$R/unified_kv_pp_20261027 1" "$R/mooncake_store_20261019 1" "$R/apc_restore_20261018 1" \
            "$R/mooncake_store_20261019/hooks 1" "/dockerdata/agentx_repro/scripts 1"; do
  set -- $spec
  echo "$1 A=$(manifest $1 $2 | cut -c1-16) B=$($SSH_B "$(declare -f manifest); manifest $1 $2" | cut -c1-16)"
done
# 2026-10-29 在 B 上算得（冻结树不会再变）：headpp4 6d9dd4077e2c46f6，headfix_ext 7cef8af4f921a710
# venv 太大，比文件清单与大小；bin/ 的 shebang 在 A 上改过，排除
(cd /dockerdata/.vllm_ukvpp && find . -path ./bin -prune -o -type f -printf '%p %s\n' | sort | sha256sum)
$SSH_B "cd /dockerdata/.vllm && find . -path ./bin -prune -o -type f -printf '%p %s\n' | sort | sha256sum"
```

再核对硬件与系统（应与 B 相同：8 × `NVIDIA H20-3e`、驱动 `535.247.01`、`/usr/local/cuda` 为 CUDA 13.0、
RDMA 网卡 `mlx5_bond_1..8`、临时端口范围 `32768 60999`）：

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c
/usr/local/cuda/bin/nvcc --version | tail -1
ls /sys/class/infiniband | grep bond
cat /proc/sys/net/ipv4/ip_local_port_range
nvidia-smi topo -m | head -12        # 与 B 比较，numa_bind.sh 依赖它
date +%s.%N; $SSH_B date +%s.%N      # 时钟差应在 1 s 内，日志要对时间
```

在 A 上记下同步完成时 B 上两份文档的指纹（§9 回传时用来确认 B 上没被改过）：

```bash
$SSH_B "sha256sum /dockerdata/vllm-unified-memory-pool/history_command \
  /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/PLAN_mooncake_store_unified_kv.md" > /tmp/b_doc_baseline.sha
```

### 4.5 跨机 NCCL 自检

新建 `pd_dsv4_run/unified_kv_pp_2node/nccl_2node_check.py`：每台机器起 1 个进程（GPU 0），
`init_process_group("nccl")`，对一个 1 GiB 的 bf16 张量做 10 次 `all_reduce` 和 10 次 `send/recv`，
打印带宽与结果校验。两边同时运行：

```bash
NET_ENV=(NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
         NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0 NCCL_DEBUG=INFO)
# A：
env "${NET_ENV[@]}" CUDA_VISIBLE_DEVICES=0 /dockerdata/vllm-unified-memory-pool/.venv/bin/python \
  -m torch.distributed.run --nnodes 2 --node-rank 0 --nproc-per-node 1 \
  --master-addr $A_IP --master-port 29500 nccl_2node_check.py
# B（同样的命令，--node-rank 1，经 $SSH_B 启动）
```

日志里应看到 NCCL 走 `NET/IB`、使用 `mlx5_bond_*`。这些 NCCL 设置取自本机此前跨机实验验证过的配置
（`/dockerdata/agentx_1p1d/start_pd_agentx_1p1d_xnode.sh`）：这台驱动上 `nvidia_peermem`
注册不了 NCCL 的 cuMem 缓冲区（`ibv_reg_mr EINVAL`），而且只有 `mlx5_bond_*` 能在两台机器之间走 RDMA。
自检不通过 → 停止（§10）。

---

## 5. N1：双机运行框架（约 1–1.5 小时）

在 A 上新建目录 `pd_dsv4_run/unified_kv_pp_2node/`，以单机框架 `pd_dsv4_run/unified_kv_pp_20261027/`
为蓝本写下面的脚本。单机脚本保持不动。

### 5.1 `env_2node.sh`（两台机器共用，`source` 进来）

```bash
A_IP=28.12.25.181
B_IP=28.12.128.166
SSH_B="ssh -o BatchMode=yes -o ServerAliveInterval=30 root@$B_IP"
P_MASTER_PORT=29610          # 多机进程组端口；都选在临时端口范围（32768–60999）以下
D_MASTER_PORT=29710
my_ip() { ifconfig bond1 | awk '/inet /{print $2}'; }
NET_ENV=(VLLM_HOST_IP="$(my_ip)" NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1
         NCCL_IB_GID_INDEX=3 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
         VLLM_NIXL_SIDE_CHANNEL_HOST="$A_IP"
         MC_MAX_MR_SIZE=1073741824
         MOONCAKE_CONFIG_PATH=/tmp/mooncake_2node.json)
```

- `VLLM_HOST_IP`：头节点向远端 worker 分发调度结果的消息队列用 `get_ip()` 取连接地址
  （`multiproc_executor.py` 中 `mq_connect_ip = get_ip()`），不设可能选到 RDMA 子网的地址。每台机器设自己的。
- `VLLM_NIXL_SIDE_CHANNEL_HOST`：P 的握手监听在 P 的 EngineCore（A）里，默认 `localhost`
  （`vllm/envs.py`）；它也会写进 handoff 参数的 `remote_host`，B 上的 D worker 据此连回 A。
  两台机器、两个角色都设成 `A_IP`。端口沿用单机的 P 5559 / D 5659。
- `MC_MAX_MR_SIZE=1 GiB`：大内存段一次性注册成单个 MR，退出反注册时会让主机软锁死数十秒
  （同上那份跨机脚本的注释），按 1 GiB 切。

### 5.2 Mooncake store（`mooncake_2node.sh`）

单机的 `mooncake_store_20261019/master.sh` 只适合单机：pool owner 用 `--host 127.0.0.1`，
就绪检查也连 `127.0.0.1`。它最近加了 `--rpc_address ${MOONCAKE_MASTER_RPC_ADDRESS:-127.0.0.1}`，
原因是主机上某条出向连接正好占用了 50051 作为本地临时端口，master 绑 `0.0.0.0:50051` 失败后
**静默 `exit 1`**（2026-10-29 在 B 上遇到）。双机版本要做到：

1. master：`--rpc_address $A_IP --rpc_port 50051`；
2. pool owner（A）：`mooncake_client --host $A_IP --port 50052 --master_server_address $A_IP:50051
   --metadata_server P2PHANDSHAKE --protocol rdma --device_names mlx5_bond_1 --global_segment_size "<size>"`；
   AgentX 用 256 GB，其余用 64 GB；
3. 启动前用 Python 绑定 `A_IP:50051` / `A_IP:50052` 试一次，被占就等，不要硬起；
4. 就绪检查连 `A_IP:50051` / `A_IP:50052`；
5. 停止时 `pkill -f "site-packages/mooncake/mooncake_client"` 和 `.../mooncake_master`
   （真实进程是包目录里的二进制，`.venv/bin/` 下只是 Python 入口）；
6. 每台机器写自己的 `/tmp/mooncake_2node.json`（B 上经 `$SSH_B` 写）：

```json
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "<A_IP>:50051",
  "local_hostname": "<本机 bond1 地址>",
  "global_segment_size": 0,
  "local_buffer_size": "2GB",
  "protocol": "rdma",
  "device_name": "mlx5_bond_1",
  "enable_offload": false
}
```

正确性用例只用 `mlx5_bond_1`（与单机一致）。B 上第 1 段的 put / get 会跨机走 RDMA 到 A 的 pool owner，这正是要验证的。

AgentX 框架有自己的一份 `/dockerdata/agentx_repro/scripts/store_master.sh`，问题相同，按同样方式另写双机版本。

### 5.3 `run_pd_2node.sh`（由 `unified_kv_pp_20261027/run_pd_pp.sh` 改写）

同一个脚本在两台机器上运行，用 `NODE_RANK` 区分：

- **rank 0（A）**：与 `run_pd_pp.sh` 相同地组装环境与参数，然后：
  1. 把本次用例的环境导出给 B：
     `export -p | grep -E '^declare -x (UNIFIED_KV|UKV|VLLM|NIXL|UCX|MOONCAKE|MC_|PYTHONHASHSEED|HF_|CUDA_HOME|TRANSFORMERS)' > $OUT/env_export.sh`，
     `scp` 到 B 上同一个 `$OUT`（B 上先 `mkdir -p`）；
  2. 起本机的 P、D（多加 `--nnodes 2 --node-rank 0 --master-addr $A_IP --master-port $P_MASTER_PORT`，D 用 `$D_MASTER_PORT`），环境里加 `NET_ENV`；
  3. `$SSH_B "NODE_RANK=1 bash .../run_pd_2node.sh $OUT"` 起 B 上的两段；
  4. **把 B 的日志实时并进 A 的日志**：
     `$SSH_B "tail -n +1 -F $OUT/prefill_b.log" >> $OUT/prefill.log &`（D 同理），记下这两个 PID。
     这样单机的 READY 计数（`grep -oP "Worker_(PP\d+_)?TP\d+"`）、各驱动轮询的 P 日志（`export_driver.py` 等会等导出日志）、
     以及事后分析脚本（`analyze_export.py` 读 `prefill.log` 里的页哈希行）都不用改。B 的原始日志另外保留；
  5. `wait_server` 除了检查本机 P / D 进程，还要 `$SSH_B` 检查 B 上两个进程组仍在；
  6. 代理、热身、驱动与单机相同；peer fetch READY 的期望数 = `D_PP × D_TP` = 8；
  7. `EXIT` trap：先停本机代理与 P / D，再 `$SSH_B "NODE_RANK=1 bash .../run_pd_2node.sh --stop $OUT"`，
     再杀掉两个 tail。
- **rank 1（B）**：`source $OUT/env_export.sh`，用本机的 `NET_ENV` 覆盖 `VLLM_HOST_IP` 等本机相关项，
  `setsid` 起两个 headless 进程（参数与 A 完全相同，只是 `--node-rank 1 --headless`、不带 `--port`），
  日志写 `$OUT/prefill_b.log` / `decode_b.log`，进程组号写 `$OUT/b_{p,d}.pgid`，然后退出（不要阻塞 ssh）。
  `--stop`：`kill -TERM -- -<pgid>`，等 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`（90 s），仍在就 `kill -KILL`。

两边都保留：`CUDA_VISIBLE_DEVICES=0..7`（peer fetch 按 UUID 找对端 GPU，两角色都要看到全部 8 卡），
`--device-ids 0,1,2,3`（P）/ `4,5,6,7`（D），`CUDA_HOME=/usr/local/cuda`（TileLang 给 Pro 形状 JIT 编译内核，
pip 自带的 nvcc 缺 CCCL 头文件），`numa_bind.sh` 的绑核，MPS 环境变量。

### 5.4 `case_2node.sh` 与 `queue_2node.sh`

由 `unified_kv_pp_20261027/case.sh` / `queue_m5p.sh` 改写，增加：

- MPS daemon 在**两台机器上**都重启（`case.sh` 里的 quit → `pkill -f nvidia-cuda-mps` → 清 pipe →
  Unified KV 用例再 `nvidia-cuda-mps-control -d`），B 上经 `$SSH_B` 执行；
- store 用例用 `mooncake_2node.sh`；
- 用例结束后：
  1. 把 B 上的 `$OUT`（`prefill_b.log`、`decode_b.log`、`sha/`、`ppb/` 等）拷回 A 的同一目录：
     `$SSH_B "tar -C $OUT -cf - ." | tar -C $OUT -xpf -`（B 上只写带 `_b` 后缀的日志和按 pid / 段号命名的文件，不会覆盖 A 的同名文件）；
  2. 等 120 s 后数两台机器上的 `VLLM::Worker` 进程，记入 `$OUT/orphans.txt`，应为 0；
     不为 0 时记录 `ps` 输出再 `pkill -9 -f VLLM::Worker`（前提：已确认没有别人的实验）；
  3. 两台机器各取 `dmesg -T | grep Xid | tail -5`、`/tmp/ukv-mps/log/server.log` 的最后 200 行，存进 `$OUT`；
- 等空闲的函数同时检查两台机器（GPU 显存合计 < 4000 MiB 且无 `vllm` 进程，连续 `IDLE_SECONDS`）。

### 5.5 N1 冒烟

1. **单引擎多机**：只起一个 P（Flash，PP2 × TP4，原生，无 connector），发 3 个请求。确认：
   - B 上 headless 进程起来，`nvidia-smi` 在 B 的 GPU 0–3 上看到第 1 段；
   - A 日志里 `DP group leader: ... world_size=8, local_world_size=4`；
   - 每卡显存与单机 PP2 × TP2 的同段相当。
   这一步专门暴露 `--device-ids` 在多机下是否按本机编号生效、`VLLM_HOST_IP` 是否正确。
2. **P/D 原生**：即 M4_0（下节），能跑完再进入 Unified KV 用例。

---

## 6. M4：Flash，P / D 各 PP2 × TP4，双机（约 6 小时）

公共设置（与单机 PP 用例一致）：`UKV_TREE=/dockerdata/agentx_repro/trees/headpp4`，
`UKV_P_PP=2 UKV_P_TP=4 UKV_D_PP=2 UKV_D_TP=4`，`UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128`，
`UNIFIED_KV_WARM_RELEASE_TRACE=1`（Unified KV 用例），`UNIFIED_KV_PD_MAX_MODEL_LEN=49152`（`case.sh` 默认）。
驱动与参数沿用 `unified_kv_pp_20261027/queue_pp.sh`、`queue_followup*.sh`（`APC=pd_dsv4_run/apc_restore_20261018`，
`MS=pd_dsv4_run/mooncake_store_20261019`）。

| 用例 | case 参数（ukv conserve apc restore store） | 驱动 / 关键环境 | 通过标准 |
|---|---|---|---|
| `M4_0` 原生 | `0 0 0 0 0` | `combo_driver.py`：`accuracy_driver.py`（12K / 32K / 44K，各两次）+ `perf_driver.py`（`single:4:1:16000:1 distinct:32:1:16000:16`，256 token） | 跑通；与单机 `M1_pp1` 跨启动 TV 在 0.04–0.08 量级（`compare_accuracy.py`）；记录 TTFT / TPOT / 墙钟，与 §3 对比 |
| `M4_1` Unified KV | `1 1 1 1 0` | 同上 | 8 个 D worker 全部 peer fetch READY，第 0 段（A）每个 worker 10 个 C4A 层、第 1 段（B）11 个（层切分只取决于 PP，与单机 PP2 × TP2 相同）；每次 warm release 都是 `ranks=[0..7] expected=8`；第二次请求 restore 命中 12,032 / 31,232 / 44,032；TV vs `M4_0` 与 A/A 同一水平；两机日志运行期 0 故障 |
| `M4_cross` 跨段配对反例 | `1 1 1 1 0` + D 端 `UNIFIED_KV_DEBUG_CROSS_PP_PAIRING=1` | `accuracy_driver.py` | **必须被拒**：0 / 8 READY、FATAL 退出、没有任何 KV 被读取（单机时最先由 NIXL 兼容性哈希挡住；跨机时还有 host identity 校验） |
| `M4_fault` | `1 1 1 1 0` + `UKV_INJECT_STEP_FAULT=consumer:1:40`（B 上第 1 段的 D worker 在第 40 步抛异常） | `accuracy_driver.py`，`RUN_TIMEOUT=1500` | 引擎报错退出；用例结束 120 s 后**两台机器**残留 `VLLM::Worker` = 0；日志里看到 `Worker is terminated in 90s unless it exits by then` |
| `M4_fault_head` | `1 1 1 1 0` | 驱动跑起来后，对 A 上 D 的 EngineCore 进程 `kill -9`（模拟头节点崩溃） | 观察 B 上第 1 段 D worker 是否自行退出、多久退出；**如果不退出，就是需要修的缺陷**（headless 节点没有健康监控），记录现象后由框架清理，向用户汇报 |
| `M4_3S1` | `1 1 1 1 1` | `export_driver.py`，`UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 UKV_MC_SHA=$OUT/sha UKV_EXPORT_MAX_TOKENS=128` | `analyze_export.py`：store 命中 = 本地命中，页 **0 差异**，get 全部等于 put，0 put / get 失败；key 带 `ppsplit:` 前缀，两段各写自己的组 |
| `M4_3S5b` 关闸门反例 | `1 1 1 1 1` | 同上 + `UKV_EXPORT_LENGTHS=44000 "UKV_EXPORT_PHASES=miss reset store" UKV_EXPORT_MAX_TOKENS=2048 UKV_EXPORT_IGNORE_EOS=1 UKV_INJECT_HANDOFF_PUT_DELAY_MS=15000 UKV_INJECT_HANDOFF_GATE_OFF=1` | **必须出现差异**，且只在 C4A 组（单机是第 1–21 组）；get ≠ put 计数 > 0 |
| `M4_3MF` 中间分叉 | `1 1 1 1 1` | `midfork_driver.py`，`UKV_MF_LENGTH=44000 UKV_MF_FORK=21000 UKV_MF_DOCS=2` | B 的 store 命中 = 期望（16,384 / 20,480），`pass: true`，A 的检查点全部写成 |
| `M4_stress` | `1 1 1 1 0` | `stress_driver.py`，`UKV_STRESS_SECONDS=1800 UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200`，加诊断 `UKV_SYNC_TRACE=producer UKV_SYNC_TRACE_PHASES=none "UKV_PP_BCAST_TRACE=$OUT/ppb"` | 0 错误，warm release 全部 `ranks=[0..7]`，0 次非法访问；`pp_bcast_pairs.py $OUT/ppb` 0 不一致；与单机压测（§3）对比吞吐与时延 |
| AgentX p128 × 2 | ukv-store | 见 §6.1 | 两次都 0 致命；总复用与单机 PP1（92.1% / 92.1%）差距 ≤ 2 个点；restore / 导出 / 按步写全部成功 |

`analyze_export.py`、`compare_accuracy.py`、`pp_bcast_pairs.py` 都按单机的方式用（命令见 `history_command` 2026-10-27 段）；
因为 B 的日志已经并进 A 的 `prefill.log` / `decode.log`，脚本不用改。

### 6.1 AgentX p128（双机）

单机框架：`/dockerdata/agentx_repro/scripts/{run_sweep.sh, run_case.py, start_ukv_4p4d.sh}`，
单机 PP 版的调用见 `unified_kv_pp_20261027/sweep_agentx_pp.sh`。需要的改动（另存双机副本，不改原件）：

- `start_ukv_4p4d.sh`：接受 `UKV_NNODES / UKV_NODE_RANK / UKV_MASTER_ADDR / UKV_MASTER_PORT`，
  rank > 0 时加 `--headless` 并去掉 `--port`；加入 §5.1 的 `NET_ENV`；store 配置用 §5.2 的双机版本。
- `run_case.py`：`UKV_NNODES=2` 时，MPS 在两台机器上起停；store 用双机脚本；经 SSH 起停 B 上的两半；
  把 B 的日志 tail 进 A 的 `prefill.log` / `decode.log`；peer fetch READY 期望数 = `UKV_PP × UKV_TP` = 8
  （`_peer_fetch_warmup(ranks=...)`）；等空闲检查两台机器。
- 运行：

```bash
cd /dockerdata/agentx_repro
COMMON=(UKV_VARIANT_OVERRIDE=headpp4 UKV_APC_RESTORE_TIMEOUT_S=60
        UKV_STORE_EXPORT_AT_HANDOFF=1 UKV_STORE_EXPORT_TAIL_SEGMENTS=2
        UKV_PP=2 UKV_TP=4 UKV_NNODES=2)
for r in r1 r2; do
  env "${COMMON[@]}" bash scripts/run_sweep_2node.sh runs/sweep_headpp4_2node_pp2tp4_${r} ukv-store 128
done
```

  每次约 65 分钟（预热串行发 65 个请求约 25 分钟，加 30 分钟发送窗口）。
- 分析：`python3 scripts/store_report.py <case_dir>` 看 `send window: local / store / computed` 与
  restore / 导出 / 按步写；`python3 scripts/analyze.py --output x.json --case <name> <case_dir>` 看请求数、
  TTFT、ITL、P / D KV 占用。注意 `analyze.py` 的 GPU 遥测只认本机 GPU 分组。

---

## 7. M5b：完整 Pro，P / D 各 PP2 × TP4，双机（约 4 小时）

公共设置在 M4 基础上改为：`UKV_MODEL_KIND=pro`，
`UNIFIED_KV_PD_MODEL=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1`，
`UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64`（D 的 C4A staging 每卡约 3.6 GiB，不随每卡层数减半，见单机 M5p），
`UKV_P_GPU_MEM_UTIL=0.92 UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.9`。**不要**带 `--moe-backend`
（SM90 上 MXFP4 专家只能走 Marlin，自动选择即是；Flash 用的 `triton` 不支持 DeepSeek V4 的激活与路由）。

Pro 结构：61 层，30 个 C4A 层、31 个 C128A 层，384 个专家，hidden 7168。按 vLLM 的均分规则预计第 0 段是层 0–30
（31 层，含 embedding，**正好等于单机验证过的半模型**），第 1 段是层 31–60（30 层，含 `norm` / `head`）。
启动后从日志确认实际切分，并记录每卡权重（预期约 103–106 GiB）与 P / D 可用 KV。
两段块数不同时调度器取较小值，较大那段会闲置一部分 KV，记录比例。

| 用例 | 设置 | 通过标准 |
|---|---|---|
| `M5b_1` 原生 | `0 0 0 0 0`；`combo_driver.py`：`accuracy_driver.py` 用 32 个样本、自然停止（`UKV_ACC_LENGTHS` 给 32 个值，例如 12000、24000、32000、44000 各 8 次——驱动会为每一项挑一个不同的样本；`UKV_ACC_MAX_TOKENS=384`，**不要** `UKV_ACC_IGNORE_EOS`）+ `perf_driver.py` | 回答格式正常（"The correct answer is (X)" ≥ 90%）；记录绝对正确率（见下）与性能 |
| `M5b_2` Unified KV | `1 1 1 1 0`，同上 | 8 个 READY（若切分为层 0–30 / 31–60，两段各 15 个 C4A 层）；warm release 全部 `ranks=[0..7]`；restore 命中；与 `M5b_1` 的正确率差 ≤ 2 / 32，两次请求的选项一致率与 A/A 相当，TV 在 A/A 水平 |
| `M5b_3S1` | 同 `M4_3S1` | 页 0 差异、get = put |
| `M5b_3S5b` | 同 `M4_3S5b`（2,048 token、`ignore_eos`） | 差异只在 C4A 组 |
| `M5b_3MF` | 同 `M4_3MF` | `pass: true` |
| `M5b_mt` 回答写入 store | `1 1 1 1 1`；`multiturn_driver.py`，`UKV_STORE_FRESH=1 "UKV_MC_SHA=$OUT/sha" "UKV_MT_LENGTHS=12000 32000 44000" "UKV_MT_MODES=chat thinking tools" UKV_MT_RESET=1 UKV_MT_ISOLATE=1 UKV_MT_RECOMPUTE=1`；分析 `analyze_multiturn.py $OUT` | chat / tools 第二轮 store 命中到第一轮回答的边界，thinking 只到 prompt 边界（与 §3 的 Flash 多轮表同一模式）；store 往返一致；第二轮 store vs 重算 TV 在 A/A 水平 |
| `M5b_2s` 压测 | `1 1 1 1 0`，同 `M4_stress`（含两个诊断开关） | 0 错误，0 次非法访问，quorum 全部收齐，广播配对 0 不一致 |

**绝对正确率**：仓库里还没有按 LongBench-v2 标准答案计分的脚本，新写
`pd_dsv4_run/unified_kv_pp_2node/score_longbench.py`：读 `outputs.jsonl`（每行有 `sample_id`、`attempt`、生成文本），
用 `compare_accuracy.py` 同样的正则 `correct answer is \(?([A-D])\)?` 取选项，与
`/dockerdata/.cache/huggingface/datasets/THUDM/LongBench-v2/data.json` 中同 `_id` 的 `answer` 比较，
按 attempt 分别输出正确率与无法解析的条数。32 个样本的二项分布噪声约 ±3 个，所以只看
"原生与 Unified KV 是否同一水平"和"是否明显异常"（如正确率接近随机的 25%、大量无法解析），不和外部榜单比。

可选（时间允许）：AgentX p64 ukv-store 用 Pro 跑一次（`UKV_MODEL_KIND=pro`、`UKV_MAX_NUM_SEQS=64`），
只看 0 致命和复用率。

---

## 8. 低频非法写的取证

单机 PP2 压测中出现过一次：P 第 0 段 TP0 的 worker 发生 `CUDA error: an illegal memory access`，
约每小时 1 次量级，根因未定位（`PLAN_mooncake_store_unified_kv.md` §9.17 的 M2 压测一段）。
双机压测时一旦出现：

1. 不要立刻清理。先存两台机器的 `/tmp/ukv-mps/log/server.log`（找 `Client {PID: ...} encountered a fatal GPU error`，
   看是哪个进程触发的）和 `dmesg -T | grep Xid`（`ACCESS_TYPE_VIRT_WRITE / READ` 与地址）；
2. 在日志里找 `UKVSYNC kv storages`（`UKV_SYNC_TRACE` 在首步打印的 KV 显存区间），判断 Xid 地址是否紧贴某段 KV 区间的末尾；
3. 看 `pp_bcast_pairs.py` 的结果；
4. 记录崩溃前最后几十秒两台机器上的日志；然后按停止条件汇报（§10），由用户决定是否重跑。

压测驱动已带 `UKV_STRESS_MAX_ERROR_RUN`（默认连续 64 个失败即停），引擎死后不会空转半小时。

---

## 9. 结果记录与回传

- 结果写进 A 上的 `pd_dsv4_run/PLAN_mooncake_store_unified_kv.md`，新增 **§9.18 "双机 PP2 × TP4（M4 / M5b）"**，
  格式参照 §9.17：先写改动与框架、再按用例给表格、最后写遗留。所有数字要能在 `runs/` 里找到出处。
- 命令记入 A 上的 `/dockerdata/vllm-unified-memory-pool/history_command`。
- 结束时回传 B：
  1. 先比对 B 上两份文档的指纹与 `/tmp/b_doc_baseline.sha` 一致（B 在执行期间没被改过）；不一致就停下来问用户；
  2. 用 tar 经 SSH 把 A 的 `pd_dsv4_run/unified_kv_pp_2node/`（含 `runs/`）、`history_command`、
     `PLAN_mooncake_store_unified_kv.md`，以及 AgentX 的 `runs/sweep_headpp4_2node_*` 拷到 B 的相同路径，例如
     `tar -C /dockerdata/vllm-unified-memory-pool -cf - history_command pd_dsv4_run/PLAN_mooncake_store_unified_kv.md pd_dsv4_run/unified_kv_pp_2node | $SSH_B "tar -C /dockerdata/vllm-unified-memory-pool -xpf -"`；
     **不要**把 A 的 `.venv` 链接或 `/dockerdata/.vllm_ukvpp` 带回 B；
  3. 两台机器都还原：停 MPS daemon、停 Mooncake store、确认 GPU 空闲。A 上的 `/dockerdata/.vllm_ukvpp`、
     仓库与冻结树是否保留，问用户（A 原有的 `/dockerdata/.vllm` 全程不动）。

---

## 10. 停止条件（停下来向用户汇报）

- A 上 `/dockerdata/vllm-unified-memory-pool`、`/dockerdata/agentx_repro` 或 `/dockerdata/.vllm_ukvpp` 在同步前已存在
  （2026-10-29 时都不存在）；任何步骤需要改动 A 原有的 `/dockerdata/.vllm`；任一台机器上有别人的 GPU 进程；
- 双向 SSH 不通；跨机 NCCL 自检失败；
- N1 冒烟失败，且 30 分钟内定位不到原因；
- 任何正确性判据不通过：页差异 > 0、get ≠ put（S1 用例）、quorum 少于 8 个 rank、
  跨段配对反例被接受、关闸门反例没有差异或差异出现在非 C4A 组；
- 出现非法显存访问（取证后汇报）；
- 头节点故障后 B 上 worker 不退出（记录现象后汇报，属于需要修的缺陷）；
- 需要改 `vllm/` 下的代码才能继续（本计划不改产品代码，只改测试框架；
  如果必须改，冻结一棵新树 `trees/headpp5`，并说明原因）。

---

## 11. 已知的坑

| 现象 | 原因与处理 |
|---|---|
| `rsync: command not found` | 两台机器都没有 rsync；用 §4.3 的 `tar` 经 SSH 管道 |
| A 上 `import torch` 得到 `+cu129`，或扩展 `.so` 报 undefined symbol | 用到了 A 原有的 `/dockerdata/.vllm`（另一套环境）。仓库的 `.venv` 必须指向 `/dockerdata/.vllm_ukvpp`（从 B 打包过来的链接指向 `/dockerdata/.vllm`，要改）；控制台脚本的 shebang 也要按 §4.3 改过 |
| `mooncake_master did not come up`，日志无报错 | 50051 被某条出向连接用作本地临时端口；master 绑定失败后静默 `exit 1`。用 `--rpc_address <具体 IP>`，启动前先试绑 |
| Pro 加载时 `KeyError: wo_a.weight_scale_inv` | `wo_a` 是 FP8；`headpp4` 已修（按 checkpoint dtype 选量化方法） |
| Pro 首次启动 TileLang 报 `cuda/atomic: No such file` | 没设 `CUDA_HOME`；两个角色、两台机器都要设 `/usr/local/cuda` |
| Pro 带 `--moe-backend triton` 启动失败 | MXFP4 下的 OAI Triton 后端不支持 DeepSeek V4 的激活 / 路由；不传该参数 |
| D 的 peer fetch 报 1002 | staging 行数不够；Pro 用 `--max-num-seqs 64` |
| 关停时每个 D worker 报 "session retained its IPC regions on shutdown" | 既有行为，PP1 也有，不算故障 |
| `dmesg` 里关停时的 ATOMIC / READ Xid | 各次运行关停时都会出现（peer-fetch 引擎与 MPS 拆除顺序），运行期出现的 WRITE 才是问题 |
| 驱动一直等不到导出日志 | B 的日志没有并进 A 的 `prefill.log`（检查 tail 进程） |
| `case.sh` 里的 `UKV_DRIVER` | 必须在解析完 `VAR=val` 参数之后再导出（单机版已修，改写时保持） |
| 等待进程永远不结束 | `pgrep -f` 匹配到了自己；用 PID 等待 |
| 单次吞吐对比 | PP 对比都只有单次运行；复用率噪声 ≥ 2 个点，AgentX 必须跑两次 |

---

## 12. 执行顺序与时间

1. N0 环境（约 1 小时，模型已就位不用拷）→ 停下来确认清单无误；
2. N1 框架与冒烟（1–1.5 小时）；
3. M4：`M4_0` → `M4_1` → `M4_cross` → `M4_fault` → `M4_fault_head` → `M4_3S1` → `M4_3S5b` → `M4_3MF`
   → `M4_stress` → AgentX p128 × 2（约 6 小时）；
4. M5b：`M5b_1` → `M5b_2` → `M5b_3S1` → `M5b_3S5b` → `M5b_3MF` → `M5b_mt` → `M5b_2s`（约 4 小时）；
5. 写 §9.18、回传、还原两台机器。

每完成一个阶段，向用户简要汇报结果再继续。
