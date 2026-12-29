# Unified KV 运行源码快照 · 2026-12-29

这是独立的复现分支，不是原开发分支的后续版本，也不含实验结果。
实验进程通过 `PYTHONPATH` 加载 `/dockerdata/ukv3m/agentx_repro/trees/`
下的部署副本。这些目录没有 `.git`；对它们的修改不会自动回到原 worktree。
`scripts3m` 另有独立的本地仓库，这里保存的是其工作目录里的脚本和配置。

**还原的是归档时的源文件，不承诺等于每次历史运行时的版本。** 同一目录有过
多次更新。复现实验前请核对具体日期的命令、代码指纹、模型和工作负载版本。
原仓库的控制脚本与报告索引见
[开发分支快照](https://github.com/Mi-Jiazhi/vllm-unified-memory-pool/tree/228139734a841d94e057ea7f1a289c7fa6a819b7/pd_dsv4_run)。

## 在新目录还原

使用 Linux、Python 3.12 和 uv。以下操作不连接集群，不运行实验，也不覆盖已有目录。
还原全部变体需要数 GB 空间。省略 `--tree` 会选择全部 38 个变体。

```bash
git clone --single-branch --depth=1 --branch repro/ukv3m-20261229 \
  https://github.com/Mi-Jiazhi/vllm-unified-memory-pool.git ukv-repro
cd ukv-repro
uv venv --python 3.12 .venv
.venv/bin/python restore.py --list
OUT="$HOME/ukv-restored-20261229"
.venv/bin/python restore.py --dest "$OUT" \
  --tree kc1_mistral4_p16_dp4_786k --tree kc1_mistral4_p16_dp4_786k_leash \
  --tree kc1_glm_p16_dp4 --tree kc1_glm_p16_dp4_leash
```

`OUT` 代表原 `/dockerdata` 根目录。脚本内保留了历史绝对路径、主机地址、
网络和 GPU 拓扑。使用时应将还原目录挂载为**新容器**的 `/dockerdata`，
或在副本上配置路径。不要将它覆盖到正在使用的 `/dockerdata`。
部分历史脚本会通过 SSH 启停服务、清理进程和共享内存；必须先检查入口、
主机、端口、清理范围和模型路径，仅在隔离的授权环境运行。

## 文件布局与校验

- `manifest.json`：35 个含构建源码的 `full` 变体，1 个仅含 `vllm/` 的
  `headrb1_dec1`，以及 2 个依赖外部安装包的 HiSparse 变体。
- `common/`：所有 `full` 变体都有的路径，每个路径取最常见的内容。
  `variants/<名称>/` 保存各自新增或替换的完整源文件，**不要直接运行 common**。
  不同变体的文件各自独立，修改一个不会影响另一个。
- `payload/`：按原路径保存的驱动、配置、补丁及辅助代码。包括
  `ukv3m/agentx_repro/{scripts3m,scripts3m_mistral4,scripts12n,experiments,setup}`、
  `diag_smcut`、`probes`、HiSparse TP 扩展源码和较早的 `agentx_repro` 脚本。
  `runs4p4d/glm51_cache_ablation_20261204/` 只收录两个消融驱动。
- `restore.py` 在构建前校验相对路径、可执行位和内容 SHA-256。
  `verification/` 还记录脚本、HiSparse Python 基线及代表性生成依赖的文件摘要。
- `environment/*.txt` 是服务器、客户端、HiSparse 的已安装包版本清单，
  不是可直接安装的跨平台锁文件。私有包、源码构建、系统库和镜像需另行准备。

不包含运行指标、请求回放数据、实验输出、权重、日志、Profiler 记录、虚拟环境、
编译产物或 `.so`。保留了内核运行配置、静态测试 fixture、版本及校验元信息。
原始结果的重分析或绘图仍需自己提供数据。

## 构建与外部依赖

1. 在目标容器为各角色分别准备环境。常用服务器为 Python 3.12、
   PyTorch 2.11.0+cu130、Humming 0.1.18（`server-hk0118.txt`），较早的
   `server.txt` 为 Humming 0.1.6。客户端为 AIPerf 0.12.0。
   根据变体的 `requirements/`、`pyproject.toml` 和目标平台准备构建依赖。
2. 还原目录没有 Git 元数据。完整构建时将 `VLLM_VERSION_OVERRIDE` 设成
   `manifest.json` 里对应的 `version`，并使用该树的 `setup.py`/CMake。
   `_version.py`、FlashAttention/CuTe、FlashMLA、DeepGEMM、Triton kernels 和
   FMHA 的外部生成文件由构建提供，不从某台机器的 site-packages 整体复制。
   在独立的、已准备依赖的服务器环境中，例如：

   ```bash
   TREE=kc1_mistral4_p16_dp4_786k
   SRC="$OUT/ukv3m/agentx_repro/trees/$TREE"
   SERVER="$OUT/ukv3m/venv_hk0118/bin/python"
   export VLLM_VERSION_OVERRIDE=0.1.dev15520+g1266fb636.d20261029
   export TORCH_CUDA_ARCH_LIST=9.0
   uv pip install --python "$SERVER" --no-build-isolation --no-deps -e "$SRC"
   "$SERVER" build_extensions.py --dest "$OUT" --tree "$TREE" --dry-run
   ```

   去掉 `--dry-run` 后单独构建 `unified_kv_detect`、`unified_kv_lru`、
   `unified_kv_peer_fetch`。不会覆盖已有 `_ext` 目录。对另一主树重复上述
   步骤时使用单独环境，避免 editable 安装互相覆盖。LEASH 启动器使用
   非 LEASH 的同名 `_ext` 目录；即使两棵树的 `.cu` 不同也必须显式选择，
   不要假设两者的二进制相同。`tp_mla_p2p_a2a` 等额外模块按需在各自
   `csrc` 子目录用 `setup.py build_ext --inplace` 构建。
3. 应用 AIPerf 的本地 `AIPERF_BENCHMARK_ID` 支持。仅在新建的客户端环境执行：

   ```bash
   CLIENT_SITE="$OUT/ukv3m/agentx_repro/aiperf-venv/lib/python3.12/site-packages"
   patch --dry-run -d "$CLIENT_SITE" -p1 < environment/aiperf-0.12.0.patch
   patch -d "$CLIENT_SITE" -p1 < environment/aiperf-0.12.0.patch
   ```

4. HiSparse 使用 [上游变体](https://github.com/vllm-project/vllm/pull/53592)
   的 `e75ab15c59cf29b5d37ac7dc53b31970e517bb32` 和本地修改。
   `environment/hisparse-base/vllm/` 是相对该提交的 7 个修改文件；
   构建基线时覆盖同路径文件，配套测试用 `environment/hisparse-tests.patch`。
   若已有兼容的安装，可在还原时提供 `--hisparse-package /path/to/site-packages/vllm`。
   还原工具复制外部包并依次应用基线修改和每个变体自己的覆盖文件。
   不给此参数时只还原修改文件，不能当作完整的 HiSparse 包使用。
   TP 版另需从 `trees/hisparse_pp_pull_tp_idx_ext/tp_indexer_nvls_ag.cu`
   构建 `tp_indexer_nvls_ag`（原环境 SM90a、C++20、`-O3`、链接 `-lcuda`）。
5. 使用 SMCUT 时，在对应 `diag_smcut/` 下按需执行
   `cc -O2 -shared -fPIC smcut_shim.c -o smcut_shim.so -ldl`。

## 主要实验入口

相对 `ukv3m/agentx_repro/`：

- Mistral 512K TraceLab v5：`scripts3m_mistral4/run_tracelab_mistral4_ukv_v5_wire_point.sh`
  调用 `run_4p4d_mistral4_dp4.py`，分析版本位于
  `experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n/analyze_12n.py`。
  不要用较早的 `scripts12n/analyze_12n.py` 替代它。
- 3P2D LEASH：`scripts3m_mistral4/run_3p2d_mistral4_leash.py`、
  `scripts3m/run_3p2d_glm51_leash.py`、`scripts3m/ukv_pair_proxy_leash.py`。
- GLM 和 DeepSeek：`scripts3m/run_4p4d_glm51_base3.py`、
  `scripts3m/run_4p4d_dsv32_base3.py`、`scripts3m/run_2p2d_nonukv_pp2dp4_pp2tp4.py`。

另需自行准备 `datasets/` 下的工作负载、模型及分词器、Mooncake/NIXL 服务、
网络与节点配置。个别旧诊断脚本还引用原机器上的 `/tmp/killvllm.sh`、
`/dockerdata/m4_scripts/serve_m4.sh` 或未留在部署目录里的 `*_nvlstrace` 树；
后者另见 [NVLS trace 分支](https://github.com/Mi-Jiazhi/vllm-unified-memory-pool/tree/ukv-mistral4-nvls-trace)。
请先校验依赖并在独立 tmux 中保留日志。本快照的恢复校验不等价于已完成 GPU 复跑。
