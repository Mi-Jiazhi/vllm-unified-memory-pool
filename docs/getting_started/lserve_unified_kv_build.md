# LServe Unified KV 构建与 LongBench 测试指南

> **DeepSeek-V4-Flash(CUDA 13 / H20-3e)请改用 [`unified_kv_dsv4_env_setup.md`](unified_kv_dsv4_env_setup.md)。** 本文的 `VLLM_USE_PRECOMPILED=1 ... --torch-backend=auto` 在该分支上会装出 CUDA 12.9 的 torch 与不匹配的预编译二进制。

本文档说明如何从源码构建 vLLM Unified Memory Pool 分支，安装 LServe 相关内核，并运行 LongBench 基准测试。

## 前置要求

- Linux + 2x NVIDIA GPU(with NVLink)
- [uv](https://docs.astral.sh/uv/) 包管理器 (optional)
- CUDA 工具链（含 `nvidia-cuda-mps-control`）

---

## 1. 拉取仓库并创建虚拟环境

```bash
git clone https://github.com/Mi-Jiazhi/vllm-unified-memory-pool.git
cd vllm-unified-memory-pool

uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
```

---

## 2. 编译 vLLM（main 分支）

先在 `main` 分支上安装 vLLM 基础依赖：

```bash
git checkout -b main origin/main
VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto
```

---

## 3. 切换到功能分支并安装 LServe 内核

```bash
git checkout -b simulate_unified_memory_pool origin/simulate_unified_memory_pool
```

### 3.1 编译并安装 OmniServe 内核

```bash
cd Lserve/omniserve/kernels
python setup.py install
pip install flash-attn --no-build-isolation
```

### 3.2 编译并安装 Duo-Attention

```bash
cd ../../duo-attention/
uv pip install packaging ninja
python setup.py install
```

---

## 4. 编译 Unified Memory Pool 内核

```bash
cd ../../csrc/lserve_tma_fetch
python setup.py install
```

---

## 5. 下载 LongBench 数据集与模型

需要准备以下资源：

| 资源 | 说明 |
| ------ | ------ |
| LongBench 数据集 | Hugging Face datasets 格式 |
| `gradientai/Llama-3-8B-Instruct-Gradient-1048k` | 长上下文 Llama-3 模型 |

可通过 Hugging Face CLI 或 `huggingface-cli download` 下载，并确保本地路径与测试脚本中的 `DATA_DIR`、`MODEL_ID` 一致。

---

## 6. 启动 CUDA MPS 守护进程

MPS（Multi-Process Service）允许多个 CUDA 进程共享 GPU 上下文，部分 LServe 测试场景需要启用：

```bash
export CUDA_MPS_PIPE_DIRECTORY=/dockerdata/tmp/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dockerdata/tmp/nvidia-mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

nvidia-cuda-mps-control -d

# 确认 daemon 已启动
ps aux | grep -i 'cuda-mps-control' | grep -v grep
```

> 若目录 `/dockerdata/tmp/` 不存在，请替换为本机可用的临时目录。

---

## 7. 运行 LongBench 测试

测试脚本位于 `.sisyphus/test/`。**注意**：`submit_lserve_unified_longbench.sh` 内含多处绝对路径（如 `VLLM_ROOT=/dockerdata/vllm-unified-memory-pool`），运行前需修改为当前环境的实际路径。

### 7.1 本地直接运行 Unified KV LongBench

```bash
cd .sisyphus/test

VLLM_DISABLE_COMPILE_CACHE=1 \
LSERVE_TORCH_COMPILE_SM_CARVEOUT=4 \
LSERVE_TORCH_COMPILE_GEMM_MODE=tma \
DYNAMIC_SPARSE_TOKEN_BUDGET=512 \
LONGBENCH_DATA_FRACTION=1 \
RUN_BASELINE=1 \
MAX_NUM_BATCHED_TOKENS=32768 \
MAX_MODEL_LEN=16384 \
LSERVE_TMA_FETCH_NUM_SMS=4 \
SYNC_REQUESTS=0 \
CLIENT_CONCURRENCY=4 \
MAX_NUM_SEQS=4 \
LSERVE_UNIFIED_KV_PK_LAUNCH_AFTER_PREFILL=0 \
bash submit_lserve_unified_longbench.sh
```

### 7.2 常用环境变量说明

| 变量 | 示例值 | 说明 |
| ------ | -------- | ------ |
| `VLLM_ROOT` | 仓库根目录 | 脚本内默认路径，需按环境修改 |
| `MODEL_ID` | `gradientai/Llama-3-8B-Instruct-Gradient-1048k` | 模型 ID |
| `DATA_DIR` | Hugging Face 缓存路径 | LongBench 数据集本地路径 |
| `DYNAMIC_SPARSE_TOKEN_BUDGET` | `512` | 动态稀疏 token 预算 |
| `LONGBENCH_DATA_FRACTION` | `1` | 使用数据集比例（1 = 全量） |
| `RUN_BASELINE` | `1` | 是否同时跑 baseline 对比 |
| `LSERVE_TMA_FETCH_NUM_SMS` | `4` | TMA fetch 使用的 SM 数量 |

---

## 路径检查清单

运行测试前，确认以下路径已对齐本机环境：

- [ ] 虚拟环境已激活（`source .venv/bin/activate`）
- [ ] `submit_lserve_unified_longbench.sh` 中的 `VLLM_ROOT`
- [ ] `DATA_DIR`（LongBench 数据集）
- [ ] `FULL_ATTENTION_HEADS_FILE`（attn pattern TSV）
- [ ] MPS 目录（`CUDA_MPS_PIPE_DIRECTORY` / `CUDA_MPS_LOG_DIRECTORY`）
