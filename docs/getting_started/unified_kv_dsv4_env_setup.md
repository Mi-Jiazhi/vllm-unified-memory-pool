# DeepSeek-V4-Flash Unified KV 环境从零配置指南

适用范围：与 2026-10-08 验证机相同的机器（8×H20-3e、驱动 535 + CUDA 13.0 前向兼容库、CUDA 13.0 工具链），仓库位于 `/dockerdata/vllm-unified-memory-pool`，只拉了源码，尚未创建虚拟环境、也没装过 vLLM。

按本文从头走完，得到的环境与验证机逐包一致；用它复现
`profile_analysis/trace128-12k-f542/host-idle-gc-20261005` 的"关自动全量回收"一轮，decode TPOT 中位数为 50.05ms（原实验 49.99/49.73ms）。

环境首次在提交 `7df816aa60` 上验证；此后在 `1e3f2323c` 上重新验证了第 7、9 步（见各步说明）。第 10 步的基线数字仍是 `7df816aa60` 的结果，`bench_pd_ttft_tpot.sh` 现已默认开启 decode 侧 DeepGEMM，复现该基线需要关掉，详见第 10 步。

## 0. 设计思路

先说清楚为什么要这样装，后面每一步都是这几条原则的落地。

1. **原生扩展与运行时的 ABI 必须一致。** 编译型扩展同时绑定了深度学习框架的 C++ ABI 和 CUDA 运行时的主版本。同一进程里混用 CUDA 12 与 CUDA 13 运行时，或者加载由另一份源码编出的二进制，轻则导入失败，重则算子签名或数值静默不一致。
2. **以机器上已有的 CUDA 13 栈为锚。** 本机唯一的编译器是 CUDA 13.0，系统里预装的跨节点 KV 传输库（UCX 后端的定制版）也是 CUDA 13 构建。因此框架必须选 CUDA 13 构建，所有原生代码都用本机编译器、从当前分支源码编译。
3. **不要让工具自动挑 CUDA 版本。** 自动选择依据的是驱动版本（535 原生对应 CUDA 12.2），它看不到前向兼容库，会错选 CUDA 12.9 构建；"预编译二进制"模式下载的又是上游另一个提交的产物。两者都必须显式绕开。
4. **用逐包锁定清单复现版本组合。** 让解析器重新求解会拿到当天最新的版本，与验证过的组合不同；锁定清单让新机器得到完全相同的包集合。
5. **同名扩展存在多份时，搜索顺序决定实际加载哪份。** 自研扩展会被装到解释器的站点包目录，运行时优先命中那一份；改了源码只在源码目录原地编译是不会生效的。

## 1. 机器前提

以下内容都应已存在（与验证机相同），开工前快速确认：

| 项目 | 位置 / 期望值 |
| --- | --- |
| uv | `/usr/local/bin/uv`，0.11.25 |
| CUDA 工具链 | `/usr/local/cuda` → `cuda-13.0`，`nvcc` 13.0.88 |
| 驱动 | 535.247.01，`nvidia-smi` 右上角显示 `CUDA Version: 13.0`（来自 `/usr/local/cuda/compat` 的 580 兼容库） |
| 系统 Python 包 | `/usr/local/lib/python3.12/dist-packages`：`nixl 0.6.0+cu130`（UCX 定制版）、`deep_ep`、`flashinfer_jit_cache 0.6.12+cu130`、`nvidia_cutlass_dsl/python_packages` |
| 工具 | `numactl`、`nvidia-cuda-mps-control`、`ccache`；可选 `/opt/nvidia/nsight-systems-cli/2025.6.1` |
| 网卡 | `bond1`，IB 设备 `mlx5_bond_1..8` |

```bash
uv --version
/usr/local/cuda/bin/nvcc --version | tail -1
nvidia-smi | head -4
ls /usr/local/lib/python3.12/dist-packages | grep -E "^(nixl|deep_ep|flashinfer_jit_cache)"
ls /sys/class/net | grep -w bond1; ls /sys/class/infiniband | grep bond
```

## 2. 网络

本机直连外网不可达：PyPI 走腾讯云镜像（直连），GitHub、HuggingFace、`download.pytorch.org` 走代理。`/root/.bashrc` 里虽然配了代理，但非交互 shell 不继承，**每个新 shell 都要先执行**：

```bash
export https_proxy=http://star-proxy.oa.com:3128 http_proxy=http://star-proxy.oa.com:3128
export no_proxy="${no_proxy:+$no_proxy,}mirrors.cloud.tencent.com,localhost,127.0.0.1"
```

## 3. 切到功能分支

**必须先切分支再编译**：编译的是工作树里的 C++/CUDA 源码，可编辑安装的版本号也取自当前 git 提交。

```bash
cd /dockerdata/vllm-unified-memory-pool
git fetch origin
git checkout unified_kv_deepseekV4_flash
git log -1 --format='%h %s'    # 环境首次验证为 7df816aa60，第 7、9 步已在 1e3f2323c 重新验证
```

不要按旧指南（`lserve_unified_kv_build.md`、`README_UNIFIED_KV.md` 的"构建与安装"）在 `main` 上执行 `VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto`。`main` 是上游 `cc1d020d0`，这样装出来的是 CUDA 12.9 的 torch，加上上游二进制：既缺 `_unified_kv_staging`，又与本分支 82 个 csrc 文件不一致，也编不了 CUDA 13 的自研扩展。

## 4. 创建虚拟环境并建软链

```bash
uv venv /dockerdata/.vllm --python 3.12 --seed
cd /dockerdata/vllm-unified-memory-pool
ln -sfn /dockerdata/.vllm .venv
ln -sfn /dockerdata/.vllm .vllm
.venv/bin/python -c "import sys; print(sys.version, sys.prefix)"
```

- 解释器是 uv 托管的 CPython 3.12.13（`/root/.local/share/uv/python/`）；如果本机还没有，uv 会经代理从 GitHub 下载。
- 两条软链都要建：复现脚本用 `.venv/bin/python`，其他 P/D 脚本和扩展构建说明用 `.vllm/bin/python`。如果仓库里已经有名为 `.venv` 或 `.vllm` 的**真实目录**（以前装过），先改名挪开，否则 `ln -sfn` 会把链接建到那个目录里面。

## 5. 安装锁定的 Python 依赖

`requirements/unified_kv_dsv4_cu130.lock.txt` 是从验证机导出的完整包清单（224 个包，不含 vLLM 本体和三个自研扩展，这几样在后面从源码编译）。

```bash
cd /dockerdata/vllm-unified-memory-pool
uv pip install --python /dockerdata/.vllm/bin/python \
  --index-url https://mirrors.cloud.tencent.com/pypi/simple/ \
  --torch-backend=cu130 \
  -r requirements/unified_kv_dsv4_cu130.lock.txt
```

- `--torch-backend=cu130` 不能省：带 `+cu130` 后缀的 torch 只在 PyTorch 官方索引上，这个参数让 uv 去那里取 torch 系列的包。
- 空缓存时要下载约 10GB，几分钟内完成；验证机在缓存热的情况下用了 51 秒。

验收：

```bash
/dockerdata/.vllm/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 期望: 2.11.0+cu130 13.0 True
uv pip check --python /dockerdata/.vllm/bin/python
# 期望: All installed packages are compatible
```

几个关键版本及其原因：

| 包 | 版本 | 原因 |
| --- | --- | --- |
| torch / torchvision / torchaudio | 2.11.0 / 0.26.0 / 2.11.0，均为 +cu130 | 本分支 pin 2.11.0；CUDA 13 与工具链、nixl 一致 |
| flashinfer-python / flashinfer-cubin | 0.6.12 | 本分支 pin，且与系统里的 `flashinfer_jit_cache 0.6.12+cu130` 匹配 |
| nvidia-cutlass-dsl（含 libs-cu13） | 4.5.2 | 本分支 pin |
| cuda-python / cuda-bindings | 13.4.1 / 13.4.3 | 与 CUDA 13 一致（12.x 会与 torch cu130 依赖冲突） |
| quack-kernels | 0.5.0 | DSV4 的 cutedsl 算子只用 `quack.compile_utils`，0.5.0 已验证可用 |
| deep-gemm | **不安装** | 外部 deep_gemm 会被优先导入，导致 FULL cudagraph 非法访存和数值偏差；用 vLLM 内置版本 |

## 6. 从源码编译 vLLM 主体

```bash
cd /dockerdata/vllm-unified-memory-pool
export PATH=/dockerdata/.vllm/bin:$PATH        # cmake、ninja 来自 venv
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=256
unset VLLM_USE_PRECOMPILED
uv pip install --python /dockerdata/.vllm/bin/python \
  -e . --no-deps --no-build-isolation -v 2>&1 | tee /tmp/vllm-build.log
```

- 需要第 2 节的代理：CMake 会从 GitHub 拉 cutlass、vllm-flash-attn、FlashMLA、DeepGEMM（含子模块）、triton（v3.5.1，只取 triton_kernels）、qutlass、fmha_sm100 到 `.deps/`。
- `--no-build-isolation` 让它直接用第 5 步装好的 torch 2.11.0+cu130 编译，所以必须在第 5 步之后执行。
- 冷编译约 14 分钟（拉代码约 3 分钟 + 393 个编译目标；验证机 ccache 命中为 0）。
- 下面这些输出是正常的，不用处理：
    - `can't find Rust compiler`：两个 Rust 产物（工具调用解析器、Rust 前端）都是可选的，这条链路用不到，构建会跳过并继续。
    - `[QUTLASS] Skipping build: no supported arch`：qutlass 只支持 sm100/sm120，DeepSeek-V4-FP8 在 H20 上不用。
    - 大量 `double4 ... deprecated` 之类的编译警告。

结束时应看到 `+ vllm==0.1.dev15501+g<当前提交短哈希>`，并且以下文件存在：

```bash
ls vllm/_C_stable_libtorch.abi3.so vllm/_moe_C_stable_libtorch.abi3.so \
   vllm/_unified_kv_staging.abi3.so vllm/_flashmla_C.abi3.so \
   vllm/_flashmla_extension_C.abi3.so vllm/cumem_allocator.abi3.so vllm/spinloop.abi3.so \
   vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so
ls vllm/third_party/deep_gemm/__init__.py vllm/third_party/flashmla/flash_mla_interface.py
```

这时运行 `uv pip check` 应仍然报告 `All installed packages are compatible`。

## 7. 编译三个 Unified KV 扩展

页准入/写回（`unified_kv_lru`）、NVLink 按需取页（`unified_kv_peer_fetch`）、缺页检测（`unified_kv_detect`）是三个独立扩展，只依赖 torch 和 nvcc，可以和第 6 步并行编译。

```bash
cd /dockerdata/vllm-unified-memory-pool
export PATH=/dockerdata/.vllm/bin:$PATH CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0
SP=/dockerdata/.vllm/lib/python3.12/site-packages
for e in unified_kv_lru unified_kv_peer_fetch unified_kv_detect; do
  (cd csrc/$e && ../../.venv/bin/python setup.py build_ext --inplace) || break
  cp csrc/$e/$e.cpython-312-x86_64-linux-gnu.so $SP/
  md5sum csrc/$e/$e.cpython-312-x86_64-linux-gnu.so $SP/$e.cpython-312-x86_64-linux-gnu.so
done
```

每个扩展的两行 md5 必须相同；三个扩展串行约 1.5 分钟编完（在 `1e3f2323c` 上并行编译实测：`detect` 45 秒、`peer_fetch` 56 秒、`lru` 74 秒）。

这一步只重编这三个扩展，不需要重做第 6 步：`csrc/unified_kv_*` 不在 vLLM 主体的 CMake 构建内。`peer_fetch` 的 `setup.py` 已把 `ukv_copy_candidate.cuh` 列入 `depends`，改它会触发重编。

**为什么要复制：** 加载器的查找顺序是先找 `vllm._unified_kv_lru`，再找站点包里的 `unified_kv_lru`，最后才回落到源码目录。只做 `--inplace` 时运行的仍是站点包里的旧副本，而且没有任何报错。以后改了任何一个 `.cu`，都要重复"编译 → 复制 → 核对 md5"；A/B 实验进行期间不要复制，正在运行的进程映射着那个文件。

**P 端 MPS worker 和 D worker 必须加载同一份 `unified_kv_peer_fetch`。** 按需取页的两端是不同的进程：D worker 是消费者，P 端在 MPS 下跑常驻拷贝内核的 worker 是生产者。两边各自加载这个扩展，通过一块共享显存里的请求块（`FetchRequest`）交换缺页计划。copy mode 9 给请求块里的每个缺页加了一个行掩码，协议版本 `UKV_PEER_FETCH_ABI_VERSION` 从 3 升到 4；按 token 编址的 staging（见下文）又给每个缺页加了起始行 `staging_rows`，协议版本升到 5。请求块的大小和布局每次都随之改变。配对握手会比较协议版本和请求块大小，两边不一致时不会报错退出，而是拒绝这次配对：P 的日志里出现 `Unified KV peer fetch registration from ... refused: ABI mismatch`，或者 `... failed to start`，异常里带 `FetchRequest size disagrees between parent and child`；两边都还是旧扩展时握手能通过，但旧扩展不认识 mode 9，同样以 `failed to start` 结束，异常里是 `copy_mode must be 0 (legacy) ...`。按页编址（默认）时，之后 decode 退回主机中转的取页路径，结果仍然正确，但 TPOT 会明显变差；按 token 编址时没有这条回退，D 端拒绝配对后直接报错。所以：

- `unified_kv_peer_fetch` 和 `unified_kv_lru` 要一起重编、一起复制。mode 9 下只有整页暂存的页才能被换入驻留池，这条准入规则实现在 `unified_kv_lru` 里，按 token 编址时整页的暂存槽位也由它按整页序号算出；旧的 `lru` 不认识这些参数，第一次准入就会报错。
- 复制之前先停掉所有 P/D 进程，复制之后两边一起重启，不要只重启一边。
- 起服务后到 `decode.log` 里确认每个 decode rank 都有 `Unified KV peer fetch READY`，并且 `caps` 里的 `copy_mode`、`row_layout`、`staging_addressing` 符合预期（见下一条）。

**copy mode 环境变量 `UNIFIED_KV_PEER_FETCH_COPY_MODE`。** 它选择 P 端常驻拷贝内核的拷贝路径，只在 P（prefill）进程读取；D 端通过 READY 握手得知 P 实际采用的档位，不需要单独设置。

| 取值 | 含义 |
| --- | --- |
| `9`（默认） | 按行掩码拷贝：缺页只拷贝 decode 这一步实际选中的词元行，紧凑排在暂存区里。只有整页暂存的页能被换入驻留池，因此整页拷贝的数量跟随换页配置：`UNIFIED_KV_EVICTION_POLICY=hot` 且 `UNIFIED_KV_HOT_MAX_SWAPS=K>0`（默认 4）时，每个请求选中词元最多的 K 个缺页整页拷贝；`lru` 或 `hot` 不限换页数时，缺页全部整页拷贝，搬运字节与 mode 6 相同；DeepSeek V3.2 没有换页时全部按行拷贝。P 端按层的 KV spec 选择页布局，在 READY 的 `caps.row_layout` 里回报：DeepSeek V3.2 / GLM-5 的 64 词元 × 656 字节连续行是 `[64, 656, 0]`，DeepSeek V4（包括 Flash）的 16 词元 × (576 字节值 + 8 字节 scale) 两段式行是 `[16, 576, 8]`。其他页布局自动退回 6，P 的日志会打印一条 `copy_mode 9 has no row engine for ... pages of N bytes; using copy_mode 6.` |
| `6` | 整页拷贝（mode 9 之前的默认值，也是 DeepSeek V4 在 `45aa992b8` 之前实际使用的档位）。要回到旧行为时设 `UNIFIED_KV_PEER_FETCH_COPY_MODE=6` |
| `0` | 旧的同步逐页拷贝，作为排障时的回退开关。没有 TMA（非 sm90）时自动采用 |

这个变量的取值不影响上面"两端必须同一份扩展"的要求：请求块布局由编译出的二进制决定，与运行时选哪一档无关。

**staging 编址 `UNIFIED_KV_STAGING_ADDRESSING`（可选，默认 `page`）。** 它决定 D 端为每个取页事件预留的暂存区怎么排布。`page` 时每个缺页占一个整页槽位，预留量按最坏情况的缺页数算。`token` 时整页各占一个槽位，其余缺页的选中行紧凑排在后面，预留量按最坏情况的行数算：DeepSeek V4 Pro 上 8 分区的暂存区从 4.25 GB 降到 0.34 GB，省下的显存回到 KV 池。`token` 只支持 DeepSeek V4，并且要求 copy mode 9、`UNIFIED_KV_EVICTION_POLICY=hot` 且 `UNIFIED_KV_HOT_MAX_SWAPS>0`、`UNIFIED_KV_CONSERVE_POOL=1` 和 worker 页放置；缺一项会在启动时报错。READY 的 `caps` 里应看到 `'staging_addressing': 'token'`。完整说明见 `README_UNIFIED_KV.md` 的 copy mode 9 一节。

## 8. 下载模型和数据集

模型约 294GB。`hf` 命令来自第 5 步装好的 venv，可以在第 6、7 步编译的同时下载（验证机约 30 分钟，约 160MB/s）：

```bash
export HF_HOME=/dockerdata/.cache/huggingface HF_XET_HIGH_PERFORMANCE=1   # 加上第 2 节代理
mkdir -p $HF_HOME
/dockerdata/.vllm/bin/hf download sgl-project/DeepSeek-V4-Flash-FP8 \
  --revision ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
/dockerdata/.vllm/bin/hf download THUDM/LongBench-v2 --repo-type dataset
```

- 这个版本的 huggingface_hub 把实际数据放在共享的 `$HF_HOME/hub/blobs/` 下，模型目录里只有符号链接，所以 `du` 模型目录看起来只有几 MB。按下面的方式核对：

  ```bash
  /dockerdata/.vllm/bin/python - <<'EOF'
  import os
  S = "/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17"
  files = [os.path.join(S, f) for f in os.listdir(S)]
  print(len(files), sum(os.path.getsize(f) for f in files))   # 期望: 55 294055065805
  EOF
  ```

- 基准脚本从 `$HF_HOME/datasets/THUDM/LongBench-v2/data.json` 读数据集，需要建一条链接并校验：

  ```bash
  D=$HF_HOME/datasets/THUDM/LongBench-v2
  mkdir -p $D
  ln -sfn $(ls -d $HF_HOME/hub/datasets--THUDM--LongBench-v2/snapshots/*)/data.json $D/data.json
  sha256sum $D/data.json
  # 期望: 15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2
  ```

## 9. 导入体检

用和 P/D 启动脚本相同的 `PYTHONPATH`、`LD_LIBRARY_PATH` 检查所有原生组件：

```bash
cd /tmp && env \
  PYTHONPATH=/dockerdata/vllm-unified-memory-pool:/dockerdata/.vllm/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/python_packages \
  LD_LIBRARY_PATH=/usr/local/cuda/lib64:/dockerdata/.vllm/lib/python3.12/site-packages/torch/lib \
  VLLM_CUDART_SO_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcudart.so.13 \
  NIXL_BACKEND=UCX \
  /dockerdata/vllm-unified-memory-pool/.venv/bin/python - <<'EOF'
import importlib
import torch, vllm
print("vllm", vllm.__version__, "torch", torch.__version__)
for m in ["vllm._C_stable_libtorch", "vllm._moe_C_stable_libtorch",
          "vllm._unified_kv_staging", "vllm._flashmla_C", "vllm._flashmla_extension_C",
          "vllm.vllm_flash_attn._vllm_fa2_C", "vllm.vllm_flash_attn._vllm_fa3_C",
          "vllm.cumem_allocator", "vllm.spinloop",
          "unified_kv_lru", "unified_kv_peer_fetch", "unified_kv_detect", "nixl"]:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__file__", ""))
    except Exception as e:
        print("FAIL", m, type(e).__name__, e)
import vllm.utils.deep_gemm as dg
print("deep_gemm from", dg._import_deep_gemm().__file__)
from vllm.v1.unified_kv.worker_lru import _load_cpp_worker_lru
print("worker_lru ext", _load_cpp_worker_lru().__file__)
import vllm.models.deepseek_v4.nvidia.ops.fused_indexer_q_cutedsl
import vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl
print("DSV4 cutedsl ops OK")
EOF
```

期望结果：

- 全部 `OK`。
- 三个 `unified_kv_*` 指向 `/dockerdata/.vllm/lib/python3.12/site-packages/`。
- `deep_gemm from .../vllm/third_party/deep_gemm/__init__.py`，必须是内置版本，不能是站点包里的外部版本。
- 最后一行 `DSV4 cutedsl ops OK`。

`Failed to import from vllm._qutlass_C`、`DeepEP v2 requires NCCL >= 2.30.4` 这两条提示是正常的。

## 10. 端到端验收：复现关回收基准轮

这一步也是性能基线：8 卡全占，0–3 号卡做预填充、4–7 号卡做 decode，128 并发，每个请求输入约 1.1–1.2 万词元、生成 4480 词元，开思考模式。

```bash
cd /dockerdata/vllm-unified-memory-pool
unset http_proxy https_proxy
E=profile_analysis/trace128-12k-f542/host-idle-gc-20261005

# 私有 MPS（peer fetch 的常驻拷贝内核依赖 MPS 与计算内核并发）
env UKV_EDGE_PRIVATE_MPS_ROOT=/tmp/ukv-host-idle-mps \
  bash profile_analysis/trace128-12k-f542/scripts/start_private_mps.sh

O=/tmp/repro-gc-nofull-$(date +%Y%m%d-%H%M)
bash $E/run_round.sh $O/r1-nofull1 HOOK=$PWD/$E/gc_ab_hook UKV_GC_AB=1 UKV_GC_NO_FULL=1
.venv/bin/python $E/tpot_summary.py $O/r1-nofull1
.venv/bin/python $E/gc_account.py $O/r1-nofull1
```

一轮约 10 分钟：起引擎约 3.5 分钟（首次运行会 JIT 编译 TileLang 内核，发生在服务开始之前），负载约 6 分钟。

**关于 DeepGEMM：** `bench_pd_ttft_tpot.sh`、`run_unified_kv_pd_longbench.sh`、`run_unified_kv_pd_profile_decode.sh` 现在默认让 decode 侧使用 DeepGEMM 稠密线性层（`VLLM_USE_DEEP_GEMM=1`、`VLLM_DEEP_GEMM_WARMUP=relax`、`--linear-backend deep_gemm`；MoE 与 o_proj 仍用 Triton），prefill 侧不变。下面的 50ms 基线是 Triton 稠密线性层的结果，要复现它需要在命令末尾追加 `UNIFIED_KV_PD_DECODE_DEEP_GEMM=0`，例如：

```bash
bash $E/run_round.sh $O/r1-nofull1 HOOK=$PWD/$E/gc_ab_hook UKV_GC_AB=1 UKV_GC_NO_FULL=1 \
  UNIFIED_KV_PD_DECODE_DEEP_GEMM=0
```

不加这个变量时 TPOT 会更低（DeepGEMM 在小批次下省下约 2–4ms/步），数值不能与 50ms 对照。

仓库同时附带了 H20-3e 的调优配置（一个 MoE `E=64,N=2048`，五个稠密 block-FP8 形状），Triton 按设备名自动加载，无需额外设置；它们是在 M=128 上调优的，主要对 decode 批大小约 96 以上有收益。

验证机结果（`O=/tmp/repro-gc-nofull-20261008`，提交 `7df816aa60`，Triton 稠密线性层）：

| 指标 | 期望 |
| --- | --- |
| `tpot_summary.py` | `n=128 TPOT median≈50ms`（验证机 50.05，原实验 49.99/49.73，同配置轮间漂移约 0.3ms） |
| `runner.log` 的汇总 | `completed_requests: 128`、`failed_requests: 0`、每个请求 `completion_tokens` 都是 4480 |
| `gc_account.py` | 4 个 worker 和调度进程在服务期 `gen2 n=0`；worker 内存约 7.2→7.5GB |
| `decode.log` 启动阶段 | `ukv-gc-ab active ... no_full=True`，4 个 rank 都有 `Unified KV peer fetch READY (tma=True ...)`。`45aa992b8` 起其 `caps` 里是 `'copy_mode': 9, 'row_layout': [16, 576, 8], 'staging_addressing': 'page'`；验证机当时（`7df816aa60`）是 `'copy_mode': 6`，加上 `UNIFIED_KV_PEER_FETCH_COPY_MODE=6` 时也应是 6 |

**关于 copy mode：** 上面的 50ms 基线是在 mode 6 下测的。`45aa992b8` 起 DeepSeek V4 默认走 mode 9。这一轮用的是 `lru` 换页，所以缺页仍全部整页拷贝，P 端搬运的字节与 mode 6 相同，但 D 端每层多一点行掩码的发布开销；新默认下这一轮的 TPOT 尚未重新验证。要严格复现基线，在 `run_round.sh` 末尾追加 `UNIFIED_KV_PEER_FETCH_COPY_MODE=6`（它会把 `KEY=VALUE` 透传给引擎环境），与上面的 `UNIFIED_KV_PD_DECODE_DEEP_GEMM=0` 一起使用。

需要对照组时，按 README 用 `for arm in 0 1 1 0` 交替跑四轮（`UKV_GC_NO_FULL=$arm`）。

跑完不再用 MPS 时：

```bash
echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-host-idle-mps/pipe nvidia-cuda-mps-control
```

## 11. 常见问题

- **起引擎就报 `CUDA-capable device(s) is/are busy or unavailable`，或 NCCL `unhandled cuda error`。** 上一轮收尾时 MPS 在某张卡上留下了粘滞错误，正常退出也可能发生。坏卡在 `nvidia-smi` 里显示约 3MiB，健康卡约 80MiB。确认没有引擎在跑（最大单卡显存 < 5000MiB）后，执行上面的 `quit`，再重新启动 MPS。`run_round.sh` 开跑前会对 8 张卡各做一次小计算，坏卡会在那一步被拦下。
- **启动 P/D 的 shell 里导出了 `CUDA_MPS_PIPE_DIRECTORY`。** 启动脚本只给 P 端设置 MPS；如果 shell 里本来就导出了这个变量（例如为了手动起 MPS 或跑 kernel 测试），D 端也会继承它，挂到 P 端的 MPS server 上。DeepSeek V4 Pro 上这会让 ITL 普遍高约 2%；DeepSeek V3.2 上实测会撞上 MPS 的每设备连接数上限，起引擎时报 `CUDA-capable device(s) is/are busy or unavailable`，与上一条的报错一样。区分办法：MPS server 日志（`$MPS_ROOT/log/server.log`）里有 `Failed to accept new client. Reached maximum number of device connections` 的就是这种情况。起 P/D 之前先 `unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY`。
- **单元测试不能在 MPS 下跑**（会死锁）。跑 pytest 时不要设置 `CUDA_MPS_PIPE_DIRECTORY`；跑完单测再起 P/D 之前，先把 MPS 重启一次。
- **`.venv` 是真实目录而不是软链。** 老环境留下的 `.venv` 里没有 torch，直接用 `.venv/bin/python` 会报 `No module named 'torch'`。按第 4 步先把它改名挪开再建软链；在那之前，可以临时用 `/dockerdata/.vllm/bin/python` 代替。
- **`decode.log` 有约 600MB。** 这是实验打开的写回边沿追踪和 admission 追踪日志（`UNIFIED_KV_WRITEBACK_EDGE_TRACE=1`、`UNIFIED_KV_ADMISSION_TRACE=1`），属于正常。判断 UCX 日志风暴要看 `rg -c UCX decode.log`：正常只有个位数，风暴轮是几十万行每秒的 `UCX DATA`，这种轮要作废重跑。
- **关机时出现 `Unified KV peer fetch session retained its ... Reclamation is left to process teardown` 的 ERROR。** 它出现在 `API server: shutdown triggered` 之后，是收尾阶段的保护性日志，不影响结果。
- **显存看着没释放。** 被强杀的引擎会延迟十几分钟才归还显存，属于宿主侧回收。不要用 `pkill -9` 停压测，先 `kill -TERM` 父进程。
- **TPOT 突然变差，P 日志里有 `peer fetch registration ... refused` 或 `peer fetch engine ... failed to start`。** P、D 两端加载的 `unified_kv_peer_fetch` 不是同一份，或者 Python 源码和扩展不是同一个提交编出来的。按第 7 步一起重编、复制 `unified_kv_peer_fetch` 和 `unified_kv_lru`，核对 md5，再把 P/D 一起重启。
- **切换分支后。** `vllm/*.so` 是按编译时那个分支的源码编出来的。切到 csrc 不同的分支要重新做第 6 步；改了 `csrc/unified_kv_*` 要重新做第 7 步。`main` 的 `.gitignore` 不忽略 `.vllm`，所以在 `main` 上它会显示为未跟踪文件。
- **不要装外部 `deep-gemm`**，也不要用 `VLLM_USE_PRECOMPILED=1` / `--torch-backend=auto` 重装，原因见第 3、5 节。
