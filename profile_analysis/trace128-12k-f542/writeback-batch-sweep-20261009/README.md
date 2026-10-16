# 写回单批容量 vs decode miss 率（2026-10-09 至 10-10）

问题：每层每步写回只有 32 页（`writeback_entries_per_desc`），是否是 decode miss 率高（约 20%）的原因。
做法：在 10-05 miss-record 同一配置（host-idle-gc 实验 5 关回收臂，bs=128，`0:4480:128`）下，把单批容量调到 32/64/256/512/1024/2048，只记 miss 率。

## 结论

1. **复现 32 成功**：真实批大小 120–125 的 200 步窗口，token 级 miss 率 19.8%、页级 35.5%（10-05：19.7% / 35.2%）。
2. **miss 率主要取决于每个请求已生成的词元数**，不是序列长度本身：32 配置下从 0–250 生成词元的 34.8% 降到 3500+ 的 5.6%（decode 新生成的页都在本地，top-k 越往后越多落在其上，这一机制未直接验证）。写回越慢，窗口越早落在请求早期，整体均值被抬高（256/512 的整体均值 25.7%/26.7% 是这个假象），所以必须按生成词元数分桶比较（`results/report.txt`）。
3. **按生成词元数分桶后**：
   - 32 与 64 无差别。
   - 256 在生成 ≤1000 词元时与 32 无差别，之后才低（1000–1500：17.1% vs 20.3%；1500–2000：8.0% vs 16.0%）。
   - 512 起明显更低：250–500：32.1% vs 35.0%；500–1000：21.8% vs 28.3%；1000–1500：13.7% vs 20.3%。
   - 512、1024、2048 的 miss 率在 ±1 个点以内（页级 1024/2048 在 0–500 桶比 512 再低约 4 个点），之后不再随容量下降。
   - 总体：最大相对降幅约 25%–35%，没有把 miss 率降到可忽略；约 512–1024 后饱和。
4. **代价**：TPOT 中位 51.09 / 51.07 / 89.71 / 164.75 / 272.83 / 322.88 ms（N=32/64/256/512/1024/2048）。1024 和 2048 均正常完成（128/128 请求，无写回故障、排空超时），TPOT 低于"每层每步写满 N 条、每条约 16µs"的外推（340/690ms），说明实际每层每步写回条数早已低于上限。

## 记录器的两个坑（已修正，之前同日的结果作废）

- 窗口起点必须用真实请求数（`unified_kv_request_ids` 里非 None 的个数）。该元数据的长度是按 CUDA graph 补齐后的批大小（128），按它起窗会落在真实批大小约 65 处。
- `swa_metadata.token_to_req_indices` 在 graph 重放下只有 65 项，用它做请求映射会丢掉后面的请求；decode 每请求一个词元，行号即请求号。

## 改了什么（均未提交）

- `csrc/unified_kv_writeback.cuh`：`UKV_WRITEBACK_MAX_ENTRIES` 32→2048，描述符大小断言改为按常量推导。
- `csrc/unified_kv_lru/unified_kv_lru.cu`：写回拷贝内核参数结构的大小断言 4096→32764。
- `vllm/v1/unified_kv/miss_rate_recorder.py`（新）与 `flashmla.py` 一处调用：每层每步每请求记 token/页的选中数与 miss 数，同时记序列长度和提示长度；设备端定形运算，不同步；每 50 步落盘一次。
- 运行时用环境变量 `UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=N`、`UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=24*N`，默认 `_DEFAULT_WRITEBACK_ENTRIES_PER_DESC=32` 未改。
- 源码常量已是 2048，站点包里的旧 `.so` 仍是 32；预填充和 decode 必须加载同一份编译产物（本实验用 `/tmp/ukv-wb/build-lib`，`unified_kv_lru` 与 `unified_kv_peer_fetch` 都要新编译）。

## 复现

```bash
env PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 \
  .venv/bin/python csrc/unified_kv_lru/setup.py build_ext --build-lib /tmp/ukv-wb/build-lib --build-temp /tmp/ukv-wb/build-temp-lru
env PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 \
  .venv/bin/python csrc/unified_kv_peer_fetch/setup.py build_ext --build-lib /tmp/ukv-wb/build-lib --build-temp /tmp/ukv-wb/build-temp-pf
# 先按 host-idle-gc README 启动私有显卡共享服务，然后（W=本目录）
STEPS=200 bash $W/run_sweep.sh /tmp/wb-sweep7 32 64 256 512 1024 2048
.venv/bin/python $W/sweep_report.py 32=/tmp/wb-sweep7/wb32 64=/tmp/wb-sweep7/wb64 256=/tmp/wb-sweep7/wb256 512=/tmp/wb-sweep7/wb512 1024=/tmp/wb-sweep7/wb1024 2048=/tmp/wb-sweep7/wb2048
```

`results/wb*-rank4-miss-rate.tgz` 是各配置 4 号卡的逐请求计数（四卡 top-k 相同）。

## 限制

- 每配置只跑了一次，没有重复；10-09 的一次 32 重复（旧记录器、半批）显示run-to-run 约 0.5 个点。
- 实际写回条数没有直接计数，是从 TPOT 与 N 的关系间接推断的。
- 窗口只覆盖单次运行里的 200 步；生成词元数较大的桶只有 32/64 有样本。
