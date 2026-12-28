# UKV P/D KV 池时间线画图指南

对应脚本（已归档在同一目录）：
- 提取：`pd_dsv4_run/figs_ukv_p_kv_timeline/extract_kv_timeline.py`
- 绘图：`pd_dsv4_run/figs_ukv_p_kv_timeline/plot_kv_timeline.py`

---

## 1. 这套画法修正了什么

| 问题 | 旧画法 | 修正后（本版） |
|---|---|---|
| **P 池 `own` 虚高 / 假分拆** | 用经验系数把 `used − warm − cold` 硬拆成蓝/绿/青三带，且假设 `p_run` 与 `p_def` 都占整条 prompt，高估计算中 KV ~3–4× | **只画实测残差**：`own = used − warm − cold`（对应 `p_run + p_def + pin`），另外单画 `p_run` / `p_def` / `p_cap` 请求数曲线 |
| **冷页比例与 `C4A_PERMUTE` 不一致** | 固定按 `0.60·C4A` 估算 | 按 `UNIFIED_KV_PRODUCER_C4A_PERMUTE` 切换：<br>• `PERMUTE=0` → `0.95 · ⌈L/64⌉`（未重排时 ~95% C4A 捆绑块仍被冷页钉住）<br>• `PERMUTE=1` → `0.60 · ⌈L/64⌉`（重排后 `warm_release` 整块收回 ~40%） |
| **D 池归因** | 曾误把 C128A / window 算在 P 上 | `d_base = ⌈L/256⌉ + 0.4·⌈L/64⌉ + 107`（`0.4×CSA + C128A + 窗口尾`），与 P 侧 `warm − cold` 严格闭合 |
| **D 崩溃后指标冻结** | 进程挂掉后 `/metrics` 吐最后一次采样，被当成稳态画成一条死直线 | `freeze_at()` 联合检查 `d_run / d_kv / d_def` 连续 ≥ 120s 零变化且非全零空闲，自动标黑线并截断统计窗口 |

---

## 2. 所需输入文件

- 运行根目录：
  - `requests.jsonl`（proxy 记录，含 `wall`, `request_id`, `prefill_index`, `message_content_chars`, `max_completion_tokens`）
  - `perf_out/aiperf/profile_export.jsonl`（AIPerf 请求起止、TTFT、`isl`/`osl`）
- 每个 pair 目录（`pair_g1/...` 或 `pair_1/...`）：
  - `metrics.jsonl`（1 Hz 采样，含 `prefill` / `decode` 的 `kv_cache_usage_perc`、`num_requests_running`、`num_requests_waiting_by_reason`）
  - `prefill.log` / `prefill2.log` / `decode.log`（解析 `packed KV layout: bytes_per_block=… num_blocks=…` 和 `Mooncake export queued: ... phase=handoff` 时间戳）

---

## 3. 使用方法

### 3.1 提取数据生成 JSON

**情况 A：运行目录就在本机（或共享盘）**

```bash
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python \
  pd_dsv4_run/figs_ukv_p_kv_timeline/extract_kv_timeline.py \
  --run-dir /path/to/run_dir \
  --tag my_run_tag \
  --out /tmp/my_run_tag.json
```

**情况 B：多机运行（需通过 SSH 36022 抓取）**

```bash
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python \
  pd_dsv4_run/figs_ukv_p_kv_timeline/extract_kv_timeline.py \
  --run-dir /dockerdata/ukv3m/agentx_repro/runs4p4d/ukvhg13_wf_cg288_r2_5p3d_p320 \
  --tag ukvhg13_wf_cg288_r2_5p3d_p320 \
  --head 28.12.27.89 \
  --pair g1=28.12.27.89:pair_g1/p128/ukv_store_p128 \
  --pair g2=28.12.25.24:pair_g2/p128/ukv_store_p128 \
  --pair g3=28.12.131.123:pair_g3/p128/ukv_store_p128 \
  --pair g4=28.12.129.138:pair_g4/p128/ukv_2p_store_p128 \
  --out /tmp/my_run_tag.json
```

### 3.2 画 P 池 / D 池 / P+D 对照图

- **当 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=0`（未重排，如 hg13 默认）**：

```bash
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python \
  pd_dsv4_run/figs_ukv_p_kv_timeline/plot_kv_timeline.py \
  --json /tmp/my_run_tag.json \
  --permute 0 \
  --a 300 --b 1800 \
  --out pd_dsv4_run/figs_ukv_p_kv_timeline/out_my_run
```

- **当 `UNIFIED_KV_PRODUCER_C4A_PERMUTE=1`（开启 C4A 重排 + warm_release 整块回收）**：

```bash
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python \
  pd_dsv4_run/figs_ukv_p_kv_timeline/plot_kv_timeline.py \
  --json /tmp/my_run_tag.json \
  --permute 1 \
  --a 300 --b 1800 \
  --out pd_dsv4_run/figs_ukv_p_kv_timeline/out_my_run
```

> 若想自定义冷页系数，可传 `--cold-frac 0.60`。

---

## 4. 产出文件

每个 `--tag` 在 `--out` 目录下生成：
1. `<tag>_p_pool_split_timeline.png`：各 P 节点 KV 池构成（`own` / `warm` / `cold` / `free`）及同窗口 `p_run`/`p_def`/`p_cap`
2. `<tag>_d_pool_split_timeline.png`：各 D 节点 KV 池构成（`d_base` / 瞬态残差 / 交接待准入 / `free`）
3. `<tag>_pair_<rep>_pd_both_timeline.png`：代表 pair 的 P + D + 请求数三联对照（可用 `--rep-pair g1` 指定）
4. `pool_split_summary.json`：截断后窗口内的各档均值统计（含 `freeze_s` 与 `neg_own_pct` 校验指标）
