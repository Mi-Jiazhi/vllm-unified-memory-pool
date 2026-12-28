# 128 卡 4P4D：Humming W4A8 + TP 下的 Baseline vs Unified KV，以及三项控制面优化

2026-11-12。两组各 8 台 H20-3e（64 卡），同型号同镜像同权重，分别跑 Baseline 与
Unified KV 的 4P4D AgentX burst。所有跑 **0 错误**。

- Baseline（Group 1，head `28.12.27.241`）：`runs12n/main_formal/humtp_4p4d_X/`
- UKV（Group 2，head `28.12.27.89`）：`runs4p4d/ukvhg10_oobnp_4p4d_p{256,320}/`
- 二分定位（Group 2，并行两组 2P2D）：`runs4p4d/bis{A1,A2}_*`

## 1. 结论

1. **吞吐差距已收窄到 SM 预留预算之内（p256）**。换成 Humming W4A8 + TP 切分后，
   p256 的输出吞吐差距为 **−4.5%**，与给 `atrex` persistent copy engine 预留 4 个
   SM（78 → 74，约 −5%）的已知代价基本重合。Marlin W4A16 + EP 时代报告的
   10%–15% 差距（`HANDOFF_p_gap_accounting_20261112.md`）在这套后端下不再复现。
2. **但差距随并发增长**：p320 时扩大到 **−10.4%**。Baseline 从 p256 到 p320 基本饱和
   （+1.1%），UKV 反而回落（−5.1%），说明 UKV 更早触到容量/排队墙——与单副本守恒池
   下每实例可用 KV 更少、更多请求需要走 store 往返一致。
3. **TTFT 仍然显著更慢，且随并发恶化**（p256 p50 8.7 s → 23.4 s；p320 p50
   13.7 s → 48.5 s）。但**首个输出 token** 与**长尾时延**反而是 UKV 更好
   （p256 TTFOT p90 −43.5%，请求时延 p99 −12.1%）。
4. **三项控制面优化有效但收益集中在长尾**，并且**必须关闭
   `UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY`**，否则会触发 Xid 31 把 MPS server 打挂。

## 2. 主结果

两组配置除 stack 外完全对齐：PP2 × TP4 的 4P4D、MTP k=2、P 与 D 都是
Humming W4A8 + indexed GEMM + TP 切分的 MoE（Baseline `MAIN_EP=0 MAIN_P_MOE=humming
MAIN_D_MOE=humming`，UKV `UKV_P_NO_EP=1 UKV_D_NO_EP=1 --moe-backend humming`）、
共享 Mooncake store、burst phase starts、`--duration 1800`。

### p256

| 指标 | Baseline | UKV | 差异 |
| --- | ---: | ---: | ---: |
| 输出吞吐 (tok/s) | 2,909.4 | 2,777.6 | **−4.5%** |
| 输入吞吐 (tok/s) | 274,397 | 254,344 | −7.3% |
| 请求吞吐 (req/s) | 3.19 | 2.95 | −7.5% |
| TTFT 平均 / p50 / p90 (s) | 17.3 / 8.7 / 33.5 | 31.5 / 23.4 / 52.1 | +83% / +169% / +55% |
| 首个输出 token 平均 / p90 (s) | 65.6 / 148.8 | 51.4 / 84.0 | **−22% / −44%** |
| 请求时延 平均 / p99 (s) | 58.6 / 386.5 | 66.5 / 339.8 | +13% / **−12%** |

### p320

| 指标 | Baseline | UKV | 差异 |
| --- | ---: | ---: | ---: |
| 输出吞吐 (tok/s) | 2,942.0 | 2,634.9 | **−10.4%** |
| 输入吞吐 (tok/s) | 280,344 | 236,741 | −15.6% |
| 请求吞吐 (req/s) | 3.47 | 2.89 | −16.7% |
| TTFT 平均 / p50 / p90 (s) | 23.5 / 13.7 / 43.0 | 60.2 / 48.5 / 102.4 | +156% / +255% / +138% |
| 首个输出 token 平均 / p90 (s) | 84.5 / 190.7 | 81.6 / 135.5 | −3% / **−29%** |
| 请求时延 平均 / p99 (s) | 75.2 / 462.3 | 95.8 / 374.5 | +27% / **−19%** |

## 3. 三项控制面优化的独立 A/B

同一时刻、同型号机器、同一棵树（`hg10`）、p128 2P2D，两组并行：

| | A1：不开 OOB | A2：开 OOB | 差异 |
| --- | ---: | ---: | ---: |
| handoff 导出门等待 平均 / 最大 | 0.186 s / 10.92 s | **0.004 s / 0.97 s** | −98% / −91% |
| TTFT p90 / p99 (s) | 76.2 / 170.0 | 67.4 / 155.9 | −11.5% / −8.3% |
| TTFT 平均 (s) | 37.9 | 37.4 | −1.4%（波动内） |
| 输出吞吐 (tok/s) | 1,337 | 1,341 | +0.3%（波动内） |

正式的 4P4D 跑里导出门等待同样维持在平均 0.004–0.005 s（p256 n=14,264；p320
n=14,512），说明 Opt 1 在规模上成立。

**需要修正此前的一个判断**：`HANDOFF_p_gap_accounting_20261112.md` 推断
「D 腿因 `export_gate` 等待 P 的阻塞 RPC 多花 2.6–3.0 s」。在本轮（共享 store +
动态均衡 + Humming TP）配置下该项本身平均只有 0.186 s，不足以解释秒级 TTFT 差距。
OOB 真正改善的是**长尾**；平均 TTFT 的主体来自别处（见 §5）。

## 4. Xid 31：`UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY` 必须关闭

首次带全套 OOB 的 2P2D 验证在 profiling 阶段产生 4,231 个 HTTP 500。
根因链：

```
Xid 31 MMU Fault (nvidia-cuda-mps, FAULT_PDE ACCESS_TYPE_VIRT_READ)
  -> MPS server 不可用
  -> 所有 MPS 客户端 "the remote procedural call between the MPS server
     and the MPS client failed" (unified_kv_peer_fetch.cu:8049)
  -> P 的 EngineCore 退出 -> 代理 500
```

即 peer-fetch 的拷贝核读到了已解除映射的对等页。二分（§3 的 A1/A2）把变量收敛到
唯一一项：`UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=1`。它让生产者 worker 在 GPU forward
进行中处理 D 的 `OWNER_BIND`（安装/退役 peer 行），脱离了原本的步边界保护。

- A1（`hg10` + 基础 env）：0 个 500，无 Xid → 树本身没问题。
- A2（`hg10` + 全套 OOB 通道，仅关该旋钮）：0 个 500，无 Xid → 三项优化本身没问题。
- 后续 4 个 4P4D 正式跑（p256/p320 两组）同样 0 错误、无 Xid。

定型配置：`scripts3m/common_mtp_burst_fairhalokchumoob_nopoll.env`。

## 5. 待办

1. **TTFT**：OOB 之后导出门已非瓶颈，需要重新归因平均 TTFT 的构成（p256 下 UKV
   p50 比 Baseline 多 14.7 s）。候选：P 侧排队（UKV 请求吞吐低 7.5%，队列更长）、
   store 冷读、`require_free_cache_hits` 导致的本地 HBM 命中被排除。
2. **p320 的容量墙**：UKV 从 p256 到 p320 吞吐回落 5.1%，需要确认是 KV 池容量、
   store 带宽还是调度排队。
3. **`POLL_NOTIFS_WHILE_BUSY` 的正确实现**：若要保留它的收益，需要给 peer 行的
   安装/退役加上与 forward 的同步（CUDA event 或把退役挪回步边界）。
