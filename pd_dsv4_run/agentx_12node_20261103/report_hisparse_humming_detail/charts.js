const LEVELS = window.DATA.LEVELS;
const MAIN = window.DATA.LAYOUTS;

const lineHost = document.getElementById('line-charts');
const nulls = LEVELS.map(() => null);
const items = ls => ls.map(l => ({ key: l.key, name: l.name, color: l.color }));
const visible = (ls, hidden) => ls.filter(l => !hidden.has(l.key));
const lc = (key, extra) => ls => lineChart({ series: ls.map(l => ({ name: l.name, color: l.color, v: l[key] || nulls })), ...extra });
const lc2 = (keyA, keyB, extra) => ls => lineChart({
  series: ls.flatMap(l => [
    { name: l.name + ' 均值', color: l.color, v: l[keyA] },
    { name: l.name + ' p90', color: l.color, v: l[keyB], dashed: true }]), ...extra });
const lineCard = (title, unit, chart, subset) => {
  const src = subset || MAIN;
  lineHost.appendChild(chartCard(title, unit, items(src), hidden => chart(visible(src, hidden)), { linked: true }));
};

lineCard('窗口内输出吞吐', 'tok/s，第 15–45 分钟（1800 s 统计段）内发出的请求按首 token 到结束均摊输出 token', lc('thrWin', {}));
lineCard('输出吞吐（AIPerf，全程含 grace）', 'tok/s，AIPerf 自报，分母为 2700 s 全程 + 600 s grace，含前 15 分钟的积压消化', lc('thr', {}));
lineCard('每卡输出吞吐（窗口内）', 'tok/s/GPU；所有配置都是 8 台 64 卡', lc('perGpu', {}));
lineCard('TTFT 均值（实线）/ p90（虚线）', '秒，对数刻度；只统计统计段内发出、拿到首 token 的请求', lc2('ttft', 'ttftP90', { log: true, yMin: 1, yMax: 1000, tickFmt: t => t + ' s' }));
lineCard('ITL 均值', '毫秒；开 HiSparse 后每台 D 在跑更多且存在热缓冲未命中主机读，ITL 高于同档关档', lc('itl', {}));
lineCard('P GPU 利用率均值', '%（各 P 平均）', lc('pgpu', { yMax: 100, tickFmt: t => t + '%' }));
lineCard('D KV 占用均值', '%（各 D 平均，统计段内）；NIXL 下 D 不为排队中的请求预留 KV，开 HiSparse 后每个在跑请求占的 D 显存从 2.77–3.04% 降到 1.27–1.34%', lc('dkv', { yMax: 100, tickFmt: t => t + '%' }));
lineCard('D GPU 利用率均值', '%（各 D 平均）', lc('dgpu', { yMax: 100, tickFmt: t => t + '%' }));

const HS_ONLY = MAIN.filter(l => l.hs);
lineCard('HiSparse 热缓冲 Miss Rate', '%（misses ÷ (hits + misses)，所有 D 与 TP rank 汇总）；仅统计落到主机池的 C4 查找', lc('missRate', { yMin: 0, tickFmt: t => fmt(t, 2) + '%' }), HS_ONLY);
lineCard('每台 D 动态热缓冲显存占用（有效页）', 'GiB / 台（在跑均值 × 68.55 MiB，按实际在跑请求动态分配；共有 23.21 GiB 共享 GPU 池）', lc('hotBufGib', { yMin: 0, tickFmt: t => fmt(t, 1) + ' GiB' }), HS_ONLY);
lineCard('HiSparse 主机→显存带宽（D 合计）', 'GB/s（所有 D 的 TP8 累加；4P4D 除以 32、5P3D 除以 24 为单卡 PCIe 读入带宽）', lc('h2dGbs', { yMin: 0, tickFmt: t => fmt(t, 0) + ' GB/s' }), HS_ONLY);
lineCard('HiSparse 主机池使用率均值（实线）/ 峰值（虚线）', '%（相对每台 D 255.8 GiB / 244,922 块主机池；按 262K 最大长度各档均 ≤ 14%）', lc2('hostMean', 'hostMax', { yMin: 0, tickFmt: t => fmt(t, 0) + '%' }), HS_ONLY);

const barHost = document.getElementById('bar-charts');
const barCard = (title, unit, key, tipFmt, subset) => {
  const src = subset || MAIN;
  barHost.appendChild(chartCard(title, unit, items(src),
    hidden => barChart({ series: visible(src, hidden).map(l => ({ name: l.name, color: l.color, v: l[key], layout: l })), tipFmt }),
    { shape: 'bar', linked: true }));
};
barCard('完成请求数', '条（统计段内发出并完成的请求）', 'done', v => v + ' 条');
barCard('grace 结束被取消 / 客户端错误', '条（取消为全程计数；悬停看统计段内客户端错误）', 'cancel', (v, si, li, s) => `${v} 条取消 / ${s.layout.errors[li]} 错误`);
barCard('D 抢占次数（统计段内）', '次，各 D 之和（计数器增量）', 'dpre', v => v + ' 次');
barCard('P→D KV 交接量', 'GiB / 统计段（NIXL 为 D 侧 nixl_bytes_transferred；Mooncake 为 P 日志）', 'xfer', v => fmt(v, 0) + ' GiB');
barCard('交接等待：D 首 token 距 P 返回', '秒，统计段内收到的请求均值（代理逐请求日志）', 'hwait', v => fmt(v, 2) + ' s');
barCard('HiSparse 热缓冲 Miss Rate（柱状对照）', '%（misses ÷ (hits + misses)）', 'missRate', v => fmt(v, 2) + '%', HS_ONLY);
barCard('HiSparse 主机→显存读取总量（1800 s）', 'GiB（统计段内所有 D 的 TP8 累加，每条 584 B C4 行未命中对应 584 B）', 'h2dGib', v => fmt(v, 0) + ' GiB', HS_ONLY);

const LAT_SEGS = [['P 排队', '#4e79a7'], ['P prefill', '#8cb3d9'], ['D 排队（含等 KV）', '#f28e2b'], ['D decode', '#b07aa1']];
const latHidden = new Set();
const latCard = chartCard('每请求时延分解（统计段直方图均值）', '秒，堆叠；只统计统计段内完成的请求；页首图例可筛选配置',
  LAT_SEGS.map(([name, color]) => ({ key: name, name, color })), hidden => {
    const cols = LEVELS.flatMap((lv, li) => MAIN.filter(l => l.done[li] != null && !latHidden.has(l.key)).map(l => ({ lv, li, l })));
    const segs = LAT_SEGS.map(([name, color], si) => ({ name, color, si })).filter(sg => !hidden.has(sg.name));
    return stackChart({
      groups: cols.map(c => `p${c.lv} ${c.l.tag}`),
      segs: segs.map(sg => ({ name: sg.name, color: sg.color, v: cols.map(c => c.l.lat[c.li][sg.si] || 0) })),
      tipFmt: v => fmt(v, 1) + ' s' });
  }, { shape: 'bar' });
barHost.appendChild(latCard);
onGlobalLegend((hidden, changed) => {
  changed.forEach(k => hidden.has(k) ? latHidden.add(k) : latHidden.delete(k));
  latCard.rerender();
});

const W5 = ['15–20', '20–25', '25–30', '30–35', '35–40', '40–45'];
LEVELS.forEach((lv, li) => {
  const ls = MAIN.filter(l => l.win5[li]);
  barHost.appendChild(chartCard(`p${lv} 分时段窗口输出速度`, 'tok/s（每 5 分钟估计）；横轴为 PROFILING 开始后的分钟',
    items(ls), hidden => tsChart({ labels: W5, series: visible(ls, hidden).map(l => ({ name: l.name, color: l.color, v: l.win5[li] })) }),
    { linked: true }));
});

const tables = document.getElementById('tables');
const best = (arr, i, hi) => { const vs = MAIN.map(x => arr(x)[i]).filter(v => v != null); return vs.length ? (hi ? Math.max(...vs) : Math.min(...vs)) : null; };
const cell = (v, i, get, hi, d) => ({ __html: v === best(get, i, hi) ? `<span class="best">${fmt(v, d)}</span>` : fmt(v, d) });
const perLevel = (head, value) => LEVELS.map(lv => `p${lv} ${head}`).map((h, i) => [h, value, i]);
const tableBy = (title, columns, subset) => {
  const src = subset || MAIN;
  tables.appendChild(document.createElement('h3')).textContent = title;
  tables.appendChild(mkTable(['配置', ...columns.map(c => c[0])], src.map(l => [l.name, ...columns.map(([, f, i]) => f(l, i))])));
};
const run = (l, i) => l.done[i] != null;
tableBy('窗口内输出吞吐 tok/s（每列最高者加粗）', perLevel('', (l, i) => run(l, i) ? cell(l.thrWin[i], i, x => x.thrWin, true) : '—'));
tableBy('输出吞吐 tok/s（AIPerf，全程含 grace）', perLevel('', (l, i) => l.thr[i] != null ? fmt(l.thr[i]) : '—'));
tableBy('TTFT 均值 / p90（秒）', perLevel('', (l, i) => l.ttft[i] != null ? `${fmt(l.ttft[i])} / ${fmt(l.ttftP90[i])}` : '—'));
tableBy('ITL 均值（毫秒）', perLevel('', (l, i) => l.itl[i] != null ? fmt(l.itl[i]) : '—'));
tableBy('完成 / 取消 / 错误（条）', perLevel('', (l, i) => run(l, i) ? `${l.done[i]} / ${l.cancel[i]} / ${l.errors[i]}` : '—'));
tableBy('P GPU / D GPU（统计段均值）', perLevel('', (l, i) => run(l, i) ? `${fmt(l.pgpu[i], 0)}% / ${fmt(l.dgpu[i], 0)}%` : '—'));
tableBy('P KV / D KV 占用（统计段均值）', perLevel('', (l, i) => run(l, i) ? `${fmt(l.pkv[i], 0)}% / ${fmt(l.dkv[i], 0)}%` : '—'));
tableBy('D 抢占次数 / 交接等待 s / P→D GiB', perLevel('', (l, i) => run(l, i) ? `${l.dpre[i]} / ${fmt(l.hwait[i], 2)} / ${fmt(l.xfer[i], 0)}` : '—'));
tableBy('P 新计算 tok/s（引擎日志）/ 前缀复用估计', perLevel('', (l, i) => run(l, i) ? `${fmt(l.pcomp[i], 0)} / ${l.reuse[i] == null ? '—' : fmt(100 * l.reuse[i], 0) + '%'}` : '—'));
tableBy('HiSparse 热缓冲 Miss Rate / 命中率（%）', perLevel('', (l, i) => l.missRate[i] != null ? `${fmt(l.missRate[i], 2)}% / ${fmt(100 - l.missRate[i], 2)}%` : '—'), HS_ONLY);
tableBy('每台 D 动态热缓冲显存（有效页 GiB / 共享池配额 GiB）', perLevel('', (l, i) => l.hotBufGib[i] != null ? `${fmt(l.hotBufGib[i], 2)} / ${fmt(l.hotQuotaGib[i], 2)}` : '—'), HS_ONLY);
tableBy('HiSparse 主机→显存带宽 GB/s（D 合计 / 单卡 PCIe）', perLevel('', (l, i) => l.h2dGbs[i] != null ? `${fmt(l.h2dGbs[i], 1)} / ${fmt(l.h2dPerGpuGbs[i], 2)}` : '—'), HS_ONLY);
tableBy('HiSparse 主机池使用率 均值 / 峰值（%）', perLevel('', (l, i) => l.hostMean[i] != null ? `${fmt(l.hostMean[i], 1)}% / ${fmt(l.hostMax[i], 1)}%` : '—'), HS_ONLY);

tables.appendChild(document.createElement('h3')).textContent = '每请求时延分解（秒）';
tables.appendChild(mkTable(['配置', '档', 'P 排队', 'P prefill', 'D 排队（含等 KV）', 'D decode'],
  LEVELS.flatMap((lv, li) => MAIN.filter(l => run(l, li)).map(l => [l.name, 'p' + lv, ...l.lat[li].map(v => fmt(v, 2))]))));

const byKey = k => MAIN.find(l => l.key === k);
document.getElementById('legend-line').appendChild(globalLegend(items(MAIN), [
  { label: '全部', match: () => true },
  { label: '只看 NIXL / NIXL + HiSparse', match: o => byKey(o.key).transport === 'nixl' },
  { label: '只看 4P4D', match: o => byKey(o.key).ratio === '4P4D' },
  { label: '只看 5P3D', match: o => byKey(o.key).ratio === '5P3D' },
  { label: '只看 HiSparse 关', match: o => !byKey(o.key).hs && byKey(o.key).transport === 'nixl' },
  { label: '只看 HiSparse 开', match: o => byKey(o.key).hs },
]));
