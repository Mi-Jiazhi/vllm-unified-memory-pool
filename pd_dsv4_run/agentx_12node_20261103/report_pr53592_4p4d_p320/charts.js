const LEVELS = window.DATA.LEVELS;
const MAIN = window.DATA.LAYOUTS;

const lineHost = document.getElementById('line-charts');
const nulls = LEVELS.map(() => null);
const items = ls => ls.map(l => ({ key: l.key, name: `${l.name}（${l.group}）`, color: l.color }));
const visible = (ls, hidden) => ls.filter(l => !hidden.has(l.key));
const lc = (key, extra) => ls => lineChart({ series: ls.map(l => ({ name: l.name, color: l.color, v: l[key] || nulls })), ...extra });
const lc2 = (keyA, keyB, extra) => ls => lineChart({
  series: ls.flatMap(l => [
    { name: l.name + ' 均值', color: l.color, v: l[keyA] },
    { name: l.name + ' p90', color: l.color, v: l[keyB], dashed: true }]), ...extra });
const lineCard = (title, unit, chart) =>
  lineHost.appendChild(chartCard(title, unit, items(MAIN), hidden => chart(visible(MAIN, hidden)), { linked: true }));
lineCard('后半稳态窗口输出吞吐', 'tok/s，统一 skip 900 s 后半稳态段（1800 s 档取 15–30 min，2700 s 档取 15–45 min）', lc('thrWin', {}));
lineCard('输出吞吐（AIPerf，全程含 grace）', 'tok/s，AIPerf 自报，含前 15 分钟 burst 积压消化与 600 s grace 排水', lc('thr', {}));
lineCard('每卡输出吞吐（稳态窗口内）', 'tok/s/GPU；所有配置均为 8 节点 64 卡 H20-3e', lc('perGpu', {}));
lineCard('TTFT 均值（实线）/ p90（虚线）', '秒，对数刻度；统计段内发出并拿到首 token 的请求', lc2('ttft', 'ttftP90', { log: true, yMin: 1, yMax: 1000, tickFmt: t => t + ' s' }));
lineCard('ITL 均值', '毫秒；NIXL 两阶段拉取不为排队请求预留 KV，4P4D p320 下每台 D 仅 8.8 条并发，ITL 快至 12.8 ms', lc('itl', {}));
lineCard('P GPU 利用率均值', '%（各 P 平均）；4P4D 在 p256 / p320 下 P 利用率达 94–95%，成为全系统瓶颈', lc('pgpu', { yMax: 100, tickFmt: t => t + '%' }));
lineCard('D KV 占用均值', '%（各 D 平均）；本轮 PR·TP8 4P4D NIXL (u90) p320 仅 31%，而 Mooncake 推送式 PP2×TP4 (u90) 达 99%', lc('dkv', { yMax: 100, tickFmt: t => t + '%' }));
lineCard('D GPU 利用率均值', '%（各 D 平均）', lc('dgpu', { yMax: 100, tickFmt: t => t + '%' }));

const barHost = document.getElementById('bar-charts');
const barCard = (title, unit, key, tipFmt) => barHost.appendChild(chartCard(title, unit, items(MAIN),
  hidden => barChart({ series: visible(MAIN, hidden).map(l => ({ name: l.name, color: l.color, v: l[key], layout: l })), tipFmt }),
  { shape: 'bar', linked: true }));
barCard('稳态窗口完成请求数', '条（统计段内发出并完成的请求；注意 900 s 窗与 1800 s 窗时长相差 2×）', 'done', v => v + ' 条');
barCard('grace 结束被取消', '条（全程计数）；悬停查看统计段内客户端错误数', 'cancel', (v, si, li, s) => `${v} 条取消 / ${s.layout.errors[li]} 错误`);
barCard('D 抢占次数（统计段内）', '次，各 D 之和；NIXL 4P4D 在 p320 下全程 0 抢占', 'dpre', v => v + ' 次');
barCard('P→D KV 交接量', 'GiB / 统计段；NIXL 档取 D 侧 nixl_bytes_transferred，Mooncake 档取 P 日志累加', 'xfer', v => fmt(v, 0) + ' GiB');
barCard('交接等待：D 首 token 距 P 返回', '秒，统计段内请求均值；本轮 NIXL 4P4D p320 仅 0.45 s', 'hwait', v => fmt(v, 2) + ' s');

const LAT_SEGS = [['P 排队', '#4e79a7'], ['P prefill', '#8cb3d9'], ['D 排队（含等 KV）', '#f28e2b'], ['D decode', '#b07aa1']];
const latHidden = new Set();
const latCard = chartCard('每请求时延分解（统计段直方图加权均值）', '秒，堆叠；直观展示 NIXL 4P4D (103.6 s P 排队 + 0.14 s D 排队) vs Mooncake 推送的排队位置迁移',
  LAT_SEGS.map(([name, color]) => ({ key: name, name, color })), hidden => {
    const cols = LEVELS.flatMap((lv, li) => MAIN.filter(l => l.done[li] != null && !latHidden.has(l.key)).map(l => ({ lv, li, l })));
    const segs = LAT_SEGS.map(([name, color], si) => ({ name, color, si })).filter(sg => !hidden.has(sg.name));
    return stackChart({
      groups: cols.map(c => `p${c.lv} ${c.l.tag}`),
      segs: segs.map(sg => ({ name: sg.name, color: sg.color, v: cols.map(c => c.l.lat[c.li][sg.si] || 0) })),
      tipFmt: v => fmt(v, 2) + ' s' });
  }, { shape: 'bar' });
barHost.appendChild(latCard);
onGlobalLegend((hidden, changed) => {
  changed.forEach(k => hidden.has(k) ? latHidden.add(k) : latHidden.delete(k));
  latCard.rerender();
});

// 0–30 min full send-window 5-min trajectory card specifically for p320 1800s runs
const W5_FULL = window.DATA.W5_FULL_P320 || [];
if (W5_FULL.length) {
  barHost.appendChild(chartCard('p320 全发送窗口 [0, 30) 分钟每 5 分钟输出速度演化', 'tok/s（每 5 分钟估计）；清晰展示 0–15 分钟 burst 起步爬坡至 15–30 分钟稳态收敛全过程',
    W5_FULL.map(s => ({ key: s.key, name: s.name, color: s.color })),
    hidden => tsChart({
      labels: ['0–5', '5–10', '10–15', '15–20', '20–25', '25–30'],
      series: W5_FULL.filter(s => !hidden.has(s.key)),
    }), { linked: true }));
}

const tables = document.getElementById('tables');
const best = (arr, i, hi) => { const vs = MAIN.map(x => arr(x)[i]).filter(v => v != null); return hi ? Math.max(...vs) : Math.min(...vs); };
const cell = (v, i, get, hi, d) => ({ __html: v === best(get, i, hi) ? `<span class="best">${fmt(v, d)}</span>` : fmt(v, d) });
const perLevel = (head, value) => LEVELS.map(lv => `p${lv} ${head}`).map((h, i) => [h, value, i]);
const tableBy = (title, columns) => {
  tables.appendChild(document.createElement('h3')).textContent = title;
  tables.appendChild(mkTable(['配置', ...columns.map(c => c[0])], MAIN.map(l => [`${l.name}（${l.group}）`, ...columns.map(([, f, i]) => f(l, i))])));
};
const run = (l, i) => l.done[i] != null;
tableBy('稳态窗口输出吞吐 tok/s（每列最高者加粗）', perLevel('', (l, i) => run(l, i) ? cell(l.thrWin[i], i, x => x.thrWin, true) : '—'));
tableBy('输出吞吐 tok/s（AIPerf，全程含 grace）', perLevel('', (l, i) => l.thr[i] != null ? fmt(l.thr[i]) : '—'));
tableBy('TTFT 均值 / p90（秒）', perLevel('', (l, i) => l.ttft[i] != null ? `${fmt(l.ttft[i])} / ${fmt(l.ttftP90[i])}` : '—'));
tableBy('ITL 均值（毫秒）', perLevel('', (l, i) => l.itl[i] != null ? cell(l.itl[i], i, x => x.itl, false) : '—'));
tableBy('完成 / 取消 / 错误（条）', perLevel('', (l, i) => run(l, i) ? `${l.done[i]} / ${l.cancel[i]} / ${l.errors[i]}` : '—'));
tableBy('P GPU / D GPU（统计段均值）', perLevel('', (l, i) => run(l, i) ? `${fmt(l.pgpu[i], 0)}% / ${fmt(l.dgpu[i], 0)}%` : '—'));
tableBy('P KV / D KV 占用（统计段均值）', perLevel('', (l, i) => run(l, i) ? `${fmt(l.pkv[i], 0)}% / ${fmt(l.dkv[i], 0)}%` : '—'));
tableBy('D 抢占次数 / 交接等待 s / P→D GiB', perLevel('', (l, i) => run(l, i) ? `${l.dpre[i]} / ${fmt(l.hwait[i], 2)} / ${fmt(l.xfer[i], 0)}` : '—'));
tableBy('P 新计算 tok/s（引擎日志）/ 前缀复用估计', perLevel('', (l, i) => run(l, i) ? `${fmt(l.pcomp[i], 0)} / ${l.reuse[i] == null ? '—' : fmt(100 * l.reuse[i], 1) + '%'}` : '—'));
tables.appendChild(document.createElement('h3')).textContent = '每请求时延分解（秒）';
tables.appendChild(mkTable(['配置', '档', 'P 排队', 'P prefill', 'D 排队（含等 KV）', 'D decode'],
  LEVELS.flatMap((lv, li) => MAIN.filter(l => run(l, li)).map(l => [`${l.name}（${l.group}）`, 'p' + lv, ...l.lat[li].map(v => fmt(v, 2))]))));

const byKey = k => MAIN.find(l => l.key === k);
document.getElementById('legend-line').appendChild(globalLegend(items(MAIN), [
  { label: '全部配置', match: () => true },
  { label: '本轮焦点 (PR 4P4D u90)', match: o => o.key === 'PR4D_u90' },
  { label: 'PR 树 NIXL 系列', match: o => byKey(o.key).tree === 'pr' },
  { label: 'u90 公平水位对标', match: o => o.key === 'PR4D_u90' || o.key === 'E8u90' },
  { label: '只看 4P4D', match: o => byKey(o.key).ratio === '4P4D' },
  { label: '只看 TP8', match: o => byKey(o.key).mode === 'TP8' },
]));
