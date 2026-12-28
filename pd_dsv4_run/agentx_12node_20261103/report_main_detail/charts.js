const LEVELS = window.DATA.LEVELS;
const ALL = window.DATA.LAYOUTS;
const MAIN = ALL.filter(l => !l.ref);

const lineHost = document.getElementById('line-charts');
const nulls = LEVELS.map(() => null);
const items = ls => ls.map(l => ({ key: l.key, name: `${l.name}（${l.gpus} 卡）`, color: l.color }));
const visible = (ls, hidden) => ls.filter(l => !hidden.has(l.key));
const lc = (key, extra) => ls => lineChart({ series: ls.map(l => ({ name: l.name, color: l.color, v: l[key] || nulls })), ...extra });
const lc2 = (keyA, keyB, extra) => ls => lineChart({
  series: ls.flatMap(l => [
    { name: l.name + ' 均值', color: l.color, v: l[keyA] },
    ...(l.ref ? [] : [{ name: l.name + ' p90', color: l.color, v: l[keyB], dashed: true }])]), ...extra });
const lineCard = (title, unit, chart, withRef) => {
  const ls = withRef ? ALL : MAIN;
  lineHost.appendChild(chartCard(title, unit, items(ls), hidden => chart(visible(ls, hidden)), { linked: true }));
};
lineCard('窗口内输出吞吐', 'tok/s，1800 s 发送窗口内按请求均摊；灰色系为参考报告（25.181，16 / 24 卡）的“发送窗口输出速度（估计）”', lc('thrWin', {}), true);
lineCard('输出吞吐（AIPerf，含 grace）', 'tok/s，分母含 600 s grace', lc('thr', {}), true);
lineCard('每卡输出吞吐（窗口内）', 'tok/s/GPU；本轮 4 台 32 卡、8 台 64 卡，参考 1P1D 16 卡、其余 24 卡', lc('perGpu', {}), true);
lineCard('TTFT 均值（实线）/ p90（虚线）', '秒，对数刻度；只统计拿到首 token 的请求，参考报告只有均值', lc2('ttft', 'ttftP90', { log: true, yMin: 1, yMax: 1000, tickFmt: t => t + ' s' }), true);
lineCard('ITL 均值', '毫秒；PP2×TP4 每个解码步经过两段；V2 的 D 承接了更多并发，单请求 ITL 未降', lc('itl', {}), true);
lineCard('P GPU 利用率均值', '%（各 P 平均）；健康档位 P 已接近算满；参考报告无此指标', lc('pgpu', { yMax: 100, tickFmt: t => t + '%' }), false);
lineCard('D KV 占用均值', '%（各 D 平均，窗口内）；PP2×TP4 p128 只用到一半；参考报告无此指标', lc('dkv', { yMax: 100, tickFmt: t => t + '%' }), false);
lineCard('D GPU 利用率均值', '%（各 D 平均）；参考报告无此指标', lc('dgpu', { yMax: 100, tickFmt: t => t + '%' }), false);

const barHost = document.getElementById('bar-charts');
const barCard = (title, unit, key, tipFmt) => barHost.appendChild(chartCard(title, unit, items(MAIN),
  hidden => barChart({ series: visible(MAIN, hidden).map(l => ({ name: l.name, color: l.color, v: l[key], layout: l })), tipFmt }),
  { shape: 'bar', linked: true }));
barCard('完成请求数', '条（发送窗口 + grace 内完成；「后 30 min」与「… MTP burst」档为各自统计段内发出并完成的请求）', 'done', v => v + ' 条');
barCard('grace 结束被取消', '条；客户端错误均为 0', 'cancel', (v, si, li, s) => `${v} 条取消 / ${s.layout.errors[li]} 错误`);
barCard('D 抢占次数（发送窗口内）', '次，各 D 之和', 'dpre', v => v + ' 次');
barCard('P→D KV 交接量（MooncakeConnector）', 'GiB / 发送窗口，P 日志累加；MLA latent 在 TP 各卡复制，TP8 每次交接搬 8 份、PP2×TP4 搬 4 份', 'xfer', v => fmt(v, 0) + ' GiB');
barCard('交接等待：D 首 token 距 P 返回', '秒，窗口内收到的请求均值（代理逐请求日志）；含 D 接纳排队、RDMA 写入与第一步解码', 'hwait', v => fmt(v, 1) + ' s');
// Legend toggles the latency segments; the page-level legend filters the configs.
const LAT_SEGS = [['P 排队', '#4e79a7'], ['P prefill', '#8cb3d9'], ['D 排队（含等 KV）', '#f28e2b'], ['D decode', '#b07aa1']];
const latHidden = new Set();
const latCard = chartCard('每请求时延分解（发送窗口直方图均值）', '秒，堆叠；只统计窗口内完成的请求；页首图例可筛选配置',
  LAT_SEGS.map(([name, color]) => ({ key: name, name, color })), hidden => {
    const cols = LEVELS.flatMap((lv, li) => MAIN.filter(l => l.done[li] != null && !latHidden.has(l.key)).map(l => ({ lv, li, l })));
    const segs = LAT_SEGS.map(([name, color], si) => ({ name, color, si })).filter(sg => !hidden.has(sg.name));
    return stackChart({
      groups: cols.map(c => `p${c.lv} ${c.l.key}`),
      segs: segs.map(sg => ({ name: sg.name, color: sg.color, v: cols.map(c => c.l.lat[c.li][sg.si] || 0) })),
      tipFmt: v => fmt(v, 1) + ' s' });
  }, { shape: 'bar' });
barHost.appendChild(latCard);
onGlobalLegend((hidden, changed) => {
  changed.forEach(k => hidden.has(k) ? latHidden.add(k) : latHidden.delete(k));
  latCard.rerender();
});
const W5 = ['0–5', '5–10', '10–15', '15–20', '20–25', '25–30'];
LEVELS.forEach((lv, li) => {
  const ls = MAIN.filter(l => l.win5[li]);
  const unit = 'tok/s（每 5 分钟估计）' + (ls.some(l => l.skip)
    ? '；「后 30 min」档的横轴是它自己的第 30–60 分钟，「… MTP burst」档是各自的第 15–45 分钟' : '');
  barHost.appendChild(chartCard(`p${lv} 分时段窗口输出速度`, unit, items(ls),
    hidden => tsChart({ labels: W5, series: visible(ls, hidden).map(l => ({ name: l.name, color: l.color, v: l.win5[li] })) }),
    { linked: true }));
});

const tables = document.getElementById('tables');
const best = (arr, i, hi) => { const vs = MAIN.map(x => arr(x)[i]).filter(v => v != null); return hi ? Math.max(...vs) : Math.min(...vs); };
const cell = (v, i, get, hi, d) => ({ __html: v === best(get, i, hi) ? `<span class="best">${fmt(v, d)}</span>` : fmt(v, d) });
const perLevel = (head, value) => LEVELS.map(lv => `p${lv} ${head}`).map((h, i) => [h, value, i]);
const tableBy = (title, rows, columns) => {
  tables.appendChild(document.createElement('h3')).textContent = title;
  tables.appendChild(mkTable(['配置', ...columns.map(c => c[0])], rows.map(l => [`${l.name}（${l.gpus} 卡）`, ...columns.map(([, f, i]) => f(l, i))])));
};
const has = (l, i) => l.thrWin[i] != null;
const run = (l, i) => !l.ref && l.done[i] != null;
tableBy('窗口内输出吞吐 tok/s（每列最高者加粗）', ALL, perLevel('', (l, i) => has(l, i) ? (l.ref ? fmt(l.thrWin[i], 0) : cell(l.thrWin[i], i, x => x.thrWin, true)) : '—'));
tableBy('输出吞吐 tok/s（AIPerf，含 grace）', ALL, perLevel('', (l, i) => l.thr[i] != null ? fmt(l.thr[i]) : '—'));
tableBy('TTFT 均值 / p90（秒）', ALL, perLevel('', (l, i) => l.ttft[i] != null ? `${fmt(l.ttft[i])} / ${fmt(l.ttftP90[i])}` : '—'));
tableBy('ITL 均值（毫秒）', ALL, perLevel('', (l, i) => l.itl[i] != null ? fmt(l.itl[i]) : '—'));
tableBy('完成 / 取消 / 错误（条）', MAIN, perLevel('', (l, i) => run(l, i) ? `${l.done[i]} / ${l.cancel[i]} / ${l.errors[i]}` : '—'));
tableBy('P GPU / D GPU（窗口均值）', MAIN, perLevel('', (l, i) => run(l, i) ? `${fmt(l.pgpu[i], 0)}% / ${fmt(l.dgpu[i], 0)}%` : '—'));
tableBy('P KV / D KV 占用（窗口均值）', MAIN, perLevel('', (l, i) => run(l, i) ? `${fmt(l.pkv[i], 0)}% / ${fmt(l.dkv[i], 0)}%` : '—'));
tableBy('D 抢占次数 / 交接等待 s / P→D GiB', MAIN, perLevel('', (l, i) => run(l, i) ? `${l.dpre[i]} / ${fmt(l.hwait[i], 1)} / ${fmt(l.xfer[i], 0)}` : '—'));
tableBy('P 新计算 tok/s（引擎日志）/ 前缀复用估计', MAIN, perLevel('', (l, i) => run(l, i) ? `${fmt(l.pcomp[i], 0)} / ${l.reuse[i] == null ? '—' : fmt(100 * l.reuse[i], 0) + '%'}` : '—'));
tables.appendChild(document.createElement('h3')).textContent = '每请求时延分解（秒）';
tables.appendChild(mkTable(['配置', '档', 'P 排队', 'P prefill', 'D 排队（含等 KV）', 'D decode'],
  LEVELS.flatMap((lv, li) => MAIN.filter(l => run(l, li)).map(l => [`${l.name}（${l.gpus} 卡）`, 'p' + lv, ...l.lat[li].map(v => fmt(v, 1))]))));
document.getElementById('legend-line').appendChild(globalLegend(items(ALL), [
  { label: '全部', match: () => true },
  { label: '只看 32 卡', match: o => ALL.find(l => l.key === o.key).gpus === 32 && !ALL.find(l => l.key === o.key).ref },
  { label: '只看 64 卡', match: o => ALL.find(l => l.key === o.key).gpus === 64 },
  { label: '只看参考', match: o => ALL.find(l => l.key === o.key).ref },
  { label: '只看 burst', match: o => /burst/.test(ALL.find(l => l.key === o.key).name) },
]));
