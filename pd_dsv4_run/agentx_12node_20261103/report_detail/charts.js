const LEVELS = window.DATA.LEVELS;
const ALL = window.DATA.LAYOUTS;
const MAIN = ALL.filter(l => !l.ref);

const lineHost = document.getElementById('line-charts');
const lc = (key, extra, withRef) => lineChart({
  series: (withRef ? ALL : MAIN).map(l => ({ name: l.name, color: l.color, v: l[key] || LEVELS.map(() => null) })), ...extra });
const lc2 = (keyA, keyB, extra) => lineChart({
  series: ALL.flatMap(l => [
    { name: l.name + ' 均值', color: l.color, v: l[keyA] },
    { name: l.name + ' p90', color: l.color, v: l[keyB], dashed: true }]), ...extra });
lineHost.appendChild(card('窗口内输出吞吐', 'tok/s，1800 s 发送窗口内按请求均摊；灰点为 S1 p256 参照', lc('thrWin', {}, true)));
lineHost.appendChild(card('输出吞吐（AIPerf，含 grace）', 'tok/s；grace 期内 D 仍在消化积压，B / C p256 几乎没有产出', lc('thr', {}, true)));
lineHost.appendChild(card('每卡输出吞吐（窗口内）', 'tok/s/GPU，每组 32 卡', lc('perGpu', {}, true)));
lineHost.appendChild(card('TTFT 均值（实线）/ p90（虚线）', '秒，对数刻度；只统计拿到首 token 的请求', lc2('ttft', 'ttftP90', { log: true, yMin: 1, yMax: 3000, tickFmt: t => t + ' s' })));
lineHost.appendChild(card('ITL 均值', '毫秒；PP4×TP2 每步串行 4 段；B p256 被抢占重算拖到 0.6 s', lc('itl', {}, true)));
lineHost.appendChild(card('P GPU 利用率均值', '%（各 P 平均）；没有一组的 P 在算满', lc('pgpu', { yMax: 100, tickFmt: t => t + '%' }, true)));
lineHost.appendChild(card('D KV 占用均值', '%（各 D 平均，窗口内）；C p256 的均值低是因为抢占后 KV 被清空', lc('dkv', { yMax: 100, tickFmt: t => t + '%' }, true)));
lineHost.appendChild(card('D GPU 利用率均值', '%；所有档位都接近 100%，但 A / B / C p256 的大部分时间在本地重算', lc('dgpu', { yMax: 100, tickFmt: t => t + '%' })));

const barHost = document.getElementById('bar-charts');
const bl = legendRow(MAIN.map(l => l.name), MAIN.map(l => l.color), 'bar');
barHost.appendChild(card('完成请求数', '条（发送窗口 + grace 内完成）', barChart({ series: MAIN.map(l => ({ name: l.name, color: l.color, v: l.done })), tipFmt: v => v + ' 条' }), bl));
barHost.appendChild(card('grace 结束被取消', '条；错误均为 0', barChart({ series: MAIN.map(l => ({ name: l.name, color: l.color, v: l.cancel })), tipFmt: (v, si, li) => `${v} 条取消 / ${MAIN[si].errors[li]} 错误` }), bl));
barHost.appendChild(card('D 抢占次数（发送窗口内）', '次；各 D 之和', barChart({ series: MAIN.map(l => ({ name: l.name, color: l.color, v: l.dpre })), tipFmt: v => v + ' 次' }), bl));
barHost.appendChild(card('P→D KV 传输量（NIXL）', 'GiB / 发送窗口；TP8 D 的 8 个 rank 各拉一份 MLA latent，PP4×TP2 每 rank 只拉自己那 1/4 层', barChart({ series: MAIN.map(l => ({ name: l.name, color: l.color, v: l.xfer })), tipFmt: v => fmt(v, 0) + ' GiB' }), bl));
barHost.appendChild(card('「P 已完成 prefill、在等 D 显存」均值（下界）', '条，窗口均值；C p128 ≈ 0，其余档位 50–86 条', barChart({ series: MAIN.map(l => ({ name: l.name, color: l.color, v: l.waitd })), tipFmt: v => fmt(v, 1) + ' 条' }), bl));
const LAT_SEGS = [['P 排队', '#4e79a7'], ['P prefill', '#8cb3d9'], ['D 排队（含等 KV）', '#f28e2b'], ['D decode', '#b07aa1']];
const groups = LEVELS.flatMap((lv, li) => MAIN.map(l => `p${lv} ${l.key}`));
const ll1 = legendRow(LAT_SEGS.map(s => s[0]), LAT_SEGS.map(s => s[1]), 'bar');
barHost.appendChild(card('每请求时延分解（发送窗口直方图均值）', '秒，堆叠；只统计窗口内完成的请求，所以严重拥塞的档位偏乐观', stackChart({
  groups, segs: LAT_SEGS.map(([name, color], si) => ({ name, color, v: LEVELS.flatMap((_, li) => MAIN.map(l => l.lat[li][si] || 0)) })),
  tipFmt: v => fmt(v, 1) + ' s' }), ll1));
const W5 = ['0–5', '5–10', '10–15', '15–20', '20–25', '25–30'];
LEVELS.forEach((lv, li) => {
  const spec = { labels: W5, series: MAIN.map(l => ({ name: l.name, color: l.color, v: l.win5[li] })) };
  barHost.appendChild(card(`p${lv} 分时段窗口输出速度`, 'tok/s（每 5 分钟估计）；A 逐段下滑、C p128 逐段上升、C p256 第 5 分钟后归零', tsChart(spec),
    legendRow(MAIN.map(l => l.name), MAIN.map(l => l.color))));
});

const tables = document.getElementById('tables');
const best = (arr, i, hi) => { const vs = MAIN.map(x => arr(x)[i]).filter(v => v != null); return hi ? Math.max(...vs) : Math.min(...vs); };
const cell = (v, i, get, hi, d) => ({ __html: v === best(get, i, hi) ? `<span class="best">${fmt(v, d)}</span>` : fmt(v, d) });
const perLevel = (head, value) => LEVELS.map(lv => `p${lv} ${head}`).map((h, i) => [h, value, i]);
const tableBy = (title, rows, columns) => {
  tables.appendChild(document.createElement('h3')).textContent = title;
  tables.appendChild(mkTable(['组', ...columns.map(c => c[0])], rows.map(l => [l.name, ...columns.map(([, f, i]) => f(l, i))])));
};
const has = (l, i) => l.thrWin[i] != null;
tableBy('窗口内输出吞吐 tok/s（每列最高者加粗）', ALL, perLevel('', (l, i) => has(l, i) ? (l.ref ? fmt(l.thrWin[i]) : cell(l.thrWin[i], i, x => x.thrWin, true)) : '—'));
tableBy('输出吞吐 tok/s（AIPerf，含 grace）', ALL, perLevel('', (l, i) => has(l, i) ? fmt(l.thr[i]) : '—'));
tableBy('TTFT 均值 / p90（秒）', ALL, perLevel('', (l, i) => has(l, i) ? `${fmt(l.ttft[i])} / ${fmt(l.ttftP90[i])}` : '—'));
tableBy('ITL 均值（毫秒）', ALL, perLevel('', (l, i) => has(l, i) ? fmt(l.itl[i]) : '—'));
tableBy('完成 / 取消 / 错误（条）', ALL, perLevel('', (l, i) => has(l, i) ? `${l.done[i]} / ${l.cancel[i]} / ${l.errors[i]}` : '—'));
tableBy('P GPU / D GPU（窗口均值）', MAIN, perLevel('', (l, i) => `${fmt(l.pgpu[i], 0)}% / ${fmt(l.dgpu[i], 0)}%`));
tableBy('P KV / D KV 占用（窗口均值）', MAIN, perLevel('', (l, i) => `${fmt(l.pkv[i], 0)}% / ${fmt(l.dkv[i], 0)}%`));
tableBy('D 抢占次数 / 「在等 D 显存」下界均值 / NIXL GiB', MAIN, perLevel('', (l, i) => `${l.dpre[i]} / ${fmt(l.waitd[i])} / ${fmt(l.xfer[i], 0)}`));
tables.appendChild(document.createElement('h3')).textContent = '每请求时延分解（秒）';
tables.appendChild(mkTable(['组', '档', 'P 排队', 'P prefill', 'D 排队（含等 KV）', 'D decode'],
  LEVELS.flatMap((lv, li) => MAIN.map(l => [l.name, 'p' + lv, ...l.lat[li].map(v => fmt(v, 1))]))));
document.getElementById('legend-line').appendChild(legendRow(ALL.map(l => `${l.name}（${l.gpus} 卡）`), ALL.map(l => l.color)));
