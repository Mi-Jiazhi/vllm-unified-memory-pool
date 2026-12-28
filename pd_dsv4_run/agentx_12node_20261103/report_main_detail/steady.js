// p384 stationarity check: 2-minute series of the three p384 runs on one minute axis.
(() => {
  const ST = window.STEADY, host = document.getElementById('steady-charts');
  if (!ST || !host) return;
  const XMAX = Math.max(...ST.runs.map(r => r.window));
  const BAND = [30, 60];

  function minuteChart(spec) {
    const W = 560, H = 296, L = 54, R = 14, T = 12, B = 26;
    const vals = spec.series.flatMap(s => s.pts.map(p => p[1]).filter(v => v != null));
    if (!vals.length) return emptyChart();
    const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
    const ax = fitAxis(vals, { ceil: spec.yMax });
    const x = m => L + m / XMAX * (W - L - R), y = v => T + (1 - (v - ax.lo) / (ax.hi - ax.lo)) * (H - T - B);
    S('rect', { x: x(BAND[0]), y: T, width: x(BAND[1]) - x(BAND[0]), height: H - T - B, fill: '#f5f1f8' }, svg);
    S('text', { x: (x(BAND[0]) + x(BAND[1])) / 2, y: T + 12, 'text-anchor': 'middle', 'font-size': 10, fill: '#8a6d96' }, svg)
      .textContent = '1 h 档的统计段（第 30–60 分钟）';
    for (const t of ax.ticks) {
      S('line', { x1: L, x2: W - R, y1: y(t), y2: y(t), stroke: '#eceff4' }, svg);
      S('text', { x: L - 6, y: y(t) + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg)
        .textContent = t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(ax.dec);
    }
    for (let m = 0; m <= XMAX; m += 10) {
      S('text', { x: x(m), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = m + '′';
    }
    S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
    S('line', { x1: L, x2: L, y1: T, y2: H - B, stroke: '#c9cfd9' }, svg);
    for (const s of spec.series) {
      let seg = [];
      const flush = () => {
        if (seg.length > 1) S('polyline', { points: seg.join(' '), fill: 'none', stroke: s.color, 'stroke-width': s.dashed ? 1.6 : 2,
          'stroke-dasharray': s.dashed ? '5 4' : 'none' }, svg);
        seg = [];
      };
      s.pts.forEach(([m, v]) => { if (v == null) flush(); else seg.push(`${x(m)},${y(v)}`); });
      flush();
      if (s.dashed) continue;
      s.pts.forEach(([m, v], i) => {
        if (v == null) return;
        const c = S('circle', { cx: x(m), cy: y(v), r: 2.6, fill: s.color, stroke: '#fff', 'stroke-width': 1 }, svg);
        S('title', {}, c).textContent = `${s.name} · 第 ${s.span[i]} 分钟：${spec.fmt(v)}`;
      });
    }
    return svg;
  }

  const items = ST.runs.map(r => ({ key: r.key, name: r.name, color: r.color }));
  const runSeries = (f, hidden) => ST.runs.filter(r => !hidden.has(r.key)).map(r => ({
    name: r.name, color: r.color,
    pts: r.bins.map(b => [b.min + r.bin / 2, f(b, r)]),
    span: r.bins.map(b => `${b.min}–${b.min + r.bin}`),
  }));
  const card = (title, unit, f, opts = {}) => host.appendChild(chartCard(title, unit, items.concat(opts.extraItems || []),
    hidden => minuteChart({
      series: runSeries(f, hidden).concat(opts.extra ? opts.extra(hidden) : []),
      fmt: opts.fmt || (v => fmt(v, 0)), yMax: opts.yMax,
    })));

  const pools = ST.runs.filter((r, i) => ST.runs.findIndex(o => o.pool.toFixed(1) === r.pool.toFixed(1)) === i);
  const poolItems = pools.map(r => ({ key: 'pool' + r.key, name: `D KV 池 ${fmt(r.pool, 1)}M（${r.name.split(' ')[1]}）`, color: r.color }));
  const poolLines = hidden => pools.filter(r => !hidden.has('pool' + r.key)).map(r => ({
    name: 'D KV 池', color: r.color, dashed: true, pts: [[0, r.pool], [XMAX, r.pool]], span: [] }));
  const tok = v => fmt(v, 1) + 'M token';
  const sec = v => fmt(v, 1) + ' s';

  card('客户端在途请求', '条；AIPerf 记录的请求区间覆盖 2 分钟格中点的个数（主代理 + 子代理）', b => b.inflight);
  card('在途上下文', 'M token；在途请求的输入长度之和', b => b.ctx_m, { fmt: tok });
  card('D 已用 KV', 'M token = 各 D 的 KV 占用均值 × D 的 KV 池；虚线为 3 台 / 4 台 D 的池容量',
    (b, r) => b.d_kv == null ? null : b.d_kv / 100 * r.pool, { fmt: tok, extra: poolLines, extraItems: poolItems });
  card('D KV 占用', '%，各 D 平均', b => b.d_kv, { yMax: 100, fmt: v => fmt(v, 0) + '%' });
  card('D capacity 等待', '条，各 D 之和：已到达 D、D 还没为它预留整段 KV 的请求', b => b.d_cap);
  card('D 在跑', '条，各 D 之和', b => b.d_run);
  card('D 抢占', '次 / 2 分钟，各 D 之和（计数器增量）', b => b.d_pre);
  card('P 排队', '条，各 P 之和', b => b.p_wait);
  card('活跃子代理会话', '条；首个请求发出到最后一个请求结束之间的子代理流', b => b.alive_sub);
  card('端到端时延（按发出时刻分箱）', '秒，格内发出的请求均值', b => b.lat_s, { fmt: sec });
  card('TTFT（按发出时刻分箱）', '秒，格内发出的请求均值', b => b.ttft_s, { fmt: sec });
})();
