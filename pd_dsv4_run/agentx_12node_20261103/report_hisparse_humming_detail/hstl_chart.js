'use strict';
/* ===== HiSparse D 侧 30 s 粒度演化（基于 hstl_*.json） ===== */
(function () {
  const HSTL = window.HSTL || [];
  const host = document.getElementById('hstl-charts');
  if (!host || !HSTL.length) return;

  const sel = document.getElementById('hstl-sel');
  HSTL.forEach((d, i) => {
    const o = document.createElement('option');
    o.value = i;
    o.textContent = d.title;
    sel.appendChild(o);
  });
  // 默认先看 p320 开档（能直观看到第 41 分钟 = 统计段第 26 分钟越过 90% 水位的过程）
  const defIdx = HSTL.findIndex(d => d.case === 'B8m_5p3d_hs_b_p320');
  sel.value = defIdx >= 0 ? String(defIdx) : '0';

  const PANELS = [
    { key: 'kv', h: 68, title: 'D KV 占用 %（虚线为 90% 水位线）', color: '#1f77b4', pct: true, ref: 90 },
    { key: 'run', h: 68, title: '每台 D 在跑请求数', color: '#005c45' },
    { key: 'miss', h: 68, title: 'HiSparse 热缓冲 Miss Rate %（30 s 窗聚合；若为 0 则该步无回传刷新）', color: '#d62728', pct: true },
    { key: 'pending', h: 68, title: '待写回 / 传输中的页数（3 台 D 合计）', color: '#ff7f0e' },
    { key: 'h2d_gbs', h: 68, title: '主机→显存带宽 GB/s（3 台 D TP8 合计）', color: '#9467bd' },
    { key: 'gen_d', h: 68, title: '每台 D 输出吞吐 tok/s', color: '#2ca02c' },
  ];

  const box = document.getElementById('hstl-svg');
  const tip = document.getElementById('hstl-tip');
  const W = 920, L = 46, R = 14, TOP = 8, GAP = 6, BOT = 24;
  const totalH = PANELS.reduce((a, p) => a + p.h + GAP, 0) - GAP + BOT;
  const plotW = W - L - R;

  function render() {
    const d = HSTL[+sel.value];
    const bins = d.bins;
    box.innerHTML = '';
    tip.style.display = 'none';
    const svg = S('svg', { viewBox: `0 0 ${W} ${totalH}` });
    svg.style.display = 'block';
    box.appendChild(svg);

    let y = TOP;
    for (const p of PANELS) { p.y0 = y; y += p.h + GAP; }
    const m0 = 15, m1 = 45;
    const x = m => L + (m - m0) / (m1 - m0) * plotW;

    for (let m = 15; m <= 45; m += 5) {
      S('line', { x1: x(m), x2: x(m), y1: TOP, y2: totalH - BOT, stroke: '#e8ebf0' }, svg);
      S('text', { x: x(m), y: totalH - 7, 'text-anchor': 'middle', 'font-size': 10, fill: '#5b6472' }, svg).textContent = m + '′';
    }

    for (const p of PANELS) {
      const vals = bins.map(b => b[p.key]).filter(v => v != null && isFinite(v));
      const ax = fitAxis(vals.length ? vals : [0, 1], { ceil: p.pct ? 100 : undefined, maxTicks: 3 });
      const yOf = v => p.y0 + p.h - 2 - (Math.min(ax.hi, Math.max(ax.lo, v)) - ax.lo) / (ax.hi - ax.lo) * (p.h - 14);
      S('rect', { x: L, y: p.y0, width: plotW, height: p.h, fill: '#fbfcfe', stroke: '#e4e7ec' }, svg);
      S('text', { x: L + 4, y: p.y0 + 11, 'font-size': 10, fill: p.color, 'font-weight': 600 }, svg).textContent = p.title;
      for (const v of ax.ticks) {
        const yy = yOf(v);
        S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eef1f5' }, svg);
        S('text', { x: L - 4, y: yy + 3, 'text-anchor': 'end', 'font-size': 9, fill: '#8a919d' }, svg).textContent = +v.toFixed(ax.dec) + (p.pct ? '%' : '');
      }
      if (p.ref != null && p.ref >= ax.lo && p.ref <= ax.hi) {
        S('line', { x1: L, x2: W - R, y1: yOf(p.ref), y2: yOf(p.ref), stroke: '#d62728', 'stroke-dasharray': '4 3', 'stroke-width': 1 }, svg);
      }
      const pts = bins.map(b => b[p.key] == null ? null : `${x(15 + b.min).toFixed(2)},${yOf(b[p.key]).toFixed(2)}`).filter(Boolean);
      if (pts.length > 1) {
        S('polyline', { points: pts.join(' '), fill: 'none', stroke: p.color, 'stroke-width': 1.7 }, svg);
      }
    }

    let cross = null;
    const ov = S('rect', { x: L, y: TOP, width: plotW, height: totalH - BOT - TOP, fill: 'transparent' }, svg);
    ov.addEventListener('mouseleave', () => { tip.style.display = 'none'; if (cross) { cross.remove(); cross = null; } });
    ov.addEventListener('mousemove', e => {
      const r = svg.getBoundingClientRect();
      const px = (e.clientX - r.left) * (W / r.width);
      const m = Math.max(m0, Math.min(m1, m0 + (px - L) / plotW * (m1 - m0)));
      if (!cross) cross = S('line', { y1: TOP, y2: totalH - BOT, stroke: '#5b6472', 'stroke-dasharray': '3 3', 'pointer-events': 'none' }, svg);
      cross.setAttribute('x1', x(m)); cross.setAttribute('x2', x(m));
      const idx = Math.max(0, Math.min(bins.length - 1, Math.round((m - 15) * 2)));
      const b = bins[idx];
      tip.innerHTML = `<b>${d.title} · 第 ${(15 + b.min).toFixed(1)} 分钟</b><br>`
        + `D KV：${b.kv.toFixed(1)}% · 在跑：${b.run.toFixed(1)}<br>`
        + `Miss Rate：${b.miss == null ? '—' : b.miss.toFixed(2) + '%'} · Pending：${b.pending.toFixed(1)}<br>`
        + `H2D 带宽：${b.h2d_gbs.toFixed(1)} GB/s · 每台 D 产出：${b.gen_d.toFixed(0)} tok/s`;
      tip.style.display = 'block';
      const hostR = box.getBoundingClientRect();
      let tx = e.clientX - hostR.left + 14, ty = e.clientY - hostR.top + 10;
      if (tx > hostR.width - 260) tx = e.clientX - hostR.left - 260;
      tip.style.left = tx + 'px'; tip.style.top = ty + 'px';
    });
  }

  sel.onchange = render;
  render();
})();
