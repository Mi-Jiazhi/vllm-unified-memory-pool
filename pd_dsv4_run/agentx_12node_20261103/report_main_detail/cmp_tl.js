'use strict';
/* ===== 时间线对比：勾选多个「配置 × 档位」，每个指标单独一个小图、图内叠加各档曲线 =====
   数据与上方单档时间线同源（window.BN.cases）。与单档视图的分工：单档图里颜色编码
   曲线（指标），这里颜色编码档位（配置）；指标身份由每个小图的标题承载，同一配置勾
   多档时第二档起用虚线区分。每个小图的 y 轴按所选各档的最大值统一缩放。 */
(function () {
  const host = document.getElementById('bn-cmp-tl');
  if (!host) return;
  const BN = window.BN, META = window.BN_META;
  const STEP = 1 / 6;  // 10 s grid, minutes
  const CLS = ['P 瓶颈', 'D 瓶颈', 'P、D 同受限', '负载节奏限制'];
  const CCLR = ['#d62728', '#1f77b4', '#9467bd', '#8c8c8c'];
  // one small chart per series; these series are percentages (fixed 0–100 axis)
  const PCT = new Set(['p_gpu', 'd_gpu', 'd_kv_avg', 'd_kv_max', 'p_kv']);
  const SERIES = BN.cases[0].series.map(s => ({ key: s.key, name: s.name, color: s.color }));
  const PH = 44, PGAP = 6;  // small-chart height / gap

  function el(tag, cls, parent) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (parent) parent.appendChild(e);
    return e;
  }
  function bandAt(c, m) {
    for (const b of c.bands) if (m >= b[0] && m < b[1]) return b[2];
    return c.bands.length ? c.bands[c.bands.length - 1][2] : 3;
  }
  function fmtV(v) { return Math.abs(v) >= 100 ? Math.round(v) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2); }

  // ---------- case checkboxes ----------
  const listBox = document.getElementById('bn-cmp-tl-list');
  const checks = [];
  BN.cases.forEach((c, i) => {
    const lab = el('label', '', listBox);
    const input = el('input', '', lab);
    input.type = 'checkbox'; input.value = i;
    const chip = el('i', 'chip', lab);
    chip.style.background = META.colors[c.cfg] || '#888';
    lab.append((META.names[c.cfg] || c.cfg) + ' p' + c.level);
    checks.push(input);
    input.onchange = draw;
  });
  const mkBtn = label => { const b = el('button', '', listBox); b.type = 'button'; b.textContent = label; return b; };
  mkBtn('全选').onclick = () => { checks.forEach(c => c.checked = true); draw(); };
  mkBtn('清空').onclick = () => { checks.forEach(c => c.checked = false); draw(); };

  (META.cmpStart || [META.start, ['cfg_P2V', 256]]).forEach(([cfg, lv]) => {
    const i = BN.cases.findIndex(c => c.cfg === cfg && c.level === lv);
    if (i >= 0) checks[i].checked = true;
  });

  // ---------- svg ----------
  const svgHost = document.getElementById('bn-cmp-tl-svg');
  const tip = document.getElementById('bn-cmp-tl-tip');
  const W = 920, L = 46, R = 10, TOP = 6, BOT = 24;
  const BAND_H = 13, BAND_GAP = 14;  // each strip carries its label above it
  let cross = null;

  function draw() {
    const sel = checks.map((c, i) => c.checked ? i : -1).filter(i => i >= 0).map(i => BN.cases[i]);
    svgHost.innerHTML = '';
    tip.style.display = 'none';
    cross = null;
    if (!sel.length) {
      const p = el('p', 'bn-hint', svgHost);
      p.style.margin = '8px 0';
      p.textContent = '勾选至少一档以显示对比时间线。';
      return;
    }
    // one entry per case: series lookup, color, dash (distinguish same-cfg levels)
    const seen = new Map();
    const items = sel.map(c => {
      const by = {}; c.series.forEach(s => by[s.key] = s);
      const occ = seen.get(c.cfg) || 0; seen.set(c.cfg, occ + 1);
      return { c, by, color: META.colors[c.cfg] || '#888', dash: ['', '5 4', '2 3'][Math.min(occ, 2)] };
    });
    const m0 = Math.min(...items.map(t => t.c.t0)), m1 = Math.max(...items.map(t => t.c.t1));
    const plotW = W - L - R;
    const x = m => L + (m - m0) / (m1 - m0) * plotW;

    // geometry: band strips first, then one small chart per series
    let y = TOP;
    const bandY = items.map(() => { const yy = y; y += BAND_H + BAND_GAP; return yy; });
    const ys = {};
    for (const s of SERIES) { ys[s.key] = y; y += PH + PGAP; }
    const totalH = y - PGAP + BOT;
    const svg = S('svg', { viewBox: `0 0 ${W} ${totalH}` });
    svg.style.display = 'block';
    svgHost.appendChild(svg);

    const yOf = (key, v) => {
      const a = draw.ax[key], f = (Math.min(a.hi, Math.max(a.lo, v)) - a.lo) / (a.hi - a.lo);
      return ys[key] + PH - 2 - f * (PH - 14);
    };

    // vertical gridlines + x ticks
    const tickStep = (m1 - m0) > 20 ? 5 : (m1 - m0) > 8 ? 2 : 1;
    for (let m = Math.ceil(m0 / tickStep) * tickStep; m <= m1 + 1e-9; m += tickStep) {
      S('line', { x1: x(m), x2: x(m), y1: TOP, y2: totalH - BOT, stroke: '#f0f2f6' }, svg);
      const lb = S('text', { x: x(m), y: totalH - 7, 'text-anchor': 'middle', 'font-size': 10, fill: '#5b6472' }, svg);
      lb.textContent = Math.round(m) + '′';
    }
    // band strips (one per case) + preemption marks
    items.forEach((t, j) => {
      const yy = bandY[j];
      const lab = S('text', { x: L + 2, y: yy - 3, 'font-size': 9.5, fill: t.color, 'font-weight': 600 }, svg);
      lab.textContent = (META.names[t.c.cfg] || t.c.cfg) + ' p' + t.c.level;
      for (const [b0, b1, cls] of t.c.bands) {
        const x0 = Math.max(x(b0), L), x1 = Math.min(x(b1), W - R);
        if (x1 <= L || x0 >= W - R) continue;
        S('rect', { x: x0, y: yy, width: Math.max(x1 - x0, 0.5), height: BAND_H, fill: CCLR[cls], opacity: .85, rx: 2 }, svg);
      }
      for (const m of (t.c.preempt_t || [])) {
        if (m < m0 || m > m1) continue;
        const px = x(m), py = yy + BAND_H / 2;
        S('path', { d: `M${px - 3},${py - 3}L${px + 3},${py + 3}M${px - 3},${py + 3}L${px + 3},${py - 3}`, stroke: '#111', 'stroke-width': 1.2 }, svg);
      }
    });
    // small charts: one per series, curves = selected cases
    draw.ax = {};
    for (const s of SERIES) {
      const pct = PCT.has(s.key);
      const vals = items.flatMap(t => (t.by[s.key] || { v: [] }).v);
      const ax = draw.ax[s.key] = fitAxis(vals, { ceil: pct ? 100 : undefined, maxTicks: 3 });
      const y0 = ys[s.key];
      S('rect', { x: L, y: y0, width: plotW, height: PH, fill: '#fbfcfe', stroke: '#e4e7ec' }, svg);
      const ttl = S('text', { x: L + 4, y: y0 + 10, 'font-size': 9.5, fill: s.color, 'font-weight': 600 }, svg);
      ttl.textContent = s.name + (pct ? ' %' : '');
      for (const v of ax.ticks) {
        const yy = yOf(s.key, v);
        S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eef1f5' }, svg);
        const lb = S('text', { x: L - 4, y: yy + 3, 'text-anchor': 'end', 'font-size': 8, fill: '#8a919d' }, svg);
        lb.textContent = +v.toFixed(ax.dec) + (pct ? '%' : '');
      }
      for (const t of items) {
        const v = t.by[s.key]; if (!v) continue;
        const pts = [];
        for (let i = 0; i < v.v.length; i++) {
          const m = t.c.t0 + i * STEP;
          if (m < m0 - STEP || m > m1 + STEP) continue;
          pts.push(`${x(m).toFixed(2)},${yOf(s.key, v.v[i]).toFixed(2)}`);
        }
        if (pts.length > 1) {
          const pl = S('polyline', { points: pts.join(' '), fill: 'none', stroke: t.color, 'stroke-width': 1.4 }, svg);
          if (t.dash) pl.setAttribute('stroke-dasharray', t.dash);
        }
      }
    }
    // hover: crosshair + per-case readout
    const ov = S('rect', { x: L, y: TOP, width: plotW, height: totalH - BOT - TOP, fill: 'transparent' }, svg);
    const svgX = e => { const r = svg.getBoundingClientRect(); return (e.clientX - r.left) * (W / r.width); };
    const mOf = px => m0 + (px - L) / plotW * (m1 - m0);
    ov.addEventListener('mouseleave', () => { tip.style.display = 'none'; if (cross) { cross.remove(); cross = null; } });
    ov.addEventListener('mousemove', e => {
      const m = Math.max(m0, Math.min(m1, mOf(svgX(e))));
      if (!cross) cross = S('line', { y1: TOP, y2: totalH - BOT, stroke: '#5b6472', 'stroke-dasharray': '3 3', 'pointer-events': 'none' }, svg);
      cross.setAttribute('x1', x(m)); cross.setAttribute('x2', x(m));
      const min = Math.floor(m), sec = Math.round((m - min) * 60);
      let rows = `<b>${min}:${String(sec).padStart(2, '0')}</b><br>`;
      for (const t of items) {
        const c = t.c, i = Math.max(0, Math.min(c.series[0].v.length - 1, Math.round((m - c.t0) / STEP)));
        const cls = bandAt(c, m), kv = t.by.d_kv_max, gen = t.by.d_gen;
        const pr = t.by.p_run, pw = t.by.p_wait, dr = t.by.d_run, dc = t.by.d_cap, dd = t.by.d_def;
        rows += `<span style="color:${CCLR[cls]}">●</span><b style="color:${t.color}">${(META.names[c.cfg] || c.cfg)} p${c.level}</b>`
          + ` · ${CLS[cls]}<br><span class="tipdim">P ${fmtV(pr ? pr.v[i] : 0)}/${fmtV(pw ? pw.v[i] : 0)}`
          + ` · D ${fmtV(dr ? dr.v[i] : 0)}/${fmtV(dc ? dc.v[i] : 0)}/${fmtV(dd ? dd.v[i] : 0)}`
          + ` · KV ${fmtV(kv ? kv.v[i] : 0)}% · ${fmtV(gen ? gen.v[i] : 0)} tok/s</span><br>`;
      }
      tip.innerHTML = rows;
      tip.style.display = 'block';
      const hostR = svgHost.getBoundingClientRect();
      let tx = e.clientX - hostR.left + 14, ty = e.clientY - hostR.top + 10;
      if (tx > hostR.width - 250) tx = e.clientX - hostR.left - 250;
      tip.style.left = tx + 'px'; tip.style.top = ty + 'px';
    });
  }
  draw();
})();