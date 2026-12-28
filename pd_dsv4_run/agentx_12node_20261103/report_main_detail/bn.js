'use strict';

'use strict';
/* ===== 瓶颈分析 interactive section (data in window.BN) ===== */
(function () {
  const BN = window.BN;
  const NS = 'http://www.w3.org/2000/svg';
  const CLS = ['P 瓶颈', 'D 瓶颈', 'P、D 同受限', '负载节奏限制'];
  const CCLR = ['#d62728', '#1f77b4', '#9467bd', '#8c8c8c'];
  const CFG_NAMES = window.BN_META.names;
  const STEP = 1 / 6;  // 10 s grid, minutes

  function S(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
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

  const VIEW = window.BN_META.view || [0, 30];  // default x range, minutes
  const state = { ci: 0, d0: VIEW[0], d1: VIEW[1], hidden: new Set(), dragging: false, moved: false };

  // ---------- selects ----------
  const cfgSel = document.getElementById('bn-cfg');
  const lvlSel = document.getElementById('bn-lvl');
  const cfgs = [...new Set(BN.cases.map(c => c.cfg))];
  cfgs.forEach(c => { const o = el('option', '', cfgSel); o.value = c; o.textContent = CFG_NAMES[c] || c; });
  [...new Set(BN.cases.map(c => c.level))].forEach(l => { const o = el('option', '', lvlSel); o.value = l; o.textContent = 'p' + l; });
  function selectCase(ci, keepView) {
    state.ci = Math.max(0, Math.min(BN.cases.length - 1, ci));
    const c = BN.cases[state.ci];
    cfgSel.value = c.cfg; lvlSel.value = String(c.level);
    if (!keepView) { state.d0 = VIEW[0]; state.d1 = VIEW[1]; }
    render();
    document.querySelectorAll('#bn-sum tbody tr').forEach((tr, i) => tr.classList.toggle('sel', i === state.ci));
  }
  cfgSel.onchange = lvlSel.onchange = () => {
    const cfg = cfgSel.value, lvl = +lvlSel.value;
    const i = BN.cases.findIndex(c => c.cfg === cfg && c.level === lvl);
    if (i >= 0) selectCase(i, true);
  };
  document.getElementById('bn-prev').onclick = () => selectCase(state.ci - 1);
  document.getElementById('bn-next').onclick = () => selectCase(state.ci + 1);

  // ---------- stats line ----------
  function renderStats() {
    const c = BN.cases[state.ci];
    const row = BN.summary.find(s => s.cfg === c.cfg && s.level === c.level);
    const host = document.getElementById('bn-stats');
    host.innerHTML = '';
    if (!row) return;
    host.append((CFG_NAMES[c.cfg] || c.cfg) + ' p' + c.level + '：');
    [row.p, row.d, row.both, row.pace].forEach((v, i) => {
      if (v > 0) {
        const b = el('b', '', host); b.style.background = CCLR[i]; b.textContent = CLS[i] + ' ' + v + '%';
        host.append(' ');
      }
    });
  }

  // ---------- legend ----------
  const SERIES_META = {
    p_run: 'P 运行', p_wait: 'P 排队', p_gpu: 'P GPU %', d_gpu: 'D GPU %',
    d_run: 'D 运行', d_cap: 'D capacity（D 未接纳）', d_def: 'D deferred（已接纳、正在拉 KV）',
    d_kv_avg: 'D KV 均值', d_kv_max: 'D KV 最大', p_kv: 'P KV',
    wait_d: 'P 已完成 prefill、在等 D 显存（下界）',
    p_stall_d: 'P 因 D 反压停摆（台）', p_store_idle: 'P 等 store 加载空转（台）',
    d_gen: 'D 生成 tok/s', d_xfer_gb: 'P→D 交接 GB / 10 s',
  };
  const legHost = document.getElementById('bn-legend');
  const preLeg = el('span', '', legHost);
  preLeg.style.cursor = 'default';
  preLeg.append('× D 抢占');
  Object.keys(SERIES_META).forEach(k => {
    const s = BN.cases[0].series.find(x => x.key === k);
    const sp = el('span', '', legHost);
    const i = el('i', '', sp); i.style.background = s ? s.color : '#888';
    if (s && s.dash) i.style.background = `repeating-linear-gradient(90deg, ${s.color} 0 4px, transparent 4px 7px)`;
    sp.append(SERIES_META[k]);
    sp.onclick = () => { state.hidden.has(k) ? state.hidden.delete(k) : state.hidden.add(k); sp.classList.toggle('off'); render(); };
  });

  // ---------- timeline svg ----------
  // Panel titles are segment lists [text, seriesKey|'cls0..3'|null]; segments
  // with a key are drawn in that series' (or bottleneck class') curve color.
  const PANELS = [
    { key: 'band', h: 30, segs: [['瓶颈判定（10 s 主导项）：', null], ['P 瓶颈', 'cls0'], [' / ', null], ['D 瓶颈', 'cls1'], [' / ', null], ['P、D 同受限', 'cls2'], [' / ', null], ['负载节奏限制', 'cls3']] },
    { key: 'p_cnt', h: 84, segs: [['P ', null], ['运行', 'p_run'], [' / ', null], ['排队', 'p_wait'], ['（条，各 P 之和）', null]], series: ['p_run', 'p_wait'] },
    { key: 'gpu', h: 72, segs: [['GPU 利用率 %：', null], ['P', 'p_gpu'], [' / ', null], ['D', 'd_gpu'], ['（各实例平均）', null]], series: ['p_gpu', 'd_gpu'], pct: true },
    { key: 'd_cnt', h: 96, segs: [['D ', null], ['运行', 'd_run'], [' / ', null], ['capacity（D 未接纳）', 'd_cap'], [' / ', null], ['deferred（已接纳、正在拉 KV）', 'd_def'], ['（条，各 D 之和；× = D 抢占）', null]], series: ['d_run', 'd_cap', 'd_def'] },
    { key: 'kv', h: 84, segs: [['KV 占用 %：', null], ['D 最大', 'd_kv_max'], ['（虚线）/ ', null], ['D 均值', 'd_kv_avg'], [' / ', null], ['P 均值', 'p_kv']], series: ['d_kv_max', 'd_kv_avg', 'p_kv'], pct: true },
    { key: 'wait', h: 80, segs: [['P 已完成 prefill、在等 D 显存的请求数（下界，条，各 P 之和）', 'wait_d']], series: ['wait_d'] },
    { key: 'idle', h: 70, segs: [['P 空转台数：', null], ['因 D 反压停摆', 'p_stall_d'], [' / ', null], ['等 store 加载', 'p_store_idle'], ['（台）', null]], series: ['p_stall_d', 'p_store_idle'] },
    { key: 'dgen', h: 80, segs: [['D 生成 tok/s（引擎日志，各 D 之和）', 'd_gen']], series: ['d_gen'] },
    { key: 'dxfer', h: 70, segs: [['P→D 交接的 KV（MooncakeConnector，P 日志，GB / 10 s）', 'd_xfer_gb']], series: ['d_xfer_gb'] },
  ];
  window.BN_PANELS = PANELS;  // reused by the timeline-comparison card (cmp_tl.js)
  const W = 920, L = 46, R = 10, TOP = 6, GAP = 6, BOT = 24;
  const totalH = PANELS.reduce((a, p) => a + p.h + GAP, 0) - GAP + BOT;
  const svgHost = document.getElementById('bn-svg');
  const tip = document.getElementById('bn-tip');

  let svg = null, plotW = W - L - R;

  function yOf(panel, py) {  // py in 0..1 within panel (1 = top)
    return panel.y0 + panel.h - 2 - py * (panel.h - 14);
  }
  function xOf(m) { return L + (m - state.d0) / (state.d1 - state.d0) * plotW; }
  function mOf(x) { return state.d0 + (x - L) / plotW * (state.d1 - state.d0); }

  function render() {
    const c = BN.cases[state.ci];
    renderStats();
    svgHost.innerHTML = '';
    tip.style.display = 'none';
    svg = S('svg', { viewBox: `0 0 ${W} ${totalH}`, id: 'bn-tl' });
    svg.style.display = 'block';
    svgHost.appendChild(svg);
    // panel geometry
    let y = TOP;
    for (const p of PANELS) { p.y0 = y; y += p.h + GAP; }
    // clip for series
    const defs = S('defs', {}, svg);
    const cp = S('clipPath', { id: 'bn-clip' }, defs);
    S('rect', { x: L, y: TOP, width: plotW, height: totalH - BOT - TOP }, cp);

    // x ticks every 5 min within domain
    const t0g = Math.max(c.t0, 0);
    const tickStep = (state.d1 - state.d0) > 20 ? 5 : (state.d1 - state.d0) > 8 ? 2 : 1;
    const first = Math.ceil(Math.max(state.d0, t0g) / tickStep) * tickStep;
    for (let m = first; m <= Math.min(state.d1, c.t1) + 1e-9; m += tickStep) {
      S('line', { x1: xOf(m), x2: xOf(m), y1: TOP, y2: totalH - BOT, stroke: '#e8ebf0' }, svg);
      const lb = S('text', { x: xOf(m), y: totalH - 7, 'text-anchor': 'middle', 'font-size': 10, fill: '#5b6472' }, svg);
      lb.textContent = Math.round(m) + '′';
    }

    const byKey = {}; c.series.forEach(s => byKey[s.key] = s);

    // pass 1: panel frames + gridlines (below curves)
    for (const p of PANELS) {
      S('rect', { x: L, y: p.y0, width: plotW, height: p.h, fill: '#fbfcfe', stroke: '#e4e7ec' }, svg);
      const ttl = S('text', { x: L + 4, y: p.y0 + 11, 'font-size': 10, fill: '#7a828e' }, svg);
      for (const [txt, key] of p.segs) {
        const ts = S('tspan', {}, ttl);
        ts.textContent = txt;
        if (!key) continue;
        const color = key.startsWith('cls') ? CCLR[+key.slice(3)] : (byKey[key] || {}).color;
        if (color) { ts.setAttribute('fill', color); ts.setAttribute('font-weight', '600'); }
      }
      if (p.key === 'band') continue;
      const sers = p.series.map(k => byKey[k]).filter(Boolean).filter(s => !state.hidden.has(s.key));
      if (!sers.length) continue;
      const vis = [];
      sers.forEach(s => s.v.forEach((v, i) => { const m = c.t0 + i * STEP; if (m >= state.d0 && m <= state.d1) vis.push(v); }));
      const ax = p._ax = fitAxis(vis, { ceil: p.pct ? 100 : undefined, maxTicks: 3 });
      for (const v of ax.ticks) {
        const yy = yOf(p, (v - ax.lo) / (ax.hi - ax.lo));
        S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eef1f5' }, svg);
        const lb = S('text', { x: L - 4, y: yy + 3, 'text-anchor': 'end', 'font-size': 9, fill: '#8a919d' }, svg);
        lb.textContent = +v.toFixed(ax.dec) + (p.pct ? '%' : '');
      }
    }
    // pass 2: bands + series (above frames)
    const plot = S('g', { 'clip-path': 'url(#bn-clip)' }, svg);
    for (const p of PANELS) {
      if (p.key === 'band') {
        for (const [b0, b1, cls] of c.bands) {
          const x0 = Math.max(xOf(b0), L), x1 = Math.min(xOf(b1), W - R);
          if (x1 <= L || x0 >= W - R) continue;
          S('rect', { x: x0, y: p.y0 + 14, width: Math.max(x1 - x0, 0.5), height: p.h - 18, fill: CCLR[cls], opacity: .92 }, svg);
        }
        continue;
      }
      const sers = p.series.map(k => byKey[k]).filter(Boolean).filter(s => !state.hidden.has(s.key));
      for (const s of sers) {
        const ax = p._ax;
        const pts = [];
        for (let i = 0; i < s.v.length; i++) {
          const m = c.t0 + i * STEP;
          if (m < state.d0 - STEP || m > state.d1 + STEP) continue;
          const v = Math.min(ax.hi, Math.max(ax.lo, s.v[i]));
          pts.push(`${xOf(m).toFixed(2)},${yOf(p, (v - ax.lo) / (ax.hi - ax.lo)).toFixed(2)}`);
        }
        if (pts.length > 1) S('polyline', { points: pts.join(' '), fill: 'none', stroke: s.color, 'stroke-width': 1.6, 'stroke-dasharray': s.dash ? '5 4' : 'none' }, plot);
      }
    }
    // D preemption events (exact timestamps) as x marks at the top of the D panel
    const dPanel = PANELS.find(p => p.key === 'd_cnt');
    for (const m of (c.preempt_t || [])) {
      if (m < state.d0 || m > state.d1) continue;
      const px = xOf(m), py = dPanel.y0 + 20;
      S('path', { d: `M${px - 4},${py - 4}L${px + 4},${py + 4}M${px - 4},${py + 4}L${px + 4},${py - 4}`, stroke: '#111', 'stroke-width': 1.6 }, svg);
    }
    // overlay for interaction
    const ov = S('rect', { x: L, y: TOP, width: plotW, height: totalH - BOT - TOP, fill: 'transparent', id: 'bn-ov' }, svg);
    ov.addEventListener('mousemove', onMove);
    ov.addEventListener('mouseleave', () => { tip.style.display = 'none'; if (cross) { cross.remove(); cross = null; } });
    ov.addEventListener('mousedown', e => { state.dragging = true; state.moved = false; state.sx = svgX(e); state.sd0 = state.d0; state.sd1 = state.d1; });
    window.addEventListener('mouseup', () => { state.dragging = false; });
    ov.addEventListener('dblclick', () => { state.d0 = VIEW[0]; state.d1 = VIEW[1]; render(); });
    ov.addEventListener('wheel', e => {
      e.preventDefault();
      const m = mOf(svgX(e)), f = e.deltaY > 0 ? 1.2 : 1 / 1.2;
      let d0 = m - (m - state.d0) * f, d1 = m + (state.d1 - m) * f;
      d0 = Math.max(c.t0 - 0.2, d0); d1 = Math.min(c.t1 + 0.2, d1);
      if (d1 - d0 > 1) { state.d0 = d0; state.d1 = d1; render(); hover(e); }
    }, { passive: false });
    ov.addEventListener('click', e => { if (!state.moved) hover(e); });
  }

  let cross = null;
  function svgX(e) { const r = svg.getBoundingClientRect(); return (e.clientX - r.left) * (W / r.width); }
  function onMove(e) {
    if (state.dragging) {
      const dx = svgX(e) - state.sx;
      if (Math.abs(dx) > 3) state.moved = true;
      const span = state.sd1 - state.sd0, shift = -dx / plotW * span;
      let d0 = state.sd0 + shift, d1 = state.sd1 + shift;
      const c = BN.cases[state.ci];
      if (d0 < c.t0 - 0.2) { d0 = c.t0 - 0.2; d1 = d0 + span; }
      if (d1 > c.t1 + 0.2) { d1 = c.t1 + 0.2; d0 = d1 - span; }
      state.d0 = d0; state.d1 = d1; render(); return;
    }
    hover(e);
  }
  function hover(e) {
    const c = BN.cases[state.ci];
    const m = Math.max(c.t0, Math.min(c.t1, mOf(svgX(e))));
    const i = Math.max(0, Math.min(c.series[0].v.length - 1, Math.round((m - c.t0) / STEP)));
    if (!cross) cross = S('line', { y1: TOP, y2: totalH - BOT, stroke: '#5b6472', 'stroke-dasharray': '3 3', 'pointer-events': 'none' }, svg);
    cross.setAttribute('x1', xOf(m)); cross.setAttribute('x2', xOf(m));
    const cls = bandAt(c, m);
    let rows = `<b>${(CFG_NAMES[c.cfg] || c.cfg)} p${c.level} · ${fmtMin(m)}</b> · <span style="color:${CCLR[cls]}">●</span> ${CLS[cls]}<br>`;
    for (const s of c.series) {
      if (state.hidden.has(s.key)) continue;
      const v = s.v[i];
      rows += `<i style="background:${s.color}"></i>${s.name}：${fmtV(v)}<br>`;
    }
    tip.innerHTML = rows;
    tip.style.display = 'block';
    const hostR = svgHost.getBoundingClientRect();
    let tx = e.clientX - hostR.left + 14, ty = e.clientY - hostR.top + 10;
    if (tx > hostR.width - 270) tx = e.clientX - hostR.left - 270;
    tip.style.left = tx + 'px'; tip.style.top = ty + 'px';
  }
  function fmtMin(m) { const s = Math.round(m * 60); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); }
  function fmtV(v) { return Math.abs(v) >= 100 ? Math.round(v) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2); }

  // ---------- summary table ----------
  const sumHost = document.getElementById('bn-sum');
  const tbl = el('table', 'bn-sum', sumHost);
  const thead = el('thead', '', tbl);
  const hr = el('tr', '', thead);
  ['配置', '并发', 'P %', 'D %', 'P、D %', '节奏 %'].forEach(h => { const th = el('th', '', hr); th.textContent = h; });
  const tb = el('tbody', '', tbl);
  BN.summary.forEach((r, ri) => {
    const tr = el('tr', '', tb);
    const name = (CFG_NAMES[r.cfg] || r.cfg) + '（' + (window.BN_META.gpus[r.cfg] || 32) + ' 卡）';
    const td0 = el('td', '', tr); td0.textContent = name; td0.style.textAlign = 'left';
    el('td', '', tr).textContent = 'p' + r.level;
    [r.p, r.d, r.both, r.pace].forEach((v, i) => {
      const td = el('td', '', tr);
      td.textContent = Math.round(v) + '%';
      if (v > 0) { td.style.background = CCLR[i] + '22'; td.style.color = CCLR[i]; td.style.fontWeight = v >= 50 ? 700 : 400; }
    });
    tr.onclick = () => {
      const i = BN.cases.findIndex(c => c.cfg === r.cfg && c.level === r.level);
      if (i >= 0) { selectCase(i); document.getElementById('bn-svg').scrollIntoView({ behavior: 'smooth', block: 'center' }); }
    };
    if (ri === state.ci) tr.classList.add('sel');
  });

  // ---------- heatmap ----------
  const heatHost = document.getElementById('bn-heat');
  const hm = BN.heatmap, cols = hm.xlabels.length, rowsN = hm.rows.length;
  const HW = 920, HL = 150, CW = (HW - HL - 8) / cols, RH = 24, HT = 16;
  const hsvg = S('svg', { viewBox: `0 0 ${HW} ${HT + rowsN * RH + 20}` });
  hsvg.style.display = 'block';
  heatHost.appendChild(hsvg);
  hm.xlabels.forEach((x, i) => {
    const lb = S('text', { x: HL + i * CW + CW / 2, y: 11, 'text-anchor': 'middle', 'font-size': 9, fill: '#8a919d' }, hsvg);
    lb.textContent = x + '′';
  });
  hm.rows.forEach((rowLabel, ri) => {
    const cfg = rowLabel.replace(/ \d+$/, '');
    const lvl = +rowLabel.split(' ').pop();
    const y = HT + ri * RH;
    const lb = S('text', { x: HL - 6, y: y + RH / 2 + 3, 'text-anchor': 'end', 'font-size': 10, fill: '#444c58' }, hsvg);
    lb.textContent = (CFG_NAMES[cfg] || cfg) + ' p' + lvl;
    for (let ci = 0; ci < cols; ci++) {
      const z = Math.round(hm.z[ri * cols + ci]);
      const txt = Array.isArray(hm.text[0]) ? hm.text[ri][ci] : hm.text[ri * cols + ci];
      const r = S('rect', { x: HL + ci * CW, y: y + 2, width: CW - 1.5, height: RH - 4, fill: CCLR[z], opacity: .85, rx: 2 }, hsvg);
      const t = S('title', {}, r);
      t.textContent = String(txt).replace(/<br>/g, ' · ');
      r.style.cursor = 'pointer';
      r.addEventListener('click', () => {
        const i = BN.cases.findIndex(c => c.cfg === cfg && c.level === lvl);
        if (i >= 0) { selectCase(i); document.getElementById('bn-svg').scrollIntoView({ behavior: 'smooth', block: 'center' }); }
      });
    }
  });
  const hl = document.getElementById('bn-heat-legend');
  CLS.forEach((n, i) => {
    const sp = el('span', '', hl);
    const dot = el('i', 'line', sp); dot.style.background = CCLR[i];
    sp.append(n);
  });

  // init: default to the most loaded case (1P1D p128)
  const startIdx = BN.cases.findIndex(c => c.cfg === window.BN_META.start[0] && c.level === window.BN_META.start[1]);
  selectCase(startIdx >= 0 ? startIdx : 0);
})();
// ===== Per-config line charts over the concurrency levels, with toggle legends
// linked to the page-level legend (item key = layout key, i.e. cfg without 'cfg_').
function bnConfigChart(host, W, H, L, agg, curves, yFmt, tip, note) {
  const CFG_COLORS = window.BN_META.colors, CFG_ORDER = window.BN_META.order, CFG_NAMES = window.BN_META.names;
  const levels = [...new Set(window.BN.cases.map(c => c.level))].sort((a, b) => a - b);
  const R = 12, T = 12, B = 26;
  const box = document.createElement('div');
  const draw = hidden => {
    const cfgs = CFG_ORDER.filter(cfg => !hidden.has(cfg.slice(4)) && agg[cfg]);
    const vals = cfgs.flatMap(cfg => levels.flatMap(lv => agg[cfg][lv] ? curves.map(([k]) => agg[cfg][lv][k]) : []));
    if (!vals.length) { box.replaceChildren(emptyChart()); return; }
    const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
    svg.style.display = 'block'; svg.style.width = '100%';
    const ax = fitAxis(vals);
    const x = i => L + i * (W - L - R) / (levels.length - 1);
    const y = v => T + (1 - (v - ax.lo) / (ax.hi - ax.lo)) * (H - T - B);
    for (const v of ax.ticks) {
      const yy = y(v);
      S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eceff4' }, svg);
      S('text', { x: L - 5, y: yy + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = yFmt(v);
    }
    levels.forEach((lv, i) => {
      S('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = 'p' + lv;
    });
    S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
    for (const cfg of cfgs) {
      const color = CFG_COLORS[cfg];
      for (const [key, dash] of curves) {
        const pts = levels.map((lv, i) => agg[cfg][lv] ? [x(i), y(agg[cfg][lv][key]), lv] : null).filter(Boolean);
        if (pts.length > 1) {
          const pl = S('polyline', { points: pts.map(q => `${q[0].toFixed(1)},${q[1].toFixed(1)}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 2 }, svg);
          if (dash) pl.setAttribute('stroke-dasharray', dash);
        }
        for (const [px, py, lv] of pts) {
          const c = S('circle', { cx: px.toFixed(1), cy: py.toFixed(1), r: 3, fill: color, stroke: '#fff', 'stroke-width': 1 }, svg);
          S('title', {}, c).textContent = tip(cfg, lv, agg[cfg][lv]);
        }
      }
    }
    box.replaceChildren(svg);
  };
  const items = CFG_ORDER.map(cfg => ({ key: cfg.slice(4), name: CFG_NAMES[cfg], color: CFG_COLORS[cfg] }));
  const lg = toggleLegend(items, 'line', draw);
  if (note) { const sp = document.createElement('em'); sp.textContent = note; lg.el.appendChild(sp); }
  host.append(lg.el, box);
  linkLegend(lg);
  draw(lg.hidden);
}

// ===== 核心指标：P 已完成 prefill、在等 D 显存的请求数（下界，窗口均值 / 峰值）=====
(function () {
  const host = document.getElementById('bn-wait-svg');
  if (!host) return;
  const agg = {};  // cfg -> {level -> {mean, max}}
  for (const c of window.BN.cases) {
    const s = c.series.find(x => x.key === 'wait_d');
    if (!s) continue;
    const v = s.v.map(x => Math.max(0, x));
    (agg[c.cfg] = agg[c.cfg] || {})[c.level] = { mean: v.reduce((a, b) => a + b, 0) / v.length, max: Math.max(...v) };
  }
  bnConfigChart(host, 920, 300, 52, agg, [['mean', ''], ['max', '5 4']], v => v >= 100 ? Math.round(v) : +v.toFixed(1),
    (cfg, lv, a) => `${window.BN_META.names[cfg]} p${lv}：P 已完成 prefill、在等 D 显存（下界），窗口均值 ${a.mean.toFixed(1)} 条 / 峰值 ${a.max.toFixed(0)} 条`,
    '实线 = 窗口均值，虚线 = 窗口峰值');
})();

// ===== P 空转占比（窗口内 P-秒）：因 D 反压停摆 / 等 store 加载 =====
(function () {
  const NUM_P = window.BN_META.numP;
  function shareChart(hostId, key, what) {
    const host = document.getElementById(hostId);
    if (!host) return;
    const agg = {};  // cfg -> level -> {v: % of P-seconds}
    for (const c of window.BN.cases) {
      const s = c.series.find(x => x.key === key);
      if (!s) continue;
      const mean = s.v.reduce((a, b) => a + Math.max(0, b), 0) / s.v.length;
      (agg[c.cfg] = agg[c.cfg] || {})[c.level] = { v: mean / (NUM_P[c.cfg] || 1) * 100 };
    }
    bnConfigChart(host, 560, 280, 46, agg, [['v', '']], v => +v.toFixed(1) + '%', (cfg, lv, a) =>
      `${window.BN_META.names[cfg]} p${lv}：${what} ${a.v.toFixed(1)}% 的 P-秒（约 ${Math.round(a.v / 100 * 1800 * (NUM_P[cfg] || 1))} P-秒）`);
  }
  shareChart('bn-stall-svg', 'p_stall_d', 'P 因 D 反压停摆');
  shareChart('bn-store-svg', 'p_store_idle', 'P 等 store 加载空转');
})();

// ===== 精确值验证：逐请求时间戳（两档重跑）vs 计数器下界 =====
(function () {
  const V = window.BN.validation;
  const host = document.getElementById('bn-valid');
  if (!V || !host) return;
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const TITLES = { 'agentx_pd_2p1d dsv4pro_p128': '2P1D p128（D 是瓶颈）', 'agentx_pd_1p2d dsv4pro_p256': '1P2D p256（D 显存被提前预留占满）' };
  for (const [name, d] of Object.entries(V)) {
    const card = document.createElement('div'); card.className = 'card';
    const h = document.createElement('h3'); h.textContent = TITLES[name] || name; card.appendChild(h);
    const u = document.createElement('div'); u.className = 'unit';
    u.textContent = `精确值均值 ${d.exact_mean} 条（峰值 ${d.exact_max}，≥ 1 的秒数 ${d.exact_share}%）；下界均值 ${d.lower_mean} 条。10 秒平均。`;
    card.appendChild(u);
    const W = 560, H = 240, L = 40, R = 10, T = 10, B = 24;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }); svg.style.display = 'block'; svg.style.width = '100%';
    card.appendChild(svg);
    const vmax = Math.max(1, ...d.exact, ...d.lower) * 1.1;
    const x = m => L + m / 30 * (W - L - R), y = v => T + (1 - v / vmax) * (H - T - B);
    for (let i = 0; i <= 4; i++) {
      const v = vmax * i / 4;
      el('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#eceff4' }, svg);
      el('text', { x: L - 4, y: y(v) + 3, 'text-anchor': 'end', 'font-size': 9.5, fill: '#8a919d' }, svg).textContent = +v.toFixed(v < 10 ? 1 : 0);
    }
    for (let m = 0; m <= 30; m += 5) el('text', { x: x(m), y: H - 7, 'text-anchor': 'middle', 'font-size': 10, fill: '#5b6472' }, svg).textContent = m + '′';
    for (const [key, color, dash] of [['exact', '#d62728', ''], ['lower', '#1f77b4', '5 4']]) {
      const pl = el('polyline', { points: d.t.map((m, i) => `${x(m).toFixed(1)},${y(d[key][i]).toFixed(1)}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 1.6 }, svg);
      if (dash) pl.setAttribute('stroke-dasharray', dash);
    }
    const lg = document.createElement('div'); lg.className = 'legend';
    for (const [label, color] of [['精确值（P 完成 → D 接纳）', '#d62728'], ['下界（计数器公式，虚线）', '#1f77b4']]) {
      const sp = document.createElement('span'); const i = document.createElement('i'); i.className = 'line'; i.style.background = color;
      sp.appendChild(i); sp.appendChild(document.createTextNode(label)); lg.appendChild(sp);
    }
    card.appendChild(lg);
    host.appendChild(card);
  }
})();

