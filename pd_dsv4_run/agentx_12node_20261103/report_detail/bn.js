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
  function niceMax(v) {
    if (v <= 0) return 1;
    const mag = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 2, 2.5, 4, 5, 10]) if (v <= m * mag) return m * mag;
    return 10 * mag;
  }
  function bandAt(c, m) {
    for (const b of c.bands) if (m >= b[0] && m < b[1]) return b[2];
    return c.bands.length ? c.bands[c.bands.length - 1][2] : 3;
  }

  const state = { ci: 0, d0: 0, d1: 30, hidden: new Set(), dragging: false, moved: false };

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
    if (!keepView) { state.d0 = 0; state.d1 = 30; }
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
    p_run: 'P 运行', p_wait: 'P 排队', p_gpu: 'P GPU %',
    d_run: 'D 运行', d_cap: 'D capacity（未被 D 接纳）', d_def: 'D deferred（已接纳、正在拉 KV）',
    d_kv_avg: 'D KV 均值', d_kv_max: 'D KV 最大', p_kv: 'P KV',
    wait_d: 'P 已完成 prefill、在等 D 显存（下界）',
    p_stall_d: 'P 因 D 反压停摆（台）', p_store_idle: 'P 等 store 加载空转（台）',
    d_gen: 'D 生成 tok/s', d_xfer_gb: 'D 拉取 NIXL GB / 10 s',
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
  const PANELS = [
    { key: 'band', h: 30, title: '瓶颈判定' },
    { key: 'p_cnt', h: 84, title: 'P 运行 / 排队（条）', series: ['p_run', 'p_wait'] },
    { key: 'p_gpu', h: 64, title: 'P GPU 利用率', series: ['p_gpu'], pct: true },
    { key: 'd_cnt', h: 96, title: 'D 运行 / capacity / deferred（条）', series: ['d_run', 'd_cap', 'd_def'] },
    { key: 'kv', h: 84, title: 'KV 占用 %', series: ['d_kv_max', 'd_kv_avg', 'p_kv'], pct: true },
    { key: 'wait', h: 80, title: 'P 已完成 prefill、在等 D 显存的请求数（下界，条）', series: ['wait_d'] },
    { key: 'idle', h: 70, title: 'P 空转台数：因 D 反压停摆 / 等 store 加载', series: ['p_stall_d', 'p_store_idle'] },
    { key: 'dgen', h: 80, title: 'D 生成 tok/s（引擎日志，各 D 之和）', series: ['d_gen'] },
    { key: 'dxfer', h: 70, title: 'D 从 P 拉取的 KV（NIXL，GB / 10 s）', series: ['d_xfer_gb'] },
  ];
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
      S('text', { x: L + 4, y: p.y0 + 11, 'font-size': 10, fill: '#7a828e' }, svg).textContent = p.title;
      if (p.key === 'band') continue;
      const sers = p.series.map(k => byKey[k]).filter(Boolean).filter(s => !state.hidden.has(s.key));
      if (!sers.length) continue;
      let ymax;
      if (p.pct) ymax = 100;
      else {
        let mx = 0;
        sers.forEach(s => s.v.forEach(v => { if (v > mx) mx = v; }));
        ymax = niceMax(mx * 1.05);
      }
      p._ymax = ymax;
      const ny = 3;
      for (let i = 0; i <= ny; i++) {
        const v = ymax * i / ny, yy = yOf(p, i / ny);
        S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eef1f5' }, svg);
        const lb = S('text', { x: L - 4, y: yy + 3, 'text-anchor': 'end', 'font-size': 9, fill: '#8a919d' }, svg);
        lb.textContent = p.pct ? Math.round(v) + '%' : +v.toFixed(v < 10 ? 1 : 0);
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
        const ymax = p._ymax;
        const pts = [];
        for (let i = 0; i < s.v.length; i++) {
          const m = c.t0 + i * STEP;
          if (m < state.d0 - STEP || m > state.d1 + STEP) continue;
          const v = s.v[i];
          pts.push(`${xOf(m).toFixed(2)},${(yOf(p, p.pct ? v / 100 : Math.max(0, v) / ymax)).toFixed(2)}`);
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
    ov.addEventListener('dblclick', () => { state.d0 = 0; state.d1 = 30; render(); });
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
    const name = (CFG_NAMES[r.cfg] || r.cfg) + '（' + 32 + ' 卡）';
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
// ===== 核心指标：P 已完成 prefill、在等 D 显存的请求数（下界，窗口均值 / 峰值）=====
(function () {
  const BND = window.BN;
  const host = document.getElementById('bn-wait-svg');
  if (!host) return;
  const CFG_COLORS = window.BN_META.colors;
  const CFG_ORDER = window.BN_META.order;
  const CFG_NAMES = window.BN_META.names;
  const levels = [...new Set(BND.cases.map(c => c.level))].sort((a, b) => a - b);
  const agg = {};  // cfg -> {level -> {mean, max}}
  for (const c of BND.cases) {
    const s = c.series.find(x => x.key === 'wait_d');
    if (!s) continue;
    const v = s.v.map(x => Math.max(0, x));
    (agg[c.cfg] = agg[c.cfg] || {})[c.level] = {
      mean: v.reduce((a, b) => a + b, 0) / v.length,
      max: Math.max(...v),
    };
  }
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const W = 920, H = 300, L = 52, R = 12, T = 12, B = 26;
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}` });
  svg.style.display = 'block'; svg.style.width = '100%';
  host.appendChild(svg);
  const vals = [];
  for (const cfg of CFG_ORDER) for (const lv of levels) { const a = agg[cfg] && agg[cfg][lv]; if (a) vals.push(a.mean, a.max); }
  const rawMax = Math.max(1, Math.max(...vals) * 1.1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawMax)));
  const ymax = [1, 2, 2.5, 4, 5, 10].map(m => m * mag).find(m => rawMax <= m) || rawMax;
  const x = i => L + i * (W - L - R) / (levels.length - 1);
  const y = v => T + (1 - v / ymax) * (H - T - B);
  for (let i = 0; i <= 4; i++) {
    const v = ymax * i / 4, yy = y(v);
    el('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eceff4' }, svg);
    el('text', { x: L - 5, y: yy + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent =
      v >= 100 ? Math.round(v) : +v.toFixed(1);
  }
  levels.forEach((lv, i) => {
    el('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = 'p' + lv;
  });
  el('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  for (const cfg of CFG_ORDER) {
    const color = CFG_COLORS[cfg];
    for (const [key, dash] of [['mean', ''], ['max', '5 4']]) {
      const pts = [];
      levels.forEach((lv, i) => {
        const a = agg[cfg] && agg[cfg][lv];
        if (a) pts.push(`${x(i).toFixed(1)},${y(a[key]).toFixed(1)}`);
      });
      if (pts.length < 2) continue;
      const pl = el('polyline', { points: pts.join(' '), fill: 'none', stroke: color, 'stroke-width': 2 }, svg);
      if (dash) pl.setAttribute('stroke-dasharray', dash);
      levels.forEach((lv, i) => {
        const a = agg[cfg] && agg[cfg][lv];
        if (!a) return;
        const c = el('circle', { cx: x(i).toFixed(1), cy: y(a[key]).toFixed(1), r: 3, fill: color, stroke: '#fff', 'stroke-width': 1 }, svg);
        el('title', {}, c).textContent =
          `${CFG_NAMES[cfg]} p${lv}：P 已完成 prefill、在等 D 显存（下界），窗口均值 ${a.mean.toFixed(1)} 条 / 峰值 ${a.max.toFixed(0)} 条`;
      });
    }
  }
  const lg = document.createElement('div'); lg.className = 'legend';
  for (const cfg of CFG_ORDER) {
    const sp = document.createElement('span');
    const i = document.createElement('i'); i.className = 'line'; i.style.background = CFG_COLORS[cfg];
    sp.appendChild(i); sp.appendChild(document.createTextNode(CFG_NAMES[cfg]));
    lg.appendChild(sp);
  }
  const note = document.createElement('span');
  note.appendChild(document.createTextNode('实线 = 窗口均值，虚线 = 窗口峰值'));
  lg.appendChild(note);
  host.appendChild(lg);
})();

// ===== P 空转占比（窗口内 P-秒）：因 D 反压停摆 / 等 store 加载 =====
(function () {
  const BND = window.BN;
  const CFG_COLORS = window.BN_META.colors;
  const CFG_ORDER = window.BN_META.order;
  const CFG_NAMES = window.BN_META.names;
  const NUM_P = window.BN_META.numP;
  const levels = [...new Set(BND.cases.map(c => c.level))].sort((a, b) => a - b);
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  function shareChart(hostId, key, what) {
    const host = document.getElementById(hostId);
    if (!host) return;
    const share = {};  // cfg -> level -> % of P-seconds
    for (const c of BND.cases) {
      const s = c.series.find(x => x.key === key);
      if (!s) continue;
      const mean = s.v.reduce((a, b) => a + Math.max(0, b), 0) / s.v.length;
      (share[c.cfg] = share[c.cfg] || {})[c.level] = mean / (NUM_P[c.cfg] || 1) * 100;
    }
    const W = 560, H = 280, L = 46, R = 12, T = 12, B = 26;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}` });
    svg.style.display = 'block'; svg.style.width = '100%';
    host.appendChild(svg);
    const vals = CFG_ORDER.flatMap(cfg => levels.map(lv => (share[cfg] || {})[lv] || 0));
    const rawMax = Math.max(1, Math.max(...vals) * 1.15);
    const mag = Math.pow(10, Math.floor(Math.log10(rawMax)));
    const ymax = [1, 2, 2.5, 4, 5, 10].map(m => m * mag).find(m => rawMax <= m) || rawMax;
    const x = i => L + i * (W - L - R) / (levels.length - 1);
    const y = v => T + (1 - v / ymax) * (H - T - B);
    for (let i = 0; i <= 4; i++) {
      const v = ymax * i / 4, yy = y(v);
      el('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eceff4' }, svg);
      el('text', { x: L - 5, y: yy + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = +v.toFixed(1) + '%';
    }
    levels.forEach((lv, i) => {
      el('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = 'p' + lv;
    });
    el('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
    for (const cfg of CFG_ORDER) {
      const pts = levels.map((lv, i) => [x(i), y((share[cfg] || {})[lv] || 0), (share[cfg] || {})[lv] || 0, lv]);
      el('polyline', { points: pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '), fill: 'none', stroke: CFG_COLORS[cfg], 'stroke-width': 2 }, svg);
      for (const [px, py, v, lv] of pts) {
        const c = el('circle', { cx: px.toFixed(1), cy: py.toFixed(1), r: 3, fill: CFG_COLORS[cfg], stroke: '#fff', 'stroke-width': 1 }, svg);
        const secs = v / 100 * 1800 * (NUM_P[cfg] || 1);
        el('title', {}, c).textContent = `${CFG_NAMES[cfg]} p${lv}：${what} ${v.toFixed(1)}% 的 P-秒（约 ${Math.round(secs)} P-秒）`;
      }
    }
    const lg = document.createElement('div'); lg.className = 'legend';
    for (const cfg of CFG_ORDER) {
      const sp = document.createElement('span');
      const i = document.createElement('i'); i.className = 'line'; i.style.background = CFG_COLORS[cfg];
      sp.appendChild(i); sp.appendChild(document.createTextNode(CFG_NAMES[cfg]));
      lg.appendChild(sp);
    }
    host.appendChild(lg);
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

