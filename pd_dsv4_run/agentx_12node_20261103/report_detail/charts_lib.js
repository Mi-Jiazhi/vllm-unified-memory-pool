'use strict';
const NS = 'http://www.w3.org/2000/svg';
function S(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function fmt(v, d) { return v == null ? '—' : Number(v).toFixed(d == null ? 1 : d); }
function legendRow(names, colors, shape) {
  const div = document.createElement('div'); div.className = 'legend';
  names.forEach((n, i) => {
    const s = document.createElement('span');
    const i2 = document.createElement('i'); i2.className = shape || 'line';
    i2.style.background = colors[i];
    s.appendChild(i2); s.appendChild(document.createTextNode(n)); div.appendChild(s);
  });
  return div;
}
function niceTicks(min, max, log) {
  if (!log) {
    const span = max - min || 1, step0 = span / 4, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= 5) || span / 4;
    const t = []; for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) t.push(v);
    return t;
  }
  const t = [], lo = Math.floor(Math.log10(min)), hi = Math.ceil(Math.log10(max));
  for (let e = lo; e <= hi; e++) for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= min * 0.999 && v <= max * 1.001) t.push(v); }
  return t.length ? t : [min, max];
}
// ---- line chart ----
function lineChart(spec) {
  const W = 560, H = 296, L = 54, R = 14, T = 12, B = 26;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const vals = spec.series.flatMap(s => s.v.filter(v => v != null));
  let min = spec.yMin != null ? spec.yMin : Math.min(...vals), max = spec.yMax != null ? spec.yMax : Math.max(...vals);
  if (!spec.log && spec.zeroBase !== false) min = Math.min(min, 0);
  if (spec.log) { min = Math.max(min, 1); max = max * 1.15; } else { max = max + (max - min) * 0.08 || max * 1.1; }
  const y = v => {
    if (spec.log) { const a = Math.log10(Math.max(v, min)), b = Math.log10(min), c = Math.log10(max); return T + (1 - (a - b) / (c - b)) * (H - T - B); }
    return T + (1 - (v - min) / (max - min)) * (H - T - B);
  };
  const x = i => L + i * (W - L - R) / (LEVELS.length - 1);
  for (const t of niceTicks(min, max, spec.log)) {
    S('line', { x1: L, x2: W - R, y1: y(t), y2: y(t), stroke: '#eceff4' }, svg);
    const lb = S('text', { x: L - 6, y: y(t) + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg);
    lb.textContent = spec.tickFmt ? spec.tickFmt(t) : (t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(2));
  }
  LEVELS.forEach((lv, i) => {
    if (i > 0) S('line', { x1: x(i), x2: x(i), y1: T, y2: H - B, stroke: '#f3f4f7' }, svg);
    const lb = S('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg);
    lb.textContent = 'p' + lv;
  });
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  S('line', { x1: L, x2: L, y1: T, y2: H - B, stroke: '#c9cfd9' }, svg);
  for (const s of spec.series) {
    const pts = s.v.map((v, i) => v == null ? null : [x(i), y(v)]);
    S('polyline', { points: pts.filter(Boolean).map(p => p.join(',')).join(' '),
      fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.dashed ? '5 4' : 'none' }, svg);
    pts.forEach((p, i) => {
      if (!p) return;
      const tip = `${s.name} · p${LEVELS[i]}：${(spec.tipFmt || (v => fmt(v, 1)))(s.v[i])}`;
      const c = S('circle', { cx: p[0], cy: p[1], r: 3.4, fill: s.color, stroke: '#fff', 'stroke-width': 1.2 }, svg);
      S('title', {}, c).textContent = tip;
    });
  }
  return svg;
}
// ---- grouped bars ----
function barChart(spec) {
  const W = 560, H = 296, L = 54, R = 10, T = 12, B = 26;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const max = spec.yMax != null ? spec.yMax : Math.max(...spec.series.flatMap(s => s.v)) * 1.1;
  const gw = (W - L - R) / LEVELS.length, bw = Math.min(24, (gw - 14) / spec.series.length);
  for (const t of niceTicks(0, max)) {
    const yy = T + (1 - t / max) * (H - T - B);
    S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eceff4' }, svg);
    const lb = S('text', { x: L - 6, y: yy + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg);
    lb.textContent = t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(1);
  }
  LEVELS.forEach((lv, li) => {
    const gx = L + li * gw;
    S('text', { x: gx + gw / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = 'p' + lv;
    spec.series.forEach((s, si) => {
      const v = s.v[li], h = v / max * (H - T - B), bx = gx + gw / 2 - (spec.series.length * bw + (spec.series.length - 1) * 2) / 2 + si * (bw + 2);
      const r = S('rect', { x: bx, y: H - B - h, width: bw, height: Math.max(h, v > 0 ? 1 : 0), fill: s.color, rx: 2 }, svg);
      S('title', {}, r).textContent = `${s.name} · p${lv}：${spec.tipFmt(v, si, li)}`;
    });
  });
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  return svg;
}
// ---- stacked bars (groups = given labels) ----
function stackChart(spec) {
  const groups = spec.groups, n = groups.length;
  const W = 560, H = 296, L = 54, R = 10, T = 12, B = 26;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const totals = spec.segs[0].v.map((_, gi) => spec.segs.reduce((a, s) => a + s.v[gi], 0));
  const max = Math.max(...totals) * 1.1;
  const gw = (W - L - R) / n;
  for (const t of niceTicks(0, max)) {
    const yy = T + (1 - t / max) * (H - T - B);
    S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eceff4' }, svg);
    S('text', { x: L - 6, y: yy + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = spec.yUnit === '%' ? t + '%' : (t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(1));
  }
  groups.forEach((g, gi) => {
    let acc = 0;
    const gx = L + gi * gw + gw * 0.18, bw = gw * 0.64;
    for (const s of spec.segs) {
      const v = s.v[gi], h = v / max * (H - T - B);
      const r = S('rect', { x: gx, y: H - B - acc - h, width: bw, height: Math.max(h, 0.5), fill: s.color, stroke: '#fff', 'stroke-width': 0.6 }, svg);
      S('title', {}, r).textContent = `${s.name} · ${g}：${spec.tipFmt(v)}`;
      acc += h;
    }
    const lb = S('text', { x: gx + bw / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': 9.5, fill: '#5b6472' }, svg);
    const parts = String(g).split(' ');
    parts.forEach((p, pi) => S('tspan', { x: gx + bw / 2, dy: pi ? 10 : 0 }, lb).textContent = p);
  });
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  return svg;
}
// ---- time series (own x labels) ----
function tsChart(spec) {
  const W = 560, H = 296, L = 54, R = 14, T = 12, B = 26, n = spec.labels.length;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const vals = spec.series.flatMap(s => s.v);
  const min = 0, max = Math.max(...vals) * 1.1;
  const y = v => T + (1 - v / max) * (H - T - B);
  const x = i => L + i * (W - L - R) / (n - 1);
  for (const t of niceTicks(0, max)) {
    S('line', { x1: L, x2: W - R, y1: y(t), y2: y(t), stroke: '#eceff4' }, svg);
    S('text', { x: L - 6, y: y(t) + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = +t.toFixed(0);
  }
  spec.labels.forEach((g, i) => S('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = g);
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  S('line', { x1: L, x2: L, y1: T, y2: H - B, stroke: '#c9cfd9' }, svg);
  for (const s of spec.series) {
    S('polyline', { points: s.v.map((v, i) => `${x(i)},${y(v)}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2 }, svg);
    s.v.forEach((v, i) => {
      const c = S('circle', { cx: x(i), cy: y(v), r: 3.4, fill: s.color, stroke: '#fff', 'stroke-width': 1.2 }, svg);
      S('title', {}, c).textContent = `${s.name} · ${spec.labels[i]} 分钟：${v} tok/s`;
    });
  }
  return svg;
}
// ---- assemble ----
function card(title, unit, node, legend) {
  const d = document.createElement('div'); d.className = 'card';
  const h = document.createElement('h3'); h.textContent = title; d.appendChild(h);
  const u = document.createElement('div'); u.className = 'unit'; u.textContent = unit; d.appendChild(u);
  if (legend) d.appendChild(legend);
  d.appendChild(node);
  return d;
}
function mkTable(head, rows) {
  const t = document.createElement('table');
  const tr = t.createTHead().insertRow();
  head.forEach(h => { const th = document.createElement('th'); th.textContent = h; tr.appendChild(th); });
  const tb = t.createTBody();
  rows.forEach(r => {
    const row = tb.insertRow();
    r.forEach(c => { const td = row.insertCell(); if (c && c.__html) td.innerHTML = c.__html; else td.textContent = c; });
  });
  return t;
}
