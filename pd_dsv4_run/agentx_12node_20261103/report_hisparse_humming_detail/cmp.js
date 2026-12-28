'use strict';
/* ===== 配置对比：任选两档（配置 × 档位）逐项对比（含 HiSparse 热缓冲与 Miss Rate） ===== */
(function () {
  const host = document.getElementById('bn-cmp');
  if (!host) return;
  const LAYOUTS = window.DATA.LAYOUTS, LEVELS = window.DATA.LEVELS;
  const BN_BY = {};
  (window.BN.summary || []).forEach(s => { BN_BY[s.cfg + '@' + s.level] = s; });

  const hasData = (L, i) => [L.thrWin, L.thr, L.ttft, L.itl, L.done, L.lat, L.win5]
    .some(a => Array.isArray(a) && a[i] != null);
  const availLevels = L => LEVELS.map((lv, i) => hasData(L, i) ? lv : null).filter(v => v != null);

  const aCfg = document.getElementById('cmp-a-cfg'), aLvl = document.getElementById('cmp-a-lvl');
  const bCfg = document.getElementById('cmp-b-cfg'), bLvl = document.getElementById('cmp-b-lvl');

  function fillCfg(sel) {
    LAYOUTS.forEach(L => {
      if (!availLevels(L).length) return;
      const o = document.createElement('option');
      o.value = L.key;
      o.textContent = L.name + `（${L.gpus} 卡）`;
      o.title = L.long || L.name;
      sel.appendChild(o);
    });
  }
  function fillLvl(sel, L, keep) {
    const prev = keep ? sel.value : null;
    sel.innerHTML = '';
    availLevels(L).forEach(lv => {
      const o = document.createElement('option');
      o.value = lv; o.textContent = 'p' + lv;
      sel.appendChild(o);
    });
    if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
  }
  fillCfg(aCfg); fillCfg(bCfg);

  function setSide(cfgSel, lvlSel, cfg, lv) {
    if (cfg) cfgSel.value = cfg;
    fillLvl(lvlSel, LAYOUTS.find(L => L.key === cfgSel.value), true);
    if (lv != null && [...lvlSel.options].some(o => +o.value === lv)) lvlSel.value = String(lv);
  }
  const [startA, startB] = window.DATA.CMP_START || [['B8x', 256], ['B8xh', 256]];
  setSide(aCfg, aLvl, ...startA);
  setSide(bCfg, bLvl, ...startB);

  function sideOf(cfgSel, lvlSel) {
    const L = LAYOUTS.find(L => L.key === cfgSel.value);
    const lv = +lvlSel.value, i = LEVELS.indexOf(lv);
    return { L, lv, i, g: k => (L[k] || [])[i], bn: BN_BY['cfg_' + L.key + '@' + lv] };
  }
  function sideName(s) {
    return `${s.L.name} p${s.lv}（${s.L.gpus} 卡）`;
  }
  aCfg.onchange = () => { fillLvl(aLvl, LAYOUTS.find(L => L.key === aCfg.value), true); render(); };
  bCfg.onchange = () => { fillLvl(bLvl, LAYOUTS.find(L => L.key === bCfg.value), true); render(); };
  aLvl.onchange = bLvl.onchange = render;
  document.getElementById('cmp-swap').onclick = () => {
    const c = aCfg.value, l = aLvl.value;
    setSide(aCfg, aLvl, bCfg.value, +bLvl.value);
    setSide(bCfg, bLvl, c, +l);
    render();
  };

  const tbl = document.getElementById('cmp-table');
  const nf = (v, n) => v == null ? '—'
    : v.toLocaleString('en-US', { minimumFractionDigits: n, maximumFractionDigits: n });
  const METRICS = [
    ['窗口输出 tok/s', s => s.g('thrWin'), v => nf(v, 1), 'hi'],
    ['AIPerf 输出 tok/s（全程）', s => s.g('thr'), v => nf(v, 1), 'hi'],
    ['每卡 tok/s', s => s.g('perGpu'), v => nf(v, 2), 'hi'],
    ['完成请求数', s => s.g('done'), v => nf(v, 0), 'hi'],
    ['取消', s => s.g('cancel'), v => nf(v, 0), 'lo'],
    ['客户端错误', s => s.g('errors'), v => nf(v, 0), 'lo'],
    ['TTFT 均值 s', s => s.g('ttft'), v => nf(v, 1), 'lo'],
    ['TTFT p90 s', s => s.g('ttftP90'), v => nf(v, 1), 'lo'],
    ['ITL 均值 ms', s => s.g('itl'), v => nf(v, 1), 'lo'],
    ['P 排队 s（加权均值）', s => (s.g('lat') || [])[0], v => nf(v, 2), 'lo'],
    ['P prefill s（加权均值）', s => (s.g('lat') || [])[1], v => nf(v, 2), 'lo'],
    ['D 排队 s（加权均值）', s => (s.g('lat') || [])[2], v => nf(v, 2), 'lo'],
    ['D decode s（加权均值）', s => (s.g('lat') || [])[3], v => nf(v, 2), 'lo'],
    ['D 首 token 距 P 返回 s（均值）', s => s.g('hwait'), v => nf(v, 2), 'lo'],
    ['P GPU %', s => s.g('pgpu'), v => nf(v, 0), null],
    ['D GPU %', s => s.g('dgpu'), v => nf(v, 0), null],
    ['P KV 均值 %', s => s.g('pkv'), v => nf(v, 0), null],
    ['D KV 均值 %', s => s.g('dkv'), v => nf(v, 0), null],
    ['D 每台平均在跑', s => s.g('drun'), v => nf(v, 1), 'hi'],
    ['D 抢占次数', s => s.g('dpre'), v => nf(v, 0), 'lo'],
    ['P 新计算 tok/s', s => s.g('pcomp'), v => nf(v, 0), null],
    ['P 前缀复用 %（估计）', s => s.g('reuse') == null ? null : 100 * s.g('reuse'), v => nf(v, 0), 'hi'],
    ['P→D 交接 GB（30 min）', s => s.g('xfer'), v => nf(v, 0), null],
    ['HiSparse 热缓冲 Miss Rate %', s => s.g('missRate'), v => nf(v, 2), 'lo'],
    ['每台 D 动态热缓冲显存 GiB（有效页）', s => s.g('hotBufGib'), v => nf(v, 2), null],
    ['每台 D 热缓冲共享池配额 GiB', s => s.g('hotQuotaGib'), v => nf(v, 2), null],
    ['HiSparse H2D 带宽 GB/s（D 合计）', s => s.g('h2dGbs'), v => nf(v, 2), null],
    ['HiSparse H2D 单卡 PCIe GB/s', s => s.g('h2dPerGpuGbs'), v => nf(v, 2), null],
    ['HiSparse 主机池峰值使用率 %', s => s.g('hostMax'), v => nf(v, 1), null],
    ['HiSparse Pending 页传输均值', s => s.g('pendMean'), v => nf(v, 2), 'lo'],
  ];
  const SHARES = [['P 主导 %', 'p'], ['D 主导 %', 'd'], ['P、D 同受限 %', 'both'], ['负载节奏限制 %', 'pace']];

  function deltaCell(td, a, b, cmp) {
    if (cmp == null || a == null || b == null || (cmp !== 'pp' && a === 0)) {
      td.textContent = cmp === 'pp' && a != null && b != null
        ? (b - a > 0 ? '+' : '') + nf(b - a, 1) + ' pp' : '—';
      return;
    }
    if (cmp === 'pp') {
      const d = b - a;
      td.textContent = (d > 0 ? '+' : '') + nf(d, 1) + ' pp';
      return;
    }
    const r = b / a, pct = (r - 1) * 100;
    td.textContent = (pct >= 0 ? '+' : '') + pct.toFixed(1) + '%';
    td.title = `B / A = ×${r.toFixed(3)}，B − A = ${nf(b - a, 2)}`;
    const good = cmp === 'hi' ? r >= 1 : r <= 1;
    if (Math.abs(pct) > 0.05) td.classList.add(good ? 'delta-good' : 'delta-bad');
  }

  function row(label, fa, fb, cmp, fmt, extra) {
    const tr = document.createElement('tr');
    const td0 = tr.insertCell(); td0.textContent = label;
    const ta = tr.insertCell(), tb = tr.insertCell(), td = tr.insertCell();
    const a = fa(), b = fb();
    ta.textContent = fmt(a); tb.textContent = fmt(b);
    if (cmp && a != null && b != null && a !== b) {
      const goodA = cmp === 'hi' ? a > b : a < b;
      (goodA ? ta : tb).classList.add('best');
    }
    deltaCell(td, a, b, cmp);
    if (extra) extra(tr, a, b);
    return tr;
  }

  function render() {
    const A = sideOf(aCfg, aLvl), B = sideOf(bCfg, bLvl);
    document.getElementById('cmp-note').textContent =
      A.L.key === B.L.key ? '同一配置的跨档位对比' : '';
    tbl.innerHTML = '';
    const hr = tbl.createTHead().insertRow();
    ['指标', 'A', 'B', 'B vs A'].forEach((h, i) => {
      const th = document.createElement('th'); th.textContent = h; hr.appendChild(th);
      if (i === 1 || i === 2) {
        const chip = document.createElement('span');
        chip.className = 'chip'; chip.style.background = (i === 1 ? A : B).L.color || '#888';
        th.prepend(chip);
      }
    });
    hr.cells[1].append(' ' + sideName(A));
    hr.cells[2].append(' ' + sideName(B));
    const body = tbl.createTBody();
    const grp = t => {
      const tr = body.insertRow(); tr.className = 'grp';
      const td = tr.insertCell(); td.colSpan = 4; td.textContent = t;
    };
    grp('吞吐与完成');
    for (const m of METRICS.slice(0, 6)) body.appendChild(row(m[0], () => m[1](A), () => m[1](B), m[3], m[2]));
    grp('时延');
    for (const m of METRICS.slice(6, 14)) body.appendChild(row(m[0], () => m[1](A), () => m[1](B), m[3], m[2]));
    grp('资源占用与交接');
    for (const m of METRICS.slice(14, 23)) body.appendChild(row(m[0], () => m[1](A), () => m[1](B), m[3], m[2]));
    grp('HiSparse 热缓冲与 Miss Rate');
    for (const m of METRICS.slice(23)) body.appendChild(row(m[0], () => m[1](A), () => m[1](B), m[3], m[2]));
    if (A.bn || B.bn) {
      grp('瓶颈占比（10 s 主导项）');
      SHARES.forEach(([label, k]) =>
        body.appendChild(row(label, () => A.bn && A.bn[k], () => B.bn && B.bn[k], 'pp',
          v => v == null ? '—' : Math.round(v) + '%')));
    }
    const w5a = A.g('win5'), w5b = B.g('win5');
    if ((w5a && w5a.length) || (w5b && w5b.length)) {
      const f = w => w && w.length ? w.map(v => Math.round(v)).join(' → ') : '—';
      body.appendChild(row('5 分钟窗 tok/s', () => w5a, () => w5b, null, f,
        (tr) => { tr.cells[1].classList.add('mono-cell'); tr.cells[2].classList.add('mono-cell'); }));
    }
  }
  render();
})();
