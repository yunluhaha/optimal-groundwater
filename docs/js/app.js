/*
 * Optimal groundwater depth calculator: static page (port of cal_H_app.py).
 * Model: js/model.js (port of ogd_model.py). Texts: js/i18n.js (generated from cal_H_app.py).
 *
 * Joint sampling ("Parameter effects" tab): the page shows the Python results stored in
 * data/precomputed.json when the selected preset is a district whose parameters are all
 * unmodified (|p - preset| <= 1e-9, the app's own "modified" test), the range mode is
 * "paper" and the sample size equals the paper's n (200,000 Hetao, 100,000 others). Any
 * other setting is computed live in a Web Worker (js/mc_worker.js); if workers are not
 * available it runs on the main thread after the "computing" state has been painted.
 */
(function () {
  'use strict';
  const OGD = window.OGD, T = window.OGD_I18N;
  if (!OGD || !T) return;

  // ------------------------------------------------------------------ palette (as cal_H_app.py)
  const INK = '#1f2937', MUTED = '#6b7280', GRID = '#eceff3', BAND = 'rgba(43,108,176,0.10)';
  const WATER = '#2b6cb0', SALT = '#a0522d', YIELD = '#1f2937', ACCENT = '#2b6cb0';
  const FONT = 'Inter, -apple-system, Segoe UI, Microsoft YaHei, PingFang SC, sans-serif';
  const PLOT_CONFIG = { displayModeBar: false, responsive: true };

  const LOSSES = [0.01, 0.02, 0.05, 0.1];
  const REL_OPTS = [0.05, 0.10, 0.15, 0.20, 0.30];
  const N_OPTS = [20000, 100000, 200000];
  const DIST_KEYS = Object.keys(OGD.DISTRICTS);
  const PSPEC = {};
  T.PARAMS.forEach(function (p) { PSPEC[p[0]] = p; });
  const LANG_KEY = 'ogd_lang';

  // ------------------------------------------------------------------ state
  const S = {
    lang: loadLang(),
    preset: 'hetao',
    P: OGD.districtParams('hetao'),
    tab: 0,
    sensKey: 'Sg',
    mcMode: 'paper',
    relIdx: 1,              // ±10 %
    nByPreset: {},          // sample size chosen per preset (cal_H_app.py: key=f"mc_n_{preset}")
    groupOpen: {}
  };
  T.GROUPS.forEach(function (g) { S.groupOpen[g[0]] = !!g[2]; });

  function loadLang() {
    try {
      const v = window.localStorage.getItem(LANG_KEY);
      if (v === 'cn' || v === 'en') return v;
    } catch (e) { /* storage blocked */ }
    return 'cn';
  }
  function saveLang(v) {
    try { window.localStorage.setItem(LANG_KEY, v); } catch (e) { /* storage blocked */ }
  }

  // ------------------------------------------------------------------ text helpers
  const li = function () { return S.lang === 'cn' ? 0 : 1; };
  const L = function (key) { return T.TXT[key][li()]; };
  const pick = function (pair) { return pair[li()]; };
  const A = function (key) { return T.ADDED[key][li()]; };
  const $ = function (id) { return document.getElementById(id); };
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  // Python f"{x:.{d}f}": 'nan'/'inf', exact binary ties rounded half to even (JS toFixed rounds them up)
  function pyFixed(x, d) {
    if (x !== x) return 'nan';
    if (!isFinite(x)) return x > 0 ? 'inf' : '-inf';
    const a = Math.abs(x);
    if (a < 1e21) {
      const ex = a.toFixed(Math.min(100, d + 60));
      const dot = ex.indexOf('.');
      const tail = ex.slice(dot + 1 + d);
      if (/^50*$/.test(tail)) {
        const head = d > 0 ? ex.slice(0, dot + 1 + d) : ex.slice(0, dot);
        if (+head[head.length - 1] % 2 === 0) return (x < 0 ? '-' : '') + head;
      }
    }
    return x.toFixed(d);
  }
  function pyRound(x, d) { return Number(pyFixed(x, d)); }
  const f2 = function (x) { return pyFixed(x, 2); };
  function fmtD(x) { return isFinite(x) ? f2(x) : '∞'; }
  function fmtRange(a, b) { return (isFinite(a) && isFinite(b)) ? f2(a) + '–' + f2(b) : '—'; }
  // values shown on the page: '—' where the model gives nan (or inf, unless inf is meaningful)
  function fmtV(x, d) { return isFinite(x) ? pyFixed(x, d === undefined ? 2 : d) : '—'; }
  function fmtInf(x, d) { return x !== x ? '—' : (isFinite(x) ? pyFixed(x, d) : (x > 0 ? '∞' : '−∞')); }
  function pymax(a, b) { return b > a ? b : a; }     // Python builtin max(a, b)
  function pymin(a, b) { return b < a ? b : a; }     // Python builtin min(a, b)

  // numpy.linspace(start, stop, num)
  function linspace(a, b, num) {
    const out = new Float64Array(num), step = (b - a) / (num - 1);
    for (let i = 0; i < num; i++) out[i] = i * step + a;
    out[num - 1] = b;
    return out;
  }
  function nanmax(arr) {           // numpy.nanmax (NaN only if all NaN)
    let m = -Infinity, any = false;
    for (let i = 0; i < arr.length; i++) { const v = arr[i]; if (v === v) { any = true; if (v > m) m = v; } }
    return any ? m : NaN;
  }
  function toPlot(arr) {           // non-finite -> null (gap in Plotly)
    const out = new Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = isFinite(arr[i]) ? arr[i] : null;
    return out;
  }
  function decimals(fmt) { const m = /\.(\d+)f/.exec(fmt); return m ? +m[1] : 2; }
  function paperN(k) { return OGD.PAPER_N[k] || OGD.PAPER_N_OTHER; }
  function nFor(k) { return S.nByPreset[k] !== undefined ? S.nByPreset[k] : paperN(k); }
  function isDistrict(k) { return Object.prototype.hasOwnProperty.call(OGD.DISTRICTS, k); }
  function plainP() {
    const o = {};
    OGD.PARAM_KEYS.forEach(function (k) { o[k] = S.P[k]; });
    return o;
  }
  function changedKeys() {
    if (!isDistrict(S.preset)) return [];
    const ref = OGD.districtParams(S.preset);
    return OGD.PARAM_KEYS.filter(function (k) { return Math.abs(S.P[k] - ref[k]) > 1e-9; });
  }
  function kpi(k, v, s) {
    return '<div class="kpi"><div class="k">' + k + '</div><div class="v">' + v + '</div><div class="s">' +
      (s || '') + '</div></div>';
  }

  // ------------------------------------------------------------------ Plotly helpers
  function plotlyReady() { return !!window.Plotly; }
  function axis(title) {
    return { title: { text: title }, gridcolor: GRID, zeroline: false, showline: true, linecolor: '#c7ccd3',
      ticks: 'outside', tickcolor: '#c7ccd3', automargin: true };
  }
  function baseLayout(xlab, ylab, height) {
    return {
      height: height || 360, margin: { l: 8, r: 8, t: 8, b: 8 },
      font: { family: FONT, size: 12, color: INK },
      legend: { orientation: 'h', yanchor: 'bottom', y: 1.01, xanchor: 'left', x: 0, font: { size: 11 } },
      hovermode: 'x unified', plot_bgcolor: '#ffffff', paper_bgcolor: 'rgba(0,0,0,0)',
      hoverlabel: { font: { family: FONT } },
      xaxis: axis(xlab), yaxis: axis(ylab), shapes: [], annotations: []
    };
  }
  function vrect(layout, x0, x1, layer) {
    layout.shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: x0, x1: x1, y0: 0, y1: 1,
      fillcolor: BAND, line: { width: 0 }, layer: layer || 'above' });
  }
  function vline(layout, x, color, dash, text, width) {
    if (!isFinite(x)) return;
    layout.shapes.push({ type: 'line', xref: 'x', yref: 'paper', x0: x, x1: x, y0: 0, y1: 1,
      line: { color: color, width: width || 1.2, dash: dash } });
    if (text) {
      layout.annotations.push({ x: x, y: 1, xref: 'x', yref: 'paper', text: text, showarrow: false,
        textangle: -90, xanchor: 'right', yanchor: 'top', font: { size: 10, color: color } });
    }
  }
  function plot(id, data, layout, extra) {
    if (!plotlyReady()) return;
    const el = $(id);
    el.style.minHeight = '';
    window.Plotly.react(el, data, layout, Object.assign({}, PLOT_CONFIG, extra || {}));
  }
  function resizePlots(panel) {
    if (!plotlyReady()) return;
    panel.querySelectorAll('.js-plotly-plot').forEach(function (el) {
      try { window.Plotly.Plots.resize(el); } catch (e) { /* not drawn yet */ }
    });
  }

  // ------------------------------------------------------------------ sidebar
  function buildSidebar() {
    $('t-preset').textContent = L('preset');
    const sel = $('preset');
    sel.innerHTML = '';
    DIST_KEYS.concat(['custom']).forEach(function (k) {
      const o = document.createElement('option');
      o.value = k;
      o.textContent = isDistrict(k) ? pick(T.DIST_NAME[k]) : L('custom');
      sel.appendChild(o);
    });
    sel.value = S.preset;
    $('reset').textContent = L('reset');
    $('side-toggle-txt').textContent = A('params_toggle');

    let html = '';
    T.GROUPS.forEach(function (g) {
      const gkey = g[0];
      html += '<details class="grp" data-g="' + gkey + '"' + (S.groupOpen[gkey] ? ' open' : '') + '>' +
        '<summary>' + esc(pick(g[1])) + '</summary><div class="grp-body">';
      T.PARAMS.forEach(function (p) {
        if (p[1] !== gkey) return;
        const k = p[0], unit = p[3], help = pick(p[8]);
        const label = pick(p[2]) + (unit === '–' ? '' : '  (' + unit + ')');
        const tipId = 'tip_' + k;
        html += '<div class="pfield"><div class="plabel"><label for="p_' + k + '">' + esc(label) + '</label>' +
          (help ? '<button type="button" class="help" aria-label="' + esc(A('help')) + '" aria-describedby="' +
            tipId + '">?</button><span class="tip" role="tooltip" id="' + tipId + '">' + esc(help) + '</span>' : '') +
          '</div><div class="num" id="num_' + k + '">' +
          '<input type="text" inputmode="decimal" autocomplete="off" spellcheck="false" role="spinbutton" id="p_' + k +
          '" data-k="' + k + '" aria-valuemin="' + p[4] + '" aria-valuemax="' + p[5] + '"' +
          (help ? ' aria-describedby="' + tipId + '"' : '') + '>' +
          '<button type="button" class="step" data-k="' + k + '" data-dir="-1" aria-label="' +
          esc(A('dec') + ' ' + pick(p[2])) + '">−</button>' +
          '<button type="button" class="step" data-k="' + k + '" data-dir="1" aria-label="' +
          esc(A('inc') + ' ' + pick(p[2])) + '">+</button></div></div>';
      });
      if (gkey === 'eco') html += '<p class="cap dc-cap" id="dc-cap"></p>';
      html += '</div></details>';
    });
    $('groups').innerHTML = html;
    syncInputs(null);
    updateSidebarStatus();
  }

  function fmtParam(k, v) { return pyFixed(v, decimals(PSPEC[k][7])); }

  function syncInputs(except) {
    OGD.PARAM_KEYS.forEach(function (k) {
      const el = $('p_' + k);
      if (!el) return;
      el.setAttribute('aria-valuenow', S.P[k]);
      $('num_' + k).classList.remove('bad');
      if (el !== except) el.value = fmtParam(k, S.P[k]);
    });
  }

  function updateSidebarStatus() {
    $('preset').value = S.preset;
    const ch = changedKeys();
    $('modified').hidden = ch.length === 0;
    $('modified-txt').textContent = L('modified') + ': ' + ch.length;
    const dcCap = $('dc-cap');
    if (dcCap) dcCap.innerHTML = 'dc = hv + Dp = <b>' + f2(S.P.hv + S.P.Dp) + ' m</b>';
  }

  // parse a typed number; null if not a number. A comma is only accepted as a thousands
  // separator ('3,830' -> 3830); any other comma (e.g. a decimal comma '1,5') gives null,
  // so the previous value comes back instead of a misread number being clamped.
  function parseNum(s) {
    s = String(s).trim()
      .replace(/[０-９]/g, function (c) { return String.fromCharCode(c.charCodeAt(0) - 0xFEE0); })
      .replace(/[．。]/g, '.').replace(/[－−]/g, '-').replace(/＋/g, '+');
    if (/[,，]/.test(s)) {
      if (!/^[-+]?[1-9]\d{0,2}([,，]\d{3})+(\.\d*)?$/.test(s)) return null;
      s = s.replace(/[,，]/g, '');
    }
    if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(s)) return null;
    const v = Number(s);
    return isFinite(v) ? v : null;
  }
  function clampRound(k, v) {
    const p = PSPEC[k];
    v = Math.min(Math.max(v, p[4]), p[5]);
    return pyRound(v, decimals(p[7]));
  }

  function setParam(k, v, editingEl) {
    if (S.P[k] === v) { syncInputs(editingEl); return; }
    S.P[k] = v;
    syncInputs(editingEl);
    updateSidebarStatus();
    scheduleRender(true);
  }

  const typeTimers = {};
  function onParamInput(el) {
    const k = el.dataset.k, v = parseNum(el.value), p = PSPEC[k];
    const ok = v !== null && v >= p[4] && v <= p[5];
    $('num_' + k).classList.toggle('bad', !ok);
    clearTimeout(typeTimers[k]);
    if (ok) typeTimers[k] = setTimeout(function () { setParam(k, pyRound(v, decimals(p[7])), el); }, 300);
  }
  function onParamCommit(el) {
    const k = el.dataset.k;
    clearTimeout(typeTimers[k]);
    const v = parseNum(el.value);
    if (v === null) { el.value = fmtParam(k, S.P[k]); $('num_' + k).classList.remove('bad'); return; }
    setParam(k, clampRound(k, v), null);
  }
  function stepParam(k, dir) {
    const p = PSPEC[k];
    clearTimeout(typeTimers[k]);
    setParam(k, clampRound(k, S.P[k] + dir * p[6]), null);
  }

  function loadPreset(key) { S.P = OGD.districtParams(key); }

  function onPresetSelect() {
    S.preset = $('preset').value;
    if (S.preset !== 'custom') loadPreset(S.preset);
    syncInputs(null);
    updateSidebarStatus();
    scheduleRender(false);
  }

  function pickDistrict(key) {
    S.preset = key;
    loadPreset(key);
    syncInputs(null);
    updateSidebarStatus();
    toast(L('loaded') + ': ' + pick(T.DIST_NAME[key]));
    scheduleRender(false);
  }

  function bindSidebar() {
    $('preset').addEventListener('change', onPresetSelect);
    $('reset').addEventListener('click', function () {
      if (isDistrict(S.preset)) { loadPreset(S.preset); syncInputs(null); updateSidebarStatus(); scheduleRender(false); }
    });
    const groups = $('groups');
    groups.addEventListener('input', function (e) { if (e.target.matches('input[data-k]')) onParamInput(e.target); });
    groups.addEventListener('change', function (e) { if (e.target.matches('input[data-k]')) onParamCommit(e.target); });
    groups.addEventListener('focusout', function (e) { if (e.target.matches('input[data-k]')) onParamCommit(e.target); });
    groups.addEventListener('keydown', function (e) {
      const el = e.target;
      if (!el.matches('input[data-k]')) return;
      if (e.key === 'Enter') { e.preventDefault(); onParamCommit(el); }
      else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        e.preventDefault();
        stepParam(el.dataset.k, e.key === 'ArrowUp' ? 1 : -1);
      }
    });
    groups.addEventListener('click', function (e) {
      const b = e.target.closest('button.step');
      if (b) stepParam(b.dataset.k, +b.dataset.dir);
    });
    groups.addEventListener('toggle', function (e) {
      const d = e.target;
      if (d.matches && d.matches('details.grp')) S.groupOpen[d.dataset.g] = d.open;
    }, true);
    $('side-toggle').addEventListener('click', function () {
      const sb = $('sidebar'), open = !sb.classList.contains('open');
      sb.classList.toggle('open', open);
      this.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }

  // ------------------------------------------------------------------ tabs
  const TAB_IDS = [0, 1, 2, 3];
  const dirty = [true, true, true, true];
  const RENDER = [renderResult, renderSens, renderDistricts, renderMethod];

  function selectTab(i, focus) {
    S.tab = i;
    TAB_IDS.forEach(function (j) {
      const t = $('tab-' + j), on = j === i;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      $('panel-' + j).hidden = !on;
    });
    if (focus) $('tab-' + i).focus();
    if (dirty[i]) renderTab(i);
    else {
      resizePlots($('panel-' + i));
      // panel left waiting (busy) with no run queued: ask again
      if (i === 1 && $('mc-panel').getAttribute('aria-busy') === 'true' && !pending && mcTimer === null) requestMC();
    }
  }
  function bindTabs() {
    TAB_IDS.forEach(function (j) { $('tab-' + j).addEventListener('click', function () { selectTab(j, false); }); });
    $('tabs').addEventListener('keydown', function (e) {
      let i = S.tab;
      if (e.key === 'ArrowRight') i = (i + 1) % 4;
      else if (e.key === 'ArrowLeft') i = (i + 3) % 4;
      else if (e.key === 'Home') i = 0;
      else if (e.key === 'End') i = 3;
      else return;
      e.preventDefault();
      selectTab(i, true);
    });
  }
  function renderTab(i) {
    dirty[i] = false;
    RENDER[i]();
  }

  let C = null;          // current computation (tab 1)
  let rafPending = false;
  // paramsOnly: only model parameters changed (the method tab does not depend on them)
  function scheduleRender(paramsOnly) {
    C = null;
    dirty[0] = dirty[1] = dirty[2] = true;
    if (!paramsOnly) dirty[3] = true;
    if (rafPending) return;
    rafPending = true;
    setTimeout(function () {         // coalesce bursts of changes into one render
      rafPending = false;
      renderTab(S.tab);
    }, 0);
  }

  function compute() {
    if (C) return C;
    const P = plainP();
    const R = OGD.solve(P);
    const B = OGD.bands(P, null, null, 0.001);
    C = { P: P, R: R, BANDS: B.bands, YMAX: B.ymax };
    return C;
  }

  // ------------------------------------------------------------------ tab 1: result
  function renderResult() {
    const c = compute(), P = c.P, R = c.R, BANDS = c.BANDS;
    const dopt = R.Dopt, dhi = R.Dhi, reg = R.reg, dc = R.dc;
    // no percolation (L = 0): the salt balance is undefined (cal_H_app.py stops with an error here)
    const warns = [];
    if (!(R.L > 0)) warns.push(A('no_perc'));
    if (!(c.YMAX > 0)) warns.push(L('noyield'));
    const nw = $('noyield');
    nw.hidden = warns.length === 0;
    nw.textContent = warns.join(' ');

    const name = pick(T.REGIME[reg][0]);
    let note = pick(T.REGIME[reg][1]);
    if (reg === OGD.PLATEAU) {
      const hiName = dhi >= dc - 1e-9 ? T.INLINE.plateau_hi_dc : T.INLINE.plateau_hi_kw;
      note += pick(T.INLINE.plateau_note).replace('{lo}', f2(dopt)).replace('{hi}', f2(dhi)).replace('{hi_name}', hiName);
    }
    const tagCls = reg === OGD.ECO ? 'tag warn' : 'tag';
    $('hero').innerHTML = '<div class="hero"><div class="k">' + L('dopt') + '</div><div class="v">' + f2(dopt) +
      ' <small>m</small></div><span class="' + tagCls + '">' + name + '</span><div class="note">' + note + '</div></div>';

    const b = function (x) { return BANDS[String(x)]; };
    const b5 = b(0.05);
    $('kpis').innerHTML =
      kpi(L('band5'), fmtRange(b5[0], b5[1]) + ' m',
        '1%: ' + fmtRange(b(0.01)[0], b(0.01)[1]) + ' m · 10%: ' + fmtRange(b(0.1)[0], b(0.1)[1]) + ' m') +
      kpi(L('ymax'), fmtV(R.Y), 'Y/Ym · Ky = ' + f2(P.Ky)) +
      kpi(L('kskw'), fmtV(R.Ks) + ' / ' + fmtV(R.Kw), 'GDE_S = ' + fmtV(R.GDE_S) + ' · GDE_W = ' + fmtV(R.GDE_W)) +
      kpi(L('tsalt'), fmtInf(R.t_salt, 1) + ' ' + L('years'), 'θ·Z / (f·Λ), Z = 1 m');

    $('crit').innerHTML =
      kpi('D* · Eq. (13)', fmtD(R.Dstar) + ' m', 'GDE_W = GDE_S') +
      kpi('D_EC′ · Eq. (15a)', fmtD(R.Dec) + ' m', pick(T.INLINE.ks1)) +
      kpi('D_Kw · Eq. (15a)', fmtD(R.Dkw) + ' m', pick(T.INLINE.kw1)) +
      kpi('dc · ' + L('eco'), f2(dc) + ' m', 'hv + Dp');

    // loss-band table and aggregated coefficients
    let rows = '';
    LOSSES.forEach(function (x) {
      const r = b(x);
      rows += '<tr><td>' + Math.trunc(x * 100) + '%</td><td>' + fmtRange(r[0], r[1]) + '</td><td>' +
        (isFinite(r[0]) && isFinite(r[1]) ? f2(r[1] - r[0]) : '—') + '</td></tr>';
    });
    $('bands').innerHTML = '<table class="plain"><tr><th>' + L('loss') + '</th><th>' + L('range') + '</th><th>' +
      L('width') + '</th></tr>' + rows + '</table>';
    $('agg').innerHTML = '<table class="plain"><tr><th>M (1/m)</th><th>N</th><th>Φ (1/m)</th><th>Ψ</th><th>Λ (m)</th></tr>' +
      '<tr><td>' + fmtInf(R.M, 3) + '</td><td>' + fmtInf(R.N, 3) + '</td><td>' + fmtInf(R.Phi, 3) + '</td><td>' +
      fmtInf(R.Psi, 3) + '</td><td>' + fmtInf(R.Lam, 3) + '</td></tr></table>';

    // curves
    const xmax = pymin(pymax(pymax(dc + 0.3, dopt + 1.5), 3.0), 6.0);
    const D = linspace(0.0, xmax, 1201);
    const St = OGD.state(P, D);
    const Dx = Array.from(D);
    const yb = b5;

    let lay = baseLayout(L('depth'), L('coef'));
    if (isFinite(yb[0])) vrect(lay, yb[0], yb[1], 'below');
    vline(lay, dopt, ACCENT, 'solid', 'D_opt');
    if (dc < xmax) vline(lay, dc, MUTED, 'dot', 'dc');
    lay.yaxis.range = [0, 1.05];
    lay.xaxis.range = [0, xmax];
    plot('plot1', [
      { type: 'scatter', mode: 'lines', x: Dx, y: toPlot(St.Y), name: 'Y/Ym', line: { color: YIELD, width: 2.6 }, hovertemplate: '%{y:.3f}' },
      { type: 'scatter', mode: 'lines', x: Dx, y: toPlot(St.Ks), name: 'Ks', line: { color: SALT, width: 1.6 }, hovertemplate: '%{y:.3f}' },
      { type: 'scatter', mode: 'lines', x: Dx, y: toPlot(St.Kw), name: 'Kw', line: { color: WATER, width: 1.6, dash: 'dash' }, hovertemplate: '%{y:.3f}' }
    ], lay);

    lay = baseLayout(L('depth'), L('elas'));
    if (isFinite(yb[0])) vrect(lay, yb[0], yb[1], 'below');
    vline(lay, dopt, ACCENT, 'solid', 'D_opt');
    const thr = pymax(dopt - 0.6, 0.3), gs = [];
    for (let i = 0; i < D.length; i++) if (D[i] > thr) gs.push(St.GDE_S[i]);
    const ymaxE = nanmax([nanmax(St.GDE_W), nanmax(gs), 0.5]);
    lay.yaxis.range = [0, pymin(ymaxE * 1.1, 3.0)];
    lay.xaxis.range = [0, xmax];
    plot('plot2', [
      { type: 'scatter', mode: 'lines', x: Dx, y: toPlot(St.GDE_S), name: 'GDE_S', line: { color: SALT, width: 1.8 }, hovertemplate: '%{y:.3f}' },
      { type: 'scatter', mode: 'lines', x: Dx, y: toPlot(St.GDE_W), name: 'GDE_W', line: { color: WATER, width: 1.8, dash: 'dash' }, hovertemplate: '%{y:.3f}' }
    ], lay);
  }

  function downloadJSON() {
    const c = compute(), R = c.R;
    const results = {};
    ['Dopt', 'Dhi', 'Dstar', 'Dec', 'Dkw', 'dc', 'Ks', 'Kw', 'Y', 'GDE_S', 'GDE_W', 'M', 'N', 'Phi', 'Psi', 't_salt']
      .forEach(function (k) { results[k] = isFinite(R[k]) ? pyRound(R[k], 4) : null; });
    const bands = {};
    LOSSES.forEach(function (x) {
      bands[Math.trunc(x * 100) + '%'] = c.BANDS[String(x)].map(function (v) { return isFinite(v) ? pyRound(v, 3) : null; });
    });
    const out = { inputs: c.P, results: results, case: T.REGIME[R.reg][0][1], yield_loss_bands: bands };
    const blob = new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'optimal_groundwater_depth.json';
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }

  // ------------------------------------------------------------------ tab 2: parameter effects
  function renderSens() {
    const c = compute(), P = c.P, dc = c.R.dc, dopt = c.R.Dopt;
    const sk = S.sensKey, spec = PSPEC[sk], lo = spec[4], hi = spec[5], unit = spec[3];
    const cur = P[sk];
    let spanLo = pymax(lo, cur * 0.5), spanHi = cur > 0 ? pymin(hi, cur * 1.5) : hi;
    if (spanHi <= spanLo) { spanLo = lo; spanHi = hi; }
    const xs = linspace(spanLo, spanHi, 121), nx = xs.length;
    const Dg = OGD.arange(0.0, dc + 1e-9, 0.005), G = Dg.length;
    const Ds = new Float64Array(nx), De = new Float64Array(nx), Dk = new Float64Array(nx), Do = new Float64Array(nx);
    const blo = new Float64Array(nx), bhi = new Float64Array(nx);
    const pp = Object.assign({}, P);
    for (let i = 0; i < nx; i++) {
      pp[sk] = xs[i];
      const r = OGD.solve(pp);
      Ds[i] = r.Dstar; De[i] = r.Dec; Dk[i] = r.Dkw; Do[i] = r.Dopt;
      // 5 % band on the 5 mm grid, as in cal_H_app.py (argmax semantics when no depth qualifies)
      const Y = OGD.state(pp, Dg).Y;
      let ym = -Infinity;
      for (let j = 0; j < G; j++) { const y = Y[j]; if (y !== y) { ym = NaN; break; } if (y > ym) ym = y; }
      const t = 0.95 * ym - 1e-12;
      let a = 0, z = G - 1;
      for (let j = 0; j < G; j++) if (Y[j] >= t) { a = j; break; }
      for (let j = G - 1; j >= 0; j--) if (Y[j] >= t) { z = j; break; }
      blo[i] = Dg[a]; bhi[i] = Dg[z];
    }
    const cl = function (arr) {
      const o = new Array(nx);
      for (let i = 0; i < nx; i++) o[i] = (isFinite(arr[i]) && arr[i] <= dc + 1) ? arr[i] : null;
      return o;
    };
    const X = Array.from(xs);
    const xl = pick(spec[2]) + (unit === '–' ? '' : ' (' + unit + ')');
    const lay = baseLayout(xl, L('depth'), 400);
    lay.yaxis.range = [0, pymin(dc + 0.3, 6)];
    plot('plot-sens', [
      { type: 'scatter', x: X.concat(X.slice().reverse()), y: Array.from(bhi).concat(Array.from(blo).reverse()),
        fill: 'toself', fillcolor: BAND, line: { width: 0 }, mode: 'lines', name: pick(T.INLINE.band_legend), hoverinfo: 'skip' },
      { type: 'scatter', mode: 'lines', x: X, y: cl(Ds), name: 'D*', line: { color: MUTED, width: 1.2, dash: 'dash' }, hovertemplate: '%{y:.2f}' },
      { type: 'scatter', mode: 'lines', x: X, y: cl(De), name: 'D_EC′', line: { color: SALT, width: 1.2, dash: 'dot' }, hovertemplate: '%{y:.2f}' },
      { type: 'scatter', mode: 'lines', x: X, y: cl(Dk), name: 'D_Kw', line: { color: WATER, width: 1.2, dash: 'dot' }, hovertemplate: '%{y:.2f}' },
      { type: 'scatter', mode: 'lines', x: X, y: toPlot(Do), name: 'D_opt', line: { color: YIELD, width: 2.6 }, hovertemplate: '%{y:.2f}' },
      { type: 'scatter', mode: 'markers', x: [cur], y: [isFinite(dopt) ? dopt : null], showlegend: false, hoverinfo: 'skip',
        marker: { size: 10, color: ACCENT, line: { color: 'white', width: 2 } } }
    ], lay);

    renderMcControls();
    requestMC();
  }

  // ---- joint sampling
  function mcSpec() {
    const dist = isDistrict(S.preset);
    let rel = REL_OPTS[S.relIdx], ranges, nopreset = false;
    const P = plainP();
    if (S.mcMode === 'paper' && dist) {
      const r0 = OGD.districtRanges(S.preset);
      ranges = {};
      Object.keys(r0).forEach(function (k) {
        const lo = r0[k][0], v = r0[k][1], hi = r0[k][2], cv = OGD.currentValue(P, k);
        // centre the paper ranges on the current values if the user changed them
        ranges[k] = [pymax(lo - v + cv, 0.0), cv, hi - v + cv];
      });
    } else {
      if (S.mcMode === 'paper') { nopreset = true; rel = 0.10; }
      ranges = OGD.relativeRanges(P, rel);
    }
    const n = nFor(S.preset);
    const usePre = S.mcMode === 'paper' && dist && changedKeys().length === 0 && n === paperN(S.preset);
    return { P: P, ranges: ranges, n: n, nopreset: nopreset, usePre: usePre, hasItot: 'Itot' in ranges,
      key: JSON.stringify([P, ranges, n]) };
  }

  function renderMcControls() {
    document.querySelectorAll('input[name="mc-mode"]').forEach(function (r) { r.checked = r.value === S.mcMode; });
    const relEl = $('mc-rel'), nEl = $('mc-n'), relDisabled = S.mcMode === 'paper';
    relEl.value = S.relIdx;
    relEl.disabled = relDisabled;
    relEl.parentNode.classList.toggle('disabled', relDisabled);
    const relTxt = '±' + Math.trunc(REL_OPTS[S.relIdx] * 100) + '%';
    $('mc-rel-out').textContent = relTxt;
    relEl.setAttribute('aria-valuetext', relTxt);
    const n = nFor(S.preset);
    nEl.value = Math.max(0, N_OPTS.indexOf(n));
    $('mc-n-out').textContent = String(n);
    nEl.setAttribute('aria-valuetext', String(n));
    const showNo = S.mcMode === 'paper' && !isDistrict(S.preset);
    $('mc-nopreset').hidden = !showNo;
    $('mc-nopreset').textContent = L('mc_nopreset');
  }

  function bindMcControls() {
    document.querySelectorAll('input[name="mc-mode"]').forEach(function (r) {
      r.addEventListener('change', function () { if (r.checked) { S.mcMode = r.value; renderMcControls(); requestMC(); } });
    });
    $('mc-rel').addEventListener('input', function () { S.relIdx = +this.value; renderMcControls(); requestMC(); });
    $('mc-n').addEventListener('input', function () { S.nByPreset[S.preset] = N_OPTS[+this.value]; renderMcControls(); requestMC(); });
    $('sens-key').addEventListener('change', function () { S.sensKey = this.value; dirty[1] = true; renderTab(1); });
  }

  // precomputed paper results (Python, numpy streams)
  let PRE = null, preState = 'loading';
  const num = function (x) { return typeof x === 'string' ? Number(x) : x; };
  function preResult(key) {
    const e = PRE[key];
    if (!e) return null;
    const sm = {};
    Object.keys(e.summary).forEach(function (k) { sm[k] = num(e.summary[k]); });
    const cov = {};
    Object.keys(e.coverage).forEach(function (k) { cov[k] = e.coverage[k].map(num); });
    return { summary: sm, coverage: cov, hist: { lo: num(e.hist.lo), hi: num(e.hist.hi), nbins: e.hist.nbins, counts: e.hist.counts },
      source: 'precomputed' };
  }
  function loadPrecomputed() {
    fetch('data/precomputed.json', { cache: 'no-cache' })
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (j) { PRE = j; preState = 'ok'; })
      .catch(function () { preState = 'failed'; })
      .then(function () {
        dirty[2] = true;
        if (S.tab === 1) requestMC();
        else dirty[1] = true;          // a "loading" wait on tab 1 is resolved when it is opened again
        if (S.tab === 2) renderTab(2);
      });
  }

  // live runs
  const mcCache = new Map();     // key -> result (last 8, like st.cache_data(max_entries=8))
  let worker = null, workerOK = typeof Worker !== 'undefined', workerBusy = false;
  let jobId = 0, pending = null, mcTimer = null, shownKey = null;

  function cachePut(key, res) {
    mcCache.delete(key);
    mcCache.set(key, res);
    while (mcCache.size > 8) mcCache.delete(mcCache.keys().next().value);
  }
  function setBusy(on) {
    $('mc-busy').hidden = !on;
    $('mc-busy').textContent = A('computing');
    $('mc-panel').classList.toggle('busy', on);
    $('mc-panel').setAttribute('aria-busy', on ? 'true' : 'false');
  }

  function requestMC() {
    const spec = mcSpec();
    clearTimeout(mcTimer);
    mcTimer = null;
    if (spec.usePre && preState === 'loading') { pending = null; setBusy(true); return; }   // shown when loaded
    if (spec.usePre && preState === 'ok' && PRE[S.preset]) {
      pending = null; jobId++; setBusy(false); showMC(spec, preResult(S.preset)); return;
    }
    if (mcCache.has(spec.key)) { pending = null; jobId++; setBusy(false); showMC(spec, mcCache.get(spec.key)); return; }
    if (pending && pending.key === spec.key) { setBusy(true); return; }   // already running
    setBusy(true);
    mcTimer = setTimeout(function () { mcTimer = null; startJob(spec); }, 250);   // debounce rapid changes
  }

  function getWorker() {
    if (!workerOK) return null;
    if (!worker) {
      try {
        worker = new Worker('js/mc_worker.js');
        worker.onmessage = onWorkerMessage;
        worker.onerror = function (e) {
          if (e && e.preventDefault) e.preventDefault();
          workerOK = false; workerBusy = false;
          try { worker.terminate(); } catch (x) { /* ignore */ }
          worker = null;
          if (pending) runLocal(pending);
        };
      } catch (e) {
        workerOK = false; worker = null;
      }
    }
    return worker;
  }

  function startJob(spec) {
    const id = ++jobId;
    pending = { id: id, spec: spec, key: spec.key };
    setBusy(true);
    if (workerBusy && worker) { worker.terminate(); worker = null; workerBusy = false; }   // drop the stale run
    const w = getWorker();
    if (w) {
      workerBusy = true;
      w.postMessage({ id: id, P: spec.P, ranges: spec.ranges, n: spec.n, seed: OGD.MC_SEED });
    } else {
      setTimeout(function () { runLocal(pending); }, 30);   // let the "computing" state paint first
    }
  }

  function runLocal(job) {
    if (!job || job.id !== jobId) return;
    let msg;
    try { msg = { id: job.id, ok: true, res: window.OGD_runMC(OGD, job.spec.P, job.spec.ranges, job.spec.n, OGD.MC_SEED) }; }
    catch (e) { msg = { id: job.id, ok: false, error: String(e) }; }
    finishJob(msg);
  }
  function onWorkerMessage(e) { workerBusy = false; finishJob(e.data); }

  function finishJob(msg) {
    if (!pending || msg.id !== pending.id) return;     // stale
    const job = pending;
    pending = null;
    if (msg.ok) { msg.res.source = 'live'; cachePut(job.key, msg.res); }
    // a newer request is still waiting (debounce): keep the panel busy, it starts soon
    if (mcTimer !== null) return;
    // the settings changed while this run was going: resolve the current ones (cache or new run)
    if (S.tab === 1 && mcSpec().key !== job.key) { requestMC(); return; }
    setBusy(false);
    if (!msg.ok) { showMCFailed(); return; }
    if (S.tab !== 1) dirty[1] = true;                 // shown (from the cache) when the tab is opened
    else showMC(job.spec, msg.res);
  }

  // a failed run: clear every part of the panel, so no numbers of earlier settings remain
  function showMCFailed() {
    shownKey = null;
    delete $('mc-panel').dataset.source;
    $('mc-kpi').innerHTML = '<div class="warn">' + esc(A('mc_failed')) + '</div>';
    $('mc-share').innerHTML = '';
    $('mc-cov').innerHTML = '';
    if (plotlyReady()) { try { window.Plotly.purge($('plot-hist')); } catch (e) { /* not drawn */ } }
    $('plot-hist').innerHTML = '';
  }

  function showMC(spec, res) {
    shownKey = spec.key;
    const SM = res.summary, COV = res.coverage;
    $('mc-panel').dataset.source = res.source || 'live';
    const cap = L('mc_cap') + (spec.hasItot ? ' ' + L('mc_cap_hetao') : '');
    let html = kpi(L('mc_q'), f2(SM.mean) + ' <small style="font-size:1rem;color:#4b5563">(' + f2(SM.p25) + '–' +
      f2(SM.p75) + ')</small> m', cap);
    $('mc-kpi').innerHTML = html;

    const grp = [SM.at_star, SM.at_ec, SM.at_kw, SM.at_dc];
    let rows = '';
    grp.forEach(function (v, i) {
      if (i < 3 || v >= 0.5) rows += '<tr><td>' + pick(T.INLINE.shares[i]) + '</td><td>' + pyFixed(v, 0) + '%</td></tr>';
    });
    $('mc-share').innerHTML = '<table class="plain wrap"><tr><th>' + L('mc_share') + '</th><th></th></tr>' + rows + '</table>';

    const c5 = OGD.roundOut(COV['0.05'][0], COV['0.05'][1]), c10 = OGD.roundOut(COV['0.1'][0], COV['0.1'][1]);
    $('mc-cov').innerHTML = '<div class="tbl"><table class="plain wrap"><tr><th>' + L('mc_cov') + '</th><th></th></tr>' +
      '<tr><td>' + L('mc_cov5') + '</td><td class="nw">' + fmtRange(c5[0], c5[1]) + ' m</td></tr>' +
      '<tr><td>' + L('mc_cov10') + '</td><td class="nw">' + fmtRange(c10[0], c10[1]) + ' m</td></tr></table></div>' +
      '<p class="cap" style="margin-top:6px">' + L('mc_cov_cap') + '</p>';

    // histogram of clip(D_opt, 0, dc): equal bins on [h.lo, h.hi] (precomputed: 60 on [0, dc];
    // live: nice bins over the data range, see mc_core.js); only the occupied span is drawn
    const h = res.hist, w = (h.hi - h.lo) / h.nbins, cnt = h.counts;
    let first = -1, last = -1;
    for (let i = 0; i < cnt.length; i++) if (cnt[i] > 0) { if (first < 0) first = i; last = i; }
    const xs = [], ys = [], ws = [], cd = [];
    if (first >= 0) {
      for (let i = first; i <= last; i++) {
        const e0 = i * w + h.lo, e1 = i + 1 === h.nbins ? h.hi : (i + 1) * w + h.lo;
        xs.push((e0 + e1) / 2); ys.push(cnt[i]); ws.push(e1 - e0);
        cd.push(pyFixed(e0, 3) + '–' + pyFixed(e1, 3));
      }
    }
    const lay = baseLayout(L('depth'), L('count'), 300);
    lay.hovermode = 'closest';
    lay.showlegend = false;
    lay.bargap = 0;
    const lo5 = COV['0.05'][0], hi5 = COV['0.05'][1];
    if (isFinite(lo5)) vrect(lay, lo5, hi5, 'above');
    vline(lay, SM.p25, ACCENT, 'dot', null, 1.3);
    vline(lay, SM.mean, ACCENT, 'solid', null, 1.3);
    vline(lay, SM.p75, ACCENT, 'dot', null, 1.3);
    plot('plot-hist', [{ type: 'bar', x: xs, y: ys, width: ws, customdata: cd,
      marker: { color: '#9db8d6', line: { color: 'white', width: 0.5 } },
      hovertemplate: '%{customdata}<br>%{y}<extra></extra>' }], lay);
  }

  // ------------------------------------------------------------------ tab 3: districts
  const LIVE_DIST = {};
  let liveDistQueued = false;
  function districtStats(k) {
    if (PRE && PRE[k]) {
      const e = PRE[k];
      return { dopt: num(e.central.Dopt), reg: e.central.reg, dc: num(e.central.dc),
        mean: num(e.summary.mean), p25: num(e.summary.p25), p75: num(e.summary.p75) };
    }
    const r = OGD.solve(OGD.districtParams(k));
    const base = { dopt: r.Dopt, reg: r.reg, dc: r.dc, mean: NaN, p25: NaN, p75: NaN, missing: true };
    if (preState === 'failed') {
      if (LIVE_DIST[k]) return Object.assign(base, LIVE_DIST[k], { missing: false });
      queueLiveDistricts();
    }
    return base;
  }
  // fallback when data/precomputed.json cannot be loaded: same sampling, JS random stream
  function queueLiveDistricts() {
    if (liveDistQueued) return;
    liveDistQueued = true;
    const todo = DIST_KEYS.slice();
    (function next() {
      const k = todo.shift();
      if (!k) { if (S.tab === 2) { dirty[2] = true; renderTab(2); } else dirty[2] = true; return; }
      const p = OGD.districtParams(k);
      const sm = OGD.summary(OGD.solveMany(OGD.sample(p, OGD.districtRanges(k), paperN(k), OGD.MC_SEED)));
      LIVE_DIST[k] = { mean: sm.mean, p25: sm.p25, p75: sm.p75 };
      setTimeout(next, 20);
    })();
  }

  function renderDistricts() {
    $('t-dist-cap').textContent = L('dist_cap');
    const sel = S.preset;
    const keys = DIST_KEYS;
    plot('plot-map', [{
      type: 'scattergeo',
      lat: keys.map(function (k) { return OGD.DISTRICTS[k].lat; }),
      lon: keys.map(function (k) { return OGD.DISTRICTS[k].lon; }),
      text: keys.map(function (k) { return pick(T.DIST_NAME[k]); }),
      customdata: keys, mode: 'markers+text',
      textposition: ['top center', 'bottom center', 'top center', 'bottom center', 'top center'],
      textfont: { size: 11, color: INK, family: FONT },
      marker: { size: keys.map(function (k) { return k === sel ? 15 : 11; }),
        color: keys.map(function (k) { return k === sel ? ACCENT : '#a0522d'; }),
        line: { color: 'white', width: 1.5 } },
      hovertemplate: '%{text}<extra></extra>'
    }], {
      height: 340, margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: 'rgba(0,0,0,0)', dragmode: false,
      font: { family: FONT, color: INK }, hoverlabel: { font: { family: FONT } },
      geo: { projection: { type: 'natural earth' }, showcountries: true, countrycolor: '#d9dde3',
        showcoastlines: true, coastlinecolor: '#b8c0ca', landcolor: '#f3f4f6', showland: true,
        showocean: true, oceancolor: '#eaf1f8', showlakes: true, lakecolor: '#ffffff', bgcolor: '#ffffff',
        showframe: false, lataxis: { range: [10, 55] }, lonaxis: { range: [15, 125] } }
    }, { scrollZoom: false, topojsonURL: 'vendor/topojson/' });

    $('dist-btns').innerHTML = keys.map(function (k) {
      return '<button type="button" class="btn' + (k === sel ? ' primary' : '') + '" data-dist="' + k + '"' +
        (k === sel ? ' aria-current="true"' : '') + '>' + esc(pick(T.DIST_SHORT[k])) + '</button>';
    }).join('');

    const hdr = '<tr><th>' + L('col_d') + '</th><th>Sg (mg/L)</th><th>dc (m)</th><th>D_opt (m)</th><th>' +
      L('col_case') + '</th><th>' + L('col_mc') + '</th><th>' + L('col_rep') + '</th></tr>';
    let rows = '';
    keys.forEach(function (k) {
      const d = OGD.DISTRICTS[k], t = districtStats(k), rep = d.reported;
      const mc = t.missing ? '…' : f2(t.mean) + '<br><span class="sub">' + f2(t.p25) + '–' + f2(t.p75) + '</span>';
      rows += '<tr><td>' + esc(pick(T.DIST_NAME[k])) + '</td><td class="nw">' + d.Sg[0] + '–' + d.Sg[2] + '</td>' +
        '<td>' + f2(t.dc) + '</td><td class="nw"><b>' + f2(t.dopt) + '</b></td><td>' + pick(T.REGIME[t.reg][0]) + '</td>' +
        '<td class="nw">' + mc + '</td>' +
        '<td class="nw">' + rep.mean + '<br><span class="sub">' + rep.p25 + '–' + rep.p75 + '</span></td></tr>';
    });
    $('dist-table').innerHTML = '<table class="plain">' + hdr + rows + '</table>';
    $('dist-notes').innerHTML = keys.map(function (k) {
      return '<p class="cap"><b>' + esc(pick(T.DIST_NAME[k])) + '</b> — ' + esc(pick(T.DIST_NOTE[k])) + '</p>';
    }).join('');
  }

  // ------------------------------------------------------------------ tab 4: method
  function renderMethod() {
    $('t-method-cap').innerHTML = pick(T.INLINE.method_cap);
    $('method-txt').innerHTML = T.METHOD_HTML[li()];
    $('t-iso').textContent = pick(T.INLINE.iso_title);
    $('iso-img').alt = pick(T.INLINE.iso_title);
    $('t-iso-cap').textContent = T.INLINE.iso_caption;
    $('t-citation').textContent = T.INLINE.citation;
  }

  // ------------------------------------------------------------------ static texts / language
  function renderTexts() {
    document.documentElement.lang = S.lang === 'cn' ? 'zh-CN' : 'en';
    $('t-title').textContent = L('title');
    $('t-sub').textContent = L('sub');
    $('lang-group').setAttribute('aria-label', A('lang_group'));
    document.querySelectorAll('.lang .seg').forEach(function (b) {
      b.setAttribute('aria-pressed', b.dataset.lang === S.lang ? 'true' : 'false');
    });
    $('tabs').setAttribute('aria-label', A('tabs_label'));
    ['tab_res', 'tab_sens', 'tab_dist', 'tab_method'].forEach(function (k, i) { $('tab-' + i).textContent = L(k); });
    $('t-crit').textContent = L('crit');
    $('t-fig1').textContent = L('fig1');
    $('t-fig2').textContent = L('fig2');
    $('t-figcap').textContent = L('fig_cap');
    $('t-bands').textContent = L('bands');
    $('t-agg').textContent = L('agg');
    $('download').textContent = L('download');
    $('t-sens-param').textContent = L('sens_param');
    const ss = $('sens-key');
    ss.innerHTML = T.SENS_KEYS.map(function (k) {
      return '<option value="' + k + '">' + esc(pick(PSPEC[k][2])) + '</option>';
    }).join('');
    ss.value = S.sensKey;
    $('t-sens-cap').textContent = L('sens_cap');
    $('t-mc-txt').textContent = L('mc');
    $('t-mc-mode').textContent = L('mc_mode');
    $('t-mc-paper').textContent = L('mc_paper');
    $('t-mc-rel').textContent = L('mc_rel');
    $('t-mc-relw').textContent = L('mc_relw');
    $('t-mc-n').textContent = L('mc_n');
    $('mc-busy').textContent = A('computing');
  }

  function setLang(lang) {
    if (lang === S.lang) return;
    S.lang = lang;
    saveLang(lang);
    renderTexts();
    buildSidebar();
    shownKey = null;
    scheduleRender(false);
  }

  // ------------------------------------------------------------------ toast
  let toastTimer = null;
  function toast(msg) {
    const t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 4000);
  }

  // ------------------------------------------------------------------ init
  function init() {
    renderTexts();
    buildSidebar();
    bindSidebar();
    bindTabs();
    bindMcControls();
    document.querySelectorAll('.lang .seg').forEach(function (b) {
      b.addEventListener('click', function () { setLang(b.dataset.lang); });
    });
    $('download').addEventListener('click', downloadJSON);
    $('dist-btns').addEventListener('click', function (e) {
      const b = e.target.closest('button[data-dist]');
      if (b) pickDistrict(b.dataset.dist);
    });
    loadPrecomputed();
    selectTab(0, false);

    // Plotly is loaded asynchronously: draw the charts once it is there
    if (!plotlyReady()) {
      const s = $('plotly-js');
      s.addEventListener('load', function () { scheduleRender(false); });
      s.addEventListener('error', function () {
        document.querySelectorAll('.plot').forEach(function (el) {
          el.innerHTML = '<p class="cap">' + esc(A('no_plotly')) + '</p>';
          el.style.minHeight = '';
        });
      });
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
