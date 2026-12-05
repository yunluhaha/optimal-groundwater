/*
 * Parity test: docs/js/model.js against Python ogd_model.py outputs
 * (tools/parity_cases.json, written by tools/parity_cases.py).
 *
 *   python tools/parity_cases.py && node tools/parity_test.js
 *
 * Floats pass when |js - py| <= RTOL * |py| + ATOL (RTOL = 1e-9, ATOL = 1e-12;
 * ATOL only matters for values that are zero up to round-off). inf/-inf/nan must
 * match exactly (Python inf <-> JS Infinity, nan <-> NaN). Integers (regime codes,
 * histogram counts) and grid-search band ends must match exactly up to RTOL.
 * Prints max abs / rel error per field; exit code 1 on any failure.
 * Add --perf for the timing / live-hetao check.
 * CROPS and cropOf() are compared with ogd_model.CROPS / crop_of() by running Python
 * directly (python3, python or py; or the interpreter named in $PYTHON).
 */
'use strict';
const fs = require('fs');
const path = require('path');
const OGD = require(path.join(__dirname, '..', 'docs', 'js', 'model.js'));

const RTOL = 1e-9, ATOL = 1e-12;
const raw = JSON.parse(fs.readFileSync(path.join(__dirname, 'parity_cases.json'), 'utf8'));

function dec(x) {
  if (x === 'Infinity') return Infinity;
  if (x === '-Infinity') return -Infinity;
  if (x === 'NaN') return NaN;
  if (Array.isArray(x)) return x.map(dec);
  if (x && typeof x === 'object') { const o = {}; for (const k of Object.keys(x)) o[k] = dec(x[k]); return o; }
  return x;
}
const data = dec(raw);

const stats = {};   // field -> {n, maxAbs, maxRel, fails, worst}
let failures = 0;
const failMsgs = [];

// tie(): optional predicate; a mismatch it accepts is counted as a documented tie
function cmp(field, js, py, ctx, tie) {
  const s = stats[field] || (stats[field] = { n: 0, maxAbs: 0, maxRel: 0, fails: 0, special: 0, ties: 0 });
  s.n++;
  let ok;
  if (typeof py !== 'number') {
    ok = js === py;
  } else if (Number.isNaN(py) || !Number.isFinite(py)) {
    s.special++;
    ok = Number.isNaN(py) ? Number.isNaN(js) : js === py;
  } else if (typeof js !== 'number' || !Number.isFinite(js)) {
    ok = false;
  } else {
    const a = Math.abs(js - py), r = py === 0 ? (a === 0 ? 0 : a / Math.max(Math.abs(js), 1e-300)) : a / Math.abs(py);
    ok = a <= RTOL * Math.abs(py) + ATOL;
    if (ok || !(tie && tie())) {
      if (a > s.maxAbs) s.maxAbs = a;
      if (py !== 0 && r > s.maxRel) s.maxRel = r;
    }
  }
  if (!ok && tie && tie()) { s.ties++; ok = true; }
  else if (!ok) {
    s.fails++; failures++;
    if (failMsgs.length < 40) failMsgs.push(`${field} [${ctx}]: js=${js} py=${py}`);
  }
}

// GDE_S / GDE_W jump to 0 where Ks_lin / Kw_lin reach 1 (at D_EC' / D_Kw by construction).
// There a 1-ulp difference between numpy's exp and Math.exp can put the two sides of
// ks_lin >= 1 differently; such cases (|lin - 1| <= 1e-12) are counted as ties.
// This is not limited to edge inputs: whenever D_opt = D_EC' (SALINITY, PLATEAU) or
// D_opt = D_Kw (WATER), solve().GDE_S / GDE_W sit exactly on this jump, and about 1%
// of ordinary one-parameter edits in the page give 0 on one side and a positive value
// on the other (e.g. Hetao with Sg = 2250: Python 0.451, JS 0.000). The Python value
// is itself decided by round-off there. See the note in docs/js/model.js.
const TIE_EPS = 1e-12;
function tieFor(k, lin) {
  if (k === 'GDE_S') return () => Math.abs(lin.Ks_lin - 1) <= TIE_EPS;
  if (k === 'GDE_W') return () => Math.abs(lin.Kw_lin - 1) <= TIE_EPS;
  return undefined;
}
function cmpObj(prefix, js, py, ctx, keys, lin) {
  for (const k of keys || Object.keys(py)) cmp(prefix + k, js[k], py[k], ctx, lin ? tieFor(k, lin) : undefined);
}

function cmpArr(field, js, py, ctx) {
  if (js.length !== py.length) { cmp(field + '.length', js.length, py.length, ctx); return; }
  for (let i = 0; i < py.length; i++) cmp(field, js[i], py[i], ctx + '#' + i);
}

function deepEq(a, b) { return JSON.stringify(a) === JSON.stringify(b); }

// ---------------------------------------------------------------- constants
const C = data.constants;
cmp('const.ALPHA', OGD.ALPHA, C.ALPHA, '');
cmp('const.BETA', OGD.BETA, C.BETA, '');
cmp('const.Z_ROOT', OGD.Z_ROOT, C.Z_ROOT, '');
cmp('const.PARAM_KEYS', deepEq(OGD.PARAM_KEYS, C.PARAM_KEYS), true, '');
for (const k of Object.keys(C.regimes)) cmp('const.regime', OGD[k], C.regimes[k], k);
cmp('const.PAPER_N', deepEq(OGD.PAPER_N, C.PAPER_N), true, '');
cmp('const.PAPER_N_OTHER', OGD.PAPER_N_OTHER, C.PAPER_N_OTHER, '');
cmp('const.MC_SEED', OGD.MC_SEED, C.MC_SEED, '');
for (const d of Object.keys(C.DISTRICTS)) {
  const py = C.DISTRICTS[d], js = OGD.DISTRICTS[d];
  cmp('const.DISTRICTS.keys', deepEq(Object.keys(js).sort(), Object.keys(py).sort()), true, d);
  for (const k of Object.keys(py)) cmp('const.DISTRICTS', deepEq(js[k], py[k]), true, d + '.' + k);
  cmp('const.district_params', deepEq(OGD.districtParams(d), C.district_params[d]), true, d);
  cmp('const.district_ranges', deepEq(OGD.districtRanges(d), C.district_ranges[d]), true, d);
  const rr = OGD.relativeRanges(OGD.districtParams(d), 0.15), rp = C.relative_ranges[d];
  cmp('const.relative_ranges.keys', deepEq(Object.keys(rr), Object.keys(rp)), true, d);
  for (const k of Object.keys(rp)) cmpArr('const.relative_ranges', rr[k], rp[k], d + '.' + k);
}
cmp('const.DISTRICTS.order', deepEq(Object.keys(OGD.DISTRICTS), Object.keys(C.DISTRICTS)), true, '');
cmp('current_value(Itot)', OGD.currentValue(OGD.districtParams('hetao'), 'Itot'), C.current_value_Itot, '');

// ---------------------------------------------------------------- crops (live python dump)
{
  const probes = [];
  for (const d of Object.keys(OGD.DISTRICTS)) probes.push(OGD.districtParams(d));
  for (const k of Object.keys(OGD.CROPS)) {
    const c = OGD.CROPS[k];
    probes.push(Object.assign({}, c), Object.assign({}, c, { b: c.b + 1e-10 }), Object.assign({}, c, { Ky: c.Ky + 0.01 }));
  }
  const code = 'import json,sys; sys.path.insert(0, sys.argv[1]); import ogd_model as om; ' +
    'pr = json.loads(sys.stdin.read()); ' +
    'print(json.dumps({"CROPS": om.CROPS, "order": list(om.CROPS), "of": [om.crop_of(p) for p in pr]}))';
  // first interpreter that runs ogd_model.py (Python 3); set PYTHON to choose one
  let py = null, err = '';
  for (const exe of [process.env.PYTHON, 'python3', 'python', 'py'].filter(Boolean)) {
    try {
      py = JSON.parse(require('child_process').execFileSync(exe, ['-c', code, path.join(__dirname, '..')],
        { input: JSON.stringify(probes), encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] }));
      break;
    } catch (e) { err = exe + ': ' + String(e.message).split('\n').pop(); }
  }
  if (!py) cmp('crops.python', err, 'ok', 'python -c failed');
  if (py) {
    cmp('crops.order', deepEq(Object.keys(OGD.CROPS), py.order), true, '');
    for (const k of py.order) cmp('crops.CROPS', deepEq(OGD.CROPS[k], py.CROPS[k]), true, k);
    probes.forEach((p, i) => cmp('crops.cropOf', OGD.cropOf(p), py.of[i], JSON.stringify(p)));
  }
}

// ---------------------------------------------------------------- cases
const SOLVE_KEYS = ['M', 'N', 'Phi', 'Psi', 'Lam', 'L', 'salt_irr', 'w', 'Dstar', 'Dec', 'Dkw', 'dc', 'Dopt',
  'Dhi', 'reg', 'Ks', 'Kw', 'Y', 'GDE_S', 'GDE_W', 'ETg', 'EC', 't_salt'];
const STATE_KEYS = ['ETg', 'Ks', 'Kw', 'Y', 'GDE_S', 'GDE_W', 'S', 'EC', 'Ks_lin', 'Kw_lin'];
const regCount = [0, 0, 0, 0, 0];
for (const c of data.cases) {
  const p = c.p, ctx = c.name;
  const r = OGD.solve(p);
  cmp('solve.keys', deepEq(Object.keys(r).sort(), Object.keys(c.solve).sort()), true, ctx);
  cmpObj('solve.', r, c.solve, ctx, SOLVE_KEYS, OGD.state(p, r.Dopt));
  if (c.solve.reg >= 0) regCount[c.solve.reg]++;
  cmpObj('coeffs.', OGD.coeffs(p), c.coeffs, ctx);
  c.states.forEach((st, i) => {
    cmp('etg', OGD.etg(p, st.D), c.etg[i], ctx + ' D=' + st.D);
    const js = OGD.state(p, st.D);
    cmpObj('state.', js, st.s, ctx + ' D=' + st.D, STATE_KEYS, js);
  });
  // array form of state agrees with scalar form
  const sa = OGD.state(p, c.states.map(s => s.D));
  c.states.forEach((st, i) => {
    const lin = { Ks_lin: sa.Ks_lin[i], Kw_lin: sa.Kw_lin[i] };
    for (const k of STATE_KEYS) cmp('stateArray.' + k, sa[k][i], st.s[k], ctx, tieFor(k, lin));
  });
  for (const [key, opt] of [['bands', {}], ['bands_001', { step: 0.001 }]]) {
    const b = OGD.bands(p, undefined, null, opt.step), py = c[key];
    cmp(key + '.ymax', b.ymax, py.ymax, ctx);
    for (const x of Object.keys(py.bands)) cmpArr(key + '.band', b.bands[x], py.bands[x], ctx + ' loss=' + x);
  }
}
{
  const b = OGD.bands(OGD.districtParams('hetao'), [0.01, 0.05], 2.0), py = data.bands_dmax;
  cmp('bands_dmax.ymax', b.ymax, py.ymax, 'hetao');
  for (const x of Object.keys(py.bands)) cmpArr('bands_dmax.band', b.bands[x], py.bands[x], 'hetao ' + x);
}
// solveMany over all cases at once (columns) == scalar results
{
  const q = {};
  for (const k of OGD.PARAM_KEYS) q[k] = Float64Array.from(data.cases.map(c => c.p[k]));
  const s = OGD.solveMany(q);
  data.cases.forEach((c, i) => {
    for (const k of ['Dopt', 'reg', 'Dstar', 'Dec', 'Dkw', 'Dhi']) cmp('solveMany(cases).' + k, s[k][i], c.solve[k], c.name);
  });
}

// ---------------------------------------------------------------- MC sets
for (const m of data.mc) {
  const q = {};
  for (const k of Object.keys(m.q)) q[k] = Array.isArray(m.q[k]) ? Float64Array.from(m.q[k]) : m.q[k];
  const s = OGD.solveMany(q);
  for (const k of Object.keys(m.solve)) cmpArr('mc.solveMany.' + k, Array.from(s[k]), m.solve[k], m.name);
  cmpObj('mc.summary.', OGD.summary(s), m.summary, m.name);
  const cv = OGD.coverageBands(q);
  for (const x of Object.keys(m.coverage)) cmpArr('mc.coverage', cv[x], m.coverage[x], m.name + ' ' + x);
  const cs = OGD.coverageBands(q, [0.01, 0.05, 0.10], [0.5, 0.8, 0.9], 700, 0.01, 0.0);
  for (const x of Object.keys(m.coverage_small)) cmpArr('mc.coverage_small', cs[x], m.coverage_small[x], m.name + ' ' + x);
  const h = OGD.histogram(s.Dopt, m.hist.lo, m.hist.hi, m.hist.nbins);
  cmpArr('mc.hist.counts', h.counts, m.hist.counts, m.name);
  cmp('mc.hist.hi', h.hi, m.hist.hi, m.name);
}

// ---------------------------------------------------------------- misc
for (const r of data.misc.round_out) cmpArr('round_out', OGD.roundOut(r.i[0], r.i[1]), r.o, String(r.i));
for (const r of data.misc.quantile) cmp('quantile', OGD.quantile(r.x, r.q), r.v, 'n=' + r.x.length + ' q=' + r.q);
for (const r of data.misc.histogram) cmpArr('histogram', OGD.histogram(r.x, r.lo, r.hi, r.nbins).counts, r.counts, 'n=' + r.x.length);

// ---------------------------------------------------------------- sample() structure (JS PRNG)
{
  const p = OGD.districtParams('hetao'), rg = OGD.districtRanges('hetao');
  const q = OGD.sample(p, rg, 50000, OGD.MC_SEED);
  cmp('sample.noItot', 'Itot' in q, false, 'hetao');
  cmp('sample.I.isArray', q.I instanceof Float64Array && q.I.length === 50000, true, 'hetao');
  let ok = true;
  // I = max(Itot - Ia, 0) with Itot in [0.36, 0.44] and Ia <= 0.18, so I + Ia recovers Itot
  for (let i = 0; i < 50000 && ok; i++) { const t = q.I[i] + q.Ia[i]; if (t < 0.36 - 1e-12 || t > 0.44 + 1e-12) ok = false; }
  cmp('sample.Itot.range', ok, true, 'hetao');
  for (const k of Object.keys(rg)) {
    if (k === 'Itot') continue;
    const a = q[k], [lo, mid, hi] = rg[k];
    let mn = Infinity, mx = -Infinity, sum = 0;
    for (let i = 0; i < a.length; i++) { mn = Math.min(mn, a[i]); mx = Math.max(mx, a[i]); sum += a[i]; }
    const mean = sum / a.length, sd = Math.sqrt((lo * lo + mid * mid + hi * hi - lo * mid - lo * hi - mid * hi) / 18);
    cmp('sample.range', mn >= lo && mx <= hi, true, k);
    cmp('sample.mean(4.5 se)', Math.abs(mean - (lo + mid + hi) / 3) <= 4.5 * sd / Math.sqrt(a.length), true, k);
  }
  const q2 = OGD.sample(p, rg, 1000, 7), q3 = OGD.sample(p, rg, 1000, 7);
  cmp('sample.deterministic', deepEq(Array.from(q2.E0), Array.from(q3.E0)), true, 'seed 7');
  const z = OGD.sample(p, { E0: [1.2, 1.2, 1.2] }, 10, 1);
  cmp('sample.degenerate.scalar', typeof z.E0, 'number', 'hi<=lo kept fixed');
}

// ---------------------------------------------------------------- report
const pad = (s, n) => (s + ' '.repeat(n)).slice(0, n);
console.log(`numpy ${data.numpy}; ${data.cases.length} parameter cases (regimes interior/salinity/plateau/water/eco = ${regCount.join('/')}), ${data.mc.length} MC sets`);
console.log(pad('field', 34) + pad('n', 9) + pad('inf/nan', 9) + pad('max abs err', 14) + pad('max rel err', 14) + pad('ties', 6) + 'fails');
for (const k of Object.keys(stats).sort()) {
  const s = stats[k];
  console.log(pad(k, 34) + pad(String(s.n), 9) + pad(String(s.special), 9) + pad(s.maxAbs.toExponential(2), 14) +
    pad(s.maxRel.toExponential(2), 14) + pad(String(s.ties), 6) + s.fails);
}
let gAbs = 0, gRel = 0, nTot = 0, nTie = 0;
for (const s of Object.values(stats)) { gAbs = Math.max(gAbs, s.maxAbs); gRel = Math.max(gRel, s.maxRel); nTot += s.n; nTie += s.ties; }
console.log(`\n${nTot} comparisons; overall max abs err ${gAbs.toExponential(2)}, max rel err ${gRel.toExponential(2)} ` +
  `(tolerance rel ${RTOL}, abs ${ATOL}); ${nTie} elasticity ties where Ks_lin/Kw_lin = 1 within ${TIE_EPS}`);
if (failures) {
  console.log(`\nFAIL: ${failures} mismatches`);
  failMsgs.forEach(m => console.log('  ' + m));
} else {
  console.log('PASS');
}

// ---------------------------------------------------------------- performance (--perf)
if (process.argv.includes('--perf')) {
  const t = () => Number(process.hrtime.bigint()) / 1e6;
  const p = OGD.districtParams('hetao'), rg = OGD.districtRanges('hetao'), n = OGD.PAPER_N.hetao;
  for (let rep = 0; rep < 2; rep++) {
    let t0 = t();
    const q = OGD.sample(p, rg, n, OGD.MC_SEED);
    const t1 = t();
    const s = OGD.solveMany(q);
    const t2 = t();
    const sm = OGD.summary(s);
    const t3 = t();
    const cv = OGD.coverageBands(q);
    const t4 = t();
    const h = OGD.histogram(s.Dopt, 0, p.hv + p.Dp, 60);
    const t5 = t();
    console.log(`\n[perf run ${rep + 1}] hetao n=${n}: sample ${(t1 - t0).toFixed(0)} ms, solveMany ${(t2 - t1).toFixed(0)} ms, ` +
      `summary ${(t3 - t2).toFixed(0)} ms, coverageBands(40000) ${(t4 - t3).toFixed(0)} ms, histogram ${(t5 - t4).toFixed(0)} ms`);
    const r5 = OGD.roundOut(...cv['0.05']), r10 = OGD.roundOut(...cv['0.1']);
    console.log(`  live hetao: mean ${sm.mean.toFixed(3)}, P25 ${sm.p25.toFixed(3)}, P75 ${sm.p75.toFixed(3)}; ` +
      `shares D*/D_EC'/D_Kw/dc = ${sm.at_star.toFixed(1)}/${sm.at_ec.toFixed(1)}/${sm.at_kw.toFixed(1)}/${sm.at_dc.toFixed(1)} %; ` +
      `coverage 5%: ${r5[0].toFixed(2)}-${r5[1].toFixed(2)} m (raw ${cv['0.05'].map(v => v.toFixed(3)).join('-')}), ` +
      `10%: ${r10[0].toFixed(2)}-${r10[1].toFixed(2)} m (raw ${cv['0.1'].map(v => v.toFixed(3)).join('-')}); hist sum ${h.counts.reduce((a, b) => a + b, 0)}`);
  }
  // bands at the app's step for one preset
  let t0 = t();
  for (let i = 0; i < 10; i++) OGD.bands(p, undefined, null, 0.001);
  console.log(`bands(step 0.001) ${((t() - t0) / 10).toFixed(2)} ms per call`);
}

process.exit(failures ? 1 : 0);
