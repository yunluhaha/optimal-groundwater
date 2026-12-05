/*
 * Closed-form optimal groundwater depth: JavaScript port of ogd_model.py
 * (Ma, Zhu & Cai, revised manuscript, 5 Dec 2026). ogd_model.py is authoritative;
 * this file reproduces it operation by operation (same order of floating-point
 * operations), so results agree with Python to round-off of exp/log (checked by
 * tools/parity_test.js against tools/parity_cases.json).
 *
 *   Phreatic ET          ETg(D) = lam * E0 * exp(-mu * D)
 *   Salinity coefficient Ks = min(1, M * ETg + N)
 *   Water coefficient    Kw = min(1, Phi * ETg + Psi)
 *   Relative yield       Y/Ym = 1 - Ky * (1 - Ks * Kw)
 *   D_opt = min{ max(D*, D_Kw), D_EC', dc }                              (15b)
 *
 * Works as a classic <script> (defines window.OGD) and in node (module.exports).
 *
 * Conventions: Python inf -> Infinity, nan -> NaN. NaN propagates through
 * max/min exactly as numpy.maximum/minimum/clip do. Division by zero follows
 * IEEE/numpy rules: with annual percolation L = 0 (e.g. I = Ia = Pa = 0, or
 * delta = da = rp = 0) this port returns M = -Infinity, reg = ECO, D_opt = dc, as
 * ogd_model.py does for numpy inputs; cal_H_app.py (plain Python floats) stops
 * with ZeroDivisionError instead. The page shows a notice for L = 0.
 *
 * Known tie at a boundary optimum: GDE_S / GDE_W are set to 0 where Ks_lin /
 * Kw_lin >= 1. At D_EC' (Ks_lin = 1) and D_Kw (Kw_lin = 1) that test is decided
 * by the last bit of exp/log, which differs between Math.exp and numpy (and can
 * differ between numpy builds). So when D_opt = D_EC' (SALINITY, PLATEAU) or
 * D_opt = D_Kw (WATER), solve().GDE_S / GDE_W, and state() at those depths, may
 * be 0 on one side and positive on the other. This happens for about 1% of
 * ordinary one-parameter edits in the page (not for the five unmodified presets);
 * no other field is affected. ogd_model.py is the reference and is not changed
 * here; tools/parity_test.js counts these cases as ties (|lin - 1| <= 1e-12).
 *
 * Random sampling (OGD.sample) uses xoshiro128** seeded through splitmix32;
 * each uniform double takes two 32-bit outputs (53 random bits). Triangular
 * draws use the same inverse-CDF formula as numpy's random_triangular. The
 * streams are NOT numpy's PCG64 streams, so live JS samples differ from the
 * Python samples draw by draw (statistically equivalent); the paper numbers
 * come from docs/data/precomputed.json.
 */
(function (root, factory) {
  var OGD = factory();
  if (typeof module === 'object' && module.exports) module.exports = OGD;
  if (root) root.OGD = OGD;
})(typeof window !== 'undefined' ? window : (typeof self !== 'undefined' ? self : null), function () {
  'use strict';

  var ALPHA = 2.156, BETA = 0.616;   // ECe = ALPHA * theta * S / rho + BETA
  var Z_ROOT = 1.0;                  // root-zone thickness (m), salt time constant only

  var PARAM_KEYS = ['E0', 'lam', 'mu', 'SI', 'Sg', 'theta', 'rho', 'b', 'ECp', 'Ky', 'f',
    'I', 'delta', 'Ia', 'da', 'rp', 'Pa', 'Pg', 'tau', 'eps', 'Wm', 'hv', 'Dp'];

  var INTERIOR = 0, SALINITY = 1, PLATEAU = 2, WATER = 3, ECO = 4;

  // ---------------------------------------------------------------------
  // District presets (same data as ogd_model.DISTRICTS; tuples -> [lo, mid, hi])
  // ---------------------------------------------------------------------
  var SHARED = { b: [6.4, 7.1, 7.8], ECp: [5.5, 6.0, 6.5], f: [0.40, 0.50, 0.60],
    delta: [0.24, 0.29, 0.34], eps: [0.45, 0.50, 0.55], rp: [0.05, 0.11, 0.15] };

  var DISTRICTS = {
    hetao: {
      lat: 40.8, lon: 107.2, hv: 1.8, Dp: 1.48, reported: { mean: '1.51', p25: '1.36', p75: '1.64' },
      E0: [1.11, 1.237, 1.36], lam: [1.55, 1.7256, 1.90], mu: [1.22, 1.3603, 1.50],
      SI: [500, 586, 640], Sg: [3000, 3830, 4500], theta: [0.21, 0.23, 0.25], rho: [1400, 1475, 1550],
      I: 0.25, Itot: [0.36, 0.40, 0.44], Ia: [0.12, 0.15, 0.18], da: [0.28, 0.35, 0.42],
      tau: [0.30, 0.40, 0.50], Pa: [0.12, 0.139, 0.16], Pg: [0.03, 0.05, 0.07], Wm: [0.45, 0.48, 0.51], Ky: [1.05, 1.15, 1.25]
    },
    qingtongxia: {
      lat: 38.2, lon: 106.2, hv: 1.8, Dp: 1.48, reported: { mean: '1.14', p25: '1.06', p75: '1.23' },
      E0: [1.20, 1.25, 1.30], lam: [1.55, 1.7256, 1.90], mu: [1.22, 1.36, 1.50],
      SI: [400, 425, 450], Sg: [1600, 2250, 2900], theta: [0.21, 0.23, 0.25], rho: [1400, 1475, 1550],
      I: [0.21, 0.25, 0.29], Ia: [0.12, 0.15, 0.18], da: [0.28, 0.35, 0.42], tau: [0.30, 0.40, 0.50],
      Pa: [0.15, 0.18, 0.21], Pg: [0.04, 0.06, 0.08], Wm: [0.45, 0.48, 0.51], Ky: [1.05, 1.15, 1.25]
    },
    fergana: {
      lat: 40.6, lon: 71.5, hv: 2.0, Dp: 0.99, reported: { mean: '1.72', p25: '1.59', p75: '1.84' },
      E0: [1.40, 1.60, 1.80], lam: [1.55, 1.7256, 1.90], mu: [1.22, 1.36, 1.50],
      SI: [1200, 1450, 1700], Sg: [3000, 4000, 5000], theta: [0.19, 0.21, 0.23], rho: [1400, 1480, 1560],
      I: [0.37, 0.41, 0.45], Ia: [0.10, 0.20, 0.30], da: [0.28, 0.35, 0.42], tau: [0.0, 0.10, 0.20],
      Pa: [0.12, 0.17, 0.22], Pg: [0.06, 0.10, 0.14], Wm: [0.47, 0.50, 0.55], Ky: [1.0, 1.05, 1.15]
    },
    indus: {
      lat: 26.5, lon: 68.5, hv: 2.5, Dp: 0.30, reported: { mean: '0.69', p25: '0.58', p75: '0.80' },
      E0: [1.50, 1.75, 2.00], lam: [1.55, 1.7256, 1.90], mu: [1.22, 1.36, 1.50],
      SI: [150, 528, 907], Sg: [1500, 2250, 3000], theta: [0.20, 0.22, 0.24], rho: [1520, 1600, 1680],
      I: [0.42, 0.47, 0.52], Ia: [0.40, 0.60, 0.80], da: [0.24, 0.29, 0.34], tau: [0.0, 0.0, 0.05],
      Pa: [0.20, 0.35, 0.50], Pg: [0.03, 0.06, 0.09], Wm: [0.38, 0.42, 0.46], Ky: [1.0, 1.05, 1.15]
    },
    nile: {
      lat: 31.1, lon: 31.0, hv: 1.8, Dp: 1.85, reported: { mean: '1.00', p25: '0.89', p75: '1.10' },
      E0: [1.44, 1.565, 1.69], lam: [0.90, 1.0, 1.10], mu: [1.40, 1.56, 1.72],
      SI: [647, 1075, 1500], Sg: [3840, 4480, 5120], theta: [0.22, 0.24, 0.26], rho: [1310, 1380, 1450],
      I: [0.35, 0.39, 0.43], Ia: [0.60, 0.80, 1.00], da: [0.24, 0.29, 0.34], tau: [0.0, 0.0, 0.05],
      Pa: [0.10, 0.15, 0.20], Pg: [0.05, 0.08, 0.12], Wm: [0.43, 0.47, 0.51], Ky: [1.0, 1.05, 1.15]
    }
  };
  Object.keys(DISTRICTS).forEach(function (dk) {
    var d = DISTRICTS[dk];
    Object.keys(SHARED).forEach(function (k) { if (!(k in d)) d[k] = SHARED[k].slice(); });
  });

  var PAPER_N = { hetao: 200000 };
  var PAPER_N_OTHER = 100000;
  var MC_SEED = 1;

  // ---------------------------------------------------------------------
  // Core kernels (scalar, allocation free). Results go into a Float64Array.
  // ---------------------------------------------------------------------
  // layout of the coefficient / solve scratch vector
  var O_M = 0, O_N = 1, O_PHI = 2, O_PSI = 3, O_LAM = 4, O_L = 5, O_SALT = 6, O_W = 7,
    O_DSTAR = 8, O_DEC = 9, O_DKW = 10, O_DC = 11, O_DOPT = 12, O_DHI = 13, O_REG = 14;
  var NOUT = 15;

  function coeffCore(SI, Sg, theta, rho, b, ECp, Ky, f, I, delta, Ia, da, rp, Pa, Pg, tau, eps, Wm, out) {
    var perc = delta * I + da * Ia;
    var lamPerc = perc + rp * Pa;
    var L = f * lamPerc;
    var saltIrr = SI * (I + Ia) - (1 - f) * SI * perc;
    var k = ALPHA * theta / rho;
    var slope = b / (100.0 * Ky);
    out[O_M] = -slope * k * Sg / L;
    out[O_N] = 1 - slope * (k * saltIrr / L + BETA - ECp);
    var w = I * (1 - delta) + Pg + tau * Ia;
    out[O_PHI] = eps / Wm;
    out[O_PSI] = w / Wm;
    out[O_LAM] = lamPerc;
    out[O_L] = L;
    out[O_SALT] = saltIrr;
    out[O_W] = w;
  }

  // depth at which ETg equals et; inf where et <= 0 (or NaN), 0 where et >= lam*E0
  function depthOfEtg(le0, mu, et) {
    var D = et > 0 ? -Math.log(et / le0) / mu : Infinity;
    return nmax(D, 0.0);
  }

  // numpy.maximum / numpy.minimum semantics (NaN propagates)
  function nmax(a, b) { return (a !== a || b !== b) ? NaN : (a >= b ? a : b); }
  function nmin(a, b) { return (a !== a || b !== b) ? NaN : (a <= b ? a : b); }
  function clip01(x) { return x < 0 ? 0.0 : (x > 1 ? 1.0 : x); }   // NaN stays NaN

  // Full closed-form solve for one parameter set; fills out[0..NOUT-1].
  function solveCore(E0, lam, mu, SI, Sg, theta, rho, b, ECp, Ky, f, I, delta, Ia, da, rp, Pa, Pg,
                     tau, eps, Wm, hv, Dp, out) {
    coeffCore(SI, Sg, theta, rho, b, ECp, Ky, f, I, delta, Ia, da, rp, Pa, Pg, tau, eps, Wm, out);
    var M = out[O_M], N = out[O_N], Phi = out[O_PHI], Psi = out[O_PSI];
    var etStar = -0.5 * (N / M + Psi / Phi);                 // Eq. (12)
    var etEc = N > 1 ? (N - 1) / (-M) : -1.0;                // Ks = 1 here; none if N <= 1
    var etKw = Psi < 1 ? (1 - Psi) / Phi : -1.0;             // Kw = 1 here; none if Psi >= 1
    var le0 = lam * E0;
    var Dstar = depthOfEtg(le0, mu, etStar);
    var Dec = depthOfEtg(le0, mu, etEc);
    var Dkw = depthOfEtg(le0, mu, etKw);
    var dc = hv + Dp;
    var mx = nmax(Dstar, Dkw);
    var cand = nmin(mx, Dec);
    var Dopt = nmin(cand, dc);
    var reg = INTERIOR;
    if (Dec <= mx) reg = (Dkw >= Dec) ? PLATEAU : SALINITY;
    if ((Dec > mx) && (Dkw > Dstar)) reg = WATER;
    if (cand >= dc) reg = ECO;
    out[O_DSTAR] = Dstar; out[O_DEC] = Dec; out[O_DKW] = Dkw; out[O_DC] = dc;
    out[O_DOPT] = Dopt;
    out[O_DHI] = reg === PLATEAU ? nmin(Dkw, dc) : Dopt;
    out[O_REG] = reg;
  }

  function P(p, k) { return +p[k]; }

  function coeffsVec(p, out) {
    coeffCore(P(p, 'SI'), P(p, 'Sg'), P(p, 'theta'), P(p, 'rho'), P(p, 'b'), P(p, 'ECp'), P(p, 'Ky'),
      P(p, 'f'), P(p, 'I'), P(p, 'delta'), P(p, 'Ia'), P(p, 'da'), P(p, 'rp'), P(p, 'Pa'), P(p, 'Pg'),
      P(p, 'tau'), P(p, 'eps'), P(p, 'Wm'), out);
    return out;
  }

  function cObj(v) {
    return { M: v[O_M], N: v[O_N], Phi: v[O_PHI], Psi: v[O_PSI], Lam: v[O_LAM], L: v[O_L],
      salt_irr: v[O_SALT], w: v[O_W] };
  }

  // ---------------------------------------------------------------------
  // Public scalar API
  // ---------------------------------------------------------------------
  /** Aggregated coefficients {M, N, Phi, Psi, Lam, L, salt_irr, w}. */
  function coeffs(p) { return cObj(coeffsVec(p, new Float64Array(NOUT))); }

  /** Phreatic ET at depth D (number) or depths (array -> Float64Array). */
  function etg(p, D) {
    var le0 = p.lam * p.E0, mu = p.mu;
    if (typeof D === 'number') return le0 * Math.exp(-mu * D);
    var out = new Float64Array(D.length);
    for (var i = 0; i < D.length; i++) out[i] = le0 * Math.exp(-mu * D[i]);
    return out;
  }

  function stateScalar(p, D, c) {
    var M = c.M, N = c.N, Phi = c.Phi, Psi = c.Psi, mu = +p.mu;
    var et = p.lam * p.E0 * Math.exp(-mu * D);
    var ksLin = M * et + N;
    var kwLin = Phi * et + Psi;
    var Ks = clip01(ksLin), Kw = clip01(kwLin);
    var Y = nmax(1 - p.Ky * (1 - Ks * Kw), 0.0);
    // dimensionless elasticities (x D); zero once a coefficient is capped at one
    var gdeS = ksLin >= 1 - 1e-12 ? 0.0 : (ksLin > 0.02 ? -M * mu * et * D / ksLin : NaN);
    var gdeW = kwLin >= 1 - 1e-12 ? 0.0 : Phi * mu * et * D / kwLin;
    var S = (c.salt_irr + p.Sg * et) / c.L;
    var EC = ALPHA * p.theta * S / p.rho + BETA;
    return { ETg: et, Ks: Ks, Kw: Kw, Y: Y, GDE_S: gdeS, GDE_W: gdeW, S: S, EC: EC,
      Ks_lin: ksLin, Kw_lin: kwLin };
  }

  /**
   * State at depth D. D a number -> object of numbers; D an array (or typed
   * array) -> object of Float64Arrays (for curves). Optional c = coeffs(p).
   */
  function state(p, D, c) {
    c = c || coeffs(p);
    if (typeof D === 'number') return stateScalar(p, D, c);
    var n = D.length, f = ['ETg', 'Ks', 'Kw', 'Y', 'GDE_S', 'GDE_W', 'S', 'EC', 'Ks_lin', 'Kw_lin'];
    var out = {};
    f.forEach(function (k) { out[k] = new Float64Array(n); });
    for (var i = 0; i < n; i++) {
      var s = stateScalar(p, +D[i], c);
      for (var j = 0; j < f.length; j++) out[f[j]][i] = s[f[j]];
    }
    return out;
  }

  /** Closed-form depths, regime and the state at the optimum (scalar parameters). */
  function solve(p) {
    var v = new Float64Array(NOUT);
    solveCore(P(p, 'E0'), P(p, 'lam'), P(p, 'mu'), P(p, 'SI'), P(p, 'Sg'), P(p, 'theta'), P(p, 'rho'),
      P(p, 'b'), P(p, 'ECp'), P(p, 'Ky'), P(p, 'f'), P(p, 'I'), P(p, 'delta'), P(p, 'Ia'), P(p, 'da'),
      P(p, 'rp'), P(p, 'Pa'), P(p, 'Pg'), P(p, 'tau'), P(p, 'eps'), P(p, 'Wm'), P(p, 'hv'), P(p, 'Dp'), v);
    var r = cObj(v);
    r.Dstar = v[O_DSTAR]; r.Dec = v[O_DEC]; r.Dkw = v[O_DKW]; r.dc = v[O_DC];
    r.Dopt = v[O_DOPT]; r.Dhi = v[O_DHI]; r.reg = v[O_REG] | 0;
    var st = stateScalar(p, r.Dopt, r);
    r.Ks = st.Ks; r.Kw = st.Kw; r.Y = st.Y; r.GDE_S = st.GDE_S; r.GDE_W = st.GDE_W;
    r.ETg = st.ETg; r.EC = st.EC;
    r.t_salt = p.theta * Z_ROOT / r.L;
    return r;
  }

  // numpy.arange(start, stop, step) for floats: len = ceil((stop-start)/step),
  // x[0] = start, x[i] = start + i*((start+step)-start)
  function arange(start, stop, step) {
    var len = Math.ceil((stop - start) / step);
    if (!(len > 0)) return new Float64Array(0);
    var out = new Float64Array(len);
    out[0] = start;
    if (len > 1) {
      var d = (start + step) - start;
      out[1] = start + step;
      for (var i = 2; i < len; i++) out[i] = start + i * d;
    }
    return out;
  }

  function nanmaxProp(a) {   // numpy .max(): NaN if any NaN
    var m = -Infinity;
    for (var i = 0; i < a.length; i++) {
      var x = a[i];
      if (x !== x) return NaN;
      if (x > m) m = x;
    }
    return m;
  }

  // relative yield on a depth grid for one parameter row (allocation free)
  function yieldGrid(le0, mu, M, N, Phi, Psi, Ky, Dg, Y) {
    for (var j = 0; j < Dg.length; j++) {
      var et = le0 * Math.exp(-mu * Dg[j]);
      var Ks = clip01(M * et + N), Kw = clip01(Phi * et + Psi);
      var y = 1 - Ky * (1 - Ks * Kw);
      Y[j] = (y !== y) ? NaN : (y >= 0 ? y : 0.0);
    }
  }

  /**
   * Depth ranges over which yield stays within each loss of its maximum (grid search).
   * Returns {bands: {'0.01': [lo, hi], ...}, ymax}; keys are String(loss).
   */
  function bands(p, losses, dMax, step) {
    losses = losses || [0.01, 0.02, 0.05, 0.10];
    step = step || 0.002;
    var dc = p.hv + p.Dp;
    var D = arange(0.0, (dMax || dc) + 1e-9, step);
    var c = coeffsVec(p, new Float64Array(NOUT));
    var Y = new Float64Array(D.length);
    yieldGrid(p.lam * p.E0, +p.mu, c[O_M], c[O_N], c[O_PHI], c[O_PSI], +p.Ky, D, Y);
    var ymax = D.length ? nanmaxProp(Y) : NaN;
    var out = {};
    for (var a = 0; a < losses.length; a++) {
      var x = losses[a], thr = (1 - x) * ymax - 1e-12, lo = NaN, hi = NaN;
      if (ymax > 0) {
        for (var j = 0; j < D.length; j++) if (Y[j] >= thr) { lo = D[j]; break; }
        for (j = D.length - 1; j >= 0; j--) if (Y[j] >= thr) { hi = D[j]; break; }
      }
      out[String(x)] = [lo, hi];
    }
    return { bands: out, ymax: ymax };
  }

  // ---------------------------------------------------------------------
  // Random sampling
  // ---------------------------------------------------------------------
  function makeRng(seed) {
    // splitmix32 -> 4 x 32-bit state for xoshiro128**
    var s = (seed >>> 0) ^ 0x9E3779B9;
    function sm() {
      s = (s + 0x9E3779B9) | 0;
      var z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85EBCA6B);
      z = Math.imul(z ^ (z >>> 13), 0xC2B2AE35);
      return (z ^ (z >>> 16)) >>> 0;
    }
    var a = sm(), b = sm(), c = sm(), d = sm();
    if ((a | b | c | d) === 0) a = 1;
    function next32() {
      var t = b << 9, r = Math.imul(b, 5);
      r = Math.imul((r << 7) | (r >>> 25), 9);
      c ^= a; d ^= b; b ^= c; a ^= d; c ^= t;
      d = (d << 11) | (d >>> 21);
      return r >>> 0;
    }
    return function () {   // uniform double in [0, 1), 53 bits
      return ((next32() >>> 5) * 67108864 + (next32() >>> 6)) / 9007199254740992;
    };
  }

  function triangularInto(rnd, left, mode, right, out) {
    var base = right - left, leftbase = mode - left, ratio = leftbase / base;
    var leftprod = leftbase * base, rightprod = (right - mode) * base;
    for (var i = 0; i < out.length; i++) {
      var U = rnd();
      out[i] = U <= ratio ? left + Math.sqrt(U * leftprod) : right - Math.sqrt((1.0 - U) * rightprod);
    }
  }

  /**
   * Joint triangular sampling. ranges: {key: [lo, mode, hi]}; other keys fixed.
   * Sampled keys become Float64Array(n). The pseudo-key "Itot" (annual irrigation
   * I + Ia) is sampled instead of I and then I = max(Itot - Ia, 0).
   */
  function sample(p, ranges, n, seed) {
    n = n || 20000;
    seed = (seed === undefined || seed === null) ? 1 : seed;
    var rnd = makeRng(seed);
    var q = {};
    Object.keys(p).forEach(function (k) { q[k] = p[k]; });
    Object.keys(ranges).forEach(function (k) {
      var r = ranges[k], lo = r[0], mid = r[1], hi = r[2];
      if (hi > lo) {
        var arr = new Float64Array(n);
        triangularInto(rnd, lo, Math.min(Math.max(mid, lo), hi), hi, arr);
        q[k] = arr;
      }
    });
    if ('Itot' in q) {
      var tot = q.Itot, Ia = q.Ia;
      delete q.Itot;
      var isA = typeof tot !== 'number', isB = typeof Ia !== 'number';
      if (!isA && !isB) {
        q.I = nmax(tot - Ia, 0.0);
      } else {
        var m = isA ? tot.length : Ia.length, I = new Float64Array(m);
        for (var i = 0; i < m; i++) I[i] = nmax((isA ? tot[i] : tot) - (isB ? Ia[i] : Ia), 0.0);
        q.I = I;
      }
    }
    return q;
  }

  // ---------------------------------------------------------------------
  // Many parameter rows (sampled dicts: typed arrays or scalars)
  // ---------------------------------------------------------------------
  function isArr(v) { return v !== null && typeof v === 'object' && typeof v.length === 'number'; }

  function nRows(q) {
    var n = 0, any = false;
    Object.keys(q).forEach(function (k) { if (isArr(q[k])) { any = true; n = Math.max(n, q[k].length); } });
    return any ? n : 1;
  }

  // each PARAM_KEY -> Float64Array (length n, or length 1 for scalars)
  function columns(q) {
    return PARAM_KEYS.map(function (k) {
      var v = q[k];
      if (isArr(v)) return (v instanceof Float64Array) ? v : Float64Array.from(v);
      return Float64Array.of(+v);
    });
  }

  /**
   * Solve every row of a sampled parameter dict. Returns typed arrays
   * {Dopt, reg (Int8Array), Dstar, Dec, Dkw, Dhi, n}.
   */
  function solveMany(q) {
    var n = nRows(q), C = columns(q), v = new Float64Array(NOUT);
    var res = { n: n, Dopt: new Float64Array(n), reg: new Int8Array(n), Dstar: new Float64Array(n),
      Dec: new Float64Array(n), Dkw: new Float64Array(n), Dhi: new Float64Array(n) };
    var s = C.map(function (a) { return a.length > 1 ? 1 : 0; });
    var c0 = C[0], c1 = C[1], c2 = C[2], c3 = C[3], c4 = C[4], c5 = C[5], c6 = C[6], c7 = C[7],
      c8 = C[8], c9 = C[9], c10 = C[10], c11 = C[11], c12 = C[12], c13 = C[13], c14 = C[14],
      c15 = C[15], c16 = C[16], c17 = C[17], c18 = C[18], c19 = C[19], c20 = C[20], c21 = C[21], c22 = C[22];
    var s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3], s4 = s[4], s5 = s[5], s6 = s[6], s7 = s[7],
      s8 = s[8], s9 = s[9], s10 = s[10], s11 = s[11], s12 = s[12], s13 = s[13], s14 = s[14],
      s15 = s[15], s16 = s[16], s17 = s[17], s18 = s[18], s19 = s[19], s20 = s[20], s21 = s[21], s22 = s[22];
    for (var i = 0; i < n; i++) {
      solveCore(c0[i * s0], c1[i * s1], c2[i * s2], c3[i * s3], c4[i * s4], c5[i * s5], c6[i * s6],
        c7[i * s7], c8[i * s8], c9[i * s9], c10[i * s10], c11[i * s11], c12[i * s12], c13[i * s13],
        c14[i * s14], c15[i * s15], c16[i * s16], c17[i * s17], c18[i * s18], c19[i * s19],
        c20[i * s20], c21[i * s21], c22[i * s22], v);
      res.Dopt[i] = v[O_DOPT]; res.reg[i] = v[O_REG]; res.Dstar[i] = v[O_DSTAR];
      res.Dec[i] = v[O_DEC]; res.Dkw[i] = v[O_DKW]; res.Dhi[i] = v[O_DHI];
    }
    return res;
  }

  // numpy pairwise summation (as used by add.reduce on contiguous float64)
  function pairwise(a, i0, n) {
    var res, i;
    if (n < 8) {
      res = -0.0;
      for (i = 0; i < n; i++) res += a[i0 + i];
      return res;
    } else if (n <= 128) {
      var r0 = a[i0], r1 = a[i0 + 1], r2 = a[i0 + 2], r3 = a[i0 + 3],
        r4 = a[i0 + 4], r5 = a[i0 + 5], r6 = a[i0 + 6], r7 = a[i0 + 7];
      var lim = n - (n % 8);
      for (i = 8; i < lim; i += 8) {
        r0 += a[i0 + i]; r1 += a[i0 + i + 1]; r2 += a[i0 + i + 2]; r3 += a[i0 + i + 3];
        r4 += a[i0 + i + 4]; r5 += a[i0 + i + 5]; r6 += a[i0 + i + 6]; r7 += a[i0 + i + 7];
      }
      res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
      for (; i < n; i++) res += a[i0 + i];
      return res;
    }
    var n2 = Math.floor(n / 2);
    n2 -= n2 % 8;
    return pairwise(a, i0, n2) + pairwise(a, i0 + n2, n - n2);
  }

  function mean(a) {
    var n = a.length;
    if (!n) return NaN;
    return (a[0] + pairwise(a, 1, n - 1)) / n;
  }

  // numpy.quantile, method='linear', on an already sorted array (NaN sorted last)
  function quantileSorted(s, q) {
    var n = s.length;
    if (!n) return NaN;
    if (s[n - 1] !== s[n - 1]) return NaN;
    var vi = (n - 1) * q;
    if (vi >= n - 1) return s[n - 1];
    var lo = Math.floor(vi), t = vi - lo, a = s[lo], b = s[lo + 1], d = b - a;
    return t >= 0.5 ? b - d * (1 - t) : a + d * t;
  }

  function quantile(values, q) {
    var s = Float64Array.from(values).sort();
    return quantileSorted(s, q);
  }

  /**
   * Mean, P25, P75 of D_opt and the shares (%) of the optimum at D*, D_EC'
   * (incl. the no-loss plateau), D_Kw and dc.
   */
  function summary(mc) {
    var D = mc.Dopt, reg = mc.reg, n = D.length;
    var s = Float64Array.from(D).sort();
    var cnt = [0, 0, 0, 0, 0];
    for (var i = 0; i < n; i++) cnt[reg[i]]++;
    var share = function (k) { return 100.0 * (k / n); };
    return { mean: mean(D), p25: quantileSorted(s, 0.25), p75: quantileSorted(s, 0.75),
      at_star: share(cnt[INTERIOR]), at_ec: share(cnt[SALINITY] + cnt[PLATEAU]),
      at_kw: share(cnt[WATER]), at_dc: share(cnt[ECO]) };
  }

  /**
   * Depths that keep the yield loss within x of each combination's own maximum
   * in at least the given share of the sampled combinations (first m rows).
   * Returns {'0.05': [lo, hi], '0.1': [lo, hi]} (keys String(loss)).
   */
  function coverageBands(q, losses, levels, m, step, dMin) {
    losses = losses || [0.05, 0.10];
    levels = levels || [0.80, 0.90];
    m = m || 40000;
    step = step || 0.005;
    dMin = (dMin === undefined || dMin === null) ? 0.5 : dMin;
    var n = Math.min(nRows(q), m);
    // dc = mean(hv + Dp)
    var hv = q.hv, Dp = q.Dp, dc;
    if (isArr(hv) || isArr(Dp)) {
      var len = Math.max(isArr(hv) ? hv.length : 1, isArr(Dp) ? Dp.length : 1), tmp = new Float64Array(len);
      for (var t = 0; t < len; t++) tmp[t] = (isArr(hv) ? hv[t] : hv) + (isArr(Dp) ? Dp[t] : Dp);
      dc = mean(tmp);
    } else {
      dc = hv + Dp;
    }
    var Dg = arange(dMin, dc + 1e-9, step), G = Dg.length, nl = losses.length;
    var cover = [], a, j;
    for (a = 0; a < nl; a++) cover.push(new Int32Array(G));   // counts (exact integers)
    var C = columns(q), v = new Float64Array(NOUT), Y = new Float64Array(G);
    var IDX = {};
    PARAM_KEYS.forEach(function (k, i) { IDX[k] = i; });
    // per-key column and stride (0 for scalars) for the row loop
    function col(k) { return C[IDX[k]]; }
    function str(k) { return C[IDX[k]].length > 1 ? 1 : 0; }
    var cSI = col('SI'), cSg = col('Sg'), cTh = col('theta'), cRho = col('rho'), cB = col('b'), cEC = col('ECp'),
      cKy = col('Ky'), cF = col('f'), cI = col('I'), cDe = col('delta'), cIa = col('Ia'), cDa = col('da'),
      cRp = col('rp'), cPa = col('Pa'), cPg = col('Pg'), cTau = col('tau'), cEps = col('eps'), cWm = col('Wm'),
      cLam = col('lam'), cE0 = col('E0'), cMu = col('mu');
    var sSI = str('SI'), sSg = str('Sg'), sTh = str('theta'), sRho = str('rho'), sB = str('b'), sEC = str('ECp'),
      sKy = str('Ky'), sF = str('f'), sI = str('I'), sDe = str('delta'), sIa = str('Ia'), sDa = str('da'),
      sRp = str('rp'), sPa = str('Pa'), sPg = str('Pg'), sTau = str('tau'), sEps = str('eps'), sWm = str('Wm'),
      sLam = str('lam'), sE0 = str('E0'), sMu = str('mu');
    if (G > 0) {
      for (var i = 0; i < n; i++) {
        var Ky = cKy[i * sKy];
        coeffCore(cSI[i * sSI], cSg[i * sSg], cTh[i * sTh], cRho[i * sRho], cB[i * sB], cEC[i * sEC], Ky,
          cF[i * sF], cI[i * sI], cDe[i * sDe], cIa[i * sIa], cDa[i * sDa], cRp[i * sRp], cPa[i * sPa],
          cPg[i * sPg], cTau[i * sTau], cEps[i * sEps], cWm[i * sWm], v);
        yieldGrid(cLam[i * sLam] * cE0[i * sE0], cMu[i * sMu], v[O_M], v[O_N], v[O_PHI], v[O_PSI], Ky, Dg, Y);
        var Ym = nanmaxProp(Y);
        for (a = 0; a < nl; a++) {
          var thr = (1 - losses[a]) * Ym - 1e-12, cnt = cover[a];
          for (j = 0; j < G; j++) if (Y[j] >= thr) cnt[j]++;
        }
      }
    }
    var out = {};
    for (a = 0; a < nl; a++) {
      var lo = NaN, hi = NaN, lev = levels[a], cv = cover[a];
      for (j = 0; j < G; j++) {
        if (cv[j] / n >= lev) { if (lo !== lo) lo = Dg[j]; hi = Dg[j]; }
      }
      out[String(losses[a])] = [lo, hi];
    }
    return out;
  }

  // ---------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------
  /** Round a depth band outward to 0.01 m (lower end down, upper end up). */
  function roundOut(lo, hi) {
    if (!(isFinite(lo) && isFinite(hi))) return [lo, hi];
    return [Math.floor(lo * 100 + 1e-6) / 100, Math.ceil(hi * 100 - 1e-6) / 100];
  }

  /** Value of a sampled key at parameter set p (handles the pseudo-key Itot). */
  function currentValue(p, key) { return key === 'Itot' ? p.I + p.Ia : p[key]; }

  function relativeRanges(p, rel, keys) {
    keys = keys || PARAM_KEYS.filter(function (k) { return k !== 'hv' && k !== 'Dp'; });
    var out = {};
    keys.forEach(function (k) {
      if (p[k] !== 0) out[k] = [p[k] * (1 - rel), p[k], p[k] * (1 + rel)];
    });
    return out;
  }

  // ---------------------------------------------------------------------
  // Crops (same data as ogd_model.CROPS): EC' (dS/m) and b (% per dS/m) from
  // FAO-56 Table 23 (= FAO-29 Table 4), seasonal Ky from FAO-56 Table 24.
  // ---------------------------------------------------------------------
  var CROPS = {
    spring_wheat: { ECp: 6.0, b: 7.1, Ky: 1.15 },
    winter_wheat: { ECp: 6.0, b: 7.1, Ky: 1.05 },
    maize: { ECp: 1.7, b: 12.0, Ky: 1.25 },
    cotton: { ECp: 7.7, b: 5.2, Ky: 0.85 },
    sugar_beet: { ECp: 7.0, b: 5.9, Ky: 1.0 },
    sorghum: { ECp: 6.8, b: 16.0, Ky: 0.9 },
    soybean: { ECp: 5.0, b: 20.0, Ky: 0.85 },
    alfalfa: { ECp: 2.0, b: 7.3, Ky: 1.1 },
    potato: { ECp: 1.7, b: 12.0, Ky: 1.1 },
    sugarcane: { ECp: 1.7, b: 5.9, Ky: 1.2 }
  };

  /** First crop whose EC', b and Ky all equal those of p (within 1e-9), else null. */
  function cropOf(p) {
    var keys = Object.keys(CROPS);
    for (var i = 0; i < keys.length; i++) {
      var c = CROPS[keys[i]];
      if (Math.abs(+p.ECp - c.ECp) <= 1e-9 && Math.abs(+p.b - c.b) <= 1e-9 && Math.abs(+p.Ky - c.Ky) <= 1e-9) return keys[i];
    }
    return null;
  }

  function districtParams(key) {
    var d = DISTRICTS[key], out = {};
    PARAM_KEYS.forEach(function (k) { out[k] = Array.isArray(d[k]) ? d[k][1] : d[k]; });
    return out;
  }

  function districtRanges(key) {
    var d = DISTRICTS[key], out = {};
    PARAM_KEYS.concat(['Itot']).forEach(function (k) { if (Array.isArray(d[k])) out[k] = d[k].slice(); });
    return out;
  }

  /**
   * Equal-width histogram with numpy.histogram(np.clip(values, lo, hi), nbins, (lo, hi))
   * semantics (values are clipped to [lo, hi] first; NaN ignored; last bin closed).
   * Returns {lo, hi, nbins, counts: number[], edges: number[]}.
   */
  function histogram(values, lo, hi, nbins) {
    nbins = nbins || 60;
    var first = lo, last = hi;
    if (first === last) { first -= 0.5; last += 0.5; }
    var edges = new Array(nbins + 1), step = (last - first) / nbins;
    for (var e = 0; e <= nbins; e++) edges[e] = e * step + first;
    edges[nbins] = last;
    var norm = nbins / (last - first), counts = new Array(nbins).fill(0);
    for (var i = 0; i < values.length; i++) {
      var x = values[i];
      if (x !== x) continue;
      x = x < lo ? lo : (x > hi ? hi : x);            // np.clip(values, lo, hi)
      if (!(x >= first && x <= last)) continue;
      var k = Math.trunc((x - first) * norm);
      if (k === nbins) k -= 1;
      if (x < edges[k]) k -= 1;
      if (x >= edges[k + 1] && k !== nbins - 1) k += 1;
      counts[k]++;
    }
    return { lo: lo, hi: hi, nbins: nbins, counts: counts, edges: edges };
  }

  return {
    ALPHA: ALPHA, BETA: BETA, Z_ROOT: Z_ROOT, PARAM_KEYS: PARAM_KEYS,
    INTERIOR: INTERIOR, SALINITY: SALINITY, PLATEAU: PLATEAU, WATER: WATER, ECO: ECO,
    DISTRICTS: DISTRICTS, PAPER_N: PAPER_N, PAPER_N_OTHER: PAPER_N_OTHER, MC_SEED: MC_SEED,
    coeffs: coeffs, etg: etg, solve: solve, state: state, bands: bands,
    sample: sample, solveMany: solveMany, summary: summary, coverageBands: coverageBands,
    roundOut: roundOut, currentValue: currentValue, relativeRanges: relativeRanges,
    districtParams: districtParams, districtRanges: districtRanges, histogram: histogram,
    CROPS: CROPS, cropOf: cropOf,
    // low-level helpers (exposed for tests and for the UI)
    arange: arange, mean: mean, quantile: quantile, makeRng: makeRng
  };
});
