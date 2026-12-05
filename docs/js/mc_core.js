/*
 * Joint-sampling run used by the "Parameter effects" tab, the same calls as
 * mc_run() in cal_H_app.py:
 *   q = sample(P, ranges, n, MC_SEED); mc = solve(q); summary(mc); coverage_bands(q)
 * plus a histogram of clip(D_opt, 0, dc). cal_H_app.py lets Plotly bin the data
 * (nbinsx=60 over the range of the data), so live runs bin over [min, max] of the
 * clipped sample with a "nice" bin width (1, 2 or 5 x 10^k, at least range/60),
 * close to Plotly's autobin. The precomputed paper runs in data/precomputed.json
 * use 60 equal bins on [0, dc]; for the five presets both give similar bin widths.
 * Loaded by the page (main-thread fallback) and by js/mc_worker.js. Needs OGD (model.js).
 */
(function (root) {
  'use strict';
  var NBINS = 60;

  function niceSize(raw) {
    if (!(raw > 0) || !isFinite(raw)) return 0.01;
    var p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
    var f = m <= 1 ? 1 : (m <= 2 ? 2 : (m <= 5 ? 5 : 10));
    return f * p;
  }

  function dataHist(OGD, Dopt, dc) {
    var n = Dopt.length, v = new Float64Array(n), mn = Infinity, mx = -Infinity;
    for (var i = 0; i < n; i++) {
      var x = Dopt[i];
      if (x === x) x = x < 0 ? 0 : (x > dc ? dc : x);   // np.clip(Dopt, 0, dc)
      v[i] = x;
      if (x < mn) mn = x;
      if (x > mx) mx = x;
    }
    if (!(mx >= mn) || !isFinite(mn) || !isFinite(mx)) {
      return { lo: 0, hi: dc, nbins: NBINS, counts: new Array(NBINS).fill(0) };
    }
    var size = niceSize((mx - mn) / NBINS);
    var start = Math.floor(mn / size) * size;
    if (start > mn) start -= size;
    var nb = Math.max(1, Math.ceil((mx - start) / size));
    while (start + nb * size < mx) nb++;
    var hi = start + nb * size;
    return { lo: start, hi: hi, nbins: nb, counts: OGD.histogram(v, start, hi, nb).counts };
  }

  function runMC(OGD, P, ranges, n, seed) {
    var q = OGD.sample(P, ranges, n, seed);
    var mc = OGD.solveMany(q);
    return {
      summary: OGD.summary(mc),
      coverage: OGD.coverageBands(q),
      hist: dataHist(OGD, mc.Dopt, P.hv + P.Dp)
    };
  }
  root.OGD_runMC = runMC;
  root.OGD_dataHist = dataHist;
})(typeof self !== 'undefined' ? self : this);
