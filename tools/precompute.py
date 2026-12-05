# -*- coding: utf-8 -*-
"""Precompute the paper's Monte Carlo results for the static site (docs/data/precomputed.json).

For every district preset in ogd_model.DISTRICTS this runs exactly what the Streamlit app
(cal_H_app.py) runs in "paper ranges" mode with the paper sample size:

    q  = ogd_model.sample(district_params(k), district_ranges(k), n=PAPER_N, seed=MC_SEED)
    mc = ogd_model.solve(q)
    ogd_model.summary(mc), ogd_model.coverage_bands(q)

and stores the results so that the browser page reproduces the paper (numpy streams)
exactly whenever the preset is unmodified. Any other setting is computed live in JS.

JSON layout (per district key):
    params   central parameter values (district_params)
    ranges   {key: [lo, mode, hi]} triangular ranges (district_ranges, incl. pseudo-key Itot)
    n, seed  sample size and seed
    summary  {mean, p25, p75, at_star, at_ec, at_kw, at_dc}            (raw floats)
    coverage {"0.05": [lo, hi], "0.1": [lo, hi]}                         (raw, not round_out)
    hist     {lo: 0, hi: dc, nbins: 60, counts: [...]} of clip(Dopt, 0, dc), numpy.histogram
             edges (equal width, last bin closed on the right)
    central  {Dopt, Dhi, reg, dc, Dstar, Dec, Dkw} of the central parameter set

Floats are written with Python's shortest round-trip repr (no rounding at all): every value
that is shown on the page at 2 decimals (summary, coverage, central depths) must not be
perturbed, and the file is small anyway. Non-finite floats are written as the strings
"Infinity", "-Infinity" or "NaN" (Number(s) in JS restores them).

Usage:  python tools/precompute.py            (from the repository root or anywhere)
"""
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import ogd_model as om  # noqa: E402

OUT = os.path.join(ROOT, "docs", "data", "precomputed.json")
NBINS = 60


def num(x):
    """Plain JSON-safe number (non-finite -> string)."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def district_entry(key):
    p = om.district_params(key)
    ranges = om.district_ranges(key)
    n = om.PAPER_N.get(key, om.PAPER_N_OTHER)
    seed = om.MC_SEED

    q = om.sample(p, ranges, n=n, seed=seed)
    mc = om.solve(q)
    sm = om.summary(mc)
    cov = om.coverage_bands(q)

    r = om.solve(p)
    dc = float(r["dc"])
    counts, edges = np.histogram(np.clip(mc["Dopt"], 0, dc), bins=NBINS, range=(0.0, dc))
    assert counts.sum() == n

    return dict(
        params={k: num(v) for k, v in p.items()},
        ranges={k: [num(v) for v in t] for k, t in ranges.items()},
        n=n,
        seed=seed,
        summary={k: num(v) for k, v in sm.items()},
        coverage={"0.05": [num(v) for v in cov[0.05]], "0.1": [num(v) for v in cov[0.10]]},
        hist=dict(lo=0.0, hi=dc, nbins=NBINS, counts=[int(c) for c in counts]),
        central=dict(Dopt=num(r["Dopt"]), Dhi=num(r["Dhi"]), reg=int(r["reg"]), dc=dc,
                     Dstar=num(r["Dstar"]), Dec=num(r["Dec"]), Dkw=num(r["Dkw"])),
    )


def main():
    t0 = time.time()
    out = {}
    for key in om.DISTRICTS:
        out[key] = district_entry(key)
        sm, cov = out[key]["summary"], out[key]["coverage"]
        c5 = om.round_out(*cov["0.05"])
        c10 = om.round_out(*cov["0.1"])
        print(f"{key:12s} n={out[key]['n']:6d}  mean {sm['mean']:.2f}  P25-P75 {sm['p25']:.2f}-{sm['p75']:.2f}  "
              f"D*/DEC'/DKw/dc {sm['at_star']:.0f}/{sm['at_ec']:.0f}/{sm['at_kw']:.0f}/{sm['at_dc']:.0f}%  "
              f"cov5 {c5[0]:.2f}-{c5[1]:.2f}  cov10 {c10[0]:.2f}-{c10[1]:.2f}  "
              f"(reported {om.DISTRICTS[key]['reported']['mean']} / "
              f"{om.DISTRICTS[key]['reported']['p25']}-{om.DISTRICTS[key]['reported']['p75']})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"), allow_nan=False)
        fh.write("\n")
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes) in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
