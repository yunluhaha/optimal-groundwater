# -*- coding: utf-8 -*-
"""Write tools/parity_cases.json: Python reference outputs of ogd_model.py for the
JavaScript port docs/js/model.js (checked by tools/parity_test.js).

Contents
  constants  ALPHA, BETA, Z_ROOT, PARAM_KEYS, regime codes, PAPER_N, DISTRICTS,
             district_params / district_ranges / relative_ranges per district
  cases      >= 400 parameter sets (four presets, preset perturbations, random sets
             over the calculator's input ranges, and edge cases) with solve(), bands()
             (step 0.002 and 0.001, and one d_max case) and state() at several depths
  mc         sampled parameter arrays (numpy, seed 1) for each preset and for a
             relative-range case, with summary(), coverage_bands() and the histogram
             of clip(D_opt, 0, dc) (60 bins on [0, dc])
  misc       round_out and quantile spot checks

JSON cannot hold inf/nan, so they are written as the strings "Infinity",
"-Infinity" and "NaN". Floats are written with repr, i.e. exactly.

Usage:  python tools/parity_cases.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import ogd_model as om  # noqa: E402

OUT = os.path.join(HERE, "parity_cases.json")

# calculator input ranges (cal_H_app.py PARAMS: min, max)
UI = dict(E0=(0.3, 3.5), lam=(0.2, 4.0), mu=(0.3, 4.0), theta=(0.05, 0.60), rho=(1000.0, 2000.0),
          SI=(50.0, 5000.0), Sg=(200.0, 40000.0), f=(0.05, 1.0), I=(0.0, 1.5), delta=(0.0, 0.9),
          Ia=(0.0, 2.0), da=(0.0, 0.9), tau=(0.0, 1.0), Pa=(0.0, 1.5), rp=(0.0, 0.8), Pg=(0.0, 1.0),
          Ky=(0.2, 2.0), b=(0.5, 30.0), ECp=(0.5, 15.0), Wm=(0.1, 1.5), eps=(0.05, 1.0),
          hv=(0.1, 10.0), Dp=(0.0, 5.0))
LOG_KEYS = {"SI", "Sg", "mu", "lam"}


def enc(x):
    """Recursively convert to JSON-safe objects (inf/nan -> strings)."""
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [enc(v) for v in x]
    if isinstance(x, np.ndarray):
        return [enc(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "NaN"
        if math.isinf(x):
            return "Infinity" if x > 0 else "-Infinity"
        return x
    return x


def f64(p):
    return {k: np.float64(v) for k, v in p.items()}


def random_case(rng):
    p = {}
    for k in om.PARAM_KEYS:
        lo, hi = UI[k]
        if k in LOG_KEYS:
            p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            p[k] = float(rng.uniform(lo, hi))
    return p


def perturbed_preset(rng, key, rel):
    p = om.district_params(key)
    return {k: float(v * (1 + rng.uniform(-rel, rel))) for k, v in p.items()}


def edge_cases():
    base = om.district_params("hetao")
    out = []

    def mod(name, **kw):
        p = dict(base)
        p.update(kw)
        out.append((name, p))

    mod("N<=1 (high threshold)", ECp=15.0)
    mod("N<=1, tolerant", ECp=14.0, b=0.5)
    mod("Psi>=1 (wet season)", Pg=0.6)
    mod("Psi=1 exactly", I=0.25, delta=0.0, Pg=0.48 - 0.25 - 0.4 * 0.15, Wm=0.48)
    mod("N<=1 and Psi>=1", ECp=15.0, Pg=0.8)
    mod("very deep dc", hv=10.0, Dp=5.0)
    mod("very shallow dc", hv=0.1, Dp=0.0)
    mod("dc tiny", hv=0.1, Dp=0.01)
    mod("zero yield", Ky=2.0, b=30.0, Sg=40000.0, Wm=1.5, eps=0.05)
    mod("zero yield 2", Ky=2.0, Wm=1.5, I=0.0, Pg=0.0, tau=0.0, eps=0.05)
    mod("Ia=0", Ia=0.0)
    mod("tau=0", tau=0.0)
    mod("Ia=0 tau=0 da=0", Ia=0.0, tau=0.0, da=0.0)
    mod("Sg tiny", Sg=200.0)
    mod("Sg=0", Sg=0.0)
    mod("SI=0", SI=0.0)
    mod("I=0", I=0.0)
    mod("delta=0", delta=0.0)
    mod("rp=0 Pa=0", rp=0.0, Pa=0.0)
    mod("f=1", f=1.0)
    mod("f small", f=0.05)
    mod("mu small", mu=0.3)
    mod("mu large", mu=4.0)
    mod("lam large", lam=4.0, E0=3.5)
    mod("lam small", lam=0.2, E0=0.3)
    mod("Ky small", Ky=0.2)
    mod("salty", SI=5000.0, Sg=40000.0)
    mod("fresh", SI=50.0, Sg=200.0)
    mod("water-limited", Pg=0.0, I=0.05, Ia=0.0, Wm=1.2)
    mod("plateau-ish", ECp=9.0, Pg=0.15)
    mod("eps=1", eps=1.0)
    mod("Wm min", Wm=0.1)
    mod("all irrigation zero (L=0)", I=0.0, Ia=0.0, Pa=0.0)
    mod("rp=0 I=0 Ia=0", I=0.0, Ia=0.0, rp=0.0)
    mod("Dp=0", Dp=0.0)
    mod("theta large", theta=0.6, rho=1000.0)
    return out


def bands_entry(p, **kw):
    b, ymax = om.bands(p, **kw)
    return dict(bands={str(k): list(v) for k, v in b.items()}, ymax=ymax)


def state_entry(p, D):
    s = om.state(p, D)
    return {k: float(np.asarray(v)) for k, v in s.items()}


def solve_entry(p):
    r = om.solve(p)
    return {k: (int(np.asarray(v)) if k == "reg" else float(np.asarray(v))) for k, v in r.items()}


def case_record(name, p):
    p = f64(p)
    sol = solve_entry(p)
    depths = [0.0, 0.3, 1.0, 1.7, 3.0, float(p["hv"] + p["Dp"])]
    if np.isfinite(sol["Dopt"]):
        depths.append(sol["Dopt"])
    for k in ("Dstar", "Dec", "Dkw"):
        if np.isfinite(sol[k]) and sol[k] < 20:
            depths.append(sol[k])
    rec = dict(name=name, p={k: float(v) for k, v in p.items()}, solve=sol,
               coeffs={k: float(v) for k, v in om.coeffs(p).items()},
               etg=[float(om.etg(p, d)) for d in depths],
               bands=bands_entry(p), bands_001=bands_entry(p, step=0.001),
               states=[dict(D=d, s=state_entry(p, d)) for d in depths])
    return rec


def mc_record(name, p, ranges, n):
    q = om.sample(p, ranges, n=n, seed=om.MC_SEED)
    s = om.solve(q)
    sm = om.summary(s)
    cov = om.coverage_bands(q)
    dc = float(np.mean(q["hv"] + q["Dp"]))
    counts, _ = np.histogram(np.clip(s["Dopt"], 0, dc), bins=60, range=(0, dc))
    cov_small = om.coverage_bands(q, losses=(0.01, 0.05, 0.10), levels=(0.5, 0.8, 0.9), m=700, step=0.01, d_min=0.0)
    qq = {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in q.items()}
    return dict(name=name, q=qq, n=n,
                solve={k: np.asarray(s[k]).tolist() for k in ("Dopt", "reg", "Dstar", "Dec", "Dkw", "Dhi")},
                summary=sm, coverage={str(k): list(v) for k, v in cov.items()},
                coverage_small={str(k): list(v) for k, v in cov_small.items()},
                hist=dict(lo=0.0, hi=dc, nbins=60, counts=counts.tolist()))


def main():
    np.seterr(all="ignore")
    rng = np.random.default_rng(20261205)
    cases = []
    for k in om.DISTRICTS:
        cases.append(case_record("preset:" + k, om.district_params(k)))
    for k in om.DISTRICTS:
        for _ in range(16):
            cases.append(case_record("perturbed:" + k, perturbed_preset(rng, k, 0.3)))
    for name, p in edge_cases():
        cases.append(case_record("edge:" + name, p))
    for i in range(300):
        cases.append(case_record("random:%d" % i, random_case(rng)))
    # random sets with a narrow dc band and moderate parameters (many regimes near switch points)
    for i in range(60):
        p = perturbed_preset(rng, list(om.DISTRICTS)[i % len(om.DISTRICTS)], 0.6)
        p["ECp"] = float(rng.uniform(3, 12))
        p["Pg"] = float(rng.uniform(0, 0.4))
        cases.append(case_record("mixed:%d" % i, p))

    # one d_max case
    dmax = bands_entry(f64(om.district_params("hetao")), d_max=2.0, losses=(0.01, 0.05))

    mc = []
    for k in om.DISTRICTS:
        p = om.district_params(k)
        mc.append(mc_record("paper:" + k, p, om.district_ranges(k), 1500))
    p = om.district_params("fergana")
    mc.append(mc_record("rel20:fergana", p, om.relative_ranges(p, 0.20), 1200))
    p = om.district_params("indus")
    mc.append(mc_record("rel30:indus", p, om.relative_ranges(p, 0.30), 1000))

    consts = dict(
        ALPHA=om.ALPHA, BETA=om.BETA, Z_ROOT=om.Z_ROOT, PARAM_KEYS=list(om.PARAM_KEYS),
        regimes=dict(INTERIOR=om.INTERIOR, SALINITY=om.SALINITY, PLATEAU=om.PLATEAU, WATER=om.WATER, ECO=om.ECO),
        PAPER_N=om.PAPER_N, PAPER_N_OTHER=om.PAPER_N_OTHER, MC_SEED=om.MC_SEED,
        DISTRICTS=om.DISTRICTS,
        district_params={k: om.district_params(k) for k in om.DISTRICTS},
        district_ranges={k: om.district_ranges(k) for k in om.DISTRICTS},
        relative_ranges={k: om.relative_ranges(om.district_params(k), 0.15) for k in om.DISTRICTS},
        current_value_Itot=float(om.current_value(om.district_params("hetao"), "Itot")),
    )

    ro_in = [(1.3512, 1.5601), (1.35, 1.56), (0.0, 2.0), (1.349999999, 1.560000001), (0.12345, 3.2799)]
    misc = dict(
        round_out=[dict(i=list(a), o=list(om.round_out(*a))) for a in ro_in],
        quantile=[dict(x=x, q=q, v=float(np.quantile(np.asarray(x), q)))
                  for x in ([3.0, 1.0, 2.0], [0.5, 0.1, 0.9, 0.3, 0.7, 0.2], list(rng.normal(1.5, 0.3, 101)), [2.0])
                  for q in (0.25, 0.5, 0.75)],
        histogram=[dict(x=x, lo=lo, hi=hi, nbins=nb,
                        counts=np.histogram(np.clip(np.asarray(x), lo, hi), bins=nb, range=(lo, hi))[0].tolist())
                   for x, lo, hi, nb in ([list(rng.uniform(-0.5, 3.5, 2000)), 0.0, 3.28, 60],
                                         [[0.0, 0.1, 0.2, 0.3, 1.0, 1.0], 0.0, 1.0, 10],
                                         [list(np.arange(0, 3.28, 0.0547)), 0.0, 3.28, 60])],
    )

    data = dict(numpy=np.__version__, constants=consts, cases=cases, bands_dmax=dmax, mc=mc, misc=misc)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(enc(data), fh, ensure_ascii=False, separators=(",", ":"))
    print("wrote %s: %d cases, %d mc sets (%.1f MB)" % (OUT, len(cases), len(mc), os.path.getsize(OUT) / 1e6))


if __name__ == "__main__":
    main()
