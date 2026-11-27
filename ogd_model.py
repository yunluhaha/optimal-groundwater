# -*- coding: utf-8 -*-
"""Closed-form optimal groundwater depth (Ma, Zhu & Cai, revised manuscript, Nov 2026).

Steady-state, one-dimensional root-zone model:

  Phreatic ET          ETg(D) = lam * E0 * exp(-mu * D)                      (5)
  Salinity coefficient Ks = min(1, M * ETg + N)                              (14)
  Water coefficient    Kw = min(1, Phi * ETg + Psi)                          (15)
  Relative yield       Y/Ym = 1 - Ky * (1 - Ks * Kw)                          (2)

  Lam = delta*I + da*Ia + rp*Pa         annual percolation below the root zone
  M   = -(b / 100Ky) * (alpha*theta/rho) * Sg / (f*Lam)
  N   = 1 - (b / 100Ky) * [(alpha*theta/rho) * SI*((I+Ia) - (1-f)*(delta*I+da*Ia)) / (f*Lam) + beta - EC']
  Phi = eps / Wm
  Psi = (I*(1-delta) + Pg + tau*Ia) / Wm

  Interior optimum (GDE_W = GDE_S)  D*    = -(1/mu) ln[ -(N/M + Psi/Phi) / (2 lam E0) ]   (13)
  Salinity stops reducing yield     D_EC' = (1/mu) ln[ lam E0 M / (1 - N) ]              (15a)
  Water requirement just met        D_Kw  = (1/mu) ln[ lam E0 Phi / (1 - Psi) ]          (15a)
  Optimal depth                     D_opt = min{ max(D*, D_Kw), D_EC', dc }               (15b)

All depths in m, salinity in mg/L. Functions accept scalars or numpy arrays.
"""
import numpy as np

ALPHA, BETA = 2.156, 0.616     # ECe = ALPHA * theta * S / rho + BETA
Z_ROOT = 1.0                   # root-zone thickness (m), only used for the salt time constant

PARAM_KEYS = ("E0", "lam", "mu", "SI", "Sg", "theta", "rho", "b", "ECp", "Ky", "f",
              "I", "delta", "Ia", "da", "rp", "Pa", "Pg", "tau", "eps", "Wm", "hv", "Dp")

# Regime codes
INTERIOR, SALINITY, PLATEAU, WATER, ECO = 0, 1, 2, 3, 4


def coeffs(p):
    """Aggregated coefficients M, N, Phi, Psi and the annual percolation Lam."""
    perc = p["delta"] * p["I"] + p["da"] * p["Ia"]
    lam_perc = perc + p["rp"] * p["Pa"]
    L = p["f"] * lam_perc
    salt_irr = p["SI"] * (p["I"] + p["Ia"]) - (1 - p["f"]) * p["SI"] * perc
    k = ALPHA * p["theta"] / p["rho"]
    slope = p["b"] / (100.0 * p["Ky"])
    M = -slope * k * p["Sg"] / L
    N = 1 - slope * (k * salt_irr / L + BETA - p["ECp"])
    w = p["I"] * (1 - p["delta"]) + p["Pg"] + p["tau"] * p["Ia"]
    Phi = p["eps"] / p["Wm"]
    Psi = w / p["Wm"]
    return dict(M=M, N=N, Phi=Phi, Psi=Psi, Lam=lam_perc, L=L, salt_irr=salt_irr, w=w)


def etg(p, D):
    return p["lam"] * p["E0"] * np.exp(-p["mu"] * D)


def _depth_of_etg(p, et):
    """Depth at which ETg equals et; inf where et <= 0, 0 where et >= lam*E0."""
    le0 = p["lam"] * p["E0"]
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(et > 0, et, 1.0)
        D = np.where(et > 0, -np.log(safe / le0) / p["mu"], np.inf)
    return np.maximum(D, 0.0)


def solve(p):
    """Closed-form depths, regime and the state at the optimum."""
    c = coeffs(p)
    M, N, Phi, Psi = c["M"], c["N"], c["Phi"], c["Psi"]
    with np.errstate(divide="ignore", invalid="ignore"):
        et_star = -0.5 * (N / M + Psi / Phi)                  # Eq. (12)
        et_ec = np.where(N > 1, (N - 1) / (-M), -1.0)         # Ks = 1 here; none if N <= 1
        et_kw = np.where(Psi < 1, (1 - Psi) / Phi, -1.0)      # Kw = 1 here; none if Psi >= 1
    Dstar = _depth_of_etg(p, et_star)
    Dec = _depth_of_etg(p, et_ec)
    Dkw = _depth_of_etg(p, et_kw)
    dc = np.asarray(p["hv"] + p["Dp"], float)

    cand = np.minimum(np.maximum(Dstar, Dkw), Dec)
    Dopt = np.minimum(cand, dc)
    reg = np.full(np.shape(Dopt), INTERIOR)
    reg = np.where(Dec <= np.maximum(Dstar, Dkw), np.where(Dkw >= Dec, PLATEAU, SALINITY), reg)
    reg = np.where((Dec > np.maximum(Dstar, Dkw)) & (Dkw > Dstar), WATER, reg)
    reg = np.where(cand >= dc, ECO, reg)
    # upper end of the no-loss interval (only meaningful for PLATEAU)
    Dhi = np.where(reg == PLATEAU, np.minimum(Dkw, dc), Dopt)

    st = state(p, Dopt, c)
    return dict(c, Dstar=Dstar, Dec=Dec, Dkw=Dkw, dc=dc, Dopt=Dopt, Dhi=Dhi, reg=reg,
                Ks=st["Ks"], Kw=st["Kw"], Y=st["Y"], GDE_S=st["GDE_S"], GDE_W=st["GDE_W"],
                ETg=st["ETg"], EC=st["EC"],
                t_salt=p["theta"] * Z_ROOT / c["L"])


def state(p, D, c=None):
    """Coefficients, yield and elasticities at depth(s) D."""
    c = coeffs(p) if c is None else c
    D = np.asarray(D, float)
    et = etg(p, D)
    ks_lin = c["M"] * et + c["N"]
    kw_lin = c["Phi"] * et + c["Psi"]
    Ks = np.clip(ks_lin, 0.0, 1.0)
    Kw = np.clip(kw_lin, 0.0, 1.0)
    Y = np.maximum(1 - p["Ky"] * (1 - Ks * Kw), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # dimensionless elasticities (x D); zero once a coefficient is capped at one
        gde_s = np.where(ks_lin >= 1, 0.0,
                         np.where(ks_lin > 0.02, -c["M"] * p["mu"] * et * D / ks_lin, np.nan))
        gde_w = np.where(kw_lin >= 1, 0.0, c["Phi"] * p["mu"] * et * D / kw_lin)
    S = (c["salt_irr"] + p["Sg"] * et) / c["L"]
    EC = ALPHA * p["theta"] * S / p["rho"] + BETA
    return dict(ETg=et, Ks=Ks, Kw=Kw, Y=Y, GDE_S=gde_s, GDE_W=gde_w, S=S, EC=EC,
                Ks_lin=ks_lin, Kw_lin=kw_lin)


def bands(p, losses=(0.01, 0.02, 0.05, 0.10), d_max=None, step=0.002):
    """Depth ranges over which yield stays within each loss of its maximum (grid search)."""
    dc = float(p["hv"] + p["Dp"])
    D = np.arange(0.0, (d_max or dc) + 1e-9, step)
    Y = state(p, D)["Y"]
    ymax = float(Y.max())
    out = {}
    for x in losses:
        ok = D[Y >= (1 - x) * ymax - 1e-12]
        out[x] = (float(ok.min()), float(ok.max())) if ok.size and ymax > 0 else (np.nan, np.nan)
    return out, ymax


def sample(p, ranges, n=20000, seed=1):
    """Joint triangular sampling. ranges: {key: (lo, mode, hi)}; other keys fixed."""
    rng = np.random.default_rng(seed)
    q = dict(p)
    for k, (lo, mid, hi) in ranges.items():
        if hi > lo:
            q[k] = rng.triangular(lo, min(max(mid, lo), hi), hi, n)
    return q


def relative_ranges(p, rel, keys=None):
    keys = keys or [k for k in PARAM_KEYS if k not in ("hv", "Dp")]
    return {k: (p[k] * (1 - rel), p[k], p[k] * (1 + rel)) for k in keys if p[k] != 0}


# ---------------------------------------------------------------------------
# District presets (revised manuscript, Section 3.1 and Table 2).
# Each entry: central value, or (low, central, high) for the joint sampling.
# Shared wheat / soil-process ranges as in the manuscript sampling.
# ---------------------------------------------------------------------------
_T = lambda lo, mid, hi: (lo, mid, hi)
_SHARED = dict(b=_T(6.4, 7.1, 7.8), ECp=_T(5.5, 6.0, 6.5), f=_T(0.40, 0.50, 0.60),
               delta=_T(0.24, 0.29, 0.34), eps=_T(0.45, 0.50, 0.55), rp=_T(0.05, 0.11, 0.15))

DISTRICTS = {
    "hetao": dict(
        lat=40.8, lon=107.2, hv=1.8, Dp=1.48, reported=dict(dopt="1.50", range="1.21–1.82"),
        E0=_T(1.11, 1.237, 1.36), lam=_T(1.55, 1.7256, 1.90), mu=_T(1.22, 1.3603, 1.50),
        SI=_T(500, 586, 640), Sg=_T(3000, 3800, 4500), theta=_T(0.21, 0.23, 0.25), rho=_T(1400, 1475, 1550),
        I=_T(0.21, 0.25, 0.29), Ia=_T(0.12, 0.15, 0.18), da=_T(0.28, 0.35, 0.42), tau=_T(0.30, 0.40, 0.50),
        Pa=_T(0.12, 0.139, 0.16), Pg=_T(0.03, 0.05, 0.07), Wm=_T(0.45, 0.48, 0.51), Ky=_T(1.05, 1.15, 1.25)),
    "qingtongxia": dict(
        lat=38.2, lon=106.2, hv=1.8, Dp=1.48, reported=dict(dopt="1.15–1.31", range="0.92–1.35"),
        E0=_T(1.20, 1.25, 1.30), lam=_T(1.55, 1.7256, 1.90), mu=_T(1.22, 1.36, 1.50),
        SI=_T(400, 425, 450), Sg=_T(1600, 2250, 2900), theta=_T(0.21, 0.23, 0.25), rho=_T(1400, 1475, 1550),
        I=_T(0.21, 0.25, 0.29), Ia=_T(0.12, 0.15, 0.18), da=_T(0.28, 0.35, 0.42), tau=_T(0.30, 0.40, 0.50),
        Pa=_T(0.15, 0.18, 0.21), Pg=_T(0.04, 0.06, 0.08), Wm=_T(0.45, 0.48, 0.51), Ky=_T(1.05, 1.15, 1.25)),
    "fergana": dict(
        lat=40.6, lon=71.5, hv=2.0, Dp=0.99, reported=dict(dopt="1.71–2.03", range="1.42–2.04"),
        E0=_T(1.40, 1.60, 1.80), lam=_T(1.55, 1.7256, 1.90), mu=_T(1.22, 1.36, 1.50),
        SI=_T(1200, 1450, 1700), Sg=_T(3000, 4000, 5000), theta=_T(0.19, 0.21, 0.23), rho=_T(1400, 1480, 1560),
        I=_T(0.37, 0.413, 0.45), Ia=_T(0.10, 0.20, 0.30), da=_T(0.28, 0.35, 0.42), tau=_T(0.0, 0.10, 0.20),
        Pa=_T(0.12, 0.17, 0.22), Pg=_T(0.06, 0.10, 0.14), Wm=_T(0.47, 0.50, 0.55), Ky=_T(1.0, 1.05, 1.15)),
    "indus": dict(
        lat=26.5, lon=68.5, hv=2.5, Dp=0.30, reported=dict(dopt="0.68–2.80", range="0.41–0.97"),
        E0=_T(1.50, 1.75, 2.00), lam=_T(1.55, 1.7256, 1.90), mu=_T(1.22, 1.36, 1.50),
        SI=_T(150, 528, 907), Sg=_T(1500, 2250, 3000), theta=_T(0.20, 0.22, 0.24), rho=_T(1520, 1600, 1680),
        I=_T(0.42, 0.47, 0.52), Ia=_T(0.40, 0.60, 0.80), da=_T(0.24, 0.29, 0.34), tau=_T(0.0, 0.0, 0.05),
        Pa=_T(0.20, 0.35, 0.50), Pg=_T(0.03, 0.06, 0.09), Wm=_T(0.38, 0.42, 0.46), Ky=_T(1.0, 1.05, 1.15)),
    "nile": dict(
        lat=31.1, lon=31.0, hv=1.8, Dp=1.85, reported=dict(dopt="0.99–1.24", range="0.75–1.27"),
        E0=_T(1.44, 1.565, 1.69), lam=_T(0.90, 1.0, 1.10), mu=_T(1.40, 1.56, 1.72),
        SI=_T(647, 1075, 1500), Sg=_T(3840, 4480, 5120), theta=_T(0.22, 0.24, 0.26), rho=_T(1310, 1380, 1450),
        I=_T(0.35, 0.39, 0.43), Ia=_T(0.60, 0.80, 1.00), da=_T(0.24, 0.29, 0.34), tau=_T(0.0, 0.0, 0.05),
        Pa=_T(0.10, 0.15, 0.20), Pg=_T(0.05, 0.08, 0.12), Wm=_T(0.43, 0.47, 0.51), Ky=_T(1.0, 1.05, 1.15)),
}
for _d in DISTRICTS.values():
    for _k, _v in _SHARED.items():
        _d.setdefault(_k, _v)


def district_params(key):
    d = DISTRICTS[key]
    return {k: (d[k][1] if isinstance(d[k], tuple) else d[k]) for k in PARAM_KEYS}


def district_ranges(key):
    d = DISTRICTS[key]
    return {k: d[k] for k in PARAM_KEYS if isinstance(d[k], tuple)}
