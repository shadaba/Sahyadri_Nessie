"""Calibrate group mass estimators on one mock and test them on others.

python mass_calib.py TRAIN_PREFIX TEST_PREFIX[,TEST_PREFIX...] [zmax=0.2] [out.json]

A prefix P means P_grouptable_*.parquet and P_halotable_*.parquet from run_nessie.R (tables=1,
one setting per prefix). Fits use found groups that are the primary match of their majority halo
(uniq), target log10 M200b [Msun/h].

Estimators (log10 M):
  E0  Nessie virial mass (estimated_mass)
  E1  dynamical proxy with a Robotham+2011-style A(N, z): log M_raw + a0 + a1/sqrt(N) + a2/sqrt(z)
  E2  luminosity: quadratic in log L_obs plus z terms (z absorbs the flux-limit correction)
  E3  combined: E2 terms + log M_raw (sigma > 0), 1/sqrt(N), log N
Reports residual scatter/bias by multiplicity and true mass, then re-computes the population
purity/completeness (as in run_nessie.R) with each estimator used for the group selection.
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

zmax = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2


def load(prefix):
    g = pd.read_parquet(glob.glob(prefix + "_grouptable_*.parquet")[0])
    h = pd.read_parquet(glob.glob(prefix + "_halotable_*.parquet")[0])
    g["logL"] = -0.4 * g.tot_absmag          # log10 L in units of the M = 0 luminosity
    g["logMraw"] = np.log10(g.M_raw.clip(lower=1e9))
    g["has_sig"] = (g.sigma_v > 0).astype(float)
    g["z"] = g.z_grp.clip(lower=0.005)
    return g, h


def design(g, kind):
    one = np.ones(len(g))
    L, z, n = g.logL.values - 10.5, g.z.values, g.n.values.astype(float)
    if kind == "E1":
        return np.column_stack([one, 1 / np.sqrt(n), 1 / np.sqrt(z)])
    lum = [one, L, L ** 2, z, z * L, z ** 2]
    if kind == "E2":
        return np.column_stack(lum)
    if kind == "E3":
        mr = np.where(g.has_sig.values > 0, g.logMraw.values - 13, 0.0)
        return np.column_stack(lum + [mr, g.has_sig.values, 1 / np.sqrt(n), np.log10(n)])
    raise ValueError(kind)


def fit(g, kind):
    t = g[g.uniq & (g.z_grp < zmax)]
    X = design(t, kind)
    y = np.log10(t.M_best.values) - (t.logMraw.values if kind == "E1" else 0)
    if kind == "E1":
        ok = t.has_sig.values > 0
        X, y = X[ok], y[ok]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def predict(g, kind, coef):
    if kind == "E0":
        return np.log10(g.M_est.clip(lower=1e8).values)
    p = design(g, kind) @ coef
    if kind == "E1":
        p = p + g.logMraw.values
        p = np.where(g.has_sig.values > 0, p, np.nan)   # no dynamical estimate without sigma
    return p


def population(g, h, logm):
    g = g.assign(lm=logm)
    hb = h.merge(g[["group_id", "lm"]].rename(columns={"group_id": "best_group", "lm": "g_lm"}),
                 on="best_group", how="left")
    out = {}
    for nmin, lc in [(5, 13.0), (3, 13.0), (5, 13.5), (3, 12.5), (2, 13.0)]:
        gs = g[(g.n >= nmin) & (g.z_grp < zmax) & (g.lm >= lc)]
        pur = np.mean(gs.uniq & (np.log10(gs.M_best) >= lc - 0.5)) if len(gs) else 0
        npar = hb.n_par if "n_par" in hb else hb.n     # parent richness (fibre-collision runs)
        hs = hb[(hb.M200B >= 10 ** lc) & (npar >= nmin) & (hb.z_halo < zmax)]
        # richness tolerance as in run_nessie.R: a >= min(N, 3)-member group recovers the halo
        comp = np.mean(hs.rec.fillna(False).astype(bool) & (hs.g_n >= min(nmin, 3)) & (hs.g_lm >= lc - 0.5))
        out[f"N{nmin}_M{lc}"] = (pur, comp, 2 * pur * comp / (pur + comp) if pur + comp else 0)
    return out


train, _ = load(sys.argv[1])
kinds = ["E0", "E1", "E2", "E3"]
coefs = {k: (fit(train, k) if k != "E0" else None) for k in kinds}
results = {"coef": {k: (c.tolist() if c is not None else None) for k, c in coefs.items()}}
pd.set_option("display.width", 220)

for prefix in sys.argv[2].split(","):
    g, h = load(prefix)
    t = g[g.uniq & (g.z_grp < zmax)].copy()
    t["ltrue"] = np.log10(t.M_best)
    print(f"\n=== test: {prefix}  ({len(t)} primary matched groups, z < {zmax})")
    rows = []
    for k in kinds:
        t[k] = predict(t, k, coefs[k]) - t.ltrue
        for nb, (lo, hi) in {"N2": (2, 2), "N3-4": (3, 4), "N5-9": (5, 9), "N>=10": (10, 10**6)}.items():
            r = t[(t.n >= lo) & (t.n <= hi)][k].dropna()
            rows.append((k, "N " + nb, r.mean(), r.std(), len(r)))
        for lo, hi in [(12.5, 13), (13, 13.5), (13.5, 14), (14, 16)]:
            r = t[(t.ltrue >= lo) & (t.ltrue < hi) & (t.n >= 3)][k].dropna()
            rows.append((k, f"logM {lo}-{hi}, N>=3", r.mean(), r.std(), len(r)))
    tab = pd.DataFrame(rows, columns=["est", "bin", "bias", "scatter", "n"])
    print(tab.pivot(index="bin", columns="est", values="scatter").round(3).to_string())
    print("bias:")
    print(tab.pivot(index="bin", columns="est", values="bias").round(3).to_string())
    print("population (purity, completeness, fom) with each estimator for the selection:")
    pop = {}
    for k in kinds:
        lm = predict(g, k, coefs[k])
        lm = np.where(np.isnan(lm), -np.inf, lm)
        pop[k] = population(g, h, lm)
    keys = list(pop["E0"].keys())
    print(pd.DataFrame({k: [f"{pop[k][c][0]:.3f} {pop[k][c][1]:.3f} {pop[k][c][2]:.3f}" for c in keys]
                        for k in kinds}, index=keys).to_string())
    results[prefix] = {"scatter": tab.to_dict("records"), "population": pop}

if len(sys.argv) > 4:
    json.dump(results, open(sys.argv[4], "w"), indent=1, default=float)
