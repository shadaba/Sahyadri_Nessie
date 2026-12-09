"""Machine-learned post-processing of a group catalogue: group mass and junk-group score.

Train on one mock, apply to others:
  python ml_postprocess.py train REGION PREFIX MODEL.joblib [mass_target=dominant|uniq]
  python ml_postprocess.py apply MODEL.joblib REGION:PREFIX[,...] [cut=0.4] [out_suffix]

PREFIX is run_nessie.R output with tables=1 (one setting). Only observables enter the features:
multiplicity, redshift, total observed luminosity, the luminosities of the three brightest
members, magnitude gap, BCG luminosity fraction, number of bright (M_r - 5log h < -20.5) members,
radii r50/r100/rsigma (Mpc), velocity dispersion, the calibrated (E3) mass M_sel, and the
environment: galaxies (not in the group) within 3 Mpc/h of the group centre in redshift space,
relative to the count expected from a 12 Mpc/h sphere (env3).

1. Mass (gradient-boosted regression of log10 M200b of the group's majority halo).
   mass_target=dominant trains on every group with >= 2 members (blends learn the mass of their
   dominant halo, which pulls them below the selection threshold); uniq trains on primary matches
   only.
2. Junk score: gradient-boosted classifier for "good" = primary match of a halo with
   M200b >= 10^(logM - 0.5), trained on groups selected with the ML mass (n >= 5, M >= 10^13),
   with out-of-fold ML masses so the training mass has realistic errors.
Apply prints the population metrics as in run_nessie.R (richness tolerance: a group with >= 3
members recovers a halo with >= 5): for the E3 mass, the ML mass, and the ML mass plus the junk cut
(only groups with ML mass >= 10^logM are dropped). With out_suffix it writes
PREFIX_ml_<suffix>.parquet with group_id, M_ml and p_good.
"""
import glob
import sys

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from scipy.integrate import quad
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold

ZMAX = 0.2
FEAT = ["n", "z_grp", "logL", "L1", "L2", "L3", "gap12", "bcg_frac", "n_bright", "r50", "r100",
        "rsigma", "sigma_v", "lmsel", "env3"]
OM, C = 0.3138, 299792.458


def environment(gal, G):
    """env3 per group: non-member galaxies within 3 Mpc/h over the expectation from 12 Mpc/h"""
    E = lambda z: np.sqrt(OM * (1 + z) ** 3 + 1 - OM)
    zg = np.linspace(0, 0.4, 2001)
    chi = np.array([quad(lambda x: 1 / E(x), 0, z)[0] for z in zg]) * C / 100
    d = np.interp(gal.Z.values, zg, chi)
    ra, dec = np.radians(gal.RA.values), np.radians(gal.DEC.values)
    X = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]) * d[:, None]
    tree = cKDTree(X)
    w = 10 ** (-0.4 * (gal.R_MAG_ABS.values + 20))
    m = gal.group_id.values >= 0
    cen = pd.DataFrame(X[m] * w[m, None], columns=["x", "y", "z"]).assign(g=gal.group_id.values[m], w=w[m])
    cen = cen.groupby("g").sum()
    c = cen[["x", "y", "z"]].values / cen.w.values[:, None]
    n3 = tree.query_ball_point(c, 3.0, return_length=True)
    n12 = tree.query_ball_point(c, 12.0, return_length=True)
    nin = pd.Series(G.n.values, index=G.group_id).reindex(cen.index).values
    env = (n3 - np.minimum(nin, n3)) / np.maximum(n12 * (3 / 12) ** 3, 0.5)
    return pd.Series(env, index=cen.index)


def load(region, prefix):
    G = pd.read_parquet(glob.glob(prefix + "_grouptable_*.parquet")[0])
    Hh = pd.read_parquet(glob.glob(prefix + "_halotable_*.parquet")[0])
    gal = pq.read_table(region, columns=["RA", "DEC", "Z", "R_MAG_ABS"]).to_pandas()
    gal["group_id"] = pq.read_table(glob.glob(prefix + "_groups_*.parquet")[0],
                                    columns=["group_id"]).column(0).to_numpy()
    m = gal[gal.group_id >= 0].sort_values(["group_id", "R_MAG_ABS"])
    m["rank"] = m.groupby("group_id").cumcount()
    m["L"] = -0.4 * (m.R_MAG_ABS + 20)                 # log10 L in units of M - 5log h = -20
    top = m[m["rank"] < 3].pivot(index="group_id", columns="rank", values="L")
    G = G.set_index("group_id")
    for k in range(3):
        G[f"L{k + 1}"] = top[k].reindex(G.index) if k in top else np.nan
    G["gap12"] = 2.5 * (G.L1 - G.L2)
    G["logL"] = np.log10((10 ** m.L).groupby(m.group_id).sum()).reindex(G.index)
    G["bcg_frac"] = 10 ** (G.L1 - G.logL)
    G["n_bright"] = (m.R_MAG_ABS < -20.5).groupby(m.group_id).sum().reindex(G.index)
    G = G.reset_index()
    G["lmsel"] = np.log10(G.M_sel)
    G["env3"] = environment(gal, G).reindex(G.group_id).values
    G["ltrue"] = np.log10(G.M_best)
    return G, Hh


def population(G, Hh, lmass, keep=None, nmin=5, lm=13.0):
    """purity / completeness as in run_nessie.R with group mass lmass (log10) and acceptance keep"""
    keep = np.ones(len(G), bool) if keep is None else keep
    acc = keep | (lmass < lm)                         # only selected groups can be rejected
    sel = (G.n >= nmin) & (G.z_grp < ZMAX) & (lmass >= lm) & acc
    pur = np.mean(G.uniq[sel] & (G.M_best[sel] >= 10 ** (lm - 0.5)))
    gl = pd.Series(np.where(acc, lmass, -np.inf), index=G.group_id)
    t = Hh[(Hh.M200B >= 10**lm) & (Hh.n >= nmin) & (Hh.z_halo < ZMAX)]
    glm = gl.reindex(t.best_group).values
    comp = np.mean(t.rec & (t.g_n >= min(nmin, 3)) & (glm >= lm - 0.5))
    return pur, comp, 2 * pur * comp / (pur + comp)


def gbr():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0)


def gbc():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


if sys.argv[1] == "train":
    region, prefix, model = sys.argv[2:5]
    target = sys.argv[5] if len(sys.argv) > 5 else "dominant"
    G, _ = load(region, prefix)
    tr = G[(G.n >= 2) & (G.z_grp < ZMAX) & (G.uniq if target == "uniq" else True)]
    reg = gbr().fit(tr[FEAT], tr.ltrue)
    # out-of-fold masses for every group, to train the classifier on realistic mass errors
    oof = np.full(len(G), np.nan)
    use = (G.n >= 2).values
    idx = np.flatnonzero(use)
    for a, b in KFold(5, shuffle=True, random_state=0).split(idx):
        ia, ib = idx[a], idx[b]
        fit_rows = G.iloc[ia]
        if target == "uniq":
            fit_rows = fit_rows[fit_rows.uniq]
        oof[ib] = gbr().fit(fit_rows[FEAT], fit_rows.ltrue).predict(G.iloc[ib][FEAT])
    G["lml"] = oof
    sel = (G.n >= 5) & (G.z_grp < ZMAX) & (G.lml >= 13)
    good = G.uniq & (G.M_best >= 10**12.5)
    Xc = G[sel][FEAT].assign(lml=G.lml[sel])
    clf = gbc().fit(Xc, good[sel])
    joblib.dump({"reg": reg, "clf": clf, "target": target}, model)
    print(f"trained on {prefix}: {len(tr)} groups for mass ({target}), {sel.sum()} for the classifier "
          f"(good fraction {good[sel].mean():.3f})")
else:
    mdl = joblib.load(sys.argv[2])
    cut = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
    suffix = sys.argv[5] if len(sys.argv) > 5 else ""
    for spec in sys.argv[3].split(","):
        region, prefix = spec.split(":")
        G, Hh = load(region, prefix)
        lml = mdl["reg"].predict(G[FEAT])
        p = mdl["clf"].predict_proba(G[FEAT].assign(lml=lml))[:, 1]
        u = G.uniq & (G.n >= 3) & (G.z_grp < ZMAX)
        print(f"\n{prefix}  (mass target {mdl['target']})")
        print(f"  scatter on primary matches, N>=3: E3 {np.std(G.lmsel[u] - G.ltrue[u]):.3f}  "
              f"ML {np.std(lml[u] - G.ltrue[u]):.3f} dex;  bias ML {np.mean(lml[u] - G.ltrue[u]):+.3f}")
        print("  setting                      N5_M13              N3_M13              N5_M13.5")
        rows = [("E3 mass", G.lmsel.values, None), ("ML mass", lml, None)]
        rows += [(f"ML mass + junk cut {c}", lml, p >= c) for c in sorted({0.3, cut, 0.5, 0.6})]
        for name, lmass, keep in rows:
            r = [population(G, Hh, lmass, keep, nm, l) for nm, l in [(5, 13), (3, 13), (5, 13.5)]]
            print(f"  {name:26s} " + "  ".join(f"{a:.3f}/{b:.3f}/{c:.3f}" for a, b, c in r))
        if suffix:
            pd.DataFrame({"group_id": G.group_id, "M_ml": 10**lml, "p_good": p}).to_parquet(
                f"{prefix}_ml_{suffix}.parquet")
