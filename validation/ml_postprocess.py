"""Machine-learned post-processing of a group catalogue: group mass and junk-group score.

Train on one mock, apply to others:
  python ml_postprocess.py train REGION PREFIX MODEL.joblib [mass_target=dominant|uniq]
  python ml_postprocess.py apply MODEL.joblib REGION:PREFIX[,...] [cut=0.4] [out_suffix]
Real data (no truth): write the final group catalogue with the ML mass and junk score
  python ml_postprocess.py predict MODEL.joblib REGION PREFIX OUT.parquet [cut=0.4] [nmin=5] [logm=13]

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
Fibre collisions (region from make_collisions.py, run with sample=obs/nnz/hybrid): the galaxies
are taken from the rows of the run (row_idx, redshift z_used), the target halos keep their parent
richness (n_par), and three more features describe the incompleteness of each group: the mean
selection probability of its members (pbar), the weighted richness sum 1/P_SEL (n_w) and the
weighted luminosity (logLw), and the fraction of members without their own redshift (f_unobs), and with photo-z regions the
fraction that kept their photo-z (f_pzonly). With the fibre-assignment bit words of all 1024
realisations in the region (FBA_W00..FBA_W31, the DESI PIP bits), two pair features: n_pip, the
richness implied by the inverse pair probabilities of the observed member pairs,
(1 + sqrt(1 + 8 S)) / 2 with S = sum 1024 / N_ij (N_ij = realisations observing both), and
pip_corr, the mean over all member pairs of log10(1024 N_ij / (N_i N_j)), which is negative for
pairs that compete for fibres. Groups above PIP_NMAX members use their PIP_NMAX brightest, with
S scaled by the number of observed pairs. The feature list is stored with the model.
Apply prints the population metrics as in run_nessie.R (richness tolerance: a group with >= 3
members recovers a halo with >= 5): for the E3 mass, the ML mass, and the ML mass plus the junk cut
(only groups with ML mass >= 10^logM are dropped). With out_suffix it writes
PREFIX_ml_<suffix>.parquet with group_id, M_ml and p_good.
"""
import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from scipy.integrate import quad
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold

ZMAX = float(os.environ.get("NESSIE_ZMAX", 0.2))   # training / scoring range (pipeline: grouping.zeval)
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


FEAT_P = ["pbar", "n_w", "logLw", "f_unobs"]
FEAT_PIP = ["n_pip", "pip_corr"]
PIP_NMAX = 60
_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def popcount(w):
    """number of set bits per row of an (n, 32) uint32 array"""
    return _POP[np.ascontiguousarray(w).view(np.uint8)].reshape(len(w), -1).sum(1, dtype=np.int32)


def pip_features(gid, obs, words, nmax=PIP_NMAX, chunk=2_000_000):
    """n_pip and pip_corr per group from member bit words; rows are sorted by group, brightest
    first. Returns a DataFrame indexed by group id."""
    ug, start, size = np.unique(gid, return_index=True, return_counts=True)
    ni = popcount(words).astype(float)
    nobs_all = np.add.reduceat(obs.astype(int), start)
    use = np.minimum(size, nmax)
    ia, ib, owner = [], [], []
    for n in np.unique(use[use >= 2]):
        g = np.flatnonzero(use == n)
        a, b = np.triu_indices(n, 1)
        ia.append((start[g][:, None] + a).ravel())
        ib.append((start[g][:, None] + b).ravel())
        owner.append(np.repeat(g, len(a)))
    S = np.zeros(len(ug)); cs = np.zeros(len(ug)); npair = np.zeros(len(ug)); nop = np.zeros(len(ug))
    if ia:
        ia, ib, owner = np.concatenate(ia), np.concatenate(ib), np.concatenate(owner)
        for c0 in range(0, len(ia), chunk):
            a, b, o = ia[c0:c0 + chunk], ib[c0:c0 + chunk], owner[c0:c0 + chunk]
            nij = popcount(words[a] & words[b]).astype(float)
            both = obs[a] & obs[b]
            np.add.at(S, o[both], 1024 / np.maximum(nij[both], 1))
            np.add.at(nop, o, both)
            np.add.at(cs, o, np.log10(1024 * np.maximum(nij, 0.5) / np.maximum(ni[a] * ni[b], 1)))
            np.add.at(npair, o, 1)
    # observed pairs among all members vs among the PIP_NMAX used
    full_pairs = nobs_all * (nobs_all - 1) / 2
    S = np.where(nop > 0, S * full_pairs / np.maximum(nop, 1), 0)
    n_pip = np.where(nobs_all >= 2, (1 + np.sqrt(1 + 8 * S)) / 2, nobs_all * 1024 / np.maximum(
        np.add.reduceat(ni * obs, start), 1))
    return pd.DataFrame({"n_pip": n_pip, "pip_corr": np.where(npair > 0, cs / np.maximum(npair, 1), 0.0)},
                        index=ug)


def load(region, prefix):
    G = pd.read_parquet(glob.glob(prefix + "_grouptable_*.parquet")[0])
    hf = glob.glob(prefix + "_halotable_*.parquet")
    Hh = pd.read_parquet(hf[0]) if hf else None      # None: real data, no truth
    if Hh is not None:
        if "n_par" not in Hh:
            Hh["n_par"] = Hh.n
        Hh["n_par"] = Hh.n_par.fillna(0)
    cols = pq.read_schema(region).names
    wcols = [f"FBA_W{i:02d}" for i in range(32)] if "FBA_W00" in cols and "OBS" in cols else []
    gal = pq.read_table(region, columns=["RA", "DEC", "Z", "R_MAG_ABS"] +
                        (["P_SEL", "OBS"] if "P_SEL" in cols else []) +
                        (["PZ_MATCH"] if "PZ_MATCH" in cols else []) + wcols).to_pandas()
    grp = pq.read_table(glob.glob(prefix + "_groups_*.parquet")[0]).to_pandas()
    if "row_idx" in grp:                       # rows and redshifts used by the run
        gal = gal.iloc[grp.row_idx.values].reset_index(drop=True)
        gal["Z"] = grp.z_used.values
    gal["group_id"] = grp.group_id.values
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
    if "P_SEL" in m:
        w = 1 / m.P_SEL.clip(lower=0.05)
        G["pbar"] = m.P_SEL.groupby(m.group_id).mean().reindex(G.index)
        G["n_w"] = w.groupby(m.group_id).sum().reindex(G.index)
        G["f_unobs"] = (1 - m.OBS).groupby(m.group_id).mean().reindex(G.index)
        if "PZ_MATCH" in m:   # members that kept their photo-z (no consistent neighbour)
            G["f_pzonly"] = ((1 - m.OBS) * (1 - m.PZ_MATCH)).groupby(m.group_id).mean().reindex(G.index)
        G["logLw"] = np.log10((w * 10 ** m.L).groupby(m.group_id).sum()).reindex(G.index)
    if wcols:
        pf = pip_features(m.group_id.values, m.OBS.values.astype(bool),
                          m[wcols].values.astype(np.uint32))
        G["n_pip"] = pf.n_pip.reindex(G.index)
        G["pip_corr"] = pf.pip_corr.reindex(G.index)
    G["n_bright"] = (m.R_MAG_ABS < -20.5).groupby(m.group_id).sum().reindex(G.index)
    G = G.reset_index()
    G["lmsel"] = np.log10(G.M_sel)
    G["env3"] = environment(gal, G).reindex(G.group_id).values
    G["ltrue"] = np.log10(G.M_best) if "M_best" in G else np.nan
    return G, Hh


def population(G, Hh, lmass, keep=None, nmin=5, lm=13.0, zr=None):
    """purity / completeness as in run_nessie.R with group mass lmass (log10) and acceptance keep,
    for groups and halos with zr[0] <= z < zr[1] (default 0 <= z < ZMAX)"""
    z0, z1 = zr if zr is not None else (0.0, ZMAX)
    keep = np.ones(len(G), bool) if keep is None else keep
    acc = keep | (lmass < lm)                         # only selected groups can be rejected
    sel = (G.n >= nmin) & (G.z_grp >= z0) & (G.z_grp < z1) & (lmass >= lm) & acc
    pur = np.mean(G.uniq[sel] & (G.M_best[sel] >= 10 ** (lm - 0.5)))
    gl = pd.Series(np.where(acc, lmass, -np.inf), index=G.group_id)
    t = Hh[(Hh.M200B >= 10**lm) & (Hh.n_par >= nmin) & (Hh.z_halo >= z0) & (Hh.z_halo < z1)]   # parent richness
    glm = gl.reindex(t.best_group).values
    comp = np.mean(t.rec.fillna(False).astype(bool) & (t.g_n >= min(nmin, 3)) & (glm >= lm - 0.5))
    return pur, comp, 2 * pur * comp / (pur + comp)


def gbr():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0)


def gbc():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


def main():
    if sys.argv[1] == "train":
        region, prefix, model = sys.argv[2:5]
        target = sys.argv[5] if len(sys.argv) > 5 else "dominant"
        G, _ = load(region, prefix)
        feat = FEAT + (FEAT_P if "pbar" in G else []) + (["f_pzonly"] if "f_pzonly" in G else []) + \
            (FEAT_PIP if "n_pip" in G else [])
        tr = G[(G.n >= 2) & (G.z_grp < ZMAX) & (G.uniq if target == "uniq" else True)]
        reg = gbr().fit(tr[feat], tr.ltrue)
        # out-of-fold masses for every group, to train the classifier on realistic mass errors
        oof = np.full(len(G), np.nan)
        use = (G.n >= 2).values
        idx = np.flatnonzero(use)
        for a, b in KFold(5, shuffle=True, random_state=0).split(idx):
            ia, ib = idx[a], idx[b]
            fit_rows = G.iloc[ia]
            if target == "uniq":
                fit_rows = fit_rows[fit_rows.uniq]
            oof[ib] = gbr().fit(fit_rows[feat], fit_rows.ltrue).predict(G.iloc[ib][feat])
        G["lml"] = oof
        sel = (G.n >= 5) & (G.z_grp < ZMAX) & (G.lml >= 13)
        good = G.uniq & (G.M_best >= 10**12.5)
        Xc = G[sel][feat].assign(lml=G.lml[sel])
        clf = gbc().fit(Xc, good[sel])
        joblib.dump({"reg": reg, "clf": clf, "target": target, "feat": feat}, model)
        print(f"trained on {prefix}: {len(tr)} groups for mass ({target}), {sel.sum()} for the classifier "
              f"(good fraction {good[sel].mean():.3f})")
    elif sys.argv[1] == "predict":
        mdl = joblib.load(sys.argv[2])
        region, prefix, out = sys.argv[3:6]
        cut = float(sys.argv[6]) if len(sys.argv) > 6 else 0.4
        nmin = int(sys.argv[7]) if len(sys.argv) > 7 else 5
        logm = float(sys.argv[8]) if len(sys.argv) > 8 else 13.0
        G, _ = load(region, prefix)
        feat = mdl.get("feat", FEAT)
        missing = [f for f in feat if f not in G]
        if missing:
            sys.exit(f"features {missing} missing: the catalogue must carry the same incompleteness "
                     f"columns as the training mocks")
        G["logM_ml"] = mdl["reg"].predict(G[feat])
        G["p_good"] = mdl["clf"].predict_proba(G[feat].assign(lml=G.logM_ml))[:, 1]
        G["selected"] = (G.n >= nmin) & (G.logM_ml >= logm) & (G.p_good >= cut)
        G.drop(columns=[c for c in ("ltrue",) if c in G]).to_parquet(out)
        print(f"{len(G)} groups -> {out}; selected (n >= {nmin}, log M_ml >= {logm}, p_good >= {cut}): "
              f"{int(G.selected.sum())}")
    else:
        mdl = joblib.load(sys.argv[2])
        cut = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
        suffix = sys.argv[5] if len(sys.argv) > 5 else ""
        for spec in sys.argv[3].split(","):
            region, prefix = spec.split(":")
            G, Hh = load(region, prefix)
            feat = mdl.get("feat", FEAT)
            lml = mdl["reg"].predict(G[feat])
            p = mdl["clf"].predict_proba(G[feat].assign(lml=lml))[:, 1]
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


if __name__ == "__main__":
    main()
