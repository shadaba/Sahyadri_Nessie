"""Weights for the selected groups of a fibre-assigned catalogue such that weighted group statistics
reproduce those of the complete true group sample (halos with M200b >= 1e13, >= 5 member targets,
z < 0.4: T of fba_missed.py).

    python fba_weights.py --train RUN [RUN ...] --test RUN [RUN ...] --out OUT.json [--nthreads 16]

Every weight is a function of quantities that exist in data, learned on the training mocks and
applied unchanged to the test mocks.

Aperture features, measured the same way at any sky position (a halo centre or a group centre) from
the observed galaxies only (OBS = 1, weight 1 / P_SEL, at their observed redshift):
  z; weighted counts and r-band luminosity within rp < 0.3 and 1 Mpc/h, |dv| < 1000 km/s;
  overdensity of the weighted observed galaxies in cylinders R = 2, 5, 10 Mpc/h, +-1000 km/s.
Group features (selected groups only): the catalogue columns (ML mass, p_good, n_mem, n_spec, ...).

Weight schemes for a selected group g (all with weights clipped at 20):
  none     1
  nz       N_T(z) / N_SEL(z) in bins of 0.02 (the usual n(z)-matching weight)
  ratio    density ratio T vs selected in aperture features: p / (1 - p) of a classifier T (1)
           against selected groups (0); the weighted selected groups follow the T distribution of
           the aperture features (purity and completeness in one factor)
  pc       purity x completeness: P(pure | group + aperture features) x [p / (1 - p)] of a
           classifier T against pure selected groups in aperture features
  pcm      purity x cell completeness: P(pure) x N_T(c) / sum P(pure)(c) on the training mocks, cells
           c in log M (true M for T, ML mass for groups: 13-13.25-13.5-14), z (0.04) and quintiles of
           the local completeness cp_1.5d (pcm_nocp: without the completeness)
  pc_nocomp  pc without the local fibre-completeness features (cf_, cp_)
  oracle   pure groups only, weighted by the true N_T / N_pure in (log M_true, z) cells (best case)
  oracle_cp  as oracle, the cells also in quintiles of the local completeness cp_1.5d
Checks against T on each test mock: sum of weights, n(z), weighted mean true mass (a lensing
amplitude), and the centre-galaxy wp (as in fba_missed.py, against all targets at their true
redshift) with jackknife errors on the ratio wp_X / wp_T (40 regions).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fba_missed import RP, PIMAX, Footprint, chi, Ez, unit   # noqa: E402

WMAX = 20
NJK = 40
GROUP_FEAT = ["logM_ml", "p_good", "n_mem", "n_spec", "n_eff", "sigma_v", "r50", "rsigma", "r100",
              "logL_tot", "logL_tot_w", "absmag_bcg", "gap12", "f_unobs", "f_pzonly", "pbar"]


def load(d):
    reg = pq.read_table(f"{d}/target_region.parquet", columns=["RA", "DEC", "Z", "R_MAG_ABS", "TRUE_GID",
                                                              "CEN", "OBS", "P_SEL"]).to_pandas()
    reg = reg[reg.Z < 0.45].reset_index(drop=True)
    H = pd.read_parquet(glob.glob(f"{d}/target_final_halotable_*.parquet")[0])
    T = H[(H.M200B >= 1e13) & (H.n_par >= 5) & (H.z_halo < 0.4)].copy()
    g = reg[reg.TRUE_GID.isin(T.halo_id)]
    cen = g[g.CEN == 1].groupby("TRUE_GID").first()
    c = g.sort_values("R_MAG_ABS").groupby("TRUE_GID").first()[["RA", "DEC", "Z"]]
    c.loc[cen.index, ["RA", "DEC", "Z"]] = cen[["RA", "DEC", "Z"]].values
    T = T.set_index("halo_id").join(c).reset_index()
    T["lm"] = np.log10(T.M200B)
    cat = pd.read_parquet(f"{d}/groups.parquet")
    S = cat[cat.selected & (cat.z < 0.4)].reset_index(drop=True)
    S["pure"] = S.true_primary.astype(bool) & (S.true_logM >= 12.5)
    return reg, T, S


def aperture(reg, ra, dec, z, fp, rand):
    """aperture features at the positions, from the weighted observed galaxies"""
    o = reg[reg.OBS == 1]
    w = 1 / np.clip(o.P_SEL.values, 1e-3, 1)
    lum = w * 10 ** (-0.4 * (o.R_MAG_ABS.values + 20))
    Xg = unit(o.RA.values, o.DEC.values) * chi(o.Z.values)[:, None]
    tg = cKDTree(Xg)
    dc = chi(z)
    Xc = unit(ra, dec) * dc[:, None]
    L = 10 * (1 + z) / Ez(z)
    ze = np.arange(0, 0.46, 0.01)
    nz = np.histogram(o.Z, ze, weights=w)[0]
    nb = nz / (fp.area_sr / 3 * (chi(ze[1:]) ** 3 - chi(ze[:-1]) ** 3))
    nbar = np.interp(z, 0.5 * (ze[1:] + ze[:-1]), nb)
    tr = cKDTree(unit(*rand))
    sr_per_rand = fp.area_sr / len(rand[0])
    radii = [0.3, 1.0, 2.0, 5.0, 10.0]
    F = {"z": z}
    lists = tg.query_ball_point(Xc, np.sqrt(max(radii) ** 2 + L.max() ** 2))
    cnt = np.zeros((len(z), len(radii)))
    lsum = np.zeros((len(z), len(radii)))
    for i, idx in enumerate(lists):
        if not idx:
            continue
        idx = np.asarray(idx)
        dd = Xg[idx] - Xc[i]
        los = dd @ (Xc[i] / dc[i])
        rp = np.sqrt(np.maximum(np.einsum("ij,ij->i", dd, dd) - los ** 2, 0))
        m = np.abs(los) < L[i]
        for k, R in enumerate(radii):
            mk = m & (rp < R)
            cnt[i, k] = w[idx[mk]].sum()
            lsum[i, k] = lum[idx[mk]].sum()
    for k, R in enumerate(radii):
        if R < 2:
            F[f"n_{R}"] = np.log10(1 + cnt[:, k])
            F[f"l_{R}"] = np.log10(1e-2 + lsum[:, k])
        else:
            theta = R / dc
            nr = tr.query_ball_point(unit(ra, dec), 2 * np.sin(theta / 2), return_length=True)
            fcov = np.clip(nr * sr_per_rand / (np.pi * theta ** 2), 0, 1.5)
            expct = nbar * np.pi * R ** 2 * 2 * L * np.maximum(fcov, 0.05)
            F[f"d_{R}"] = np.log10(1 + cnt[:, k] / expct)
            F[f"fcov_{R}"] = fcov
    F.update(completeness(reg, ra, dec, dc, fp))
    return pd.DataFrame(F)


def completeness(reg, ra, dec, dc, fp):
    """local fibre completeness from all targets (known in data without redshifts): observed
    fraction and mean P_SEL of the targets within rp < 0.5 Mpc/h (angle at the centre distance) and
    within 0.5 and 1.5 deg (0.25 deg cells)"""
    obs = reg.OBS.values.astype(float)
    ps = reg.P_SEL.values
    ut = unit(reg.RA.values, reg.DEC.values)
    uc = unit(ra, dec)
    out = {}
    th = 0.5 / dc
    lists = cKDTree(ut).query_ball_point(uc, 2 * np.sin(th / 2))
    n = np.array([len(i) for i in lists])
    so = np.array([obs[i].sum() if i else 0 for i in lists])
    sp = np.array([ps[i].sum() if i else 0 for i in lists])
    out["cf_0.5"] = (so + 0.5) / (n + 1)
    out["cp_0.5"] = (sp + 0.5) / (n + 1)
    k = fp.cell(reg.RA.values, reg.DEC.values)
    nc = fp.nra * fp.nsd
    cn = np.bincount(k, minlength=nc)
    occ = np.flatnonzero(cn > 0)
    co = np.bincount(k, obs, nc)[occ]
    cp = np.bincount(k, ps, nc)[occ]
    cn = cn[occ]
    i, j = occ % fp.nra, occ // fp.nra
    cra = (i + 0.5) / fp.nra * 360
    cdec = np.degrees(np.arcsin((j + 0.5) / fp.nsd * 2 - 1))
    tc = cKDTree(unit(cra, cdec))
    for deg in (0.5, 1.5):
        L = tc.query_ball_point(uc, 2 * np.sin(np.radians(deg) / 2))
        N = np.array([cn[x].sum() for x in L])
        out[f"cf_{deg}d"] = np.array([co[x].sum() for x in L]) / np.maximum(N, 1)
        out[f"cp_{deg}d"] = np.array([cp[x].sum() for x in L]) / np.maximum(N, 1)
    return out


def features(d, cache=True):
    f = f"{d}/weights_features_v2.parquet"
    reg, T, S = load(d)
    if cache and os.path.exists(f):
        A = pd.read_parquet(f)
    else:
        fp = Footprint(reg.RA.values, reg.DEC.values)
        rand = fp.randoms(4_000_000, np.random.default_rng(2))
        A = pd.concat([aperture(reg, T.RA.values, T.DEC.values, T.Z.values, fp, rand).assign(kind="T"),
                       aperture(reg, S.ra.values, S.dec.values, S.z.values, fp, rand).assign(kind="S")],
                      ignore_index=True)
        A.to_parquet(f)
    AT = A[A.kind == "T"].drop(columns="kind").reset_index(drop=True)
    AS = A[A.kind == "S"].drop(columns="kind").reset_index(drop=True)
    return reg, T, S, AT, AS


AP_FEAT = ["z", "n_0.3", "l_0.3", "n_1.0", "l_1.0", "d_2.0", "d_5.0", "d_10.0", "fcov_2.0", "fcov_10.0",
           "cf_0.5", "cp_0.5", "cf_0.5d", "cp_0.5d", "cf_1.5d", "cp_1.5d"]
AP_NOCOMP = AP_FEAT[:10]


def clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.15, random_state=0)


def fit(train):
    """the classifiers of the ratio and pc schemes, and the n(z) weights, from the training mocks"""
    XT, XS, XP, GS, yP, LM, LTl = [], [], [], [], [], [], []
    nzT, nzS = 0, 0
    ze = np.arange(0, 0.42, 0.02)
    for d in train:
        reg, T, S, AT, AS = features(d)
        XT.append(AT[AP_FEAT]); XS.append(AS[AP_FEAT]); XP.append(AS[AP_FEAT][S.pure.values])
        GS.append(pd.concat([S[GROUP_FEAT].reset_index(drop=True), AS[AP_FEAT]], axis=1)); yP.append(S.pure.values)
        LM.append(S.logM_ml); LTl.append(T.lm)
        nzT = nzT + np.histogram(T.Z, ze)[0]
        nzS = nzS + np.histogram(S.z, ze)[0]
    XT, XS, XP, GS, yP = pd.concat(XT), pd.concat(XS), pd.concat(XP), pd.concat(GS), np.concatenate(yP)
    LT = pd.concat(LTl).values
    m = {}
    m["ratio"] = clf().fit(pd.concat([XT, XS]), np.r_[np.ones(len(XT)), np.zeros(len(XS))])
    m["comp"] = clf().fit(pd.concat([XT, XP]), np.r_[np.ones(len(XT)), np.zeros(len(XP))])
    m["pure"] = clf().fit(GS, yP)
    m["comp0"] = clf().fit(pd.concat([XT, XP])[AP_NOCOMP], np.r_[np.ones(len(XT)), np.zeros(len(XP))])
    m["nz"] = (ze, nzT / np.maximum(nzS, 1))
    # pcm: purity x cell completeness, cells (log M: true for T, ML for groups; z; local completeness)
    from sklearn.model_selection import cross_val_predict
    m["cp_edges"] = np.quantile(XT["cp_1.5d"], [0.2, 0.4, 0.6, 0.8])
    ppt = cross_val_predict(clf(), GS, yP, cv=3, method="predict_proba")[:, 1]
    lmS = pd.concat(LM).values
    for name, use_cp in (("pcm", True), ("pcm_nocp", False)):
        cT = pd.Series(mcell(LT, XT, m["cp_edges"], use_cp)).value_counts()
        cS = pd.Series(ppt, index=mcell(lmS, XS, m["cp_edges"], use_cp)).groupby(level=0).sum()
        m[name] = (cT / cS).replace([np.inf], np.nan)
    return m


def mcell(lm, X, edges, use_cp):
    b = np.digitize(np.asarray(lm), [13.25, 13.5, 14.0])
    z = np.floor(X["z"].values / 0.04).astype(int)
    c = np.digitize(X["cp_1.5d"].values, edges) if use_cp else 0
    return b * 1000 + z * 10 + c


def odds(c, X):
    p = np.clip(c.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
    return p / (1 - p)


def weights(m, T, S, AS, AT):
    W = {"none": np.ones(len(S))}
    ze, r = m["nz"]
    W["nz"] = r[np.clip(np.digitize(S.z, ze) - 1, 0, len(r) - 1)]
    W["ratio"] = odds(m["ratio"], AS[AP_FEAT])
    pp = m["pure"].predict_proba(pd.concat([S[GROUP_FEAT].reset_index(drop=True), AS[AP_FEAT]], axis=1))[:, 1]
    W["pc"] = pp * odds(m["comp"], AS[AP_FEAT])
    W["pc_nocomp"] = pp * odds(m["comp0"], AS[AP_NOCOMP])
    for name, use_cp in (("pcm", True), ("pcm_nocp", False)):
        c = mcell(S.logM_ml.values, AS, m["cp_edges"], use_cp)
        W[name] = pp * m[name].reindex(c).fillna(1).values
    # oracle: pure groups, true N_T / N_pure in (true log M, z) cells
    cell = lambda lm, z: np.floor((lm - 12.5) / 0.25).astype(int) * 100 + np.floor(z / 0.04).astype(int)
    cT = pd.Series(cell(T.lm.values, T.Z.values)).value_counts()
    cS = cell(S.true_logM.fillna(0).values, S.z.values)
    cP = pd.Series(cS[S.pure.values]).value_counts()
    W["oracle"] = np.where(S.pure, cT.reindex(cS).fillna(0).values / cP.reindex(cS).fillna(1).values, 0)
    # oracle with the local completeness: cells also in quintiles of cp_1.5d (edges from T)
    q = np.quantile(AT["cp_1.5d"], [0.2, 0.4, 0.6, 0.8])
    cT2 = pd.Series(cell(T.lm.values, T.Z.values) * 10 + np.digitize(AT["cp_1.5d"], q)).value_counts()
    cS2 = cS * 10 + np.digitize(AS["cp_1.5d"], q)
    cP2 = pd.Series(cS2[S.pure.values]).value_counts()
    W["oracle_cp"] = np.where(S.pure, cT2.reindex(cS2).fillna(0).values / cP2.reindex(cS2).fillna(1).values, 0)
    W["purity_pred"] = pp
    return {k: np.minimum(v, WMAX) for k, v in W.items()}


def jk_labels(fp, ra, dec, rng):
    from sklearn.cluster import KMeans
    r = fp.randoms(200_000, rng)
    km = KMeans(NJK, n_init=3, random_state=0).fit(unit(*r))
    return lambda a, b: km.predict(unit(a, b))


def pair_counts(cen, w, gal, lab, nthreads):
    """DG per jackknife region of the centres: (NJK, nrp)"""
    from Corrfunc.mocks import DDrppi_mocks
    G = dict(RA2=gal[0], DEC2=gal[1], CZ2=chi(gal[2]), weights2=np.ones(len(gal[0])))
    out = np.zeros((NJK, len(RP) - 1))
    for k in range(NJK):
        s = (lab == k) & (w > 0)
        if s.sum() == 0:
            continue
        r = DDrppi_mocks(autocorr=0, cosmology=1, nthreads=nthreads, pimax=PIMAX, binfile=RP,
                         RA1=cen[0][s], DEC1=cen[1][s], CZ1=chi(cen[2][s]), weights1=w[s].astype(float),
                         weight_type="pair_product", is_comoving_dist=True, output_rpavg=False, **G)
        out[k] = (r["npairs"] * r["weightavg"]).reshape(len(RP) - 1, PIMAX).sum(1)
    return out


def wp_jk(cen, w, gal, fp, jk, rng, nrand, nthreads):
    """wp (total and the NJK leave-one-out values) of the weighted centres"""
    lab = jk(cen[0], cen[1])
    n = len(cen[0])
    rr = fp.randoms(nrand * n, rng)
    j = rng.integers(0, n, nrand * n)
    rw = w[j]
    rlab = jk(rr[0], rr[1])
    DG = pair_counts(cen, w, gal, lab, nthreads)
    RG = pair_counts((rr[0], rr[1], cen[2][j]), rw, gal, rlab, nthreads)
    wd = np.bincount(lab, w, NJK)
    wr = np.bincount(rlab, rw, NJK)

    def wp(dg, rg, nd, nr):
        return 2 * (dg / nd / np.maximum(rg / nr, 1e-12) - 1) * PIMAX   # xi constant in pi < pimax
    tot = wp(DG.sum(0), RG.sum(0), wd.sum(), wr.sum())
    loo = np.array([wp(DG.sum(0) - DG[k], RG.sum(0) - RG[k], wd.sum() - wd[k], wr.sum() - wr[k])
                    for k in range(NJK)])
    return tot, loo


def jk_err(loo):
    return np.sqrt((NJK - 1) / NJK * ((loo - loo.mean(0)) ** 2).sum(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nthreads", type=int, default=16)
    ap.add_argument("--nrand", type=int, default=10)
    a = ap.parse_args()
    m = fit(a.train)
    res = {"train": a.train, "rp": np.sqrt(RP[1:] * RP[:-1]).round(4).tolist(), "test": {}}
    for d in a.test:
        rng = np.random.default_rng(3)
        reg, T, S, AT, AS = features(d)
        W = weights(m, T, S, AS, AT)
        pp = W.pop("purity_pred")
        fp = Footprint(reg.RA.values, reg.DEC.values)
        jk = jk_labels(fp, reg.RA.values, reg.DEC.values, rng)
        gal = (reg.RA.values, reg.DEC.values, reg.Z.values)
        r = {"N_T": int(len(T)), "N_S": int(len(S)), "N_pure": int(S.pure.sum()),
             "purity_pred_sum": float(pp.sum()), "sumw": {k: float(v.sum()) for k, v in W.items()}}
        ze = np.arange(0, 0.42, 0.04)
        r["nz_T"] = np.histogram(T.Z, ze)[0].tolist()
        r["nz"] = {k: np.histogram(S.z, ze, weights=v)[0].round(1).tolist() for k, v in W.items()}
        r["meanM_T"] = float(np.log10(np.mean(T.M200B)))
        tm = 10 ** S.true_logM.fillna(11).values * np.where(S.pure, 1, 1)
        r["meanM"] = {k: float(np.log10((v * tm).sum() / v.sum())) for k, v in W.items()}
        r["mean_lm_T"] = float(T.lm.mean())
        r["mean_lm"] = {k: float((v * S.true_logM.fillna(11).values).sum() / v.sum()) for k, v in W.items()}
        # aperture-feature distribution matching (weighted medians against T)
        r["feat_median_T"] = {f: float(np.median(AT[f])) for f in AP_FEAT}
        r["feat_mean_diff"] = {k: {f: float(np.average(AS[f], weights=v) - AT[f].mean()) for f in AP_FEAT}
                               for k, v in W.items()}
        wpT, looT = wp_jk((T.RA.values, T.DEC.values, T.Z.values), np.ones(len(T)), gal, fp, jk, rng,
                          a.nrand, a.nthreads)
        r["wp"] = {"T": wpT.round(4).tolist()}
        r["wp_err"] = {"T": jk_err(looT).round(4).tolist()}
        r["ratio"], r["ratio_err"] = {}, {}
        for k, v in W.items():
            wpX, looX = wp_jk((S.ra.values, S.dec.values, S.z.values), v, gal, fp, jk, rng, a.nrand, a.nthreads)
            r["wp"][k] = wpX.round(4).tolist()
            r["ratio"][k] = (wpX / wpT).round(4).tolist()
            r["ratio_err"][k] = jk_err(looX / looT).round(4).tolist()
            print(os.path.basename(d), k, f"sumw {v.sum():.0f} / {len(T)}",
                  np.round(wpX / wpT, 3)[::2], flush=True)
        res["test"][os.path.basename(d.rstrip("/"))] = r
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
