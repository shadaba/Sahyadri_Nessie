"""Group mass (estimated and true) in the delta_ex_5 environment bins used for wp, on GAMA and every mock.

    python mass_env.py WORK OUT.npz [--zmin 0.05 --zmax 0.4 --nproc 16]

Question: if wp (splashback) differs between density bins, is that environment or mass? The tertiles of
wp_groups.py are fixed in z only, so they may differ in mass, and a difference in ESTIMATED mass need not
be the same as a difference in TRUE mass (the estimator can be biased with environment). For every
catalogue and sample (all = n_mem >= 2, sel = `selected`) this records, per environment bin:

  t1..t3   the wp tertiles (delta_ex_5 ranked in z slices of 0.02, as wp_groups.py)
  m1..m3   mass-matched tertiles: delta_ex_5 ranked in cells of (z slice 0.02) x (logM_ml 0.2 dex), so the
           three bins share the parent's joint (z, logM_ml) distribution up to cell granularity
  w1..w3   the t1..t3 groups re-weighted, per (z slice, logM_ml 0.2 dex) cell, to the parent's
           distribution (weights = parent / (3 x bin) counts; weight 0 in cells lacking any tertile; usable as wp weights)

and for each: histograms of logM_ml and of true_logM (M200b of the halo giving most members; mocks
only), fraction of groups that are the primary match of their halo (true_primary), fraction 'embedded'
(true_logM > logM_ml + 0.5: fragments of a bigger halo), weighted medians. Per family, 2-D histograms
of the residual true - est in bins of estimated mass and est - true in bins of true mass.

Catalogues: out/gama/* (no truth), out/mocks/*/*_g??_groups (110 copies with truth),
abacus_all/out/ab*_g00_groups (1298 phases, truth off: estimated mass only).
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from wp_groups import DZ, tertiles

E = np.round(np.arange(11.0, 15.61, 0.1), 2)          # 1-D histogram edges (log10 Msun/h)
E2 = np.round(np.arange(11.0, 15.51, 0.25), 2)        # residual-statistics mass bins
ED = np.round(np.arange(-2.0, 2.001, 0.05), 3)        # residual bins
CELL = 0.2                                            # logM_ml width of the matching cells
COLS = ["n_mem", "z", "logM_ml", "selected", "delta_ex_5", "true_logM", "true_primary"]


def family(path):
    n = os.path.basename(path).replace("_groups.parquet", "")
    if "/abacus_all/" in path:
        return "ab_all"
    if "/out/gama/" in path:
        return n                                       # gama_Tr3, gama_Tab3000
    if n.startswith("ab"):
        return "ab_small"
    return "sah_" + n.split("_")[1]                    # sah_satnfw, sah_satparticles


def cell_rank(z, m, d):
    """tertile of d inside (z slice) x (logM_ml cell); -1 where the cell has < 3 groups"""
    key = np.floor(z / DZ).astype(int) * 1000 + np.floor(m / CELL).astype(int)
    lab = np.full(len(z), -1)
    for k in np.unique(key):
        idx = np.flatnonzero((key == k) & np.isfinite(d))
        if len(idx) < 3:
            continue
        r = np.argsort(np.argsort(d[idx], kind="stable"), kind="stable")
        lab[idx] = np.minimum((3 * r) // len(idx), 2)
    return lab


def weights(z, m, lab):
    """per-group weight bringing each tertile's (z, logM_ml) distribution to the parent's"""
    key = np.floor(z / DZ).astype(int) * 1000 + np.floor(m / CELL).astype(int)
    w = np.zeros(len(z))
    for k in np.unique(key):
        c = key == k
        if not all((c & (lab == t)).any() for t in range(3)):
            continue                                   # a cell missing a tertile cannot be matched: weight 0
        for t in range(3):
            ct = c & (lab == t)
            w[ct] = c.sum() / (3.0 * ct.sum())
    return w


def wmed(x, w):
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return np.nan
    o = np.argsort(x[ok])
    c = np.cumsum(w[ok][o])
    return float(x[ok][o][np.searchsorted(c, 0.5 * c[-1])])


def hist(x, w, e):
    ok = np.isfinite(x)
    return np.histogram(np.clip(x[ok], e[0] + 1e-6, e[-1] - 1e-6), e, weights=w[ok])[0]


def one(args):
    path, zmin, zmax = args
    names = pq.read_schema(path).names
    G = pq.read_table(path, columns=[c for c in COLS if c in names]).to_pandas()
    for c in ("true_logM", "true_primary"):
        if c not in G:
            G[c] = np.nan
    G = G[(G.z > zmin) & (G.z < zmax) & (G.n_mem >= 2)].reset_index(drop=True)
    out, h2 = {}, {}
    for p, pm in {"all": np.ones(len(G), bool), "sel": G.selected.values.astype(bool)}.items():
        P = G[pm]
        z, m, d = P.z.values, P.logM_ml.values, P.delta_ex_5.values.astype(float)
        tr = P.true_logM.values.astype(float)
        prim = P.true_primary.values.astype(float)
        lt, lm = tertiles(z, d), cell_rank(z, m, d)
        wt = weights(z, m, lt)
        subs = {p: (np.ones(len(P), bool), np.ones(len(P)))}
        for k in range(3):
            subs[f"{p}_t{k + 1}"] = (lt == k, np.ones(len(P)))
            subs[f"{p}_m{k + 1}"] = (lm == k, np.ones(len(P)))
            subs[f"{p}_w{k + 1}"] = (lt == k, wt)
        for s, (sm, w0) in subs.items():
            w = w0[sm]
            x, y, pr = m[sm], tr[sm], prim[sm]
            r = {"n": int(sm.sum()), "sumw": float(w.sum()), "hml": hist(x, w, E), "htr": hist(y, w, E),
                 "med_ml": wmed(x, w), "med_tr": wmed(y, w), "med_z": wmed(z[sm], w),
                 "med_delta": wmed(d[sm], w)}
            t = np.isfinite(y)
            r["ftruth"] = float(w[t].sum() / max(w.sum(), 1e-30))
            r["fprim"] = float((w[t] * pr[t]).sum() / max(w[t].sum(), 1e-30)) if t.any() else np.nan
            r["fembed"] = float((w[t] * (y[t] > x[t] + 0.5)).sum() / max(w[t].sum(), 1e-30)) if t.any() else np.nan
            r["mean_res"] = float((w[t] * (y[t] - x[t])).sum() / max(w[t].sum(), 1e-30)) if t.any() else np.nan
            out[s] = r
            if t.any():
                h2[s] = (np.histogram2d(np.clip(x[t], E2[0], E2[-1] - 1e-6), np.clip(y[t] - x[t], ED[0], ED[-1] - 1e-6),
                                        [E2, ED], weights=w[t])[0],
                         np.histogram2d(np.clip(y[t], E2[0], E2[-1] - 1e-6), np.clip(x[t] - y[t], ED[0], ED[-1] - 1e-6),
                                        [E2, ED], weights=w[t])[0])
    return path, out, h2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--zmin", type=float, default=0.05); ap.add_argument("--zmax", type=float, default=0.4)
    ap.add_argument("--nproc", type=int, default=16)
    a = ap.parse_args()
    W = a.work.rstrip("/")
    files = (sorted(glob.glob(f"{W}/out/gama/*_groups.parquet")) + sorted(glob.glob(f"{W}/out/mocks/*/*_g??_groups.parquet"))
             + sorted(glob.glob(f"{W}/abacus_all/out/ab*_g00_groups.parquet")))
    with Pool(a.nproc) as pool:
        res = pool.map(one, [(f, a.zmin, a.zmax) for f in files], chunksize=4)
    samples = list(res[0][1].keys())
    fam = np.array([family(f) for f, _, _ in res])
    out = {"files": np.array([os.path.basename(f) for f, _, _ in res]), "family": fam, "samples": np.array(samples),
           "edges": E, "edges2": E2, "edges_res": ED,
           "meta": json.dumps({"zmin": a.zmin, "zmax": a.zmax, "dz_slice": DZ, "cell_logm": CELL, "split": "delta_ex_5"})}
    for s in samples:
        for k in res[0][1][s]:
            out[f"{k}_{s}"] = np.array([r[s][k] for _, r, _ in res])
    for f in np.unique(fam):
        idx = np.flatnonzero(fam == f)
        for s in samples:
            hs = [res[i][2][s] for i in idx if s in res[i][2]]
            if hs:
                out[f"res_est_{f}_{s}"] = np.sum([h[0] for h in hs], 0)
                out[f"res_true_{f}_{s}"] = np.sum([h[1] for h in hs], 0)
    np.savez_compressed(a.out, **out)
    print(f"{len(files)} catalogues -> {a.out}; families", {f: int((fam == f).sum()) for f in np.unique(fam)})


if __name__ == "__main__":
    main()
