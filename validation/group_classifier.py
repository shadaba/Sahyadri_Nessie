"""Can a group-level classifier remove junk groups? Train on one mock, test on others.

python group_classifier.py TRAIN_REGION TRAIN_PREFIX TEST_REGION:TEST_PREFIX[,...] [nmin=5] [logM=13] [zmax=0.2] [gmin=nmin]

For selected groups (n >= nmin, z < zmax, M_sel >= 10^logM) the label is "good" (uniq and majority
halo M200b >= 10^(logM-0.5), as in run_nessie.R). Features use only observables: multiplicity,
redshift, calibrated mass, total and BCG luminosity, magnitude gap, BCG luminosity fraction, radii
and velocity dispersion relative to the R200b/sigma implied by M_sel, spatial offset of the BCG.
Groups whose score falls below a threshold are dropped (only groups with M_sel >= 10^logM can be
dropped); purity and completeness are then recomputed as in run_nessie.R. gmin < nmin relaxes the
richness required of the group that recovers a halo (halos still need >= nmin members), the
richness analogue of the 0.5 dex mass tolerance.
"""
import glob
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier

H, OM = 0.6736, 0.3138
nmin = int(sys.argv[4]) if len(sys.argv) > 4 else 5
lm = float(sys.argv[5]) if len(sys.argv) > 5 else 13.0
zmax = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2
gmin = int(sys.argv[7]) if len(sys.argv) > 7 else nmin
FEAT = ["n", "z_grp", "lmsel", "logL", "bcg_absmag", "gap12", "bcg_frac", "r50n", "r100n", "rsign",
        "sign", "has_sig", "n_bright", "conc"]


def load(region, prefix):
    G = pd.read_parquet(glob.glob(prefix + "_grouptable_*.parquet")[0])
    Hh = pd.read_parquet(glob.glob(prefix + "_halotable_*.parquet")[0])
    gal = pq.read_table(region, columns=["R_MAG_ABS"]).to_pandas()
    gal["group_id"] = pq.read_table(glob.glob(prefix + "_groups_*.parquet")[0],
                                    columns=["group_id"]).column(0).to_numpy()
    m = gal[gal.group_id >= 0].sort_values(["group_id", "R_MAG_ABS"])
    m["rank"] = m.groupby("group_id").cumcount()
    m1 = m[m["rank"] == 0].set_index("group_id").R_MAG_ABS
    m2 = m[m["rank"] == 1].set_index("group_id").R_MAG_ABS
    L = 10 ** (-0.4 * (m.R_MAG_ABS + 20))
    Ltot = L.groupby(m.group_id).sum()
    G = G.set_index("group_id")
    G["gap12"] = (m2 - m1).reindex(G.index)
    G["bcg_frac"] = (10 ** (-0.4 * (m1 + 20)) / Ltot).reindex(G.index)
    G["n_bright"] = (m.R_MAG_ABS < -20.5).groupby(m.group_id).sum().reindex(G.index)
    G = G.reset_index()
    G["lmsel"] = np.log10(G.M_sel)
    G["logL"] = -0.4 * G.tot_absmag
    R = (3 * G.M_sel / (4 * np.pi * 200 * 2.775e11 * OM)) ** (1 / 3)        # Mpc/h
    sig = np.sqrt(4.301e-9 * G.M_sel / (2 * R / (1 + G.z_grp)))
    G["r50n"], G["r100n"], G["rsign"] = G.r50 * H / R, G.r100 * H / R, G.rsigma * H / R
    G["sign"] = G.sigma_v / sig
    G["has_sig"] = (G.sigma_v > 0).astype(int)
    G["conc"] = G.r50 / G.r100.clip(lower=1e-6)
    G["sel"] = (G.n >= nmin) & (G.z_grp < zmax) & (G.lmsel >= lm)
    G["good"] = G.uniq & (G.M_best >= 10 ** (lm - 0.5))
    return G, Hh


def scores(G, Hh, keep):
    """purity, completeness with group acceptance mask keep (indexed like G)"""
    acc = G.sel & keep
    pur = G[acc].good.mean()
    ok_g = set(G.group_id[keep | (G.lmsel < lm)])
    t = Hh[(Hh.M200B >= 10**lm) & (Hh.n >= nmin) & (Hh.z_halo < zmax)]
    comp = np.mean(t.rec & (t.g_n >= gmin) & (t.g_M_sel >= 10 ** (lm - 0.5)) & t.best_group.isin(ok_g))
    return pur, comp, acc.sum()


Gtr, _ = load(sys.argv[1], sys.argv[2])
tr = Gtr[Gtr.sel]
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                     l2_regularization=1.0, random_state=0)
clf.fit(tr[FEAT], tr.good)
print(f"train: {len(tr)} selected groups, good fraction {tr.good.mean():.3f}")

for spec in sys.argv[3].split(","):
    region, prefix = spec.split(":")
    G, Hh = load(region, prefix)
    p = clf.predict_proba(G[FEAT])[:, 1]
    print(f"\ntest {prefix}")
    print(" cut    purity  complete  fom    n_sel")
    for cut in [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        pur, comp, ns = scores(G, Hh, pd.Series(p >= cut, index=G.index))
        print(f" {cut:.1f}   {pur:.3f}   {comp:.3f}    {2*pur*comp/(pur+comp):.3f}  {ns}")
    imp = pd.Series(np.abs(np.corrcoef(np.column_stack([G[G.sel][FEAT].fillna(0).values, p[G.sel]]).T)[-1, :-1]),
                    index=FEAT).sort_values(ascending=False)
    print(" |corr(feature, score)|:", imp.round(2).head(6).to_dict())
