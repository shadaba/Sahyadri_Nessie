"""Compare the Nessie groups of GAMA with the GAMA-like mocks and with the GAMA G3C catalogue.

    python compare_gama.py WORK GAMA_DIR

Reads WORK/out/gama/gama_T{r3,ab3000}_{groups,members}.parquet, WORK/out/mocks/<mock>/<mock>_gNN_*,
GAMA_DIR/G3C{Gal,FoFGroup}v10.fits. Writes WORK/compare/: figures, summary.json, and
gama_vs_g3c.csv (one row per G3C group with N >= 2 at z < 0.4 with its best Nessie match).
Mock bands: median and 16-84% of the GAMA-footprint copies (cosmic variance at GAMA's volume).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.table import Table

W, GD = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
O = f"{W}/compare"
os.makedirs(O, exist_ok=True)
AREA = 179.936
ZB = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]
NB = np.array([2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40, 60, 100, 200])
MB = np.arange(12.4, 15.21, 0.2)
ZE = np.arange(0, 0.401, 0.02)
GC = ["group_id", "n_mem", "z", "logM_ml", "p_good", "selected", "sigma_v", "r50", "logL_tot", "gap12",
      "delta_ex_10", "pct_10"]


def binmed(x, y, bins, nmin=8):
    i = np.digitize(x, bins) - 1
    return np.array([np.nanmedian(y[i == k]) if (i == k).sum() >= nmin else np.nan for k in range(len(bins) - 1)])


def stats(gpath):
    G = pq.read_table(gpath, columns=GC).to_pandas()
    M = pq.read_table(gpath[:-len("_groups.parquet")] + "_members.parquet", columns=["group_id", "z_used", "absmag_r"]).to_pandas()
    S = G[G.selected]
    r = {"n_gal": len(M), "n_g2": int((G.n_mem >= 2).sum()), "n_g5": int((G.n_mem >= 5).sum()), "n_sel": len(S)}
    r["nz_gal"] = np.histogram(M.z_used, ZE)[0] / AREA
    r["nz_sel"] = np.histogram(S.z, ZE)[0] / AREA
    r["nz_g5"] = np.histogram(G.z[G.n_mem >= 5], ZE)[0] / AREA
    zg = M.z_used.values
    ing = M.group_id.values >= 0
    nmem = M.group_id.map(G.set_index("group_id").n_mem).fillna(1).values
    r["fgrp2"] = np.array([np.mean(nmem[(zg >= a) & (zg < b)] >= 2) for a, b in zip(ZE[:-1], ZE[1:])])
    r["fgrp5"] = np.array([np.mean(nmem[(zg >= a) & (zg < b)] >= 5) for a, b in zip(ZE[:-1], ZE[1:])])
    r["lf"] = np.histogram(M.absmag_r[(zg > 0.02) & (zg < 0.1)], np.arange(-24, -15.9, 0.25))[0] / AREA
    for a, b in ZB:
        t = f"{a:.1f}"
        g = G[(G.z >= a) & (G.z < b)]
        r[f"mult_{t}"] = np.histogram(g.n_mem, NB)[0] / AREA
        r[f"mf_{t}"] = np.histogram(S.logM_ml[(S.z >= a) & (S.z < b)], MB)[0] / AREA
    lo = G[(G.z < 0.2) & (G.n_mem >= 3)]
    for c in ("sigma_v", "r50", "logL_tot", "gap12", "delta_ex_10", "logM_ml"):
        r[f"vsN_{c}"] = binmed(lo.n_mem.values.astype(float), lo[c].values.astype(float), NB[1:])
    s = S[S.z < 0.2]
    for c in ("sigma_v", "r50", "logL_tot", "delta_ex_10"):
        r[f"vsM_{c}"] = binmed(s.logM_ml.values, s[c].values.astype(float), MB)
    sc = os.path.join(os.path.dirname(gpath), "scores_by_z.csv")
    if os.path.exists(sc):
        d = pd.read_csv(sc)
        d = d[(d.nmin == 5) & (d.logm == 13.0) & (d["mass"] == "ml+junk")]
        r["purity"] = d.purity.values
        r["completeness"] = d.completeness.values
    return r


def family(path):
    m = os.path.basename(os.path.dirname(path))
    return "abacus" if m.startswith("ab") else "sahyadri_" + m.split("_")[1]


# ---------------------------------------------------------------- mocks and GAMA
mocks = {}
for g in sorted(glob.glob(f"{W}/out/mocks/*/*_groups.parquet")):
    mocks.setdefault(family(g), []).append(stats(g))
gama = {T: stats(f"{W}/out/gama/gama_T{T}_groups.parquet") for T in ("r3", "ab3000")
        if os.path.exists(f"{W}/out/gama/gama_T{T}_groups.parquet")}
print({k: len(v) for k, v in mocks.items()}, list(gama))

# ---------------------------------------------------------------- G3C comparison
g3g = Table.read(f"{GD}/G3CGalv10.fits").to_pandas()
g3 = Table.read(f"{GD}/G3CFoFGroupv10.fits").to_pandas()
cmp_rows = {}
for T in gama:
    mem = pq.read_table(f"{W}/out/gama/gama_T{T}_members.parquet", columns=["CATAID", "group_id"]).to_pandas()
    grp = pq.read_table(f"{W}/out/gama/gama_T{T}_groups.parquet",
                        columns=["group_id", "n_mem", "z", "logM_ml", "selected"]).to_pandas()
    nmem = mem.group_id.map(grp.set_index("group_id").n_mem)
    mem["ng"] = nmem.fillna(1).astype(int)
    x = g3g[["CATAID", "GroupID"]].merge(mem, on="CATAID", how="inner")      # galaxies in both samples
    x["GroupID"] = x.GroupID.astype(int)
    G3 = g3[(g3.Zfof < 0.4)].set_index("GroupID")
    x = x[x.GroupID.isin(G3.index) | (x.GroupID == 0)]
    # pair statistics: fraction of G3C co-members that are co-members in Nessie and vice versa
    def pairs(a, b):
        d = pd.DataFrame({"a": a, "b": b})
        d = d[d.a > 0]
        n_a = d.groupby("a").size()
        tot = (n_a * (n_a - 1) / 2).sum()
        both = d.groupby(["a", "b"]).size()
        both = both[both.index.get_level_values("b") >= 0]
        return float((both * (both - 1) / 2).sum() / tot)
    p_g3_in_nes = pairs(x.GroupID.values, x.group_id.values)
    p_nes_in_g3 = pairs(np.where(x.group_id >= 0, x.group_id + 1, 0), np.where(x.GroupID > 0, x.GroupID, -1))
    # group matching: for each G3C group the Nessie group holding most of its members
    gm = x[x.GroupID > 0].copy()
    cnt = gm[gm.group_id >= 0].groupby(["GroupID", "group_id"]).size().rename("nshared").reset_index()
    best = cnt.sort_values("nshared", ascending=False).drop_duplicates("GroupID")
    best = best.merge(grp, on="group_id", how="left")
    best["n_g3"] = best.GroupID.map(G3.Nfof)
    best["f_g3"] = best.nshared / best.n_g3                   # fraction of the G3C group in the Nessie group
    best["f_nes"] = best.nshared / best.n_mem                 # fraction of the Nessie group in the G3C group
    best["bij"] = (best.f_g3 > 0.5) & (best.f_nes > 0.5)
    best["MassA"] = best.GroupID.map(G3.MassA)
    best["Zfof"] = best.GroupID.map(G3.Zfof)
    best.to_csv(f"{O}/gama_T{T}_vs_g3c.csv", index=False)
    res = {"pairs_g3c_also_nessie": p_g3_in_nes, "pairs_nessie_also_g3c": p_nes_in_g3}
    for nmin in (2, 5, 10):
        g = G3[G3.Nfof >= nmin]
        b = best[best.n_g3 >= nmin]
        res[f"g3c_N{nmin}"] = int(len(g))
        res[f"g3c_N{nmin}_bijective"] = float(b.bij.sum() / len(g))
        nes = grp[(grp.n_mem >= nmin) & (grp.z < 0.4)]
        bb = best[best.bij]
        res[f"nessie_N{nmin}"] = int(len(nes))
        res[f"nessie_N{nmin}_bijective"] = float(bb[bb.n_mem >= nmin].group_id.nunique() / max(len(nes), 1))
    bb = best[best.bij & (best.n_g3 >= 5) & np.isfinite(best.MassA) & (best.MassA > 0)]
    dm = bb.logM_ml - np.log10(bb.MassA)
    res["logMml_minus_logMassA_median"] = float(np.nanmedian(dm))
    res["logMml_minus_logMassA_scatter"] = float(0.5 * np.diff(np.nanpercentile(dm, [16, 84]))[0])
    res["n_galaxies_common"] = int(len(x))
    cmp_rows[T] = res
    print("G3C vs Nessie", T, json.dumps(res, indent=1))

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

col = {"sahyadri_satnfw": "#2a6fdb", "sahyadri_satparticles": "#7fb0f0", "abacus": "#d9622b"}
lab = {"sahyadri_satnfw": "Sahyadri NFW sat.", "sahyadri_satparticles": "Sahyadri particle sat.",
       "abacus": "AbacusSummit"}
fams = [f for f in col if f in mocks]


def band(ax, x, key, log=False, idx=None):
    for f in fams:
        a = np.array([d[key] for d in mocks[f]], float)
        if log:
            a = np.log10(np.where(a > 0, a, np.nan))
        lo, md, hi = np.nanpercentile(a, [16, 50, 84], axis=0)
        ax.plot(x, md, color=col[f], lw=1.4, label=f"{lab[f]} ({len(a)})")
        ax.fill_between(x, lo, hi, color=col[f], alpha=0.22, lw=0)
    for T, ls in (("r3", "o"), ("ab3000", "s")):
        if T in gama:
            v = np.asarray(gama[T][key], float)
            if log:
                v = np.log10(np.where(v > 0, v, np.nan))
            ax.plot(x, v, ls + "-" if T == "r3" else ls + "--", color="k", ms=3.5, lw=1,
                    mfc="k" if T == "r3" else "none", label=f"GAMA (model T_{T})")


zc = 0.5 * (ZE[1:] + ZE[:-1])
fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
band(axs[0, 0], zc, "nz_gal", log=True); axs[0, 0].set_title("galaxies"); axs[0, 0].set_ylabel("log N / deg² / Δz=0.02")
band(axs[0, 1], zc, "nz_g5", log=True); axs[0, 1].set_title("groups N ≥ 5")
band(axs[0, 2], zc, "nz_sel", log=True); axs[0, 2].set_title("selected groups")
band(axs[1, 0], zc, "fgrp2"); axs[1, 0].set_title("fraction of galaxies in groups N ≥ 2")
band(axs[1, 1], zc, "fgrp5"); axs[1, 1].set_title("fraction of galaxies in groups N ≥ 5")
lb = np.arange(-24, -15.9, 0.25)
band(axs[1, 2], 0.5 * (lb[1:] + lb[:-1]), "lf", log=True); axs[1, 2].set_title("galaxies 0.02 < z < 0.1")
axs[1, 2].set_xlabel("M_r − 5 log h"); axs[1, 2].set_xlim(-23.5, -16)
for ax in axs.ravel()[:5]:
    ax.set_xlabel("z")
for ax in axs.ravel():
    ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7)
fig.suptitle("GAMA (r < 19.8, 180 deg²) and GAMA-like mocks: band = 16–84% over footprint copies", fontsize=10)
fig.tight_layout(); fig.savefig(f"{O}/fig_gama_counts.png", dpi=130); plt.close(fig)

nc = np.sqrt(NB[1:] * NB[:-1])
fig, axs = plt.subplots(2, 4, figsize=(18, 8))
for k, (a, b) in enumerate(ZB):
    t = f"{a:.1f}"
    band(axs[0, k], nc, f"mult_{t}", log=True); axs[0, k].set_xscale("log")
    axs[0, k].set_title(f"multiplicity {a}<z<{b}"); axs[0, k].set_xlabel("N members"); axs[0, k].set_ylabel("log groups/deg²/bin")
    band(axs[1, k], 0.5 * (MB[1:] + MB[:-1]), f"mf_{t}", log=True)
    axs[1, k].set_title(f"selected groups {a}<z<{b}"); axs[1, k].set_xlabel("log M_ml"); axs[1, k].set_ylabel("log groups/deg²/0.2 dex")
for ax in axs.ravel():
    ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{O}/fig_gama_multiplicity.png", dpi=130); plt.close(fig)

fig, axs = plt.subplots(2, 4, figsize=(18, 8))
for ax, c, yl in zip(axs[0], ("sigma_v", "r50", "logL_tot", "logM_ml"), ("σ_v [km/s]", "r50 [Mpc/h]", "log L_tot", "log M_ml")):
    band(ax, np.sqrt(NB[1:-1] * NB[2:]), f"vsN_{c}")
    ax.set_xscale("log"); ax.set_xlabel("N members (z < 0.2)"); ax.set_ylabel(yl + " median")
for ax, c, yl in zip(axs[1], ("sigma_v", "r50", "logL_tot", "delta_ex_10"), ("σ_v [km/s]", "r50 [Mpc/h]", "log L_tot", "δ_ex,10")):
    band(ax, 0.5 * (MB[1:] + MB[:-1]), f"vsM_{c}")
    ax.set_xlabel("log M_ml (selected, z < 0.2)"); ax.set_ylabel(yl + " median"); ax.set_xlim(13, 15)
for ax in axs.ravel():
    ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{O}/fig_gama_scaling.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- summary
def q(f, key, fn=lambda v: v):
    a = np.array([fn(d[key]) for d in mocks[f]], float)
    return [float(np.median(a)), float(np.percentile(a, 16)), float(np.percentile(a, 84))]


summ = {"gama": {T: {k: (float(v) if np.ndim(v) == 0 else None) for k, v in d.items()} for T, d in gama.items()},
        "mocks": {f: {k: q(f, k) for k in ("n_gal", "n_g2", "n_g5", "n_sel")} for f in fams},
        "g3c": cmp_rows}
for f in fams:
    if "purity" in mocks[f][0]:
        P = np.array([d["purity"] for d in mocks[f]]); C = np.array([d["completeness"] for d in mocks[f]])
        summ["mocks"][f]["purity_by_z"] = np.nanmedian(P, 0).round(3).tolist()
        summ["mocks"][f]["completeness_by_z"] = np.nanmedian(C, 0).round(3).tolist()
        summ["mocks"][f]["purity_spread_full"] = [float(np.percentile(P[:, -1], 16)), float(np.percentile(P[:, -1], 84))]
        summ["mocks"][f]["completeness_spread_full"] = [float(np.percentile(C[:, -1], 16)), float(np.percentile(C[:, -1], 84))]
for T, d in gama.items():
    summ["gama"][T]["fgrp2_z<0.2"] = float(np.mean(d["fgrp2"][:10]))
    summ["gama"][T]["fgrp5_z<0.2"] = float(np.mean(d["fgrp5"][:10]))
for f in fams:
    summ["mocks"][f]["fgrp2_z<0.2"] = q(f, "fgrp2", lambda v: np.mean(v[:10]))
    summ["mocks"][f]["fgrp5_z<0.2"] = q(f, "fgrp5", lambda v: np.mean(v[:10]))
json.dump(summ, open(f"{O}/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
