"""Figures for a Nessie validation run.

python plot_results.py grid METRICS.csv[,METRICS2.csv] OUT.png
    heatmaps over (b0, r0) of S_total and population purity/completeness
python plot_results.py scan METRICS.csv[,...] OUT.png [metric1,metric2,...]
    heatmaps over (b0, r0), one row per luminosity exponent nu
python plot_results.py match GROUPTABLE.parquet HALOTABLE.parquet OUT.png [zmax]
    completeness vs true halo mass and purity vs Nessie mass, for N >= 2, 3, 5
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3 (validated all-pairs)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})


def grid(csvs, out):
    df = pd.concat([pd.read_csv(c) for c in csvs.split(",")]).sort_values(["b0", "r0"])
    panels = [("S_tot_N2", "S_total (N≥2)"), ("S_tot_N5", "S_total (N≥5)"),
              ("comp_N5_M13.0", "Completeness, M≥10^13, N≥5"),
              ("pur_N5_M13.0", "Purity, M_est≥10^13, N≥5"),
              ("compbij_N5_M13.0", "Bijective completeness, M≥10^13, N≥5"),
              ("purbij_N5_M13.0", "Bijective purity, M_est≥10^13, N≥5")]
    b0s, r0s = np.sort(df.b0.unique()), np.sort(df.r0.unique())
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for ax, (col, title) in zip(axs.flat, panels):
        m = df.pivot(index="b0", columns="r0", values=col).reindex(index=b0s, columns=r0s)
        im = ax.imshow(m.values, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(r0s)), [f"{r:g}" for r in r0s])
        ax.set_yticks(range(len(b0s)), [f"{b:g}" for b in b0s])
        ax.set_xlabel("r0"); ax.set_ylabel("b0"); ax.set_title(title, color=TEXT, fontsize=10)
        for i in range(len(b0s)):
            for j in range(len(r0s)):
                v = m.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 else TEXT)
    fig.colorbar(im, ax=axs, shrink=0.6, label="score")
    fig.savefig(out, dpi=130)


def match(gfile, hfile, out, zmax=0.2):
    g, h = pd.read_parquet(gfile), pd.read_parquet(hfile)
    h = h[h.z_halo < zmax]
    g = g[g.z_grp < zmax]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    bins = np.arange(12.0, 15.01, 0.25)
    mid = 0.5 * (bins[1:] + bins[:-1])
    for k, nmin in enumerate([2, 3, 5]):
        hs = h[h.n >= nmin]
        lm = np.log10(hs.M200B)
        idx = np.digitize(lm, bins) - 1
        for col, ls, lab in [("rec", "-", "majority"), ("rec_bij", "--", "bijective")]:
            f = [hs[col][idx == i].mean() if (idx == i).sum() >= 10 else np.nan for i in range(len(mid))]
            axs[0].plot(mid, f, ls=ls, color=SERIES[k], label=f"N≥{nmin}, {lab}")
        gs = g[g.n >= nmin]
        le = np.log10(gs.M_est.clip(lower=1e8))
        idx = np.digitize(le, bins) - 1
        for col, ls in [("loose", "-"), ("bij", "--")]:
            f = [gs[col][idx == i].mean() if (idx == i).sum() >= 10 else np.nan for i in range(len(mid))]
            axs[1].plot(mid, f, ls=ls, color=SERIES[k])
    axs[0].set(xlabel="log M200b true [h⁻¹M☉]", ylabel="completeness", ylim=(0, 1.02),
               title="Halos recovered (members in catalogue ≥ N)")
    axs[1].set(xlabel="log M_est Nessie [h⁻¹M☉]", ylabel="purity", ylim=(0, 1.02),
               title="Found groups matched (size ≥ N)")
    axs[0].legend(fontsize=8, frameon=False)
    gs = g[(g.n >= 5)]
    axs[2].scatter(np.log10(gs.M_best), np.log10(gs.M_est.clip(lower=1e8)), s=3, alpha=0.3,
                   color=SERIES[0], edgecolors="none")
    axs[2].plot([11, 15.5], [11, 15.5], color=TEXT2, lw=1)
    axs[2].set(xlim=(11.5, 15.3), ylim=(10.5, 16), xlabel="log M200b of matched halo",
               ylabel="log M_est Nessie", title="Mass estimate, groups with N≥5")
    fig.savefig(out, dpi=130)


def scan(csvs, out, metrics=("fom_N5_M13.0", "fombij_N5_M13.0", "S_tot_N5", "fom_N3_M13.0")):
    df = pd.concat([pd.read_csv(c) for c in csvs.split(",")])
    if "nu" not in df:
        df["nu"] = 0.0
    nus, b0s, r0s = np.sort(df.nu.unique()), np.sort(df.b0.unique()), np.sort(df.r0.unique())
    fig, axs = plt.subplots(len(nus), len(metrics), figsize=(3.4 * len(metrics), 2.6 * len(nus)),
                            constrained_layout=True, squeeze=False)
    for i, nu in enumerate(nus):
        d = df[df.nu == nu]
        for j, col in enumerate(metrics):
            ax = axs[i, j]
            m = d.pivot_table(index="b0", columns="r0", values=col).reindex(index=b0s, columns=r0s)
            im = ax.imshow(m.values, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.grid(False)
            ax.set_xticks(range(len(r0s)), [f"{r:g}" for r in r0s])
            ax.set_yticks(range(len(b0s)), [f"{b:g}" for b in b0s])
            best = np.nanmax(m.values)
            for a in range(len(b0s)):
                for b in range(len(r0s)):
                    v = m.values[a, b]
                    if np.isfinite(v):
                        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                                color="white" if v > 0.6 else TEXT,
                                fontweight="bold" if v == best else "normal")
            if i == 0:
                ax.set_title(col, color=TEXT, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"nu = {nu:g}\nb0")
            if i == len(nus) - 1:
                ax.set_xlabel("r0")
    fig.colorbar(im, ax=axs, shrink=0.5, label="score")
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        grid(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "scan":
        scan(sys.argv[2], sys.argv[3], *([sys.argv[4].split(",")] if len(sys.argv) > 4 else []))
    else:
        match(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 0.2)
