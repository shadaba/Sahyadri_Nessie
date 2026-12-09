"""Nessie vs calibrated (E3) group mass against the true halo mass, on a held-out mock.

python plot_mass_calib.py PREFIX COEF.json OUT.png [zmax=0.2]
PREFIX as in mass_calib.py (tables from run_nessie.R with tables=1); COEF.json from mass_calib.py.
Only groups that are the primary match of their majority halo (uniq) are shown.
"""
import glob
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

prefix, coef_file, out = sys.argv[1:4]
zmax = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
coef = np.array(json.load(open(coef_file))["coef"]["E3"])

g = pd.read_parquet(glob.glob(prefix + "_grouptable_*.parquet")[0])
g = g[g.uniq & (g.z_grp < zmax) & (g.n >= 3)]
L = -0.4 * g.tot_absmag.values - 10.5
z = g.z_grp.clip(lower=0.005).values
n = g.n.values.astype(float)
has = (g.sigma_v.values > 0).astype(float)
mr = np.where(has > 0, np.log10(g.M_raw.clip(lower=1e9).values) - 13, 0.0)
X = np.column_stack([np.ones_like(L), L, L**2, z, z * L, z**2, mr, has, 1 / np.sqrt(n), np.log10(n)])
lt = np.log10(g.M_best.values)
est = {"Nessie estimated_mass": np.log10(g.M_est.clip(lower=1e8).values), "calibrated (E3)": X @ coef}

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, constrained_layout=True)
bins = np.arange(12, 15.3, 0.25)
for ax, (name, le) in zip(axes, est.items()):
    ax.hexbin(lt, le, gridsize=60, extent=(12, 15.2, 11, 16), bins="log", cmap="Greys", mincnt=1)
    idx = np.digitize(lt, bins)
    c = [(bins[i - 1] + bins[i]) / 2 for i in range(1, len(bins)) if (idx == i).sum() > 10]
    q = [np.percentile(le[idx == i], [16, 50, 84]) for i in range(1, len(bins)) if (idx == i).sum() > 10]
    q = np.array(q)
    ax.plot(c, q[:, 1], color="#1f5fa8", lw=2, label="median")
    ax.fill_between(c, q[:, 0], q[:, 2], color="#1f5fa8", alpha=0.25, lw=0, label="16-84%")
    ax.plot([11, 16], [11, 16], color="#c0392b", lw=1, ls="--", label="1:1")
    ax.set(xlim=(12, 15.2), ylim=(11, 16), title=name, xlabel=r"true $\log M_{200b}$ [$h^{-1}M_\odot$]")
    ax.text(0.04, 0.95, f"scatter (N>=3) {np.std(le - lt):.2f} dex", transform=ax.transAxes, va="top")
axes[0].set_ylabel(r"group $\log M$ [$h^{-1}M_\odot$]")
axes[0].legend(loc="lower right", frameon=False)
fig.savefig(out, dpi=130)
