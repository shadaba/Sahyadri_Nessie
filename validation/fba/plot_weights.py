"""Figure of the group-weight test (fba_weights.py outputs).

    python plot_weights.py FIGDIR train_r4.json train_r3.json
-> FIGDIR/fba_weights.png: wp of the weighted selected groups over that of the true halos, and their
n(z) over the true n(z); mean over the test mocks, band = range over the mocks.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # categorical slots 1-4 (validated)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})

figdir = sys.argv[1]
tests = [x for f in sys.argv[2:] for x in json.load(open(f))["test"].values()]
rp = np.array(json.load(open(sys.argv[2]))["rp"])
S = [("none", "unweighted", C[0], "-", "o"),
     ("pc", "purity x completeness (data)", C[2], "--", "s"),
     ("oracle", "oracle: true M, z", C[1], ":", "^"),
     ("oracle_cp", "oracle + local completeness", C[3], "-.", "D")]

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
a = ax[0]
for k, lab, c, ls, mk in S:
    q = np.array([t["ratio"][k] for t in tests])
    a.fill_between(rp, q.min(0), q.max(0), color=c, alpha=0.15, lw=0)
    a.plot(rp, q.mean(0), color=c, lw=2, ls=ls, marker=mk, ms=3, label=lab)
e = np.mean([t["ratio_err"]["pc"] for t in tests], 0)
a.fill_between(rp, 1 - e, 1 + e, color=INK2, alpha=0.12, lw=0)
a.axhline(1, color=INK2, lw=0.8)
a.set_xscale("log"); a.set_xlabel(r"$r_p$ [Mpc/h]"); a.set_ylabel(r"$w_p$(weighted groups) / $w_p$(true halos)")
a.set_ylim(0.85, 1.35); a.grid(True, color=GRID, lw=0.6); a.legend(loc="upper left", fontsize=7)
a.set_title("centre-galaxy $w_p$ (grey: jackknife error)", fontsize=9, color=INK, loc="left")

a = ax[1]
ze = np.arange(0, 0.42, 0.04)
zc = 0.5 * (ze[1:] + ze[:-1])
for k, lab, c, ls, mk in [S[0], ("nz", "n(z) weights", C[1], ":", "^"), S[1]]:
    q = np.array([np.array(t["nz"][k]) / np.array(t["nz_T"]) for t in tests])
    a.fill_between(zc, q.min(0), q.max(0), color=c, alpha=0.15, lw=0)
    a.plot(zc, q.mean(0), color=c, lw=2, ls=ls, marker=mk, ms=3, label=lab)
a.axhline(1, color=INK2, lw=0.8)
a.set_xlabel("z"); a.set_ylabel("weighted N(z) / true N(z)")
a.set_ylim(0.6, 1.3); a.grid(True, color=GRID, lw=0.6); a.legend(loc="lower right", fontsize=7)
a.set_title("counts (band: range over %d test mocks)" % len(tests), fontsize=9, color=INK, loc="left")
fig.savefig(f"{figdir}/fba_weights.png", dpi=200)
