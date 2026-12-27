"""Figures of the missed-halo analysis (fba_missed.py outputs).

    python plot_missed.py OUTDIR FIGDIR  RUN1.json [RUN2.json ...]
-> FIGDIR/fba_missed_wp.png, FIGDIR/fba_missed_recovery.png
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
R = [json.load(open(f)) for f in sys.argv[2:]]
names = [r["run"].split("/")[-1].split("-full")[0] for r in R]
rp = np.array(R[0]["rp"])

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
a = ax[0]
for (k, lab, c, ls) in [("T", "true halos", C[0], "-"), ("SEL_pure", "selected, pure", C[2], "--"),
                        ("SEL_junk", "selected, junk", C[1], ":")]:
    w = np.mean([np.array(r["wp"][k]) for r in R], 0)
    a.plot(rp, rp * w, color=c, lw=2, ls=ls, marker="o", ms=3, label=lab)
a.set_xscale("log")
a.set_xlabel(r"$r_p$ [Mpc/h]"); a.set_ylabel(r"$r_p\,w_p$ [(Mpc/h)$^2$]")
a.set_ylim(100, 290); a.grid(True, color=GRID, lw=0.6); a.legend(loc="upper center", ncol=3, fontsize=7, handlelength=2.2)
a.set_title("centre-galaxy cross-correlation", fontsize=9, color=INK, loc="left")

a = ax[1]
pairs = [("SEL", "T", "selected / true", C[0], "-", "o"),
         ("SEL_pure", "T", "pure / true", C[2], "--", "s"),
         ("SEL_junk", "T", "junk / true", C[1], ":", "^"),
         ("MISS", "REC_w", "missed / recovered (same M, z)", C[3], "-.", "D")]
for num, den, lab, c, ls, mk in pairs:
    q = np.array([np.array(r["wp"][num]) / np.array(r["wp"][den]) for r in R])
    a.fill_between(rp, q.min(0), q.max(0), color=c, alpha=0.18, lw=0)
    a.plot(rp, q.mean(0), color=c, lw=2, ls=ls, marker=mk, ms=3, label=lab)
a.axhline(1, color=INK2, lw=0.8)
a.set_xscale("log"); a.set_xlabel(r"$r_p$ [Mpc/h]"); a.set_ylabel(r"$w_p$ ratio")
a.set_ylim(0.2, 3.0); a.grid(True, color=GRID, lw=0.6); a.legend(loc="upper right", fontsize=7.5)
a.set_title("ratios (band: range over %d mocks)" % len(R), fontsize=9, color=INK, loc="left")
fig.savefig(f"{figdir}/fba_missed_wp.png", dpi=200)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
a = ax[0]
x = np.array([0.125, 0.375, 0.625, 0.875])
for (R_, c, ls, mk) in [(2, C[0], "-", "o"), (5, C[2], "--", "s"), (10, C[1], ":", "^")]:
    q = np.array([r[f"frec_vs_pct_{R_}"] for r in R])
    a.fill_between(x, q.min(0), q.max(0), color=c, alpha=0.18, lw=0)
    a.plot(x, q.mean(0), color=c, lw=2, ls=ls, marker=mk, ms=4, label=rf"$R={R_}$ Mpc/h")
a.set_xlabel(r"percentile of $\delta_R$ at fixed $M$, $z$ (quartiles)")
a.set_ylabel("fraction recovered"); a.set_xticks(x); a.set_xticklabels(["0-25", "25-50", "50-75", "75-100"])
a.set_ylim(0.65, 0.9); a.grid(True, color=GRID, lw=0.6); a.legend(loc="lower left")
a = ax[1]
keys = list(R[0]["frec_vs_fobs"])
q = np.array([[r["frec_vs_fobs"][k] for k in keys] for r in R])
xf = np.array([0.15, 0.375, 0.525, 0.675, 0.875])
a.fill_between(xf, q.min(0), q.max(0), color=C[0], alpha=0.18, lw=0)
a.plot(xf, q.mean(0), color=C[0], lw=2, marker="o", ms=4, label="all halos")
for cen, lab, c, mk in [("0", "central unobserved", C[1], "^"), ("1", "central observed", C[2], "s")]:
    v = np.mean([r["frec_vs_cenobs"][cen] for r in R])
    a.axhline(v, color=c, lw=1.2, ls="--")
    a.text(0.02, v + 0.004, f"{lab}: {v:.2f}", color=INK, fontsize=7.5, transform=a.get_yaxis_transform())
a.set_xlabel("observed fraction of the halo's targets"); a.set_ylabel("fraction recovered")
a.set_ylim(0.65, 0.92); a.grid(True, color=GRID, lw=0.6); a.legend(loc="lower right")
fig.savefig(f"{figdir}/fba_missed_recovery.png", dpi=200)
print("->", figdir, names)
