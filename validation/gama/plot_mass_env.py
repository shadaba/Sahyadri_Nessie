"""Figures and summary for mass_env.py.

    python plot_mass_env.py MASS_ENV.npz OUT_DIR

fig_massenv_hist.png     estimated and true mass distributions of the density tertiles (wp bins), and the
                         true mass of the mass-matched bins; mocks with truth pooled, GAMA estimated mass
fig_massenv_bias.png     median true - est at fixed estimated mass, and est - true at fixed true mass, per tertile
fig_massenv_shift.png    per-copy shift t3 - t1 of the median estimated and true mass, for the three ways of
                         binning (z only, mass-matched cells, mass weights); GAMA estimated shift marked
summary_mass_env.json    the numbers
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = np.load(sys.argv[1]); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
fam = d["family"]; E, E2, ED = d["edges"], d["edges2"], d["edges_res"]
meta = json.loads(str(d["meta"]))
TRUTH = ["sah_satnfw", "sah_satparticles", "ab_small"]
FLAB = {"sah_satnfw": "Sahyadri NFW sat.", "sah_satparticles": "Sahyadri particle sat.", "ab_small": "AbacusSummit (10 ph x 5)",
        "ab_all": "AbacusSummit all phases", "gama_Tr3": "GAMA T_r3", "gama_Tab3000": "GAMA T_ab3000"}
tcol = {1: "#4a90c2", 2: "#7a7a7a", 3: "#c0392b"}
TLAB = {1: "low density", 2: "middle", 3: "high density"}
PLAB = {"all": r"all groups ($n\geq2$)", "sel": "selected groups"}
xc, xc2, dc = 0.5 * (E[1:] + E[:-1]), 0.5 * (E2[1:] + E2[:-1]), 0.5 * (ED[1:] + ED[:-1])
mt = np.isin(fam, TRUTH)
zt = f"{meta['zmin']} < z < {meta['zmax']}"


def pooled(key, m):
    h = d[key][m].sum(0).astype(float)
    return h / h.sum() / np.diff(E)


def chist_q(h, q):
    """quantiles along the residual axis of a 2-D histogram (rows = mass bins)"""
    c = np.cumsum(h, 1)
    out = np.full(len(h), np.nan)
    for i in range(len(h)):
        if c[i, -1] >= 30:
            out[i] = np.interp(q * c[i, -1], c[i], ED[1:])
    return out


# ---------------- distributions ----------------
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
for r, p in enumerate(["all", "sel"]):
    for c, (v, q, ttl) in enumerate([("t", "hml", "estimated mass, wp density bins"),
                                     ("t", "htr", "TRUE mass, wp density bins"),
                                     ("m", "htr", "TRUE mass, bins matched in estimated mass")]):
        ax = axs[r, c]
        for k in (1, 2, 3):
            s = f"{p}_{v}{k}"
            h = pooled(f"{q}_{s}", mt)
            med = np.nanmedian(d[f"med_{'ml' if q == 'hml' else 'tr'}_{s}"][mt])
            ax.step(xc, h, where="mid", color=tcol[k], lw=1.4, label=f"{TLAB[k]} (median {med:.2f})")
            if q == "hml":
                g = pooled(f"hml_{s}", fam == "gama_Tr3")
                ax.plot(xc, g, "o", color=tcol[k], ms=3.2, mec="k", mew=0.4,
                        label="GAMA T_r3" if k == 3 else None)
        if c == 2:
            h = pooled(f"htr_{p}", mt)
            ax.step(xc, h, where="mid", color="k", lw=0.8, ls=":", label="parent")
        ax.set_title(f"{PLAB[p]}: {ttl}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left" if p == "sel" else "upper right")
        ax.grid(alpha=0.25)
        if r == 1:
            ax.set_xlabel(r"$\log_{10} M$ [$M_\odot/h$]")
        if c == 0:
            ax.set_ylabel("PDF")
    axs[r, 0].set_xlim(11.0, 15.2)
fig.suptitle(f"Group mass in the $\\delta_{{ex,5}}$ tertiles, {zt}; lines: 110 mock copies with truth pooled, "
             "points: GAMA", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_massenv_hist.png", dpi=130); plt.close(fig)

# ---------------- residuals ----------------
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharey="row")
for c, f in enumerate(TRUTH):
    for r, (kind, xl, yl) in enumerate([("est", r"estimated $\log M_{\rm ml}$", r"true $-$ estimated [dex]"),
                                        ("true", r"true $\log M_{200b}$", r"estimated $-$ true [dex]")]):
        ax = axs[r, c]
        for p, ls in (("all", "-"), ("sel", "--")):
            for k in (1, 2, 3):
                h = d[f"res_{kind}_{f}_{p}_t{k}"]
                md = chist_q(h, 0.5)
                ax.plot(xc2, md, ls, color=tcol[k], lw=1.4, label=f"{p} {TLAB[k]}" if c == 0 else None)
                if k != 2 and p == "all":
                    ax.fill_between(xc2, chist_q(h, 0.16), chist_q(h, 0.84), color=tcol[k], alpha=0.12, lw=0)
        ax.axhline(0, color="k", lw=0.6); ax.grid(alpha=0.25); ax.set_xlim(11.5, 15.0); ax.set_ylim(-0.8, 0.8)
        ax.set_xlabel(xl)
        if c == 0:
            ax.set_ylabel(yl)
        ax.set_title(FLAB[f], fontsize=9)
axs[0, 0].legend(fontsize=7, ncol=2)
fig.suptitle(f"Median mass residual by density tertile ({zt}); band: 16-84% for all groups, low and high density",
             fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_massenv_bias.png", dpi=130); plt.close(fig)

# ---------------- per-copy shifts ----------------
summ = {"zmin": meta["zmin"], "zmax": meta["zmax"], "cell_logm": meta["cell_logm"], "families": {}}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
fams = TRUTH + ["ab_all"]
for a_, p in enumerate(["all", "sel"]):
    ax = axs[a_]
    pos, ticks = 0, []
    for v, vl in (("t", "z only (wp bins)"), ("m", "matched cells"), ("w", "mass weights")):
        for q, ql, mk in (("med_ml", "est", "o"), ("med_tr", "true", "s")):
            for j, f in enumerate(fams):
                m = fam == f
                sh = d[f"{q}_{p}_{v}3"][m] - d[f"{q}_{p}_{v}1"][m]
                if not np.isfinite(sh).any():
                    continue
                x = pos + 0.18 * (j - 1.5)
                lo, md, hi = np.nanpercentile(sh, [16, 50, 84])
                ax.errorbar(x, md, [[md - lo], [hi - md]], fmt=mk, color=f"C{j}", ms=4, lw=1,
                            label=FLAB[f] if (pos == 0 and a_ == 0 and q == "med_ml") or (f == "ab_all" and False) else None)
                summ["families"].setdefault(f, {})[f"{p}_{v}_{ql}_shift"] = [float(md), float(np.nanstd(sh))]
            if q == "med_ml":
                for g, gm in (("gama_Tr3", "*"), ("gama_Tab3000", "x")):
                    sh = float(d[f"med_ml_{p}_{v}3"][fam == g][0] - d[f"med_ml_{p}_{v}1"][fam == g][0])
                    ax.plot(pos + 0.45, sh, gm, color="k", ms=8 if gm == "*" else 6,
                            label=FLAB[g] if pos == 0 and a_ == 0 else None)
                    summ["families"].setdefault(g, {})[f"{p}_{v}_est_shift"] = sh
            ticks.append((pos, f"{vl}\n{ql} mass"))
            pos += 1
    ax.axhline(0, color="k", lw=0.6); ax.grid(alpha=0.25, axis="y")
    ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], fontsize=7.5)
    ax.set_title(f"{PLAB[p]}: median mass, high minus low density tertile", fontsize=9)
axs[0].set_ylabel(r"$\Delta \log_{10} M$ (t3 $-$ t1) [dex]")
axs[0].legend(fontsize=7)
fig.suptitle("Points: median over copies; bars: 16-84% over copies (Abacus all phases: estimated mass only)", fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_massenv_shift.png", dpi=130); plt.close(fig)

for f in fams + ["gama_Tr3", "gama_Tab3000"]:
    m = fam == f
    for p in ("all", "sel"):
        for v in ("", "_t1", "_t2", "_t3", "_m1", "_m2", "_m3", "_w1", "_w2", "_w3"):
            s = p + v
            summ["families"].setdefault(f, {})[s] = {k: float(np.nanmedian(d[f"{k}_{s}"][m])) if np.isfinite(d[f"{k}_{s}"][m]).any() else None
                                                     for k in ("n", "med_ml", "med_tr", "mean_res", "fprim", "fembed", "med_delta")}
json.dump(summ, open(f"{OUT}/summary_mass_env.json", "w"), indent=1)
print("done", OUT)
