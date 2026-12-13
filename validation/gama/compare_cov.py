"""Jackknife against mock-to-mock covariance of the group-galaxy wp (outputs of wp_jk.py).

    python compare_cov.py WPJK_DIR OUT_DIR

Covariances per sample:
  mock   : scatter of the GAMA-footprint copies, per family (own mean) and pooled over Sahyadri-NFW
           and AbacusSummit (the particle-satellite variant shares halos with NFW, so it is left
           out of the pool to avoid double counting);
  jk     : delete-one jackknife (N-1)/N sum (wp_k - mean)(...) on GAMA and on every mock copy; the
           mock jackknife is averaged over copies, which tests the estimator against the truth.
Figures: fig_cov_sigma.png (sigma ratios against rp), fig_cov_corr.png (correlation matrices).
summary_cov.json: sigma ratios in rp ranges, chi^2 of GAMA against each family mean with either
covariance on 10 coarse bins (3 adjacent bins averaged; Hartlap factors applied).
"""
import glob
import json
import os
import sys

import numpy as np

D, O = sys.argv[1].rstrip("/"), sys.argv[2]
os.makedirs(O, exist_ok=True)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

col = {"sahyadri_satnfw": "#2a6fdb", "sahyadri_satparticles": "#7fb0f0", "abacus": "#d9622b"}
lab = {"sahyadri_satnfw": "Sahyadri NFW sat.", "sahyadri_satparticles": "Sahyadri particle sat.", "abacus": "AbacusSummit"}
SAMPLES = ["all", "all_t1", "all_t2", "all_t3", "sel", "sel_t1", "sel_t2", "sel_t3"]
POOL = ("sahyadri_satnfw", "abacus")


def fam(n):
    return "abacus" if n.startswith("ab") else "sahyadri_" + n.split("_")[1]


M = {}
for f in sorted(glob.glob(f"{D}/*_g[0-9][0-9].npz")):
    M.setdefault(fam(os.path.basename(f)), []).append(dict(np.load(f)))
G = {T: dict(np.load(f"{D}/gama_T{T}.npz")) for T in ("r3", "ab3000") if os.path.exists(f"{D}/gama_T{T}.npz")}
fams = [f for f in col if f in M]
E = (G.get("r3") or M[fams[0]][0])["rp_edges"]; rp = np.sqrt(E[1:] * E[:-1])
NREG = int((G.get("r3") or M[fams[0]][0])["nreg"])
print({f: len(v) for f, v in M.items()}, list(G), "nreg", NREG)


def cjk(w):
    n = len(w)
    d = w - w.mean(0)
    return (n - 1) / n * d.T @ d


def corr(C):
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def coarse(x, axis=-1):
    x = np.moveaxis(np.asarray(x), axis, -1)
    return np.moveaxis(x.reshape(x.shape[:-1] + (10, 3)).mean(-1), -1, axis)


def coarseC(C):
    T = np.kron(np.eye(10), np.ones((1, 3)) / 3)
    return T @ C @ T.T


summ = {"nreg": NREG, "n_mocks": {f: len(v) for f, v in M.items()}}
cov = {}
for s in SAMPLES:
    W = {f: np.array([d[f"wp_{s}"] for d in M[f]]) for f in fams}
    Cm = {f: np.cov(W[f], rowvar=False) for f in fams}
    R = np.concatenate([W[f] - W[f].mean(0) for f in POOL if f in W])
    Cm["pool"] = R.T @ R / (len(R) - len([f for f in POOL if f in W]))
    Cj = {f: np.mean([cjk(d[f"wp_jk_{s}"]) for d in M[f]], 0) for f in fams}
    sj = {f: np.array([np.sqrt(np.diag(cjk(d[f"wp_jk_{s}"]))) for d in M[f]]) for f in fams}
    Cg = {T: cjk(G[T][f"wp_jk_{s}"]) for T in G}
    cov[s] = (W, Cm, Cj, sj, Cg)
    S = summ[s] = {}
    for lo, hi in ((0.01, 0.1), (0.1, 1), (1, 10), (10, 40)):
        k = (rp >= lo) & (rp < hi)
        r = f"{lo:g}-{hi:g}"
        for f in fams:
            S[f"jk_over_mock_{f}_{r}"] = float(np.median(np.sqrt(np.diag(Cj[f]))[k] / np.sqrt(np.diag(Cm[f]))[k]))
        for T in G:
            S[f"gamajk_T{T}_over_pool_{r}"] = float(np.median(np.sqrt(np.diag(Cg[T]))[k] / np.sqrt(np.diag(Cm["pool"]))[k]))
            for f in fams:
                S[f"gamajk_T{T}_over_meanjk_{f}_{r}"] = float(np.median(np.sqrt(np.diag(Cg[T]))[k] / np.sqrt(np.diag(Cj[f]))[k]))
    # chi^2 on 10 coarse bins
    nm = sum(len(W[f]) for f in POOL if f in W) - len([f for f in POOL if f in W])
    hm = (nm - 10 - 2) / (nm - 1)
    hj = (NREG - 10 - 2) / (NREG - 1)
    Cmc = coarseC(Cm["pool"])
    for T in G:
        Cgc = coarseC(Cg[T])
        for f in fams:
            dv = coarse(G[T][f"wp_{s}"] - W[f].mean(0))
            S[f"chi2_T{T}_{f}_mockcov"] = float(hm * dv @ np.linalg.solve(Cmc, dv))
            S[f"chi2_T{T}_{f}_gamajk"] = float(hj * dv @ np.linalg.solve(Cgc, dv))
            S[f"chi2_T{T}_{f}_diag_mock"] = float(np.sum(dv ** 2 / np.diag(Cmc)))
            S[f"chi2_T{T}_{f}_diag_gamajk"] = float(np.sum(dv ** 2 / np.diag(Cgc)))
    # how often a mock's own jackknife chi^2 vs its family mean is extreme (calibration of the jk)
    for f in fams:
        c2 = []
        for i, d in enumerate(M[f]):
            mu = np.delete(W[f], i, 0).mean(0)
            dv = coarse(d[f"wp_{s}"] - mu)
            c2.append(hj * dv @ np.linalg.solve(coarseC(cjk(d[f"wp_jk_{s}"])), dv))
        S[f"mock_selfjk_chi2_{f}_median"] = float(np.median(c2))
        S[f"mock_selfjk_chi2_{f}_frac_gt_18.3"] = float(np.mean(np.array(c2) > 18.31))   # p = 0.05, 10 dof

# ---------------------------------------------------------------- sigma figure
fig, axs = plt.subplots(2, 4, figsize=(19, 8.5), sharex=True)
for ax, s in zip(axs.flat, SAMPLES):
    W, Cm, Cj, sj, Cg = cov[s]
    for f in fams:
        sm = np.sqrt(np.diag(Cm[f]))
        r = sj[f] / sm
        lo, md, hi = np.percentile(r, [16, 50, 84], axis=0)
        ax.plot(rp, np.sqrt(np.diag(Cj[f])) / sm, color=col[f], lw=1.5, label=f"{lab[f]}: mean jk / mock")
        ax.fill_between(rp, lo, hi, color=col[f], alpha=0.15, lw=0)
    for T, mk in (("r3", "o-"), ("ab3000", "s--")):
        if T in Cg:
            ax.plot(rp, np.sqrt(np.diag(Cg[T])) / np.sqrt(np.diag(Cm["pool"])), mk, color="k", ms=3, lw=0.9,
                    mfc="k" if T == "r3" else "none", label=f"GAMA jk (T_{T}) / pooled mock")
    ax.axhline(1, color="k", lw=0.6); ax.set_xscale("log"); ax.set_ylim(0, 2.5); ax.grid(alpha=0.3)
    ax.set_title(s, fontsize=10)
    if s.startswith("sel"):
        ax.set_xlabel(r"$r_p$ [Mpc/h]")
    if s in ("all", "sel"):
        ax.set_ylabel(r"$\sigma(w_p)$ ratio")
axs[0, 0].legend(fontsize=7)
fig.suptitle(f"jackknife ({NREG} regions) against mock-to-mock scatter of $w_p$; bands: 16–84% of single-mock "
             "jackknife / mock", fontsize=11)
fig.tight_layout(); fig.savefig(f"{O}/fig_cov_sigma.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------- correlation matrices
fig, axs = plt.subplots(2, 4, figsize=(19, 9.4))
ext = np.log10([E[0], E[-1], E[0], E[-1]])
for row, s in enumerate(("all", "sel")):
    W, Cm, Cj, sj, Cg = cov[s]
    mats = [("mock (pooled)", Cm["pool"]), ("GAMA jackknife (T_r3)", Cg.get("r3", Cm["pool"]))]
    mats += [(f"mean jackknife, {lab[f]}", Cj[f]) for f in POOL if f in Cj]
    for ax, (t, C) in zip(axs[row], mats):
        im = ax.imshow(corr(C), origin="lower", extent=ext, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_title(f"{s}: {t}", fontsize=10); ax.set_xlabel(r"log $r_p$"); ax.set_ylabel(r"log $r_p$")
fig.colorbar(im, ax=axs, shrink=0.6, label="correlation coefficient")
fig.savefig(f"{O}/fig_cov_corr.png", dpi=110, bbox_inches="tight"); plt.close(fig)
json.dump(summ, open(f"{O}/summary_cov.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
