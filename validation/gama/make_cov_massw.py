"""Covariance files, figures and numbers for the mass-weighted environment wp (wp_massw.py outputs).

    python make_cov_massw.py WORK [TAG]          TAG default _mw_z05

Reads WORK/abacus_all/wp{TAG}/ab*_g00.npz (one copy per AbacusSummit phase), WORK/wp{TAG}/ (GAMA and the
110 mock copies). Writes:
  WORK/abacus_all/plots/cov_sel_massw{Z}.npz  sel, sel_w1, sel_w2, sel_w3 (120 bins)   [Z = TAG without _mw]
  WORK/abacus_all/plots/cov_sel_tw{Z}.npz     sel, sel_t1..t3, sel_w1..w3 (210 bins): unweighted and weighted
                                               tertiles together, for differences between them
     keys as make_cov_files.py: rp_edges, rp, samples, n_phases, phases, mean, cov, sigma, corr, hartlap,
     gama_T*, chi2_gama_T*, pte_gama_T*, zmin, zmax, readme
  WORK/abacus_all/plots/fig_wp_massw{Z}.png       rp wp and tertile/parent ratios, unweighted vs weighted
  WORK/abacus_all/plots/fig_mass_massw{Z}.png     estimated and true mass distributions of the tertiles
  WORK/abacus_all/plots/summary_massw{Z}.json     GAMA chi2 / PTE, significance of high - low density
"""
import glob
import json
import os
import sys

import numpy as np

W = sys.argv[1].rstrip("/")
TAG = sys.argv[2] if len(sys.argv) > 2 else "_mw_z05"
Z = TAG.replace("_mw", "")
O = f"{W}/abacus_all/plots"
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T3, W3 = ["sel_t1", "sel_t2", "sel_t3"], ["sel_w1", "sel_w2", "sel_w3"]
ALL = ["sel"] + T3 + W3
SETS = {"sel_massw": ["sel"] + W3, "sel_tw": ALL}
tcol = {1: "#4a90c2", 2: "#7a7a7a", 3: "#c0392b"}
TLAB = {1: "low density", 2: "middle", 3: "high density"}


def npz(f):
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


files = sorted(glob.glob(f"{W}/abacus_all/wp{TAG}/ab*_g00.npz"))
D = [npz(f) for f in files]
names = [os.path.basename(f)[2:6] for f in files]
N = len(D)
E = D[0]["rp_edges"]; rp = np.sqrt(E[1:] * E[:-1]); ME = D[0]["mass_edges"]; mc = 0.5 * (ME[1:] + ME[:-1])
meta = json.loads(str(D[0]["meta"]))
X = {s: np.array([d[f"wp_{s}"] for d in D]) for s in ALL}
G = {T: npz(f"{W}/wp{TAG}/gama_T{T}.npz") for T in ("r3", "ab3000")}
copies = {}
for f in sorted(glob.glob(f"{W}/wp{TAG}/*_g[0-9][0-9].npz")):
    n = os.path.basename(f)
    fam = "ab_small" if n.startswith("ab") else "sah_" + n.split("_")[1]
    copies.setdefault(fam, []).append(npz(f))
print(N, "phases;", {k: len(v) for k, v in copies.items()})
summ = {"n_phases": N, "zmin": meta["zmin"], "zmax": meta["zmax"], "weights": meta["weights"]}


def loo_chi2(M, Ci, mu):
    return np.einsum("ij,jk,ik->i", M - mu, Ci, M - mu) * (N / (N - 1)) ** 2


for key, samples in SETS.items():
    M = np.concatenate([X[s] for s in samples], 1)
    nb = M.shape[1]
    mu, C = M.mean(0), np.cov(M, rowvar=False)
    sd = np.sqrt(np.diag(C)); h = (N - nb - 2) / (N - 1); Ci = np.linalg.inv(C) * h
    c2 = loo_chi2(M, Ci, mu)
    out = {"rp_edges": E, "rp": rp, "samples": np.array(samples), "n_phases": N, "phases": np.array(names),
           "mean": mu, "cov": C, "sigma": sd, "corr": C / np.outer(sd, sd), "hartlap": h,
           "zmin": meta["zmin"], "zmax": meta["zmax"]}
    for T, g in G.items():
        v = np.concatenate([g[f"wp_{s}"] for s in samples])
        g2 = float((v - mu) @ Ci @ (v - mu))
        out[f"gama_T{T}"] = v; out[f"chi2_gama_T{T}"] = g2; out[f"pte_gama_T{T}"] = float(np.mean(c2 >= g2))
        summ[f"{key}_gama_T{T}"] = {"chi2": g2, "nbins": nb, "pte": out[f"pte_gama_T{T}"]}
    out["readme"] = (f"wp of {', '.join(samples)} concatenated in that order, 30 rp bins each ({nb} bins), "
                     f"{meta['zmin']} < z < {meta['zmax']}, selected groups. sel_t*: delta_ex_5 tertiles at fixed z "
                     "(unweighted); sel_w*: the same tertiles weighted per (z slice 0.02, logM_ml 0.2 dex) cell to "
                     f"the parent's distribution. Mean and covariance over {N} AbacusSummit phases (one GAMA-footprint "
                     "copy each). chi2 = hartlap * d @ inv(cov) @ d. Made by validation/gama/make_cov_massw.py.")
    p = f"{O}/cov_{key}{Z}.npz"
    np.savez_compressed(p, **out)
    print(p, nb, "bins, hartlap %.3f" % h, {T: round(summ[f'{key}_gama_T{T}']['pte'], 3) for T in G})

# high minus low density: is the difference significant, and does GAMA's match the mocks?
summ["t3_minus_t1"] = {}
for v in ("t", "w"):
    for rng_, sl in (("all", slice(None)), ("rp<0.3", rp < 0.3), ("0.3<rp<3", (rp > 0.3) & (rp < 3)), ("rp>3", rp > 3)):
        Dm = (X[f"sel_{v}3"] - X[f"sel_{v}1"])[:, sl]
        nb = Dm.shape[1]
        mu, C = Dm.mean(0), np.cov(Dm, rowvar=False)
        Ci = np.linalg.inv(C) * (N - nb - 2) / (N - 1)
        c2 = loo_chi2(Dm, Ci, mu)
        r = {"mock_mean_vs_zero_chi2": float(mu @ Ci @ mu), "nbins": nb}
        for T, g in G.items():
            gd = (g[f"wp_sel_{v}3"] - g[f"wp_sel_{v}1"])[sl]
            r[f"gama_T{T}_vs_zero_chi2"] = float(gd @ Ci @ gd)
            r[f"gama_T{T}_vs_mocks_chi2"] = float((gd - mu) @ Ci @ (gd - mu))
            r[f"gama_T{T}_vs_mocks_pte"] = float(np.mean(c2 >= (gd - mu) @ Ci @ (gd - mu)))
        summ["t3_minus_t1"][f"{v}_{rng_}"] = r

# ---------------- wp figure ----------------
fams = [("sah_satnfw", "Sahyadri NFW sat. (30)", "-"), ("sah_satparticles", "Sahyadri particle sat. (30)", "--")]
fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
for c, (v, ttl) in enumerate((("t", "density tertiles at fixed z (as before)"),
                              ("w", "density tertiles weighted to the same estimated mass"))):
    ax, rx = axs[0, c], axs[1, c]
    for k in (1, 2, 3):
        s = f"sel_{v}{k}"
        lo, md, hi = np.percentile(X[s] * rp, [16, 50, 84], 0)
        ax.fill_between(rp, lo, hi, color=tcol[k], alpha=0.18, lw=0)
        ax.plot(rp, md, color=tcol[k], lw=1.4, label=f"{TLAB[k]}: AbacusSummit {N} phases")
        ref = X["sel"] if v == "t" else (X["sel_w1"] + X["sel_w2"] + X["sel_w3"]) / 3
        R = X[s] / ref
        lo, md, hi = np.percentile(R, [16, 50, 84], 0)
        rx.fill_between(rp, lo, hi, color=tcol[k], alpha=0.18, lw=0); rx.plot(rp, md, color=tcol[k], lw=1.4)
        for f, fl, ls in fams:
            if f in copies:
                a = np.array([d[f"wp_{s}"] for d in copies[f]])
                pa = np.array([d["wp_sel"] if v == "t" else (d["wp_sel_w1"] + d["wp_sel_w2"] + d["wp_sel_w3"]) / 3
                               for d in copies[f]])
                ax.plot(rp, np.median(a, 0) * rp, ls, color=tcol[k], lw=0.8, alpha=0.8, label=fl if k == 3 else None)
                rx.plot(rp, np.median(a / pa, 0), ls, color=tcol[k], lw=0.8, alpha=0.8)
        g = G["r3"]
        ax.errorbar(rp, g[f"wp_{s}"] * rp, np.std(X[s], 0) * rp, fmt="o", color=tcol[k], mec="k", mew=0.5, ms=4,
                    lw=0.8, label="GAMA T_r3 (error: mock sigma)" if k == 3 else None)
        gref = g["wp_sel"] if v == "t" else (g["wp_sel_w1"] + g["wp_sel_w2"] + g["wp_sel_w3"]) / 3
        rx.errorbar(rp, g[f"wp_{s}"] / gref, np.std(R, 0), fmt="o", color=tcol[k], mec="k", mew=0.5, ms=3.5, lw=0.8)
    ax.set_xscale("log"); ax.set_ylabel(r"$r_p\,w_p$ [Mpc$^2/h^2$]"); ax.grid(alpha=0.25)
    ax.set_title(f"selected groups, {meta['zmin']} < z < {meta['zmax']}: {ttl}", fontsize=9.5)
    ax.legend(fontsize=7)
    rx.axhline(1, color="k", lw=0.6); rx.set_ylim(0, 2.6); rx.grid(alpha=0.25)
    rx.set_xlabel(r"$r_p$ [Mpc/h]")
    rx.set_ylabel("tertile / all selected" if v == "t" else "tertile / mean of the 3 weighted tertiles")
fig.tight_layout(); fig.savefig(f"{O}/fig_wp_massw{Z}.png", dpi=130); plt.close(fig)

# ---------------- mass figure ----------------
truth = [d for f in ("sah_satnfw", "sah_satparticles", "ab_small") for d in copies.get(f, [])]
fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
for c, (v, q, ttl) in enumerate((("t", "hml", "estimated mass, tertiles at fixed z"),
                                 ("w", "hml", "estimated mass, mass-weighted tertiles"),
                                 ("t", "htr", "TRUE mass, tertiles at fixed z"),
                                 ("w", "htr", "TRUE mass, mass-weighted tertiles"))):
    ax = axs[c]
    for k in (1, 2, 3):
        s = f"sel_{v}{k}"
        h = np.sum([d[f"{q}_{s}"] for d in truth], 0); h = h / h.sum() / np.diff(ME)
        med = np.nanmedian([d[f"med_{'ml' if q == 'hml' else 'tr'}_{s}"] for d in truth])
        ax.step(mc, h, where="mid", color=tcol[k], lw=1.4, label=f"{TLAB[k]} (median {med:.2f})")
        if q == "hml":
            g = G["r3"][f"hml_{s}"]; g = g / g.sum() / np.diff(ME)
            ax.plot(mc, g, "o", color=tcol[k], mec="k", mew=0.4, ms=3.2,
                    label=f"GAMA T_r3 (median {float(G['r3'][f'med_ml_{s}']):.2f})")
    ax.set_xlim(12.8, 15.2); ax.grid(alpha=0.25); ax.legend(fontsize=6.8, loc="upper right")
    ax.set_title(ttl, fontsize=9); ax.set_xlabel(r"$\log_{10} M$ [$M_\odot/h$]")
axs[0].set_ylabel("PDF")
fig.suptitle(f"Selected groups, {meta['zmin']} < z < {meta['zmax']}: lines = 110 mock copies with truth pooled, "
             "points = GAMA", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{O}/fig_mass_massw{Z}.png", dpi=130); plt.close(fig)

for v in ("t", "w"):
    for q in ("ml", "tr"):
        sh = np.array([d[f"med_{q}_sel_{v}3"] - d[f"med_{q}_sel_{v}1"] for d in truth])
        summ[f"shift_{v}_{q}_mocks"] = [float(np.nanmedian(sh)), float(np.nanstd(sh))]
    summ[f"shift_{v}_ml_gama_Tr3"] = float(G["r3"][f"med_ml_sel_{v}3"] - G["r3"][f"med_ml_sel_{v}1"])
summ["neff_gama_Tr3"] = {s: float(G["r3"][f"neff_{s}"]) for s in ALL}
summ["frac_w0_gama_Tr3"] = float(G["r3"]["frac_w0"])
summ["frac_w0_mock_median"] = float(np.median([d["frac_w0"] for d in D]))
summ["neff_mock_median"] = {s: float(np.median([d[f"neff_{s}"] for d in D])) for s in ALL}
json.dump(summ, open(f"{O}/summary_massw{Z}.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
