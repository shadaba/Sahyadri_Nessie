"""Plots and numbers for the group-galaxy wp of GAMA and the GAMA-like mocks (wp_groups.py outputs).

    python plot_wp.py WP_DIR OUT_DIR

Figures: fig_wp.png (rp wp of all / selected groups and their delta_ex_5 tertiles, with ratios),
fig_delta.png (overdensity distributions and tertile edges against z), fig_nz.png (n(z) of the
samples). summary_wp.json: chi^2 of GAMA against each mock family with the covariance of the
pooled mocks (family means removed, Hartlap-corrected).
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
lab = {"sahyadri_satnfw": "Sahyadri NFW sat.", "sahyadri_satparticles": "Sahyadri particle sat.",
       "abacus": "AbacusSummit"}
tcol = {"t1": "#4a90c2", "t2": "#7a7a7a", "t3": "#c0392b"}


def fam(n):
    return "abacus" if n.startswith("ab") else "sahyadri_" + n.split("_")[1]


mocks = {}
for f in sorted(glob.glob(f"{D}/*_g[0-9][0-9].npz")):
    mocks.setdefault(fam(os.path.basename(f)), []).append(dict(np.load(f, allow_pickle=True)))
gama = {T: dict(np.load(f"{D}/gama_T{T}.npz", allow_pickle=True)) for T in ("r3", "ab3000")
        if os.path.exists(f"{D}/gama_T{T}.npz")}
fams = [f for f in col if f in mocks]
ref = gama.get("r3") or next(iter(mocks.values()))[0]
E = ref["rp_edges"]; rp = np.sqrt(E[1:] * E[:-1])
ZMIN = json.loads(str(ref["meta"])).get("zmin", 0.02)
print({f: len(v) for f, v in mocks.items()}, list(gama))


def arr(f, k):
    return np.array([d[k] for d in mocks[f]], float)


# ---------------------------------------------------------------- wp
samples = [("all", "all groups (N ≥ 2)"), ("sel", "selected groups")]
fig, axs = plt.subplots(4, 4, figsize=(19, 17), gridspec_kw={"height_ratios": [3, 1.3, 3, 1.3]})
for row, (p, ptxt) in enumerate(samples):
    for j, s in enumerate([p, f"{p}_t1", f"{p}_t2", f"{p}_t3"]):
        ax, rx = axs[2 * row, j], axs[2 * row + 1, j]
        for f in fams:
            a = arr(f, f"wp_{s}") * rp
            lo, md, hi = np.nanpercentile(a, [16, 50, 84], axis=0)
            ax.plot(rp, md, color=col[f], lw=1.4, label=f"{lab[f]} ({len(a)})")
            ax.fill_between(rp, lo, hi, color=col[f], alpha=0.22, lw=0)
            r = arr(f, f"wp_{s}") / arr(f, f"wp_{p}") if s != p else arr(f, f"wp_{s}") / np.nanmedian(arr(f, f"wp_{s}"), 0)
            lo, md, hi = np.nanpercentile(r, [16, 50, 84], axis=0)
            rx.plot(rp, md, color=col[f], lw=1.2); rx.fill_between(rp, lo, hi, color=col[f], alpha=0.2, lw=0)
        for T, mk in (("r3", "o"), ("ab3000", "s")):
            if T in gama:
                g = gama[T]
                ax.plot(rp, g[f"wp_{s}"] * rp, mk + ("-" if T == "r3" else "--"), color="k", ms=3.5, lw=0.9,
                        mfc="k" if T == "r3" else "none", label=f"GAMA (T_{T}, n={int(g[f'n_{s}'])})")
                if s != p:
                    rx.plot(rp, g[f"wp_{s}"] / g[f"wp_{p}"], mk + "-", color="k", ms=3, lw=0.8,
                            mfc="k" if T == "r3" else "none")
                elif T == "r3":
                    for f in fams:     # GAMA / family median
                        rx.plot(rp, g[f"wp_{s}"] / np.nanmedian(arr(f, f"wp_{s}"), 0), "o", color=col[f], ms=3)
        ax.set_xscale("log"); rx.set_xscale("log")
        ax.set_title(f"{ptxt}: " + ("all" if s == p else {"t1": "lowest δ_ex,5 third", "t2": "middle third",
                                                         "t3": "highest δ_ex,5 third"}[s[-2:]]), fontsize=10)
        ax.set_ylabel(r"$r_p\,w_p$ [(Mpc/h)$^2$]"); ax.grid(alpha=0.3)
        rx.set_xlabel(r"$r_p$ [Mpc/h]"); rx.grid(alpha=0.3); rx.axhline(1, color="k", lw=0.6)
        rx.set_ylabel("GAMA / mock median" if s == p else "tertile / parent")
        if s == p:
            rx.set_ylim(0.4, 2.0)
        else:
            rx.set_ylim(-1.0, 3.0)
        if j == 0:
            ax.legend(fontsize=7)
fig.suptitle(r"group–galaxy $w_p(r_p)$, $\pi_{max}$ = 40 Mpc/h, " + f"{ZMIN:g}" + r" < z < 0.4; bands: 16–84% of the GAMA-footprint "
             r"mock copies; tertiles of $\delta_{ex,5}$ at fixed z", fontsize=11)
fig.tight_layout(); fig.savefig(f"{O}/fig_wp.png", dpi=120); plt.close(fig)

# compact overlay: tertiles together, GAMA vs pooled-family medians
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, (p, ptxt) in zip(axs, samples):
    for t in ("t1", "t2", "t3"):
        s = f"{p}_{t}"
        for f, ls in zip(fams, ("-", ":", "--")):
            a = arr(f, f"wp_{s}") * rp
            ax.plot(rp, np.nanmedian(a, 0), ls, color=tcol[t], lw=1.1, alpha=0.9,
                    label=f"{lab[f]}" if t == "t3" else None)
        if "r3" in gama:
            ax.plot(rp, gama["r3"][f"wp_{s}"] * rp, "o", color=tcol[t], ms=4, mec="k", mew=0.5,
                    label={"t1": "GAMA low δ", "t2": "GAMA mid δ", "t3": "GAMA high δ"}[t])
    ax.set_xscale("log"); ax.set_xlabel(r"$r_p$ [Mpc/h]"); ax.set_ylabel(r"$r_p\,w_p$"); ax.grid(alpha=0.3)
    ax.set_title(ptxt + r": $\delta_{ex,5}$ tertiles (lines: mock medians)"); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(f"{O}/fig_wp_tertiles.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- overdensity distributions
# read the group catalogues themselves (per-group redshifts): CAT/out/{gama,mocks/*}
import pyarrow.parquet as pq  # noqa: E402
CAT = sys.argv[3].rstrip("/") if len(sys.argv) > 3 else os.path.dirname(D)
ZB = [(ZMIN, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]
hb = np.linspace(-1.0, 1.4, 33)          # log10(1 + delta)
xb = 0.5 * (hb[1:] + hb[:-1])
cols = ["z", "n_mem", "selected", "delta_5", "delta_ex_5", "pct_5"]


def hists(path):
    g = pq.read_table(path, columns=cols).to_pandas()
    g = g[(g.n_mem >= 2) & (g.z > ZMIN) & (g.z < 0.4)]
    out = {}
    for s, m in (("all", np.ones(len(g), bool)), ("sel", g.selected.values.astype(bool))):
        for a_, b_ in ZB:
            x = g[m & (g.z >= a_) & (g.z < b_)]
            for c in ("delta_ex_5", "delta_5"):
                v = np.log10(1 + np.clip(x[c].values.astype(float), -0.999, None))
                out[f"{c}_{s}_{a_}"] = np.histogram(v[np.isfinite(v)], hb, density=True)[0]
                out[f"med_{c}_{s}_{a_}"] = float(np.nanmedian(x[c]))
            out[f"pct_{s}_{a_}"] = float(np.nanmedian(x.pct_5))
    return out


HM = {f: [] for f in fams}
for f_ in sorted(glob.glob(f"{CAT}/out/mocks/*/*_groups.parquet")):
    HM[fam(os.path.basename(f_))].append(hists(f_))
HG = {T: hists(f"{CAT}/out/gama/gama_T{T}_groups.parquet") for T in gama}
fig, axs = plt.subplots(3, 4, figsize=(19, 12))
for row, (s, c) in enumerate((("all", "delta_ex_5"), ("sel", "delta_ex_5"), ("all", "delta_5"))):
    for j, (a_, b_) in enumerate(ZB):
        ax = axs[row, j]
        for f in fams:
            h = np.array([d[f"{c}_{s}_{a_}"] for d in HM[f]])
            lo, md, hi = np.nanpercentile(h, [16, 50, 84], axis=0)
            ax.plot(xb, md, color=col[f], lw=1.3, label=lab[f]); ax.fill_between(xb, lo, hi, color=col[f], alpha=0.2, lw=0)
        for T, mk in (("r3", "o-"), ("ab3000", "s--")):
            if T in HG:
                ax.plot(xb, HG[T][f"{c}_{s}_{a_}"], mk, color="k", ms=3, lw=0.8, mfc="k" if T == "r3" else "none",
                        label=f"GAMA T_{T}")
        ax.set_title(f"{'all groups' if s == 'all' else 'selected groups'}: {c}, {a_} < z < {b_}", fontsize=10)
        ax.set_xlabel(f"log10(1 + {c})"); ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{O}/fig_delta.png", dpi=120); plt.close(fig)

# tertile edges and n(z): how the redshift distribution is handled
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
zc = np.arange(0.01, 0.4, 0.02)
for ax, s in zip(axs[:2], ("all", "sel")):
    for f in fams:
        e = arr(f, f"tertile_edges_{s}")
        for k, ls in ((0, "-"), (1, "--")):
            lo, md, hi = np.nanpercentile(e[:, :, k], [16, 50, 84], axis=0)
            ax.plot(zc, md, ls, color=col[f], lw=1.2, label=lab[f] if k == 0 else None)
            ax.fill_between(zc, lo, hi, color=col[f], alpha=0.15, lw=0)
    if "r3" in gama:
        e = gama["r3"][f"tertile_edges_{s}"]
        ax.plot(zc, e[:, 0], "o-", color="k", ms=3, label="GAMA T_r3"); ax.plot(zc, e[:, 1], "o--", color="k", ms=3)
    ax.set_xlabel("z"); ax.set_ylabel(r"$\delta_{ex,5}$ tertile edges (33%: solid, 67%: dashed)")
    ax.set_title(f"{'all' if s == 'all' else 'selected'} groups: edges in z slices of 0.02", fontsize=10)
    ax.grid(alpha=0.3); ax.set_ylim(-1, 6 if s == "sel" else 4)
axs[0].legend(fontsize=7)
ax = axs[2]
if "r3" in gama:
    g = gama["r3"]
    for t in ("t1", "t2", "t3"):
        ax.plot(zc, g[f"nz_all_{t}"] / g[f"nz_all_{t}"].sum(), "o-", color=tcol[t], ms=3, label=f"GAMA groups {t}")
    ax.plot(zc, g["nz_all"] / g["nz_all"].sum(), "k-", lw=1.6, label="GAMA all groups")
    ax.plot(zc, g["nz_gal"] / g["nz_gal"].sum(), "k:", lw=1.6, label="GAMA galaxies")
for f in fams:
    a = arr(f, "nz_all"); a = a / a.sum(1, keepdims=True)
    ax.plot(zc, np.median(a, 0), color=col[f], lw=1.0, label=f"{lab[f]} groups")
ax.set_xlabel("z"); ax.set_ylabel("normalised n(z)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
ax.set_title("n(z): tertiles share their parent's n(z)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{O}/fig_redshift.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------- chi^2 with pooled-mock covariance
summ = {"n_mocks": {f: len(v) for f, v in mocks.items()}}
for s in ["all", "all_t1", "all_t2", "all_t3", "sel", "sel_t1", "sel_t2", "sel_t3"]:
    res = []
    for f in fams:
        a = arr(f, f"wp_{s}")
        res.append(a - np.nanmean(a, 0))
    R = np.concatenate(res)
    ok = np.all(np.isfinite(R), 0)
    C = np.cov(R[:, ok], rowvar=False)
    nm, nb = len(R) - len(fams), ok.sum()
    hart = (nm - nb - 2) / (nm - 1)
    Ci = np.linalg.inv(C) * hart
    summ[s] = {"nbins": int(nb), "hartlap": hart}
    for T in gama:
        for f in fams:
            dv = gama[T][f"wp_{s}"][ok] - np.nanmean(arr(f, f"wp_{s}"), 0)[ok]
            summ[s][f"chi2_T{T}_{f}"] = float(dv @ Ci @ dv)
        g = gama[T][f"wp_{s}"]
        for f in fams:
            m = np.nanmedian(arr(f, f"wp_{s}"), 0)
            for lo_, hi_ in ((0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 40.0)):
                k = (rp >= lo_) & (rp < hi_)
                summ[s][f"ratio_T{T}_{f}_{lo_:g}-{hi_:g}"] = float(np.nanmean(g[k] / m[k]))
for p in ("all", "sel"):
    for T in gama:
        g = gama[T]
        for lo_, hi_ in ((0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 40.0)):
            k = (rp >= lo_) & (rp < hi_)
            summ.setdefault("tertile_ratio", {})[f"GAMA_T{T}_{p}_{lo_:g}-{hi_:g}"] = [
                float(np.nanmean(g[f"wp_{p}_t{t}"][k] / g[f"wp_{p}"][k])) for t in (1, 3)]
    for f in fams:
        for lo_, hi_ in ((0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 40.0)):
            k = (rp >= lo_) & (rp < hi_)
            summ["tertile_ratio"][f"{f}_{p}_{lo_:g}-{hi_:g}"] = [
                float(np.nanmedian(np.nanmean(arr(f, f"wp_{p}_t{t}")[:, k] / arr(f, f"wp_{p}")[:, k], 1))) for t in (1, 3)]
for s in ("all", "sel"):
    for T in gama:
        summ.setdefault("delta_median", {})[f"GAMA_T{T}_{s}"] = float(np.nanmedian(gama[T][f"delta_ex_5_{s}"]))
    for f in fams:
        summ["delta_median"][f"{f}_{s}"] = float(np.median([np.nanmedian(d[f"delta_ex_5_{s}"]) for d in mocks[f]]))
for (a_, b_) in ZB:
    for s_ in ("all", "sel"):
        for T in HG:
            summ.setdefault("delta_ex_5_median_by_z", {})[f"GAMA_T{T}_{s_}_{a_}"] = HG[T][f"med_delta_ex_5_{s_}_{a_}"]
        for f in fams:
            summ["delta_ex_5_median_by_z"][f"{f}_{s_}_{a_}"] = float(np.median([d[f"med_delta_ex_5_{s_}_{a_}"] for d in HM[f]]))
json.dump(summ, open(f"{O}/summary_wp.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
