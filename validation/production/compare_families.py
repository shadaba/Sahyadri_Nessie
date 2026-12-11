"""Compare the release group catalogues between mock families (Sahyadri NFW / particle satellites,
AbacusSummit): abundances, mass recovery, scaling relations, environment and the underlying halo
occupation.  Per-mock summaries are cached as npz; the figures show the family mean and the spread
between mocks.

    python compare_families.py RELEASE_DIR OUT_DIR [NPROC]
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

H0, OM = 0.6736, 0.3138          # cosmology of the release (distances in Mpc/h)
ZB = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]
MB = np.arange(12.0, 15.61, 0.1)               # log M bins
MC = 0.5 * (MB[1:] + MB[:-1])
NB = np.unique(np.round(np.logspace(np.log10(2), np.log10(1000), 40)).astype(int))
VLIM = -20.37                                  # M_r - 5 log h of the volume-limited reference (z < 0.4)


def chi(z):
    zz = np.linspace(0, max(z), 4001)
    e = 1 / np.sqrt(OM * (1 + zz) ** 3 + 1 - OM)
    c = np.concatenate([[0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(zz))]) * 2997.92458
    return np.interp(z, zz, c)


def vol(z0, z1):
    return 4 / 3 * np.pi * (chi(np.array([z1]))[0] ** 3 - chi(np.array([z0]))[0] ** 3)


def binned(x, y, bins, q=(16, 50, 84), nmin=20):
    i = np.digitize(x, bins) - 1
    out = np.full((len(bins) - 1, len(q)), np.nan)
    for k in range(len(bins) - 1):
        v = y[(i == k) & np.isfinite(y)]
        if len(v) >= nmin:
            out[k] = np.percentile(v, q)
    return out


def one(gpath):
    fam, mock = gpath.split("/")[-3:-1]
    label = fam if fam != "sahyadri" else "sahyadri_" + mock.split("_")[1]
    gc = ["n_mem", "z", "logM_ml", "true_logM", "true_primary", "selected", "sigma_v", "r50",
          "logL_tot", "gap12", "absmag_bcg", "delta_ex_10", "delta_bc_10", "pct_10"]
    G = pq.read_table(gpath, columns=gc).to_pandas()
    M = pq.read_table(gpath.replace("_groups", "_members"),
                      columns=["group_id", "true_halo_id", "true_replica", "true_logM", "true_central",
                               "z_cosmo", "absmag_r"]).to_pandas()
    r = {"family": label, "mock": mock}
    S = G[G.selected]
    # abundances per z bin: selected groups (ML mass), all groups n>=5, true halos with >=5 galaxies
    key = M.true_halo_id.values.astype(np.int64) * 64 + M.true_replica.values
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    hz = np.zeros(len(u)); np.add.at(hz, inv, M.z_cosmo.values); hz /= cnt
    hm = np.zeros(len(u)); hm[inv] = M.true_logM.values
    # galaxies brighter than the volume limit per halo (halo occupation, complete at z < 0.4)
    nb = np.bincount(inv, (M.absmag_r.values < VLIM).astype(float), len(u))
    for a, b in ZB:
        V = vol(a, b); t = f"{a:.1f}"
        s = S[(S.z >= a) & (S.z < b)]
        r[f"mf_sel_{t}"] = np.histogram(s.logM_ml, MB)[0] / V / 0.1
        g5 = G[(G.z >= a) & (G.z < b) & (G.n_mem >= 5)]
        r[f"mf_n5_{t}"] = np.histogram(g5.logM_ml, MB)[0] / V / 0.1
        h = (hz >= a) & (hz < b)
        r[f"mf_true5_{t}"] = np.histogram(hm[h & (cnt >= 5)], MB)[0] / V / 0.1
        r[f"mf_trueall_{t}"] = np.histogram(hm[h], MB)[0] / V / 0.1
        r[f"rich_grp_{t}"] = np.histogram(G.n_mem[(G.z >= a) & (G.z < b)], NB)[0] / V / np.diff(NB)
        r[f"rich_halo_{t}"] = np.histogram(cnt[h], NB)[0] / V / np.diff(NB)
        # halo occupation: volume-limited galaxies per halo vs true mass (z < 0.4: all bins complete)
        r[f"hod_{t}"] = binned(hm[h], nb[h].astype(float), MB, q=(50,), nmin=10)[:, 0]
        r[f"hodmean_{t}"] = np.array([nb[h][(hm[h] >= MB[k]) & (hm[h] < MB[k + 1])].mean()
                                      if ((hm[h] >= MB[k]) & (hm[h] < MB[k + 1])).sum() >= 10 else np.nan
                                      for k in range(len(MC))])
    zb = np.arange(0, 0.401, 0.01)
    r["nz_sel"] = np.histogram(S.z, zb)[0] / np.array([vol(zb[k], zb[k + 1]) for k in range(len(zb) - 1)])
    # mass recovery: selected primary matches, residual vs true mass, per z bin
    P = S[S.true_primary.astype(bool)]
    for a, b in ZB:
        p = P[(P.z >= a) & (P.z < b)]
        r[f"mres_{a:.1f}"] = binned(p.true_logM.values, (p.logM_ml - p.true_logM).values, MB)
    r["mres_all"] = binned(P.true_logM.values, (P.logM_ml - P.true_logM).values, MB)
    # what a catalogue user gets: true mass of the dominant halo at fixed ML mass, all selected groups
    T = S[np.isfinite(S.true_logM)]
    r["mres_ml"] = binned(T.logM_ml.values, (T.true_logM - T.logM_ml).values, MB)
    r["ml_max"] = float(np.percentile(S.logM_ml, 99.99))
    r["true_max"] = float(np.percentile(P.true_logM, 99.99))
    # scaling relations vs ML mass, selected groups, z < 0.15 (richest sampling) and 0.25-0.4
    for tag, (a, b) in {"lo": (0, 0.15), "hi": (0.25, 0.4)}.items():
        s = S[(S.z >= a) & (S.z < b)]
        for c in ("n_mem", "sigma_v", "r50", "logL_tot", "gap12", "absmag_bcg", "delta_ex_10", "delta_bc_10",
                  "pct_10"):
            v = s[c].values.astype(float)
            if c == "n_mem":
                v = np.log10(v)
            r[f"sc_{c}_{tag}"] = binned(s.logM_ml.values, v, MB)
    r["pct_hist"] = np.histogram(S.pct_10, np.linspace(0, 100, 21))[0] / max(len(S), 1)
    r["n_sel"] = len(S); r["n_groups"] = len(G)
    r["frac_primary_sel"] = float(S.true_primary.mean())
    return r


def main():
    R, O = sys.argv[1].rstrip("/"), sys.argv[2]
    npr = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(O, exist_ok=True)
    files = sorted(glob.glob(f"{R}/*/*/*_groups.parquet"))
    todo = [f for f in files if not os.path.exists(f"{O}/{f.split('/')[-2]}.npz")]
    with Pool(min(npr, max(len(todo), 1))) as p:
        for r in p.imap_unordered(one, todo):
            np.savez(f"{O}/{r['mock']}.npz", **{k: np.asarray(v) for k, v in r.items()})
            print("done", r["mock"], flush=True)
    plot(O, files)


def plot(O, files):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = {}
    for f in files:
        d = dict(np.load(f"{O}/{f.split('/')[-2]}.npz", allow_pickle=True))
        D.setdefault(str(d["family"]), []).append(d)
    fams = [f for f in ("sahyadri_satnfw", "sahyadri_satparticles", "abacus") if f in D]
    col = {"sahyadri_satnfw": "#2a6fdb", "sahyadri_satparticles": "#7fb0f0", "abacus": "#d9622b"}
    lab = {"sahyadri_satnfw": "Sahyadri NFW sat. (3)", "sahyadri_satparticles": "Sahyadri particle sat. (3)",
           "abacus": "AbacusSummit (10)"}

    def stack(fam, k):
        return np.array([d[k] for d in D[fam]], float)

    def band(ax, x, fam, k, idx=None, log=False, ls="-", label=True):
        a = stack(fam, k)
        if idx is not None:
            a = a[..., idx]
        if log:
            a = np.log10(np.where(a > 0, a, np.nan))
        m, lo, hi = np.nanmean(a, 0), np.nanmin(a, 0), np.nanmax(a, 0)
        ax.plot(x, m, ls, color=col[fam], lw=1.6, label=lab[fam] if label else None)
        if len(a) > 1:
            ax.fill_between(x, lo, hi, color=col[fam], alpha=0.25, lw=0)

    summary = {}
    # 1. mass functions
    fig, axs = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, (a, b) in zip(axs, ZB):
        t = f"{a:.1f}"
        for fam in fams:
            band(ax, MC, fam, f"mf_true5_{t}", log=True, ls="-")
            band(ax, MC, fam, f"mf_sel_{t}", log=True, ls="--", label=False)
        ax.set_title(f"{a:.1f} < z < {b:.1f}"); ax.set_xlabel(r"log M [M$_\odot$/h]"); ax.set_xlim(12.5, 15.4)
        ax.set_ylim(-8.5, -3.3); ax.grid(alpha=0.3)
    axs[0].set_ylabel(r"log dn/dlogM [(Mpc/h)$^{-3}$]")
    axs[0].plot([], [], "k-", label="true halos, ≥5 galaxies (true M)")
    axs[0].plot([], [], "k--", label="selected groups (ML M)")
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{O}/fig_massfunction.png", dpi=130); plt.close(fig)

    # 2. mass residual
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    for fam in fams:
        band(axs[0], MC, fam, "mres_all", idx=1)
        band(axs[2], MC, fam, "mres_ml", idx=1)
        a = stack(fam, "mres_ml")
        axs[2].fill_between(MC, np.nanmean(a[..., 0], 0), np.nanmean(a[..., 2], 0), color=col[fam], alpha=0.1, lw=0)
    axs[0].axhline(0, color="k", lw=0.8); axs[0].set_ylabel("median log M_ml − log M_true")
    axs[0].set_ylim(-0.4, 0.4)
    for fam in fams:
        a = stack(fam, "mres_all"); sc = 0.5 * (a[..., 2] - a[..., 0])
        axs[1].plot(MC, np.nanmean(sc, 0), color=col[fam], lw=1.6, label=lab[fam])
        axs[1].fill_between(MC, np.nanmin(sc, 0), np.nanmax(sc, 0), color=col[fam], alpha=0.25, lw=0)
    axs[1].set_ylabel("scatter (16–84%/2) [dex]"); axs[1].set_ylim(0, 0.4)
    for ax in axs[:2]:
        ax.set_xlabel(r"log M$_\mathrm{true}$"); ax.set_xlim(12.8, 15.2); ax.grid(alpha=0.3)
    axs[2].axhline(0, color="k", lw=0.8); axs[2].set_xlim(13.0, 15.2); axs[2].set_ylim(-0.8, 0.8)
    axs[2].set_xlabel(r"log M$_\mathrm{ml}$"); axs[2].set_ylabel("log M_true − log M_ml (median, 16–84%)")
    axs[2].set_title("all selected groups, at fixed ML mass", fontsize=9); axs[2].grid(alpha=0.3)
    axs[0].set_title("primary matches, at fixed true mass", fontsize=9)
    axs[0].legend(fontsize=8)
    fig.suptitle("ML mass recovery, selected groups that are primary matches, 0 < z < 0.4", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{O}/fig_massrecovery.png", dpi=130); plt.close(fig)

    # 3. halo occupation and richness
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for fam in fams:
        band(axs[0], MC, fam, "hodmean_0.0", log=True)
        band(axs[1], np.sqrt(NB[1:] * NB[:-1]), fam, "rich_grp_0.0", log=True)
        band(axs[1], np.sqrt(NB[1:] * NB[:-1]), fam, "rich_halo_0.0", log=True, ls=":", label=False)
        zc = np.arange(0.005, 0.4, 0.01)
        band(axs[2], zc, fam, "nz_sel", log=True)
    axs[0].set_xlabel(r"log M$_\mathrm{true}$"); axs[0].set_ylabel(r"log ⟨N(M$_r$−5log h < −20.37)⟩ per halo")
    axs[0].set_xlim(12.0, 15.3); axs[0].set_title("halo occupation (volume-limited), z < 0.1")
    axs[1].set_xscale("log"); axs[1].set_xlabel("members"); axs[1].set_ylabel(r"log dn/dN [(Mpc/h)$^{-3}$]")
    axs[1].set_title("richness, z < 0.1: groups (solid), true halos (dotted)")
    axs[2].set_xlabel("z"); axs[2].set_ylabel(r"log n [(Mpc/h)$^{-3}$]"); axs[2].set_title("selected groups")
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{O}/fig_occupation.png", dpi=130); plt.close(fig)

    # 4. scaling relations
    qs = [("n_mem", "log n_mem"), ("sigma_v", "σ_v [km/s]"), ("r50", "r50 [Mpc/h]"),
          ("logL_tot", "log L_tot"), ("gap12", "magnitude gap"), ("delta_ex_10", "δ_ex,10"),
          ("delta_bc_10", "δ_bc,10"), ("pct_10", "pct_10")]
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, (c, yl) in zip(axs.ravel(), qs):
        for fam in fams:
            band(ax, MC, fam, f"sc_{c}_lo", idx=1)
            band(ax, MC, fam, f"sc_{c}_hi", idx=1, ls="--", label=False)
        ax.set_xlabel(r"log M$_\mathrm{ml}$"); ax.set_ylabel(yl + " (median)"); ax.set_xlim(13.0, 15.0)
        ax.grid(alpha=0.3)
    axs[0, 0].plot([], [], "k-", label="z < 0.15"); axs[0, 0].plot([], [], "k--", label="0.25 < z < 0.4")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("selected groups: medians against ML mass (band = spread between mocks)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{O}/fig_scaling.png", dpi=130); plt.close(fig)

    # numbers for the notes
    def at(fam, k, m, idx=None):
        a = stack(fam, k)
        if idx is not None:
            a = a[..., idx]
        j = np.argmin(np.abs(MC - m))
        return float(np.nanmean(a[:, j]))
    for fam in fams:
        s = {"n_mocks": len(D[fam]), "n_sel": float(np.mean([d["n_sel"] for d in D[fam]])),
             "n_groups": float(np.mean([d["n_groups"] for d in D[fam]])),
             "ml_max": float(np.mean([d["ml_max"] for d in D[fam]])),
             "true_max": float(np.mean([d["true_max"] for d in D[fam]])),
             "frac_primary_sel": float(np.mean([d["frac_primary_sel"] for d in D[fam]]))}
        for m in (13.0, 13.5, 14.0, 14.5):
            s[f"bias_{m}"] = at(fam, "mres_all", m, 1)
            s[f"truegivenml_{m}"] = at(fam, "mres_ml", m, 1)
            a = stack(fam, "mres_all"); j = np.argmin(np.abs(MC - m))
            s[f"scatter_{m}"] = float(np.nanmean(0.5 * (a[:, j, 2] - a[:, j, 0])))
            s[f"hod_{m}"] = at(fam, "hodmean_0.0", m)
            s[f"nmem_lo_{m}"] = 10 ** at(fam, "sc_n_mem_lo", m, 1)
            s[f"sigv_lo_{m}"] = at(fam, "sc_sigma_v_lo", m, 1)
            s[f"r50_lo_{m}"] = at(fam, "sc_r50_lo", m, 1)
            s[f"dex10_lo_{m}"] = at(fam, "sc_delta_ex_10_lo", m, 1)
            s[f"pct10_lo_{m}"] = at(fam, "sc_pct_10_lo", m, 1)
            for a_, b_ in ZB:
                t = f"{a_:.1f}"
                s[f"mf_ratio_{t}_{m}"] = at(fam, f"mf_sel_{t}", m) / max(at(fam, f"mf_true5_{t}", m), 1e-30)
                s[f"mf_true5_{t}_{m}"] = at(fam, f"mf_true5_{t}", m)
        summary[fam] = s
    json.dump(summary, open(f"{O}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
