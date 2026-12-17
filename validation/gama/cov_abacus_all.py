"""Mock covariance of the group-galaxy wp from one GAMA-like copy per AbacusSummit small-box phase.

    python cov_abacus_all.py WORK OUT_DIR [TAG]

TAG (e.g. _z05) selects the measurement directories wp{TAG}, wpjk{TAG} and abacus_all/wp{TAG}.

Inputs: WORK/abacus_all/wp/ab<phase>_g00.npz (abacus_all.sh), the 50 five-copies-per-phase files in
WORK/wp/ab*_g*.npz, GAMA WORK/wp/gama_T{r3,ab3000}.npz and its jackknife WORK/wpjk/gama_Tr3.npz.
Outputs:
  cov_abacus_all.npz   mean, covariance (per sample, 30 bins) and joint covariance of each parent and its
                       three tertiles (120 bins), with the number of phases
  fig_cov_all_sigma.png   sigma per sample: all phases vs the earlier 10 x 5 copies vs GAMA jackknife;
                          convergence with the number of phases
  fig_cov_all_corr.png    joint correlation matrices (parent + tertiles) for all and sel
  fig_cov_all_chi2.png    chi^2 of every phase against the mean of the others, with GAMA marked
  fig_cov_all_rich.png    sensitivity to rich low-z clusters: wp(0.3-1) vs the richest group at 0.02<z<0.06,
                          sigma and GAMA chi^2 when phases with such a cluster are left out
  summary_cov_all.json
The richest group at 0.02 < z < 0.06 per phase is read from the group catalogue named in each wp file's meta
(cached in WORK/abacus_all/rich_lowz.json). The *_nmax300 covariances in the npz leave out phases whose
richest low-z group has more than 300 members (GAMA's has 82).
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

W, O = sys.argv[1].rstrip("/"), sys.argv[2]
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
os.makedirs(O, exist_ok=True)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SAMPLES = ["all", "all_t1", "all_t2", "all_t3", "sel", "sel_t1", "sel_t2", "sel_t3"]
files = sorted(glob.glob(f"{W}/abacus_all/wp{TAG}/ab*_g00.npz"))
def npz(f):
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


D = [npz(f) for f in files]
names = [os.path.basename(f)[:-8] for f in files]
N = len(D)
E = D[0]["rp_edges"]; rp = np.sqrt(E[1:] * E[:-1]); NB = len(rp)
X = {s: np.array([d[f"wp_{s}"] for d in D]) for s in SAMPLES}
ZF = np.array([d["nz_all"][:5].sum() / d["nz_all"].sum() for d in D])     # fraction of groups at z < 0.1
G = {T: np.load(f"{W}/wp{TAG}/gama_T{T}.npz") for T in ("r3", "ab3000")}
GJ = np.load(f"{W}/wpjk{TAG}/gama_Tr3.npz")
print(f"{N} phases")

# earlier set: 10 phases x 5 copies
old = {}
for f in sorted(glob.glob(f"{W}/wp{TAG}/ab*_g[0-9][0-9].npz")):
    old.setdefault(os.path.basename(f)[:6], []).append(npz(f))


def hart(n, p):
    return (n - p - 2) / (n - 1)


def cjk(w):
    n = len(w); d = w - w.mean(0)
    return (n - 1) / n * d.T @ d


summ = {"n_phases": N}
out = {"rp_edges": E, "n_phases": N, "phases": np.array(names), "frac_groups_z_lt_0.1": ZF}
for s in SAMPLES:
    out[f"mean_{s}"] = X[s].mean(0)
    out[f"cov_{s}"] = np.cov(X[s], rowvar=False)
for p in ("all", "sel"):
    J = np.concatenate([X[s] for s in (p, f"{p}_t1", f"{p}_t2", f"{p}_t3")], 1)
    out[f"mean_joint_{p}"] = J.mean(0)
    out[f"cov_joint_{p}"] = np.cov(J, rowvar=False)

# ---------------------------------------------------------------- sigma comparison and convergence
rng = np.random.default_rng(0)
fig, axs = plt.subplots(2, 4, figsize=(19, 8.5), sharex=True)
for ax, s in zip(axs.flat, SAMPLES):
    sig = np.sqrt(np.diag(out[f"cov_{s}"]))
    # within-phase scatter of the five copies vs between-phase scatter
    R = np.concatenate([np.array([d[f"wp_{s}"] for d in v]) - np.mean([d[f"wp_{s}"] for d in v], 0) for v in old.values()])
    s_within = np.sqrt((R ** 2).sum(0) / (len(R) - len(old)))
    s_old = np.std(np.concatenate([np.array([d[f"wp_{s}"] for d in v]) for v in old.values()]), 0, ddof=1)
    for n_, c_ in ((50, "#c6dbef"), (100, "#6baed6"), (300, "#2171b5")):
        if n_ < N:
            r = np.array([np.std(X[s][rng.choice(N, n_, replace=False)], 0, ddof=1) / sig for _ in range(200)])
            lo, hi = np.percentile(r, [16, 84], axis=0)
            ax.fill_between(rp, lo, hi, color=c_, alpha=0.6, lw=0, label=f"{n_} phases (16–84%)")
    ax.plot(rp, s_old / sig, color="#d9622b", lw=1.5, label="10 phases × 5 copies (total)")
    ax.plot(rp, s_within / sig, color="#d9622b", lw=1.2, ls="--", label="within-phase scatter of the 5 copies")
    ax.plot(rp, np.sqrt(np.diag(cjk(GJ[f"wp_jk_{s}"]))) / sig, "k.-", ms=4, lw=0.8, label="GAMA jackknife")
    ax.axhline(1, color="k", lw=0.6); ax.set_xscale("log"); ax.set_ylim(0, 2); ax.grid(alpha=0.3)
    ax.set_title(f"{s}: σ / σ(all {N} phases)", fontsize=10)
    if s.startswith("sel"):
        ax.set_xlabel(r"$r_p$ [Mpc/h]")
    k = {"0.01-0.1": (rp < 0.1), "0.1-1": (rp >= 0.1) & (rp < 1), "1-10": (rp >= 1) & (rp < 10), "10-40": rp >= 10}
    summ[s] = {"frac_err_median_" + r_: float(np.median(sig[m] / np.abs(X[s].mean(0)[m]))) for r_, m in k.items()}
    summ[s].update({"old_over_new_" + r_: float(np.median((s_old / sig)[m])) for r_, m in k.items()})
    summ[s].update({"within_over_new_" + r_: float(np.median((s_within / sig)[m])) for r_, m in k.items()})
    summ[s].update({"gamajk_over_new_" + r_: float(np.median((np.sqrt(np.diag(cjk(GJ[f'wp_jk_{s}']))) / sig)[m]))
                    for r_, m in k.items()})
axs[0, 0].legend(fontsize=7)
fig.suptitle(f"error on $w_p$ from {N} AbacusSummit phases (one GAMA-like copy each) against other estimates", fontsize=11)
fig.tight_layout(); fig.savefig(f"{O}/fig_cov_all_sigma.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------- joint correlation matrices
fig, axs = plt.subplots(1, 2, figsize=(15, 7))
for ax, p in zip(axs, ("all", "sel")):
    C = out[f"cov_joint_{p}"]; sd = np.sqrt(np.diag(C))
    im = ax.imshow(C / np.outer(sd, sd), origin="lower", vmin=-1, vmax=1, cmap="RdBu_r")
    for b in (NB, 2 * NB, 3 * NB):
        ax.axhline(b - 0.5, color="k", lw=0.6); ax.axvline(b - 0.5, color="k", lw=0.6)
    ax.set_xticks([NB / 2 + i * NB for i in range(4)], [p, "t1", "t2", "t3"])
    ax.set_yticks([NB / 2 + i * NB for i in range(4)], [p, "t1", "t2", "t3"])
    ax.set_title(f"{p} and its tertiles, {N} phases\n(each block: log $r_p$ 0.01→40 Mpc/h)", fontsize=10)
fig.colorbar(im, ax=axs, shrink=0.7, label="correlation coefficient")
fig.savefig(f"{O}/fig_cov_all_corr.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- chi^2: calibration on the mocks and GAMA
vecs = {s: (lambda d, s=s: d[f"wp_{s}"]) for s in SAMPLES}
vecs["joint_all"] = lambda d: np.concatenate([d[f"wp_{s}"] for s in ("all", "all_t1", "all_t2", "all_t3")])
vecs["joint_sel"] = lambda d: np.concatenate([d[f"wp_{s}"] for s in ("sel", "sel_t1", "sel_t2", "sel_t3")])
vecs["all_rp_gt_0.3"] = lambda d: d["wp_all"][rp > 0.3]
vecs["sel_rp_gt_0.3"] = lambda d: d["wp_sel"][rp > 0.3]
fig, axs = plt.subplots(2, 6, figsize=(22, 7.5))
summ["chi2"] = {}
for ax, (v, fn) in zip(axs.flat, vecs.items()):
    M = np.array([fn(d) for d in D]); nb = M.shape[1]
    mu, C = M.mean(0), np.cov(M, rowvar=False)
    Ci = np.linalg.inv(C) * hart(N, nb)
    # leave-one-out chi^2 of each phase (mean and covariance without it are ~ unchanged for N >> 1)
    c2 = np.einsum("ij,jk,ik->i", M - mu, Ci, M - mu) * (N / (N - 1)) ** 2
    g = {T: float((fn(G[T]) - mu) @ Ci @ (fn(G[T]) - mu)) for T in G}
    pte = {T: float(np.mean(c2 >= g[T])) for T in g}
    summ["chi2"][v] = {"nbins": nb, "hartlap": hart(N, nb), "mock_median": float(np.median(c2)),
                       "mock_frac_above_chi2_p0.05": float(np.mean(c2 > stats.chi2.ppf(0.95, nb))),
                       **{f"GAMA_T{T}": g[T] for T in g}, **{f"GAMA_T{T}_pte_mocks": pte[T] for T in g},
                       **{f"GAMA_T{T}_pte_chi2dist": float(stats.chi2.sf(g[T], nb)) for T in g}}
    ax.hist(c2, bins=40, color="#7fa7d9", density=True)
    x = np.linspace(0, max(c2.max(), g["r3"]) * 1.05, 300)
    ax.plot(x, stats.chi2.pdf(x, nb), "k-", lw=1)
    ax.axvline(g["r3"], color="#c0392b", lw=2); ax.axvline(g["ab3000"], color="#c0392b", lw=1.2, ls="--")
    ax.set_title(f"{v} ({nb} bins): GAMA {g['r3']:.0f}, PTE {pte['r3']:.2f}", fontsize=9)
fig.suptitle(f"χ² against the mean of {N} AbacusSummit phases; histogram: each phase; curve: χ² distribution; "
             "red: GAMA (solid T_r3, dashed T_ab3000)", fontsize=11)
fig.tight_layout(); fig.savefig(f"{O}/fig_cov_all_chi2.png", dpi=110); plt.close(fig)

# small-scale amplitude vs redshift mix across phases (and where GAMA sits)
k = rp < 0.2
amp = np.array([np.mean(d["wp_all"][k] * rp[k]) for d in D])
pf = np.polyfit(ZF, amp, 1); res = amp - np.polyval(pf, ZF)
gz = G["r3"]["nz_all"][:5].sum() / G["r3"]["nz_all"].sum(); ga = np.mean(G["r3"]["wp_all"][k] * rp[k])
summ["smallscale_zmix"] = {"spearman": float(stats.spearmanr(ZF, amp)[0]), "slope": float(pf[0]),
                           "amp_mean": float(amp.mean()), "amp_sd": float(amp.std()), "resid_sd": float(res.std()),
                           "GAMA_frac_z_lt_0.1": float(gz), "mock_frac_median": float(np.median(ZF)),
                           "GAMA_amp": float(ga), "GAMA_excess_raw_sigma": float((ga - amp.mean()) / amp.std()),
                           "GAMA_excess_at_its_zmix_sigma": float((ga - np.polyval(pf, gz)) / res.std())}

# ---------------------------------------------------------------- rich low-z clusters
import pyarrow.parquet as pq  # noqa: E402
RJ = f"{W}/abacus_all/rich_lowz.json"
rich = json.load(open(RJ)) if os.path.exists(RJ) else {}
for n, d in zip(names, D):
    if n[2:6] not in rich:
        t = pq.read_table(json.loads(str(d["meta"]))["groups"], columns=["n_mem", "z"]).to_pandas()
        rich[n[2:6]] = [int(t[(t.z > 0.02) & (t.z < 0.06)].n_mem.max()), int(t[(t.z > 0.02) & (t.z < 0.1)].n_mem.max())]
if "GAMA" not in rich:
    t = pq.read_table(json.loads(str(G["r3"]["meta"]))["groups"], columns=["n_mem", "z"]).to_pandas()
    rich["GAMA"] = [int(t[(t.z > 0.02) & (t.z < 0.06)].n_mem.max()), int(t[(t.z > 0.02) & (t.z < 0.1)].n_mem.max())]
json.dump(rich, open(RJ, "w"))
NMX = np.array([rich[n[2:6]][0] for n in names]); out["nmax_lowz"] = NMX
k1 = (rp > 0.3) & (rp < 1)
a1 = np.array([np.mean(d["wp_all"][k1] * rp[k1]) for d in D]); ga1 = np.mean(G["r3"]["wp_all"][k1] * rp[k1])
CUTS = [10 ** 9, 500, 300, 200]
summ["rich_lowz"] = {"GAMA_nmax": rich["GAMA"][0], "mock_nmax_pct_50_84_95_99": np.percentile(NMX, [50, 84, 95, 99]).tolist(),
                     "frac_mock_above_GAMA": float(np.mean(NMX > rich["GAMA"][0])),
                     "spearman_wp0.3-1_vs_nmax": float(stats.spearmanr(NMX, a1)[0]), "cuts": {}}
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
axs[0].scatter(NMX, a1, s=4, color="#4a7fc1", alpha=0.6)
axs[0].scatter([rich["GAMA"][0]], [ga1], s=60, color="#c0392b", marker="*", label="GAMA", zorder=3)
axs[0].set_xscale("log"); axs[0].set_xlabel("members of the richest group at 0.02<z<0.06")
axs[0].set_ylabel(r"mean $r_p w_p$, all, 0.3<$r_p$<1"); axs[0].legend(); axs[0].grid(alpha=0.3)
sig0 = {s: np.std(X[s], 0, ddof=1) for s in ("all", "sel")}
for cut, ls in zip(CUTS[1:], ("-", "--", ":")):
    m = NMX <= cut
    for ax, s in zip(axs[1:], ("all", "sel")):
        ax.plot(rp, np.std(X[s][m], 0, ddof=1) / sig0[s], ls=ls, color="k", label=f"n_max ≤ {cut} ({m.sum()} phases)")
for ax, s in zip(axs[1:], ("all", "sel")):
    ax.plot(rp, np.sqrt(np.diag(cjk(GJ[f"wp_jk_{s}"]))) / sig0[s], ".-", color="#d9622b", ms=4, lw=0.8, label="GAMA jackknife")
    ax.axhline(1, color="k", lw=0.5); ax.set_xscale("log"); ax.set_ylim(0, 1.4); ax.grid(alpha=0.3)
    ax.set_xlabel(r"$r_p$ [Mpc/h]"); ax.set_title(f"{s}: σ / σ(all {N} phases)", fontsize=10); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{O}/fig_cov_all_rich.png", dpi=110); plt.close(fig)
for cut in CUTS:
    m = NMX <= cut; n = int(m.sum()); r = {"n_phases": n}
    for v in ("all", "sel", "joint_all", "joint_sel", "all_rp_gt_0.3", "sel_rp_gt_0.3"):
        M = np.array([vecs[v](d) for d, k_ in zip(D, m) if k_]); nb = M.shape[1]
        mu, C = M.mean(0), np.cov(M, rowvar=False); Ci = np.linalg.inv(C) * hart(n, nb)
        c2 = np.einsum("ij,jk,ik->i", M - mu, Ci, M - mu) * (n / (n - 1)) ** 2
        g = float((vecs[v](G["r3"]) - mu) @ Ci @ (vecs[v](G["r3"]) - mu))
        r[v] = {"GAMA_Tr3": g, "pte_mocks": float(np.mean(c2 >= g)), "pte_chi2dist": float(stats.chi2.sf(g, nb)),
                "mock_frac_above_chi2_p0.05": float(np.mean(c2 > stats.chi2.ppf(0.95, nb)))}
    summ["rich_lowz"]["cuts"]["none" if cut > 10 ** 8 else str(cut)] = r
m = NMX <= 300
for s in SAMPLES:
    out[f"mean_{s}_nmax300"] = X[s][m].mean(0); out[f"cov_{s}_nmax300"] = np.cov(X[s][m], rowvar=False)
for p in ("all", "sel"):
    J = np.concatenate([X[s][m] for s in (p, f"{p}_t1", f"{p}_t2", f"{p}_t3")], 1)
    out[f"mean_joint_{p}_nmax300"] = J.mean(0); out[f"cov_joint_{p}_nmax300"] = np.cov(J, rowvar=False)
np.savez_compressed(f"{O}/cov_abacus_all.npz", **out)
json.dump(summ, open(f"{O}/summary_cov_all.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
