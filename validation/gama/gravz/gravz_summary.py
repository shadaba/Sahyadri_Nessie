"""Summary of the signed-mu group-galaxy measurements (gravz_xi.py): gravitational-redshift template,
selection baseline, covariance, GAMA tests and the survey area needed for a detection.

    python gravz_summary.py WORK [OUTDIR=WORK/gravz/plots]

Inputs WORK/gravz/xi/{gama_*, r?_sat*_g??, ab30??_g??}.npz and WORK/gravz/xi_abacus/ab*_g00.npz.
Statistics (BCG centres; iterative centres reported in the json):
  v  : <dv>(R) in 9 projected bins 0-3 Mpc/h [km/s]
  x1 : dipole xi_1(s), 11 bins 0.5-20 Mpc/h
For each centre sample:
  template t   = mean over the 60 Sahyadri copies of (gr - rsd) [and (grtd - rsd)]: the paired difference
                 removes cosmic variance, so t is the gravitational(+TD) signal at this group selection
  baseline b   = mean of rsd over the 1288 Abacus phases (and over the 60 Sahyadri copies): the dipole that
                 geometry, selection and the group finder produce without any relativistic term
  covariance C = scatter of rsd over the 1288 Abacus phases (GAMA area, 179.9 deg^2), Hartlap-corrected
  GAMA         : chi^2 of (d - b) vs 0; amplitude A = t'C^-1(d - b)/t'C^-1 t, sigma_A = (t'C^-1 t)^-1/2
  expected S/N = (t'C^-1 t)^1/2 at the GAMA area; area for n sigma = 179.9 (n / SN)^2 deg^2 (C ~ 1/area)
  noise bias   : t'C^-1 t - tr(C^-1 C_t), C_t from the scatter of the six family templates (r3-5 x satnfw/satparticles)
  recovery     : template from the satnfw copies fitted to the paired (gr - rsd) differences of the satparticles
                 copies and vice versa: the mean amplitude tests the template, the scatter its noise
"""
import glob
import json
import os
import sys

import numpy as np

AREA = 179.92
DESI = {"DR1": 7500.0, "Y5": 14000.0, "ext": 17000.0}     # BGS areas: DR1, full 5-year survey, DESI extension
SAMPLES = ("all", "n5", "sel", "m12", "m13", "m135", "m14")
LAB = {"all": "all n>=2", "n5": "n>=5", "sel": "selected", "m12": "logM 12-13", "m13": "logM 13-13.5",
       "m135": "logM 13.5-14", "m14": "logM>=14"}
SMIN = 0.5


def load(files, keys):
    out = {k: [] for k in keys}
    names = []
    for f in sorted(files):
        d = np.load(f)
        if not all(k in d for k in keys):
            continue
        for k in keys:
            out[k].append(d[k])
        names.append(os.path.basename(f)[:-4])
    return {k: np.array(v) for k, v in out.items()}, names


def stat_keys(cen, s, v):
    return [f"vmean_{cen}_{s}_{v}", f"xil_{cen}_{s}_{v}"]


def vec(D, cen, s, v, sm):
    """data vector [v(R) (9), xi_1(s >= SMIN)]"""
    vv = D[f"vmean_{cen}_{s}_{v}"]
    x1 = D[f"xil_{cen}_{s}_{v}"][:, 1, :][:, sm]
    return vv, x1


def fit(t, d, Ci):
    F = t @ Ci @ t
    return (t @ Ci @ d) / F, 1 / np.sqrt(F), np.sqrt(F)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("W"); ap.add_argument("od", nargs="?")
    ap.add_argument("--nab", type=int, default=0, help="use only the first NAB Abacus phases (0 = all)")
    a = ap.parse_args()
    W = a.W
    od = a.od or f"{W}/gravz/plots"
    os.makedirs(od, exist_ok=True)
    X = f"{W}/gravz/xi"
    d0 = np.load(sorted(glob.glob(f"{X}/*.npz"))[0])
    se = d0["s_edges"]; sc = np.sqrt(se[1:] * se[:-1]); sm = sc >= SMIN
    Re = d0["R_edges"]; Rc = 0.5 * (Re[1:] + Re[:-1])
    res = {"s_c": sc[sm].tolist(), "R_c": Rc.tolist(), "area_gama": AREA, "samples": {}}
    cache = {}
    for cen in ("bcg", "cen"):
        for s in SAMPLES:
            ks = stat_keys(cen, s, "rsd")
            kg = stat_keys(cen, s, "gr") + stat_keys(cen, s, "grtd") + stat_keys(cen, s, "grloc")
            SA, nsa = load(glob.glob(f"{X}/r?_sat*_g??.npz"), ks + kg)
            fab = sorted(glob.glob(f"{W}/gravz/xi_abacus/ab*_g00.npz"))
            AB, nab = load(fab[:a.nab] if a.nab else fab, ks)
            GA = {g: np.load(f"{X}/gama_{g}.npz") for g in ("Tr3", "Tab3000") if os.path.exists(f"{X}/gama_{g}.npz")}
            if len(nsa) < 10 or len(nab) < 50:
                continue
            r = {"n_sahyadri": len(nsa), "n_abacus": len(nab)}
            vr, xr = vec(SA, cen, s, "rsd", sm)
            vab, xab = vec(AB, cen, s, "rsd", sm)
            tv = {}; tx = {}
            for var in ("gr", "grtd", "grloc"):
                vg, xg = vec(SA, cen, s, var, sm)
                tv[var] = np.nanmean(vg - vr, 0); tx[var] = np.nanmean(xg - xr, 0)
                r[f"template_v_{var}"] = tv[var].tolist(); r[f"template_x1_{var}"] = tx[var].tolist()
                r[f"template_v_{var}_err"] = (np.nanstd(vg - vr, 0) / np.sqrt(len(nsa))).tolist()
            # satnfw vs satparticles split of the fiducial template
            for kind in ("satnfw", "satparticles"):
                m = np.array([kind in n for n in nsa])
                vg, _ = vec(SA, cen, s, "gr", sm)
                r[f"template_v_gr_{kind}"] = np.nanmean(vg[m] - vr[m], 0).tolist()
            for stat, Ab, Sa, T in (("v", vab, vr, tv), ("x1", xab, xr, tx)):
                ok = np.all(np.isfinite(Ab), 1)
                Ab = Ab[ok]
                n, p = Ab.shape
                b = Ab.mean(0)
                Cm = np.cov(Ab.T)
                h = (n - p - 2) / (n - 1)
                Ci = h * np.linalg.inv(Cm)
                sig = np.sqrt(np.diag(Cm))
                q = {"baseline_abacus": b.tolist(), "baseline_sahyadri": np.nanmean(Sa, 0).tolist(),
                     "sigma_gama_area": sig.tolist(), "sigma_sahyadri": np.nanstd(Sa, 0).tolist(),
                     "hartlap": h, "n_cov": int(n)}
                fam = np.array([n.rsplit("_g", 1)[0] for n in nsa])
                kinds = np.array(["satparticles" if "satparticles" in n else "satnfw" for n in nsa])
                for var in ("gr", "grtd"):
                    t = T[var]
                    vg, xg = vec(SA, cen, s, var, sm)
                    G = vg if stat == "v" else xg
                    D = G - Sa                                     # paired differences, per copy
                    # template noise from the scatter of the six family means (copies of one box are correlated)
                    Tf = np.array([np.nanmean(D[fam == f], 0) for f in np.unique(fam)])
                    Ct = np.cov(Tf.T) / len(Tf)
                    F = t @ Ci @ t
                    nb = float(np.trace(Ci @ Ct))
                    Fc = max(F - nb, 1e-12)
                    sn = float(np.sqrt(Fc))
                    q[f"sn_gama_{var}_raw"] = float(np.sqrt(F)); q[f"noise_bias_{var}"] = nb
                    q[f"sn_gama_{var}"] = sn
                    q[f"area_3sig_{var}"] = float(AREA * (3 / sn) ** 2)
                    q[f"area_5sig_{var}"] = float(AREA * (5 / sn) ** 2)
                    for kd, ad in DESI.items():
                        q[f"sn_{kd}_{var}"] = float(sn * np.sqrt(ad / AREA))
                    q[f"template_err_{var}"] = np.sqrt(np.diag(Ct)).tolist()
                    # cross-family recovery: template from one satellite model, fitted on the other's copies
                    rec = {}
                    for kt, kf in (("satnfw", "satparticles"), ("satparticles", "satnfw")):
                        tt = np.nanmean(D[kinds == kt], 0)
                        Ft = tt @ Ci @ tt
                        A = np.array([(tt @ Ci @ g) / Ft for g in D[kinds == kf] if np.all(np.isfinite(g))])
                        rec[f"{kt}_on_{kf}"] = [float(A.mean()), float(A.std() / np.sqrt(len(A))), float(A.std())]
                    q[f"recovery_{var}"] = rec
                for g, Gd in GA.items():
                    dv, dx = (Gd[f"vmean_{cen}_{s}_rsd"], Gd[f"xil_{cen}_{s}_rsd"][1][sm])
                    d = dv if stat == "v" else dx
                    if not np.all(np.isfinite(d)):
                        continue
                    for bn, bb in (("abacus", b), ("sahyadri", np.nanmean(Sa, 0)), ("zero", 0 * b)):
                        e = d - bb
                        c2 = float(e @ Ci @ e)
                        from scipy.stats import chi2 as _c2
                        A, sA, _ = fit(T["gr"], e, Ci)
                        q[f"gama_{g}_{bn}"] = {"chi2": c2, "dof": p, "pte": float(_c2.sf(c2, p)),
                                               "A_gr": float(A), "sigA": float(sA)}
                    q[f"gama_{g}_data"] = d.tolist()
                    # mock distribution of chi2 (Abacus rsd about their mean) for the PTE check
                r[stat] = q
                cache[(cen, s, stat)] = dict(b=b, sig=sig, T=T, Sa=Sa, Ab=Ab,
                                             G={g: (GA[g][f"vmean_{cen}_{s}_rsd"] if stat == "v" else
                                                    GA[g][f"xil_{cen}_{s}_rsd"][1][sm]) for g in GA})
            if "Tr3" in GA:
                r["n_centres_gama_Tr3"] = int(GA["Tr3"][f"nc_{cen}_{s}"])
                r["zmed_gama_Tr3"] = float(GA["Tr3"][f"zmed_{cen}_{s}"])
                r["lmmed_gama_Tr3"] = float(GA["Tr3"][f"lmmed_{cen}_{s}"])
            r0 = np.load(f"{X}/{nsa[0]}.npz")
            r["zmed_sahyadri"] = float(np.median([np.load(f"{X}/{n}.npz")[f"zmed_{cen}_{s}"] for n in nsa[:10]]))
            r["lmmed_sahyadri"] = float(np.median([np.load(f"{X}/{n}.npz")[f"lmmed_{cen}_{s}"] for n in nsa[:10]]))
            r["n_centres_abacus_med"] = float(np.median([np.load(f)[f"nc_{cen}_{s}"] for f in fab[:20]]))
            r["n_centres_sahyadri_med"] = float(np.median([np.load(f"{X}/{n}.npz")[f"nc_{cen}_{s}"] for n in nsa[:10]]))
            res["samples"][f"{cen}_{s}"] = r
            g = (f"GAMA Tr3 x1 A={r['x1']['gama_Tr3_abacus']['A_gr']:.1f}+-{r['x1']['gama_Tr3_abacus']['sigA']:.1f}"
                 if "gama_Tr3_abacus" in r["x1"] else "")
            print(f"{cen}_{s}: n_ab {len(nab)} SN(v, gr) {r['v']['sn_gama_gr']:.2f}  SN(x1, gr) {r['x1']['sn_gama_gr']:.2f}  "
                  f"area3sig v {r['v']['area_3sig_gr']:.0f}  x1 {r['x1']['area_3sig_gr']:.0f} deg2  "
                  f"x1 SN DR1/Y5/ext {r['x1']['sn_DR1_gr']:.1f}/{r['x1']['sn_Y5_gr']:.1f}/{r['x1']['sn_ext_gr']:.1f}  {g}", flush=True)
    with open(f"{od}/summary_gravz.json", "w") as f:
        json.dump(res, f, indent=1)
    vecs = {"R_c": Rc, "s_c": sc[sm]}
    for (c, s, st), dd in cache.items():
        k = f"{c}_{s}_{st}"
        vecs[f"{k}_baseline_abacus"] = dd["b"]; vecs[f"{k}_sigma"] = dd["sig"]
        vecs[f"{k}_cov"] = np.cov(dd["Ab"].T); vecs[f"{k}_abacus"] = dd["Ab"]
        vecs[f"{k}_sahyadri_rsd"] = dd["Sa"]
        for var in ("gr", "grtd", "grloc"):
            vecs[f"{k}_template_{var}"] = dd["T"][var]
        for g in dd["G"]:
            vecs[f"{k}_gama_{g}"] = dd["G"][g]
    np.savez_compressed(f"{od}/gravz_vectors.npz", **vecs)
    plots(cache, res, Rc, sc[sm], od)


def plots(cache, res, Rc, sc, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, mut = "#222222", "#777777"
    cg, cr, ct = "#2a6fbb", "#c4502a", "#3f8f4f"
    show = ("all", "sel", "m135", "m14")
    # 1. velocity offset: GAMA vs mocks, and the template
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
    for j, s in enumerate(show):
        c = cache.get(("bcg", s, "v"))
        if c is None:
            continue
        a = ax[0, j]
        a.fill_between(Rc, c["b"] - c["sig"], c["b"] + c["sig"], color="#cccccc", lw=0, label="Abacus rsd mean ± 1σ (GAMA area)")
        a.plot(Rc, np.nanmean(c["Sa"], 0), color=mut, lw=1.5, ls="--", label="Sahyadri rsd mean")
        if "Tr3" in c["G"]:
            a.errorbar(Rc, c["G"]["Tr3"], c["sig"], color=cg, marker="o", ms=4, lw=1.2, label="GAMA (Tr3)")
            a.plot(Rc, c["G"]["Tab3000"], color=cg, marker="s", ms=3, lw=0, mfc="none", label="GAMA (Tab3000)")
        a.axhline(0, color=ink, lw=0.6)
        rs = res['samples'][f'bcg_{s}']
        a.set_title(f"{LAB[s]}: N = {rs.get('n_centres_gama_Tr3', int(rs['n_centres_sahyadri_med']))}", fontsize=10)
        if j == 0:
            a.set_ylabel(r"$\langle\Delta v\rangle$ around BCG [km/s]"); a.legend(fontsize=7, frameon=False)
        a = ax[1, j]
        a.plot(Rc, c["T"]["gr"], color=cr, marker="o", ms=4, lw=1.5, label="grav. redshift (gr − rsd)")
        a.plot(Rc, c["T"]["grtd"], color=ct, marker="^", ms=4, lw=1.5, label="+ transverse Doppler")
        e = np.array(res["samples"][f"bcg_{s}"]["template_v_gr_err"])
        a.fill_between(Rc, c["T"]["gr"] - c["sig"], c["T"]["gr"] + c["sig"], color=cr, alpha=0.12, lw=0,
                       label="±1σ GAMA-area noise")
        a.axhline(0, color=ink, lw=0.6)
        a.set_ylim(-4 * max(1, np.nanmax(np.abs(c["T"]["grtd"]))), 4 * max(1, np.nanmax(np.abs(c["T"]["grtd"]))))
        a.set_xlabel(r"projected $R$ [Mpc/$h$]")
        if j == 0:
            a.set_ylabel(r"mock signal $\langle\Delta v\rangle$ [km/s]"); a.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{od}/fig_gravz_vmean.png", dpi=130); plt.close(fig)
    # 2. dipole
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
    for j, s in enumerate(show):
        c = cache.get(("bcg", s, "x1"))
        if c is None:
            continue
        a = ax[0, j]
        a.fill_between(sc, sc * (c["b"] - c["sig"]), sc * (c["b"] + c["sig"]), color="#cccccc", lw=0, label="Abacus rsd ± 1σ")
        a.plot(sc, sc * np.nanmean(c["Sa"], 0), color=mut, ls="--", lw=1.5, label="Sahyadri rsd mean")
        if "Tr3" in c["G"]:
            a.errorbar(sc, sc * c["G"]["Tr3"], sc * c["sig"], color=cg, marker="o", ms=4, lw=1.2, label="GAMA (Tr3)")
        a.axhline(0, color=ink, lw=0.6); a.set_xscale("log")
        a.set_title(LAB[s], fontsize=10)
        if j == 0:
            a.set_ylabel(r"$s\,\xi_1(s)$ [Mpc/$h$]"); a.legend(fontsize=7, frameon=False)
        a = ax[1, j]
        a.plot(sc, sc * c["T"]["gr"], color=cr, marker="o", ms=4, lw=1.5, label="gr − rsd")
        a.plot(sc, sc * c["T"]["grtd"], color=ct, marker="^", ms=4, lw=1.5, label="grtd − rsd")
        a.fill_between(sc, sc * (c["T"]["gr"] - c["sig"]), sc * (c["T"]["gr"] + c["sig"]), color=cr, alpha=0.12, lw=0)
        a.axhline(0, color=ink, lw=0.6); a.set_xscale("log"); a.set_xlabel(r"$s$ [Mpc/$h$]")
        m = np.nanmax(np.abs(sc * c["T"]["grtd"]))
        a.set_ylim(-4 * m, 4 * m)
        if j == 0:
            a.set_ylabel(r"mock signal $s\,\Delta\xi_1$"); a.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{od}/fig_gravz_dipole.png", dpi=130); plt.close(fig)
    # 3. area needed
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ss = [s for s in SAMPLES if f"bcg_{s}" in res["samples"]]
    x = np.arange(len(ss))
    for a, st, ttl in ((ax[0], "v", r"$\langle\Delta v\rangle(R)$"), (ax[1], "x1", r"$\xi_1(s)$")):
        for k, (var, col) in enumerate((("gr", cr), ("grtd", ct))):
            y = [res["samples"][f"bcg_{s}"][st][f"area_3sig_{var}"] for s in ss]
            a.bar(x + (k - 0.5) * 0.38, y, 0.36, color=col, label={"gr": "grav. redshift", "grtd": "+ transverse Doppler"}[var])
        a.axhline(AREA, color=cg, lw=1, ls="--"); a.text(len(ss) - 0.6, AREA * 1.15, "GAMA", color=cg, fontsize=8, ha="right")
        a.axhline(14000, color=mut, lw=1, ls=":"); a.text(len(ss) - 0.6, 14000 * 1.15, "14 000 deg²", color=mut, fontsize=8, ha="right")
        a.axhline(41253, color=ink, lw=1, ls=":"); a.text(len(ss) - 0.6, 41253 * 1.15, "full sky", color=ink, fontsize=8, ha="right")
        a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([LAB[s] for s in ss], rotation=30, fontsize=8)
        a.set_ylabel("area for 3σ at GAMA depth [deg²]"); a.set_title(ttl, fontsize=10); a.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{od}/fig_gravz_area.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
