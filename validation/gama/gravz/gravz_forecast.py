"""DESI-BGS forecast for the gravitational-redshift dipole: S/N at the DR1, Y5 and extension areas for
three magnitude limits, from the per-depth summaries of gravz_summary.py.

    python gravz_forecast.py OUTDIR LABEL=SUMMARY.json [LABEL=SUMMARY.json ...]

S/N(area) = S/N(179.9 deg^2) * sqrt(area / 179.9): the covariance of each depth is measured on
GAMA-footprint copies (three 12 x 5 deg fields) and scaled as 1/area. A contiguous footprint loses fewer
pairs at the edges, so the scaling is conservative at the 20 Mpc/h pair scale.
Writes OUTDIR/forecast_desi.json and fig_gravz_desi.png.
"""
import json
import sys

import numpy as np

AREA = 179.92
DESI = {"DR1": 7500.0, "Y5": 14000.0, "ext": 17000.0}
SAMPLES = ("all", "n5", "sel", "m12", "m13", "m135", "m14")
LAB = {"all": "all n>=2", "n5": "n>=5", "sel": "selected", "m12": "logM 12-13", "m13": "logM 13-13.5",
       "m135": "logM 13.5-14", "m14": "logM>=14"}


def main():
    od = sys.argv[1]
    depths = [a.split("=", 1) for a in sys.argv[2:]]
    out = {"areas": DESI, "area_ref": AREA, "depths": {}}
    for lab, f in depths:
        r = json.load(open(f))["samples"]
        d = {}
        for s in SAMPLES:
            k = f"bcg_{s}"
            if k not in r:
                continue
            q = r[k]
            e = {"n_centres_per_deg2": q.get("n_centres_sahyadri_med", np.nan) / AREA,
                 "n_centres_abacus_per_deg2": q.get("n_centres_abacus_med", np.nan) / AREA,
                 "zmed": q.get("zmed_sahyadri"), "lmmed": q.get("lmmed_sahyadri")}
            for st in ("v", "x1"):
                for var in ("gr", "grtd"):
                    sn = q[st][f"sn_gama_{var}"]
                    e[f"{st}_{var}_sn_ref"] = sn
                    for kd, ad in DESI.items():
                        e[f"{st}_{var}_sn_{kd}"] = sn * np.sqrt(ad / AREA)
                    e[f"{st}_{var}_area_3sig"] = AREA * (3 / sn) ** 2
                    e[f"{st}_{var}_area_5sig"] = AREA * (5 / sn) ** 2
                e[f"{st}_recovery"] = q[st]["recovery_gr"]
            d[s] = e
        out["depths"][lab] = d
    json.dump(out, open(f"{od}/forecast_desi.json", "w"), indent=1)
    for lab, d in out["depths"].items():
        print(f"== {lab}")
        for s, e in d.items():
            print(f"  {LAB[s]:14s} n/deg2 {e['n_centres_per_deg2']:6.2f}  x1 S/N DR1 {e['x1_gr_sn_DR1']:4.1f} "
                  f"Y5 {e['x1_gr_sn_Y5']:4.1f} ext {e['x1_gr_sn_ext']:4.1f} (+TD {e['x1_grtd_sn_Y5']:4.1f})  "
                  f"v S/N Y5 {e['v_gr_sn_Y5']:4.1f}  3sig {e['x1_gr_area_3sig']:7.0f} deg2")
    plot(out, od)


def plot(out, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#7a7a7a", "#2a6fbb", "#c4502a", "#3f8f4f"]
    show = ("sel", "n5", "m14", "all")
    A = np.logspace(np.log10(100), np.log10(41253), 200)
    fig, ax = plt.subplots(1, len(show), figsize=(15, 4.3), sharey=True)
    for j, s in enumerate(show):
        a = ax[j]
        for i, (lab, d) in enumerate(out["depths"].items()):
            if s not in d:
                continue
            sn = d[s]["x1_gr_sn_ref"]
            a.plot(A, sn * np.sqrt(A / AREA), color=cols[i % 4], lw=2, label=lab)
            a.plot(A, d[s]["x1_grtd_sn_ref"] * np.sqrt(A / AREA), color=cols[i % 4], lw=1, ls="--")
        for kd, ad in DESI.items():
            a.axvline(ad, color="#bbbbbb", lw=1, ls=":")
            a.text(ad * 1.03, 0.12, {"DR1": "DR1", "Y5": "Y5", "ext": "ext."}[kd], fontsize=8, color="#555555", rotation=90)
        a.axvline(AREA, color="#bbbbbb", lw=1, ls=":"); a.text(AREA * 1.05, 0.12, "GAMA", fontsize=8, color="#555555", rotation=90)
        for n in (3, 5):
            a.axhline(n, color="#222222", lw=0.7, ls="-." if n == 3 else "-")
        a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.1, 15)
        a.set_xlabel("area [deg²]"); a.set_title(LAB[s], fontsize=10)
        if j == 0:
            a.set_ylabel(r"dipole $\xi_1$ S/N (grav. redshift; dashed: +TD)")
            a.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{od}/fig_gravz_desi.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
