"""Projected group-galaxy cross-correlation wp(rp) on a GAMA-footprint catalogue (data or mock).

    python wp_groups.py GROUPS.parquet OUT.npz [--zmin 0.02 --zmax 0.4 --nthreads 8]

Samples (groups):  all = n_mem >= 2;  sel = `selected` (n >= 5, log M_ml >= 13, p_good >= 0.4);
each also split into three equal-number bins of delta_ex_5 (5 Mpc/h overdensity without the group's
own members) defined at FIXED REDSHIFT: groups are ranked in slices of dz = 0.02, so the three bins
share the n(z) of their parent and differ only in environment (the flux-limited tracer makes the
raw delta drift with z through shot noise and tracer bias).
Galaxies: every target of the members file (flux limited, r < 19.8), at zmin < z < zmax.

Estimator (Landy-Szalay cross):  xi = [DgDG - DgRG - RgDG + RgRG] / RgRG  (normalised counts),
wp = 2 sum_pi xi dpi, rp in 30 log bins 0.01-40 Mpc/h, pi < 40 Mpc/h (1 Mpc/h bins). Comoving
distances in Mpc/h (h = 0.6736, Om = 0.3138).
Randoms: uniform over the GAMA II equatorial rectangles (the mocks are rotated into the same
footprint); redshifts drawn from the sample they stand for (galaxies from galaxies, groups from the
parent group sample), so each random follows its sample's n(z). The tertile bins use the RANDOMS OF
THEIR PARENT (same n(z) by construction): DgRG and RgRG are counted once per parent.
"""
import argparse
import json
import time

import numpy as np
import pyarrow.parquet as pq

FIELDS = [((129.0, 141.0), (-2.0, 3.0)), ((174.0, 186.0), (-3.0, 2.0)), ((211.5, 223.5), (-2.0, 3.0))]
RP = np.logspace(-2, np.log10(40), 31)
PIMAX = 40
OM = 0.3138
DZ = 0.02


def chi(z):
    zz = np.linspace(0, 0.7, 7001)
    e = 1 / np.sqrt(OM * (1 + zz) ** 3 + 1 - OM)
    c = np.concatenate([[0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(zz))]) * 2997.92458
    return np.interp(z, zz, c)


def randoms(n, rng):
    """uniform on the three rectangles (uniform in RA and sin Dec), area weighted"""
    a = np.array([np.radians(r1 - r0) * (np.sin(np.radians(d1)) - np.sin(np.radians(d0))) for (r0, r1), (d0, d1) in FIELDS])
    k = rng.choice(len(FIELDS), n, p=a / a.sum())
    ra, dec = np.empty(n), np.empty(n)
    for i, ((r0, r1), (d0, d1)) in enumerate(FIELDS):
        m = k == i
        ra[m] = rng.uniform(r0, r1, m.sum())
        dec[m] = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(d0)), np.sin(np.radians(d1)), m.sum())))
    return ra, dec


def counts(a, b, nthreads):
    from Corrfunc.mocks import DDrppi_mocks
    r = DDrppi_mocks(autocorr=0, cosmology=1, nthreads=nthreads, pimax=PIMAX, binfile=RP,
                     RA1=a[0], DEC1=a[1], CZ1=a[2], RA2=b[0], DEC2=b[1], CZ2=b[2],
                     is_comoving_dist=True, output_rpavg=False)
    return r["npairs"].reshape(len(RP) - 1, PIMAX).astype(float)


def tertiles(z, d):
    """0/1/2 by delta rank inside redshift slices of width DZ; -1 where delta is not finite"""
    lab = np.full(len(z), -1)
    sl = np.floor(z / DZ).astype(int)
    for s in np.unique(sl):
        m = (sl == s) & np.isfinite(d)
        if m.sum() < 3:
            continue
        idx = np.flatnonzero(m)
        r = np.argsort(np.argsort(d[idx], kind="stable"), kind="stable")
        lab[idx] = np.minimum((3 * r) // len(idx), 2)
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups"); ap.add_argument("out")
    ap.add_argument("--zmin", type=float, default=0.02); ap.add_argument("--zmax", type=float, default=0.4)
    ap.add_argument("--nthreads", type=int, default=8); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fgal", type=float, default=5.0, help="galaxy randoms per galaxy")
    ap.add_argument("--nrg", type=int, default=400000, help="minimum group randoms per parent")
    ap.add_argument("--split", default="delta_ex_5")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    G = pq.read_table(a.groups, columns=["n_mem", "ra", "dec", "z", "selected", "delta_5", "delta_ex_5", "pct_5",
                                         "f_in_5"]).to_pandas()
    M = pq.read_table(a.groups[:-len("_groups.parquet")] + "_members.parquet", columns=["ra", "dec", "z_used"]).to_pandas()
    M = M[(M.z_used > a.zmin) & (M.z_used < a.zmax)]
    G = G[(G.z > a.zmin) & (G.z < a.zmax) & (G.n_mem >= 2)].reset_index(drop=True)
    gal = (M.ra.values, M.dec.values, chi(M.z_used.values))
    nrg_gal = int(a.fgal * len(M))
    rra, rdec = randoms(nrg_gal, rng)
    rgal = (rra, rdec, chi(rng.choice(M.z_used.values, nrg_gal)))
    out = {"rp_edges": RP, "pimax": PIMAX, "n_gal": len(M), "n_rgal": nrg_gal}
    parents = {"all": np.ones(len(G), bool), "sel": G.selected.values.astype(bool)}
    for p, pm in parents.items():
        P = G[pm]
        lab = tertiles(P.z.values, P[a.split].values.astype(float))
        nr = max(a.nrg, 30 * len(P))
        qra, qdec = randoms(nr, rng)
        rgrp = (qra, qdec, chi(rng.choice(P.z.values, nr)))
        DgRG = counts(gal, rgrp, a.nthreads)
        RgRG = counts(rgal, rgrp, a.nthreads)
        subs = {p: np.ones(len(P), bool)}
        subs.update({f"{p}_t{k + 1}": lab == k for k in range(3)})
        for s, sm in subs.items():
            S = P[sm]
            d = (S.ra.values, S.dec.values, chi(S.z.values))
            DgDG = counts(gal, d, a.nthreads)
            RgDG = counts(rgal, d, a.nthreads)
            ng, nG = len(M), len(S)
            rr = RgRG / (nrg_gal * nr)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = (DgDG / (ng * nG) - DgRG / (ng * nr) - RgDG / (nrg_gal * nG) + rr) / rr
            out[f"wp_{s}"] = 2 * np.nansum(xi, 1)
            out[f"n_{s}"] = nG
            out[f"DgDG_{s}"] = DgDG
            out[f"nz_{s}"] = np.histogram(S.z, np.arange(0, 0.401, 0.02))[0]
            for c in ("delta_5", "delta_ex_5", "pct_5"):
                out[f"{c}_{s}"] = S[c].values.astype("float32")
            out[f"zmed_{s}"] = float(np.median(S.z))
            out[f"nmem_med_{s}"] = float(np.median(S.n_mem))
        out[f"tertile_edges_{p}"] = np.array([[np.nanpercentile(P[a.split][(np.floor(P.z / DZ) == s)], [100 / 3, 200 / 3])
                                               if ((np.floor(P.z / DZ) == s) & np.isfinite(P[a.split])).sum() >= 3 else [np.nan, np.nan]
                                               for s in range(int(a.zmax / DZ))]]).reshape(-1, 2)
        out[f"n_rgrp_{p}"] = nr
        print(f"{p}: {len(P)} groups, tertiles {[int((lab == k).sum()) for k in range(3)]}, randoms {nr}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    out["nz_gal"] = np.histogram(M.z_used, np.arange(0, 0.401, 0.02))[0]
    out["meta"] = json.dumps({"groups": a.groups, "zmin": a.zmin, "zmax": a.zmax, "split": a.split, "dz_slice": DZ,
                              "fgal": a.fgal, "seed": a.seed})
    np.savez_compressed(a.out, **out)
    print(f"-> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
