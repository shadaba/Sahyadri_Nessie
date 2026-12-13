"""Jackknife wp(rp) for the group-galaxy samples of wp_groups.py (same samples, bins, randoms recipe).

    python wp_jk.py GROUPS.parquet OUT.npz [--nra 6 --ndec 2 --nthreads 8]

Regions: each GAMA rectangle split into nra x ndec equal cells (default 6 x 2 = 12 per field, 36 in
all; about 2 x 2.5 deg, i.e. 20 x 25 Mpc/h at z = 0.2). Delete-one counts come from per-region
counts without pair lists:  C_{-k} = C - C(A_k, B) - C(A, B_k) + C(A_k, B_k).
Normalisations use the numbers left after removing region k. Output: wp (full) and wp_jk (Nreg x
Nbin) for every sample; covariance = (N-1)/N sum (wp_k - mean)^2.
"""
import argparse
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wp_groups import FIELDS, RP, PIMAX, chi, counts, randoms, tertiles  # noqa: E402


def region(ra, dec, nra, ndec):
    lab = np.full(len(ra), -1)
    for i, ((r0, r1), (d0, d1)) in enumerate(FIELDS):
        m = (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
        a = np.minimum(((ra[m] - r0) / (r1 - r0) * nra).astype(int), nra - 1)
        b = np.minimum(((dec[m] - d0) / (d1 - d0) * ndec).astype(int), ndec - 1)
        lab[m] = i * nra * ndec + a * ndec + b
    return lab


def sub(x, m):
    return tuple(v[m] for v in x)


def jk_counts(A, la, B, lb, nreg, nth):
    """total counts and delete-one counts (nreg, nrp, npi)"""
    T = counts(A, B, nth)
    out = np.empty((nreg,) + T.shape)
    for k in range(nreg):
        ma, mb = la == k, lb == k
        c = np.zeros_like(T)
        if ma.any():
            c += counts(sub(A, ma), B, nth)
        if mb.any():
            c += counts(A, sub(B, mb), nth)
        if ma.any() and mb.any():
            c -= counts(sub(A, ma), sub(B, mb), nth)
        out[k] = T - c
    return T, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups"); ap.add_argument("out")
    ap.add_argument("--zmin", type=float, default=0.02); ap.add_argument("--zmax", type=float, default=0.4)
    ap.add_argument("--nthreads", type=int, default=8); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fgal", type=float, default=5.0); ap.add_argument("--nrg", type=int, default=400000)
    ap.add_argument("--nra", type=int, default=6); ap.add_argument("--ndec", type=int, default=2)
    ap.add_argument("--split", default="delta_ex_5")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    nreg = len(FIELDS) * a.nra * a.ndec
    G = pq.read_table(a.groups, columns=["n_mem", "ra", "dec", "z", "selected", "delta_ex_5", "delta_5"]).to_pandas()
    M = pq.read_table(a.groups[:-len("_groups.parquet")] + "_members.parquet", columns=["ra", "dec", "z_used"]).to_pandas()
    M = M[(M.z_used > a.zmin) & (M.z_used < a.zmax)]
    G = G[(G.z > a.zmin) & (G.z < a.zmax) & (G.n_mem >= 2)].reset_index(drop=True)
    gal = (M.ra.values, M.dec.values, chi(M.z_used.values)); lg = region(M.ra.values, M.dec.values, a.nra, a.ndec)
    ok = lg >= 0
    gal, lg = sub(gal, ok), lg[ok]
    nrg = int(a.fgal * len(lg))
    rra, rdec = randoms(nrg, rng)
    rgal = (rra, rdec, chi(rng.choice(M.z_used.values, nrg))); lrg = region(rra, rdec, a.nra, a.ndec)
    ng_k = np.bincount(lg, minlength=nreg); nr_k = np.bincount(lrg, minlength=nreg)
    out = {"rp_edges": RP, "nreg": nreg, "nra": a.nra, "ndec": a.ndec}
    for p, pm in (("all", np.ones(len(G), bool)), ("sel", G.selected.values.astype(bool))):
        P = G[pm]
        P = P[region(P.ra.values, P.dec.values, a.nra, a.ndec) >= 0]
        lab = tertiles(P.z.values, P[a.split].values.astype(float))
        nr = max(a.nrg, 30 * len(P))
        qra, qdec = randoms(nr, rng)
        rgrp = (qra, qdec, chi(rng.choice(P.z.values, nr))); lq = region(qra, qdec, a.nra, a.ndec)
        nq_k = np.bincount(lq, minlength=nreg)
        DgRG, DgRGk = jk_counts(gal, lg, rgrp, lq, nreg, a.nthreads)
        RgRG, RgRGk = jk_counts(rgal, lrg, rgrp, lq, nreg, a.nthreads)
        subs = {p: np.ones(len(P), bool)}
        subs.update({f"{p}_t{k + 1}": lab == k for k in range(3)})
        for s, sm in subs.items():
            S = P[sm]
            d = (S.ra.values, S.dec.values, chi(S.z.values)); ld = region(S.ra.values, S.dec.values, a.nra, a.ndec)
            nd_k = np.bincount(ld, minlength=nreg)
            DgDG, DgDGk = jk_counts(gal, lg, d, ld, nreg, a.nthreads)
            RgDG, RgDGk = jk_counts(rgal, lrg, d, ld, nreg, a.nthreads)

            def wp(dd, dr, rd, rr, n1, n2, n3, n4):
                with np.errstate(divide="ignore", invalid="ignore"):
                    r_ = rr / (n3 * n4)
                    xi = (dd / (n1 * n2) - dr / (n1 * n4) - rd / (n3 * n2) + r_) / r_
                return 2 * np.nansum(xi, -1)

            ng, nd, nrr = len(lg), len(S), nrg
            out[f"wp_{s}"] = wp(DgDG, DgRG, RgDG, RgRG, ng, nd, nrr, nr)
            out[f"wp_jk_{s}"] = np.array([wp(DgDGk[k], DgRGk[k], RgDGk[k], RgRGk[k], ng - ng_k[k], nd - nd_k[k],
                                             nrr - nr_k[k], nr - nq_k[k]) for k in range(nreg)])
            out[f"n_{s}"] = nd
        print(f"{p}: {len(P)} groups ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(a.out, **out)
    print(f"-> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
