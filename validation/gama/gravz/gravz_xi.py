"""Group-galaxy cross-correlation with SIGNED mu: multipoles xi_l(s), l = 0..4 (dipole and octupole
included), and the mean line-of-sight velocity offset of galaxies around the group centre <dv>(R).

    python gravz_xi.py GROUPS.parquet OUT.npz [--phi PHI.npz] [--zmin 0.02 --zmax 0.4 --fgal 4 --seed 1]

Centres: the brightest group galaxy (BCG, row_bcg) and, as a variant, the iterative centre (row_cen).
Tracers: every galaxy of the members file (flux limited, r < 19.8), the centre galaxy itself excluded.
Convention (as in ~/gravz): d = x_gal - x_centre, mu = d.l/|d| with l the pair mid-point LOS, mu in
[-1, 1]; mu > 0: galaxy behind the centre. dv = c (z_gal - z_cen)/(1 + z_cen).
Gravitational redshift: a centre deeper in the potential is more redshifted, so galaxies appear in
front of it: dv < 0 and xi_1 < 0.

Redshift variants (mocks only, need --phi; GAMA data carry whatever nature put in):
  rsd      z_used (cosmological + peculiar velocity) -- what the group finder used
  gr       + (1+z) (-phi_nearest)/c^2                  gravitational redshift (fiducial potential)
  grtd     gr + (1+z) td/c                             + transverse Doppler of satellites vs host centre
  grloc    + (1+z) (-phi_local)/c^2                    smooth host-only potential profile
  grpart   + (1+z) (-phi_part)/c^2                     0.05 Mpc/h particle-aperture potential
The pair list is built once (rsd positions, s < SMAX + 1 Mpc/h; projected R < RMAX with |dv| < VMAX + 500)
and every variant re-evaluates s, mu, dv on the same pairs, so variant - rsd differences carry almost no
noise. Randoms (galaxies: uniform on the footprint, z drawn from the galaxy z) are shared by the variants.

Estimator: Davis-Peebles cross  xi(s, mu) = [DD/(Nc Ng)] / [DR/(Nc Nr)] - 1 (the randoms follow the galaxy
n(z), so the n(z) gradient across a pair cancels to first order);
xi_l = (2l+1)/2 sum_mu xi(s, mu) Pbar_l(mu-bin) dmu with Pbar_l the bin-averaged Legendre polynomial.
Velocity offset: <dv>(R) = sum xi(R, dv) dv / sum xi(R, dv) over 100 km/s bins with |dv| < VMAX, xi = DD/DR - 1
(the plain mean of background-subtracted pairs is biased by tens of km/s: the excess pairs ~ xi n(chi) see
the falling n(z) of the flux-limited sample, so more of them lie in front of the centre; dividing by DR
bin by bin removes this, as the Davis-Peebles ratio does for xi(s, mu)).
Samples (centres at zmin < z < zmax): all (n >= 2), n5 (n >= 5), sel (selected), and logM_ml bins
m12 [12, 13), m13 [13, 13.5), m135 [13.5, 14), m14 [14, inf) for n >= 2.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from numpy.polynomial import legendre as L
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wp_groups import chi, randoms  # noqa: E402

C = 299792.458
S_EDGES = np.logspace(-1, np.log10(20), 16)        # 0.1 - 20 Mpc/h, 15 bins
MU_EDGES = np.linspace(-1, 1, 41)
R_EDGES = np.array([0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])   # projected, Mpc/h
VMAX = 3000.0
DV_EDGES = np.linspace(-VMAX, VMAX, 61)                                      # 100 km/s bins
ELL = (0, 1, 2, 3, 4)
SAMPLES = ("all", "n5", "sel", "m12", "m13", "m135", "m14")


def xyz(ra, dec, d):
    a, b = np.radians(ra), np.radians(dec)
    return np.stack([d * np.cos(b) * np.cos(a), d * np.cos(b) * np.sin(a), d * np.sin(b)], -1)


def pbar(ell, e):
    """bin-averaged Legendre polynomial over the mu bins e"""
    c = np.zeros(ell + 1); c[ell] = 1
    I = L.legint(c)
    return (L.legval(e[1:], I) - L.legval(e[:-1], I)) / np.diff(e)


def pairs3d(xc, xg, rmax, chunk=4000):
    """all (centre i, galaxy j) with |xg - xc| < rmax"""
    tg = cKDTree(xg)
    I, J = [], []
    for k in range(0, len(xc), chunk):
        tc = cKDTree(xc[k:k + chunk])
        m = tc.sparse_distance_matrix(tg, rmax, output_type="ndarray")
        I.append(m["i"].astype(np.int64) + k); J.append(m["j"].astype(np.int64))
    return np.concatenate(I), np.concatenate(J)


def pairs_cyl(uc, dc, zc, ug, zt, rmax, vcut, chunk=500):
    """(i, j, R) with projected separation R = dc_i * angle < rmax and |c (zt - zc)/(1 + zc)| < vcut.
    Centres are processed in chunks sorted by distance, each with the chord of its nearest centre."""
    tg = cKDTree(ug)
    order = np.argsort(dc)
    I, J, RR = [], [], []
    for k in range(0, len(order), chunk):
        idx = order[k:k + chunk]
        th = 2 * np.sin(0.5 * min(rmax / dc[idx].min(), np.pi / 2))
        m = cKDTree(uc[idx]).sparse_distance_matrix(tg, th, output_type="ndarray")
        i = idx[m["i"]]; j = m["j"].astype(np.int64)
        R = dc[i] * 2 * np.arcsin(np.clip(m["v"] / 2, 0, 1))
        w = (R < rmax) & (np.abs(C * (zt[j] - zc[i]) / (1 + zc[i])) < vcut)
        I.append(i[w]); J.append(j[w]); RR.append(R[w])
    return np.concatenate(I), np.concatenate(J), np.concatenate(RR)


def smu(xc, xg):
    d = xg - xc
    s = np.sqrt((d * d).sum(1))
    l = xg + xc
    l /= np.sqrt((l * l).sum(1))[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (d * l).sum(1) / s
    return s, mu


def hist_smu(s, mu, w=None):
    return np.histogram2d(s, mu, [S_EDGES, MU_EDGES], weights=w)[0]


def vmean(DDv, DRv, nd, nr):
    """<dv>(R) = sum xi(R, dv) dv / sum xi(R, dv), xi = (DD/nd)/(DR/nr) - 1 per 100 km/s bin: the excess
    pairs divided by the background, so the n(z) slope across the window cancels bin by bin."""
    dvc = 0.5 * (DV_EDGES[1:] + DV_EDGES[:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.where(DRv > 0, (DDv / nd) / (DRv / nr) - 1, 0.0)
        return (xi * dvc).sum(1) / xi.sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups"); ap.add_argument("out")
    ap.add_argument("--phi"); ap.add_argument("--zmin", type=float, default=0.02)
    ap.add_argument("--zmax", type=float, default=0.4); ap.add_argument("--fgal", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    G = pq.read_table(a.groups, columns=["n_mem", "z", "logM_ml", "selected", "row_bcg", "row_cen"]).to_pandas()
    M = pq.read_table(a.groups[:-len("_groups.parquet")] + "_members.parquet",
                      columns=["row_idx", "ra", "dec", "z_used"]).to_pandas()
    pos = np.full(int(M.row_idx.max()) + 1, -1, np.int64)
    pos[M.row_idx.values] = np.arange(len(M))
    zg = M.z_used.values.astype(np.float64)
    zv = {"rsd": zg}
    if a.phi:
        P = np.load(a.phi)
        r = M.row_idx.values
        g = lambda k: P[k][r].astype(np.float64)
        zv["gr"] = zg + (1 + zg) * (-g("phi_nearest")) / C ** 2
        zv["grtd"] = zv["gr"] + (1 + zg) * g("td") / C
        zv["grloc"] = zg + (1 + zg) * (-g("phi_local")) / C ** 2
        zv["grpart"] = zg + (1 + zg) * (-g("phi_part")) / C ** 2
    ra, dec = M.ra.values, M.dec.values
    u_g = xyz(ra, dec, 1.0)
    X = {v: xyz(ra, dec, chi(z)) for v, z in zv.items()}
    ng = len(M)
    nr = int(a.fgal * ng)
    rra, rdec = randoms(nr, rng)
    rz = rng.choice(zg, nr)
    Xr = xyz(rra, rdec, chi(rz))
    ur = xyz(rra, rdec, 1.0)
    out = {"s_edges": S_EDGES, "mu_edges": MU_EDGES, "R_edges": R_EDGES, "vmax": VMAX, "ell": np.array(ELL),
           "dv_edges": DV_EDGES, "n_gal": ng, "n_ran": nr, "variants": np.array(list(zv))}
    pb = {l: pbar(l, MU_EDGES) for l in ELL}
    dmu = np.diff(MU_EDGES)
    base = (G.z > a.zmin) & (G.z < a.zmax) & (G.n_mem >= 2)
    for cname, ccol in (("bcg", "row_bcg"), ("cen", "row_cen")):
        ic = pos[G[ccol].values]
        ok = base.values & (ic >= 0)
        ic_all = ic[ok]
        Gk = G[ok].reset_index(drop=True)
        lm = Gk.logM_ml.values
        smask = {"all": np.ones(len(Gk), bool), "n5": Gk.n_mem.values >= 5, "sel": Gk.selected.values.astype(bool),
                 "m12": (lm >= 12) & (lm < 13), "m13": (lm >= 13) & (lm < 13.5), "m135": (lm >= 13.5) & (lm < 14),
                 "m14": lm >= 14}
        xc0 = X["rsd"][ic_all]
        # 3D pairs (with margin for the variant shifts) and random pairs
        I, J = pairs3d(xc0, X["rsd"], S_EDGES[-1] + 1.0)
        keep = J != ic_all[I]
        I, J = I[keep], J[keep]
        Ir, Jr = pairs3d(xc0, Xr, S_EDGES[-1])
        sR, muR = smu(xc0[Ir], Xr[Jr])
        # projected pairs for the velocity statistic
        zc0 = zg[ic_all]
        dc0 = chi(zc0)
        Ic, Jc, Rg = pairs_cyl(u_g[ic_all], dc0, zc0, u_g, zg, R_EDGES[-1], VMAX + 200)
        keep = Jc != ic_all[Ic]
        Ic, Jc, Rg = Ic[keep], Jc[keep], Rg[keep]
        Icr, Jcr, Rr = pairs_cyl(u_g[ic_all], dc0, zc0, ur, rz, R_EDGES[-1], VMAX)
        dvr = C * (rz[Jcr] - zc0[Icr]) / (1 + zc0[Icr])
        print(f"{cname}: {len(Gk)} centres, {len(I)} DD, {len(Ir)} DR, {len(Ic)} cyl DD, {len(Icr)} cyl DR "
              f"({time.time() - t0:.0f}s)", flush=True)
        out[f"n_{cname}"] = np.array([smask[s].sum() for s in SAMPLES])
        for sname in SAMPLES:
            sm = smask[sname]
            nc = int(sm.sum())
            if nc == 0:
                continue
            k = f"{cname}_{sname}"
            mr = sm[Ir]
            DR = hist_smu(sR[mr], muR[mr])
            out[f"DR_{k}"] = DR
            mcr = sm[Icr]
            DRv = np.histogram2d(Rr[mcr], dvr[mcr], [R_EDGES, DV_EDGES])[0]
            out[f"DRv_{k}"] = DRv
            out[f"nc_{k}"] = nc
            out[f"zmed_{k}"] = float(np.median(Gk.z.values[sm]))
            out[f"lmmed_{k}"] = float(np.median(lm[sm]))
            md = sm[I]
            mc = sm[Ic]
            for v, Xv in X.items():
                s, mu = smu(Xv[ic_all][I[md]], Xv[J[md]])
                DD = hist_smu(s, mu)
                with np.errstate(divide="ignore", invalid="ignore"):
                    xi = (DD / (nc * ng)) / (DR / (nc * nr)) - 1
                xi = np.where(DR > 0, xi, 0.0)
                out[f"DD_{k}_{v}"] = DD
                out[f"xil_{k}_{v}"] = np.array([(2 * l + 1) / 2 * (xi * pb[l] * dmu).sum(1) for l in ELL])
                z = zv[v]
                dv = C * (z[Jc[mc]] - z[ic_all][Ic[mc]]) / (1 + z[ic_all][Ic[mc]])
                DDv = np.histogram2d(Rg[mc], dv, [R_EDGES, DV_EDGES])[0]
                out[f"DDv_{k}_{v}"] = DDv
                out[f"vmean_{k}_{v}"] = vmean(DDv, DRv, nc * ng, nc * nr)
        print(f"  {cname} done ({time.time() - t0:.0f}s)", flush=True)
    out["meta"] = json.dumps({"groups": a.groups, "phi": a.phi, "zmin": a.zmin, "zmax": a.zmax, "fgal": a.fgal,
                              "seed": a.seed, "samples": SAMPLES})
    np.savez_compressed(a.out, **out)
    print(f"-> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
