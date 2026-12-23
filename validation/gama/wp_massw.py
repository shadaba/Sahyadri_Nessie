"""Group-galaxy wp of the selected groups in MASS-WEIGHTED environment bins (one GAMA-footprint catalogue).

    python wp_massw.py GROUPS.parquet OUT.npz [--zmin 0.05 --zmax 0.4 --nthreads 8]

The delta_ex_5 tertiles of wp_groups.py (ranked in z slices of 0.02) differ in group mass: for selected
groups the high-density tertile is 0.2 dex heavier in estimated mass and ~0.3 dex in true mass (mass_env.py).
Here each tertile is re-weighted, per cell of (z slice 0.02) x (logM_ml 0.2 dex), to the parent's joint
(z, logM_ml) distribution: w = n_parent(cell) / (3 n_tertile(cell)); cells lacking any tertile get w = 0.
The three weighted tertiles then share the parent's estimated-mass and redshift distributions.

Samples (all selected groups, 0.05 < z < 0.4 by default):
  sel             the parent (as wp_groups.py)
  sel_t1..t3      unweighted tertiles, parent randoms (as wp_groups.py; recomputed for a like-for-like ratio)
  sel_w1..w3      weighted tertiles; their randoms take z from the tertile's groups with probability w, so
                  the randoms follow the weighted n(z)
Estimator: Landy-Szalay cross with group weights in DgDG and RgDG (Corrfunc pair_product, galaxies
weight 1), normalised by the sum of weights. Also stored per sample: n, sumw, n_eff = (sum w)^2 / sum w^2,
weighted histograms of logM_ml and (mocks) true_logM, weighted medians and n(z).
"""
import argparse
import json
import time

import numpy as np
import pyarrow.parquet as pq

from mass_env import E, weights, wmed
from wp_groups import DZ, PIMAX, RP, chi, randoms, tertiles


def counts(a, b, nthreads, wb=None):
    from Corrfunc.mocks import DDrppi_mocks
    kw = {}
    if wb is not None:
        kw = dict(weights1=np.ones(len(a[0])), weights2=np.asarray(wb, float), weight_type="pair_product")
    r = DDrppi_mocks(autocorr=0, cosmology=1, nthreads=nthreads, pimax=PIMAX, binfile=RP,
                     RA1=a[0], DEC1=a[1], CZ1=a[2], RA2=b[0], DEC2=b[1], CZ2=b[2],
                     is_comoving_dist=True, output_rpavg=False, **kw)
    n = r["npairs"].astype(float)
    if wb is not None:
        n = n * r["weightavg"]
    return n.reshape(len(RP) - 1, PIMAX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups"); ap.add_argument("out")
    ap.add_argument("--zmin", type=float, default=0.05); ap.add_argument("--zmax", type=float, default=0.4)
    ap.add_argument("--nthreads", type=int, default=8); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fgal", type=float, default=5.0); ap.add_argument("--nrg", type=int, default=400000)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    names = pq.read_schema(a.groups).names
    cols = ["n_mem", "ra", "dec", "z", "selected", "delta_ex_5", "logM_ml"] + [c for c in ("true_logM",) if c in names]
    G = pq.read_table(a.groups, columns=cols).to_pandas()
    if "true_logM" not in G:
        G["true_logM"] = np.nan
    M = pq.read_table(a.groups[:-len("_groups.parquet")] + "_members.parquet", columns=["ra", "dec", "z_used"]).to_pandas()
    M = M[(M.z_used > a.zmin) & (M.z_used < a.zmax)]
    P = G[(G.z > a.zmin) & (G.z < a.zmax) & (G.n_mem >= 2) & G.selected.astype(bool)].reset_index(drop=True)
    gal = (M.ra.values, M.dec.values, chi(M.z_used.values))
    ng = len(M)
    nrgal = int(a.fgal * ng)
    rra, rdec = randoms(nrgal, rng)
    rgal = (rra, rdec, chi(rng.choice(M.z_used.values, nrgal)))
    z, m, tr = P.z.values, P.logM_ml.values, P.true_logM.values.astype(float)
    lab = tertiles(z, P.delta_ex_5.values.astype(float))
    wt = weights(z, m, lab)
    out = {"rp_edges": RP, "pimax": PIMAX, "n_gal": ng, "n_rgal": nrgal, "mass_edges": E}

    def rand_for(zsrc, p=None):
        nr = max(a.nrg, 30 * len(zsrc))
        qra, qdec = randoms(nr, rng)
        return nr, (qra, qdec, chi(rng.choice(zsrc, nr, p=p)))

    def one(s, sm, w, nr, DgRG, RgRG):
        d = (P.ra.values[sm], P.dec.values[sm], chi(z[sm]))
        ww = w[sm]
        W = ww.sum()
        unit = np.allclose(ww, 1)
        DgDG = counts(gal, d, a.nthreads, None if unit else ww)
        RgDG = counts(rgal, d, a.nthreads, None if unit else ww)
        rr = RgRG / (nrgal * nr)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (DgDG / (ng * W) - DgRG / (ng * nr) - RgDG / (nrgal * W) + rr) / rr
        out[f"wp_{s}"] = 2 * np.nansum(xi, 1)
        out[f"n_{s}"] = int(sm.sum()); out[f"sumw_{s}"] = float(W); out[f"neff_{s}"] = float(W ** 2 / (ww ** 2).sum())
        out[f"hml_{s}"] = np.histogram(np.clip(m[sm], E[0], E[-1] - 1e-6), E, weights=ww)[0]
        t = np.isfinite(tr[sm])
        out[f"htr_{s}"] = np.histogram(np.clip(tr[sm][t], E[0], E[-1] - 1e-6), E, weights=ww[t])[0]
        out[f"med_ml_{s}"] = wmed(m[sm], ww); out[f"med_tr_{s}"] = wmed(tr[sm], ww)
        out[f"nz_{s}"] = np.histogram(z[sm], np.arange(0, 0.401, 0.02), weights=ww)[0]
        print(f"  {s}: n={sm.sum()} sumw={W:.1f} neff={out[f'neff_{s}']:.0f} med logM_ml={out[f'med_ml_{s}']:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    one_w = np.ones(len(P))
    nr, rg = rand_for(z)
    DgRG, RgRG = counts(gal, rg, a.nthreads), counts(rgal, rg, a.nthreads)
    one("sel", np.ones(len(P), bool), one_w, nr, DgRG, RgRG)
    for k in range(3):
        one(f"sel_t{k + 1}", lab == k, one_w, nr, DgRG, RgRG)
    for k in range(3):
        sm = (lab == k) & (wt > 0)
        nrk, rgk = rand_for(z[sm], wt[sm] / wt[sm].sum())
        one(f"sel_w{k + 1}", sm, wt, nrk, counts(gal, rgk, a.nthreads), counts(rgal, rgk, a.nthreads))
    out["frac_w0"] = float(np.mean(wt == 0))
    out["meta"] = json.dumps({"groups": a.groups, "zmin": a.zmin, "zmax": a.zmax, "split": "delta_ex_5", "dz_slice": DZ,
                              "cell_logm": 0.2, "weights": "parent/(3 tertile) per (z slice, logM_ml cell)",
                              "fgal": a.fgal, "seed": a.seed})
    np.savez_compressed(a.out, **out)
    print(f"-> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
