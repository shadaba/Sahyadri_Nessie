"""Check the redshift-space overdensity of a collided mock against the complete-sample truth.

  python env_check.py CONFIG_USED.yaml REGION GROUPS_FINAL.parquet MEMBERS_FINAL.parquet

At the same group centres, delta_R from the tracers 'observed' (own spec-z, weight 1/P_SEL) and
'all' (every target at z_used) is compared to 'parent' (every target at its true redshift-space
z, i.e. no targeting incompleteness). Also: mean 1 + delta at random points in the survey
(normalisation, should be 1) and the median delta_R against the true halo mass.
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

import environment as envm

cfg = yaml.safe_load(open(sys.argv[1]))
region, gfile, mfile = sys.argv[2:5]
e = cfg["environment"]
radii = [float(r) for r in e["radii"]]
gal = pq.read_table(region, columns=["RA", "DEC", "Z", "R_MAG_ABS", "OBS", "P_SEL"]).to_pandas()
mem = pd.read_parquet(mfile, columns=["row_idx", "group_id", "z_used"])
gal["z_used"] = np.nan
gal.loc[mem.row_idx.values, "z_used"] = mem.z_used.values
lab = np.full(len(gal), -1, np.int64)
lab[mem.row_idx.values] = mem.group_id.values
G = pd.read_parquet(gfile)
fp = envm.Footprint(gal.RA.values, gal.DEC.values, e["cell_deg"])
om = cfg["cosmology"]["omega_m"]

rng = np.random.default_rng(3)
nr = 20000
# random points: uniform in RA/sinDec box around the data, volume-weighted in z, inside the mask
ra = rng.uniform(gal.RA.min(), gal.RA.max(), nr)
dec = np.degrees(np.arcsin(rng.uniform(*np.sin(np.radians([gal.DEC.min(), gal.DEC.max()])), nr)))
chi_of, z_of = envm.comoving(om)
cmax = chi_of(0.24)
zr = z_of(cmax * np.cbrt(rng.uniform((chi_of(0.02) / cmax) ** 3, 1, nr)))
ins = fp.inside(ra, dec)
ra, dec, zr = ra[ins], dec[ins], zr[ins]

res = {}
for mode in ("parent", "observed", "all"):
    t = envm.tracers(gal, mode, absmag_max=e.get("absmag_max"))
    D = envm.Density(*t[:4], fp, om, e.get("zmin"), e.get("zmax"), e["smooth_mpc"], e["nmc"], e["fmin"])
    res[mode] = D.delta(G.ra.values, G.dec.values, G.z.values, radii, lab[D.keep], G.group_id.values)
    rnd = D.delta(ra, dec, zr, radii)
    print(f"{mode:9s} tracers {len(D.keep):7d}  random points: " +
          "  ".join(f"<1+d_{R:g}> = {np.nanmean(1 + rnd[f'delta_{R:g}']):.3f}" for R in radii))

sel = G.n_mem >= 5
print("\ngroups with >= 5 members (%d); log10(1 + delta) vs parent: Pearson r, rms, median offset" % sel.sum())
for mode in ("observed", "all"):
    for R in radii:
        for kind in ("delta", "delta_ex"):
            k = f"{kind}_{R:g}"
            a, b = res[mode][k][sel], res["parent"][k][sel]
            ok = np.isfinite(a) & np.isfinite(b) & (a > -1) & (b > -1)
            la, lb = np.log10(1 + a[ok]), np.log10(1 + b[ok])
            print(f"  {mode:9s} {k:12s} r={np.corrcoef(la, lb)[0, 1]:.3f}  rms={np.std(la - lb):.3f} dex  "
                  f"offset={np.median(la - lb):+.3f}  (n={ok.sum()}, parent median 1+d = {np.median(1 + b[ok]):.2f})")

if "true_logM" in G:
    print("\nmedian delta_ex (parent | observed) in bins of true halo mass, groups >= 5 members")
    bins = [12.5, 13, 13.5, 14, 14.5, 15.5]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = sel & (G.true_logM >= lo) & (G.true_logM < hi)
        print(f"  logM {lo}-{hi} (n={m.sum():5d}) " + "  ".join(
            f"R{R:g}: {np.nanmedian(res['parent'][f'delta_ex_{R:g}'][m]):6.2f} | "
            f"{np.nanmedian(res['observed'][f'delta_ex_{R:g}'][m]):6.2f}" for R in radii))
for R in radii:
    print(f"f_in_{R:g}: fraction of groups with f_in < 1: {np.mean(res['parent'][f'f_in_{R:g}'] < 0.999):.3f}, "
          f"delta NaN (f_in < {e['fmin']}): {np.mean(np.isnan(res['parent'][f'delta_{R:g}'])):.3f}")
