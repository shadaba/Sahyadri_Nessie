"""Satellite-central separations in true halos versus Nessie's linking lengths.

For every satellite in a halo above a mass cut, computes its projected and line-of-sight comoving
separation from its central, divided by the Nessie linking lengths at the central's redshift
(b0 * n(z)^-1/3 and that times R(z) = r0 (1+z) / E(z)). Prints quantiles per mass bin.

python diag_halo_extent.py REGION.parquet [b0] [r0]
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.integrate import quad

H, OM = 0.6736, 0.3138
path = sys.argv[1]
b0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
r0 = float(sys.argv[3]) if len(sys.argv) > 3 else 18.0

t = pq.read_table(path)
meta = json.loads(t.schema.metadata[b"region"])
d = {c: t[c].to_numpy() for c in ["RA", "DEC", "Z", "Z_COSMO", "CEN", "HALO_MASS", "TRUE_GID"]}

E = lambda z: np.sqrt(OM * (1 + z) ** 3 + 1 - OM)
zg = np.linspace(0, 0.3, 3001)
chi_g = np.array([quad(lambda x: 1 / E(x), 0, z)[0] for z in zg]) * 299792.458 / (100 * H)  # Mpc
chi = lambda z: np.interp(z, zg, chi_g)

# mean density n(z) in Mpc^-3 from the region itself, 40 Mpc shells
D = chi(d["Z"].astype(float))
edges = np.arange(0, D.max() + 40, 40.0)
cnt, _ = np.histogram(D, edges)
vol = meta["frac_area"] * 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
nbar = lambda x: np.interp(x, 0.5 * (edges[1:] + edges[:-1]), cnt / vol)

cen = d["CEN"]
gid = d["TRUE_GID"]
order = np.argsort(gid)
cen_idx = np.full(gid.max() + 1, -1)
cen_idx[gid[cen]] = np.nonzero(cen)[0]
sat = np.nonzero(~cen & (cen_idx[gid] >= 0) & (d["Z_COSMO"] < 0.2))[0]
c = cen_idx[gid[sat]]


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)


u_s, u_c = unit(d["RA"][sat], d["DEC"][sat]), unit(d["RA"][c], d["DEC"][c])
Dc, Ds = D[c], D[sat]
rproj = np.linalg.norm(u_s - u_c, axis=1) * Dc          # Mpc
dlos = np.abs(Ds - Dc)                                   # Mpc, includes RSD
zc = d["Z"][c].astype(float)
ll_pos = b0 * nbar(Dc) ** (-1 / 3)
ll_los = ll_pos * r0 * (1 + zc) / E(zc)
M = d["HALO_MASS"][sat]

print(f"b0={b0} r0={r0}; satellites with a central in the region, z<0.2: {len(sat)}")
print(f"median nbar^-1/3 = {np.median(nbar(Dc) ** (-1/3)):.2f} Mpc; median ll_pos {np.median(ll_pos):.3f}, ll_los {np.median(ll_los):.2f} Mpc")
print("logM bin | Nsat | rproj/ll_pos q50 q90 | dlos/ll_los q50 q90 | frac direct-link to central")
for lo in [12.0, 12.5, 13.0, 13.5, 14.0, 14.5]:
    m = (M >= 10 ** lo) & (M < 10 ** (lo + 0.5))
    if m.sum() < 10:
        continue
    a, b = rproj[m] / ll_pos[m], dlos[m] / ll_los[m]
    print(f"{lo:4.1f}-{lo+0.5:4.1f} | {m.sum():7d} | {np.quantile(a,.5):5.2f} {np.quantile(a,.9):5.2f} | "
          f"{np.quantile(b,.5):5.2f} {np.quantile(b,.9):5.2f} | {np.mean((a<=1)&(b<=1)):.3f}")
