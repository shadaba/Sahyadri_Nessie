"""Build the GAMA II equatorial input for the group finder, in the conventions of the Sahyadri /
AbacusSummit mocks.

    python gama_prepare.py GAMA_DIR OUT_DIR [ZMAX]

Sample: TilingCatv46 main survey (SURVEY_CLASS >= 4, r_petro < 19.8) in G09/G12/G15 with a good
redshift (NQ >= 3), flow-corrected Z_TONRY (DistancesFramesv14), 0.002 < z < ZMAX (0.4).
Magnitudes as the mocks (checked on the mock: r_app - M - DM(z_obs) = k^0.1(z) - 0.67 (z - 0.1)):
    M_r - 5 log h = r_petro - DM(z) - KCORR_R(z; band-shifted to z = 0.1) + 0.67 (z - 0.1)
with DM from the luminosity distance in Mpc/h (h = 0.6736, Om = 0.3138). Galaxies without a
k-correction get the median KCORR_R at their redshift and g - r colour.

Writes OUT_DIR/gama_main.parquet (RA, DEC, Z, R_MAG_ABS, R_MAG_APP, CATAID, G_R, REGION),
OUT_DIR/gama_nz.csv (n(z) of the randoms scaled to the galaxies, format of make_nz.py) and
OUT_DIR/gama_randoms.parquet (RA, DEC of 4M randoms: footprint for the environment).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.table import Table

G, O = sys.argv[1], sys.argv[2]
ZMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4
os.makedirs(O, exist_ok=True)
H, OM, Q, ZQ = 0.6736, 0.3138, 0.67, 0.1
FIELDS = {"G09": ((129.0, 141.0), (-2.0, 3.0)), "G12": ((174.0, 186.0), (-3.0, 2.0)),
          "G15": ((211.5, 223.5), (-2.0, 3.0))}
AREA = sum(np.radians(r[1] - r[0]) * (np.sin(np.radians(d[1])) - np.sin(np.radians(d[0])))
           for r, d in FIELDS.values()) * (180 / np.pi) ** 2


def dm(z):
    zz = np.linspace(0, 1, 10001)
    e = 1 / np.sqrt(OM * (1 + zz) ** 3 + 1 - OM)
    chi = np.concatenate([[0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(zz))]) * 2997.92458
    return 5 * np.log10(np.interp(z, zz, chi) * (1 + z)) + 25


def tab(f, cols):
    t = Table.read(f"{G}/{f}")
    return t[cols].to_pandas()


t = tab("TilingCatv46.fits", ["CATAID", "RA", "DEC", "R_PETRO", "G_MODEL", "R_MODEL", "SURVEY_CLASS", "NQ"])
d = tab("DistancesFramesv14.fits", ["CATAID", "Z_TONRY"])
k = tab("Eqkcorr_auto_z01v05.fits", ["CATAID", "KCORR_R"])
n0 = int((t.SURVEY_CLASS >= 4).sum())
t = t[(t.SURVEY_CLASS >= 4) & (t.NQ >= 3)].merge(d, on="CATAID", how="left").merge(k, on="CATAID", how="left")
t["REGION"] = ""
for n, ((r0, r1), (d0, d1)) in FIELDS.items():
    t.loc[(t.RA >= r0) & (t.RA < r1) & (t.DEC >= d0) & (t.DEC < d1), "REGION"] = n
t = t[(t.REGION != "") & (t.Z_TONRY > 0.002) & (t.Z_TONRY < ZMAX)].copy()
t["G_R"] = t.G_MODEL - t.R_MODEL
# k-correction fill: median in (z, colour) cells
nok = ~np.isfinite(t.KCORR_R)
if nok.any():
    zb = np.digitize(t.Z_TONRY, np.arange(0, ZMAX + 0.02, 0.02))
    cb = np.digitize(t.G_R, np.arange(0, 1.6, 0.1))
    med = t[~nok].groupby([zb[~nok], cb[~nok]]).KCORR_R.median()
    fill = [med.get((a, b), np.nan) for a, b in zip(zb[nok], cb[nok])]
    zmed = t[~nok].groupby(zb[~nok]).KCORR_R.median()
    fill = [f if np.isfinite(f) else zmed.get(a, 0.0) for f, a in zip(fill, zb[nok])]
    t.loc[nok, "KCORR_R"] = fill
z = t.Z_TONRY.values
t["R_MAG_ABS"] = t.R_PETRO - dm(z) - t.KCORR_R + Q * (z - ZQ)
out = pd.DataFrame({"RA": t.RA.values, "DEC": t.DEC.values, "Z": z.astype("float32"),
                    "R_MAG_ABS": t.R_MAG_ABS.values.astype("float32"),
                    "R_MAG_APP": t.R_PETRO.values.astype("float32"),
                    "CATAID": t.CATAID.values.astype("int64"), "G_R": t.G_R.values.astype("float32"),
                    "REGION": t.REGION.values})
meta = {"source": "GAMA DR4 TilingCatv46 + DistancesFramesv14 (Z_TONRY) + Eqkcorr_auto_z01v05",
        "selection": "SURVEY_CLASS >= 4 (r_petro < 19.8), NQ >= 3, G09/G12/G15, 0.002 < z < %g" % ZMAX,
        "n_main_targets": n0, "n_gal": len(out), "frac_kcorr_filled": float(nok.mean()),
        "area_deg2": AREA, "absmag": "M_r - 5 log h, k^0.1 (KCORR_R) + Q = 0.67 at z = 0.1, h = 0.6736, Om = 0.3138"}
tb = pa.Table.from_pandas(out, preserve_index=False)
tb = tb.replace_schema_metadata({b"gama": json.dumps(meta).encode()})
pq.write_table(tb, f"{O}/gama_main.parquet")
print(json.dumps(meta, indent=1))
for n in FIELDS:
    s = out.REGION == n
    print(f"  {n}: {s.sum()} galaxies, median z {np.median(out.Z[s]):.3f}")

# randoms: footprint and n(z) (Farrow et al. 2015 randoms carry the r < 19.8 selection)
h = fits.open(f"{G}/Randomsv02.fits", memmap=True)
R = h[1].data
rz = np.asarray(R["Z"], float)
ra, dec = np.asarray(R["RA"], float), np.asarray(R["DEC"], float)
inr = np.zeros(len(ra), bool)
for (r0, r1), (d0, d1) in FIELDS.values():
    inr |= (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
print(f"randoms: {len(ra)} total, {inr.mean():.4f} inside the three fields")
sel = inr & (rz > 0.002) & (rz < ZMAX)
edges = np.arange(0, 0.601, 0.001)
nr = np.histogram(rz[sel], edges)[0].astype(float)
nr *= len(out) / nr.sum()
np.savetxt(f"{O}/gama_nz.csv", np.column_stack([edges[:-1], edges[1:], nr, np.full(len(nr), AREA / 41252.96)]),
           delimiter=",", header="z_lo,z_hi,n_gal,frac_area", comments="", fmt="%.6g")
rng = np.random.default_rng(1)
idx = np.flatnonzero(inr)
idx = np.sort(rng.choice(idx, min(4_000_000, len(idx)), replace=False))
pq.write_table(pa.table({"RA": ra[idx], "DEC": dec[idx]}), f"{O}/gama_randoms.parquet")
# angular check: fraction of the 3-field rectangles covered by randoms (masks)
cell = 0.25
cov = []
for (r0, r1), (d0, d1) in FIELDS.values():
    s = idx[(ra[idx] >= r0) & (ra[idx] < r1) & (dec[idx] >= d0) & (dec[idx] < d1)]
    hh = np.histogram2d(ra[s], dec[s], [np.arange(r0, r1 + 1e-6, cell), np.arange(d0, d1 + 1e-6, cell)])[0]
    cov.append(float((hh > 0).mean()))
print(f"area {AREA:.2f} deg2 (rectangles); cells with randoms per field: {np.round(cov, 3)}")
print(f"n(z) from randoms -> {O}/gama_nz.csv; footprint randoms -> {O}/gama_randoms.parquet")
