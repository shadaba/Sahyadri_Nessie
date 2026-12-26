"""Legacy Surveys DR9 photo-z matched to GAMA DR4 spectroscopic redshifts: a photo-z calibration
sample for the pipeline's empirical photo-z model.

    python ls_photoz_calib.py SWEEP_DIR PZ_DIR GAMA_DIR OUT.parquet [--rmax 20.0] [--zmax 0.4] [--sep 1.0]

SWEEP_DIR holds DR9 south sweep files (sweep-*.fits), PZ_DIR their photo-z companions (sweep-*-pz.fits,
same row order), e.g. .../dr9/south/sweep/9.0 and .../9.1-photo-z (portal.nersc.gov/cfs/cosmo/data/
legacysurvey/dr9; Zhou et al. 2021). Only the sweeps overlapping the GAMA galaxies are read.
In 9.1 the photo-z of the training objects come from k-fold cross-validation (KFOLD column). GAMA: TilingCatv46 (SURVEY_CLASS >= 4, NQ >= 3) and DistancesFramesv14 (Z_TONRY).
Positions are matched within --sep arcsec. The LS photo-z training set contains part of GAMA:
TRAINING = 1 rows are in-sample and should be left out of any error estimate.

Output columns: CATAID, RA, DEC, Z (GAMA), Z_PHOT (Z_PHOT_MEDIAN), Z_PHOT_MEAN, Z_PHOT_STD, R_LS
(extinction-corrected r from FLUX_R), TYPE, TRAINING, SEP.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree


def unit(ra, dec):
    a, b = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)]


def read(path, cols):
    with fits.open(path, memmap=True) as f:
        d = f[1].data
        return {c: np.asarray(d[c]) for c in cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("pz_dir")
    ap.add_argument("gama_dir")
    ap.add_argument("out")
    ap.add_argument("--rmax", type=float, default=20.0)
    ap.add_argument("--zmax", type=float, default=0.4)
    ap.add_argument("--sep", type=float, default=1.0)
    a = ap.parse_args()

    t = read(f"{a.gama_dir}/TilingCatv46.fits", ["CATAID", "RA", "DEC", "SURVEY_CLASS", "NQ"])
    d = read(f"{a.gama_dir}/DistancesFramesv14.fits", ["CATAID", "Z_TONRY"])
    g = pd.DataFrame({k: v.astype(v.dtype.newbyteorder("=")) for k, v in t.items()})
    g = g[(g.SURVEY_CLASS >= 4) & (g.NQ >= 3)]
    g = g.merge(pd.DataFrame({"CATAID": d["CATAID"].astype(np.int64), "Z": d["Z_TONRY"].astype(float)}),
                on="CATAID", how="left")
    g = g[(g.Z > 0.002) & (g.Z < a.zmax)].reset_index(drop=True)
    tree = cKDTree(unit(g.RA.values, g.DEC.values))
    lim = 2 * np.sin(np.radians(a.sep / 3600) / 2)

    parts = []
    import re
    for s in sorted(glob.glob(f"{a.sweep_dir}/sweep-*[0-9].fits")):
        pz = f"{a.pz_dir}/{os.path.basename(s)[:-5]}-pz.fits"
        b = re.match(r"sweep-(\d{3})([mp])(\d{3})-(\d{3})([mp])(\d{3})", os.path.basename(s))
        if not os.path.exists(pz) or not b:
            continue
        ra0, ra1 = float(b[1]), float(b[4])
        de0 = float(b[3]) * (-1 if b[2] == "m" else 1)
        de1 = float(b[6]) * (-1 if b[5] == "m" else 1)
        if not ((g.RA >= ra0) & (g.RA < ra1) & (g.DEC >= de0) & (g.DEC < de1)).any():
            continue
        sw = read(s, ["RA", "DEC", "FLUX_R", "MW_TRANSMISSION_R", "TYPE"])
        p = read(pz, ["Z_PHOT_MEDIAN", "Z_PHOT_MEAN", "Z_PHOT_STD", "TRAINING"])
        with np.errstate(divide="ignore", invalid="ignore"):
            r = 22.5 - 2.5 * np.log10(sw["FLUX_R"] / sw["MW_TRANSMISSION_R"])
        k = np.isfinite(r) & (r < a.rmax)
        dist, j = tree.query(unit(sw["RA"][k], sw["DEC"][k]), distance_upper_bound=lim)
        hit = np.isfinite(dist)
        idx = np.flatnonzero(k)[hit]
        gj = j[hit]
        parts.append(pd.DataFrame({
            "CATAID": g.CATAID.values[gj], "RA": sw["RA"][idx], "DEC": sw["DEC"][idx], "Z": g.Z.values[gj],
            "Z_PHOT": p["Z_PHOT_MEDIAN"][idx].astype(float), "Z_PHOT_MEAN": p["Z_PHOT_MEAN"][idx].astype(float),
            "Z_PHOT_STD": p["Z_PHOT_STD"][idx].astype(float), "R_LS": r[idx],
            "TYPE": np.char.strip(sw["TYPE"][idx].astype(str)), "TRAINING": p["TRAINING"][idx].astype(np.int8),
            "SEP": np.degrees(2 * np.arcsin(dist[hit] / 2)) * 3600}))
        print(f"{os.path.basename(s)}: {k.sum()} LS objects r<{a.rmax}, {hit.sum()} matched to GAMA", flush=True)
    m = pd.concat(parts, ignore_index=True)
    m = m.sort_values("SEP").drop_duplicates("CATAID").reset_index(drop=True)   # one LS object per GAMA galaxy
    m = m[m.Z_PHOT > -1]
    m.to_parquet(a.out, index=False)

    dz = (m.Z_PHOT - m.Z) / (1 + m.Z)
    def stats(s):
        x = dz[s]
        nmad = 1.4826 * np.median(np.abs(x - np.median(x)))
        return f"n {s.sum():6d}  bias {np.median(x):+.4f}  NMAD {nmad:.4f}  |dz|>0.05 {np.mean(np.abs(x) > 0.05):.3f}  |dz|>0.1 {np.mean(np.abs(x) > 0.1):.3f}"
    print(f"-> {a.out}: {len(m)} GAMA galaxies with LS photo-z")
    test = m.TRAINING == 0
    for lab, s in [("training (in-sample)", ~test), ("not in training", test),
                   ("not in training, r_LS < 19.5", test & (m.R_LS < 19.5))]:
        print(f"  {lab:30s} {stats(s)}")
    for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]:
        s = test & (m.R_LS < 19.5) & (m.Z >= lo) & (m.Z < hi)
        print(f"  not training, r<19.5, z {lo}-{hi}: {stats(s)}")
    for lo, hi in [(14, 17), (17, 18), (18, 19), (19, 19.5), (19.5, 20)]:
        s = test & (m.R_LS >= lo) & (m.R_LS < hi)
        print(f"  not training, r {lo}-{hi}:      {stats(s)}")
    json.dump({"n": len(m), "n_test_r195": int((test & (m.R_LS < 19.5)).sum())}, open(a.out + ".json", "w"))


if __name__ == "__main__":
    main()
