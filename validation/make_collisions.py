"""Simple fibre-collision incompleteness for a cut-sky region (stand-in for full target assignment).

Every galaxy (the parent = target sample) counts its target neighbours within the fibre scale
theta_f (arcsec):  n_f = number of other targets within theta_f. Its selection probability is a
known function of that count; the default "passes" model is

    p = min(1, K / (1 + n_f)) ** alpha,   floored at pmin,

i.e. with K passes a clump of (1 + n_f) mutually colliding targets gets about K of them observed
(alpha = 1). ONE realisation is drawn (independent Bernoulli with the given seed): OBS = 1 means
the galaxy got a fibre and has its redshift. The probability P_SEL is kept as an input, as from the
targeting team (for real data: from many realisations of the assignment).

Added columns:
  NFIB   n_f, target neighbours within theta_f
  P_SEL  selection probability
  OBS    1 if observed in this realisation (has a redshift), else 0
  Z_NN   for every galaxy, the redshift of the nearest OBSERVED galaxy on the sky other than
         itself (the classic fibre-collision fix of e.g. Yang et al. 2007); for observed galaxies
         it is only informative
  SEP_NN angular separation to that neighbour (arcsec)
  NN_IDX 0-based row of that neighbour in this file

Photometric redshifts (for the targets without a spectrum, e.g. Legacy Surveys photo-z for the
DESI BGS): every target gets
  Z_PHOT   Z + sigma_pz (1 + Z) N(0, 1); a fraction f_cat are catastrophic failures, drawn
           uniformly in [0, zcat_max]
  Z_PZNN   photo-z-guided borrowing: the redshift of the nearest observed target within
           pz_theta whose spectroscopic redshift agrees with Z_PHOT to nsig sigma_pz (1 + Z_PHOT),
           among the k nearest; if there is none, Z_PHOT itself
  PZ_MATCH 1 if Z_PZNN was borrowed from a neighbour, 0 if it is the photo-z
  PZNN_IDX 0-based row of that neighbour, -1 if none

Usage:
  python make_collisions.py REGION.parquet OUT.parquet [--theta 55] [--passes 1] [--alpha 1]
                            [--pmin 0.05] [--seed 1] [--pz-sigma 0.013] [--pz-cat 0.02]
                            [--pz-nsig 2] [--pz-theta 180] [--pz-k 32]
"""
import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def chord(theta_arcsec):
    return 2 * np.sin(np.radians(theta_arcsec / 3600.0) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("out")
    ap.add_argument("--theta", type=float, default=55.0, help="fibre scale, arcsec")
    ap.add_argument("--passes", type=float, default=1.0, help="K, effective number of passes")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--pmin", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pz-sigma", type=float, default=0.013, help="photo-z scatter / (1+z)")
    ap.add_argument("--pz-cat", type=float, default=0.02, help="catastrophic photo-z fraction")
    ap.add_argument("--pz-catmax", type=float, default=0.5)
    ap.add_argument("--pz-nsig", type=float, default=2.0)
    ap.add_argument("--pz-theta", type=float, default=180.0, help="arcsec")
    ap.add_argument("--pz-k", type=int, default=32)
    a = ap.parse_args()

    t = pq.read_table(a.region)
    ra, dec, z = (t[c].to_numpy().astype(float) for c in ("RA", "DEC", "Z"))
    xyz = unit(ra, dec)
    tree = cKDTree(xyz)
    nf = tree.query_ball_point(xyz, chord(a.theta), return_length=True, workers=-1) - 1
    p = np.clip(np.minimum(1.0, a.passes / (1.0 + nf)) ** a.alpha, a.pmin, 1.0)
    rng = np.random.default_rng(a.seed)
    obs = rng.random(len(p)) < p

    # nearest observed neighbour (excluding the galaxy itself)
    io = np.flatnonzero(obs)
    d, j = cKDTree(xyz[io]).query(xyz, k=2, workers=-1)
    self_hit = io[j[:, 0]] == np.arange(len(p))
    jj = np.where(self_hit, j[:, 1], j[:, 0])
    dd = np.where(self_hit, d[:, 1], d[:, 0])
    znn = z[io[jj]]
    sep = np.degrees(2 * np.arcsin(dd / 2)) * 3600

    # photometric redshifts (own random stream, so OBS is the same for every photo-z setting)
    rz = np.random.default_rng(a.seed + 1000)
    zp = z + a.pz_sigma * (1 + z) * rz.standard_normal(len(z))
    cat = rz.random(len(z)) < a.pz_cat
    zp[cat] = rz.uniform(0, a.pz_catmax, cat.sum())
    zp = np.clip(zp, 1e-3, None)
    # guided borrowing: nearest observed neighbour consistent with the photo-z
    pz_idx = np.full(len(z), -1, np.int64)
    tob = cKDTree(xyz[io])
    for s0 in range(0, len(z), 200000):
        sl = slice(s0, min(s0 + 200000, len(z)))
        d, j = tob.query(xyz[sl], k=a.pz_k, distance_upper_bound=chord(a.pz_theta), workers=-1)
        ok = j < len(io)
        cand = np.where(ok, io[np.minimum(j, len(io) - 1)], -1)
        ok &= cand != np.arange(sl.start, sl.stop)[:, None]
        tol = a.pz_nsig * a.pz_sigma * (1 + zp[sl])
        ok &= np.abs(z[np.maximum(cand, 0)] - zp[sl, None]) < tol[:, None]
        first = np.argmax(ok, axis=1)
        has = ok[np.arange(len(first)), first]
        pz_idx[sl] = np.where(has, cand[np.arange(len(first)), first], -1)
    match = pz_idx >= 0
    zpnn = np.where(match, z[np.maximum(pz_idx, 0)], zp)

    for name, col in (("Z_PHOT", zp.astype("float32")), ("Z_PZNN", zpnn.astype("float32")),
                      ("PZ_MATCH", match.astype("int8")), ("PZNN_IDX", pz_idx),
                      ("NFIB", nf.astype("int32")), ("P_SEL", p.astype("float32")),
                      ("OBS", obs.astype("int8")), ("Z_NN", znn.astype("float32")),
                      ("SEP_NN", sep.astype("float32")), ("NN_IDX", io[jj].astype("int64"))):
        if name in t.column_names:
            t = t.drop([name])
        t = t.append_column(name, pa.array(col))
    md = dict(t.schema.metadata or {})
    md[b"collisions"] = json.dumps(dict(theta_arcsec=a.theta, passes=a.passes, alpha=a.alpha,
                                        pmin=a.pmin, seed=a.seed, pz_sigma=a.pz_sigma,
                                        pz_cat=a.pz_cat, pz_catmax=a.pz_catmax, pz_nsig=a.pz_nsig,
                                        pz_theta=a.pz_theta, pz_k=a.pz_k)).encode()
    pq.write_table(t.replace_schema_metadata(md), a.out)

    cen = t["CEN"].to_numpy().astype(bool) if "CEN" in t.column_names else np.ones(len(p), bool)
    print(f"{len(p)} targets, theta_f = {a.theta}\" K = {a.passes} alpha = {a.alpha}")
    print(f"  <n_f> = {nf.mean():.3f}, P(n_f = 0) = {(nf == 0).mean():.3f}")
    print(f"  mean P_SEL = {p.mean():.3f}; observed fraction = {obs.mean():.3f} "
          f"(centrals {obs[cen].mean():.3f}, satellites {obs[~cen].mean():.3f})")
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 1000)):
        m = (nf >= lo) & (nf < hi)
        print(f"  n_f in [{lo},{hi}): frac {m.mean():.3f}, observed {obs[m].mean():.3f}")
    miss = ~obs
    dz = (znn[miss] - z[miss]) * 3e5 / (1 + z[miss])
    print(f"  unobserved: median sep to nearest observed {np.median(sep[miss]):.1f}\", "
          f"|dv| < 500 km/s for {(np.abs(dz) < 500).mean():.3f} of them")
    dzp = (zpnn[miss] - z[miss]) * 3e5 / (1 + z[miss])
    mm = match[miss]
    print(f"  photo-z sigma {a.pz_sigma}(1+z), f_cat {a.pz_cat}: guided borrowing for "
          f"{mm.mean():.3f} of the unobserved; |dv| < 500 km/s for {(np.abs(dzp[mm]) < 500).mean():.3f}"
          f" of those (all unobserved: {(np.abs(dzp) < 500).mean():.3f})")


if __name__ == "__main__":
    main()
