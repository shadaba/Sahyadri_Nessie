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

Usage:
  python make_collisions.py REGION.parquet OUT.parquet [--theta 55] [--passes 1] [--alpha 1]
                            [--pmin 0.05] [--seed 1]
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

    for name, col in (("NFIB", nf.astype("int32")), ("P_SEL", p.astype("float32")),
                      ("OBS", obs.astype("int8")), ("Z_NN", znn.astype("float32")),
                      ("SEP_NN", sep.astype("float32")), ("NN_IDX", io[jj].astype("int64"))):
        if name in t.column_names:
            t = t.drop([name])
        t = t.append_column(name, pa.array(col))
    md = dict(t.schema.metadata or {})
    md[b"collisions"] = json.dumps(dict(theta_arcsec=a.theta, passes=a.passes, alpha=a.alpha,
                                        pmin=a.pmin, seed=a.seed)).encode()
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


if __name__ == "__main__":
    main()
