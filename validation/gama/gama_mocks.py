"""GAMA-like mocks from a full-sky region file (extract_region.py, z < 0.4):

    python gama_mocks.py REGION.parquet OUT_DIR NAME NCOPY [--train] [--rmax 19.8] [--seed S]

Writes into OUT_DIR:
  NAME_nz.csv                 full-sky n(z) at r < rmax (format of make_nz.py)
  NAME_train.parquet          (--train) RA 100-140, Dec +-15 at r < rmax: training patch (1186 deg^2)
  NAME_g{k:02d}.parquet       NCOPY copies of the GAMA II equatorial footprint (G09, G12, G15; 179.9
                              deg^2) at r < rmax. Each copy is the mock sky rotated by a random rotation,
                              so the geometry is exact; the pre-images of the copies do not overlap
                              (checked on a 0.5 deg grid) and avoid the training patch.
The rows keep every column of the region (truth included); RA/DEC are the rotated coordinates and
the rotation matrix is in the parquet metadata (key b"gama_mock").
"""
import argparse
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FIELDS = [((129.0, 141.0), (-2.0, 3.0)), ((174.0, 186.0), (-3.0, 2.0)), ((211.5, 223.5), (-2.0, 3.0))]
TRAIN = ((100.0, 140.0), (-15.0, 15.0))


def xyz(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)


def radec(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360, np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))


def inside(ra, dec, boxes):
    m = np.zeros(len(ra), bool)
    for (r0, r1), (d0, d1) in boxes:
        m |= (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
    return m


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def footprint_points(step=0.25):
    p = []
    for (r0, r1), (d0, d1) in FIELDS:
        rr, dd = np.meshgrid(np.arange(r0, r1, step) + step / 2, np.arange(d0, d1, step) + step / 2)
        p.append(xyz(rr.ravel(), dd.ravel()))
    return np.concatenate(p)


def cells(v, res=0.5):
    ra, dec = radec(v)
    return set(zip((ra / res).astype(int), ((np.sin(np.radians(dec)) + 1) / (res * np.pi / 180)).astype(int)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region"); ap.add_argument("out"); ap.add_argument("name"); ap.add_argument("ncopy", type=int)
    ap.add_argument("--train", action="store_true"); ap.add_argument("--rmax", type=float, default=19.8)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = pq.read_table(a.region)
    t = t.filter(pc.less(t["R_MAG_APP"], a.rmax))
    md = dict(t.schema.metadata or {})
    print(f"{a.name}: {t.num_rows} galaxies at r < {a.rmax}", flush=True)
    z = t["Z"].to_numpy().astype(float)
    edges = np.arange(0, 0.601, 0.001)
    n = np.histogram(z, edges)[0]
    np.savetxt(f"{a.out}/{a.name}_nz.csv", np.column_stack([edges[:-1], edges[1:], n, np.ones(len(n))]),
               delimiter=",", header="z_lo,z_hi,n_gal,frac_area", comments="", fmt="%.6g")
    ra, dec = t["RA"].to_numpy().astype(float), t["DEC"].to_numpy().astype(float)

    def write(mask, path, extra):
        s = t.filter(pa.array(mask))
        m = dict(md)
        m[b"gama_mock"] = json.dumps(extra).encode()
        pq.write_table(s.replace_schema_metadata(m), path)
        return s.num_rows

    if a.train:
        m = inside(ra, dec, [TRAIN])
        k = write(m, f"{a.out}/{a.name}_train.parquet", {"kind": "train", "box": TRAIN, "rmax": a.rmax})
        print(f"  train patch: {k} galaxies", flush=True)

    v = xyz(ra, dec)
    P = footprint_points()
    used = cells(xyz(*np.meshgrid(np.arange(100, 140, 0.25), np.arange(-15, 15, 0.25)))
                 .reshape(-1, 3)) if a.train else set()
    rng = np.random.default_rng(a.seed)
    got, tries = 0, 0
    while got < a.ncopy and tries < 5000:
        tries += 1
        R = random_rotation(rng)                  # new = R @ old; footprint pre-image = R.T @ footprint
        pre = cells(P @ R)                       # rows: (R.T @ p)^T = p^T R
        if pre & used:
            continue
        used |= pre
        w = v @ R.T                               # rotated positions
        r2, d2 = radec(w)
        m = inside(r2, d2, FIELDS)
        s = t.filter(pa.array(m))
        s = s.set_column(s.schema.get_field_index("RA"), "RA", pa.array(r2[m]))
        s = s.set_column(s.schema.get_field_index("DEC"), "DEC", pa.array(d2[m]))
        mm = dict(md)
        mm[b"gama_mock"] = json.dumps({"kind": "gama", "copy": got, "rotation": R.tolist(), "rmax": a.rmax,
                                       "seed": a.seed}).encode()
        pq.write_table(s.replace_schema_metadata(mm), f"{a.out}/{a.name}_g{got:02d}.parquet")
        print(f"  copy {got:02d}: {s.num_rows} galaxies", flush=True)
        got += 1
    print(f"{a.name}: {got} copies ({tries} rotations tried)")


if __name__ == "__main__":
    main()
