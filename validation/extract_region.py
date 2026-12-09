"""Cut a sky region and redshift range out of a Sahyadri BGS cut-sky mock.

Writes a small parquet with the columns Nessie and the validation need, plus
a unique true-group id built from (HALO_ID, REPLICA).

Usage:
  python extract_region.py IN.parquet OUT.parquet --ra 100 140 --dec -15 15 --zmax 0.25
"""
import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLS = ["RA", "DEC", "Z", "Z_COSMO", "R_MAG_ABS", "R_MAG_APP", "CEN",
        "HALO_MASS", "HALO_ID", "REPLICA", "HALO_MVIR", "HALO_RVIR"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("outfile")
    ap.add_argument("--ra", nargs=2, type=float, default=[100.0, 140.0])
    ap.add_argument("--dec", nargs=2, type=float, default=[-15.0, 15.0])
    ap.add_argument("--zmin", type=float, default=0.0)
    ap.add_argument("--zmax", type=float, default=0.25)
    a = ap.parse_args()

    pf = pq.ParquetFile(a.infile)
    parts = []
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=COLS)
        m = pc.and_(
            pc.and_(pc.greater_equal(t["RA"], a.ra[0]), pc.less(t["RA"], a.ra[1])),
            pc.and_(pc.greater_equal(t["DEC"], a.dec[0]), pc.less(t["DEC"], a.dec[1])))
        m = pc.and_(m, pc.and_(pc.greater_equal(t["Z"], a.zmin), pc.less(t["Z"], a.zmax)))
        parts.append(t.filter(m))
    t = pa.concat_tables(parts)

    # unique true-group id: the same box halo appears once per replica
    hid = t["HALO_ID"].to_numpy().astype(np.int64)
    rep = t["REPLICA"].to_numpy().astype(np.int64)
    key = np.stack([hid, rep], axis=1)
    _, true_gid = np.unique(key, axis=0, return_inverse=True)
    true_gid = true_gid.ravel().astype(np.int64)
    t = t.append_column("TRUE_GID", pa.array(true_gid))

    ra0, ra1 = np.radians(a.ra)
    s0, s1 = np.sin(np.radians(a.dec))
    area_sr = (ra1 - ra0) * (s1 - s0)
    meta = {"source": a.infile, "ra": a.ra, "dec": a.dec, "zmin": a.zmin, "zmax": a.zmax,
            "area_sr": area_sr, "area_deg2": area_sr * (180 / np.pi) ** 2,
            "frac_area": area_sr / (4 * np.pi), "n_gal": t.num_rows}
    t = t.replace_schema_metadata({"region": json.dumps(meta)})
    pq.write_table(t, a.outfile)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
