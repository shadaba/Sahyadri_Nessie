"""Export the DESI DR1 fibre assignment of one group-finder mock to a small parquet.

The fibre-assigned mocks (MockFBA on the DR1 BRIGHT tiles, 1024 realisations) live in
  /user1/sukhdeep/DESI_FBA_Project/GroupFinder_Mocks/mocks/<mock>/
    mock_data_fa/<TRACER>.fits      targets: TARGETID, RA, DEC, RSDZ, ..., CUTSKY_ROW
    goodhw/<TRACER>_goodhw.fits     TARGETID, GOODHW_BITS (32 x uint32), N_GOODHW, N_ASSIGN
(README.md there). CUTSKY_ROW is the 0-based row of our full cut-sky parquet, i.e. SOURCE_ROW of
extract_region.py, which joins this file back (--fba).

Output columns: CUTSKY_ROW, TARGETID, TRACER (0 BGS_BRIGHT, 1 BGS_FAINT, 2 BGS_FAINT_HIP), N_GOODHW,
N_ASSIGN, FBA_W00..FBA_W31 (GOODHW_BITS words; realisation k is bit k % 32 of word k // 32: observed on
good hardware = the DESI "observed" sample).

  python fba_export.py MOCK OUT.parquet [--tracer BGS_BRIGHT[,BGS_FAINT,BGS_FAINT_HIP]] [--ra 0 360]
         [--dec -90 90] [--zmax 0.6]
"""
import argparse
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MOCK_DIR = "/user1/sukhdeep/DESI_FBA_Project/GroupFinder_Mocks/mocks"


def read_fits(path, cols):
    from astropy.io import fits
    with fits.open(path, memmap=True) as f:
        d = f[1].data
        return {c: np.asarray(d[c]).astype(d[c].dtype.newbyteorder("=")) for c in cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mock")
    ap.add_argument("out")
    ap.add_argument("--tracer", default="BGS_BRIGHT")
    ap.add_argument("--ra", nargs=2, type=float, default=[0.0, 360.0])
    ap.add_argument("--dec", nargs=2, type=float, default=[-90.0, 90.0])
    ap.add_argument("--zmax", type=float, default=0.6)
    ap.add_argument("--mock-dir", default=MOCK_DIR)
    a = ap.parse_args()
    d = os.path.join(a.mock_dir, a.mock)
    codes = {"BGS_BRIGHT": 0, "BGS_FAINT": 1, "BGS_FAINT_HIP": 2}
    parts, n_tracer = [], 0
    for tr in a.tracer.split(","):
        g = read_fits(f"{d}/mock_data_fa/{tr}.fits", ["TARGETID", "RA", "DEC", "RSDZ", "CUTSKY_ROW"])
        s = ((g["RA"] >= a.ra[0]) & (g["RA"] < a.ra[1]) & (g["DEC"] >= a.dec[0]) & (g["DEC"] < a.dec[1])
             & (g["RSDZ"] < a.zmax))
        n_tracer += len(s)
        tid, row = g["TARGETID"][s], g["CUTSKY_ROW"][s]
        del g
        h = read_fits(f"{d}/goodhw/{tr}_goodhw.fits", ["TARGETID", "GOODHW_BITS", "N_GOODHW", "N_ASSIGN"])
        # the goodhw rows are in neither TARGETID nor mock_data_fa order: match by TARGETID
        o = np.argsort(h["TARGETID"])
        j = o[np.searchsorted(h["TARGETID"], tid, sorter=o)]
        if not np.array_equal(h["TARGETID"][j], tid):
            raise SystemExit(f"{tr}: TARGETID match failed")
        c = {"CUTSKY_ROW": row.astype(np.int64), "TARGETID": tid.astype(np.int64),
             "TRACER": np.full(len(tid), codes[tr], np.int8),
             "N_GOODHW": h["N_GOODHW"][j].astype(np.int16), "N_ASSIGN": h["N_ASSIGN"][j].astype(np.int16)}
        bits = h["GOODHW_BITS"][j]
        for w in range(bits.shape[1]):
            c[f"FBA_W{w:02d}"] = bits[:, w].astype(np.uint32)
        parts.append(pa.table(c))
        del h, bits
    tab = pa.concat_tables(parts)
    cols = {"N_GOODHW": tab["N_GOODHW"].to_numpy()}
    t = tab
    meta = {"mock": a.mock, "tracer": a.tracer, "ra": a.ra, "dec": a.dec, "zmax": a.zmax,
            "n": t.num_rows, "n_tracer": n_tracer, "mean_p": float(cols["N_GOODHW"].mean() / 1024)}
    import json
    pq.write_table(t.replace_schema_metadata({"fba": json.dumps(meta)}), a.out)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
