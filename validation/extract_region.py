"""Cut a sky region and redshift range out of a Sahyadri or AbacusSummit BGS cut-sky mock.

Writes a small parquet with the columns Nessie and the validation need, plus
a unique true-group id built from (HALO_ID, REPLICA) and SOURCE_ROW, the row in the input file.
Full sky: --ra 0 360 --dec -90 90.

Usage:
  python extract_region.py IN.parquet OUT.parquet --ra 100 140 --dec -15 15 --zmax 0.25
  python extract_region.py IN.parquet OUT.parquet --halo-cutsky HALO.parquet --delta-mean 77.125
  python extract_region.py IN.parquet OUT.parquet --fba FBA.parquet --fba-k 0

With --fba (a file from fba/fba_export.py, the DESI fibre assignment of this mock), only the
targets in it are kept, joined by SOURCE_ROW = CUTSKY_ROW, and the columns TARGETID, N_GOODHW,
P_SEL = N_GOODHW / 1024, OBS (observed in realisation --fba-k) and FBA_W00..FBA_W31 (all 1024
realisations, see fba_observed()) are added.

The AbacusSummit small-box mocks carry Mvir (Delta = 77.125 x mean density at z = 0.2) in
HALO_MASS and no halo radius. With --halo-cutsky, every host is looked up by (HALO_ID, REPLICA) in
the halo cut-sky (MVIR, RS, HALO_RVIR) and converted to M200b with its own NFW concentration
c = Rvir / rs, so HALO_MASS becomes M200b (Msun/h) as in Sahyadri. Mvir goes to HALO_MVIR and
Rvir to HALO_RVIR. Hosts without a usable fit (unresolved proxies, RES = 0) get the median
M200b/Mvir ratio of their mass bin.
"""
import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLS = ["RA", "DEC", "Z", "Z_COSMO", "R_MAG_ABS", "R_MAG_APP", "G_R_REST", "CEN",
        "HALO_MASS", "HALO_ID", "REPLICA", "HALO_MVIR", "HALO_RVIR", "RES"]


def nfw_m200b_over_mvir(c, delta_mean):
    """M200b / Mvir for an NFW halo of concentration c = Rvir / rs defined at delta_mean x mean"""
    m = lambda x: np.log1p(x) - x / (1 + x)
    target = 200.0 / delta_mean * m(c) / c**3          # m(x) / x^3 at x = R200b / rs
    lo, hi = np.full_like(c, 1e-3), c.copy()            # R200b < Rvir since 200 > delta_mean
    for _ in range(60):                                  # m(x)/x^3 decreases with x
        mid = 0.5 * (lo + hi)
        big = m(mid) / mid**3 > target
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    x = 0.5 * (lo + hi)
    return m(x) / m(c)


def to_m200b(t, halo_file, delta_mean, zmax):
    import pandas as pd
    h = pq.read_table(halo_file, columns=["HALO_ID", "REPLICA", "MVIR", "RS", "HALO_RVIR"],
                      filters=[("Z_COSMO", "<", zmax + 0.02)]).to_pandas()
    g = pd.DataFrame({"HALO_ID": t["HALO_ID"].to_numpy(), "REPLICA": t["REPLICA"].to_numpy(),
                      "MV": t["HALO_MASS"].to_numpy().astype(float)})
    g = g.merge(h, on=["HALO_ID", "REPLICA"], how="left")
    c = (g.HALO_RVIR / g.RS).to_numpy()
    ok = np.isfinite(c) & (c > 1) & (c < 100)
    ratio = np.full(len(g), np.nan)
    ratio[ok] = nfw_m200b_over_mvir(c[ok], delta_mean)
    lm = np.log10(g.MV.to_numpy())
    bins = np.arange(10, 16.01, 0.25)
    med = pd.Series(ratio[ok]).groupby(np.digitize(lm[ok], bins)).median()
    fill = med.reindex(np.digitize(lm, bins)).to_numpy()
    fill = np.where(np.isfinite(fill), fill, np.nanmedian(ratio))
    ratio = np.where(ok, ratio, fill)
    print(f"M200b/Mvir: {ok.mean():.3f} of galaxies have a fitted host; median ratio {np.median(ratio):.3f}")
    t = t.set_column(t.schema.get_field_index("HALO_MASS"), "HALO_MASS", pa.array((g.MV * ratio).astype("float32")))
    t = t.append_column("HALO_MVIR", pa.array(g.MV.astype("float32")))
    return t.append_column("HALO_RVIR", pa.array(g.HALO_RVIR.astype("float32")))


def fba_observed(t, k):
    """OBS for realisation k (0..1023) from the FBA_Wnn words of a table (pyarrow or dict)"""
    return ((np.asarray(t[f"FBA_W{k // 32:02d}"]).astype(np.uint32) >> np.uint32(k % 32)) & 1).astype(np.int8)


def join_fba(t, path, k):
    f = pq.read_table(path)
    src = t["SOURCE_ROW"].to_numpy()
    o = np.argsort(f["CUTSKY_ROW"].to_numpy())
    rows = f["CUTSKY_ROW"].to_numpy()[o]
    i = np.searchsorted(rows, src).clip(0, len(rows) - 1)
    hit = rows[i] == src
    print(f"fba: {hit.sum()} of {len(src)} region galaxies are targets; {len(rows)} targets in the fba file")
    if hit.sum() != len(rows):
        print("WARNING: not every fba target is in the region (box or z range differ)")
    t = t.filter(pa.array(hit))
    j = o[i[hit]]
    f = f.take(pa.array(j))
    ng = f["N_GOODHW"].to_numpy().astype(np.float32)
    t = t.append_column("TARGETID", f["TARGETID"]).append_column("N_GOODHW", f["N_GOODHW"])
    if "TRACER" in f.column_names:
        t = t.append_column("TRACER", f["TRACER"])
    t = t.append_column("P_SEL", pa.array(ng / 1024))
    t = t.append_column("OBS", pa.array(fba_observed(f, k)))
    for c in f.column_names:
        if c.startswith("FBA_W"):
            t = t.append_column(c, f[c])
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("outfile")
    ap.add_argument("--ra", nargs=2, type=float, default=[100.0, 140.0])
    ap.add_argument("--dec", nargs=2, type=float, default=[-15.0, 15.0])
    ap.add_argument("--zmin", type=float, default=0.0)
    ap.add_argument("--zmax", type=float, default=0.25)
    ap.add_argument("--halo-cutsky", default="")
    ap.add_argument("--delta-mean", type=float, default=77.125)
    ap.add_argument("--fba", default="", help="fibre assignment from fba/fba_export.py")
    ap.add_argument("--fba-k", type=int, default=0, help="realisation used for OBS (0..1023)")
    a = ap.parse_args()

    pf = pq.ParquetFile(a.infile)
    cols = [c for c in COLS if c in pf.schema_arrow.names]
    parts = []
    off = 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        # row in the input file, to join the outputs back to the original mock
        t = t.append_column("SOURCE_ROW", pa.array(np.arange(off, off + t.num_rows, dtype=np.int64)))
        off += t.num_rows
        m = pc.and_(
            pc.and_(pc.greater_equal(t["RA"], a.ra[0]), pc.less(t["RA"], a.ra[1])),
            pc.and_(pc.greater_equal(t["DEC"], a.dec[0]), pc.less(t["DEC"], a.dec[1])))
        m = pc.and_(m, pc.and_(pc.greater_equal(t["Z"], a.zmin), pc.less(t["Z"], a.zmax)))
        parts.append(t.filter(m))
    t = pa.concat_tables(parts)
    if a.halo_cutsky:
        t = to_m200b(t, a.halo_cutsky, a.delta_mean, a.zmax)
    if a.fba:
        t = join_fba(t, a.fba, a.fba_k)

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
    meta = {"source": a.infile, "halo_cutsky": a.halo_cutsky, "ra": a.ra, "dec": a.dec, "zmin": a.zmin, "zmax": a.zmax,
            "area_sr": area_sr, "area_deg2": area_sr * (180 / np.pi) ** 2,
            "frac_area": area_sr / (4 * np.pi), "n_gal": t.num_rows,
            "fba": a.fba, "fba_k": a.fba_k if a.fba else None}
    t = t.replace_schema_metadata({"region": json.dumps(meta)})
    pq.write_table(t, a.outfile)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
