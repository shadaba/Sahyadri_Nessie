"""Add cut-sky columns (e.g. G_R_REST) to existing fibre-assigned region files.

  leap:  python fba_addcol.py export CUTSKY.parquet FBA.parquet OUT.parquet COL [COL ...]
         -> CUTSKY_ROW + the columns, for the targets of the fba export file
  pawna: python fba_addcol.py join REGION.parquet COLS.parquet
         -> the columns added to the region file (matched SOURCE_ROW = CUTSKY_ROW), in place
"""
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

mode = sys.argv[1]
if mode == "export":
    src, fba, out, cols = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
    rows = np.sort(pq.read_table(fba, columns=["CUTSKY_ROW"])["CUTSKY_ROW"].to_numpy())
    pf = pq.ParquetFile(src)
    parts, off = [], 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        k = rows[(rows >= off) & (rows < off + n)]
        if len(k):
            t = pf.read_row_group(rg, columns=cols).take(pa.array(k - off))
            parts.append(t.append_column("CUTSKY_ROW", pa.array(k)))
        off += n
    t = pa.concat_tables(parts)
    pq.write_table(t, out)
    print(f"{out}: {t.num_rows} rows, columns {cols}")
elif mode == "join":
    reg, cf = sys.argv[2], sys.argv[3]
    t, c = pq.read_table(reg), pq.read_table(cf)
    o = np.argsort(c["CUTSKY_ROW"].to_numpy())
    rows = c["CUTSKY_ROW"].to_numpy()[o]
    src = t["SOURCE_ROW"].to_numpy()
    i = np.searchsorted(rows, src).clip(0, len(rows) - 1)
    if not np.array_equal(rows[i], src):
        sys.exit(f"{reg}: not every SOURCE_ROW is in {cf}")
    for name in c.column_names:
        if name == "CUTSKY_ROW":
            continue
        v = c[name].take(pa.array(o[i]))
        if name in t.column_names:
            t = t.drop([name])
        t = t.append_column(name, v)
    pq.write_table(t, reg)
    print(f"{reg}: added {[n for n in c.column_names if n != 'CUTSKY_ROW']}")
