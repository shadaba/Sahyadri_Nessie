"""Full-sky n(z) of a cut-sky mock, as a table of counts per redshift bin.

Over the full sky the large-scale structure of any one region averages out, so this gives the
smooth mean density the linking lengths should be scaled by.

python make_nz.py MOCK.parquet OUT.csv [dz] [--rmax R]   (--rmax: only R_MAG_APP < R)
columns: z_lo, z_hi, n_gal (full sky), frac_area (=1)
"""
import sys

import numpy as np
import pyarrow.parquet as pq

args = sys.argv[1:]
rmax = None
if "--rmax" in args:
    i = args.index("--rmax")
    rmax = float(args[i + 1])
    del args[i:i + 2]
src, out = args[0], args[1]
dz = float(args[2]) if len(args) > 2 else 0.001
edges = np.arange(0, 0.6 + dz / 2, dz)
counts = np.zeros(len(edges) - 1, dtype=np.int64)
pf = pq.ParquetFile(src)
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=["Z"] + (["R_MAG_APP"] if rmax is not None else []))
    z = t["Z"].to_numpy()
    if rmax is not None:
        z = z[t["R_MAG_APP"].to_numpy() < rmax]
    counts += np.histogram(z, edges)[0]
np.savetxt(out, np.column_stack([edges[:-1], edges[1:], counts, np.ones_like(counts)]),
           delimiter=",", header="z_lo,z_hi,n_gal,frac_area", comments="", fmt=["%.4f", "%.4f", "%d", "%d"])
print(f"{counts.sum()} galaxies -> {out}")
