"""Full-sky n(z) of a cut-sky mock, as a table of counts per redshift bin.

Over the full sky the large-scale structure of any one region averages out, so this gives the
smooth mean density the linking lengths should be scaled by.

python make_nz.py MOCK.parquet OUT.csv [dz]
columns: z_lo, z_hi, n_gal (full sky), frac_area (=1)
"""
import sys

import numpy as np
import pyarrow.parquet as pq

src, out = sys.argv[1], sys.argv[2]
dz = float(sys.argv[3]) if len(sys.argv) > 3 else 0.001
edges = np.arange(0, 0.6 + dz / 2, dz)
counts = np.zeros(len(edges) - 1, dtype=np.int64)
pf = pq.ParquetFile(src)
for rg in range(pf.metadata.num_row_groups):
    z = pf.read_row_group(rg, columns=["Z"])["Z"].to_numpy()
    counts += np.histogram(z, edges)[0]
np.savetxt(out, np.column_stack([edges[:-1], edges[1:], counts, np.ones_like(counts)]),
           delimiter=",", header="z_lo,z_hi,n_gal,frac_area", comments="", fmt=["%.4f", "%.4f", "%d", "%d"])
print(f"{counts.sum()} galaxies -> {out}")
