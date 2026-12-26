"""n(z) of the BGS BRIGHT + FAINT(+HIP) targets of the fibre-assigned mocks.

    python fba_nz_bf.py W

Every galaxy with r < 19.5 is a BRIGHT target; FAINT and FAINT_HIP together are a random 0.695 of
19.5 <= r <= 20.175 (README of the MockFBA group-finder mocks). So
  n_target(z) = n(r < 19.5) + 0.695 [n(r < 20.175) - n(r < 19.5)]
from the full-sky n(z) files at the two depths (bgs/r19.5, bgs/r20.175; ab3002 in W/nz).
Writes W/nz/<m>-bf_nz.csv.
"""
import sys

import numpy as np
import pandas as pd

W = sys.argv[1].rstrip("/")
B = "/user/shadab/gama_groups/bgs"
for m in ["r3_satnfw", "r3_satparticles", "r4_satnfw", "r4_satparticles", "r5_satnfw", "r5_satparticles",
          "ab3000", "ab3001", "ab3002"]:
    a = pd.read_csv(f"{W}/nz/ab3002_nz.csv" if m == "ab3002" else f"{B}/r19.5/mocks/{m}_nz.csv")
    b = pd.read_csv(f"{W}/nz/ab3002_r20.175_nz.csv" if m == "ab3002" else f"{B}/r20.175/mocks/{m}_nz.csv")
    if not np.allclose(a.z_lo, b.z_lo):
        sys.exit(f"{m}: bins differ")
    out = a.copy()
    out["n_gal"] = np.round(a.n_gal + 0.695 * (b.n_gal - a.n_gal)).astype(int)
    out.to_csv(f"{W}/nz/{m}-bf_nz.csv", index=False)
    print(f"{m}-bf: {out.n_gal.sum()} targets full sky (r<19.5: {a.n_gal.sum()}, r<20.175: {b.n_gal.sum()})")
