"""Per-group density tertile and mass weight of the selected groups, exactly as used by wp_massw.py.

    python mass_weights.py OUT_DIR GROUPS.parquet [GROUPS.parquet ...] [--zmin 0.05 --zmax 0.4]

Writes OUT_DIR/<name>_weights.csv with one row per selected group at zmin < z < zmax (n_mem >= 2):
  group_id, z, logM_ml, delta_ex_5, tertile (1 low .. 3 high density; 0 if delta is not finite),
  weight (mass weight; 0 in (z, mass) cells lacking any tertile), and true_logM for mocks.
"""
import argparse
import os

import numpy as np
import pyarrow.parquet as pq

from mass_env import weights
from wp_groups import tertiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("groups", nargs="+")
    ap.add_argument("--zmin", type=float, default=0.05); ap.add_argument("--zmax", type=float, default=0.4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in a.groups:
        names = pq.read_schema(f).names
        cols = ["group_id", "n_mem", "z", "selected", "delta_ex_5", "logM_ml"] + (["true_logM"] if "true_logM" in names else [])
        G = pq.read_table(f, columns=cols).to_pandas()
        P = G[(G.z > a.zmin) & (G.z < a.zmax) & (G.n_mem >= 2) & G.selected.astype(bool)].reset_index(drop=True)
        lab = tertiles(P.z.values, P.delta_ex_5.values.astype(float))
        P["tertile"] = lab + 1
        P["weight"] = weights(P.z.values, P.logM_ml.values, lab)
        keep = ["group_id", "z", "logM_ml", "delta_ex_5", "tertile", "weight"] + (["true_logM"] if "true_logM" in P else [])
        n = os.path.basename(f).replace("_groups.parquet", "")
        P[keep].to_csv(f"{a.out}/{n}_weights.csv", index=False, float_format="%.5g")
    print(len(a.groups), "files ->", a.out)


if __name__ == "__main__":
    main()
