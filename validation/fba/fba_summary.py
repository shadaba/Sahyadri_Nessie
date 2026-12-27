"""Collect purity / completeness of the fibre-assigned group-finder runs.

    python fba_summary.py W [K=0]

Reads W/runs/<mock>_k<K>_<variant>/target_scores.log (written by ml_postprocess.py apply) and
W/regions/<mock>_k<K>.parquet (observed fraction), writes W/summary_k<K>.csv and prints the
per-variant mean over mocks for the Sahyadri (6) and Abacus (3) families.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

W = sys.argv[1].rstrip("/")
K = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ROWS = {"E3 mass": "e3", "ML mass": "ml", "ML mass + junk cut 0.4": "mlj"}
SETS = ["N5_M13", "N3_M13", "N5_M13.5"]
recs = []
for f in sorted(glob.glob(f"{W}/runs/*_k{K}_*/target_scores.log")):
    name = os.path.basename(os.path.dirname(f))
    mock, variant = name.split(f"_k{K}_")
    r = {"mock": mock, "variant": variant}
    for line in open(f):
        m = re.match(r"\s+scatter on primary matches, N>=3: E3 ([\d.]+)\s+ML ([\d.]+) dex;\s+bias ML ([-\d.]+)", line)
        if m:
            r["scat_e3"], r["scat_ml"], r["bias_ml"] = map(float, m.groups())
        for lab, key in ROWS.items():
            if line.strip().startswith(lab) and re.match(r"\s*" + re.escape(lab) + r"\s+[\d.]+/", line):
                vals = re.findall(r"([\d.]+)/([\d.]+)/([\d.]+)", line)
                for s, (p, c, h) in zip(SETS, vals):
                    r[f"{key}_pur_{s}"], r[f"{key}_comp_{s}"], r[f"{key}_h_{s}"] = float(p), float(c), float(h)
    recs.append(r)
d = pd.DataFrame(recs)
fobs = {}
for f in glob.glob(f"{W}/regions/*_k{K}.parquet"):
    t = pq.read_table(f, columns=["OBS", "Z"])
    z = t["Z"].to_numpy()
    fobs[os.path.basename(f)[:-len(f"_k{K}.parquet")]] = t["OBS"].to_numpy()[z < 0.4].mean()
d["f_obs"] = d["mock"].map(fobs)
d.to_csv(f"{W}/summary_k{K}.csv", index=False)
d["family"] = np.where(d["mock"].str.startswith("ab"), "abacus", "sahyadri") + \
    d["mock"].str.extract(r"(-[a-z0-9]+)$")[0].fillna("")
order = ["full", "obs", "obs_rt", "obsw", "obsw_rt", "hybrid", "hybrid_rt", "gaware", "gaware_rt",
         "nnz", "nnz_rt", "nnzlo", "nnzlo_rt", "nnzpz", "nnzpz_rt", "nnzpzlo", "nnzpzlo_rt", "nnzpzhi", "nnzpzhi_rt", "nnzpzhipess", "nnzpzhipess_rt", "nnzpzls", "nnzpzls_rt",
         "nnzpzhils", "nnzpzhils_rt", "nnzpzhilsn1", "nnzpzhilsn1_rt", "nnzpzhilsn3", "nnzpzhilsn3_rt",
         "nnzpzmls", "nnzpzmls_rt", "nnzpzhilsobj", "nnzpzhilsobj_rt", "nnzpzhilsobj15", "nnzpzhilsobj15_rt",
         "nnzpzhilscor", "nnzpzhilscor_rt", "nnzpzhilsobjcor", "nnzpzhilsobjcor_rt",
         "nnzpzhilscorpip_rt", "nnzpzhilscorzf_rt", "nnzpzhilscorzf5_rt",
         "nnzpzhilscormz_rt", "nnzpzhilscormzsn_rt"]
cols = []
for s in ["N5_M13", "N5_M13.5", "N3_M13"]:
    cols += [f"mlj_pur_{s}", f"mlj_comp_{s}"]
cols += ["e3_pur_N5_M13", "e3_comp_N5_M13", "scat_ml", "bias_ml"]
for fam, g in d.groupby("family"):
    print(f"== {fam} ({g.mock.nunique()} mocks), observed fraction {g.f_obs.mean():.3f}; ML+junk 0.4 unless e3")
    t = g.groupby("variant")[cols].mean()
    t = t.reindex([o for o in order if o in t.index] + sorted(set(t.index) - set(order)))
    t.columns = [c.replace("mlj_", "").replace("_comp_", "_c_").replace("_pur_", "_p_") for c in t.columns]
    print(t.round(3).to_string())
print(f"-> {W}/summary_k{K}.csv")
