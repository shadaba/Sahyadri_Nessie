"""Summarise Nessie runs on all six mocks for several configurations.

python summarize_validation.py OUT.csv LABEL=DIR [LABEL=DIR ...]
Each DIR holds r{3,4,5}_{satnfw,satparticles}_metrics.csv from run_all_mocks.sh.
Prints per-mock values and mean +- std over realisations for each satellite model.
"""
import glob
import os
import sys

import pandas as pd

KEYS = ["puruniq_N5_M13.0", "compsel_N5_M13.0", "fomsel_N5_M13.0", "fomsel_N3_M13.0",
        "fomsel_N5_M13.5", "fomsel_N3_M12.5", "fomsel_N2_M13.0", "comp_N5_M13.0",
        "compbij_N5_M13.5", "fombij_N5_M13.0", "S_tot_N5", "S_tot_N2"]

rows = []
for arg in sys.argv[2:]:
    label, d = arg.split("=", 1)
    for f in sorted(glob.glob(os.path.join(d, "*_metrics.csv"))):
        name = os.path.basename(f).replace("_metrics.csv", "")
        # Sahyadri: r3_satnfw -> (r3, satnfw); AbacusSummit: ab3000 -> (ab3000, abacus)
        real, sat = name.split("_", 1) if "_" in name else (name, "abacus")
        m = pd.read_csv(f).iloc[-1]
        rows.append({"config": label, "real": real, "sat": sat,
                     "b0": m.b0, "r0": m.r0, "nu": m.nu, **{k: m[k] for k in KEYS}})
df = pd.DataFrame(rows)
df.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string(index=False))
agg = df.groupby(["config", "sat"])[KEYS].agg(["mean", "std"])
print()
for k in KEYS:
    s = agg[k]
    print(f"{k:18s} " + "  ".join(f"{c}/{t}: {s.loc[(c, t), 'mean']:.3f}±{s.loc[(c, t), 'std']:.3f}"
                                  for c, t in s.index))
