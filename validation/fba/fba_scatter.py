"""Scatter of the group-finder scores between fibre-assignment realisations.

    python fba_scatter.py W [K ...]     (default K = 0 1 2 3 4)

Reads W/summary_k<K>.csv (fba_summary.py), keeps the variants run for every K, and prints per family
(Sahyadri, Abacus) and variant: the mean over mocks and realisations, the rms scatter between
realisations of one mock (fibre-assignment noise), and the rms scatter between mocks of the
realisation mean (cosmic variance and mock differences). Writes W/scatter.csv.
"""
import sys

import numpy as np
import pandas as pd

W = sys.argv[1].rstrip("/")
ks = [int(x) for x in sys.argv[2:]] or [0, 1, 2, 3, 4]
d = pd.concat([pd.read_csv(f"{W}/summary_k{k}.csv").assign(k=k) for k in ks], ignore_index=True)
keep = d.groupby("variant").k.nunique()
d = d[d.variant.isin(keep[keep == len(ks)].index)]
d["family"] = np.where(d["mock"].str.startswith("ab"), "abacus", "sahyadri")
cols = ["mlj_pur_N5_M13", "mlj_comp_N5_M13", "mlj_pur_N5_M13.5", "mlj_comp_N5_M13.5", "scat_ml", "bias_ml", "f_obs"]
rows = []
for (fam, v), g in d.groupby(["family", "variant"]):
    r = {"family": fam, "variant": v, "n_mock": g.mock.nunique(), "n_k": g.k.nunique()}
    for c in cols:
        r[c] = g[c].mean()
        r[c + "_sk"] = np.sqrt(g.groupby("mock")[c].var(ddof=1).mean())      # between realisations
        r[c + "_sm"] = g.groupby("mock")[c].mean().std(ddof=1)               # between mocks
    rows.append(r)
s = pd.DataFrame(rows)
s.to_csv(f"{W}/scatter.csv", index=False)
for fam, g in s.groupby("family"):
    print(f"== {fam}: mean over mocks and K={ks}; +- realisation scatter / mock scatter (ML + junk 0.4)")
    for _, r in g.iterrows():
        txt = "  ".join(f"{c.replace('mlj_', '')} {r[c]:.3f} +-{r[c + '_sk']:.3f}/{r[c + '_sm']:.3f}"
                        for c in cols[:4] + ["f_obs"])
        print(f"  {r.variant:10s} {txt}")
print(f"-> {W}/scatter.csv")
