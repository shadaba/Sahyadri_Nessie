"""Self-contained covariance files for the group-galaxy wp, from one copy of each AbacusSummit phase.

    python make_cov_files.py WORK [TAG]          e.g.  TAG=_z05

Reads WORK/abacus_all/wp{TAG}/ab*_g00.npz and GAMA WORK/wp{TAG}/gama_T{r3,ab3000}.npz. Writes to
WORK/abacus_all/plots/:
  cov_sel_joint{TAG}.npz  selected groups and their three density tertiles: sel, sel_t1, sel_t2, sel_t3
                          (4 x 30 = 120 bins, all cross-covariances)
  cov_full{TAG}.npz       all eight samples: all, all_t1, all_t2, all_t3, sel, sel_t1, sel_t2, sel_t3
                          (8 x 30 = 240 bins, all cross-covariances, including all x sel)
Each file holds, in the order of `samples`:
  rp_edges (31,), rp (30,), samples, n_phases, phases,
  mean (Nb,), cov (Nb, Nb), sigma (Nb,), corr (Nb, Nb),
  hartlap = (N - Nb - 2) / (N - 1): multiply inv(cov) by it,
  gama_Tr3, gama_Tab3000 (Nb,): GAMA's data vector in the same order,
  chi2_gama_Tr3, chi2_gama_Tab3000, pte_gama_Tr3, pte_gama_Tab3000 (PTE = fraction of phases whose
  leave-one-out chi2 is larger), zmin, zmax, readme.
"""
import glob
import json
import os
import sys

import numpy as np

W = sys.argv[1].rstrip("/")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
O = f"{W}/abacus_all/plots"
SETS = {"sel_joint": ["sel", "sel_t1", "sel_t2", "sel_t3"],
        "full": ["all", "all_t1", "all_t2", "all_t3", "sel", "sel_t1", "sel_t2", "sel_t3"]}
ALL = SETS["full"]

files = sorted(glob.glob(f"{W}/abacus_all/wp{TAG}/ab*_g00.npz"))
X, names = {s: [] for s in ALL}, []
for f in files:
    with np.load(f) as z:
        for s in ALL:
            X[s].append(z[f"wp_{s}"].copy())
        if not names:
            E = z["rp_edges"].copy(); meta = json.loads(str(z["meta"]))
    names.append(os.path.basename(f)[2:6])
X = {s: np.array(v) for s, v in X.items()}
N = len(names)
G = {}
for T in ("r3", "ab3000"):
    with np.load(f"{W}/wp{TAG}/gama_T{T}.npz") as z:
        G[T] = {s: z[f"wp_{s}"].copy() for s in ALL}

for key, samples in SETS.items():
    M = np.concatenate([X[s] for s in samples], 1)
    nb = M.shape[1]
    mu, C = M.mean(0), np.cov(M, rowvar=False)
    sd = np.sqrt(np.diag(C))
    h = (N - nb - 2) / (N - 1)
    Ci = np.linalg.inv(C) * h
    c2 = np.einsum("ij,jk,ik->i", M - mu, Ci, M - mu) * (N / (N - 1)) ** 2
    out = {"rp_edges": E, "rp": np.sqrt(E[1:] * E[:-1]), "samples": np.array(samples), "n_phases": N,
           "phases": np.array(names), "mean": mu, "cov": C, "sigma": sd, "corr": C / np.outer(sd, sd),
           "hartlap": h, "zmin": meta["zmin"], "zmax": meta["zmax"]}
    for T in G:
        v = np.concatenate([G[T][s] for s in samples])
        g2 = float((v - mu) @ Ci @ (v - mu))
        out[f"gama_T{T}"] = v; out[f"chi2_gama_T{T}"] = g2; out[f"pte_gama_T{T}"] = float(np.mean(c2 >= g2))
    out["readme"] = (f"wp of {', '.join(samples)} concatenated in that order, 30 rp bins each "
                     f"({nb} bins), {meta['zmin']} < z < {meta['zmax']}; mean and covariance over {N} "
                     "AbacusSummit small-box phases (one GAMA-footprint copy each). chi2 = hartlap * "
                     "d @ inv(cov) @ d. Made by validation/gama/make_cov_files.py.")
    p = f"{O}/cov_{key}{TAG}.npz"
    np.savez_compressed(p, **out)
    print(p, nb, "bins; hartlap %.3f; GAMA T_r3 chi2 %.1f PTE %.3f; T_ab3000 chi2 %.1f PTE %.3f"
          % (h, out["chi2_gama_Tr3"], out["pte_gama_Tr3"], out["chi2_gama_Tab3000"], out["pte_gama_Tab3000"]))
