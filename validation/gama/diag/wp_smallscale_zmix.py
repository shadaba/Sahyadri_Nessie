import glob, os, numpy as np
import pyarrow.parquet as pq
W = "/user/shadab/gama_groups"
fam = lambda n: "abacus" if n.startswith("ab") else "sahyadri_" + n.split("_")[1]
R = {}
for f in sorted(glob.glob(f"{W}/wp/*_g[0-9][0-9].npz")):
    n = os.path.basename(f)[:-4]; d = np.load(f); E = d["rp_edges"]; rp = np.sqrt(E[1:] * E[:-1])
    amp = np.mean(d["wp_all"][rp < 0.2] * rp[rp < 0.2]); big = np.mean(d["wp_all"][(rp > 1) & (rp < 10)] * rp[(rp > 1) & (rp < 10)])
    zc = np.arange(0.01, 0.4, 0.02); nzg = d["nz_gal"]; nzG = d["nz_all"]
    f_lowz = nzG[zc < 0.1].sum() / nzG.sum()
    g = pq.read_table(glob.glob(f"{W}/out/mocks/*/{n}_groups.parquet")[0], columns=["n_mem", "z"]).to_pandas()
    g = g[(g.n_mem >= 2) & (g.z > 0.02) & (g.z < 0.4)]
    R.setdefault(fam(n), []).append((amp, big, int(d["n_gal"]), f_lowz, np.mean(g.n_mem >= 3), np.sum(g.n_mem[g.n_mem >= 20])))
names = ["large-scale wp", "n_gal", "frac groups z<0.1", "frac groups N>=3", "galaxies in N>=20 groups"]
for f, v in R.items():
    v = np.array(v, float)
    print(f, len(v), "Spearman r of small-scale amplitude with:", {nm: round(float(np.corrcoef(np.argsort(np.argsort(v[:, 0])), np.argsort(np.argsort(v[:, i + 1])))[0, 1]), 2) for i, nm in enumerate(names)})
d = np.load(f"{W}/wp/gama_Tr3.npz"); E = d["rp_edges"]; rp = np.sqrt(E[1:] * E[:-1]); zc = np.arange(0.01, 0.4, 0.02)
ga = np.mean(d["wp_all"][rp < 0.2] * rp[rp < 0.2]); gf = d["nz_all"][zc < 0.1].sum() / d["nz_all"].sum()
print("GAMA amp %.1f, frac groups z<0.1 %.3f" % (ga, gf))
for f, v in R.items():
    v = np.array(v, float); p = np.polyfit(v[:, 3], v[:, 0], 1); res = v[:, 0] - np.polyval(p, v[:, 3])
    print(f"{f}: frac z<0.1 range {v[:,3].min():.3f}-{v[:,3].max():.3f} median {np.median(v[:,3]):.3f}; amp median {np.median(v[:,0]):.1f} sd {v[:,0].std():.1f};"
          f" predicted at GAMA {np.polyval(p, gf):.1f}, residual sd {res.std():.1f}, GAMA excess {(ga - np.polyval(p, gf)) / res.std():.1f} sigma")
