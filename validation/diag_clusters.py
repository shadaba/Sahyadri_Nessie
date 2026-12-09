"""Why do rich halos fragment? Per-member diagnostics for halos above a mass cut.

python diag_clusters.py REGION.parquet GROUPS.parquet [logMmin=14] [zmax=0.2]

GROUPS.parquet is the per-galaxy output of run_nessie.R with tables=1 (group_id and the
linking lengths ll_pos_mpc, ll_los_mpc, ll_scale). For every halo with M200b >= Mmin and >= 5
members, the main group is the one holding most members. Each member is classed as in the main
group, in another group, or a singleton, and gets:
  r/Rvir     projected distance from the central (comoving) over the host Rvir
  dv/sigma   line-of-sight velocity offset from the central over the halo's member dispersion
  link       min over the other members j of max(r_perp_ij / l_perp_ij, dlos_ij / l_los_ij), with
             l the pair-averaged linking lengths: > 1 means it cannot link directly to any member
             of its own halo; 'perp' or 'los' says which condition fails at the nearest member.
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.integrate import quad

H, OM, C = 0.6736, 0.3138, 299792.458
reg, grp = sys.argv[1], sys.argv[2]
lmmin = float(sys.argv[3]) if len(sys.argv) > 3 else 14.0
zmax = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2

g = pq.read_table(reg, columns=["RA", "DEC", "Z", "Z_COSMO", "R_MAG_ABS", "CEN", "HALO_MASS",
                                "HALO_RVIR", "TRUE_GID"]).to_pandas()
gg = pq.read_table(grp).to_pandas()
g = pd.concat([g, gg], axis=1)

E = lambda z: np.sqrt(OM * (1 + z) ** 3 + 1 - OM)
zg = np.linspace(0, 0.35, 3501)
chi_g = np.array([quad(lambda x: 1 / E(x), 0, z)[0] for z in zg]) * C / (100 * H)
g["D"] = np.interp(g.Z.astype(float), zg, chi_g)
ra, dec = np.radians(g.RA.values), np.radians(g.DEC.values)
g["ux"], g["uy"], g["uz"] = np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)

sel = (g.HALO_MASS >= 10 ** lmmin) & (g.Z_COSMO < zmax)
n_in = g[sel].groupby("TRUE_GID").size()
halos = n_in[n_in >= 5].index
m = g[g.TRUE_GID.isin(halos)].copy()

rows = []
for hid, h in m.groupby("TRUE_GID"):
    if h.CEN.sum() != 1:
        continue
    c = h[h.CEN].iloc[0]
    ids = h.group_id.values
    vals, cnt = np.unique(ids[ids >= 0], return_counts=True)
    main = vals[np.argmax(cnt)] if len(vals) else -2
    u = h[["ux", "uy", "uz"]].values
    D = h.D.values
    chord = np.linalg.norm(u[:, None, :] - u[None, :, :], axis=2)
    lpos = 0.5 * (h.ll_pos_mpc.values[:, None] / D[:, None] + h.ll_pos_mpc.values[None, :] / D[None, :])
    llos = 0.5 * (h.ll_los_mpc.values[:, None] + h.ll_los_mpc.values[None, :])
    rp = chord / lpos
    rl = np.abs(D[:, None] - D[None, :]) / llos
    ratio = np.maximum(rp, rl)
    np.fill_diagonal(ratio, np.inf)
    jn = np.argmin(ratio, axis=1)
    link = ratio[np.arange(len(h)), jn]
    which = np.where(rp[np.arange(len(h)), jn] >= rl[np.arange(len(h)), jn], "perp", "los")
    uc = np.array([c.ux, c.uy, c.uz])
    rproj = np.linalg.norm(u - uc, axis=1) * c.D                     # comoving Mpc
    rvir = c.HALO_RVIR / H                                           # Mpc/h -> Mpc
    v = C * (h.Z.values.astype(float) - float(c.Z)) / (1 + float(c.Z))
    sig = np.std(v[~h.CEN.values]) if (~h.CEN.values).sum() > 2 else np.nan
    status = np.where(ids == main, "main", np.where(ids >= 0, "other", "single"))
    nfrag = len(set(ids[(ids >= 0) & (ids != main)]))
    for k in range(len(h)):
        rows.append((hid, np.log10(c.HALO_MASS), len(h), nfrag, bool(h.CEN.values[k]), status[k],
                     rproj[k] / rvir, abs(v[k]) / sig if sig > 0 else np.nan, link[k], which[k],
                     h.ll_scale.values[k], h.R_MAG_ABS.values[k]))
d = pd.DataFrame(rows, columns=["halo", "logM", "n", "nfrag", "cen", "status", "r_rvir", "dv_sig",
                                "link", "which", "ll_scale", "mag"])
pd.set_option("display.width", 200)
print(f"halos: {d.halo.nunique()}, members: {len(d)}, logM >= {lmmin}, z < {zmax}")
d["mbin"] = pd.cut(d.logM, [lmmin, 14.25, 14.5, 15.5])
print("\nmember status fractions by halo mass:")
print(d.groupby("mbin", observed=True).status.value_counts(normalize=True).unstack().round(3))
print("\nfragments per halo (groups other than the main one): mean",
      round(d.groupby("halo").nfrag.first().mean(), 2))
print("central in main group:", round((d[d.cen].status == "main").mean(), 3))

sat = d[~d.cen]
print("\nsatellites: medians by status")
print(sat.groupby("status")[["r_rvir", "dv_sig", "link", "ll_scale", "mag"]].median().round(2))
print("\nlink ratio > 1 (cannot link directly to any member of own halo):")
print(sat.groupby("status").apply(lambda x: pd.Series({
    "frac_link>1": (x.link > 1).mean(), "perp_blocks": ((x.link > 1) & (x.which == "perp")).mean(),
    "los_blocks": ((x.link > 1) & (x.which == "los")).mean()})).round(3))
print("\nfraction NOT in main group, by r/Rvir and by |dv|/sigma:")
sat = sat.assign(notmain=sat.status != "main")
print(sat.groupby(pd.cut(sat.r_rvir, [0, 0.25, 0.5, 0.75, 1, 1.5, 5]), observed=True).notmain
      .agg(["mean", "size"]).round(3).T)
print(sat.groupby(pd.cut(sat.dv_sig, [0, 0.5, 1, 1.5, 2, 3, 10]), observed=True).notmain
      .agg(["mean", "size"]).round(3).T)
print("\nll_scale at clip (3.0): all", round((d.ll_scale >= 2.999).mean(), 3),
      " centrals", round((d[d.cen].ll_scale >= 2.999).mean(), 3))
out = grp.replace(".parquet", f"_clusterdiag_M{lmmin:g}.parquet")
d.drop(columns="mbin").to_parquet(out)
print("per-member table ->", out)
