"""Where do the population-level failures come from?

python diag_failures.py REGION.parquet PREFIX COEF.json [nmin=5] [logM=13] [zmax=0.2] [out.parquet]

PREFIX: run_nessie.R output with tables=1 (PREFIX_grouptable_*, _halotable_*, _groups_*).
COEF.json: mass_calib.py output (E3), used for the perfect-grouping ceiling.

Selected groups: n >= nmin, z < zmax, M_sel >= 10^logM. A selected group is "junk" unless it is
the primary match of a halo (uniq) with M200b >= 10^(logM-0.5). Junk classes:
  blend     no halo supplies >= 50% of its members
  fragment  majority halo exists but its main group is another group
  lowmass   primary match of a halo with M200b < 10^(logM-0.5) (mass over-estimate)
Target halos: M200b >= 10^logM, >= nmin observed members, z < zmax. A halo is "missed" unless its
main group is majority-owned by it (rec), has >= min(nmin, 3) members (richness tolerance) and
M_sel >= 10^(logM-0.5). Classes:
  ungrouped  none of its members is in a group
  absorbed   its main group is dominated by another (more massive) halo
  diluted    its main group is its own but < 50% of that group's members come from it
  small      recovered but the group has < min(nmin, 3) members
  lowmass    recovered, big enough, but M_sel too low (mass under-estimate)
Every object gets: true/estimated mass, z, observed richness, total observed luminosity, central
luminosity, environment (tracers with M_r - 5log h < -19.5 in a cylinder of 2 Mpc/h radius and
+-1000 km/s, own halo excluded, relative to the mean) and projected distance to the survey edge.
Then two ceilings: perfect masses with these groups, and perfect grouping with the E3 mass.
"""
import glob
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.integrate import quad
from scipy.spatial import cKDTree

H, OM, C = 0.6736, 0.3138, 299792.458
reg, prefix, coef_file = sys.argv[1:4]
nmin = int(sys.argv[4]) if len(sys.argv) > 4 else 5
lm = float(sys.argv[5]) if len(sys.argv) > 5 else 13.0
zmax = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2
outp = sys.argv[7] if len(sys.argv) > 7 else None
pd.set_option("display.width", 250)

gal = pq.read_table(reg, columns=["RA", "DEC", "Z", "Z_COSMO", "R_MAG_ABS", "CEN", "HALO_MASS",
                                  "TRUE_GID"]).to_pandas()
gal["group_id"] = pq.read_table(glob.glob(prefix + "_groups_*.parquet")[0], columns=["group_id"]).column(0).to_numpy()
G = pd.read_parquet(glob.glob(prefix + "_grouptable_*.parquet")[0])
Hh = pd.read_parquet(glob.glob(prefix + "_halotable_*.parquet")[0])

# ---- geometry: redshift-space comoving positions (Mpc/h), tracer density ----
E = lambda z: np.sqrt(OM * (1 + z) ** 3 + 1 - OM)
zg = np.linspace(0, 0.4, 4001)
chi = np.array([quad(lambda x: 1 / E(x), 0, z)[0] for z in zg]) * C / 100
gal["D"] = np.interp(gal.Z.astype(float), zg, chi)
ra, dec = np.radians(gal.RA.values), np.radians(gal.DEC.values)
u = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
X = u * gal.D.values[:, None]
gal["L"] = 10 ** (-0.4 * (gal.R_MAG_ABS + 20))   # in units of M - 5log h = -20

RCYL, DV = 2.0, 1000.0
tr = (gal.R_MAG_ABS.values < -19.5) & (gal.Z.values < 0.22)
area_sr = np.radians(40) * (np.sin(np.radians(15)) - np.sin(np.radians(-15)))
dlo, dhi = np.interp([0.01, 0.2], zg, chi)
nbar = tr[(gal.Z.values > 0.01) & (gal.Z.values < 0.2)].sum() / (area_sr / 3 * (dhi**3 - dlo**3))
tree = cKDTree(X[tr])
tr_idx = np.flatnonzero(tr)
tr_halo = gal.TRUE_GID.values[tr]


def environment(cx, cz, own):
    """tracer overdensity in a cylinder around comoving point cx (redshift cz), own halo excluded"""
    out = np.empty(len(cx))
    for k in range(len(cx)):
        dlos = DV / 100 / E(cz[k])                     # Mpc/h
        nb = tree.query_ball_point(cx[k], np.hypot(RCYL, dlos))
        if not nb:
            out[k] = -1
            continue
        nb = np.asarray(nb)
        p = X[tr_idx[nb]]
        d = np.linalg.norm(cx[k])
        lhat = cx[k] / d
        par = p @ lhat - d
        perp = np.linalg.norm(p - np.outer(p @ lhat, lhat), axis=1)
        keep = (np.abs(par) < dlos) & (perp < RCYL) & (tr_halo[nb] != own[k])
        out[k] = keep.sum() / (nbar * np.pi * RCYL**2 * 2 * dlos) - 1
    return out


def edge_dist(ra_c, dec_c, d):
    """projected comoving distance (Mpc/h) to the nearest edge of RA 100-140, Dec -15..15"""
    dra = np.minimum(ra_c - 100, 140 - ra_c) * np.cos(np.radians(dec_c))
    ddec = np.minimum(dec_c + 15, 15 - dec_c)
    return np.radians(np.minimum(dra, ddec)) * d


# ---- per-halo properties (observed members) ----
gal["ix"] = np.arange(len(gal))
hp = gal.groupby("TRUE_GID").agg(n_obs=("ix", "size"), Lobs=("L", "sum"), z=("Z_COSMO", "median"),
                                ra=("RA", "median"), dec=("DEC", "median"), D=("D", "median"))
cen = gal[gal.CEN].drop_duplicates("TRUE_GID").set_index("TRUE_GID")
hp["Lcen"] = cen.L.reindex(hp.index).fillna(0)
hp["has_cen"] = hp.index.isin(cen.index)
hp["n_grouped_frac"] = gal.assign(gr=gal.group_id >= 0).groupby("TRUE_GID").gr.mean()

# ---- targets and their failure class ----
h = Hh.merge(hp, left_on="halo_id", right_index=True)
t = h[(h.M200B >= 10**lm) & (h.n >= nmin) & (h.z_halo < zmax)].copy()
ok = t.rec & (t.g_n >= min(nmin, 3)) & (t.g_M_sel >= 10 ** (lm - 0.5))   # richness tolerance
cls = np.select([ok, t.best_group < 0, t.g_best_halo != t.halo_id, ~t.rec, t.g_n < min(nmin, 3)],
                ["ok", "ungrouped", "absorbed", "diluted", "small"], "lowmass")
t["cls"] = cls
# absorbed: mass of the halo that owns its main group
t = t.merge(Hh[["halo_id", "M200B"]].rename(columns={"halo_id": "g_best_halo", "M200B": "M_owner"}),
            on="g_best_halo", how="left")
# environment around the luminosity-weighted centre of the observed members
cent = pd.DataFrame(X, columns=["x", "y", "z3"]).assign(TRUE_GID=gal.TRUE_GID.values, w=gal.L.values)
for a in ["x", "y", "z3"]:
    cent[a] *= cent.w
cs = cent.groupby("TRUE_GID")[["x", "y", "z3", "w"]].sum()
cc = cs.loc[t.halo_id, ["x", "y", "z3"]].values / cs.loc[t.halo_id, "w"].values[:, None]
t["delta"] = environment(cc, t.z.values, t.halo_id.values)
t["edge"] = edge_dist(t.ra.values, t.dec.values, t.D.values)

# ---- selected groups and their failure class ----
gp = gal[gal.group_id >= 0].groupby("group_id").agg(Lobs=("L", "sum"), ra=("RA", "median"),
                                                     dec=("DEC", "median"), D=("D", "median"),
                                                     nhalos=("TRUE_GID", "nunique"))
s = G.merge(gp, left_on="group_id", right_index=True)
s = s[(s.n >= nmin) & (s.z_grp < zmax) & (s.M_sel >= 10**lm)].copy()
good = s.uniq & (s.M_best >= 10 ** (lm - 0.5))
s["cls"] = np.select([good, ~s.loose, ~s.uniq], ["ok", "blend", "fragment"], "lowmass")
s["frac_best"] = s.n_best / s.n
gc = pd.DataFrame(X, columns=["x", "y", "z3"]).assign(group_id=gal.group_id.values, w=gal.L.values)
for a in ["x", "y", "z3"]:
    gc[a] *= gc.w
gs = gc[gc.group_id >= 0].groupby("group_id")[["x", "y", "z3", "w"]].sum()
cg = gs.loc[s.group_id, ["x", "y", "z3"]].values / gs.loc[s.group_id, "w"].values[:, None]
s["delta"] = environment(cg, s.z_grp.values, s.best_halo.values)
s["edge"] = edge_dist(s.ra.values, s.dec.values, s.D.values)

print(f"{prefix}: N>={nmin}, logM>={lm}, z<{zmax}")
print(f"targets {len(t)}: completeness {np.mean(t.cls == 'ok'):.3f}")
print(t.cls.value_counts(normalize=True).round(3).to_string())
print(f"\nselected groups {len(s)}: purity {np.mean(s.cls == 'ok'):.3f}")
print(s.cls.value_counts(normalize=True).round(3).to_string())


def table(df, col, bins, label):
    b = pd.cut(df[col], bins)
    tab = pd.crosstab(b, df.cls, normalize="index").round(3)
    tab["N"] = b.value_counts().sort_index()
    print(f"\n{label} by {col}:")
    print(tab.to_string())


t["logM"] = np.log10(t.M200B)
t["logL"] = np.log10(t.Lobs)
s["logMsel"] = np.log10(s.M_sel)
s["logMtrue"] = np.log10(s.M_best)
s["logL"] = np.log10(s.Lobs)
for df, lab in [(t, "MISSED HALOS"), (s, "JUNK GROUPS")]:
    print("\n" + "=" * 30 + " " + lab)
    if lab.startswith("MISSED"):
        table(df, "logM", [13, 13.25, 13.5, 14, 14.5, 15.5], lab)
    else:
        table(df, "logMsel", [13, 13.25, 13.5, 14, 14.5, 16], lab)
        table(df, "logMtrue", [10, 12, 12.5, 13, 13.5, 14, 16], lab)
    table(df, "z" if lab.startswith("MISSED") else "z_grp", [0, 0.05, 0.1, 0.15, 0.2], lab)
    table(df, "n", [nmin - 1, 5, 7, 10, 20, 50, 10**5], lab)
    table(df, "logL", [-1, 0.5, 0.75, 1, 1.25, 1.5, 3], lab)
    table(df, "delta", [-1.01, 0, 1, 3, 10, 30, 1e4], lab)
    table(df, "edge", [0, 1, 2, 4, 1e4], lab)

print("\nmedians by class (missed halos):")
print(t.groupby("cls")[["logM", "z", "n", "logL", "delta", "edge", "n_grouped_frac", "rec_bij"]].median().round(2).to_string())
a = t[t.cls == "absorbed"]
if len(a):
    r = np.log10(a.M_owner / a.M200B)
    print(f"absorbed: owner more massive in {np.mean(r > 0):.2f}; median log mass ratio {np.median(r):.2f}")
print("\nmedians by class (junk groups):")
print(s.groupby("cls")[["logMsel", "logMtrue", "z_grp", "n", "frac_best", "nhalos", "logL", "delta", "edge"]].median().round(2).to_string())

# ---- ceilings ----
# (1) perfect mass for these groups: M_sel -> true mass of the majority halo
g2 = G[(G.n >= nmin) & (G.z_grp < zmax)]
sel = g2[g2.M_best >= 10**lm]
pur1 = np.mean(sel.uniq)
h2 = Hh[(Hh.M200B >= 10**lm) & (Hh.n >= nmin) & (Hh.z_halo < zmax)]
comp1 = np.mean(h2.rec & (h2.g_n >= min(nmin, 3)))
# (2) perfect grouping (true halos as groups) with the E3 mass from the observed members
coef = np.array(json.load(open(coef_file))["coef"]["E3"])
hh = hp[(hp.n_obs >= nmin) & (hp.z < zmax)].copy()
hh["M"] = h.set_index("halo_id").M200B.reindex(hh.index)
Lt = np.log10(hh.Lobs) + 0.4 * 20 - 0.4 * 5 * np.log10(H) - 10.5   # same units as mass_calib (logL - 10.5)
z, n = hh.z.clip(lower=0.005).values, hh.n_obs.values.astype(float)
Xd = np.column_stack([np.ones_like(Lt), Lt, Lt**2, z, z * Lt, z**2, np.zeros_like(Lt), np.ones_like(Lt),
                      1 / np.sqrt(n), np.log10(n)])
hh["lmE3"] = Xd @ coef
pur2 = np.mean(hh[hh.lmE3 >= lm].M >= 10 ** (lm - 0.5))
comp2 = np.mean(hh[hh.M >= 10**lm].lmE3 >= lm - 0.5)
sc = np.std(hh.lmE3 - np.log10(hh.M))
print(f"\nceiling, perfect mass with these groups:   purity {pur1:.3f}  completeness {comp1:.3f}")
print(f"ceiling, perfect grouping with E3 mass:    purity {pur2:.3f}  completeness {comp2:.3f}"
      f"  (E3 scatter on true halos {sc:.2f} dex)")
if outp:
    t.to_parquet(outp.replace(".parquet", "_halos.parquet"))
    s.to_parquet(outp.replace(".parquet", "_groups.parquet"))
