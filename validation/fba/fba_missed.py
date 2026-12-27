"""Are the halos the group finder misses special? Failure modes, properties, overdensity and
small-scale clustering of missed against recovered halos, and of found groups against true halos.

    python fba_missed.py RUNDIR OUT.json [--nthreads 16] [--nrand 10]

RUNDIR is a pipeline run with its tables kept (target_final_halotable_*, _grouptable_*, _groups_*,
_ml_final, groups.parquet, target_region.parquet).

Truth sample T: halos with M200b >= 1e13 Msun/h, >= 5 member targets (parent) and z < 0.4.
Recovered (as the population completeness, ML mass + junk cut 0.4): the halo's best group has the
halo as its majority halo with >= 50 % of its members, >= 3 members, ML mass >= 10^12.5 and is
not junk-rejected (p_good >= 0.4, or ML mass < 10^13). Failure modes of the missed, in order:
  none      no group holds any of its targets (all isolated or below 2 members)
  merged    its best group belongs to another halo (blended into a neighbour)
  contam    its best group is dominated (< 50 %) by other galaxies
  small     its best group has < 3 members (fragmented / members lost)
  lowmass   ML mass < 10^12.5
  junk      rejected by the junk cut
Centres: halos at their central galaxy (CEN = 1; else the brightest member target), redshift-space
Z; groups at the catalogue centre (ra, dec, z).
Overdensity delta_R: all targets at their true redshift-space Z (the parent sample), in cylinders
of radius R = 2, 5, 10 Mpc/h and +-1000 km/s around the centre, the halo's own members excluded,
over the mean n(z) of the targets (footprint fraction from angular randoms in the cylinder).
Compared at fixed mass and redshift: the percentile of delta_R among T halos in the same
(log M: 0.25 dex, z: 0.04) cell; 0.5 = typical.
Clustering: centre-galaxy cross-correlation, Davis-Peebles xi = (DG / N_D) / (RG / N_R) - 1 with
centre randoms (angular randoms inside the footprint, redshifts drawn from the sample),
wp = 2 sum_pi xi dpi, rp 0.05-30 Mpc/h, pi < 40 Mpc/h. The recovered halos are also weighted to
the (log M, z) distribution of the missed (REC_w).
"""
import argparse
import glob
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

OM = 0.3138
RP = np.logspace(np.log10(0.05), np.log10(30), 16)
PIMAX = 40


def chi(z):
    zz = np.linspace(0, 0.7, 7001)
    e = 1 / np.sqrt(OM * (1 + zz) ** 3 + 1 - OM)
    c = np.concatenate([[0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(zz))]) * 2997.92458
    return np.interp(z, zz, c)


def Ez(z):
    return np.sqrt(OM * (1 + z) ** 3 + 1 - OM)


def unit(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


class Footprint:
    """occupied cells of an equal-area (RA, sin Dec) grid, from the target positions"""
    def __init__(self, ra, dec, cell_deg=0.25, nmin=3):
        self.nra = int(360 / cell_deg)
        self.nsd = int(2 / np.radians(cell_deg))
        k = self.cell(ra, dec)
        c = np.bincount(k, minlength=self.nra * self.nsd)
        self.occ = c >= nmin
        self.area_sr = self.occ.mean() * 4 * np.pi

    def cell(self, ra, dec):
        i = np.minimum((np.asarray(ra) % 360 / 360 * self.nra).astype(int), self.nra - 1)
        j = np.minimum(((np.sin(np.radians(dec)) + 1) / 2 * self.nsd).astype(int), self.nsd - 1)
        return j * self.nra + i

    def randoms(self, n, rng):
        out = []
        while sum(len(o) for o in out) < n:
            m = int(1.3 * n / max(self.occ.mean(), 1e-3))
            ra = rng.uniform(0, 360, m)
            dec = np.degrees(np.arcsin(rng.uniform(-1, 1, m)))
            k = self.occ[self.cell(ra, dec)]
            out.append(np.column_stack([ra[k], dec[k]]))
        r = np.concatenate(out)[:n]
        return r[:, 0], r[:, 1]


def overdensity(cen, gal, own_gid, gal_gid, fp, rand, radii, nbar):
    """delta_R for centres (ra, dec, z) excluding galaxies with gal_gid == own_gid"""
    zc = cen[2]
    dc = chi(zc)
    Xc = unit(cen[0], cen[1]) * dc[:, None]
    Xg = unit(gal[0], gal[1]) * chi(gal[2])[:, None]
    tg = cKDTree(Xg)
    ur = unit(*rand)
    tr = cKDTree(ur)
    sr_per_rand = fp.area_sr / len(rand[0])
    L = 10 * (1 + zc) / Ez(zc)                       # +-1000 km/s in comoving Mpc/h
    out = {}
    for R in radii:
        rad = np.sqrt(R ** 2 + L ** 2)
        lists = tg.query_ball_point(Xc, rad)
        n = np.zeros(len(zc))
        for i, idx in enumerate(lists):
            if not idx:
                continue
            idx = np.asarray(idx)
            d = Xg[idx] - Xc[i]
            los = d @ (Xc[i] / dc[i])
            rp2 = np.einsum("ij,ij->i", d, d) - los ** 2
            m = (rp2 < R ** 2) & (np.abs(los) < L[i]) & (gal_gid[idx] != own_gid[i])
            n[i] = m.sum()
        theta = R / dc                                   # radians
        nr = tr.query_ball_point(unit(cen[0], cen[1]), 2 * np.sin(theta / 2), return_length=True)
        fcov = np.clip(nr * sr_per_rand / (np.pi * theta ** 2), 0, 1.5)
        expct = nbar(zc) * np.pi * R ** 2 * 2 * L * fcov
        d = np.where(fcov > 0.5, n / np.maximum(expct, 1e-9) - 1, np.nan)
        out[R] = d
    return out


def pct_fixed(d, lm, z, ref):
    """percentile of d among the reference rows (boolean ref) in the same (logM, z) cell"""
    cell = np.floor((lm - 13) / 0.25).astype(int) * 100 + np.floor(z / 0.04).astype(int)
    p = np.full(len(d), np.nan)
    for c in np.unique(cell):
        m = cell == c
        r = m & ref & np.isfinite(d)
        if r.sum() < 10:
            continue
        s = np.sort(d[r])
        idx = np.flatnonzero(m & np.isfinite(d))
        p[idx] = np.searchsorted(s, d[idx], side="right") / len(s)
    return p


def wp_cross(cen, w, gal, rng, nrand, fp, nthreads):
    from Corrfunc.mocks import DDrppi_mocks
    n = len(cen[0])
    rr = fp.randoms(nrand * n, rng)
    j = rng.integers(0, n, nrand * n)
    rz = cen[2][j]
    rw = w[j]
    G = dict(RA2=gal[0], DEC2=gal[1], CZ2=chi(gal[2]), weights2=np.ones(len(gal[0])))

    def dd(ra, dec, z, ww):
        r = DDrppi_mocks(autocorr=0, cosmology=1, nthreads=nthreads, pimax=PIMAX, binfile=RP,
                         RA1=ra, DEC1=dec, CZ1=chi(z), weights1=ww, weight_type="pair_product",
                         is_comoving_dist=True, output_rpavg=False, **G)
        return (r["npairs"] * r["weightavg"]).reshape(len(RP) - 1, PIMAX)

    DG = dd(cen[0], cen[1], cen[2], w) / w.sum()
    RG = dd(rr[0], rr[1], rz, rw) / rw.sum()
    xi = DG / np.maximum(RG, 1e-12) - 1
    return 2 * xi.sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("out")
    ap.add_argument("--nthreads", type=int, default=16)
    ap.add_argument("--nrand", type=int, default=10)
    a = ap.parse_args()
    d = a.rundir.rstrip("/")
    rng = np.random.default_rng(1)
    reg = pq.read_table(f"{d}/target_region.parquet", columns=["RA", "DEC", "Z", "R_MAG_ABS", "TRUE_GID",
                                                              "HALO_MASS", "CEN", "OBS"]).to_pandas()
    reg = reg[reg.Z < 0.45].reset_index()      # 'index' = row in the region file
    H = pd.read_parquet(glob.glob(f"{d}/target_final_halotable_*.parquet")[0])
    G = pd.read_parquet(glob.glob(f"{d}/target_final_grouptable_*.parquet")[0])
    ml = pd.read_parquet(f"{d}/target_final_ml_final.parquet")
    cat = pd.read_parquet(f"{d}/groups.parquet")
    lml = np.log10(ml.set_index("group_id").M_ml)
    pg = ml.set_index("group_id").p_good

    # --- truth sample and recovery
    T = H[(H.M200B >= 1e13) & (H.n_par >= 5) & (H.z_halo < 0.4)].copy()
    bg = T.best_group
    T["lml"] = lml.reindex(bg).values
    T["pg"] = pg.reindex(bg).values
    acc = (T.pg >= 0.4) | (T.lml < 13)
    T["rec_ok"] = T.rec.fillna(False).astype(bool) & (T.g_n >= 3) & (T.lml >= 12.5) & acc
    mode = np.full(len(T), "rec", object)
    nog = bg.isna() | (bg < 0)
    merged = ~nog & T.g_best_halo.notna() & (T.g_best_halo != T.halo_id)
    contam = ~nog & ~merged & ~T.rec.fillna(False).astype(bool)
    small = ~nog & ~merged & ~contam & (T.g_n < 3)
    low = ~nog & ~merged & ~contam & ~small & (T.lml < 12.5)
    junk = ~nog & ~merged & ~contam & ~small & ~low & ~acc
    for name, m in [("junk", junk), ("lowmass", low), ("small", small), ("contam", contam),
                    ("merged", merged), ("none", nog)]:
        mode[m.values & ~T.rec_ok.values] = name
    T["mode"] = mode
    T["lm"] = np.log10(T.M200B)

    # --- per-halo properties from the targets
    g = reg[reg.TRUE_GID.isin(T.halo_id)]
    s = g.groupby("TRUE_GID").agg(n_obs=("OBS", "sum"), f_obs=("OBS", "mean"))
    cen = g[g.CEN == 1].groupby("TRUE_GID").first()
    bright = g.sort_values("R_MAG_ABS").groupby("TRUE_GID").first()
    c = bright[["RA", "DEC", "Z", "OBS"]].copy()
    c.loc[cen.index, ["RA", "DEC", "Z", "OBS"]] = cen[["RA", "DEC", "Z", "OBS"]].values
    c["cen_target"] = c.index.isin(cen.index)
    T = T.set_index("halo_id").join(s).join(c.rename(columns={"OBS": "cen_obs"}))
    T = T.reset_index()

    # --- overdensity
    fp = Footprint(reg.RA.values, reg.DEC.values)
    rand = fp.randoms(4_000_000, rng)
    ze = np.arange(0, 0.46, 0.01)
    nz = np.histogram(reg.Z, ze)[0]
    vol = fp.area_sr / 3 * (chi(ze[1:]) ** 3 - chi(ze[:-1]) ** 3)
    nb = nz / vol
    nbar = lambda z: np.interp(z, 0.5 * (ze[1:] + ze[:-1]), nb)
    dl = overdensity((T.RA.values, T.DEC.values, T.Z.values), (reg.RA.values, reg.DEC.values, reg.Z.values),
                     T.halo_id.values, reg.TRUE_GID.values, fp, rand, [2, 5, 10], nbar)
    allT = np.ones(len(T), bool)
    for R, v in dl.items():
        T[f"delta_{R}"] = v
        T[f"pct_{R}"] = pct_fixed(v, T.lm.values, T.Z.values, allT)

    res = {"run": d, "n_T": int(len(T)), "f_rec": float(T.rec_ok.mean()),
           "modes": T["mode"].value_counts(normalize=True).round(4).to_dict()}
    miss = ~T.rec_ok
    prop = {}
    for k in ["lm", "Z", "n_par", "n_obs", "f_obs", "cen_obs", "cen_target",
              "delta_2", "delta_5", "delta_10", "pct_2", "pct_5", "pct_10"]:
        v = T[k].astype(float)
        prop[k] = {"rec": float(np.nanmedian(v[~miss])), "miss": float(np.nanmedian(v[miss])),
                   **{m: float(np.nanmedian(v[T["mode"] == m])) for m in T["mode"].unique() if m != "rec"}}
        if k in ("cen_obs", "cen_target", "f_obs"):
            prop[k] = {kk: float(np.nanmean(T[k].astype(float)[sel])) for kk, sel in
                       [("rec", ~miss), ("miss", miss)] + [(m, T["mode"] == m) for m in T["mode"].unique() if m != "rec"]}
    res["median"] = prop
    # recovery fraction vs percentile of delta at fixed mass and z
    for R in (2, 5, 10):
        q = pd.cut(T[f"pct_{R}"], [0, 0.25, 0.5, 0.75, 1.0])
        res[f"frec_vs_pct_{R}"] = T.groupby(q, observed=True).rec_ok.mean().round(4).astype(float).tolist()
    # recovery vs observed fraction and central observed, at fixed mass
    q = pd.cut(T.f_obs, [0, 0.3, 0.45, 0.6, 0.75, 1.0], include_lowest=True)
    res["frec_vs_fobs"] = {str(k): round(float(v), 4) for k, v in T.groupby(q, observed=True).rec_ok.mean().items()}
    res["frec_vs_cenobs"] = {str(k): round(float(v), 4) for k, v in T.groupby("cen_obs").rec_ok.mean().items()}
    q = pd.cut(T.lm, [13, 13.25, 13.5, 14, 15.5])
    res["frec_vs_logm"] = {str(k): round(float(v), 4) for k, v in T.groupby(q, observed=True).rec_ok.mean().items()}
    q = pd.cut(T.Z, [0, 0.1, 0.2, 0.3, 0.4])
    res["frec_vs_z"] = {str(k): round(float(v), 4) for k, v in T.groupby(q, observed=True).rec_ok.mean().items()}

    # --- clustering
    galc = (reg.RA.values, reg.DEC.values, reg.Z.values)
    sel = cat[cat.selected & (cat.z < 0.4)]
    good = sel.true_primary.astype(bool) & (sel.true_logM >= 12.5)
    w_miss = np.ones(miss.sum())
    # weights of recovered halos to the missed (logM, z) distribution
    cell = np.floor((T.lm - 13) / 0.25).astype(int) * 100 + np.floor(T.Z / 0.04).astype(int)
    cm = cell[miss].value_counts()
    cr = cell[~miss].value_counts()
    w_rec = (cm.reindex(cell[~miss]).fillna(0).values / cr.reindex(cell[~miss]).values)
    samples = {
        "T": ((T.RA.values, T.DEC.values, T.Z.values), np.ones(len(T))),
        "REC": ((T.RA.values[~miss], T.DEC.values[~miss], T.Z.values[~miss]), np.ones((~miss).sum())),
        "MISS": ((T.RA.values[miss], T.DEC.values[miss], T.Z.values[miss]), w_miss),
        "REC_w": ((T.RA.values[~miss], T.DEC.values[~miss], T.Z.values[~miss]), w_rec),
        "SEL": ((sel.ra.values, sel.dec.values, sel.z.values), np.ones(len(sel))),
        "SEL_pure": ((sel.ra.values[good], sel.dec.values[good], sel.z.values[good]), np.ones(good.sum())),
        "SEL_junk": ((sel.ra.values[~good], sel.dec.values[~good], sel.z.values[~good]), np.ones((~good).sum())),
    }
    res["n"] = {k: int(len(v[1])) for k, v in samples.items()}
    res["rp"] = np.sqrt(RP[1:] * RP[:-1]).round(4).tolist()
    res["wp"] = {}
    for k, (cc, w) in samples.items():
        ok = w > 0
        res["wp"][k] = wp_cross(tuple(x[ok] for x in cc), w[ok].astype(float), galc, rng, a.nrand, fp,
                                a.nthreads).round(3).tolist()
        print(k, res["n"][k], res["wp"][k][:6], flush=True)
    T.drop(columns=[c for c in T.columns if T[c].dtype == object and c != "mode"]).to_parquet(
        a.out.replace(".json", "_halos.parquet"))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("n_T", "f_rec", "modes")}))


if __name__ == "__main__":
    main()
