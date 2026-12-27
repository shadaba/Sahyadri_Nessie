"""Targeting incompleteness for a cut-sky catalogue: selection, photo-z and redshift borrowing.

A simple stand-in for full target assignment. Three independent pieces, each configurable
(the `incompleteness` block of the pipeline YAML, see docs/QUICKSTART.md):

1. Selection: which targets get a redshift. Every target counts its target neighbours within
   the fibre scale theta_f, NFIB = n_f. Models for the selection probability P_SEL:
     passes   p = min(1, K / (1 + n_f)) ** alpha, floored at pmin (K = effective passes)
     table    p(n_f) interpolated from a csv file with columns n_f, p
     python   any function "file.py:func" or "module:func", called as func(n_f, table, rng) -> p
     columns  P_SEL and OBS are already in the catalogue (real data, or an external assignment)
   For the first three, ONE realisation is drawn (independent Bernoulli): OBS = 1 if observed.
2. Photometric redshift Z_PHOT for every target. Models:
     gaussian   Z + sigma (1 + Z) N(0, 1); a fraction f_cat of catastrophic failures, drawn
                uniformly in [0, catmax]
     empirical  residuals (z_phot - z_spec) / (1 + z_spec) resampled, in quantile bins of z_spec,
                from a calibration file (csv or parquet) with columns zspec_col, zphot_col.
                Optional: nmag > 1 also bins in apparent magnitude (mag_col in the calibration
                file, mag_cat_col in the catalogue, default R_MAG_APP); zerr_col (e.g. the LS
                Z_PHOT_STD) is drawn jointly with the residual and written as Z_PHOT_ERR.
                systematic_k > 0: correlated errors. The residual is split into a smooth part
                mu(z, mag, colour percentile at fixed z), the median residual of the
                systematic_k nearest calibration galaxies in that space (colour_col in the
                calibration file, colour_cat_col in the catalogue, default G_R_REST), and the rest
                eps = res - mu; a catalogue galaxy gets mu at its own (z, mag, colour) plus an eps
                drawn as above, so similar galaxies (e.g. members of one group) share mu
     python     "file.py:func" or "module:func", called as func(z, table, rng) -> z_phot
     column     Z_PHOT is already in the catalogue (real data)
     none       no photo-z: Z_PZNN is then the plain nearest-neighbour redshift
3. Redshift borrowing for the unobserved targets:
     Z_NN, NN_IDX, SEP_NN        nearest observed target on the sky (redshift, 0-based row, arcsec)
     Z_PZNN, PZNN_IDX, PZ_MATCH  nearest observed target within theta (among the k nearest) whose
                                 redshift agrees with Z_PHOT to nsig * sigma_match * (1 + Z_PHOT)
                                 (window: global), or to nsig * max(Z_PHOT_ERR, err_floor) with the
                                 per-object photo-z error (window: object);
                                 if none, Z_PHOT itself (PZ_MATCH = 0, PZNN_IDX = -1)

The selection and the photo-z use separate random streams (seed, seed + 1000), so changing the
photo-z model leaves the observed set unchanged.

Command line (the pipeline driver, pipeline.py, calls process() with the YAML blocks instead):
  python make_collisions.py REGION.parquet OUT.parquet [--theta 55] [--passes 1] [--alpha 1]
         [--pmin 0.05] [--seed 1] [--pz-sigma 0.013] [--pz-cat 0.02] [--pz-nsig 2]
         [--pz-theta 180] [--pz-k 32]
"""
import argparse
import importlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def chord(theta_arcsec):
    return 2 * np.sin(np.radians(theta_arcsec / 3600.0) / 2)


def load_func(spec):
    """'path/to/file.py:func' or 'module.name:func'"""
    mod, fn = spec.rsplit(":", 1)
    if mod.endswith(".py"):
        import importlib.util
        sp = importlib.util.spec_from_file_location("user_model", mod)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return getattr(m, fn)
    return getattr(importlib.import_module(mod), fn)


def col(t, name):
    return t[name].to_numpy(zero_copy_only=False).astype(float)


def selection(t, xyz, cfg, rng):
    """n_f, P_SEL, OBS"""
    model = cfg.get("model", "passes")
    theta = float(cfg.get("theta_arcsec", 55.0))
    nf = cKDTree(xyz).query_ball_point(xyz, chord(theta), return_length=True, workers=-1) - 1
    if model == "columns":
        return nf, col(t, "P_SEL"), t["OBS"].to_numpy().astype(bool)
    if model == "passes":
        p = np.minimum(1.0, float(cfg.get("passes", 1)) / (1.0 + nf)) ** float(cfg.get("alpha", 1))
    elif model == "table":
        import pandas as pd
        tab = pd.read_csv(cfg["file"])
        p = np.interp(nf, tab.n_f.values, tab.p.values)
    elif model == "python":
        p = np.asarray(load_func(cfg["function"])(nf, t, rng), float)
    else:
        raise ValueError(f"unknown selection model {model}")
    p = np.clip(p, float(cfg.get("pmin", 0.05)), 1.0)
    return nf, p, rng.random(len(p)) < p


def systematic_part(cal, res, zs, z, t, cfg, k):
    """smooth photo-z residual mu(z, mag, colour percentile at fixed z): kNN median of the
    calibration residuals, for the calibration galaxies (excluding themselves) and the catalogue"""
    import pandas as pd
    zedges = np.quantile(zs, np.linspace(0, 1, 21))

    def feats(zv, mag, colour):
        zb = np.clip(np.digitize(zv, zedges) - 1, 0, 19)
        pct = pd.Series(colour).groupby(zb).rank(pct=True).values
        return np.c_[zv / 0.02, (mag - m0) / 0.5, pct / 0.1]

    mc = cal[cfg.get("mag_col", "R_LS")].values.astype(float)
    m0 = np.mean(mc)
    fc = feats(zs, mc, cal[cfg.get("colour_col", "GR")].values.astype(float))
    fm = feats(z, col(t, cfg.get("mag_cat_col", "R_MAG_APP")), col(t, cfg.get("colour_cat_col", "G_R_REST")))
    tree = cKDTree(fc)
    _, j = tree.query(fc, k=k + 1, workers=-1)
    mu_cal = np.median(res[j[:, 1:]], axis=1)
    mu = np.empty(len(z))
    for s0 in range(0, len(z), 100000):
        _, j = tree.query(fm[s0:s0 + 100000], k=k, workers=-1)
        mu[s0:s0 + 100000] = np.median(res[j], axis=1)
    print(f"photo-z systematic part (k={k}): rms {np.std(mu_cal):.4f} (calibration), {np.std(mu):.4f} (catalogue)")
    return mu_cal, mu


def calibration_nmad(cfg):
    """NMAD of (z_phot - z_spec) / (1 + z_spec) of an empirical calibration file: the match window
    sigma that the empirical model uses for the mocks"""
    import pandas as pd
    f = cfg["file"]
    cal = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
    zs = cal[cfg.get("zspec_col", "z_spec")].values.astype(float)
    res = (cal[cfg.get("zphot_col", "z_phot")].values - zs) / (1 + zs)
    return float(1.4826 * np.median(np.abs(res - np.median(res))))


def photoz(t, cfg, rng):
    """Z_PHOT (None for model none), the scatter used for the consistency test, and the
    per-object photo-z error Z_PHOT_ERR (None when the model has none)"""
    model = cfg.get("model", "gaussian")
    sig = float(cfg.get("sigma_match", cfg.get("sigma", 0.013)))
    zerr = None
    if model == "none":
        return None, sig, None
    if model == "column":
        return col(t, "Z_PHOT"), sig, (col(t, "Z_PHOT_ERR") if "Z_PHOT_ERR" in t.column_names else None)
    z = col(t, "Z")
    if model == "gaussian":
        zp = z + float(cfg.get("sigma", 0.013)) * (1 + z) * rng.standard_normal(len(z))
        cat = rng.random(len(z)) < float(cfg.get("f_cat", 0.02))
        zp[cat] = rng.uniform(0, float(cfg.get("catmax", 0.5)), cat.sum())
    elif model == "empirical":
        import pandas as pd
        f = cfg["file"]
        cal = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
        zs = cal[cfg.get("zspec_col", "z_spec")].values.astype(float)
        res = (cal[cfg.get("zphot_col", "z_phot")].values - zs) / (1 + zs)
        edges = np.quantile(zs, np.linspace(0, 1, int(cfg.get("nbins", 10)) + 1))
        nb = len(edges) - 1
        bc = np.clip(np.digitize(zs, edges) - 1, 0, nb - 1)
        bz = np.clip(np.digitize(z, edges) - 1, 0, nb - 1)
        nm = int(cfg.get("nmag", 1))
        if nm > 1:      # also condition on apparent magnitude
            mc = cal[cfg.get("mag_col", "R_LS")].values.astype(float)
            medges = np.quantile(mc, np.linspace(0, 1, nm + 1))
            mcat = col(t, cfg.get("mag_cat_col", "R_MAG_APP"))
            bc = bc * nm + np.clip(np.digitize(mc, medges) - 1, 0, nm - 1)
            bz = bz * nm + np.clip(np.digitize(mcat, medges) - 1, 0, nm - 1)
        ecol = cfg.get("zerr_col")
        ecal = cal[ecol].values.astype(float) if ecol else None
        nmad_tot = 1.4826 * np.median(np.abs(res - np.median(res)))   # before any split
        ksys = int(cfg.get("systematic_k", 0))
        mu = np.zeros_like(z)
        if ksys > 0:
            mu_cal, mu = systematic_part(cal, res, zs, z, t, cfg, ksys)
            res = res - mu_cal
        zp = np.empty_like(z)
        zerr = np.empty_like(z) if ecol else None
        for b in np.unique(bz):
            m = bz == b
            pool = np.flatnonzero(bc == b)
            if len(pool) == 0:              # empty magnitude cell: z bin only
                pool = np.flatnonzero(bc // nm == b // nm) if nm > 1 else np.arange(len(zs))
            j = rng.choice(pool, m.sum())
            zp[m] = z[m] + (1 + z[m]) * (mu[m] + res[j])
            if ecol:
                zerr[m] = ecal[j] * (1 + z[m]) / (1 + zs[j])
        if "sigma_match" not in cfg:     # robust (NMAD) scatter of the calibration sample
            sig = nmad_tot
    elif model == "python":
        zp = np.asarray(load_func(cfg["function"])(z, t, rng), float)
    else:
        raise ValueError(f"unknown photo-z model {model}")
    return np.clip(zp, 1e-3, None), sig, zerr


def borrowing(z, zp, obs, xyz, sig, cfg, zerr=None):
    """nearest observed neighbour, and the nearest one consistent with the photo-z"""
    n = len(obs)
    io = np.flatnonzero(obs)
    tob = cKDTree(xyz[io])
    d, j = tob.query(xyz, k=2, workers=-1)
    self_hit = io[j[:, 0]] == np.arange(n)
    jj = np.where(self_hit, j[:, 1], j[:, 0])
    dd = np.where(self_hit, d[:, 1], d[:, 0])
    out = {"Z_NN": z[io[jj]], "SEP_NN": np.degrees(2 * np.arcsin(dd / 2)) * 3600, "NN_IDX": io[jj]}
    if zp is None:
        out.update(Z_PZNN=out["Z_NN"], PZNN_IDX=out["NN_IDX"], PZ_MATCH=np.ones(n, bool))
        return out
    k, theta, nsig = int(cfg.get("k", 32)), float(cfg.get("theta_arcsec", 180)), float(cfg.get("nsig", 2))
    if cfg.get("window", "global") == "object":
        if zerr is None:
            raise ValueError("borrowing window: object needs a per-object photo-z error (zerr_col)")
        tol_all = nsig * np.maximum(zerr, float(cfg.get("err_floor", 0.005)))
    else:
        tol_all = nsig * sig * (1 + zp)
    idx = np.full(n, -1, np.int64)
    for s0 in range(0, n, 200000):
        sl = slice(s0, min(s0 + 200000, n))
        d, j = tob.query(xyz[sl], k=k, distance_upper_bound=chord(theta), workers=-1)
        ok = j < len(io)
        cand = np.where(ok, io[np.minimum(j, len(io) - 1)], -1)
        ok &= cand != np.arange(sl.start, sl.stop)[:, None]
        tol = tol_all[sl]
        ok &= np.abs(z[np.maximum(cand, 0)] - zp[sl, None]) < tol[:, None]
        first = np.argmax(ok, axis=1)
        has = ok[np.arange(len(first)), first]
        idx[sl] = np.where(has, cand[np.arange(len(first)), first], -1)
    match = idx >= 0
    out.update(Z_PZNN=np.where(match, z[np.maximum(idx, 0)], zp), PZNN_IDX=idx, PZ_MATCH=match)
    return out


def redshift_failures(t, obs, cfg, rng):
    """observed targets whose redshift fails: probability linear in apparent r from p_lo at r_lo to
    p_hi at r_hi (clipped outside). A failure becomes an unobserved target (keeps its photo-z)."""
    r = col(t, cfg.get("mag_col", "R_MAG_APP"))
    x = np.clip((r - cfg["r_lo"]) / (cfg["r_hi"] - cfg["r_lo"]), 0, 1)
    pf = cfg["p_lo"] + (cfg["p_hi"] - cfg["p_lo"]) * x
    fail = obs & (rng.random(len(obs)) < pf)
    print(f"redshift failures: {fail.sum()} of {obs.sum()} observed ({fail.sum() / max(obs.sum(), 1):.4f})")
    return fail


def process(t, sel_cfg, pz_cfg, borrow_cfg, seed=1, verbose=True, zfail=None):
    """add NFIB, P_SEL, OBS, Z_PHOT, Z_NN, SEP_NN, NN_IDX, Z_PZNN, PZNN_IDX, PZ_MATCH (and ZFAIL with
    zfail) to table t"""
    xyz = unit(col(t, "RA"), col(t, "DEC"))
    nf, p, obs = selection(t, xyz, sel_cfg, np.random.default_rng(seed))
    fail = None
    if zfail:
        fail = redshift_failures(t, obs, zfail, np.random.default_rng(seed + 2000))
        obs = obs & ~fail
    zp, sig, zerr = photoz(t, pz_cfg, np.random.default_rng(seed + 1000))
    z = col(t, "Z")                      # NaN allowed for unobserved targets of real data
    b = borrowing(z, zp, obs, xyz, sig, borrow_cfg, zerr)
    cols = {"NFIB": nf.astype("int32"), "P_SEL": p.astype("float32"), "OBS": obs.astype("int8"),
            "Z_NN": b["Z_NN"].astype("float32"), "SEP_NN": b["SEP_NN"].astype("float32"),
            "NN_IDX": b["NN_IDX"].astype("int64"), "Z_PZNN": b["Z_PZNN"].astype("float32"),
            "PZNN_IDX": b["PZNN_IDX"].astype("int64"), "PZ_MATCH": b["PZ_MATCH"].astype("int8")}
    if zp is not None:
        cols["Z_PHOT"] = zp.astype("float32")
    if zerr is not None:
        cols["Z_PHOT_ERR"] = zerr.astype("float32")
    if fail is not None:
        cols["ZFAIL"] = fail.astype("int8")
    for name, v in cols.items():
        if name in t.column_names:
            t = t.drop([name])
        t = t.append_column(name, pa.array(v))
    md = dict(t.schema.metadata or {})
    md[b"collisions"] = json.dumps(dict(selection=sel_cfg, photoz=pz_cfg, borrowing=borrow_cfg,
                                        seed=seed, sigma_match=sig, zfail=zfail), default=str).encode()
    t = t.replace_schema_metadata(md)
    if verbose:
        report(t, nf, obs, z, b)
    return t


def report(t, nf, obs, z, b):
    cen = t["CEN"].to_numpy().astype(bool) if "CEN" in t.column_names else None
    print(f"{len(obs)} targets: <n_f> = {nf.mean():.3f}, observed fraction {obs.mean():.3f}"
          + (f" (centrals {obs[cen].mean():.3f}, satellites {obs[~cen].mean():.3f})" if cen is not None else ""))
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 10**6)):
        m = (nf >= lo) & (nf < hi)
        if m.any():
            print(f"  n_f in [{lo},{hi}): frac {m.mean():.3f}, observed {obs[m].mean():.3f}")
    miss = ~obs
    if not miss.any():
        return
    pm = b["PZ_MATCH"][miss].astype(bool)
    print(f"  unobserved: median sep to nearest observed {np.median(b['SEP_NN'][miss]):.1f}\"; "
          f"photo-z-consistent neighbour for {pm.mean():.3f}")
    if np.isfinite(z[miss]).all():   # mocks: the true redshifts are known, check the borrowing
        dv = lambda zz: np.abs(zz[miss] - z[miss]) * 3e5 / (1 + z[miss])
        print(f"  |dv| < 500 km/s: nearest neighbour {(dv(b['Z_NN']) < 500).mean():.3f}, "
              f"photo-z-guided (matched) {(dv(b['Z_PZNN'])[pm] < 500).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("out")
    ap.add_argument("--theta", type=float, default=55.0, help="fibre scale, arcsec")
    ap.add_argument("--passes", type=float, default=1.0, help="K, effective number of passes")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--pmin", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pz-sigma", type=float, default=0.013, help="photo-z scatter / (1+z)")
    ap.add_argument("--pz-cat", type=float, default=0.02, help="catastrophic photo-z fraction")
    ap.add_argument("--pz-catmax", type=float, default=0.5)
    ap.add_argument("--pz-nsig", type=float, default=2.0)
    ap.add_argument("--pz-theta", type=float, default=180.0, help="arcsec")
    ap.add_argument("--pz-k", type=int, default=32)
    a = ap.parse_args()
    t = process(pq.read_table(a.region),
                dict(model="passes", theta_arcsec=a.theta, passes=a.passes, alpha=a.alpha, pmin=a.pmin),
                dict(model="gaussian", sigma=a.pz_sigma, f_cat=a.pz_cat, catmax=a.pz_catmax),
                dict(nsig=a.pz_nsig, theta_arcsec=a.pz_theta, k=a.pz_k), seed=a.seed)
    pq.write_table(t, a.out)


if __name__ == "__main__":
    main()
