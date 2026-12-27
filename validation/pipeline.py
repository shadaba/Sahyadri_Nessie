"""Group finding with Nessie from one YAML config: mocks (scored) or real data (catalogue).

  python validation/pipeline.py CONFIG.yaml [--steps prepare,calibrate,train,run] [--dry-run]

Steps (all by default, in this order):
  prepare    standardise every catalogue (column names, cuts, magnitude convention, true-group
             id), add the targeting incompleteness (simulated for mocks, read for data), selection
             probabilities, photo-z and borrowed redshifts (make_collisions.py), and the n(z)
  calibrate  (mass.coef: calibrate) group the training mocks with the starting E3 mass and refit
             the E3 coefficients on them (mass_calib.py)
  train      (ml.model: train) group the training mocks with the calibrated mass and train the ML
             mass and junk classifier (ml_postprocess.py)
  run        group the target catalogue (with truth also the population purity / completeness
             and the ML scores) and write the final catalogues (catalogue.py, format 1.0): one row
             per group (output.groups) with masses, ML junk score, properties and the
             redshift-space overdensity at environment.radii, and one row per target
             (output.members) with its group, the redshift used and where it came from

Everything lands in `workdir`; see docs/QUICKSTART.md and validation/configs/*.yaml.
"""
import argparse
import copy
import glob
import json
import os
import shlex
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_collisions  # noqa: E402

FULL_SKY_DEG2 = 41252.96

DEFAULTS = {
    "workdir": "nessie_run",
    "rscript": "Rscript",
    "python": sys.executable,
    "cosmology": {"h": 0.6736, "omega_m": 0.3138},
    "incompleteness": {
        "selection": {"model": "passes", "theta_arcsec": 55, "passes": 2, "alpha": 1, "pmin": 0.05},
        "photoz": {"model": "gaussian", "sigma": 0.013, "f_cat": 0.02, "catmax": 0.5},
        "borrowing": {"nsig": 2, "theta_arcsec": 180, "k": 32},
        "seed": 1,
    },
    "grouping": {   # setting D of the validation notes, photo-z-guided borrowing
        "sample": "nnz", "zfill": "Z_PZNN", "b0": 0.04, "r0": 35, "nu": 0.3, "dens": [4, 15],
        "eta": 0.2, "refine": [0.6, 2.5], "refine_minlogm": 13, "llunobs": 0.5, "llnomatch": 1,
        "comp": "none", "weights": 0, "attach": 0, "attach_r": 1, "attach_min": 0.3, "zeval": 0.2,
        "magz": False,   # True: absolute magnitude of an unobserved target at the redshift used
    },
    "mass": {"coef": "calibrate", "start": os.path.join(HERE, "models", "mass_calib_sahyadri_r3.json")},
    "ml": {"model": "train", "cut": 0.4, "nmin": 5, "logm": 13.0},
    "environment": {   # redshift-space overdensity around groups (catalogue.py, environment.py)
        "radii": [2, 5, 10], "shape": "cylinder", "los_kms": 1000.0, "tracer": "observed",
        "absmag_max": None, "zmin": None, "zmax": None, "smooth_mpc": 30, "nmc": 256, "fmin": 0.5,
        "cell_deg": 0.2, "box": None, "randoms": None,
        "percentile": True, "nref": 100000, "nref_bin": 2000,     # pct_R at fixed redshift
        "bias_correct": [10], "bias_zref": 0.1, "nrand": 100000,  # delta_bc_R
        "members": False,
    },
    "output": {"extended": False},
}

STD = ["RA", "DEC", "Z", "R_MAG_ABS", "Z_COSMO", "TRUE_GID", "HALO_MASS", "HALO_ID", "REPLICA", "CEN",
       "OBS", "P_SEL", "Z_PHOT", "Z_PHOT_ERR", "R_MAG_APP", "G_R_REST", "SOURCE_ROW", "Z_MAG"]


def lum_dist(z, om):
    """luminosity distance in Mpc/h, flat LCDM"""
    zg = np.linspace(0, 1.0, 4001)
    e = 1 / np.sqrt(om * (1 + zg) ** 3 + 1 - om)
    chi = np.concatenate([[0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(zg))]) * 2997.92458
    return (1 + z) * np.interp(z, zg, chi)


def magnitude_at_zused(t, cfg, name):
    """grouping.magz: R_MAG_ABS of unobserved targets moved from the redshift it was computed at
    (Z_MAG, default Z: the true redshift in mocks) to the redshift the grouping uses (zfill), by the
    change of distance modulus (k-correction difference neglected). The input is kept as
    R_MAG_ABS_IN."""
    g = cfg["grouping"]
    if not g.get("magz") or g["sample"] in ("parent", "obs") or "OBS" not in t.column_names:
        return t
    obs = t["OBS"].to_numpy().astype(bool)
    zmag = t["Z_MAG" if "Z_MAG" in t.column_names else "Z"].to_numpy(zero_copy_only=False).astype(float)
    zuse = t[g["zfill"]].to_numpy(zero_copy_only=False).astype(float)
    m = t["R_MAG_ABS"].to_numpy(zero_copy_only=False).astype(float)
    u = ~obs
    if not np.all(np.isfinite(zmag[u])):
        sys.exit(f"{name}: grouping.magz needs the redshift R_MAG_ABS was computed at for every "
                 f"unobserved target (column Z_MAG, e.g. the photo-z)")
    om = cfg["cosmology"]["omega_m"]
    new = m.copy()
    zu = np.clip(zuse[u], 1e-4, None)
    new[u] = m[u] + 5 * np.log10(lum_dist(np.clip(zmag[u], 1e-4, None), om) / lum_dist(zu, om))
    print(f"{name}: magz: {u.sum()} unobserved targets, |dM| median {np.median(np.abs(new[u] - m[u])):.3f}, "
          f"90% {np.percentile(np.abs(new[u] - m[u]), 90):.3f} mag")
    t = t.append_column("R_MAG_ABS_IN", pa.array(m.astype("float32")))
    return t.set_column(t.column_names.index("R_MAG_ABS"), "R_MAG_ABS", pa.array(new.astype("float32")))


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def sh(cmd, dry, log=None):
    print("+ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry:
        return
    if log:
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(open(log).read()[-3000:])
    else:
        r = subprocess.run(cmd)
    if r.returncode:
        sys.exit(f"command failed ({r.returncode})")


# ---------------------------------------------------------------- prepare
def read_table(path):
    if path.endswith(".parquet"):
        return pq.read_table(path)
    if path.endswith((".csv", ".txt")):
        import pyarrow.csv as pcsv
        return pcsv.read_csv(path)
    if path.endswith((".fits", ".fit", ".fits.gz")):
        from astropy.table import Table
        return pa.Table.from_pandas(Table.read(path).to_pandas())
    sys.exit(f"unknown file type: {path}")


def prepare(name, c, cfg, seed, dry):
    wd = cfg["workdir"]
    out, nzf = f"{wd}/{name}_region.parquet", f"{wd}/{name}_nz.csv"
    if dry:
        print(f"prepare {name}: {c['file']} -> {out}, {nzf}")
        return out, nzf
    t = read_table(c["file"])
    for std, src in (c.get("columns") or {}).items():          # standard name: file column
        if src in t.column_names and src != std:
            t = t.rename_columns([std if n == src else n for n in t.column_names])
    keep = [n for n in dict.fromkeys(STD + list(c.get("keep_columns") or [])) if n in t.column_names]
    t = t.select(keep)
    for n in ("RA", "DEC", "Z", "R_MAG_ABS"):
        if n not in t.column_names:
            sys.exit(f"{name}: column {n} missing (map it under columns:)")
    cut = c.get("cut") or {}
    m = None
    for key, colname in (("ra", "RA"), ("dec", "DEC"), ("z", "Z")):
        if key in cut:
            lo, hi = cut[key]
            x = t[colname]
            mk = pc.and_(pc.greater_equal(x, lo), pc.less(x, hi))
            if colname == "Z" and "OBS" in t.column_names:      # keep unobserved targets (no z)
                mk = pc.or_kleene(mk, pc.equal(t["OBS"], 0))
            m = mk if m is None else pc.and_(m, mk)
    if m is not None:
        t = t.filter(pc.fill_null(m, False))
    if c.get("absmag_convention", "M-5logh") == "M":           # pipeline works in M - 5 log10 h
        h = cfg["cosmology"]["h"]
        t = t.set_column(t.column_names.index("R_MAG_ABS"), "R_MAG_ABS",
                         pc.subtract(t["R_MAG_ABS"], 5 * np.log10(h)))
    truth = c.get("truth", "TRUE_GID" in t.column_names or "HALO_ID" in t.column_names)
    if truth and "TRUE_GID" not in t.column_names:
        if "HALO_ID" not in t.column_names or "HALO_MASS" not in t.column_names:
            sys.exit(f"{name}: truth needs TRUE_GID (or HALO_ID) and HALO_MASS")
        key = [t["HALO_ID"].to_numpy().astype(np.int64)]
        if "REPLICA" in t.column_names:
            key.append(t["REPLICA"].to_numpy().astype(np.int64))
        _, gid = np.unique(np.stack(key, 1), axis=0, return_inverse=True)
        t = t.append_column("TRUE_GID", pa.array(gid.ravel().astype(np.int64)))
    if not truth:
        t = t.select([n for n in t.column_names if n not in ("TRUE_GID", "HALO_MASS")])

    inc = merge(cfg["incompleteness"], c.get("incompleteness_override") or {})
    mode = c.get("incompleteness", "simulate" if truth else "columns")
    if mode != "none":
        sel = dict(inc["selection"])
        pz = dict(inc["photoz"])
        if mode == "columns":
            sel["model"] = "columns"
            if "Z_PHOT" in t.column_names and pz.get("model") != "none":
                if pz.get("model") == "empirical" and "sigma_match" not in pz:
                    # the same match window as the training mocks: NMAD of the calibration sample
                    pz["sigma_match"] = make_collisions.calibration_nmad(pz)
                    print(f"{name}: photo-z match window sigma = {pz['sigma_match']:.4f} (calibration NMAD)")
                pz["model"] = "column"
        print(f"{name}: incompleteness {mode} (selection {sel['model']}, photo-z {pz.get('model')})")
        t = make_collisions.process(t, sel, pz, inc["borrowing"], seed=seed,
                                    zfail=inc.get("zfail"))
        t = magnitude_at_zused(t, cfg, name)

    area = c.get("area_deg2")
    if area is None:
        if "ra" in cut and "dec" in cut:
            r0, r1 = np.radians(cut["ra"])
            s0, s1 = np.sin(np.radians(cut["dec"]))
            area = (r1 - r0) * (s1 - s0) * (180 / np.pi) ** 2
        else:
            sys.exit(f"{name}: give area_deg2 (the survey footprint area)")
    meta = {"source": c["file"], "area_deg2": area, "frac_area": area / FULL_SKY_DEG2,
            "n_gal": t.num_rows, "truth": bool(truth)}
    md = dict(t.schema.metadata or {})
    md[b"region"] = json.dumps(meta).encode()
    pq.write_table(t.replace_schema_metadata(md), out)

    # n(z) of the targets: observed galaxies weighted by 1 / P_SEL when there is a selection
    if c.get("nz"):
        nzf = c["nz"]
    else:
        z = t["Z"].to_numpy(zero_copy_only=False).astype(float)
        w = np.ones_like(z)
        if "OBS" in t.column_names:
            obs = t["OBS"].to_numpy().astype(bool)
            w = np.where(obs, 1 / np.clip(t["P_SEL"].to_numpy().astype(float), 0.05, 1), 0)
        ok = np.isfinite(z)
        edges = np.arange(0, max(0.6, np.nanmax(z) + 0.01), 0.001)
        n = np.histogram(z[ok], edges, weights=w[ok])[0]
        np.savetxt(nzf, np.column_stack([edges[:-1], edges[1:], n, np.full(len(n), meta["frac_area"])]),
                   delimiter=",", header="z_lo,z_hi,n_gal,frac_area", comments="", fmt="%.6g")
    print(f"{name}: {t.num_rows} rows, {area:.1f} deg2, truth={truth} -> {out}")
    return out, nzf


# ---------------------------------------------------------------- run
def r_args(cfg, region, nz, coef, out, tables=True):
    g = cfg["grouping"]
    a = [f"region={region}", f"nz={nz}", f"out={out}", f"masscoef={coef}",
         f"h={cfg['cosmology']['h']}", f"om={cfg['cosmology']['omega_m']}",
         f"tables={1 if tables else 0}"]
    for k in ("sample", "zfill", "b0", "r0", "nu", "eta", "refine_minlogm", "llunobs", "llnomatch",
              "comp", "weights", "attach", "attach_r", "attach_min", "zeval"):
        if k in g and g[k] is not None:
            a.append(f"{k}={g[k]}")
    for k in ("dens", "refine"):
        if g.get(k):
            a.append(f"{k}={','.join(str(x) for x in g[k])}")
    return a


def group(cfg, name, region, nz, coef, tag, dry):
    out = f"{cfg['workdir']}/{name}_{tag}"
    for f in glob.glob(out + "_*"):
        os.remove(f)
    args = r_args(cfg, region, nz, coef, out)
    if not dry and "OBS" not in pq.read_schema(region).names:   # complete catalogue
        args = [x for x in args if not x.startswith("sample=")] + ["sample=parent"]
    sh([cfg["rscript"], os.path.join(HERE, "run_nessie.R")] + args, dry, log=f"{out}.log")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--steps", default="prepare,calibrate,train,run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = merge(DEFAULTS, yaml.safe_load(open(a.config)))
    steps, dry = a.steps.split(","), a.dry_run
    wd = cfg["workdir"]
    os.makedirs(wd, exist_ok=True)
    os.environ["NESSIE_ZMAX"] = str(cfg["grouping"]["zeval"])     # ML training / scoring range
    yaml.safe_dump(cfg, open(f"{wd}/config_used.yaml", "w"), sort_keys=False)

    target = cfg["target"]
    training = cfg.get("training") or []
    seed = int(cfg["incompleteness"].get("seed", 1))
    cats = {"target": (target, seed)}
    for i, tr in enumerate(training):    # every mock gets its own selection draw
        cats[tr.get("name", f"train{i}")] = (tr, seed + 1 + i)
    prepared = {}
    for name, (c, s) in cats.items():
        if "prepare" in steps:
            prepared[name] = prepare(name, c, cfg, s, dry)
        else:
            prepared[name] = (f"{wd}/{name}_region.parquet", c.get("nz") or f"{wd}/{name}_nz.csv")
    tnames = [n for n in cats if n != "target"]

    coef = cfg["mass"]["coef"]
    if coef == "calibrate":
        coef = f"{wd}/mass_calib.json"
        if "calibrate" in steps:
            if not tnames:
                sys.exit("mass.coef: calibrate needs at least one training mock (with truth)")
            pre = [group(cfg, n, *prepared[n], cfg["mass"]["start"], "start", dry) for n in tnames]
            test = ",".join(pre[1:] or pre[:1])
            sh([cfg["python"], os.path.join(HERE, "mass_calib.py"), pre[0], test,
                str(cfg["grouping"]["zeval"]), coef], dry, log=f"{wd}/mass_calib.log")

    model = cfg["ml"]["model"]
    if model == "train":
        model = f"{wd}/ml_model.joblib"
        if "train" in steps:
            if not tnames:
                sys.exit("ml.model: train needs a training mock (with truth)")
            n0 = tnames[0]
            pre = group(cfg, n0, *prepared[n0], coef, "cal", dry)
            sh([cfg["python"], os.path.join(HERE, "ml_postprocess.py"), "train", prepared[n0][0], pre, model],
               dry, log=f"{wd}/ml_train.log")

    if "run" in steps:
        region, nz = prepared["target"]
        pre = group(cfg, "target", region, nz, coef, "final", dry)
        truth = dry or json.loads(pq.read_schema(region).metadata[b"region"])["truth"]
        mlg = None
        if model and model != "none":
            if truth:
                sh([cfg["python"], os.path.join(HERE, "ml_postprocess.py"), "apply", model,
                    f"{region}:{pre}", str(cfg["ml"]["cut"]), "final"], dry, log=f"{wd}/target_scores.log")
            mlg = f"{pre}_mlgroups.parquet"
            sh([cfg["python"], os.path.join(HERE, "ml_postprocess.py"), "predict", model, region, pre, mlg,
                str(cfg["ml"]["cut"]), str(cfg["ml"]["nmin"]), str(cfg["ml"]["logm"])], dry)
        if dry:
            print(f"catalogue: {pre} -> {cfg['output'].get('groups')}, {cfg['output'].get('members')}")
        else:
            import catalogue
            catalogue.finalize(cfg, region, pre, mlg)
            if truth:
                print(f"population metrics -> {pre}_metrics.csv")


if __name__ == "__main__":
    main()
