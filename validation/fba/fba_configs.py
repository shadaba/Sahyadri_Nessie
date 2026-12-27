"""Pipeline configs for group finding on the DESI DR1 fibre-assigned mocks (pawna).

    python fba_configs.py W [K=0] [KM=K] [VARIANTS=all]
KM: realisation whose retrained models are used (e.g. K=3 with the k0 models); VARIANTS: comma list
of run variants to write (training configs only when KM == K).
Sample tag from the environment, TAG: "" = BGS BRIGHT in the test box; "-bf" = BRIGHT + FAINT + FAINT_HIP
in the same box (n(z) from fba_nz_bf.py, photo-z calibration to r < 20.2). Tagged names: regions
<m><TAG>_k<K>, runs <m><TAG>_k<K>_<variant>, models T_fba<TAG>_<tr>_<variant>.

W/regions/<m>_k<K>.parquet are the region files (extract_region.py --fba): every BGS BRIGHT
target of the box, with OBS (observed in realisation K), P_SEL = N_GOODHW / 1024 and the truth.

Runs, per mock m and realisation K (workdir W/runs/<m>_k<K>_<variant>):
  full      every target with its own redshift (OBS hidden): the no-fibre-assignment reference
  obs       observed targets only
  nnz       every target; an unobserved one takes the redshift of its nearest observed target
            (no photo-z), linking lengths x llunobs = 0.5 (setting D)
  hybrid    FoF on the observed; unobserved targets attached to their neighbour's group
  nnzpz     nnz with photo-z-guided borrowing (simulated photo-z, sigma 0.013 (1+z), 2 % outliers)
  obsw      obs with 1/P_SEL-weighted richness and luminosity (n_sel = round(sum w))
  gaware    hybrid, but an unobserved target joins its neighbour's group only within the group's
            projected extent (attach=2, run_nessie.R)
  nnzlo, nnzpzlo  nnz / nnzpz with llunobs = 0.05: the pair linking length is the mean of the two
            galaxies' scales, so two unobserved targets (often sharing one borrowed redshift)
            practically never link, and an unobserved-observed pair links at about half length
  nnzpzhi   nnzpz with llunobs = 1 (unobserved targets link like observed ones)
  nnzpzhipess  nnzpzhi with a pessimistic photo-z (sigma 0.025 (1+z), 5 % outliers)
  nnzpzls, nnzpzhils  nnzpz / nnzpzhi with the real LS DR9 photo-z errors (empirical residuals)
  nnzpzhilsn1/n3      nnzpzhils with a 1 / 3 sigma photo-z match window; nnzpzmls: llunobs 0.75
  nnzpzhilsobj(15)    nnzpzhils with per-object photo-z errors (LS Z_PHOT_STD, drawn with the
                      residual in z x magnitude cells): window 2 (1.5) x the object's error
  nnzpzhilscor, nnzpzhilsobjcor  correlated photo-z errors (shared smooth part in z, r, colour),
                      global / per-object window
  nnzpzhilscorpip     nnzpzhilscor plus the PIP pair features (FBA_W bits kept; ml_postprocess.py)
  nnzpzhilscorzf(5)   nnzpzhilscor with redshift failures: an observed target fails with probability
                      rising linearly in r from 0.5 % (r = 16) to 3 % (r = 19.5; mean ~2 %), or
                      x2.5 (mean ~5 %, zf5); a failure becomes unobserved and keeps its photo-z
  nnzpzhilscormz      nnzpzhilscor with the absolute magnitude of an unobserved target taken at its
                      borrowed redshift (grouping.magz), as it must be for data
  nnzpzhilscormzsn    ... and the n(z) built from the catalogue itself (observed galaxies weighted
                      1 / P_SEL over the effective area AREA_EFF), as for data: the data recipe
These use the complete-mock models at r < 19.5 (bgs/r19.5/train/T_*; step 2, no retraining).
  *_rt      the same with mass calibration and ML retrained on a fibre-assigned mock (step 3):
            T_fba_<tr>_<variant> trained on mock tr (realisation K), scored on its held-out partner.
Model choice as before: r3 -> r4 models, r4/r5 -> r3 models, Abacus -> ab3000 models.
"""
import os
import sys

import yaml

W = sys.argv[1].rstrip("/")
K = int(sys.argv[2]) if len(sys.argv) > 2 else 0
KM = int(sys.argv[3]) if len(sys.argv) > 3 else K
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else None
TAG = os.environ.get("TAG", "")
B = "/user/shadab/gama_groups/bgs/r19.5"
AREA = 1191.0          # box RA 310-360, Dec -10..14 (95 % of it inside the DR1 footprint); only a
                       # label: the density comes from the full-sky n(z) files (also for -full)
MOCKS = ["r3_satnfw", "r3_satparticles", "r4_satnfw", "r4_satparticles", "r5_satnfw", "r5_satparticles",
         "ab3000", "ab3001", "ab3002"]
VARIANTS = {"full": {"sample": "parent"},
            "obs": {"sample": "obs"},
            "nnz": {"sample": "nnz", "zfill": "Z_NN", "llunobs": 0.5},
            "hybrid": {"sample": "hybrid", "zfill": "Z_NN", "attach": 1},
            "nnzpz": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 0.5},
            "obsw": {"sample": "obs", "weights": 1},
            "gaware": {"sample": "hybrid", "zfill": "Z_NN", "attach": 2, "attach_r": 1.0, "attach_min": 0.3},
            "nnzlo": {"sample": "nnz", "zfill": "Z_NN", "llunobs": 0.05},
            "nnzpzlo": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 0.05},
            "nnzpzhi": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhipess": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzls": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 0.5},
            "nnzpzhils": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilsn1": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilsn3": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzmls": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 0.75},
            "nnzpzhilsobj": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilsobj15": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilscor": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilsobjcor": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilscorpip": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilscorzf": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilscorzf5": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0},
            "nnzpzhilscormz": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0, "magz": True},
            "nnzpzhilscormzsn": {"sample": "nnz", "zfill": "Z_PZNN", "llunobs": 1.0, "magz": True}}
NSIG = {"nnzpzhilsn1": 1.0, "nnzpzhilsn3": 3.0,       # photo-z match window (default 2 sigma_match)
        "nnzpzhilsobj15": 1.5}
RETRAIN = ["obs", "nnz", "hybrid", "nnzpz", "obsw", "gaware", "nnzlo", "nnzpzlo", "nnzpzhi", "nnzpzhipess", "nnzpzls", "nnzpzhils", "nnzpzhilsn1", "nnzpzhilsn3", "nnzpzmls", "nnzpzhilsobj", "nnzpzhilsobj15", "nnzpzhilscor", "nnzpzhilsobjcor",
           "nnzpzhilscorpip", "nnzpzhilscorzf", "nnzpzhilscorzf5", "nnzpzhilscormz",
           "nnzpzhilscormzsn"]
PHOTOZ = {"model": "gaussian", "sigma": 0.013, "f_cat": 0.02, "catmax": 0.5}   # nnzpz* only
PHOTOZ_PESS = {"model": "gaussian", "sigma": 0.025, "f_cat": 0.05, "catmax": 0.5}   # *pess
# *ls: real Legacy Surveys DR9 (9.1) photo-z residuals of GAMA galaxies outside the photo-z training set,
# r_LS < 19.5 (photoz/ls_photoz_calib.py), resampled in 10 z_spec quantile bins; sigma_match = their NMAD
PHOTOZ_LS = {"model": "empirical", "file": "/user/shadab/photoz/ls91_gama_calib_r195_notrain.parquet",
             "zspec_col": "Z", "zphot_col": "Z_PHOT", "nbins": 10}
# *obj: residual and Z_PHOT_STD drawn jointly in z x r-magnitude cells; window nsig x per-object error
PHOTOZ_LS_OBJ = dict(PHOTOZ_LS, nmag=4, mag_col="R_LS", zerr_col="Z_PHOT_STD")
# *cor: correlated errors, shared smooth part mu(z, r, rest-frame g-r percentile) from the 200 nearest
# calibration galaxies (GAMA rest-frame g-r; mock G_R_REST, added with fba_addcol.py)
PHOTOZ_LS_COR = dict(PHOTOZ_LS_OBJ, file="/user/shadab/photoz/ls91_gama_calib_r195_notrain_gr.parquet",
                     systematic_k=200, colour_col="GR", colour_cat_col="G_R_REST")
common = {"cosmology": {"h": 0.6736, "omega_m": 0.3138},
          "incompleteness": {"photoz": {"model": "none"}},
          "environment": {"radii": []}}


def nz(m):
    if "bf" in TAG:
        return f"{W}/nz/{m}-bf_nz.csv"
    return f"{W}/nz/{m}_nz.csv" if m == "ab3002" else f"{B}/mocks/{m}_nz.csv"


AREA_EFF = 0.95 * AREA   # the part of the box inside the DR1 footprint


def cat(m, variant):
    c = {"file": f"{W}/regions/{m}{TAG}_k{K}.parquet", "nz": nz(m), "area_deg2": AREA,
         "keep_columns": ["TARGETID"] + ([f"FBA_W{i:02d}" for i in range(32)] if variant.endswith("pip") else [])}
    if variant.endswith("sn"):      # n(z) from the catalogue (pipeline.prepare), as for data
        c["nz"] = None
        c["area_deg2"] = AREA_EFF
    if variant == "full":           # hide the fibre assignment: every target keeps its redshift
        c["incompleteness"] = "none"
        c["columns"] = {"OBS_FBA": "OBS", "P_SEL_FBA": "P_SEL"}
    else:
        c["incompleteness"] = "columns"
    return c


def model_of(m):
    return "r4" if m.startswith("r3") else ("ab3000" if m.startswith("ab") else "r3")


def grouping(variant):
    return dict(VARIANTS[variant], zeval=0.4)


def faint(pz):
    """the BRIGHT + FAINT sample needs residuals of galaxies fainter than r = 19.5"""
    if "bf" not in TAG or pz.get("model") != "empirical":
        return pz
    f = pz["file"].replace("calib_r195_notrain", "calib_r202_notrain")
    return dict(pz, file=f)


def incompleteness(variant):
    out = _incompleteness(variant)
    out["photoz"] = faint(out["photoz"])
    return out


def _incompleteness(variant):
    if variant.endswith("pess"):
        return {"photoz": PHOTOZ_PESS}
    if "ls" in variant[5:]:
        b = {"nsig": NSIG[variant]} if variant in NSIG else {}
        pz = PHOTOZ_LS_COR if "cor" in variant else PHOTOZ_LS_OBJ
        if "obj" in variant:
            return {"photoz": pz, "borrowing": dict(b, window="object")}
        if "zf" in variant:
            f = 2.5 if variant.endswith("zf5") else 1.0
            return {"photoz": pz, "zfail": {"r_lo": 16.0, "p_lo": 0.005 * f, "r_hi": 19.5, "p_hi": 0.03 * f}}
        if "cor" in variant:
            return {"photoz": pz, **({"borrowing": b} if b else {})}
        return dict({"photoz": PHOTOZ_LS}, **({"borrowing": b} if b else {}))
    return {"photoz": PHOTOZ if variant.startswith("nnzpz") else {"model": "none"}}


os.makedirs(f"{W}/configs", exist_ok=True)
n = 0
# step 3 training: T_fba_<tr>_<variant>, trained on tr, scored on its partner
pairs = {"r3": ("r3_satnfw", "r4_satnfw"), "r4": ("r4_satnfw", "r3_satnfw"), "ab3000": ("ab3000", "ab3001")}
for t, (tr, held) in (pairs.items() if KM == K else []):
    for v in RETRAIN:
        if ONLY and v + "_rt" not in ONLY:
            continue
        wd = f"{W}/train/k{K}/T_fba{TAG}_{t}_{v}"
        cfg = dict(common, workdir=wd, grouping=grouping(v), incompleteness=incompleteness(v))
        cfg["target"] = cat(held, v)
        cfg["training"] = [dict(cat(tr, v), name=t)]
        cfg["output"] = {"groups": f"{wd}/heldout_{held}_groups.parquet", "members": f"{wd}/heldout_{held}_members.parquet"}
        yaml.safe_dump(cfg, open(f"{W}/configs/train{TAG}_k{K}_{t}_{v}.yaml", "w"), sort_keys=False)
        n += 1
for m in MOCKS:
    t = model_of(m)
    for v in list(VARIANTS) + [x + "_rt" for x in RETRAIN]:
        if ONLY and v not in ONLY:
            continue
        base = v.replace("_rt", "")
        T = f"{W}/train/k{KM}/T_fba{TAG}_{t}_{base}" if v.endswith("_rt") else f"{B}/train/T_{t}"
        name = f"{m}{TAG}_k{K}_{v}"
        wd = f"{W}/runs/{name}"
        cfg = dict(common, workdir=wd, grouping=grouping(base), incompleteness=incompleteness(base))
        cfg["target"] = cat(m, base)
        cfg["mass"] = {"coef": f"{T}/mass_calib.json"}
        cfg["ml"] = {"model": f"{T}/ml_model.joblib"}
        cfg["output"] = {"groups": f"{wd}/groups.parquet", "members": f"{wd}/members.parquet"}
        yaml.safe_dump(cfg, open(f"{W}/configs/run_{name}.yaml", "w"), sort_keys=False)
        n += 1
print(f"{n} configs -> {W}/configs")
