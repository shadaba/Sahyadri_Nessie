"""Pipeline configs for the DESI-BGS-depth gravitational-redshift forecast.

    python bgs_configs.py W            (W = depth directory, e.g. .../gama_groups/bgs/r20.175)
    python bgs_configs.py W abNNNN     (one Abacus phase copy, as abacus_config.py)

Same set-up as gama_configs.py (GAMA footprint, z < 0.4, models trained on the 1186 deg^2 patch), but
everything is at the magnitude limit of W's mocks:
  T_r3 (r3 satnfw, scored on r4), T_r4 (r4 satnfw, scored on r3), T_ab3000 (ab3000, scored on ab3001).
Sahyadri copies use T_r4 for r3 and T_r3 for r4/r5; Abacus copies (covariance, truth off) use T_ab3000.
"""
import glob
import os
import sys

import yaml

W = sys.argv[1].rstrip("/")
PATCH, AREA = 1186.3, 179.936
common = {"cosmology": {"h": 0.6736, "omega_m": 0.3138}, "grouping": {"sample": "parent", "zeval": 0.4}}
os.makedirs(f"{W}/configs", exist_ok=True)


def run_cfg(name, target, T, out):
    cfg = dict(common, workdir=f"{W}/runs/{name}")
    cfg["target"] = target
    cfg["mass"] = {"coef": f"{W}/train/T_{T}/mass_calib.json"}
    cfg["ml"] = {"model": f"{W}/train/T_{T}/ml_model.joblib"}
    cfg["output"] = {"groups": f"{out}/{name}_groups.parquet", "members": f"{out}/{name}_members.parquet"}
    cfg["release"] = {"version": "bgs-gravz", "family": "mock", "mock": name, "model": f"T_{T}"}
    yaml.safe_dump(cfg, open(f"{W}/configs/run_{name}.yaml", "w"), sort_keys=False)


if len(sys.argv) > 2:                                  # one Abacus copy
    c = sys.argv[2] + "_g00"
    run_cfg(c, {"file": f"{W}/abacus/mocks/{c}.parquet", "nz": f"{W}/abacus/mocks/{sys.argv[2]}_nz.csv",
                "incompleteness": "none", "truth": False, "area_deg2": AREA}, "ab3000", f"{W}/abacus/out")
    sys.exit()

models = {"r3": ("r3_satnfw", "r4_satnfw"), "r4": ("r4_satnfw", "r3_satnfw"), "ab3000": ("ab3000", "ab3001")}
for t, (tr, held) in models.items():
    cfg = dict(common, workdir=f"{W}/train/T_{t}")
    cfg["target"] = {"file": f"{W}/mocks/{held}_train.parquet", "nz": f"{W}/mocks/{held}_nz.csv",
                     "incompleteness": "none", "area_deg2": PATCH}
    cfg["training"] = [{"name": t, "file": f"{W}/mocks/{tr}_train.parquet", "nz": f"{W}/mocks/{tr}_nz.csv",
                        "incompleteness": "none", "area_deg2": PATCH}]
    cfg["output"] = {"groups": f"{W}/train/T_{t}/heldout_{held}_groups.parquet",
                     "members": f"{W}/train/T_{t}/heldout_{held}_members.parquet"}
    yaml.safe_dump(cfg, open(f"{W}/configs/train_{t}.yaml", "w"), sort_keys=False)
n = 0
for f in sorted(glob.glob(f"{W}/mocks/r*_g[0-9][0-9].parquet")):
    name = os.path.basename(f)[:-8]
    m = name.rsplit("_g", 1)[0]
    run_cfg(name, {"file": f, "nz": f"{W}/mocks/{m}_nz.csv", "incompleteness": "none", "area_deg2": AREA},
            "r4" if m.startswith("r3") else "r3", f"{W}/out/mocks/{m}")
    n += 1
print(f"configs -> {W}/configs: train {list(models)}, {n} Sahyadri copies")
