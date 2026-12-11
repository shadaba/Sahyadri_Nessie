"""Pipeline configs for the GAMA comparison (GAMA II equatorial, r < 19.8, z < 0.4).

    python gama_configs.py WORK

WORK/mocks holds the GAMA-like mocks (gama_mocks.py), WORK/data the GAMA input (gama_prepare.py).
Models (trained on the 1186 deg^2 patch at r < 19.8, scored on the same patch of another mock):
  Sahyadri T_r3 (r3 satnfw; scored on r4), T_r4 (r4 satnfw; scored on r3)
  Abacus   T_ab3000 (scored on ab3001),     T_ab3001 (scored on ab3000)
Mock copies use a model from another realisation (as release v1.0): T_r3 for r4/r5, T_r4 for r3,
T_ab3000 for ab3001..3012, T_ab3001 for ab3000. GAMA is run with T_r3 (main) and T_ab3000.
"""
import glob
import os
import sys

import yaml

W = sys.argv[1].rstrip("/")
PATCH, GAMA_AREA = 1186.3, 179.936
COSMO = {"h": 0.6736, "omega_m": 0.3138}
common = {"cosmology": COSMO, "grouping": {"sample": "parent", "zeval": 0.4}}
os.makedirs(f"{W}/configs", exist_ok=True)

models = {"r3": ("r3_satnfw", "r4_satnfw"), "r4": ("r4_satnfw", "r3_satnfw"),
          "ab3000": ("ab3000", "ab3001"), "ab3001": ("ab3001", "ab3000")}
for t, (tr, held) in models.items():
    cfg = dict(common, workdir=f"{W}/train/T_{t}")
    cfg["target"] = {"file": f"{W}/mocks/{held}_train.parquet", "nz": f"{W}/mocks/{held}_nz.csv",
                     "incompleteness": "none", "area_deg2": PATCH}
    cfg["training"] = [{"name": t, "file": f"{W}/mocks/{tr}_train.parquet", "nz": f"{W}/mocks/{tr}_nz.csv",
                        "incompleteness": "none", "area_deg2": PATCH}]
    cfg["output"] = {"groups": f"{W}/train/T_{t}/heldout_{held}_groups.parquet",
                     "members": f"{W}/train/T_{t}/heldout_{held}_members.parquet"}
    yaml.safe_dump(cfg, open(f"{W}/configs/train_{t}.yaml", "w"), sort_keys=False)


def model_for(m):
    if m.startswith("r"):
        return "r4" if m.startswith("r3") else "r3"
    return "ab3001" if m == "ab3000" else "ab3000"


def run_cfg(name, target, T, out):
    cfg = dict(common, workdir=f"{W}/runs/{name}")
    cfg["target"] = target
    cfg["mass"] = {"coef": f"{W}/train/T_{T}/mass_calib.json"}
    cfg["ml"] = {"model": f"{W}/train/T_{T}/ml_model.joblib"}
    cfg["output"] = {"groups": f"{out}/{name}_groups.parquet", "members": f"{out}/{name}_members.parquet"}
    cfg["release"] = {"version": "gama-v1", "family": "gama" if name.startswith("gama") else "mock",
                      "mock": name, "model": f"T_{T}"}
    yaml.safe_dump(cfg, open(f"{W}/configs/run_{name}.yaml", "w"), sort_keys=False)


n = 0
for f in sorted(glob.glob(f"{W}/mocks/*_g[0-9][0-9].parquet")):
    name = os.path.basename(f)[:-8]
    m = name.rsplit("_g", 1)[0]
    run_cfg(name, {"file": f, "nz": f"{W}/mocks/{m}_nz.csv", "incompleteness": "none", "area_deg2": GAMA_AREA},
            model_for(m), f"{W}/out/mocks/{m}")
    n += 1
for T in ("r3", "ab3000"):
    tgt = {"file": f"{W}/data/gama_main.parquet", "nz": f"{W}/data/gama_nz.csv", "incompleteness": "none",
           "truth": False, "area_deg2": GAMA_AREA, "keep_columns": ["CATAID"]}
    run_cfg(f"gama_T{T}", tgt, T, f"{W}/out/gama")
    c = yaml.safe_load(open(f"{W}/configs/run_gama_T{T}.yaml"))
    c["environment"] = {"randoms": f"{W}/data/gama_randoms.parquet"}
    yaml.safe_dump(c, open(f"{W}/configs/run_gama_T{T}.yaml", "w"), sort_keys=False)
print(f"configs -> {W}/configs: train {list(models)}, {n} mock copies, GAMA with T_r3 and T_ab3000")
