"""Write the pipeline configs of group-catalogue release v1.0 (complete BGS mocks, full sky, z < 0.4).

  python make_configs.py sahyadri WORK [NZDIR]     -> WORK/configs/{train_*,run_*}.yaml
  python make_configs.py abacus   WORK [NZDIR]

Training (mass calibration + ML) on a 1186 deg^2 patch (RA 100-140, Dec +-15, z < 0.4) of one mock,
scored on the same patch of another mock (held out). Every full-sky catalogue uses a model trained
on a different realisation:
  Sahyadri: model T_r3 (trained on r3 satnfw) -> r4, r5 (satnfw, satparticles); T_r4 -> r3
  Abacus:   model T_ab3000 -> ab3001..ab3012;                                  T_ab3001 -> ab3000
"""
import os
import sys

import yaml

FAM, W = sys.argv[1], sys.argv[2].rstrip("/")
NZ = sys.argv[3] if len(sys.argv) > 3 else None
VERSION = "v1.0"
PATCH = 1186.3          # deg^2 of RA 100-140, Dec +-15
COSMO = {"h": 0.6736, "omega_m": 0.3138}

if FAM == "sahyadri":
    models = {"r3": "r4", "r4": "r3"}                     # trained on -> held-out patch
    mocks = [f"r{r}_{s}" for r in (3, 4, 5) for s in ("satnfw", "satparticles")]
    use = lambda m: "r4" if m.startswith("r3") else "r3"
    patch = lambda t: f"{t}_satnfw"
    nzf = lambda t: f"{NZ}/nz_{t}_satnfw.csv"
else:
    models = {"ab3000": "ab3001", "ab3001": "ab3000"}
    mocks = [f"ab{p}" for p in (3000, 3001, 3002, 3003, 3004, 3005, 3007, 3009, 3011, 3012)]
    use = lambda m: "ab3001" if m == "ab3000" else "ab3000"
    patch = lambda t: t
    nzf = lambda t: f"{NZ}/nz_{t}.csv"

os.makedirs(f"{W}/configs", exist_ok=True)
common = {"cosmology": COSMO, "grouping": {"sample": "parent", "zeval": 0.4}}

for t, held in models.items():
    cfg = dict(common, workdir=f"{W}/train/T_{t}")
    cfg["target"] = {"file": f"{W}/regions/{patch(held)}_ra100-140_dec-15-15_z0.4.parquet",
                     "incompleteness": "none", "area_deg2": PATCH}
    cfg["training"] = [{"name": t, "file": f"{W}/regions/{patch(t)}_ra100-140_dec-15-15_z0.4.parquet",
                        "incompleteness": "none", "area_deg2": PATCH}]
    if NZ:   # full-sky n(z) of the parent mock: no cosmic variance of the patch
        cfg["target"]["nz"], cfg["training"][0]["nz"] = nzf(held), nzf(t)
    cfg["output"] = {"groups": f"{W}/train/T_{t}/heldout_{held}_groups.parquet",
                     "members": f"{W}/train/T_{t}/heldout_{held}_members.parquet"}
    yaml.safe_dump(cfg, open(f"{W}/configs/train_{t}.yaml", "w"), sort_keys=False)

for m in mocks:
    T = use(m)
    cfg = dict(common, workdir=f"{W}/runs/{m}")
    cfg["target"] = {"file": f"{W}/regions/{m}_fullsky_z0.4.parquet", "incompleteness": "none",
                     "area_deg2": 41252.96, "keep_columns": ["SOURCE_ROW"]}
    cfg["mass"] = {"coef": f"{W}/train/T_{T}/mass_calib.json"}
    cfg["ml"] = {"model": f"{W}/train/T_{T}/ml_model.joblib"}
    out = f"{W}/release/{VERSION}/{FAM}/{m}"
    cfg["output"] = {"groups": f"{out}/{m}_groups.parquet", "members": f"{out}/{m}_members.parquet"}
    cfg["release"] = {"version": VERSION, "family": FAM, "mock": m, "model": f"T_{T}"}
    yaml.safe_dump(cfg, open(f"{W}/configs/run_{m}.yaml", "w"), sort_keys=False)
print(f"configs -> {W}/configs: train {list(models)}, run {mocks}")
