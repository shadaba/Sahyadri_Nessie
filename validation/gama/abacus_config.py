"""Pipeline config for one AbacusSummit GAMA-like copy (abacus_all.sh): truth off, model T_ab3000.

    python abacus_config.py WORK COPY      (writes WORK/abacus_all/configs/run_COPY.yaml)
"""
import sys

import yaml

W, c = sys.argv[1].rstrip("/"), sys.argv[2]
A, n = f"{W}/abacus_all", c.rsplit("_g", 1)[0]
cfg = {"cosmology": {"h": 0.6736, "omega_m": 0.3138}, "grouping": {"sample": "parent", "zeval": 0.4},
       "workdir": f"{A}/runs/{c}",
       "target": {"file": f"{A}/mocks/{c}.parquet", "nz": f"{A}/mocks/{n}_nz.csv", "incompleteness": "none",
                  "truth": False, "area_deg2": 179.936},
       "mass": {"coef": f"{W}/train/T_ab3000/mass_calib.json"}, "ml": {"model": f"{W}/train/T_ab3000/ml_model.joblib"},
       "output": {"groups": f"{A}/out/{c}_groups.parquet", "members": f"{A}/out/{c}_members.parquet"},
       "release": {"version": "gama-v1", "family": "mock", "mock": c, "model": "T_ab3000"}}
yaml.safe_dump(cfg, open(f"{A}/configs/run_{c}.yaml", "w"), sort_keys=False)
