"""Validate the environment columns on a collided mock.

  python env_check.py CONFIG_USED.yaml REGION GROUPS_FINAL.parquet MEMBERS_FINAL.parquet

1. Observed tracer (own spec-z, 1/P_SEL) and all targets at z_used against the complete-sample
   truth (parent: every target at its true redshift-space z) at the same group centres, for the
   configured aperture (cylinder by default) and for spheres.
2. Redshift dependence: median delta_ex_R, its bias-corrected version and the percentile for
   groups at fixed true halo mass in redshift bins (a tracer-independent environment measure
   should not drift with z, apart from the slow growth of structure).
3. Bias correction against a volume-limited tracer (complete sample, M_r - 5 log h < absmag_vl,
   z < zmax_vl): the slope of delta_bc against delta_VL should not depend on z.
"""
import copy
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

import environment as envm

cfg = yaml.safe_load(open(sys.argv[1]))
region, gfile, mfile = sys.argv[2:5]
e0 = cfg["environment"]
om = cfg["cosmology"]["omega_m"]
radii = [float(r) for r in e0["radii"]]
gal = pq.read_table(region, columns=["RA", "DEC", "Z", "R_MAG_ABS", "OBS", "P_SEL"]).to_pandas()
mem = pd.read_parquet(mfile, columns=["row_idx", "group_id", "z_used"])
gal["z_used"] = np.nan
gal.loc[mem.row_idx.values, "z_used"] = mem.z_used.values
lab = -(np.arange(len(gal), dtype=np.int64) + 2)
ing = mem.group_id.values >= 0
lab[mem.row_idx.values[ing]] = mem.group_id.values[ing]
G = pd.read_parquet(gfile)
cen = (G.ra.values, G.dec.values, G.z.values, G.group_id.values)
sel = (G.n_mem >= 5).values


def run(**kw):
    e = copy.deepcopy(e0)
    e.update(kw)
    return envm.measure(gal, lab, cen, e, om, verbose=False)


def compare(res, ref, title):
    print(title)
    for R in radii:
        k = f"delta_ex_{R:g}"
        a, b = res[k][sel], ref[k][sel]
        ok = np.isfinite(a) & np.isfinite(b) & (a > -1) & (b > -1)
        la, lb = np.log10(1 + a[ok]), np.log10(1 + b[ok])
        print(f"  {k:12s} r={np.corrcoef(la, lb)[0, 1]:.3f}  rms={np.std(la - lb):.3f} dex  "
              f"offset={np.median(la - lb):+.3f}  (truth median 1+d = {np.median(1 + b[ok]):.2f})")


shape = e0.get("shape", "cylinder")
out = {}
for tr in ("parent", "observed", "all"):
    out[tr], info = run(tracer=tr, bias_correct=[10] if tr != "all" else [])
    if tr == "observed":
        absmag_vl = info["bias_ref"]["absmag_max"]
    for t in info.get("bias", []):
        print(f"{tr}: b(z)/b({t['z_ref']}) R={t['R']:g}: " + " ".join(
            f"{z:.3f}:{b:.2f}+-{er:.2f}/{f:.2f}" for z, b, er, f in
            zip(t["z"], t["b_rel_measured"], t["b_rel_err"], t["b_rel_fit"])))
print(f"\n1. {shape}, groups with >= 5 members ({sel.sum()}): vs the complete-sample truth")
compare(out["observed"], out["parent"], " observed (1/P_SEL)")
compare(out["all"], out["parent"], " all targets at z_used")
res_vl_o = {"delta_ex_10": out["observed"]["delta_ex_vl_10"]}
res_vl_p = {"delta_ex_10": out["parent"]["delta_ex_vl_10"]}
_r = radii
radii = [10.0]
compare(res_vl_o, res_vl_p, " volume-limited reference, observed vs complete")
radii = _r
if shape != "sphere":
    sp = {tr: run(tracer=tr, shape="sphere", percentile=False, bias_correct=[])[0] for tr in ("parent", "observed")}
    compare(sp["observed"], sp["parent"], " sphere, observed (for reference)")

if "true_logM" in G:
    zb = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
    for lo, hi in [(13.0, 13.5), (13.5, 14.0), (14.0, 14.5)]:
        print(f"\n2. groups >= 5 members with true log M {lo}-{hi}: median per z bin")
        print("   z bin      n   " + "  ".join(f"{s:>9s}" for s in
              ["dex10 par", "dex10 obs", "bc10 par", "bc10 obs", "vl10 par", "vl10 obs", "pct10 obs", "pct5 obs",
               "pct2 obs"]))
        for a, b in zip(zb[:-1], zb[1:]):
            m = sel & (G.true_logM >= lo).values & (G.true_logM < hi).values & (G.z >= a).values & (G.z < b).values
            if m.sum() < 20:
                continue
            p, o = out["parent"], out["observed"]
            v = [p["delta_ex_10"], o["delta_ex_10"], p["delta_ex_bc_10"], o["delta_ex_bc_10"],
                 p["delta_ex_vl_10"], o["delta_ex_vl_10"], o["pct_10"], o["pct_5"], o["pct_2"]]
            print(f"   {a:.2f}-{b:.2f} {m.sum():5d}   " + "  ".join(f"{np.nanmedian(x[m]):9.2f}" for x in v))

# 3. volume-limited complete-sample tracer as reference (bias constant with z), independent of
#    the bias estimate: slope of delta_10 against delta_10(VL) at the group centres per z bin
vl = run(tracer="parent", absmag_max=absmag_vl, percentile=False, bias_correct=[])[0]
print(f"\n3. slope of delta_10 against the volume-limited delta_10 (complete sample, M < {absmag_vl:.2f}), "
      f"groups >= 2 members, per z bin: should not depend on z after the correction")
print("   z bin       n   raw(parent)  bc(parent)  raw(obs)  bc(obs)")
for a, b in [(0.02, 0.05), (0.05, 0.08), (0.08, 0.11), (0.11, 0.14), (0.14, 0.17), (0.17, 0.20), (0.20, 0.23),
             (0.23, 0.25)]:
    m = (G.z >= a).values & (G.z < b).values & np.isfinite(vl["delta_10"])
    x = vl["delta_10"][m]
    sl = lambda y: np.polyfit(x[np.isfinite(y[m])], y[m][np.isfinite(y[m])], 1)[0]
    print(f"   {a:.2f}-{b:.2f} {m.sum():6d}   {sl(out['parent']['delta_10']):9.3f}  "
          f"{sl(out['parent']['delta_bc_10']):9.3f}  {sl(out['observed']['delta_10']):9.3f}  "
          f"{sl(out['observed']['delta_bc_10']):9.3f}")
