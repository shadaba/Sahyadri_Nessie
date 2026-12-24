"""Direct expectation of the gravitational-redshift offset inside the mock groups (no pair counting).

    python gravz_direct.py WORK OUT.json

For the Sahyadri copies: members of groups with n >= 2 at 0.02 < z < 0.4, BCG centre. Per centre sample
(as in gravz_xi.py) the mean over members (BCG excluded) of
  v_gr = (phi_BCG - phi_mem)/c        (fiducial phi_nearest; also phi_local, phi_part)  [km/s]
  v_td = td_mem - td_BCG               (transverse Doppler relative to the host centre)    [km/s]
and the fraction of groups whose BCG is the true central of the matched halo, and of members that are
satellites of the BCG's own halo. This is what <dv> measures in the limit of no interlopers.
"""
import glob
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

C = 299792.458


def main():
    W, out = sys.argv[1], sys.argv[2]
    acc = {}
    for gf in sorted(glob.glob(f"{W}/out/mocks/r*/r*_g??_groups.parquet")):
        name = os.path.basename(gf)[:-len("_groups.parquet")]
        P = np.load(f"{W}/gravz/phi/{name}_phi.npz")
        G = pq.read_table(gf, columns=["group_id", "n_mem", "z", "logM_ml", "selected", "row_bcg"]).to_pandas()
        M = pq.read_table(gf.replace("_groups", "_members"), columns=["row_idx", "group_id", "is_bcg", "true_halo_id",
                                                                     "true_replica", "true_central"]).to_pandas()
        G = G[(G.z > 0.02) & (G.z < 0.4) & (G.n_mem >= 2)]
        M = M[M.group_id.isin(G.group_id)]
        g = G.set_index("group_id")
        rb = g.loc[M.group_id.values, "row_bcg"].values
        r = M.row_idx.values
        nb = ~(r == rb)
        bcg = M[M.is_bcg.astype(bool)].set_index("group_id")
        same = (M.true_halo_id.values == bcg.loc[M.group_id.values, "true_halo_id"].values) & \
               (M.true_replica.values == bcg.loc[M.group_id.values, "true_replica"].values)
        lm = g.loc[M.group_id.values, "logM_ml"].values
        nm = g.loc[M.group_id.values, "n_mem"].values
        sel = g.loc[M.group_id.values, "selected"].values.astype(bool)
        smask = {"all": np.ones(len(M), bool), "n5": nm >= 5, "sel": sel, "m12": (lm >= 12) & (lm < 13),
                 "m13": (lm >= 13) & (lm < 13.5), "m135": (lm >= 13.5) & (lm < 14), "m14": lm >= 14}
        vg = {k: (P[k][rb] - P[k][r]).astype(float) / C for k in ("phi_nearest", "phi_local", "phi_part")}
        vt = (P["td"][r] - P["td"][rb]).astype(float)
        bcg_cen = bcg.true_central.values.astype(bool)
        gl = g.loc[bcg.index]
        gm = {"all": np.ones(len(gl), bool), "n5": gl.n_mem.values >= 5, "sel": gl.selected.values.astype(bool),
              "m12": (gl.logM_ml.values >= 12) & (gl.logM_ml.values < 13),
              "m13": (gl.logM_ml.values >= 13) & (gl.logM_ml.values < 13.5),
              "m135": (gl.logM_ml.values >= 13.5) & (gl.logM_ml.values < 14), "m14": gl.logM_ml.values >= 14}
        for s, m in smask.items():
            m = m & nb
            a = acc.setdefault(s, {"v_gr": [], "v_gr_local": [], "v_gr_part": [], "v_td": [], "v_gr_same": [],
                                   "f_same": [], "f_bcg_central": [], "n_mem_pairs": []})
            a["v_gr"].append(np.nanmean(vg["phi_nearest"][m])); a["v_gr_local"].append(np.nanmean(vg["phi_local"][m]))
            a["v_gr_part"].append(np.nanmean(vg["phi_part"][m])); a["v_td"].append(np.nanmean(vt[m]))
            a["v_gr_same"].append(np.nanmean(vg["phi_nearest"][m & same])); a["f_same"].append(np.mean(same[m]))
            a["f_bcg_central"].append(np.mean(bcg_cen[gm[s]])); a["n_mem_pairs"].append(int(m.sum()))
    res = {s: {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in a.items()} for s, a in acc.items()}
    for s, a in res.items():
        print(s, {k: round(v[0], 3) for k, v in a.items()})
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
