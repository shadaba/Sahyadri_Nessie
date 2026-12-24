"""Attach potentials and relativistic redshift terms to the Sahyadri GAMA-footprint mock copies.

    python gravz_phi.py CUTSKY.parquet OUTDIR COPY1.parquet [COPY2.parquet ...]

The copies (gama_mocks.py) keep SOURCE_ROW, the row of each galaxy in the full-sky cut-sky. The cut-sky
holds the pkdgrav3 peculiar potential (km/s)^2 (see sahyadri_mocks outputs/cutsky/README_fitv01spec.md).
For every copy writes OUTDIR/<copy name>_phi.npz with one entry per copy row (same order):

  phi_nearest     POT of the nearest 1% particle (fiducial; = particle potential for satparticles;
                  for centrals the potential at the halo centre)
  phi_part        mean POT of particles within 0.05 Mpc/h (or 10 nearest)
  phi_local       HALO_PHI_LOCAL: host shell profile interpolated to the galaxy radius (host only, smooth)
  phi_particle    PHI_PARTICLE (satparticles files only; NaN for centrals -> filled with phi_nearest)
  vlos            LOS peculiar velocity c (Z - Z_COSMO)/(1 + Z_COSMO) [km/s]
  vlos_cen        vlos of the central of the same (HALO_ID, REPLICA) in the full cut-sky (NaN if absent)
  td              transverse-Doppler velocity of the galaxy RELATIVE to its host centre,
                  3 (vlos - vlos_cen)^2 / (2c) [km/s] (isotropic estimate of |v_rel|^2; 0 for centrals,
                  NaN -> 0 where the central is not in the cut-sky); the halo bulk-motion term is common to
                  the centre and its satellites and is left out.
  cen             CEN flag (check), z_cosmo (check)
Checks: HALO_ID and Z_COSMO of the copy rows against the cut-sky rows at SOURCE_ROW.
"""
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

C = 299792.458


def main():
    cut, out, copies = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    pf = pq.ParquetFile(cut)
    names = pf.schema_arrow.names
    cols = ["Z", "Z_COSMO", "CEN", "HALO_ID", "REPLICA", "PHI_NEAREST", "PHI_PART", "HALO_PHI_LOCAL"]
    has_pp = "PHI_PARTICLE" in names
    if has_pp:
        cols.append("PHI_PARTICLE")
    T = pq.read_table(cut, columns=cols)
    A = {c: T[c].to_numpy() for c in cols}
    del T
    print(f"read {len(A['Z'])} rows ({time.time() - t0:.0f}s)", flush=True)
    vlos = (C * (A["Z"].astype(np.float64) - A["Z_COSMO"]) / (1 + A["Z_COSMO"])).astype(np.float32)
    key = A["HALO_ID"].astype(np.int64) * 4096 + A["REPLICA"].astype(np.int64)
    cen = A["CEN"].astype(bool)
    ck, ci = np.unique(key[cen], return_index=True)
    cen_rows = np.flatnonzero(cen)[ci]
    print(f"centrals {cen.sum()} unique keys {len(ck)} ({time.time() - t0:.0f}s)", flush=True)
    for cp in copies:
        name = os.path.basename(cp).replace(".parquet", "")
        m = pq.read_table(cp, columns=["SOURCE_ROW", "HALO_ID", "Z_COSMO", "CEN"]).to_pandas()
        r = m.SOURCE_ROW.values
        ok_id = np.mean(A["HALO_ID"][r] == m.HALO_ID.values)
        ok_z = np.max(np.abs(A["Z_COSMO"][r] - m.Z_COSMO.values))
        k = key[r]
        j = np.searchsorted(ck, k)
        j = np.clip(j, 0, len(ck) - 1)
        found = ck[j] == k
        vc = np.where(found, vlos[cen_rows[j]], np.nan).astype(np.float32)
        dv = vlos[r] - vc
        sat = ~A["CEN"][r].astype(bool)
        td = np.where(sat & np.isfinite(dv), 3 * dv.astype(np.float64) ** 2 / (2 * C), 0.0).astype(np.float32)
        o = dict(phi_nearest=A["PHI_NEAREST"][r], phi_part=A["PHI_PART"][r], phi_local=A["HALO_PHI_LOCAL"][r],
                 vlos=vlos[r], vlos_cen=vc, td=td, cen=A["CEN"][r], z_cosmo=A["Z_COSMO"][r])
        if has_pp:
            pp = A["PHI_PARTICLE"][r]
            o["phi_particle"] = np.where(np.isfinite(pp), pp, A["PHI_NEAREST"][r])
        o["check"] = np.array([ok_id, ok_z, np.mean(found[sat]) if sat.any() else 1.0])
        np.savez_compressed(f"{out}/{name}_phi.npz", **o)
        print(f"{name}: {len(r)} rows, HALO_ID match {ok_id:.6f}, max |dZcos| {ok_z:.2e}, "
              f"sat with central {o['check'][2]:.3f}, median td(sat) {np.median(td[sat]):.3f} km/s "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
