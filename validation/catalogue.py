"""Final group and member catalogues (format version 1.0), with environment columns.

Called by pipeline.py (step run); can also be run on its own:
  python catalogue.py CONFIG_USED.yaml REGION PREFIX [ML_GROUPS.parquet]
where PREFIX is the run_nessie.R output (tables=1) and ML_GROUPS the output of
ml_postprocess.py predict. The output paths and options come from the config (output.*,
environment.*, target.keep_columns). A .fits extension writes FITS, otherwise parquet.

Units: masses Msun/h (M200b), distances comoving Mpc/h, magnitudes M - 5 log10 h,
luminosities log10(L / L(M_r - 5 log h = -20)). Column descriptions and units are stored in
the file metadata (parquet key b"nessie", FITS header / column units) and listed in
docs/QUICKSTART.md.
"""
import datetime
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import environment as envm  # noqa: E402

FORMAT_VERSION = "1.0"

# final name: (source column in the internal table or None, unit, description)
GROUP_COLS = {
    "group_id": ("group_id", "", "group identifier (members file: group_id)"),
    "n_mem": ("n", "", "number of member targets (including those without their own redshift)"),
    "n_spec": (None, "", "members with their own spectroscopic redshift"),
    "n_eff": ("n_w", "", "sum of 1/P_SEL over members with their own redshift (selection-weighted richness)"),
    "ra": ("ra", "deg", "group centre RA (iterative centre: a member galaxy)"),
    "dec": ("dec", "deg", "group centre Dec"),
    "z": ("z_grp", "", "group redshift: median of member redshifts (redshift space)"),
    "logM_ml": ("logM_ml", "log10 Msun/h", "ML group mass (M200b); recommended mass"),
    "p_good": ("p_good", "", "ML score that the group is a primary match of a halo of its mass (junk score)"),
    "selected": ("selected", "", "n_mem >= nmin and logM_ml >= logm and p_good >= cut (sample of the validation)"),
    "logM_e3": ("lmsel", "log10 Msun/h", "calibrated E3 mass (M200b) from richness, luminosity and dynamics"),
    "sigma_v": ("sigma_v", "km/s", "rest-frame gapper velocity dispersion"),
    "r50": ("r50", "Mpc/h", "projected comoving radius containing 50% of the members"),
    "rsigma": ("rsigma", "Mpc/h", "projected comoving radius containing 68% of the members"),
    "r100": ("r100", "Mpc/h", "projected comoving radius of the most distant member"),
    "logL_tot": ("logL", "log10 L/L_-20", "summed r-band luminosity of the members"),
    "logL_tot_w": ("logLw", "log10 L/L_-20", "as logL_tot with members weighted by 1/P_SEL"),
    "absmag_bcg": ("bcg_absmag", "mag", "r-band absolute magnitude of the brightest member (M - 5 log h)"),
    "gap12": ("gap12", "mag", "magnitude gap between the two brightest members"),
    "row_bcg": (None, "", "row (region file) of the brightest member"),
    "row_cen": (None, "", "row (region file) of the iterative-centre member"),
    "f_unobs": ("f_unobs", "", "fraction of members without their own redshift"),
    "f_pzonly": ("f_pzonly", "", "fraction of members that kept their photo-z (no photo-z-consistent neighbour)"),
    "pbar": ("pbar", "", "mean selection probability of the members"),
}
TRUTH_COLS = {   # mocks only
    "true_halo_id": ("best_halo", "", "MOCK: halo contributing most members"),
    "true_logM": (None, "log10 Msun/h", "MOCK: log10 M200b of that halo"),
    "true_primary": ("uniq", "", "MOCK: group is the primary match of that halo and holds >= 50% of its members"),
}
ENV_DESC = {
    "delta": ("", "redshift-space overdensity of the tracer galaxies in a sphere of radius {R} Mpc/h"),
    "delta_ex": ("", "as delta_{R} without the group's own members (members file: without the galaxy itself)"),
    "nexp": ("", "expected tracer count in the sphere (edge corrected): shot noise ~ 1/sqrt(nexp)"),
    "f_in": ("", "fraction of the {R} Mpc/h sphere inside the survey (delta is NaN below environment.fmin)"),
}
MEMBER_COLS = {
    "row_idx": ("", "row in the region file (= row of the input catalogue after the cuts)"),
    "group_id": ("", "group identifier, -1 = not in a group (isolated)"),
    "ra": ("deg", "RA"),
    "dec": ("deg", "Dec"),
    "z_used": ("", "redshift used by the group finder"),
    "z_source": ("", "0 own spectroscopic z, 1 borrowed from a neighbour, 2 own photo-z"),
    "absmag_r": ("mag", "r-band absolute magnitude, M - 5 log h"),
    "p_sel": ("", "selection probability"),
    "rank": ("", "brightness rank in the group (0 = brightest; -1 isolated)"),
    "is_bcg": ("", "brightest member"),
    "is_cen": ("", "iterative-centre member"),
}


def git_version():
    try:
        return subprocess.run(["git", "-C", HERE, "describe", "--always", "--dirty"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def write(df, path, meta, units, desc):
    if path.endswith((".fits", ".fit")):
        from astropy.table import Table
        t = Table.from_pandas(df)
        for c in t.colnames:
            t[c].unit = units.get(c) or None
            t[c].description = desc.get(c, "")
        t.meta["NESSIEFV"] = FORMAT_VERSION
        t.meta["COMMENTS"] = [json.dumps(meta)[i:i + 70] for i in range(0, len(json.dumps(meta)), 70)]
        t.write(path, overwrite=True)
    else:
        tab = pa.Table.from_pandas(df, preserve_index=False)
        md = {b"nessie": json.dumps(dict(meta, columns={c: {"unit": units.get(c, ""), "description": desc.get(c, "")}
                                                         for c in df.columns})).encode()}
        pq.write_table(tab.replace_schema_metadata(md), path)


def environment_block(cfg, gal, region_meta, label_gal, centres, label_c, z_c):
    """delta columns for centres (DataFrame-able dict); gal: region rows with z_used and group_id"""
    e = cfg["environment"]
    radii = [float(r) for r in (e.get("radii") or [])]
    if not radii:
        return {}, {}
    ra, dec, z, w, _ = envm.tracers(gal, e["tracer"], absmag_max=e.get("absmag_max"))
    if e.get("box"):
        fp = envm.Footprint(box=e["box"])
    elif e.get("randoms"):
        r = pd.read_parquet(e["randoms"], columns=["RA", "DEC"]) if e["randoms"].endswith(".parquet") \
            else pd.read_csv(e["randoms"], usecols=["RA", "DEC"])
        fp = envm.Footprint(r.RA.values, r.DEC.values, e["cell_deg"])
    else:
        fp = envm.Footprint(gal.RA.values, gal.DEC.values, e["cell_deg"])
    print(f"environment: tracer {e['tracer']} ({int((w > 0).sum())} galaxies), footprint "
          f"{fp.area_deg2():.1f} deg2 (region file {region_meta.get('area_deg2', float('nan')):.1f}), radii {radii}")
    D = envm.Density(ra, dec, z, w, fp, cfg["cosmology"]["omega_m"], e.get("zmin"), e.get("zmax"),
                     e["smooth_mpc"], e["nmc"], e["fmin"])
    own = label_gal[D.keep] if label_gal is not None else None
    out = D.delta(centres[0], centres[1], z_c, radii, own, label_c)
    units, desc = {}, {}
    for k in out:
        kind, R = k.rsplit("_", 1)
        units[k], d = ENV_DESC[kind]
        desc[k] = d.format(R=R) + f" (tracer: {e['tracer']})"
    return out, (units, desc)


def finalize(cfg, region, prefix, ml_groups=None):
    import ml_postprocess
    out_g = cfg["output"].get("groups") or f"{cfg['workdir']}/groups_final.parquet"
    out_m = cfg["output"].get("members") or f"{cfg['workdir']}/members_final.parquet"
    rmeta = json.loads(pq.read_schema(region).metadata[b"region"])
    h = cfg["cosmology"]["h"]

    G = pd.read_parquet(ml_groups) if ml_groups else ml_postprocess.load(region, prefix)[0]
    gt = pd.read_parquet(glob.glob(prefix + "_grouptable_*.parquet")[0])
    for c in ("best_halo", "M_best", "uniq"):          # truth columns (mocks), if not carried
        if c in gt and c not in G:
            G = G.merge(gt[["group_id", c]], on="group_id", how="left")

    # members: rows used by the run, with their redshifts
    grp = pq.read_table(glob.glob(prefix + "_groups_*.parquet")[0], columns=["group_id", "row_idx", "z_used"]).to_pandas()
    names = pq.read_schema(region).names
    keep = [c for c in cfg["target"].get("keep_columns") or [] if c in names]
    rc = ["RA", "DEC", "Z", "R_MAG_ABS"] + [c for c in ("OBS", "P_SEL", "PZ_MATCH") if c in names] + keep
    gal = pq.read_table(region, columns=list(dict.fromkeys(rc))).to_pandas()
    M = gal.iloc[grp.row_idx.values].reset_index(drop=True)
    M["row_idx"], M["group_id"], M["z_used"] = grp.row_idx.values, grp.group_id.values, grp.z_used.values
    obs = M.OBS.values.astype(bool) if "OBS" in M else np.ones(len(M), bool)
    zfill = cfg["grouping"].get("zfill", "Z_NN")
    if "PZ_MATCH" in M and zfill == "Z_PZNN":
        src = np.where(obs, 0, np.where(M.PZ_MATCH.values == 1, 1, 2))
    else:
        src = np.where(obs, 0, 1)
    M["z_source"] = src.astype(np.int8)
    ing = M.group_id.values >= 0
    order = M[ing].sort_values(["group_id", "R_MAG_ABS"])
    M["rank"] = -1
    M.loc[order.index, "rank"] = order.groupby("group_id").cumcount().values
    M["is_bcg"] = M["rank"] == 0
    cen = G[["group_id", "ra", "dec"]].rename(columns={"ra": "cra", "dec": "cdec"})
    Mc = M[ing][["group_id", "RA", "DEC"]].reset_index().merge(cen, on="group_id")
    d2 = (Mc.RA - Mc.cra) ** 2 + (Mc.DEC - Mc.cdec) ** 2
    ci = Mc.loc[d2.groupby(Mc.group_id).idxmin(), ["group_id", "index"]]
    M["is_cen"] = False
    M.loc[ci["index"].values, "is_cen"] = True

    # group table in the final format
    F = pd.DataFrame(index=G.index)
    stats = M[ing].groupby("group_id")
    nspec = pd.Series(obs[ing], index=M.group_id[ing]).groupby(level=0).sum()
    rb = M[M.is_bcg].set_index("group_id").row_idx
    rcen = M[M.is_cen].set_index("group_id").row_idx
    units, desc = {}, {}
    for name, (src_c, unit, d) in GROUP_COLS.items():
        if name == "n_spec":
            v = nspec.reindex(G.group_id).values
        elif name == "row_bcg":
            v = rb.reindex(G.group_id).values
        elif name == "row_cen":
            v = rcen.reindex(G.group_id).values
        elif src_c in G:
            v = G[src_c].values
        else:
            continue
        if name in ("r50", "rsigma", "r100"):
            v = v * h                                 # Nessie radii are in Mpc
        F[name], units[name], desc[name] = v, unit, d
    if "M_best" in G:
        for name, (src_c, unit, d) in TRUTH_COLS.items():
            F[name] = np.log10(G.M_best.values) if name == "true_logM" else G[src_c].values
            units[name], desc[name] = unit, d
    for c in keep:                                   # user IDs of the brightest member
        F[f"bcg_{c}"] = M[M.is_bcg].set_index("group_id")[c].reindex(G.group_id).values
        units[f"bcg_{c}"], desc[f"bcg_{c}"] = "", f"{c} of the brightest member"
    if cfg["output"].get("extended"):
        used = {v[0] for v in GROUP_COLS.values()} | {v[0] for v in TRUTH_COLS.values()}
        for c in G.columns:
            if c not in used and c not in F and c not in ("ltrue",):
                F[f"x_{c}"] = G[c].values
                units[f"x_{c}"], desc[f"x_{c}"] = "", "internal (see ml_postprocess.py / run_nessie.R)"

    # environment: around group centres (own members excluded in delta_ex) and optionally galaxies
    e = cfg["environment"]
    lab = np.full(len(gal), -1, np.int64)
    lab[M.row_idx.values] = M.group_id.values
    gal_e = gal.copy()
    gal_e["z_used"] = np.nan
    gal_e.loc[M.row_idx.values, "z_used"] = M.z_used.values
    env, ud = environment_block(cfg, gal_e, rmeta, lab, (F.ra.values, F.dec.values),
                                F.group_id.values, F.z.values)
    for k, v in env.items():
        F[k] = v
    if env:
        units.update(ud[0]); desc.update(ud[1])
    munits = {k: u for k, (u, _) in MEMBER_COLS.items()}
    mdesc = {k: d for k, (_, d) in MEMBER_COLS.items()}
    Mout = pd.DataFrame({"row_idx": M.row_idx.values, "group_id": M.group_id.values})
    for c in keep:
        Mout[c] = M[c].values
    Mout["ra"], Mout["dec"], Mout["z_used"], Mout["z_source"] = M.RA.values, M.DEC.values, M.z_used.values, M.z_source.values
    Mout["absmag_r"] = M.R_MAG_ABS.values
    if "P_SEL" in M:
        Mout["p_sel"] = M.P_SEL.values
    Mout["rank"], Mout["is_bcg"], Mout["is_cen"] = M["rank"].values, M.is_bcg.values, M.is_cen.values
    if env and e.get("members"):
        # per galaxy, at its z_used; delta_ex excludes the galaxy itself
        menv, mud = environment_block(cfg, gal_e, rmeta, np.arange(len(gal)), (M.RA.values, M.DEC.values),
                                      M.row_idx.values, M.z_used.values)
        for k, v in menv.items():
            Mout[k] = v
        munits.update(mud[0]); mdesc.update({k: d.replace("the group's own members", "the galaxy itself")
                                             for k, d in mud[1].items()})

    meta = {"format_version": FORMAT_VERSION, "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "code_version": git_version(), "region": rmeta, "cosmology": cfg["cosmology"],
            "units": "masses Msun/h (M200b); distances comoving Mpc/h; magnitudes M - 5 log10 h",
            "grouping": cfg["grouping"], "ml": cfg["ml"], "environment": e,
            "incompleteness": cfg.get("incompleteness")}
    write(F, out_g, meta, units, desc)
    write(Mout, out_m, meta, munits, mdesc)
    print(f"groups ({len(F)}, {int(F.selected.sum()) if 'selected' in F else 0} selected, "
          f"{len(F.columns)} columns) -> {out_g}")
    print(f"members ({len(Mout)}, {int((Mout.group_id >= 0).sum())} in groups) -> {out_m}")
    return out_g, out_m


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open(sys.argv[1]))
    finalize(cfg, sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
