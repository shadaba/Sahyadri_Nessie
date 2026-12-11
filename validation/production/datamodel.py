"""Write the data model of a group-catalogue release from the files themselves.

  python datamodel.py RELEASE_DIR            (e.g. prod/release/v1.0)

RELEASE_DIR/<family>/<mock>/{<mock>_groups.parquet, <mock>_members.parquet, scores_by_z.csv}.
Column types come from the parquet schemas; units and descriptions from the metadata the pipeline
stores in every file (key b"nessie"). Writes RELEASE_DIR/DATAMODEL.md and RELEASE_DIR/datamodel.json.
"""
import datetime
import glob
import json
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

R = sys.argv[1].rstrip("/")
CODE = sys.argv[2] if len(sys.argv) > 2 else None    # git commit of the code that made the release
VERSION = os.path.basename(R)

files = sorted(glob.glob(f"{R}/*/*/*_groups.parquet"))
if not files:
    sys.exit(f"no catalogues under {R}")


# descriptions supplied here for columns whose stored description is missing or superseded
FIX = {
    "SOURCE_ROW": "row of this galaxy in the source cut-sky parquet (join key to the original mock)",
    "bcg_SOURCE_ROW": "SOURCE_ROW of the brightest member (join key to the source cut-sky)",
}
for _R in ("10",):
    FIX[f"delta_bc_{_R}"] = (f"delta_{_R} corrected to the tracer bias at z = 0.1: delta_{_R} b(0.1) / b(z), with "
                             f"b(z)/b(0.1) = [Var(delta_{_R}) - shot] / [Cov(delta_{_R}, delta_vl_{_R}) - shot] at "
                             "random points, isotonic in z (metadata environment_info.bias)")
    FIX[f"delta_ex_bc_{_R}"] = f"delta_ex_{_R} with the same bias correction"


def info(path):
    s = pq.read_schema(path)
    md = json.loads(s.metadata[b"nessie"])
    cols = []
    for f in s:
        c = md["columns"].get(f.name, {})
        d = FIX.get(f.name) or c.get("description", "")
        if f.name in FIX and "(tracer:" in c.get("description", ""):
            d += " (tracer:" + c["description"].split("(tracer:")[1]
        cols.append((f.name, str(f.type), c.get("unit", ""), d))
    return md, cols


mocks = []
for g in files:
    d = os.path.dirname(g)
    fam, mock = d.split("/")[-2:]
    m = g.replace("_groups.parquet", "_members.parquet")
    md, gcols = info(g)
    _, mcols = info(m)
    t = pq.read_table(g, columns=["n_mem", "selected", "z"]).to_pandas()
    nmem = pq.ParquetFile(m).metadata.num_rows
    sc = pd.read_csv(f"{d}/scores_by_z.csv") if os.path.exists(f"{d}/scores_by_z.csv") else None
    mocks.append(dict(family=fam, mock=mock, dir=d, groups=g, members=m, md=md, gcols=gcols, mcols=mcols,
                      n_targets=nmem, n_groups=len(t), n_groups5=int((t.n_mem >= 5).sum()),
                      n_selected=int(t.selected.sum()), size_gb=(os.path.getsize(g) + os.path.getsize(m)) / 1e9,
                      scores=sc))

ref = mocks[0]
md = ref["md"]
L = []
w = L.append
w(f"# Nessie group catalogues {VERSION}: Sahyadri and AbacusSummit BGS mocks\n")
w(f"Generated {datetime.date.today().isoformat()} by `validation/production/datamodel.py` from the files. "
  f"Code version: `{CODE or md.get('code_version', 'unknown')}` (branch sahyadri-validation). Catalogue format: {md.get('format_version')}.\n")
w("## 1. Contents\n")
w("Friends-of-friends group catalogues from this Nessie fork (calibrated set-up of the validation notes) "
  "for complete BGS cut-sky mocks: every galaxy has its own redshift (no targeting incompleteness). "
  "Full sky, 0 < z < 0.4, r < 20.2.\n")
w("| family | mock | targets | groups (N ≥ 2) | N ≥ 5 | selected | model | size (GB) | source cut-sky |")
w("|---|---|---|---|---|---|---|---|---|")
for x in mocks:
    rel = x["md"].get("release", {})
    src = os.path.basename(x["md"]["region"].get("source", ""))
    w(f"| {x['family']} | {x['mock']} | {x['n_targets']:,} | {x['n_groups']:,} | {x['n_groups5']:,} | "
      f"{x['n_selected']:,} | {rel.get('model', '')} | {x['size_gb']:.2f} | {src} |")
w("")
w("Source cut-skies: Sahyadri `leap:/user1/shadab/sahyadri_mocks/outputs/cutsky/`; AbacusSummit small boxes "
  "`pawna:/user/shadab/sahyadri_mocks/outputs/cutsky_small/` (hosts converted from Mvir to M200b with each "
  "halo's NFW concentration from the halo cut-sky, `extract_region.py --halo-cutsky`).\n")

w("## 2. Files\n")
w("```")
w(f"{VERSION}/")
w("  DATAMODEL.md, datamodel.json        this description (json: machine-readable columns and per-mock numbers)")
w("  <family>/<mock>/")
w("    <mock>_groups.parquet             one row per group (>= 2 members)")
w("    <mock>_members.parquet            one row per target galaxy (grouped or not)")
w("    scores_by_z.csv                   population purity / completeness against the true halos, per z bin")
w("    config_used.yaml                  the full pipeline configuration of the run")
w("  comparison/                         Sahyadri vs AbacusSummit comparison (compare_families.py): figures,")
w("                                      summary.json, one npz of binned statistics per mock")
w("```")
w("Join to the original cut-sky: `members.SOURCE_ROW` is the row in the source cut-sky parquet; "
  "join groups and members on `group_id`. Every file carries its full metadata (configuration, cosmology, "
  "column units and descriptions) under the parquet schema key `nessie` "
  "(`json.loads(pq.read_schema(f).metadata[b'nessie'])`).\n")

w("## 3. Conventions\n")
c = md["cosmology"]
w(f"- Cosmology (distances, n(z), masses): flat ΛCDM, h = {c['h']}, Ωm = {c['omega_m']} (the Sahyadri "
  "cosmology; used for both families, as in the validation).")
w("- Masses: M200b in Msun/h. Distances and radii: comoving Mpc/h. Magnitudes: M_r − 5 log10 h. "
  "Luminosities: log10(L / L(M_r − 5 log h = −20)).")
w("- Redshifts are observed (redshift-space) redshifts unless named `z_cosmo`.")
w("- `MOCK:` columns (true halo, true mass, central flag) exist only because these are mocks.\n")

w("## 4. Method (summary)\n")
gcfg = md["grouping"]
w(f"- Grouping: FoF with b0 = {gcfg['b0']}, r0 = {gcfg['r0']}, luminosity-dependent linking (ν = {gcfg['nu']}), "
  f"local-density term (dens = {gcfg['dens']}, η = {gcfg['eta']}), halo-based refinement "
  f"(refine = {gcfg['refine']} above 10^{gcfg['refine_minlogm']}).")
w("- Masses: calibrated E3 mass (richness, luminosity, dynamics) and an ML mass (gradient-boosted regression) "
  "with a junk-group classifier (`p_good`).")
w(f"- Training: on a 1186 deg² patch (RA 100–140°, Dec ±15°, z < 0.4) of a *different* realisation "
  "than the catalogue (column `model` above): Sahyadri T_r3 = trained on r3 satnfw (used for r4, r5), T_r4 on "
  "r4 satnfw (used for r3); AbacusSummit T_ab3000 (used for all other phases), T_ab3001 (used for ab3000).")
w(f"- Recommended sample: `selected` = n_mem ≥ {md['ml']['nmin']}, logM_ml ≥ {md['ml']['logm']}, "
  f"p_good ≥ {md['ml']['cut']}.")
e = md["environment"]
w(f"- Environment: galaxy overdensity in cylinders of projected radius R = {e['radii']} Mpc/h and "
  f"±{e.get('los_kms', 1000):g} km/s, tracer = {e['tracer']} galaxies, exact edge correction; percentiles at "
  "fixed redshift; at 10 Mpc/h also a volume-limited and a bias-corrected version (docs/QUICKSTART.md §7a).\n")


def table(cols):
    w("| column | type | unit | description |")
    w("|---|---|---|---|")
    for n, t, u, d in cols:
        w(f"| `{n}` | {t} | {u} | {d.replace('|', '/')} |")
    w("")


w("## 5. `<mock>_groups.parquet`: one row per group\n")
table(ref["gcols"])
w("## 6. `<mock>_members.parquet`: one row per target galaxy\n")
table(ref["mcols"])
w("Rows are in the order of the extracted region (`row_idx`); galaxies in no group have `group_id = -1`.\n")

w("## 7. `scores_by_z.csv`\n")
w("Population metrics of the final catalogue against the true halos (M200b), per redshift bin `[z_lo, z_hi)` "
  "and for the whole range: `purity` = fraction of groups (n ≥ nmin, logM ≥ logm) that are the primary match "
  "of a halo with M ≥ 10^(logm − 0.5); `completeness` = fraction of halos (M ≥ 10^logm, ≥ nmin members in the "
  "parent catalogue) recovered by a group with ≥ min(nmin, 3) members and logM ≥ logm − 0.5 "
  "(**richness tolerance: a group with ≥ 3 members recovers a halo with ≥ 5**); `harmonic` their harmonic mean; "
  "`mass` = `ml+junk` (the `selected` sample) or `ml` (ML mass, no junk cut).\n")
w("Purity / completeness for n ≥ 5, M ≥ 10^13 Msun/h, `selected` sample:\n")
zb = None
rows = []
for x in mocks:
    s = x["scores"]
    if s is None:
        continue
    v = s[(s.nmin == 5) & (s.logm == 13.0) & (s.mass == "ml+junk")]
    zb = [(a, b) for a, b in zip(v.z_lo, v.z_hi)]
    rows.append((x["family"], x["mock"], [f"{p:.3f} / {c:.3f}" for p, c in zip(v.purity, v.completeness)]))
if zb:
    w("| family | mock | " + " | ".join(f"z {a:.1f}–{b:.1f}" for a, b in zb) + " |")
    w("|---|---|" + "---|" * len(zb))
    for f, m, r in rows:
        w(f"| {f} | {m} | " + " | ".join(r) + " |")
    w("")
w("The grouping parameters and models were validated at z < 0.25 first; use the per-bin numbers above "
  "to judge the 0.25–0.4 range.\n")

w("## 8. Example\n")
w("```python")
w("import pandas as pd")
w(f"g = pd.read_parquet('{ref['family']}/{ref['mock']}/{ref['mock']}_groups.parquet')")
w(f"m = pd.read_parquet('{ref['family']}/{ref['mock']}/{ref['mock']}_members.parquet')")
w("sel = g[g.selected]                              # validated group sample")
w("mem = m[m.group_id.isin(sel.group_id)]           # their member galaxies")
w("cen = m[m.is_bcg].merge(g, on='group_id')        # brightest member of every group")
w("dense = sel[sel.pct_10 > 80]                     # groups in the densest 20% at their redshift")
w("```\n")
w("## 9. Limitations\n")
w("- Complete mocks: real BGS targeting incompleteness (fibre assignment) is not included in this release; "
  "the pipeline handles it (docs/QUICKSTART.md §5) once the assignment is available.")
w("- The FoF parameters were tuned at z < 0.25; at higher z the groups are poorer (brighter galaxies only).")
w("- AbacusSummit uses the Sahyadri cosmology for distances; its luminosity-based mass scale differs by "
  "~0.1 dex from Sahyadri, hence the family-specific training.")
w("- ML mass saturates: tree regressors cannot extrapolate beyond the training patch, so `logM_ml` stays "
  "below ~14.9 (Sahyadri models) / ~14.7 (AbacusSummit); clusters above log M ~ 14.7 are underestimated by "
  "0.2-0.4 dex (comparison/fig_massrecovery.png). Below that, the true mass at fixed `logM_ml` is unbiased "
  "to 0.05 dex with 0.15-0.18 dex scatter.")
w("- Satellite model: `satparticles` (satellites placed on dark-matter particles) gives slightly lower scores than "
  "`satnfw` (satellites drawn from a truncated NFW profile), most at z > 0.3; compare the two variants in §7 to judge the "
  "sensitivity to the satellite phase-space distribution.")
w("- Environment: flux-limited δ changes bias with z (small here, see §7a of the quick start); "
  "use `pct_R` or `delta_vl_10` across redshift.")
open(f"{R}/DATAMODEL.md", "w").write("\n".join(L) + "\n")

J = {"version": VERSION, "format_version": md.get("format_version"), "code_version": CODE or md.get("code_version"),
     "cosmology": md["cosmology"],
     "files": {"groups": [dict(name=n, type=t, unit=u, description=d) for n, t, u, d in ref["gcols"]],
               "members": [dict(name=n, type=t, unit=u, description=d) for n, t, u, d in ref["mcols"]]},
     "mocks": [dict(family=x["family"], mock=x["mock"], n_targets=x["n_targets"], n_groups=x["n_groups"],
                    n_selected=x["n_selected"], model=x["md"].get("release", {}).get("model"),
                    source=x["md"]["region"].get("source"),
                    scores=None if x["scores"] is None else x["scores"].to_dict(orient="records"))
               for x in mocks]}
json.dump(J, open(f"{R}/datamodel.json", "w"), indent=1)
print(f"{R}/DATAMODEL.md and datamodel.json: {len(mocks)} mocks")
