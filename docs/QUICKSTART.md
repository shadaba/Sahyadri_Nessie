# Quick start: group finding with this Nessie fork

This guide gets a new user from a clean machine to a group catalogue. That catalogue can be a
mock scored against its true halos, or real data with targeting incompleteness and photometric
redshifts. Everything is driven by one YAML file.

The method, the validation and the numbers quoted here are in
`docs/progress/progress_notes.pdf`.

## 1. Install

You need `conda`, `mamba` or `micromamba` (Miniforge is easiest) and internet access for the first
Rust build.

```bash
git clone <this repository> nessie && cd nessie
bash setup_env.sh ./env            # R 4.4, Rust, Python stack; builds and installs Nessie; tests
conda activate ./env
```

`setup_env.sh` creates the environment with these packages:
- R with `arrow`, `data.table`, `jsonlite` and `R6`;
- Rust;
- Python with `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `joblib`, `pyyaml` and
  `astropy`.

It then compiles the package (the Rust core is in `src/rust`), runs the Rust unit tests and a smoke
test. Re-running it updates the environment and rebuilds Nessie, for example after a `git pull`.

The build takes about 5–10 minutes the first time. A group-finding run on about 1M galaxies takes
about 30 s on 16 cores, and each ML step takes about a minute.

## 2. Run

```bash
python validation/pipeline.py CONFIG.yaml                 # everything
python validation/pipeline.py CONFIG.yaml --dry-run       # print the commands only
python validation/pipeline.py CONFIG.yaml --steps run     # e.g. regroup with trained models
```

The steps are `prepare`, `calibrate`, `train` and `run`. All files go into `workdir`, which also
gets a copy of the full configuration with defaults filled in (`config_used.yaml`).

| step | what it does |
|---|---|
| `prepare` | Renames columns, applies cuts and converts magnitudes. Adds the incompleteness columns (selection, photo-z, borrowed redshifts) and the n(z). |
| `calibrate` | Groups the training mocks and fits the group-mass relation (E3: luminosity, redshift, richness). |
| `train` | Groups a training mock with the calibrated mass and trains the ML group mass and junk-group score. |
| `run` | Groups the target catalogue and writes the group and member catalogues. With truth it also writes the purity and completeness. |

## 3. Example configurations (`validation/configs/`)

| file | case |
|---|---|
| `mock_complete.yaml` | Mock with every redshift; scored against its halos. |
| `mock_collisions_photoz.yaml` | Mock with simulated fibre collisions and photo-z; all model options shown. |
| `data_desi_bgs.yaml` | DESI DR1 BGS BRIGHT: the recommended set-up of the notes (fibre-assigned training mocks, LS DR9 photo-z model, `llunobs: 1`, `magz: true`). |
| `custom_models.py` | Example user functions for the selection and photo-z models. |

Copy one and edit the paths. Any key you leave out takes the default (the adopted "setting D" of
the notes).

## 4. Input catalogue

The pipeline accepts parquet, csv or fits. Map your column names in `columns:` using the form
`PIPELINE_NAME: your_name`.

| column | needed | meaning |
|---|---|---|
| `RA`, `DEC` | always | degrees |
| `Z` | always | spectroscopic redshift; may be empty where `OBS = 0` |
| `R_MAG_ABS` | always | r-band absolute magnitude. Set `absmag_convention: M-5logh` (default) or `M`. |
| `OBS` | data with incompleteness | 1 if the target has a spectroscopic redshift |
| `P_SEL` | data with incompleteness | probability that this target gets a redshift, from the targeting team |
| `Z_PHOT` | optional | photometric redshift |
| `Z_MAG` | data with `grouping.magz` | redshift at which `R_MAG_ABS` was computed (e.g. the photo-z for unobserved targets); `magz: true` moves the magnitude of every unobserved target to the redshift the grouping uses |
| `TRUE_GID` or `HALO_ID` (+`REPLICA`), `HALO_MASS` | mocks | true halo of each galaxy, M200b in Msun/h. These turn on the scoring. |
| `Z_COSMO`, `CEN` | optional, mocks | cosmological redshift; central flag (diagnostics only) |
| anything in `keep_columns` | optional | carried to the outputs (e.g. `TARGETID`) |

Two more keys are needed for each catalogue:
- `area_deg2`, the footprint area. It can be left out when `cut:` has both an `ra` and a `dec` box.
- `nz` (optional), a file with the mean n(z). For a mock, the full-sky n(z) from `make_nz.py` is
  best. Without it the n(z) comes from the catalogue itself, weighted by 1/`P_SEL` over the
  observed galaxies.

## 5. Targeting incompleteness (`incompleteness:`)

Each catalogue has an `incompleteness:` key:
- `none`: complete catalogue; grouping falls back to `sample: parent`.
- `simulate`: draw ONE realisation from the selection model. This is the default for mocks.
- `columns`: read `OBS`, `P_SEL` and `Z_PHOT` from the file. This is the default for data.

The top-level `incompleteness:` block sets the models used for `simulate`. **The training mocks
must be run through the same selection and photo-z models as the data.** The mass calibration and
the ML step learn how the incompleteness biases the groups.

### Selection (`selection:`)
Each target counts its neighbouring targets within `theta_arcsec`; this count is `n_f`.

| model | parameters | p(selected) |
|---|---|---|
| `passes` | `theta_arcsec`, `passes` (K), `alpha`, `pmin` | `min(1, K/(1+n_f))**alpha`, at least `pmin` |
| `table` | `file`: csv with columns `n_f`, `p` | interpolated |
| `python` | `function: path/to/file.py:func` | `func(n_f, table, rng) -> p` |
| `columns` | none | `P_SEL` and `OBS` from the catalogue |

When the real fibre assignment is available, there are two options:
- put its `OBS` and `P_SEL` into the mock files and use `incompleteness: columns` for the mocks too;
- or fit `p(n_f)` and use `model: table`.

### Photometric redshifts (`photoz:`)

| model | parameters | z_phot |
|---|---|---|
| `gaussian` | `sigma`, `f_cat`, `catmax` | `z + sigma (1+z) N(0,1)`; a fraction `f_cat` uniform in [0, `catmax`] |
| `empirical` | `file`, `zspec_col`, `zphot_col`, `nbins` | Real residuals `(z_phot - z_spec)/(1 + z_spec)`, resampled in z_spec bins, so tails and outliers carry over. |
| `python` | `function: path/to/file.py:func` | `func(z, table, rng) -> z_phot` (the table gives access to e.g. magnitudes) |
| `column` | none | `Z_PHOT` from the catalogue |
| `none` | none | no photo-z: plain nearest-neighbour borrowing |

**To use a different photo-z error distribution**, the simplest route is `model: empirical` with a
calibration sample of galaxies that have both redshifts. Any parquet or csv with the two columns
works, for example the Legacy Surveys photo-z for DESI targets matched to spectroscopy. For a
parametric model, write a function like `photoz_draw` in `validation/configs/custom_models.py`.
`sigma_match` sets the scatter used in the consistency test below. It defaults to `sigma`, or to
the NMAD of the calibration sample.

### Redshift borrowing (`borrowing:`)
Each target without a redshift takes the redshift of the nearest observed target within
`theta_arcsec` (among the `k` nearest) that agrees with its photo-z to `nsig * sigma_match (1+z)`.
If none agrees, it keeps its photo-z. The columns written are:
- `Z_PZNN`, `PZ_MATCH`: the photo-z-guided redshift and whether a match was found;
- `Z_NN`: plain nearest neighbour, for comparison.

## 6. Grouping (`grouping:`)

| key | default | meaning |
|---|---|---|
| `sample` | `nnz` | Which galaxies are grouped, and with which redshifts (table below). |
| `zfill` | `Z_PZNN` | Redshift for targets without one: `Z_PZNN` (photo-z-guided) or `Z_NN`. |
| `b0`, `r0` | 0.04, 35 | Linking lengths, transverse and line of sight (Nessie). |
| `nu` | 0.3 | Luminosity dependence of the linking length, `(L/L_lim)^nu`. |
| `dens`, `eta` | [4, 15], 0.2 | Local-density term, from a redshift-space cylinder of R, L in Mpc. |
| `refine`, `refine_minlogm` | [0.6, 2.5], 13 | Halo-based refinement: groups above 10^13 absorb galaxies within 0.6 R200b and 2.5 σ. |
| `llunobs` | 0.5 | Linking-length factor for galaxies with a borrowed redshift (`nnz`). |
| `llnomatch` | 1 | Extra factor for those that kept their photo-z. |
| `comp` | `none` | `psel` or `ang:R`: Nessie's completeness-scaled linking lengths. |
| `weights` | 0 | 1: 1/p-weighted luminosity and richness (`obs`). Not recommended. |
| `attach` | 0 | 1 (`hybrid`): unobserved targets join their neighbour's group. |
| `zeval` | 0.2 | Maximum redshift used for the scores and the training. |

| `sample` | grouped galaxies | use |
|---|---|---|
| `parent` | all, with their own redshifts | complete catalogues |
| `obs` | observed only | baseline; loses halos (see notes) |
| `nnz` | all; unobserved get `zfill` | **recommended** with incompleteness |
| `hybrid` | FoF on observed; unobserved added afterwards | alternative |

`mass.coef` is `calibrate` or a json from an earlier run (`workdir/mass_calib.json`). The
calibration starts from `validation/models/mass_calib_sahyadri_r3.json`. `ml.model` is `train`, a
joblib from an earlier run, or `none`. `ml.cut` is the junk-score threshold (0.4).

## 7. Outputs: catalogue format 1.0

The run step writes two files. A `.fits` extension in `output.groups` or `output.members` gives
FITS; anything else gives parquet. Both files carry their metadata:
- the format version, code version (git), creation date;
- the full configuration, cosmology and footprint;
- a unit and a description for every column. In parquet these are under the schema key `nessie`;
  in FITS they are the column units and descriptions, plus header comments.

Units:
- masses: M200b in Msun/h;
- distances: comoving Mpc/h;
- magnitudes: M − 5 log10 h;
- luminosities: log10(L / L(M_r − 5 log h = −20)).

**Groups** (`output.groups`, default `workdir/groups_final.parquet`), one row per group with ≥ 2
members:

| column | unit | meaning |
|---|---|---|
| `group_id` | | identifier, as in the members file |
| `n_mem`, `n_spec`, `n_eff` | | members; members with their own spectroscopic z; Σ 1/P_SEL over the latter |
| `ra`, `dec`, `z` | deg | iterative centre (a member galaxy); median member redshift |
| `logM_ml` | log10 Msun/h | **recommended mass** (ML, M200b) |
| `p_good` | | junk score: probability that the group is the primary match of a halo of that mass |
| `selected` | | `n_mem ≥ ml.nmin` and `logM_ml ≥ ml.logm` and `p_good ≥ ml.cut`: the validated sample |
| `logM_e3` | log10 Msun/h | calibrated E3 mass (richness, luminosity, dynamics) |
| `sigma_v` | km/s | rest-frame gapper velocity dispersion |
| `r50`, `rsigma`, `r100` | Mpc/h | projected radii holding 50%, 68% and 100% of the members |
| `logL_tot`, `logL_tot_w` | log10 L/L₋₂₀ | summed r-band luminosity; the same with 1/P_SEL weights |
| `absmag_bcg`, `gap12` | mag | brightest member; gap between the two brightest |
| `row_bcg`, `row_cen` | | row (members `row_idx`) of the brightest and of the centre member |
| `bcg_<ID>` | | each `target.keep_columns` entry (e.g. `TARGETID`) of the brightest member |
| `f_unobs`, `f_pzonly`, `pbar` | | members without their own z; of those, kept photo-z; mean P_SEL |
| `delta_R`, `delta_ex_R` | | overdensity in a cylinder of projected radius R Mpc/h and ±1000 km/s (R = 2, 5, 10); `_ex` without the group's own members (§7a) |
| `nexp_R`, `f_in_R` | | expected tracer count (shot noise ≈ 1/√nexp); fraction of the cylinder inside the survey |
| `pct_R` | | percentile (0–100) of `delta_ex_R` among tracer galaxies at the same redshift: compare across z |
| `delta_vl_10`, `delta_ex_vl_10`, `nexp_vl_10` | | the same from a volume-limited tracer complete at all z: bias independent of z |
| `delta_bc_10`, `delta_ex_bc_10` | | flux-limited δ rescaled by b(z_ref)/b(z), with b(z) measured from the data |
| `true_halo_id`, `true_logM`, `true_primary` | | **mocks only**: majority halo, its log M200b, primary match |
| `x_*` | | with `output.extended: true`, every internal feature (ML inputs, Nessie masses) |

**Members** (`output.members`, default `workdir/members_final.parquet`), one row per target:

| column | meaning |
|---|---|
| `row_idx` | row in `workdir/target_region.parquet` (the input catalogue after the cuts, same order) |
| `group_id` | −1 = not in a group |
| `<ID>` | each `target.keep_columns` entry, to join back to your catalogue |
| `ra`, `dec`, `z_used` | position and the redshift used by the group finder |
| `z_source` | 0 own spectroscopic z; 1 borrowed from a photo-z-consistent neighbour; 2 own photo-z |
| `absmag_r`, `p_sel` | M_r − 5 log h; selection probability |
| `rank`, `is_bcg`, `is_cen` | brightness rank in the group (0 brightest, −1 isolated); brightest member; centre member |
| `delta_R`, … | with `environment.members: true`, the same columns at each galaxy (`_ex`: without its group, or itself if isolated) |

To keep your own identifiers, list them under the target. They are carried through to both files:

```yaml
target:
  keep_columns: [TARGETID]
```

Other files in `workdir`:
- `target_final_metrics.csv` (mocks): population purity (`puruniq_*`) and completeness
  (`compsel_*`) for N ≥ 2, 3, 5 and log M ≥ 12.5, 13, 13.5. The richness tolerance applies: a
  group with ≥ 3 members can recover a halo with ≥ 5. S_tot is also given.
- `target_scores.log` (mocks): purity, completeness and their harmonic mean with the E3 mass, the
  ML mass and the junk cut.
- `*.log`: diagnostics of each step.

### 7a. Environment: galaxy overdensity (`environment:`)

For every group centre (ra, dec, z) and each radius R:

δ_R = N_w / N_exp − 1

- **Aperture.** By default a cylinder of projected radius R (comoving Mpc/h) and ±1000 km/s
  along the line of sight, which is about ±10 Mpc/h. It is long enough to contain the fingers of
  god, so redshift-space distortions inside groups do not change the count. A redshift-space
  sphere is available with `shape: sphere`.
- **N_w** is the weighted count of tracer galaxies in the aperture.
- **N_exp** is the integral of the smoothed mean tracer density n̄(χ) over the part of the
  aperture inside the survey. The angular footprint and the redshift limits are both included, so
  edges are corrected exactly, and `f_in_R` reports how much of the aperture lies inside.
- δ is NaN where `f_in_R < fmin`.

A flux-limited tracer is brighter, and so more biased, at higher z. The catalogue gives three
ways to compare environments across redshift:

| column | what it is | when to use it |
|---|---|---|
| `pct_R` | percentile of `delta_ex_R` among the tracer galaxies at the same z, each with its own group excluded and weighted 1/P_SEL | ranking environments; robust at every R and z |
| `delta_vl_10` | δ from the volume-limited reference only: tracers brighter than the faint limit at the top of the redshift range (here M_r − 5 log h < −19.33, 57% of the observed galaxies) | an absolute δ with the same galaxy population at every z |
| `delta_bc_10` | δ_10 × b(z_ref)/b(z). b(z) is the bias of the flux-limited tracer relative to the reference. It is measured at the same random points as [Var(δ) − shot noise] / [Cov(δ, δ_ref) − cross shot noise], so cosmic variance cancels, and fitted as non-decreasing in z. The table is in the file metadata (`environment_info.bias`). | the flux-limited δ with its lower noise, on a common bias scale |

```yaml
environment:
  radii: [2, 5, 10]         # Mpc/h; [] switches it off
  shape: cylinder           # cylinder (+-los_kms along the line of sight) | sphere
  los_kms: 1000
  tracer: observed          # observed: own spec-z, weight 1/P_SEL | all: every target at z_used | parent: mocks, true z
  absmag_max: null          # restrict the main tracer to a volume-limited sample (with zmax)
  zmin: null
  zmax: null
  percentile: true          # pct_R
  nref: 100000              # reference galaxies for the percentiles ...
  nref_bin: 2000            # ... per redshift bin
  bias_correct: [10]        # radii with delta_bc_R and delta_vl_R
  bias_zref: 0.1            # delta_bc is put on the bias of the tracer at this z
  bias_ref_absmag: null     # volume-limited reference limit (default: faint limit at the top of the z range)
  nrand: 100000             # random points for the bias measurement
  smooth_mpc: 30            # smoothing of nbar(chi) along the line of sight
  nmc: 256                  # Monte-Carlo points per aperture for N_exp and f_in
  fmin: 0.5
  cell_deg: 0.2             # footprint = (RA, sin Dec) cells occupied by the targets ...
  randoms: null             # ... or by a randoms file (RA, DEC), better for masks with holes
  box: null                 # ... or an RA/Dec box {ra: [lo, hi], dec: [lo, hi]}
  members: false            # true: also per galaxy in the members file
```

**Validation on the collided Sahyadri mock** (K = 2, 91% observed; groups with ≥ 5 members). Each
observed δ_ex is compared with the complete-sample truth (all targets at their true z) at the
same centres:

| R (Mpc/h) | cylinder, observed 1/P_SEL | cylinder, all targets at z_used | sphere, observed |
|---|---|---|---|
| 2 | 0.048 dex (r = 0.992) | 0.055 dex | 0.098 dex |
| 5 | 0.023 dex (r = 0.997) | 0.040 dex | 0.037 dex |
| 10 | 0.014 dex (r = 0.998) | 0.037 dex | 0.016 dex |
| 10, volume-limited | 0.018 dex (r = 0.997) | | |

- The cylinder halves the error at 2 Mpc/h compared with the sphere.
- Median offsets are below 0.003 dex.
- In this mock the bias of the flux-limited tracer at 10 Mpc/h hardly changes with z:
  b(z)/b(0.1) = 0.94 at z = 0.03 and 0.99–1.04 for z = 0.05–0.25, with errors of 0.01–0.03.
- So at fixed true halo mass, the raw, bias-corrected and volume-limited δ_10 and `pct_10` all
  behave the same across redshift.
- The correction may matter more for a shallower survey, or for one whose tracer luminosity
  changes more with z.
- At dense group centres, the flux-limited tracer at z < 0.05 is about 15% less biased than the
  reference. That is non-linear, and `delta_bc` recovers only part of it, so use `delta_vl_10` or
  `pct_R` for nearby groups.

Reproduce with `python validation/env_check.py workdir/config_used.yaml workdir/target_region.parquet
GROUPS MEMBERS`. It takes about 5 minutes on 0.96M targets.

## 8. What to expect (Sahyadri mocks, held out; N ≥ 5, M ≥ 10^13 Msun/h)

| case | purity / completeness |
|---|---|
| complete catalogue | 0.94 / 0.91 |
| fibre collisions, 91% with redshift + photo-z (σ = 0.013(1+z), 2% outliers) | 0.90 / 0.86 |
| fibre collisions, 70% with redshift + photo-z | 0.86 / 0.77 |
| AbacusSummit, trained on Sahyadri | 0.89 / 0.89 |

The absolute mass scale depends on the galaxy–halo model, by about 0.1 dex between Sahyadri and
AbacusSummit. Train on mocks that match your data, or on several.

## 8a. Release v1.0: full-sky catalogues on the mocks

Catalogues for 16 complete BGS mocks: Sahyadri r3, r4 and r5, each with NFW and particle
satellites; and AbacusSummit small boxes 3000–3005, 3007, 3009, 3011 and 3012. Each covers the full
sky at 0 < z < 0.4, and every galaxy has its own redshift. They are on pawna at
`/user/shadab/nessie_prod/release/v1.0/<family>/<mock>/`. `DATAMODEL.md` and
`datamodel.json` in that directory describe every file and column and give the scores of each mock
per redshift bin.

To reproduce, run the scripts in `validation/production/`. `run.sh` writes the configs to
`WORK/configs` with `make_configs.py`:
```bash
bash validation/production/extract.sh sahyadri WORK PYTHON              # full sky + training patches
bash validation/production/extract.sh abacus WORK PYTHON 3000 3001 ...  # (--halo-cutsky M200b)
bash validation/production/run.sh FAMILY WORK ENV NPAR NZDIR all [MOCK_REGEX]
python validation/production/datamodel.py WORK/release/v1.0 GIT_COMMIT
```
- `run.sh` trains two models per family on a 1186 deg² patch, RA 100–140° and Dec ±15°.
  Sahyadri trains on r3 and r4; AbacusSummit on phases 3000 and 3001.
- Every mock is then grouped with the model trained on a different realisation.
- A full-sky mock has 56M galaxies and needs 26–37 GB of memory and about 1 h on one node.
  Most of that time is the single-threaded environment step.

Results for the `selected` sample (N ≥ 5, M ≥ 10^13), over 0 < z < 0.4, averaged over the mocks:

| mocks | purity / completeness |
|---|---|
| Sahyadri, NFW satellites (3) | 0.927 / 0.908 |
| Sahyadri, particle satellites (3) | 0.910 / 0.896 |
| AbacusSummit (10) | 0.901 / 0.916 |

Completeness falls by about 0.03–0.05 from z < 0.1 to z = 0.3–0.4. `DATAMODEL.md` gives the
scores of each mock per redshift bin, and the progress notes discuss them in §"Release v1.0".

## 8b. GAMA DR4 and GAMA-like mocks

`validation/gama/` runs the same set-up on GAMA II equatorial and compares it with mocks:
- `gama_prepare.py`: GAMA input, using magnitudes in the mock convention; randoms give n(z) and the footprint.
- `make_gama_mocks.sh` / `gama_mocks.py`: copies of the GAMA footprint, rotated on the sky, at r < 19.8.
- `gama_configs.py` + `run_gama.sh`: models at GAMA depth, 110 mock copies, and GAMA itself.
- `compare_gama.py`: GAMA against the mocks, and against the G3C groups.

The data are on pawna in `/user/shadab/gama_dr4` (README with URLs) and the runs in
`/user/shadab/gama_groups`. Results are in the progress notes, §"GAMA DR4". GAMA has 40–80% more
small groups (2–10 members) than the mocks, which means the mock satellite fraction is too low.

## 9. Lower-level tools

The pipeline wraps these scripts, which can also be run on their own:
- `run_nessie.R`: grouping and scoring; all options are listed at its top.
- `make_collisions.py`: selection, photo-z and borrowing.
- `mass_calib.py`: mass calibration.
- `ml_postprocess.py`: `train`, `apply` and `predict`.
- `catalogue.py`, `environment.py`: the final catalogues and the overdensities (`env_check.py`
  validates them on a mock).
- `extract_region.py`: cut a region from a large cut-sky mock (AbacusSummit Mvir → M200b with
  `--halo-cutsky`).
- `make_nz.py`: full-sky n(z) of a mock.
