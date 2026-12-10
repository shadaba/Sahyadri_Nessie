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
| `data_desi_bgs.yaml` | Real data with `OBS`, `P_SEL` and `Z_PHOT` columns; mocks used for training. |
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
| `TRUE_GID` or `HALO_ID` (+`REPLICA`), `HALO_MASS` | mocks | true halo of each galaxy, M200b in Msun/h. These turn on the scoring. |
| `Z_COSMO`, `CEN` | optional, mocks | cosmological redshift; central flag (diagnostics only) |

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

## 7. Outputs (in `workdir`)

| file | content |
|---|---|
| `groups_final.parquet` (or `output.groups`) | One row per group (≥ 2 members): `group_id`, `n`, `ra`, `dec`, `z_grp`, `M_sel` (E3 mass, Msun/h), `logM_ml`, `p_good`, `selected`, radii, `sigma_v`, luminosities and incompleteness features. |
| `members_final.parquet` (or `output.members`) | One row per target: `row_idx` (row in `target_region.parquet`), `group_id` (−1 = ungrouped), `z_used`. |
| `target_final_metrics.csv` | Mocks: population purity (`puruniq_*`), completeness (`compsel_*`, richness tolerance: a ≥3-member group recovers a ≥5-member halo), S_tot, for N ≥ 2, 3, 5 and log M ≥ 12.5, 13, 13.5. |
| `target_scores.log` | Mocks: purity / completeness / harmonic mean with the E3 mass, the ML mass and the junk cut. |
| `mass_calib.log`, `ml_train.log`, `*.log` | Diagnostics of each step. |

The recommended group sample is `selected == True`: n ≥ 5, log M_ml ≥ 13 and p_good ≥ 0.4.

## 8. What to expect (Sahyadri mocks, held out; N ≥ 5, M ≥ 10^13 Msun/h)

| case | purity / completeness |
|---|---|
| complete catalogue | 0.94 / 0.91 |
| fibre collisions, 91% with redshift + photo-z (σ = 0.013(1+z), 2% outliers) | 0.90 / 0.86 |
| fibre collisions, 70% with redshift + photo-z | 0.86 / 0.77 |
| AbacusSummit, trained on Sahyadri | 0.89 / 0.89 |

The absolute mass scale depends on the galaxy–halo model, by about 0.1 dex between Sahyadri and
AbacusSummit. Train on mocks that match your data, or on several.

## 9. Lower-level tools

The pipeline wraps these scripts, which can also be run on their own:
- `run_nessie.R`: grouping and scoring; all options are listed at its top.
- `make_collisions.py`: selection, photo-z and borrowing.
- `mass_calib.py`: mass calibration.
- `ml_postprocess.py`: `train`, `apply` and `predict`.
- `extract_region.py`: cut a region from a large cut-sky mock (AbacusSummit Mvir → M200b with
  `--halo-cutsky`).
- `make_nz.py`: full-sky n(z) of a mock.
