#!/bin/bash
# Set up everything needed to run the Nessie group-finding pipeline (validation/pipeline.py):
# a conda environment with R, Rust and Python, this Nessie fork built and installed into it,
# and a smoke test.
#
#   bash setup_env.sh [ENV_PREFIX]          default ENV_PREFIX: ./env
#
# Needs: conda, mamba or micromamba on the PATH (Miniforge is the easiest:
#   https://github.com/conda-forge/miniforge), internet access for the first build (Rust crates).
# Optional environment variables:
#   CARGO_HOME   where cargo caches the crates (default: ENV_PREFIX/cargo_home)
#   SKIP_TESTS=1 skip the Rust/R unit tests (the smoke test still runs)
# Then:  conda activate ENV_PREFIX   (or source ENV_PREFIX/bin/activate)
#        python validation/pipeline.py validation/configs/mock_complete.yaml --dry-run
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV=${1:-$REPO/env}
ENV=$(cd "$(dirname "$ENV")" && pwd)/$(basename "$ENV")

# --- 1. conda environment --------------------------------------------------------------------
if command -v mamba >/dev/null; then CONDA=mamba
elif command -v micromamba >/dev/null; then CONDA=micromamba
elif command -v conda >/dev/null; then CONDA=conda
else echo "need conda, mamba or micromamba (e.g. Miniforge)"; exit 1; fi
PKGS=(python=3.11 numpy scipy pandas pyarrow scikit-learn joblib pyyaml astropy
      r-base=4.4 r-r6 r-arrow r-data.table r-jsonlite r-testthat
      rust "cxx-compiler" make pkg-config)
if [ -x "$ENV/bin/python" ]; then
  echo ">> updating environment $ENV"
  $CONDA install -y -p "$ENV" -c conda-forge "${PKGS[@]}"
else
  echo ">> creating environment $ENV"
  $CONDA create -y -p "$ENV" -c conda-forge "${PKGS[@]}"
fi
export PATH="$ENV/bin:$PATH"
export CARGO_HOME=${CARGO_HOME:-$ENV/cargo_home}
export NOT_CRAN=true             # keep cargo's build cache between installs

# --- 2. build and install this Nessie fork (R package with the Rust core) ---------------------
echo ">> building Nessie (Rust core; the first build downloads crates and takes a few minutes)"
BUILD=$(mktemp -d)
trap 'rm -rf "$BUILD"' EXIT
tar -C "$REPO" --exclude=./env --exclude=./src/rust/target --exclude=./.git -cf - . | tar -C "$BUILD" -xf -
R CMD INSTALL --no-multiarch "$BUILD"

# --- 3. tests ---------------------------------------------------------------------------------
if [ "${SKIP_TESTS:-0}" != 1 ]; then
  echo ">> Rust unit tests"
  (cd "$BUILD/src/rust" && cargo test --release -q 2>&1 | tail -5) || echo "!! Rust tests failed"
fi
echo ">> smoke test"
Rscript -e 'suppressPackageStartupMessages(library(Nessie))
  ov <- group_halo_overlap(c(1L, 1L, -1L, 2L, 2L), c(5L, 5L, 5L, 7L, 8L))
  stopifnot(ov$halo_n[ov$halo_id == 5] == 3)
  ra <- c(10, 10.001, 10.002, 50); dec <- c(0, 0, 0.001, 20)
  cnt <- cylinder_counts(ra, dec, rep(300, 4), 1, 5)
  stopifnot(cnt[1] == 2, cnt[4] == 0)
  cat("Nessie", as.character(packageVersion("Nessie")), "OK\n")'
cd "$REPO" && python - <<'EOF'
import sys
sys.path.insert(0, "validation")
import numpy, scipy, pandas, pyarrow, sklearn, joblib, yaml   # noqa: F401
import make_collisions                                        # noqa: F401
print("python stack OK:", sys.version.split()[0])
EOF
echo
echo "Done. Activate with:  conda activate $ENV"
echo "Then see docs/QUICKSTART.md."
