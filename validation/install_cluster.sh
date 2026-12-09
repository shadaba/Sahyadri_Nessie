#!/bin/bash
# Build and install this Nessie fork into the cluster conda env (pride/leap share /user1).
# Usage (on pride): bash /user1/shadab/sahyadri_nessie/Nessie/validation/install_cluster.sh
set -euo pipefail
BASE=/user1/shadab/sahyadri_nessie
source /user1/shadab/miniforge3/etc/profile.d/conda.sh
conda activate $BASE/env
export NOT_CRAN=true            # keep cargo's cache in ~/.cargo between builds
export CARGO_HOME=$BASE/cargo_home
cd $BASE/Nessie
R CMD INSTALL --no-multiarch --no-test-load . 2>&1 | tail -20
Rscript -e 'library(Nessie); x <- group_halo_overlap(c(1L,1L,-1L,2L,2L), c(5L,5L,5L,7L,8L)); str(x)'
