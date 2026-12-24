# pawna: signed-mu multipoles + velocity offsets for GAMA, the 60 Sahyadri copies (with potentials),
# the 50 small-Abacus copies and the 1288 full-Abacus phases (rsd only, for the covariance).
#   bash run_gravz.sh WORK ENV_PREFIX [NPAR=12]
W=$1; PY=$2/bin/python; NPAR=${3:-12}; R=$(cd $(dirname $0); pwd)
cd $W; mkdir -p gravz/xi gravz/xi_abacus gravz/logs
{
 for g in out/gama/gama_*_groups.parquet; do n=$(basename $g _groups.parquet); echo "$g gravz/xi/$n.npz"; done
 for g in out/mocks/r*/r*_g??_groups.parquet; do n=$(basename $g _groups.parquet); echo "$g gravz/xi/$n.npz --phi gravz/phi/${n}_phi.npz"; done
 for g in out/mocks/ab*/ab*_g??_groups.parquet; do n=$(basename $g _groups.parquet); echo "$g gravz/xi/$n.npz"; done
 for g in abacus_all/out/ab*_g00_groups.parquet; do n=$(basename $g _groups.parquet); echo "$g gravz/xi_abacus/$n.npz"; done
} | xargs -P $NPAR -L 1 sh -c 'o=$1; [ -s "$1" ] || exit 0; [ -s "$2" ] && exit 0; nice '"$PY $R"'/gravz_xi.py "$@" > gravz/logs/$(basename $2 .npz).log 2>&1; echo "$(basename $2) exit $?"' sh
echo ALLDONE
