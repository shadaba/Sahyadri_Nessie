# leap: attach potentials to the 60 Sahyadri GAMA copies (3 cut-skies at a time, ~5 GB RAM each)
cd /user1/shadab/sahyadri_nessie/gravz
P=/user1/shadab/sahyadri_mocks/env/bin/python; C=/user1/shadab/sahyadri_mocks/outputs/cutsky
one() { r=$1; s=$2; nice $P code/gravz_phi.py $C/BGS_cutsky_Sahyadri_L200N2048_r${r}_snap82_fitv01spec_${s}_z0.6_r20.2_seed1.parquet phi mocks/r${r}_${s}_g??.parquet > logs_phi_r${r}_${s}.log 2>&1; }
one 3 satnfw & one 3 satparticles & one 4 satnfw & wait
one 4 satparticles & one 5 satnfw & one 5 satparticles & wait
echo PHIDONE
