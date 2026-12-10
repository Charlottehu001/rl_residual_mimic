#!/bin/bash
# Night queue on the UNCORRECTED own-perception nominals (nominal_own_v1), milk carton (residual turned 0/16 into 13/16 with seed 0):
# 1) start position (<= 5 cm) + start yaw (<= 30 deg) randomisation, nominal vs nominal + residual, 4 x 64 episodes, training seed 0
# 2) two more training seeds without perturbation (is 0/16 -> 13/16 reproducible?)
cd /home/jiajia/repos/rl_residual_mimic
X="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1"
for C in ${CASES:-carton_milk}; do
  ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw_stage3 PREFIX=ownrawstage3 CASE=$C MODE=rand:xy+yaw NAME=xyyaw NOISE=0 SEEDS="0" EXTRA="$X" scripts/req_own_stage3.sh
  ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw CASE=$C SEEDS="1 2" TAG=ownraw EXTRA="$X" bash scripts/req_own.sh
done
echo OWNRAW_NIGHT_DONE
