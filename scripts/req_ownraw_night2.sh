#!/bin/bash
# Night queue 2 (uncorrected own-perception nominals only):
# (1) orange juice carton: position/yaw randomisation, nominal vs residual (seed 0)
# (2) milk carton: same randomisation, residual trained 2x longer (12800 steps) - one variant, tests whether the 6400-step budget was the limit
cd /home/jiajia/repos/rl_residual_mimic
E=artifacts/req_ownraw_stage3
ROOT=artifacts/req_wp4/nominal_own_v1 E=$E PREFIX=ownrawstage3 CASE=carton_oj MODE=rand:xy+yaw NAME=xyyaw NOISE=0 SEEDS="0" scripts/req_own_stage3.sh
for s in 0 1 2 3; do ln -sfn carton_milk_xyyaw_nominal_s$s $E/carton_milk_xyyaw2x_nominal_s$s; done
ROOT=artifacts/req_wp4/nominal_own_v1 E=$E PREFIX=ownrawstage3 CASE=carton_milk MODE=rand:xy+yaw NAME=xyyaw2x NOISE=0 SEEDS="0" EXTRA="--timesteps 12800" scripts/req_own_stage3.sh
echo OWNRAW_NIGHT2_DONE
