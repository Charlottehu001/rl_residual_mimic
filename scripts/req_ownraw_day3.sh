#!/bin/bash
# Queue 3 (uncorrected own-perception nominals, position/yaw randomisation, 12800 training steps = the budget that worked on the milk carton):
# (1) orange juice carton seed 0   (2) milk carton seeds 1, 2
cd /home/jiajia/repos/rl_residual_mimic
E=artifacts/req_ownraw_stage3
for s in 0 1 2 3; do ln -sfn carton_oj_xyyaw_nominal_s$s $E/carton_oj_xyyaw2x_nominal_s$s; done
ROOT=artifacts/req_wp4/nominal_own_v1 E=$E PREFIX=ownrawstage3 CASE=carton_oj MODE=rand:xy+yaw NAME=xyyaw2x NOISE=0 SEEDS="0" EXTRA="--timesteps 12800" scripts/req_own_stage3.sh
ROOT=artifacts/req_wp4/nominal_own_v1 E=$E PREFIX=ownrawstage3 CASE=carton_milk MODE=rand:xy+yaw NAME=xyyaw2x NOISE=0 SEEDS="1 2" EXTRA="--timesteps 12800" scripts/req_own_stage3.sh
echo OWNRAW_DAY3_DONE
