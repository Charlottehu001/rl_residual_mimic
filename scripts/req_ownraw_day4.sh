#!/bin/bash
# Protocol 2026-12-10: orange juice carton, randomisation, 12800 steps, training seeds 1 and 2 (seed 0 gave 1 %).
cd /home/jiajia/repos/rl_residual_mimic
until grep -q OWNRAW_DAY3_DONE artifacts/req_ownraw_day3.log; do sleep 120; done
ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw_stage3 PREFIX=ownrawstage3 CASE=carton_oj MODE=rand:xy+yaw NAME=xyyaw2x NOISE=0 SEEDS="1 2" EXTRA="--timesteps 12800" scripts/req_own_stage3.sh
echo OWNRAW_DAY4_DONE
