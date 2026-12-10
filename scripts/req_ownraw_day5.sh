#!/bin/bash
# Protocol 2026-12-10, main metric (position/yaw randomisation, 12800 steps, 3 training seeds): parmesan can, puzzle toy, BBQ bottle.
cd /home/jiajia/repos/rl_residual_mimic
for C in can_parmesan puzzle_toy bottle_bbq; do
ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw_stage3 PREFIX=ownrawstage3 CASE=$C MODE=rand:xy+yaw NAME=xyyaw2x NOISE=0 SEEDS="0 1 2" EXTRA="--timesteps 12800" scripts/req_own_stage3.sh
done
echo OWNRAW_DAY5_DONE
