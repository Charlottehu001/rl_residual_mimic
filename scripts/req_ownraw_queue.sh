#!/bin/bash
# Residual on the own-perception nominals WITHOUT the hand-written fixes (nominal_own_v1: raw HaWoR hand, no contact prior, no antipodal fix).
# Open-loop these nominals fail 0/16 on both objects; question: does the residual alone turn them into successes?
cd /home/jiajia/repos/rl_residual_mimic
for C in carton_milk bottle_bbq; do
  ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw CASE=$C SEEDS="0" TAG=ownraw EXTRA="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1" bash scripts/req_own.sh
done
echo OWNRAW_QUEUE_DONE
