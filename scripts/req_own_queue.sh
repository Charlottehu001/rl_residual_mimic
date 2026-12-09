#!/bin/bash
# End-to-end chain with own perception: residual (selected stage-1 recipe) on the own-perception nominals, one seed per object first.
cd /home/jiajia/repos/rl_residual_mimic
for C in bottle_bbq carton_milk; do
  CASE=$C SEEDS="0" TAG=own EXTRA="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1" bash scripts/req_own.sh
done
echo OWN_QUEUE_DONE
