#!/bin/bash
# Stage 1 with the selected recipe (track_obj weight 1.0, kernel 1 cm / 0.1 rad): BBQ bottle seeds 1, 2, then milk carton seeds 0-2.
cd /home/jiajia/repos/rl_residual_mimic
X="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1"
TAG=w1sharp SEEDS="1 2" EXTRA="$X" CASE=bottle_bbq scripts/req_stage1.sh
TAG=w1sharp SEEDS="0 1 2" EXTRA="$X" CASE=carton_milk scripts/req_stage1.sh
echo QUEUE_DONE
