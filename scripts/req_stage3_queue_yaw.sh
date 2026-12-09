#!/bin/bash
# Stage 3 step 2: start position offset (within 5 cm) + start yaw (within 30 deg), true pose observed, same recipe, both objects.
cd /home/jiajia/repos/rl_residual_mimic
X="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1"
for C in bottle_bbq carton_milk; do CASE=$C MODE=rand:xy+yaw NAME=xyyaw NOISE=0 EXTRA="$X" scripts/req_stage3.sh; done
echo QUEUE_DONE
