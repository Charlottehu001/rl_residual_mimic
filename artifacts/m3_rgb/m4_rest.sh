#!/bin/bash
# M4 attempt 3 for the objects not yet through perception (carton_oj OOM'd in attempt 2; GPU lock added)
cd /home/jiajia/repos/rl_residual_mimic
artifacts/m3_rgb/m4_chain.sh carton_oj "2230,2231,2232" 163 258 "an orange juice carton."
artifacts/m3_rgb/m4_chain.sh whiteboard_eraser "2812,2813,2814" 179 302 "a whiteboard eraser."
artifacts/m3_rgb/m4_chain.sh mouse "3346,3347,3348" 229 302 "a computer mouse."
for o in carton_oj whiteboard_eraser mouse; do
  [ -e artifacts/m3_rgb/${o}__fh/track_v2d/track.json ] || { echo "SKIP nominal $o (no perception)"; continue; }
  NOMINAL_WITHDRAW=retreat PYTHONPATH=tools/hand_tracking_toolkit:. ~/miniconda3/envs/isaaclab/bin/python -m rl.m3.rgb_nominal ${o}__fh 2>&1 | grep -v -i warn | tail -2 || echo "FAIL nominal $o"
done
echo M4_ALL_DONE
