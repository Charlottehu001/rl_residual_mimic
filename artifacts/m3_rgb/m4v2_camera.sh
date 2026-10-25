#!/bin/bash
# camera_motion v1.2 (CAMERA_UP_RULE=v1.2) on the ForeHOI-line cases -> forehoi/<obj>/camera_v12, then isolated GT up check
cd /home/jiajia/repos/rl_residual_mimic
HM=tools/hand_mesh_env/bin/python; export PYTHONPATH=. CAMERA_UP_RULE=v1.2
S=/tmp/claude-1001/-home-jiajia-repos-rl-residual-mimic/dc2e845b-86b0-46c6-aa9f-e0d7c6d061cb/scratchpad
for x in "can_soup can_soup 2035,2036,2037" "bottle_bbq bottle_bbq 2348,2349" "carton_milk carton_milk__unocc 2075,2076" \
         "bottle_ranch bottle_ranch 2186,2187,2188" "carton_oj carton_oj 2230,2231,2232" "whiteboard_eraser whiteboard_eraser 2812,2813,2814" "mouse mouse 3346,3347,3348"; do
  set -- $x; o=$1; M=artifacts/m3_rgb/$2; F=artifacts/m3_rgb/forehoi/$o
  OFF=$(python3 -c "import json;print(json.load(open('$M/local/offset.json'))['run_offset'])")
  IN=$(python3 -c "import json;r=json.load(open('$M/hand_ruler/hand_ruler.json'));print(int(r['frames'][-1].split('.')[0]))")
  [ -e $F/camera_v12/camera_motion.npz ] || flock artifacts/m3_rgb/.gpu.lock $HM -m perception.camera_motion $M/frames $IN $M/sam2/masks $M/hands/hands.npz $F/track_v2d $F/camera_v12 $OFF > $F/camera_v12.log 2>&1
  a=$(~/miniconda3/envs/isaaclab/bin/python scripts/eval_m3_camera.py $F/camera $3 $S/c_$o.png 2>/dev/null | grep -o '"up_error_deg": [0-9.]*' | cut -d' ' -f2)
  b=$(~/miniconda3/envs/isaaclab/bin/python scripts/eval_m3_camera.py $F/camera_v12 $3 $S/c12_$o.png 2>/dev/null | grep -o '"up_error_deg": [0-9.]*' | cut -d' ' -f2)
  echo "$o up error deg  v1.1 ${a:0:5}  v1.2 ${b:0:5}"
done
