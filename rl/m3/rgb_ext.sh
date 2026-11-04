#!/bin/bash
# RQ-U EXTENDED, RGB arm (protocol written in docs/paper_log.md before any perception result of these objects exists).
# For each of the 10 extended objects (first real-object demo each, the same clips as rl/m2/rqu_extended.sh):
#   1 GT nominal (demo timing/reference; oracle arm)            rl/m3/ext_nominals.py gt
#   2 RGB perception chain, frozen: artifacts/m3_rgb/m4_chain.sh (run_case -> ForeHOI -> register -> tracker v2d), camera
#     with CAMERA_UP_RULE=v1.2 (the chain version used for the OJ carton), prompt "a <HOT3D name, words reversed>."
#   3 RGB nominal v1.4                                         rl/m3/ext_nominals.py rgb
#   4 frozen U-pipeline (u-pipeline-v1) vs human-rule nominal, B1-se2, seeds 0-1 x 64 (rl/m3/rgb_ext_eval.sh)
# Any failure is recorded and kept; no clip, prompt or threshold is changed.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES CAMERA_UP_RULE=v1.2 PYTHONPATH=tools/hand_tracking_toolkit:.
PI=~/miniconda3/envs/isaaclab/bin/python
ts() { date -u +%H:%M:%S; }
while read -r NAME OID KEY CLIPS MS ME PROMPT; do
  [ -z "$NAME" ] && continue
  echo "== $NAME $(ts)"
  [ -e artifacts/m1_b0/nominal_gt_v14/$NAME/meta.json ] || $PI -m rl.m3.ext_nominals gt $NAME $OID $KEY > artifacts/m3_rgb/ext_gt_$NAME.log 2>&1 \
    || { echo "FAIL gt-nominal $NAME"; continue; }
  if [ ! -e artifacts/m3_rgb/${NAME}__fh/track_v2d/track.json ]; then
    artifacts/m3_rgb/m4_chain.sh $NAME "$CLIPS" $MS $ME "${PROMPT//_/ }" > artifacts/m3_rgb/ext_chain_$NAME.log 2>&1
    grep -E "M4_PERCEPTION_DONE|FAIL" artifacts/m3_rgb/ext_chain_$NAME.log | tail -1
  fi
  [ -e artifacts/m3_rgb/${NAME}__fh/track_v2d/track.json ] || { echo "FAIL perception $NAME"; continue; }
  [ -e artifacts/m3_rgb/nominal_rgb_v14/${NAME}__fh/meta.json ] || $PI -m rl.m3.ext_nominals rgb $NAME $OID $KEY > artifacts/m3_rgb/ext_rgbnom_$NAME.log 2>&1
  [ -e artifacts/m3_rgb/nominal_rgb_v14/${NAME}__fh/meta.json ] && echo "RGB_NOMINAL_OK $NAME" || echo "FAIL rgb-nominal $NAME: $(grep -a -E 'Error|error' artifacts/m3_rgb/ext_rgbnom_$NAME.log | tail -1 | cut -c1-160)"
done <<'EOF'
holder_black 1 1:1855 1854,1855,1856 190 246 a_black_holder.
spoon_wooden 4 4:2159 2158,2159,2160 46 408 a_wooden_spoon.
potato_masher 5 5:2124 2124,2125 30 61 a_potato_masher.
coffee_pot 7 7:2728 2727,2728,2729 212 302 a_coffee_pot.
mug_patterned 8 8:1946 1945,1946,1947 208 287 a_patterned_mug.
mug_white 9 9:3246 3245,3246 233 283 a_white_mug.
vase 16 16:1895 1894,1895,1896 231 269 a_vase.
holder_gray 25 25:2076 2075,2076,2077 368 424 a_gray_holder.
dino_toy 27 27:2203 2203,2204 42 123 a_dino_toy.
puzzle_toy 30 30:2113 2112,2113 247 276 a_puzzle_toy.
EOF
echo PERCEPTION_EXT_DONE $(ts)
rl/m3/rgb_ext_eval.sh
