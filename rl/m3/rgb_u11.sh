#!/bin/bash
# U-pipeline v1.1 (POST-HOC, labelled): RGB nominals with a placeholder grasp where the human-rule grasp could not be planned
# (rl/m3/rgb_nominal.py U_PLACEHOLDER_GRASP=1). Perception outputs are the frozen-chain ones already computed; nothing else changes.
cd /home/jiajia/repos/rl_residual_mimic
export U_PLACEHOLDER_GRASP=1 NOMINAL_WITHDRAW=retreat PYTHONPATH=tools/hand_tracking_toolkit:. RGBNOM_OUT=artifacts/m3_rgb/nominal_rgb_v14_u11
PI=~/miniconda3/envs/isaaclab/bin/python; mkdir -p $RGBNOM_OUT
while read -r NAME OID KEY PROPER; do
  [ -e $RGBNOM_OUT/${NAME}__fh/meta.json ] || $PI -m rl.m3.ext_nominals rgb $NAME $OID $KEY < /dev/null > artifacts/m3_rgb/u11_rgbnom_$NAME.log 2>&1
  if [ -e $RGBNOM_OUT/${NAME}__fh/meta.json ]; then [ $NAME != $PROPER ] && ln -sfn ${NAME}__fh $RGBNOM_OUT/${PROPER}__fh; echo "U11_NOMINAL_OK $PROPER"
  else echo "FAIL u11 $PROPER: $(grep -a -E 'Error' artifacts/m3_rgb/u11_rgbnom_$NAME.log | tail -1 | cut -c1-150)"; fi
done <<'LIST'
holder_black 1 1:1855 holder_black
o_masher 5 5:2124 potato_masher
mug_white 9 9:3246 mug_white
older_gray 25 25:2076 holder_gray
dino_toy 27 27:2203 dino_toy
zzle_toy 30 30:2113 puzzle_toy
whiteboard_eraser 29 held-out whiteboard_eraser
mouse 31 held-out mouse
LIST
echo U11_DONE
