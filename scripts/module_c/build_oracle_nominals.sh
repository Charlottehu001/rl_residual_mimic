#!/bin/bash
cd /home/jiajia/repos/rl_residual_mimic
PI=~/miniconda3/envs/isaaclab/bin/python
for tag in __oz __om; do ROOTN=artifacts/m3_rgb/nominal_rgb_v14_oc; L=artifacts/module_c/oracle_nominal; mkdir -p $ROOTN
for b in $(ls artifacts/m1_b0/nominal_gt_v14); do [ -e artifacts/m3_rgb/${b}${tag}/track_v2d/track.json ] || continue
  [ -e $ROOTN/${b}${tag}/meta.json ] || NOMINAL_WITHDRAW=retreat PYTHONPATH=tools/hand_tracking_toolkit:. $PI -c "
import sys,json;sys.setrecursionlimit(10000)
from pathlib import Path
import rl.m1.gt_nominal as G, rl.m3.rgb_nominal as RN
G.IDS.setdefault('$b',int(json.load(open('artifacts/m1_b0/nominal_gt_v14/$b/meta.json'))['clip_key'].split(':')[0]))
RN.OUT=Path('$ROOTN'); RN.build('${b}${tag}')" > $L/nominal_${b}${tag}.log 2>&1
  [ -e $ROOTN/${b}${tag}/meta.json ] && echo "OK ${b}${tag}" || echo "FAIL ${b}${tag}: $(grep -a -E 'Error|SystemExit|assert' $L/nominal_${b}${tag}.log | tail -1 | cut -c1-160)"
done; done
echo BUILD_DONE
