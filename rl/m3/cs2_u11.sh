#!/bin/bash
# Module D contact-depth v1 (__cs2) + the frozen U-pipeline v1.1 (grasp re-planning, placeholder grasp where the human-rule grasp
# cannot be planned): dev-pool objects whose registration is now corrected but whose human grasp is not executable by the gripper.
# Same steps as rl/m3/rgb_u11.sh + rl/m3/rgb_u11_eval.sh, only the perception case tag differs (__cs2 instead of __fh). POST-HOC, dev pool.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 PIP_CONFIG_FILE=/dev/null
PI=~/miniconda3/envs/isaaclab/bin/python; PG=tools/graspgenx_env/bin/python
ROOTN=artifacts/m3_rgb/nominal_rgb_v14_u11cs2; F=artifacts/module_d/cs2/u11; mkdir -p $ROOTN $F/grasps
ts() { date -u +%H:%M:%S; }
for b in carton_oj mouse older_gray whiteboard_eraser; do
  [ -e $ROOTN/${b}__cs2/meta.json ] || U_PLACEHOLDER_GRASP=1 NOMINAL_WITHDRAW=retreat PYTHONPATH=tools/hand_tracking_toolkit:. $PI -c "
import sys,json;sys.setrecursionlimit(10000)
from pathlib import Path
import rl.m1.gt_nominal as G, rl.m3.rgb_nominal as RN
G.IDS.setdefault('$b',int(json.load(open('artifacts/m1_b0/nominal_gt_v14/$b/meta.json'))['clip_key'].split(':')[0]))
RN.OUT=Path('$ROOTN'); RN.build('${b}__cs2')" > $F/nominal_$b.log 2>&1
  [ -e $ROOTN/${b}__cs2/meta.json ] && echo "U11_NOMINAL_OK $b" || echo "FAIL u11 $b: $(grep -a Error $F/nominal_$b.log | tail -1 | cut -c1-150)"
done
CASES=$(for b in carton_oj mouse older_gray whiteboard_eraser; do [ -e $ROOTN/${b}__cs2/meta.json ] && echo -n "${b}__cs2 "; done)
for c in $CASES; do
  G=$F/grasps/rgb_$c.json
  [ -e $G ] || $PG perception/u_grasp_gen.py $ROOTN/$c $G --arm A 2>&1 | grep -E "arm A|Error"
  $PI -m perception.u_proxy_cases $ROOTN/$c $G $F/proxy_rgb 5 2>&1 | grep -E "__k|Error|NO_"
done
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() {  # out root case seed nenv
  local o=$1; [ -e $o/summary.json ] && return; mkdir -p $(dirname $o); rl/m2/isaac_gap.sh
  local v=""; [ "$4" = 0 ] && v="--video"
  REC_CAM=object timeout -s KILL 2400 $PI -m rl.m2.eval --case $3 --nominal_root $2 --retarget se2 --perturb random --seed $4 --num_envs $5 $v --output $o --headless > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
}
for d in $F/proxy_rgb/*; do ev $F/proxy_eval_rgb/$(basename $d) $F/proxy_rgb $(basename $d) 100 32; done
for c in $CASES; do
  $PI -m perception.u_proxy_pick $ROOTN/$c $F/grasps/rgb_$c.json $F/proxy_rgb $F/proxy_eval_rgb $F/nominal_U_rgb 2>&1 | grep picked
done
for c in $CASES; do for s in 0 1; do ev $F/eval/U_rgb_${c}_s$s $F/nominal_U_rgb $c $s 64; done; done
echo CS2_U11_DONE $(ts)
