#!/bin/bash
# RQ-U FINAL (charter M4): one frozen run of the U-pipeline on the held-out objects. Written and committed BEFORE any
# held-out result of this pipeline exists; nothing in the pipeline may change after this commit (docs/freeze/U-PIPELINE-v1.md).
#
# Per held-out case, fully automatic:
#   1 perception/u_grasp_gen.py   GraspGenX (robotiq_2f_85) on the merged 3-camera robot-side depth cloud (arm A)
#   2 perception/u_proxy_cases.py top-5 feasible + IK-reachable candidates + the human-demo grasp, each simulated on the
#                                 convex hull of the observed cloud (no CAD)
#   3 proxy evals, verification seed 100, 32 envs (never a reporting seed)
#   4 perception/u_proxy_pick.py  highest proxy success -> regrasped nominal
#   5 report: U-pipeline vs the human-rule nominal, both B1-se2, seeds 0-3 x 64, paired episodes
# Arms: RGB (nominal_rgb_v14: bottle_ranch__fh, carton_oj__fh12 -- the held-out objects whose RGB chain produced a nominal)
#       ideal perception / oracle (nominal_gt_v14: all 5 held-out objects; labelled, never mixed with the RGB arm)
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 PIP_CONFIG_FILE=/dev/null
PI=~/miniconda3/envs/isaaclab/bin/python; PG=tools/graspgenx_env/bin/python
F=artifacts/rqu_final; mkdir -p $F
ts() { date -u +%H:%M:%S; }
CASES="rgb:artifacts/m3_rgb/nominal_rgb_v14:bottle_ranch__fh rgb:artifacts/m3_rgb/nominal_rgb_v14:carton_oj__fh12
gt:artifacts/m1_b0/nominal_gt_v14:bottle_ranch gt:artifacts/m1_b0/nominal_gt_v14:carton_oj gt:artifacts/m1_b0/nominal_gt_v14:can_tomato_sauce
gt:artifacts/m1_b0/nominal_gt_v14:whiteboard_eraser gt:artifacts/m1_b0/nominal_gt_v14:mouse"
# 1-2 on CPU/GPU (grasp model), no simulation
for x in $CASES; do arm=${x%%:*}; rest=${x#*:}; root=${rest%%:*}; c=${rest#*:}
  G=$F/grasps/${arm}_$c.json; mkdir -p $F/grasps
  [ -e $G ] || $PG perception/u_grasp_gen.py $root/$c $G --arm A 2>&1 | grep -E "arm A|Error"
  $PI -m perception.u_proxy_cases $root/$c $G $F/proxy_$arm 5 2>&1 | grep -E "__k|Error|NO_"
done
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() {  # out root case seed nenv
  local o=$1; [ -e $o/summary.json ] && return; mkdir -p $(dirname $o); rl/m2/isaac_gap.sh
  local v=""; [ "$4" = 0 ] && v="--video"
  REC_CAM=object timeout -s KILL 2400 $PI -m rl.m2.eval --case $3 --nominal_root $2 --retarget se2 --perturb random --seed $4 --num_envs $5 $v --output $o --headless > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
}
# 3 proxy verification
for arm in rgb gt; do for d in $F/proxy_$arm/*; do ev $F/proxy_eval_$arm/$(basename $d) $F/proxy_$arm $(basename $d) 100 32; done; done
# 4 pick
for x in $CASES; do arm=${x%%:*}; rest=${x#*:}; root=${rest%%:*}; c=${rest#*:}
  $PI -m perception.u_proxy_pick $root/$c $F/grasps/${arm}_$c.json $F/proxy_$arm $F/proxy_eval_$arm $F/nominal_U_$arm 2>&1 | grep picked
done
# 5 report evals
for x in $CASES; do arm=${x%%:*}; rest=${x#*:}; root=${rest%%:*}; c=${rest#*:}
  for s in 0 1 2 3; do
    ev $F/eval/U_${arm}_${c}_s$s $F/nominal_U_$arm $c $s 64
    ev $F/eval/HUMAN_${arm}_${c}_s$s $root $c $s 64
  done
done
echo RQU_FINAL_DONE $(ts)
