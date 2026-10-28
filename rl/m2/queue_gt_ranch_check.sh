#!/bin/bash
# RQ-P validity check (not tuning): is the ideal-perception ranch failure an execution artefact of se2r? B0 and B1-se2 on GT ranch.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 REC_CAM=object
P=~/miniconda3/envs/isaaclab/bin/python; GT=artifacts/m1_b0/nominal_gt_v14; E=artifacts/m2/gt_ranch_check; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
for arm in B0 B1se2; do for s in 0 1; do
  o=$E/${arm}_s$s; [ -e $o/summary.json ] && continue; rl/m2/isaac_gap.sh
  x=""; [ $arm = B1se2 ] && x="--retarget se2"; v=""; [ $s = 0 ] && v="--video"
  timeout -s KILL 2400 $P -m rl.m2.eval --case bottle_ranch --nominal_root $GT --perturb random --seed $s --num_envs 64 $x $v --output $o --headless > $o.log 2>&1
  echo "[gtcheck] $arm s$s $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
done; done
echo GTCHECK_DONE
