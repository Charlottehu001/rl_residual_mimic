#!/bin/bash
# RQ1 from-scratch baseline, hand-over at 'close': evaluate the checkpoint at the training-success peak (step 3200, chosen from the
# training curve only) in addition to the final one, so the baseline is reported at its best. Same protocol as chain_scratch_pg.sh.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; C=can_soup__fh; E=artifacts/m2/scratch_v1
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ck=artifacts/m2/runs/can_soup_fh_scratch_pg_1x/checkpoints/agent_3200.pt
for s in 0 1 2 3; do
  d=$E/scratch_pg_1x_ck3200_s$s; [ -e $d/summary.json ] && continue; rl/m2/isaac_gap.sh
  v=""; [ $s = 0 ] && v="--video"
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $RGB --perturb random --seed $s --num_envs 64 $v \
    --output $d --headless --retarget se2 --scratch --scratch_from close --sac_checkpoint $ck > $d.log 2>&1
  echo "[scratch_pg_1x_ck3200] eval s$s $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
done
echo SCRATCH_PEAK_DONE
