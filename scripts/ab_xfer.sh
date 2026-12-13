#!/bin/bash
# Same-category transfer (evaluation only, no training): the residual trained on object X (augmentation run, weak tracking)
# applied to object Y's own nominal, in Y's in-range augmentation condition (2 x 64 episodes). Pairs: cartons, cans/cylinders.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1 GOAL_RAND_M=0.05 SHAPE_AUG=0.9,1.1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/ab_xfer; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
for pair in carton_milk:carton_oj carton_oj:carton_milk can_parmesan:bottle_bbq bottle_bbq:can_parmesan puzzle_toy:carton_milk carton_milk:puzzle_toy; do
  IFS=: read SRC DST <<< "$pair"
  for s in 0 1; do d=$E/${SRC}_on_${DST}_s$s; [ -e $d/summary.json ] && continue; rm -rf $d; rl/m2/isaac_gap.sh
    REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $DST --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed $s --num_envs 64 \
      --output $d --headless --retarget se2 --sac_checkpoint artifacts/m2/runs/abaugw_${SRC}_seed0/agent_final.pt > $d.log 2>&1
    echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; done
done
echo AB_XFER_DONE
