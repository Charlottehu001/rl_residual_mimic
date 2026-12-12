#!/bin/bash
# Augmentation run with the weak tracking term (recipe of record from 2026-12-12: default --track_w 0.1, kernel 3 cm / 0.3 rad).
# Same conditions and evaluation draws as ab_aug.sh; the fixed-replay and nominal rows do not depend on the recipe and are taken
# from artifacts/ab_aug. One residual per object, one seed, 12800 steps.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/ab_augw; mkdir -p $E
TERMS=action,fell,contact,lift_bonus,track_obj,palm,reach,place
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() { d=$1; C=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed $3 --num_envs 64 --dump_traj \
    --output $d --headless "${@:4}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for C in ${CASES:-bottle_bbq puzzle_toy carton_milk carton_oj can_parmesan}; do
  export GOAL_RAND_M=0.05 SHAPE_AUG=0.9,1.1
  RUN=abaugw_${C}_seed0; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
    --num_envs 2048 --timesteps 12800 --seed 0 --max_lr 1e-3 --perturb rand:xy+yaw --no_obs_noise --reward_terms $TERMS >> $RD.log 2>&1
  echo "[$RUN] train exit $(date +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  [ -e $RD/agent_final.pt ] || { echo "[$RUN] NO FINAL CHECKPOINT"; continue; }
  for s in 0 1 2 3; do ev $E/${C}_res0_s$s $C $s --retarget se2 --sac_checkpoint $RD/agent_final.pt; done
  export GOAL_RAND_M=0.08 SHAPE_AUG=0.85,1.15
  for s in 0 1; do ev $E/${C}_wide_res0_s$s $C $s --retarget se2 --sac_checkpoint $RD/agent_final.pt; done
  echo "AB_AUGW_CASE_DONE $C"
done
echo AB_AUGW_DONE
