#!/bin/bash
# A-to-B task with augmentation (user decision 2026-12-11): one residual per object, one seed, 12800 steps, trained with
# start pose +-5 cm / +-30 deg, goal (point B) offset <= 5 cm and per-axis size scale 0.9-1.1. Tested on unseen draws:
#   in range (4 x 64): fixed replay (1 x 64), re-targeted nominal, + residual;   wider range (2 x 64): goal <= 8 cm, size 0.85-1.15.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/ab_aug; mkdir -p $E
TERMS=action,fell,contact,lift_bonus,track_obj,palm,reach,place
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() { d=$1; C=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed $3 --num_envs 64 --dump_traj \
    --output $d --headless "${@:4}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for C in ${CASES:-carton_milk bottle_bbq puzzle_toy carton_oj can_parmesan}; do
  export GOAL_RAND_M=0.05 SHAPE_AUG=0.9,1.1
  ev $E/${C}_fixed_s0 $C 0
  for s in 0 1 2 3; do ev $E/${C}_nominal_s$s $C $s --retarget se2; done
  RUN=abaug_${C}_seed0; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
    --num_envs 2048 --timesteps 12800 --seed 0 --max_lr 1e-3 --perturb rand:xy+yaw --no_obs_noise --reward_terms $TERMS \
    --track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1 >> $RD.log 2>&1
  echo "[$RUN] train exit $(date +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  [ -e $RD/agent_final.pt ] || { echo "[$RUN] NO FINAL CHECKPOINT"; continue; }
  for s in 0 1 2 3; do ev $E/${C}_res0_s$s $C $s --retarget se2 --sac_checkpoint $RD/agent_final.pt; done
  export GOAL_RAND_M=0.08 SHAPE_AUG=0.85,1.15
  for s in 0 1; do ev $E/${C}_wide_nominal_s$s $C $s --retarget se2; ev $E/${C}_wide_res0_s$s $C $s --retarget se2 --sac_checkpoint $RD/agent_final.pt; done
  echo "AB_AUG_CASE_DONE $C"
done
echo AB_AUG_DONE
