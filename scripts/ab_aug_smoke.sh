#!/bin/bash
# Plumbing check of the augmentation switches (nominal only, 16 episodes each, milk carton, A-to-B task):
# fixed replay (no re-targeting) vs re-targeted nominal, with goal offset and per-axis size scale. Waits for the GPU lock.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/ab_aug_smoke; mkdir -p $E; C=carton_milk
ev() { d=$1; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed 0 --num_envs 16 --video \
    --output $d --headless "${@:2}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
ev $E/fixed_replay
GOAL_RAND_M=0.05 ev $E/goal_fixed_replay
GOAL_RAND_M=0.05 ev $E/goal_retarget --retarget se2
SHAPE_AUG=0.9,1.1 ev $E/shape_retarget --retarget se2
echo AB_AUG_SMOKE_DONE
