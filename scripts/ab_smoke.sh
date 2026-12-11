#!/bin/bash
# Smoke test of the A-to-B task (user decision 2026-12-11): episode ends before the scripted withdraw, success = 7 checks,
# reward without withdraw terms and with the requirement doc's approach ('reach') and arrive ('place') progress terms.
# One object (milk carton), one seed, position/yaw randomisation, 6400 steps. Runs beside the queue (no GPU lock).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/ab_smoke; mkdir -p $E
C=${CASE:-carton_milk}; TERMS=action,fell,contact,lift_bonus,track_obj,palm,reach,place
ev() { d=$1; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed 0 --num_envs 64 --dump_traj \
    --output $d --headless --retarget se2 "${@:2}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
ev $E/${C}_nominal
RUN=absmoke_${C}_seed0; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
echo "[$RUN] train start $(date +%H:%M:%S)"; rl/m2/isaac_gap.sh
[ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
  --num_envs 2048 --timesteps 6400 --seed 0 --max_lr 1e-3 --perturb rand:xy+yaw --no_obs_noise --reward_terms $TERMS \
  --track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1 >> $RD.log 2>&1
echo "[$RUN] train exit $(date +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
[ -e $RD/agent_final.pt ] && ev $E/${C}_res0 --sac_checkpoint $RD/agent_final.pt
echo AB_SMOKE_DONE
