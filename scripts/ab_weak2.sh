#!/bin/bash
# Side comparison (not a protocol change): same A-to-B run as ab_main.sh but with the default (weak) tracking term
# (weight 0.1, kernel 3 cm / 0.3 rad), on the two objects where the selected recipe failed (BBQ bottle 0 %, puzzle toy 1 %).
# Runs beside the queue (no GPU lock).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/ab_weak; mkdir -p $E
TERMS=action,fell,contact,lift_bonus,track_obj,palm,reach,place
ev() { d=$1; C=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed $3 --num_envs 64 --dump_traj \
    --output $d --headless --retarget se2 "${@:4}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for C in carton_milk carton_oj can_parmesan; do
  RUN=abweak_${C}_seed0; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 21600 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
    --num_envs 2048 --timesteps 12800 --seed 0 --max_lr 1e-3 --perturb rand:xy+yaw --no_obs_noise --reward_terms $TERMS >> $RD.log 2>&1
  echo "[$RUN] train exit $(date +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  [ -e $RD/agent_final.pt ] && for s in 0 1 2 3; do ev $E/${C}_res0_s$s $C $s --sac_checkpoint $RD/agent_final.pt; done
done
echo AB_WEAK2_DONE
