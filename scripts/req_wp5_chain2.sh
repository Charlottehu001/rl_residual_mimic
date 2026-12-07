#!/bin/bash
# Requirement doc WP5: tracking reward on/off on the main objects (true-model nominals: milk carton, BBQ bottle), one variable vs PPO-2.
# Off arm = existing ppo2_gt_<case> (training seed 0) re-evaluated for tracking statistics; on arm = same recipe + track_obj, seed 0.
# Eval: random perturbation s0-3 x 64 + unperturbed s0 x 64; a 16-env video for s0 of every arm.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/m1_b0/nominal_gt_v14; E=artifacts/req_wp5
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() {  # case, out dir, perturb, seed, extra args
  C=$1; d=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  v=""; [ "$4" = 0 ] && [ "$3" = random ] && v="--video"
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb $3 --seed $4 --num_envs 64 $v --output $d --headless --retarget se2 "${@:5}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
}
for C in ${CASES:-carton_milk bottle_bbq}; do
  ev $C $E/gt_${C}_b1_none_s0 none 0
  for s in 0 1 2 3; do ev $C $E/gt_${C}_b1_random_s$s random $s; done
  ck=artifacts/m2/runs/ppo2_gt_$C/agent_final.pt
  ev $C $E/gt_${C}_ppo2_none_s0 none 0 --sac_checkpoint $ck
  for s in 0 1 2 3; do ev $C $E/gt_${C}_ppo2_random_s$s random $s --sac_checkpoint $ck; done
  RUN=req_track_gt_${C}_seed0; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date -u +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
    --num_envs 2048 --timesteps 6400 --seed 0 --max_lr 1e-3 --reward_terms wd_contact,action,fell,contact,lift_bonus,wd_clean,track_obj >> $RD.log 2>&1
  echo "[$RUN] train exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  ck=$RD/agent_final.pt; [ -e $ck ] || { echo "[$RUN] NO FINAL CHECKPOINT"; continue; }
  ev $C $E/gt_${C}_track_none_s0 none 0 --sac_checkpoint $ck
  for s in 0 1 2 3; do ev $C $E/gt_${C}_track_random_s$s random $s --sac_checkpoint $ck; done
done
echo REQ_WP5_CHAIN2_DONE
