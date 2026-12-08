#!/bin/bash
# Requirement-conform configuration: WP4-mapped nominals (artifacts/req_wp4/nominal_req_v3, true object model) + residual PPO with
# the object-trajectory tracking reward (WP5). Per object: B1-se2 base (no residual) and the residual, training seed 0.
# Eval: unperturbed s0 x 64 and random perturbation s0-3 x 64 (video for s0).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_req_v3; E=artifacts/req_wp5
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() {  # case, out dir, perturb, seed, extra args
  C=$1; d=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  v=""; [ "$4" = 0 ] && [ "$3" = random ] && v="--video"
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb $3 --seed $4 --num_envs 64 $v --output $d --headless --retarget se2 "${@:5}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
}
for C in ${CASES:-carton_milk bottle_bbq carton_oj}; do
  ev $C $E/req3_${C}_b1_none_s0 none 0
  for s in 0 1 2 3; do ev $C $E/req3_${C}_b1_random_s$s random $s; done
  RUN=req3_track_${C}_seed0; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date -u +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
    --num_envs 2048 --timesteps 6400 --seed 0 --max_lr 1e-3 --reward_terms wd_contact,action,fell,contact,lift_bonus,wd_clean,track_obj >> $RD.log 2>&1
  echo "[$RUN] train exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  ck=$RD/agent_final.pt; [ -e $ck ] || { echo "[$RUN] NO FINAL CHECKPOINT"; continue; }
  ev $C $E/req3_${C}_track_none_s0 none 0 --sac_checkpoint $ck
  for s in 0 1 2 3; do ev $C $E/req3_${C}_track_random_s$s random $s --sac_checkpoint $ck; done
done
echo REQ_WP5_CHAIN3_DONE
