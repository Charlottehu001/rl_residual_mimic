#!/bin/bash
# Requirement doc WP5 / Phase 5: object-trajectory tracking reward on/off (one variable vs PPO-2), unperturbed success, tracking statistics.
# Dev object: RGB soup can (HOT3D dev pool, post-hoc). Eval: random perturbation s0-3 x 64 (paired with artifacts/m2/ppo_v1) + unperturbed s0 x 64.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; C=can_soup__fh; E=artifacts/req_wp5
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() {  # out dir, perturb, seed, extra args
  d=$1; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $RGB --perturb $2 --seed $3 --num_envs 64 --output $d --headless --retarget se2 "${@:4}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
}
# 1) arms that already exist: B1-se2 base and PPO-2 (tracking term off), re-evaluated to get tracking statistics + unperturbed success
ev $E/b1_none_s0 none 0
for s in 0 1 2 3; do ev $E/b1_random_s$s random $s; done
for sd in 0 1 2; do ck=artifacts/m2/runs/can_soup_fh_ppo2_seed$sd/agent_final.pt
  ev $E/ppo2_seed${sd}_none_s0 none 0 --sac_checkpoint $ck
  for s in 0 1 2 3; do ev $E/ppo2_seed${sd}_random_s$s random $s --sac_checkpoint $ck; done; done
# 2) PPO-2 recipe + track_obj (requirement formula), 3 training seeds
for sd in 0 1 2; do RUN=req_track_can_soup_seed$sd; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date -u +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $RGB --retarget se2 --headless \
    --num_envs 2048 --timesteps 6400 --seed $sd --max_lr 1e-3 --reward_terms wd_contact,action,fell,contact,lift_bonus,wd_clean,track_obj >> $RD.log 2>&1
  echo "[$RUN] train exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  ck=$RD/agent_final.pt; [ -e $ck ] || { echo "[$RUN] NO FINAL CHECKPOINT"; continue; }
  ev $E/track_seed${sd}_none_s0 none 0 --sac_checkpoint $ck
  for s in 0 1 2 3; do ev $E/track_seed${sd}_random_s$s random $s --sac_checkpoint $ck; done; done
echo REQ_WP5_DONE
