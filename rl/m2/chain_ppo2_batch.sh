#!/bin/bash
# PPO-2 charter cells (RQ1/RQ2 RGB arm, RQ-P ideal-perception arm): PPO-2 recipe (PPO-1 + KL-adaptive lr capped at 1e-3), one residual
# per dev object, training seed 0; evaluation = charter_batch.sh protocol (PHYSX_DET=0, REC_CAM=object, s0-3 x 64) so every episode
# pairs with artifacts/m2/charter_v1/{B1,RES}_<arm>_<case>_s*.  First: wd_clean ablation on the RGB can (PPO-2 without wd_clean).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; GT=artifacts/m1_b0/nominal_gt_v14
E=artifacts/m2/ppo_v2; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
run() {  # tag root case, then extra train args
  tag=$1; root=$2; c=$3; shift 3; RUN=ppo2_$tag; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$tag] train start $(date -u +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $c --nominal_root $root \
    --retarget se2 --num_envs 2048 --timesteps 6400 --seed 0 --max_lr 1e-3 --headless "$@" >> $RD.log 2>&1
  echo "[$tag] train exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  [ -e $RD/agent_final.pt ] || { echo "[$tag] NO FINAL CHECKPOINT"; return; }
  for s in 0 1 2 3; do
    d=$E/PPO_${tag}_s$s; [ -e $d/summary.json ] && continue; rl/m2/isaac_gap.sh
    v=""; [ $s = 0 ] && v="--video"
    REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root $root --perturb random --seed $s --num_envs 64 $v \
      --output $d --headless --retarget se2 --sac_checkpoint $RD/agent_final.pt > $d.log 2>&1
    echo "[$tag] eval s$s $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
  done
}
run nowdc_rgb_can_soup__fh $RGB can_soup__fh --reward_terms wd_contact,action,fell,contact,lift_bonus
run rgb_bottle_bbq__fh $RGB bottle_bbq__fh
run rgb_carton_milk__fh $RGB carton_milk__fh
run gt_can_soup $GT can_soup
run gt_bottle_bbq $GT bottle_bbq
run gt_carton_milk $GT carton_milk
echo PPO2_BATCH_DONE
