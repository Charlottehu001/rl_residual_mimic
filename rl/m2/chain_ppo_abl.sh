#!/bin/bash
# PPO-1 control runs on the RGB soup-can nominal (dev object), B1-se2 base -- one variable changed per run vs PPO-1:
#   ppo1_seed1  : PPO-1 recipe, training seed 1                    (is 245/256 a lucky seed?)
#   ppo1_nowdc  : PPO-1 recipe without the wd_clean reward term    (algorithm effect alone)
#   sac3_wdc    : SAC-3 recipe plus the wd_clean reward term       (reward effect alone)
# Same evaluation protocol as chain_ppo1.sh (PHYSX_DET=0, s0-3 x 64, paired).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; C=can_soup__fh; E=artifacts/m2/ppo_v1
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
run() {  # tag, module, extra args
  tag=$1; mod=$2; shift 2; RUN=can_soup_fh_$tag; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$tag] train start $(date -u +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m $mod --run_name $RUN --case $C --nominal_root $RGB \
    --retarget se2 --headless "$@" >> $RD.log 2>&1
  echo "[$tag] train exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  ck=$RD/agent_final.pt; [ -e $ck ] || ck=$(ls $RD/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
  [ -n "$ck" ] || { echo "[$tag] NO CHECKPOINT"; return; }
  for s in 0 1 2 3; do
    d=$E/${tag}_s$s; [ -e $d/summary.json ] && continue; rl/m2/isaac_gap.sh
    v=""; [ $s = 0 ] && v="--video"
    REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $RGB --perturb random --seed $s --num_envs 64 $v \
      --output $d --headless --retarget se2 --sac_checkpoint $ck > $d.log 2>&1
    echo "[$tag] eval s$s $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
  done
}
run ppo1_seed1 rl.m2.train_ppo --num_envs 2048 --timesteps 6400 --seed 1
run ppo1_nowdc rl.m2.train_ppo --num_envs 2048 --timesteps 6400 --seed 0 --reward_terms wd_contact,action,fell,contact,lift_bonus
run sac3_wdc rl.m2.train_sac --reward_terms wd_contact,action,fell,contact,lift_bonus,wd_clean --num_envs 256 --timesteps 4500 \
  --gamma 0.99 --checkpoint_interval 500 --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0
echo PPO_ABL_DONE
