#!/bin/bash
# RQ1 "RL from scratch" baseline on the RGB soup-can nominal (dev object), paired with charter_v1 / PPO-2.
# One variable vs PPO-2: the policy is not a residual on the nominal -- from 'descend' on it owns the TCP/width command
# (ResidualEnv scratch=True; Human2Sim2Robot-style recipe, arXiv 2504.12609: start at the pre-manipulation pose, dense
# object-trajectory reward). Same env, perturbations, observation noise, success checks, PPO settings and lr cap as PPO-2.
#   scratch_1x : same sample budget as PPO-2 (6400 timesteps x 2048 envs)
#   scratch_4x : 4x the budget (sample-efficiency point)
# Evaluation as chain_ppo2.sh (PHYSX_DET=0, s0-3 x 64, paired by episode).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; C=can_soup__fh; E=artifacts/m2/scratch_v1
mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
run() {  # tag, timesteps, time limit [s], hand-over phase
  tag=$1; RUN=can_soup_fh_$tag; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$tag] train start $(date -u +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL $3 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $RGB \
    --retarget se2 --scratch --scratch_from ${4:-descend} --num_envs 2048 --timesteps $2 --seed 0 --max_lr 1e-3 --init_std 0.5 --max_std 1.0 \
    --reward_terms track,place,contact,lift_bonus,wd_contact,wd_clean,fell --dense_mode abs --headless >> $RD.log 2>&1
  echo "[$tag] train exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  ck=$RD/agent_final.pt; [ -e $ck ] || ck=$(ls $RD/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
  [ -n "$ck" ] || { echo "[$tag] NO CHECKPOINT"; return; }
  for s in 0 1 2 3; do
    d=$E/${tag}_s$s; [ -e $d/summary.json ] && continue; rl/m2/isaac_gap.sh
    v=""; [ $s = 0 ] && v="--video"
    REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $RGB --perturb random --seed $s --num_envs 64 $v \
      --output $d --headless --retarget se2 --scratch --scratch_from ${4:-descend} --sac_checkpoint $ck > $d.log 2>&1
    echo "[$tag] eval s$s $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
  done
}
run scratch_pg_1x 6400 14400 close
echo SCRATCH_PG_DONE
