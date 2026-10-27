#!/bin/bash
# M5e / SAC-15 = SAC-12 recipe (213 cases, shape_obs, bc 2.5, se2r) + --contact_obs; eval ranch s0-3, can/bbq s0-1 vs eval_m5/base_det0_*.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; N=artifacts/m3_rgb/nominal_rgb_v14; E=artifacts/m2/eval_m5; T=artifacts/m2/train_cases_v12
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ts() { date -u +%H:%M:%S; }
RUN=m5e_sac15_touch; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
if [ ! -e $RD/agent_final.pt ]; then
  CASES=$(ls $T | tr '\n' ',' | sed 's/,$//'); rl/m2/isaac_gap.sh; echo "[sac15] start $(ts)"
  timeout -s KILL 14400 $P -m rl.m2.train_sac --run_name $RUN --case $CASES --nominal_root $T --retarget se2r \
     --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 12000 --gamma 0.99 --checkpoint_interval 1000 \
     --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --shape_obs --contact_obs --headless >> $RD.log 2>&1
  echo "[sac15] train exit $(ts) $(grep -a -m1 Traceback $RD.log)"
fi
ck=$RD/agent_final.pt; [ -e $ck ] || { echo "[sac15] NO CHECKPOINT"; echo SAC15_DONE; exit 0; }
for c in bottle_ranch__fh:0,1,2,3 can_soup__fh:0,1 bottle_bbq__fh:0,1; do
  for s in $(echo ${c#*:} | tr ',' ' '); do
    o=$E/sac15_det0_${c%%:*}_s$s; [ -e $o/summary.json ] && continue; rl/m2/isaac_gap.sh
    timeout -s KILL 2400 $P -m rl.m2.eval --case ${c%%:*} --nominal_root $N --retarget se2r --perturb random --seed $s --num_envs 64 \
      --sac_checkpoint $ck --shape_obs --contact_obs --output $o --headless > $o.log 2>&1
    echo "[eval] sac15 ${c%%:*} s$s $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
  done
done
echo SAC15_DONE
