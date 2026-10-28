#!/bin/bash
# M9: one M7 case (o14_c2030, base 81/128), SAC-3 recipe but bc_alpha in {10, 0}: is the BC pull what keeps specialists at ~zero?
# Diagnostic (traindiag, 2026-10-28): the 213-case generalist SAC-12 does not beat the base even on its own training cases
# (7 wins / 9 losses over 512 paired episodes); with 256 envs over 213 cases each case gets ~15 episodes in 12000 steps vs ~4000
# for the single-case SAC-3 (can 171 -> 210/256). So first check that the SAC-3 recipe gives specialists on other demos/objects.
# Cases: real-object (v00) training cases whose base succeeded in some but not all diag episodes (objects 05, 10, 14, 25).
# Recipe = SAC-3 (bc 2.5, 4500 steps, 256 envs) on the se2r base; paired eval base vs specialist on the same case, s0-1 x 64.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; T=artifacts/m2/train_cases_v12; E=artifacts/m2/eval_m9; mkdir -p $E
CASES="o14_c2030__v00"
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ts() { date -u +%H:%M:%S; }
ev() { local o=$1; shift; [ -e $o/summary.json ] && return; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --nominal_root $T --retarget se2r --perturb random --num_envs 64 --output $o --headless "$@" > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"; }
for a in 10 0; do for c in $CASES; do
  RUN=m9_bc${a}_$c; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  if [ ! -e $RD/agent_final.pt ]; then
    rl/m2/isaac_gap.sh; echo "[m9] train $c $(ts)"
    $P -m rl.m2.train_sac --run_name $RUN --case $c --nominal_root $T --retarget se2r \
       --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 4500 --gamma 0.99 --checkpoint_interval 500 \
       --learning_starts 700 --min_std 0.08 --bc_alpha $a --actor_lr 1e-4 --seed 0 --headless >> $RD.log 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do sleep 60; newest=$(stat -c %Y $RD.log $RD/events* $RD/checkpoints/* 2>/dev/null | sort -n | tail -1)
      [ $(( $(date +%s) - newest )) -gt 900 ] && { echo "[m9] $c log silent -> kill"; kill -9 $pid; sleep 5; break; }; done
    wait $pid 2>/dev/null; echo "[m9] $c train exit $(ts) $(grep -a -m1 Traceback $RD.log)"
  fi
  ck=$RD/agent_final.pt; [ -e $ck ] || ck=$(ls $RD/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
  [ -z "$ck" ] && { echo "[m9] $c NO CHECKPOINT"; continue; }
  for s in 0 1; do ev $E/bc${a}_${c}_s$s --case $c --seed $s --sac_checkpoint $ck; done
done; done
echo M9_DONE
