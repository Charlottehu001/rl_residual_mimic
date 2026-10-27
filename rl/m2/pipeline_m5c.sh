#!/bin/bash
# M5c: residual masked to zero from release on (scripted release/withdraw; hybrid residual RL with a fixed release transition,
# arXiv 2609.19962). Motivation: on held-out ranch the residuals add withdraw-contact failures (base 14 -> SAC-12 21, specialist 25).
#  a) test-time: SAC-12 checkpoint evaluated with --post_mask (ranch s0-3, can/bbq s0-1)
#  b) SAC-13 = SAC-12 recipe trained with --post_mask on the same 213 cases, then the same evals
# Starts after the k2 specialist's dev evals; stops the remaining specialist runs (k1, k0) to free the GPU.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; N=artifacts/m3_rgb/nominal_rgb_v14; E=artifacts/m2/eval_m5; T=artifacts/m2/train_cases_v12
until grep -q "spec_k2_can_soup__fh_s1" artifacts/m2/pipeline_m5b.log || grep -q M5B_DONE artifacts/m2/pipeline_m5b.log; do sleep 60; done
pkill -f "^/bin/bash rl/m2/pipeline_m5b.sh"; sleep 2; pkill -9 -f "run_name m5b_spec_k[01]"; sleep 5
echo "[m5c] specialists k1/k0 stopped $(date -u +%H:%M:%S)"
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() { local o=$1; shift; [ -e $o/summary.json ] && return; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --nominal_root $N --retarget se2r --perturb random --num_envs 64 --output $o --headless "$@" > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"; }
evall() { local tag=$1; shift
  for c in bottle_ranch__fh:0,1,2,3 can_soup__fh:0,1 bottle_bbq__fh:0,1; do
    for s in $(echo ${c#*:} | tr ',' ' '); do ev $E/${tag}_${c%%:*}_s$s --case ${c%%:*} --seed $s "$@"; done; done; }
evall sac12mask --sac_checkpoint artifacts/m2/runs/m5_sac12_shape/agent_final.pt --shape_obs --post_mask
RUN=m5c_sac13_mask; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
CASES=$(ls $T | tr '\n' ',' | sed 's/,$//'); rl/m2/isaac_gap.sh; echo "[sac13] start $(date -u +%H:%M:%S)"
$P -m rl.m2.train_sac --run_name $RUN --case $CASES --nominal_root $T --retarget se2r \
   --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 12000 --gamma 0.99 --checkpoint_interval 1000 \
   --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --shape_obs --post_mask --headless >> $RD.log 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do sleep 60; newest=$(stat -c %Y $RD.log $RD/events* $RD/checkpoints/* 2>/dev/null | sort -n | tail -1)
  [ $(( $(date +%s) - newest )) -gt 900 ] && { echo "[sac13] log silent -> kill"; kill -9 $pid; sleep 5; break; }; done
wait $pid 2>/dev/null; echo "[sac13] train exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
ck=$RD/agent_final.pt; [ -e $ck ] || ck=$(ls $RD/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
[ -z "$ck" ] && { echo "[sac13] NO CHECKPOINT"; echo M5C_DONE; exit 0; }
evall sac13 --sac_checkpoint $ck --shape_obs --post_mask
echo M5C_DONE
