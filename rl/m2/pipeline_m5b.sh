#!/bin/bash
# M5b: shape-clustered specialists (UniDexGrasp++ generalist-specialist learning; ResDex mixture of experts). One residual per
# k-means cluster of the planning-mesh shape code (scripts/m5_shape_clusters.py, K=4 on train_cases_v12); a test object uses the
# specialist of its nearest centroid (same rule for every object). Recipe = SAC-12 (bc 2.5, se2r, shape_obs), 9000 steps.
# Order: the clusters the test objects fall in (ranch, can, bbq), then the remaining one.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; N=artifacts/m3_rgb/nominal_rgb_v14; CL=artifacts/m5_data/clusters_k4.json; E=artifacts/m2/eval_m5
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ts() { date -u +%H:%M:%S; }
ev() { local o=$1; shift; [ -e $o/summary.json ] && return; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --nominal_root $N --retarget se2r --perturb random --num_envs 64 --output $o --headless "$@" > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"; }
order=$(python3 -c "import json;c=json.load(open('$CL'));a=list(dict.fromkeys(c['test_assign'].values()));print(' '.join(map(str,a+[k for k in range(c['K']) if k not in a])))")
for k in $order; do
  T=artifacts/m2/train_cases_v12_k$k; rm -rf $T; mkdir -p $T
  python3 -c "import json,os;c=json.load(open('$CL'));[os.symlink(os.path.realpath('artifacts/m2/train_cases_v12/'+n),'$T/'+n) for n in c['clusters']['$k']]"
  RUN=m5b_spec_k$k; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  if [ ! -e $RD/agent_final.pt ]; then
  if [ ! -e $RD/agent_final.pt ]; then
  CASES=$(ls $T | tr '\n' ',' | sed 's/,$//'); rl/m2/isaac_gap.sh
  echo "[spec k$k] start $(ts) cases $(ls $T | wc -l)"
  $P -m rl.m2.train_sac --run_name $RUN --case $CASES --nominal_root $T --retarget se2r \
     --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 9000 --gamma 0.99 --checkpoint_interval 1000 \
     --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --shape_obs --headless >> $RD.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do sleep 60; newest=$(stat -c %Y $RD.log $RD/events* $RD/checkpoints/* 2>/dev/null | sort -n | tail -1)
    [ $(( $(date +%s) - newest )) -gt 900 ] && { echo "[spec k$k] log silent -> kill"; kill -9 $pid; sleep 5; break; }; done
  wait $pid 2>/dev/null; echo "[spec k$k] train exit $(ts) $(grep -a -m1 Traceback $RD.log)"
  else echo "[spec k$k] trained already, skip training"; fi
  fi
  ck=$RD/agent_final.pt; [ -e $ck ] || ck=$(ls $RD/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
  [ -z "$ck" ] && { echo "[spec k$k] NO CHECKPOINT"; continue; }
  for t in $(python3 -c "import json;c=json.load(open('$CL'));print(' '.join(t for t,v in c['test_assign'].items() if v==$k))"); do
    S="0 1"; [ $t = bottle_ranch__fh ] && S="0 1 2 3"
    for s in $S; do ev $E/spec_k${k}_${t}_s$s --case $t --seed $s --sac_checkpoint $ck --shape_obs; done
  done
done
echo M5B_DONE
