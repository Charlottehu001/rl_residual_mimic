#!/bin/bash
# M1 B0 batch on GT nominals: per case, 4x64 random (seeds 0-3) + 5 single-factor sweeps x64.
set -u
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/miniconda3/envs/isaaclab/bin/python
R=artifacts/m1_b0/runs_gt
N=artifacts/m1_b0/nominal_gt
for c in "$@"; do
  for s in 0 1 2 3; do
    v=""; [ $s = 0 ] && v="--video"
    o=$R/${c}_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"
    timeout 2400 $PY -m rl.m1.b0_eval --case $c --nominal_root $N --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
    echo "$c random s$s exit=$?"
  done
  for p in sweep_xy sweep_yaw sweep_mass sweep_friction sweep_scale; do
    o=$R/${c}_$p; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"
    timeout 2400 $PY -m rl.m1.b0_eval --case $c --nominal_root $N --num_envs 64 --perturb $p --output $o --headless > $o.log 2>&1
    echo "$c $p exit=$?"
  done
done
echo BATCH_DONE
