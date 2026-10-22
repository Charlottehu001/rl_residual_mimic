#!/bin/bash
# M3 B0 on RGB nominals (same protocol as rl/m1/run_b0_gt_batch.sh): per case, 16 envs unperturbed (video)
# + 4x64 random (seeds 0-3). Before each launch, waits until no other isaaclab python started in the last 90 s
# (two Kit apps starting at the same instant crashed one, peer-session report 2026-10-22).
set -u
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/miniconda3/envs/isaaclab/bin/python
R=${R_OUT:-artifacts/m3_rgb/runs_rgb}
N=${N_ROOT:-artifacts/m3_rgb/nominal_rgb}
mkdir -p $R
wait_clear() {
  while ps -eo etimes,cmd | awk '$2 ~ /isaaclab\/bin\/python/ && $1 < 90' | grep -q .; do sleep 15; done
}
for c in "$@"; do
  o=$R/${c}_none16
  if [ ! -e $o/summary.json ]; then
    rm -rf "${o:?}"; wait_clear
    timeout 2400 $PY -m rl.m1.b0_eval --case $c --nominal_root $N --num_envs 16 --perturb none --video --output $o --headless > $o.log 2>&1
    echo "$c none16 exit=$?"
  fi
  for s in 0 1 2 3; do
    v=""; [ $s = 0 ] && v="--video"
    o=$R/${c}_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"; wait_clear
    timeout 2400 $PY -m rl.m1.b0_eval --case $c --nominal_root $N --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
    echo "$c random s$s exit=$?"
  done
done
echo BATCH_DONE
