#!/bin/bash
# v1.4 nominals (retreat withdraw rule): B1 (rigid re-targeting, rl.m2.eval --retarget full) and B0 (rl.m1.b0_eval),
# random 4x64 (seeds 0-3, same perturbations as every earlier arm) + B0 none16 with video.
# One Kit process at a time; 90 s start gap to any other isaaclab python; a run whose log is silent for 10 min is
# killed and recorded as a hang (my own process only).
# usage: rl/m3/run_v14_batch.sh ARM MODE SEEDS CASE [CASE ...]   ARM = gt | rgb, MODE = b1 | b1se2 | b1se2r | b0, SEEDS e.g. "0 1 2 3"
set -u
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/miniconda3/envs/isaaclab/bin/python
ARM=$1; MODE=$2; SEEDS=$3; shift 3
if [ "$ARM" = gt ]; then N=artifacts/m1_b0/nominal_gt_v14; R=artifacts/m1_b0/runs_gt_v14
else N=artifacts/m3_rgb/nominal_rgb_v14; R=artifacts/m3_rgb/runs_rgb_v14; fi
mkdir -p $R
wait_clear() {
  while ps -eo etimes,cmd | awk '$2 ~ /isaaclab\/bin\/python/ && $1 < 90' | grep -q .; do sleep 15; done
}
run() {  # OUT_DIR then the python args
  local o=$1; shift
  [ -e $o/summary.json ] && return
  rm -rf "${o:?}"; wait_clear
  $PY "$@" --output $o --headless > $o.log 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    if [ $(( $(date +%s) - $(stat -c %Y $o.log) )) -gt 600 ]; then kill -9 $pid; echo "HANG $o"; break; fi
  done
  wait $pid 2>/dev/null; echo "$(basename $o) done $( [ -e $o/summary.json ] && python3 -c "import json;print(json.load(open('$o/summary.json'))['success_rate'])")"
}
[ $MODE = b1 ] && for c in "$@"; do
  for s in $SEEDS; do
    v=""; [ $s = 0 ] && v="--video"
    run $R/${c}_B1_random_s$s -m rl.m2.eval --case $c --nominal_root $N --retarget full --perturb random --seed $s --num_envs 64 $v
  done
done
[ $MODE = b1se2 ] && for c in "$@"; do
  for s in $SEEDS; do
    v=""; [ $s = 0 ] && v="--video"
    run $R/${c}_B1se2_random_s$s -m rl.m2.eval --case $c --nominal_root $N --retarget se2 --perturb random --seed $s --num_envs 64 $v
  done
done
[ $MODE = b1se2r ] && for c in "$@"; do
  for s in $SEEDS; do
    v=""; [ $s = 0 ] && v="--video"
    run $R/${c}_B1se2r_random_s$s -m rl.m2.eval --case $c --nominal_root $N --retarget se2r --perturb random --seed $s --num_envs 64 $v
  done
done
[ $MODE = b0 ] && for c in "$@"; do
  run $R/${c}_none16 -m rl.m1.b0_eval --case $c --nominal_root $N --num_envs 16 --perturb none --video
  for s in $SEEDS; do
    run $R/${c}_random_s$s -m rl.m1.b0_eval --case $c --nominal_root $N --num_envs 64 --perturb random --seed $s
  done
done
echo BATCH_DONE
