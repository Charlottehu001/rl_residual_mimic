#!/bin/bash
# usage: rl/m2/train_watchdog.sh <run_name> <total_iterations> <train.py args...>
# Runs rl.m2.train until model_final.pt exists; if the log is silent for >600 s (Kit hang) the process is killed (-9)
# and training resumes from the newest model_N.pt with the remaining iterations.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/miniconda3/envs/isaaclab/bin/python
RUN=$1; TOTAL=$2; shift 2
DIR=artifacts/m2/runs/$RUN; LOG=artifacts/m2/runs/$RUN.log
mkdir -p $DIR
for attempt in 1 2 3 4 5 6; do
  [ -e $DIR/model_final.pt ] && break
  latest=$(ls $DIR/model_*.pt 2>/dev/null | grep -v final | sed 's/.*model_//; s/.pt//' | sort -n | tail -1)
  if [ -n "$latest" ]; then resume="--resume $DIR/model_$latest.pt"; iters=$((TOTAL - latest)); else resume=""; iters=$TOTAL; fi
  [ "$iters" -le 0 ] && break
  rl/m2/isaac_gap.sh
  echo "[watchdog] attempt $attempt: iterations $iters $resume  $(date -u +%H:%M:%S)"
  $PY -m rl.m2.train --run_name $RUN --iterations $iters $resume "$@" --headless >> $LOG 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y $LOG) ))
    if [ $age -gt 600 ]; then echo "[watchdog] log silent ${age}s -> kill -9 $pid $(date -u +%H:%M:%S)"; kill -9 $pid; sleep 5; break; fi
  done
  wait $pid 2>/dev/null
done
[ -e $DIR/model_final.pt ] && echo "[watchdog] DONE $RUN" || echo "[watchdog] GAVE UP $RUN"
