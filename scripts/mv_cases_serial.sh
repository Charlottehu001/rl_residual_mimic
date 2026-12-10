#!/bin/bash
# Run scripts/mv_case.sh for several prepared demonstrations one after another, after scripts/mv_prep.sh has finished
# (the tracker ran out of GPU memory when it shared the GPU with learned stereo AND training: artifacts/mv/whiteboard_eraser/chain_oom.log).
# usage: scripts/mv_cases_serial.sh CASE:REG:NFRAMES ...
cd /home/jiajia/repos/rl_residual_mimic
until grep -q MV_PREP_ALL_DONE artifacts/mv_prep.log; do sleep 60; done
for a in "$@"; do IFS=: read C REG N <<< "$a"; bash scripts/mv_case.sh $C $REG $N >> artifacts/mv/$C/chain.log 2>&1; done
echo MV_CASES_SERIAL_DONE
