#!/bin/bash
# Requirement doc WP4 acceptance: open-loop replay of the WP4-mapped nominals (no residual), unperturbed, with feasibility statistics and video.
# Small runs (16 envs): started outside the GPU queue lock, only spaced from other Kit starts.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=${ROOT:-artifacts/req_wp4/nominal_req_v1}; E=${OUTDIR:-artifacts/req_wp4/replay_v1}; mkdir -p $E
for C in "$@"; do
  d=$E/${C}_b0_none; [ -e $d/summary.json ] && continue; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb none --seed 0 --num_envs 16 --video --feas \
    --output $d --headless > $d.log 2>&1
  echo "[replay] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
done
echo REQ_WP4_REPLAY_DONE
