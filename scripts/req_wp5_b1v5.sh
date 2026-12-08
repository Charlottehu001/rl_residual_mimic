#!/bin/bash
# No-residual baseline (B1-se2) on the v5 nominals, same eval cells as the residual arms. args: cases
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_req_v5; E=artifacts/req_wp5
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() { C=$1; d=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb $3 --seed $4 --num_envs 64 --output $d --headless --retarget se2 > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for C in "$@"; do ev $C $E/req5_${C}_b1_none_s0 none 0; for s in 0 1 2 3; do ev $C $E/req5_${C}_b1_random_s$s random $s; done; done
echo REQ_WP5_B1V5_DONE
