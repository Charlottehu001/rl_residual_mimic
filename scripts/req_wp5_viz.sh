#!/bin/bash
# WP5 visual deliverable: for one case, 16-env perturbed (seed 0) runs with video + per-step reference/executed object pose for
# the three arms (no residual / residual / residual + tracking reward), then the comparison figure and videos.
# Waits for the tracking-reward checkpoint; small runs, started outside the GPU queue lock.
# usage: req_wp5_viz.sh <case> <nominal_root> <ppo2 checkpoint> <track checkpoint> <out dir> <title>
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; C=$1; ROOT=$2; CK2=$3; CKT=$4; O=$5; TITLE=$6; mkdir -p $O
until [ -e $CKT ]; do sleep 60; done
run() { d=$O/$1; [ -e $d/traj.npz ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb random --seed 0 --num_envs 16 --video --dump_traj \
    --output $d --headless --retarget se2 "${@:2}" > $d.log 2>&1; echo "[viz] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
run b1
run ppo2 --sac_checkpoint $CK2
run track --sac_checkpoint $CKT
$P scripts/req_track_viz.py --out $O --title "$TITLE" "no residual=$O/b1" "residual=$O/ppo2" "residual + tracking reward=$O/track"
echo REQ_WP5_VIZ_DONE
