#!/bin/bash
# Visual deliverable for the requirement-conform configuration (WP4-mapped nominal, artifacts/req_wp4/nominal_req_v3):
# 16-env perturbed (seed 0) runs with video + per-step reference/executed object pose, without and with the residual
# (trained with the tracking reward), then the comparison figure and videos. Waits for the checkpoint.
# usage: req_wp5_viz3.sh <case> <title>
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; C=$1; TITLE=$2; ROOT=artifacts/req_wp4/nominal_req_v4
CKT=artifacts/m2/runs/req4_track_${C}_seed0/agent_final.pt; O=artifacts/req_wp5/viz4_$C; mkdir -p $O
until [ -e $CKT ]; do sleep 60; done
run() { d=$O/$1; [ -e $d/traj.npz ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb random --seed 0 --num_envs 16 --video --dump_traj \
    --output $d --headless --retarget se2 "${@:2}" > $d.log 2>&1; echo "[viz] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
run b1
run track --sac_checkpoint $CKT
$P scripts/req_track_viz.py --out $O --title "$TITLE" "no residual=$O/b1" "residual + tracking reward=$O/track"
echo REQ_WP5_VIZ_DONE
