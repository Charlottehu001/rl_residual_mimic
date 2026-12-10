#!/bin/bash
# Second half of scripts/mv_case.sh (from the nominal on). usage: scripts/mv_case_nominal.sh CASE
cd /home/jiajia/repos/rl_residual_mimic
C=$1; IL=~/miniconda3/envs/isaaclab/bin/python
echo "[$C] nominals $(date +%H:%M)"
NOMINAL_WITHDRAW=retreat REQ_YAW_ROBUST=1 REQ_PERCEPTION=track_fp_mlh REQ_HAND_CONTACT=0 REQ_ANTIPODAL=0 REQ_OUT=artifacts/req_wp4/nominal_own_v1 PYTHONPATH=tools/hand_tracking_toolkit:. $IL -m rl.m1.req_nominal $C 2>&1 | tail -1
NOMINAL_WITHDRAW=retreat REQ_YAW_ROBUST=1 REQ_PERCEPTION=track_fp_mlh REQ_OUT=artifacts/req_wp4/nominal_own_v3 PYTHONPATH=tools/hand_tracking_toolkit:. $IL -m rl.m1.req_nominal $C 2>&1 | tail -1
ROOT=artifacts/req_wp4/nominal_own_v3 OUTDIR=artifacts/req_wp4/replay_own_v3 bash scripts/req_wp4_replay.sh $C
echo "[$C] residual on the uncorrected nominal $(date +%H:%M)"
ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw CASE=$C SEEDS="0" TAG=ownraw EXTRA="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1" bash scripts/req_own.sh
echo "MV_CASE_DONE $C"
