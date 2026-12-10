#!/bin/bash
# Whole chain for one new demonstration with the frozen pipeline (no per-object parameters; inputs per demonstration: clip, registration frame
# index, text prompt for the registration mask -- the mask and the stereo pairs must already exist: perception/mv/stereo_depth.py --save, detect_mask.py).
# usage: scripts/mv_case.sh CASE REG_FRAME NFRAMES
cd /home/jiajia/repos/rl_residual_mimic
C=$1; REG=$2; N=$3; D=artifacts/mv/$C; IL=~/miniconda3/envs/isaaclab/bin/python
until [ "$(ls $D/stereo | grep -c depth_learned)" = "$N" ]; do sleep 30; done; sleep 20
echo "[$C] sam2 $(date +%H:%M)"; PYTHONPATH=. tools/hand_mesh_env/bin/python -m perception.sam2_propagate $D/frames $REG $D/reg/mask.png $D/sam2 2>&1 | tail -1
echo "[$C] track $(date +%H:%M)"
( E=$PWD/tools/rgbtrack_env; export PATH=$E/bin:$PATH CUDA_HOME=$E CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ LIBRARY_PATH=$E/lib TORCH_EXTENSIONS_DIR=$PWD/tools/rgbtrack_torch_ext
  $E/bin/python perception/mv/track_fp.py $C --reg $REG --masks $D/sam2/masks --recover local --tag track_fp_ml 2>&1 | grep -v "Warning\|warn" | tail -3 )
PYTHONPATH=tools/hand_tracking_toolkit:. $IL perception/mv/score_track.py $C --tag track_fp_ml 2>&1 | tail -8
echo "[$C] hands $(date +%H:%M)"; YOLO_AUTOINSTALL=false PYTHONPATH=. tools/hand_mesh_env/bin/python perception/mv/hands_mv.py $C 2>&1 | tail -3
PYTHONPATH=tools/hand_tracking_toolkit:. $IL perception/mv/score_hands.py $C 2>&1 | tail -6
echo "[$C] roll $(date +%H:%M)"; $IL perception/mv/roll_from_hand.py $C 2>&1 | tail -3
PYTHONPATH=tools/hand_tracking_toolkit:. $IL perception/mv/score_track.py $C --tag track_fp_mlh 2>&1 | tail -8
echo "[$C] nominals $(date +%H:%M)"
NOMINAL_WITHDRAW=retreat REQ_YAW_ROBUST=1 REQ_PERCEPTION=track_fp_mlh REQ_HAND_CONTACT=0 REQ_ANTIPODAL=0 REQ_OUT=artifacts/req_wp4/nominal_own_v1 PYTHONPATH=tools/hand_tracking_toolkit:. $IL -m rl.m1.req_nominal $C 2>&1 | tail -1
NOMINAL_WITHDRAW=retreat REQ_YAW_ROBUST=1 REQ_PERCEPTION=track_fp_mlh REQ_OUT=artifacts/req_wp4/nominal_own_v3 PYTHONPATH=tools/hand_tracking_toolkit:. $IL -m rl.m1.req_nominal $C 2>&1 | tail -1
ROOT=artifacts/req_wp4/nominal_own_v3 OUTDIR=artifacts/req_wp4/replay_own_v3 bash scripts/req_wp4_replay.sh $C
echo "[$C] residual on the uncorrected nominal $(date +%H:%M)"
ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw CASE=$C SEEDS="0" TAG=ownraw EXTRA="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1" bash scripts/req_own.sh
echo "MV_CASE_DONE $C"
