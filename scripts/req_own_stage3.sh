#!/bin/bash
# Copy of req_stage3.sh with ROOT / E / run-name PREFIX settable (default: own-perception nominals).
# Stage 3 (supervisor, 2026-12-08): add ONE perturbation family at a time on top of the stage-1 recipe.
# env: CASE, MODE (e.g. rand:xy | rand:xy+yaw | rand:xy+yaw+phys | rand:xy+yaw+phys+size), NOISE (0 = true pose, 1 = observation noise),
#      NAME (short step name used in file names, e.g. xy), SEEDS (default "0 1 2"), TERMS, EXTRA (extra train_ppo args), LOCK
# Training and evaluation use the SAME condition. Baseline = nominal re-targeted by the object pose, no learning.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=${ROOT:-artifacts/req_wp4/nominal_own_v3}; E=${E:-artifacts/req_own_stage3}; mkdir -p $E
C=${CASE:?}; MODE=${MODE:?}; NAME=${NAME:?}; TERMS=${TERMS:-wd_contact,action,fell,contact,lift_bonus,wd_clean,track_obj,palm}
NO=""; [ "${NOISE:-0}" = 0 ] && NO="--no_obs_noise"
exec 9>${LOCK:-artifacts/m3_rgb/.gpu.lock}; flock 9
ev() {  # out dir, eval seed, extra args
  d=$1; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb $MODE $NO --seed $2 --num_envs 64 --dump_traj \
    --output $d --headless --retarget se2 "${@:3}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for s in 0 1 2 3; do ev $E/${C}_${NAME}_nominal_s$s $s; done
for S in ${SEEDS:-0 1 2}; do
  RUN=${PREFIX:-ownstage3}_${NAME}_${C}_seed$S; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
    --num_envs 2048 --timesteps 6400 --seed $S --max_lr 1e-3 --perturb $MODE $NO --reward_terms $TERMS $EXTRA >> $RD.log 2>&1
  echo "[$RUN] train exit $(date +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  [ -e $RD/agent_final.pt ] || { echo "[$RUN] NO FINAL CHECKPOINT"; continue; }
  for s in 0 1 2 3; do ev $E/${C}_${NAME}_res${S}_s$s $s --sac_checkpoint $RD/agent_final.pt; done
done
echo "STAGE3_DONE $C $NAME"
