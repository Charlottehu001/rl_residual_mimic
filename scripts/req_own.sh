#!/bin/bash
# Same as req_stage1.sh but ROOT / E can be set (default: nominals from own perception). Stage 1 (supervisor, 2026-12-08): ONE object, NO random perturbation, NO observation noise. Residual with the full reward
# (tracking + palm) must reproduce this single trajectory reliably. Baseline = nominal alone in the same condition.
# env: CASE (default bottle_bbq), SEEDS (default "0 1 2"), TERMS, TAG, EXTRA (extra train_ppo args), LOCK (GPU lock file)
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=${ROOT:-artifacts/req_wp4/nominal_own_v3}; E=${E:-artifacts/req_own}; mkdir -p $E
C=${CASE:-bottle_bbq}; TERMS=${TERMS:-wd_contact,action,fell,contact,lift_bonus,wd_clean,track_obj,palm}; TAG=${TAG:-full}
exec 9>${LOCK:-artifacts/m3_rgb/.gpu.lock}; flock 9
ev() { d=$1; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb none --no_obs_noise --seed 0 --num_envs 16 --video --dump_traj --feas \
    --output $d --headless --retarget se2 "${@:2}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
ev $E/${C}_nominal
for S in ${SEEDS:-0 1 2}; do
  RUN=stage1_${TAG}_${C}_seed$S; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  echo "[$RUN] train start $(date +%H:%M:%S)"; rl/m2/isaac_gap.sh
  [ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C --nominal_root $ROOT --retarget se2 --headless \
    --num_envs 2048 --timesteps 6400 --seed $S --max_lr 1e-3 --perturb none --no_obs_noise --reward_terms $TERMS $EXTRA >> $RD.log 2>&1
  echo "[$RUN] train exit $(date +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
  [ -e $RD/agent_final.pt ] && ev $E/${C}_${TAG}_seed$S --sac_checkpoint $RD/agent_final.pt
done
echo "STAGE1_DONE $C $TAG"
