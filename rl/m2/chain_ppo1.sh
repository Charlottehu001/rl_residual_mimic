#!/bin/bash
# PPO-1 (docs/ppo_switch_plan.md V1): residual PPO on the RGB soup-can nominal (dev object), B1-se2 base; then the
# charter-batch evaluation protocol (seeded obs noise, PHYSX_DET=0, s0-3 x 64, paired with B1-se2 and SAC-3).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; C=can_soup__fh
RUN=can_soup_fh_ppo1; RD=artifacts/m2/runs/$RUN; E=artifacts/m2/ppo_v1
mkdir -p $E $RD
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
echo "[train] start $(date -u +%H:%M:%S)"
[ -e $RD/agent_final.pt ] || timeout -s KILL 14400 env -u REC_CAM $P -m rl.m2.train_ppo --run_name $RUN --case $C \
  --nominal_root $RGB --retarget se2 --num_envs 2048 --timesteps 6400 --headless >> $RD.log 2>&1
echo "[train] exit $(date -u +%H:%M:%S) $(grep -a -m1 Traceback $RD.log)"
export REC_CAM=object
for s in 0 1 2 3; do
  d=$E/RES_rgb_${C}_s$s; [ -e $d/summary.json ] && continue; rl/m2/isaac_gap.sh
  v=""; [ $s = 0 ] && v="--video"
  timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $RGB --perturb random --seed $s --num_envs 64 $v --output $d \
    --headless --retarget se2 --sac_checkpoint $RD/agent_final.pt > $d.log 2>&1
  echo "[eval] s$s $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
done
echo PPO1_DONE
