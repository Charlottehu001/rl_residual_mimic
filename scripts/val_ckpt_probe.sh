#!/bin/bash
# Probe (2026-12-11, user-approved, ~half hour): do the two collapsed runs contain a good intermediate checkpoint?
# Validation seed 100 (test seeds are 0-3), 64 episodes, same randomisation. Runs beside the training queue (no GPU lock; small).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/req_ownraw_val; mkdir -p $E
ev() { d=$1; C=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed 100 --num_envs 64 \
    --output $d --headless --retarget se2 "${@:3}" > $d.log 2>&1
  echo "[val] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for C in carton_oj puzzle_toy; do
  ev $E/${C}_nominal_v100 $C
  for K in 2560 5120 7680 10240 12800; do ev $E/${C}_seed0_ck${K}_v100 $C --sac_checkpoint artifacts/m2/runs/ownrawstage3_xyyaw2x_${C}_seed0/checkpoints/agent_$K.pt; done
done
echo VAL_PROBE_DONE
