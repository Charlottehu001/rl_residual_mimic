#!/bin/bash
# README demo: 16 episodes per object with randomised start pose (same setting as the A-to-B main evaluation), recorded once with
# the nominal trajectory alone and once with the residual policy (weak tracking term, seed 0). Output: artifacts/demo_viz/.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1; E=artifacts/demo_viz; mkdir -p $E
ev() { d=$1; C=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed 0 --num_envs 16 --video \
    --output $d --headless --retarget se2 "${@:3}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for C in bottle_bbq carton_milk carton_oj puzzle_toy can_parmesan; do
  ev $E/${C}_nominal $C
  ev $E/${C}_res $C --sac_checkpoint artifacts/m2/runs/abweak_${C}_seed0/agent_final.pt
done
echo DEMO_VIZ_DONE
