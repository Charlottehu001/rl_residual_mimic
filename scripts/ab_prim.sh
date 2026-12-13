#!/bin/bash
# Primitive-shape test (evaluation only): each object's mesh replaced by a box / cylinder with the same bounds
# (scripts/make_primitive_cases.py); the object's own nominal and its own residual (weak-term augmentation run) are applied
# unchanged. In-range augmentation condition, 2 x 64 episodes.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 TASK_AB=1 GOAL_RAND_M=0.05 SHAPE_AUG=0.9,1.1
P=~/miniconda3/envs/isaaclab/bin/python; ROOT=artifacts/req_wp4/nominal_own_v1_prim; E=artifacts/ab_prim; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() { d=$1; C=$2; [ -e $d/summary.json ] && return; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb rand:xy+yaw --no_obs_noise --seed $3 --num_envs 64 ${VID} \
    --output $d --headless --retarget se2 "${@:4}" > $d.log 2>&1
  echo "[eval] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
for C in puzzle_toy carton_milk carton_oj can_parmesan bottle_bbq; do
  for s in 0 1; do ev $E/${C}_nominal_s$s $C $s; ev $E/${C}_res0_s$s $C $s --sac_checkpoint artifacts/m2/runs/abaugw_${C}_seed0/agent_final.pt; done
done
echo AB_PRIM_DONE
