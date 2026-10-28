#!/bin/bash
# Charter deliverables batch v1 (docs/PROJECT_CHARTER.md; AGENTS.md first principle). Dev objects only -- held-out objects untouched.
#  A  RQ1/RQ2 (M2/M3): RGB nominal, 3 dev objects: B0 (open loop), B1-se2 (rigid re-targeting), B1-se2 + residual (SAC-3 recipe,
#     one residual per dev object), random perturbations s0-3 x 64, seeded protocol (paired episodes).
#  B  M5 ablations on can (RGB): residual + mimic reward term; residual without the magnitude penalty.
#  C  RQ-P: same as A on the GT nominals (ideal-perception arm, labelled).
# Results: artifacts/m2/charter_v1/<arm>_<case>_s<seed>; summary: scripts/charter_summary.py.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 REC_CAM=object
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; GT=artifacts/m1_b0/nominal_gt_v14
E=artifacts/m2/charter_v1; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ts() { date -u +%H:%M:%S; }
ev() {  # out root case, then extra args; video on seed 0
  local o=$1 root=$2 c=$3; shift 3
  for s in 0 1 2 3; do
    local d=${o}_s$s; [ -e $d/summary.json ] && continue; rl/m2/isaac_gap.sh
    v=""; [ $s = 0 ] && v="--video"
    timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root $root --perturb random --seed $s --num_envs 64 $v --output $d --headless "$@" > $d.log 2>&1
    echo "[eval] $(basename $d) $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
  done
}
train() {  # run root case, then extra args (SAC-3 recipe)
  local RUN=$1 root=$2 c=$3; shift 3; local RD=artifacts/m2/runs/$RUN
  [ -e $RD/agent_final.pt ] && return; mkdir -p $RD; rl/m2/isaac_gap.sh; echo "[train] $RUN start $(ts)"
  timeout -s KILL 7200 env -u REC_CAM $P -m rl.m2.train_sac --run_name $RUN --case $c --nominal_root $root --retarget se2 \
    --num_envs 256 --timesteps 4500 --gamma 0.99 --checkpoint_interval 500 --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 \
    --actor_lr 1e-4 --seed 0 --headless "$@" >> $RD.log 2>&1
  echo "[train] $RUN exit $(ts) $(grep -a -m1 Traceback $RD.log)"
}
TERMS=wd_contact,action,fell,contact,lift_bonus
# ---- A: RQ1/RQ2, RGB arm ----
for c in can_soup__fh bottle_bbq__fh carton_milk__fh; do
  ev $E/B0_rgb_$c $RGB $c
  ev $E/B1_rgb_$c $RGB $c --retarget se2
  run=charter_res_rgb_$c; [ $c = can_soup__fh ] && run=can_soup_fh_sac3_se2   # SAC-3 is exactly this recipe
  train $run $RGB $c --reward_terms $TERMS
  ev $E/RES_rgb_$c $RGB $c --retarget se2 --sac_checkpoint artifacts/m2/runs/$run/agent_final.pt
done
# ---- B: M5 ablations on can (RGB) ----
train charter_abl_mimic_can $RGB can_soup__fh --reward_terms $TERMS,mimic
ev $E/RESmimic_rgb_can_soup__fh $RGB can_soup__fh --retarget se2 --sac_checkpoint artifacts/m2/runs/charter_abl_mimic_can/agent_final.pt
train charter_abl_noaction_can $RGB can_soup__fh --reward_terms wd_contact,fell,contact,lift_bonus
ev $E/RESnoact_rgb_can_soup__fh $RGB can_soup__fh --retarget se2 --sac_checkpoint artifacts/m2/runs/charter_abl_noaction_can/agent_final.pt
# ---- C: RQ-P, GT arm (ideal perception) ----
for c in can_soup bottle_bbq carton_milk; do
  ev $E/B0_gt_$c $GT $c
  ev $E/B1_gt_$c $GT $c --retarget se2
  train charter_res_gt_$c $GT $c --reward_terms $TERMS
  ev $E/RES_gt_$c $GT $c --retarget se2 --sac_checkpoint artifacts/m2/runs/charter_res_gt_$c/agent_final.pt
done
~/miniconda3/envs/isaaclab/bin/python scripts/charter_summary.py > $E/summary.md 2>&1; echo "[summary] $(ts)"
echo CHARTER_DONE
