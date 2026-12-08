#!/bin/bash
# Diagnostic: per-link contact trace during withdraw on the BBQ bottle (v4 nominal), unperturbed, 16 envs,
# for no residual (B1-se2) and the residual trained with seed 1 (worst withdraw contact). Small enough to run beside a training.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; C=bottle_bbq; ROOT=artifacts/req_wp4/nominal_req_v4; O=artifacts/req_wp5/diag_bbq_wd; mkdir -p $O
run() { d=$O/$1; rm -rf $d; rl/m2/isaac_gap.sh
  REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb none --seed 0 --num_envs 16 --video --feas --dump_traj \
    --output $d --headless --retarget se2 "${@:2}" > $d.log 2>&1; echo "[diag] $d $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"; }
run b1
run tracksd1 --sac_checkpoint artifacts/m2/runs/req4_track_${C}_seed1/agent_final.pt
run track --sac_checkpoint artifacts/m2/runs/req4_track_${C}_seed0/agent_final.pt
echo BBQ_WD_DIAG_DONE
