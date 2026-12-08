#!/bin/bash
# Visual for the palm-penalty recipe on the BBQ bottle: 16-env perturbed (seed 0) run with video + trajectories, compared with the existing viz4 arms.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; C=bottle_bbq; ROOT=artifacts/req_wp4/nominal_req_v4; O=artifacts/req_wp5/viz4_$C
d=$O/palm; rm -rf $d; rl/m2/isaac_gap.sh
REC_CAM=object timeout -s KILL 2400 $P -m rl.m2.eval --case $C --nominal_root $ROOT --perturb random --seed 0 --num_envs 16 --video --dump_traj \
  --output $d --headless --retarget se2 --sac_checkpoint artifacts/m2/runs/req4_palm_${C}_seed1/agent_final.pt > $d.log 2>&1
$P scripts/req_track_viz.py --out $O/palm_compare --title "BBQ bottle" "no residual=$O/b1" "residual + tracking reward=$O/track" "residual + tracking + palm penalty=$O/palm"
echo VIZ_PALM_DONE
