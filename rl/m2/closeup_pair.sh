#!/bin/bash
# Close-up paired video on the held-out ranch: base B1-se2r vs a residual checkpoint, same seed => same 64 perturbations,
# camera on the object (REC_CAM=object). usage: rl/m2/closeup_pair.sh CKPT TAG [SEED]
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES REC_CAM=object
P=~/miniconda3/envs/isaaclab/bin/python; N=artifacts/m3_rgb/nominal_rgb_v14; s=${3:-0}
O=artifacts/m2/closeup/$2_s$s; mkdir -p $O
rl/m2/isaac_gap.sh
timeout -s KILL 2400 $P -m rl.m2.eval --case bottle_ranch__fh --nominal_root $N --retarget se2r --num_envs 64 --perturb random --seed $s --video --output $O/base --headless > $O/base.log 2>&1
rl/m2/isaac_gap.sh
timeout -s KILL 2400 $P -m rl.m2.eval --case bottle_ranch__fh --nominal_root $N --retarget se2r --sac_checkpoint $1 --geom_obs --num_envs 64 --perturb random --seed $s --video --output $O/res --headless > $O/res.log 2>&1
echo "[closeup] $2 s$s base $(grep -a '"success_rate"' $O/base.log) res $(grep -a '"success_rate"' $O/res.log)"
