#!/bin/bash
# U-pipeline proxy verification: each candidate case (object = hull of the observed cloud) on verification seed 100, 32 envs.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; R=${PROXY_ROOT:-artifacts/m3_rgb/u_proxy}; E=artifacts/m2/eval_u_proxy; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
for d in $R/*; do c=$(basename $d)
  o=$E/$c; [ -e $o/summary.json ] && continue; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root $R --retarget se2 --perturb random --seed 100 --num_envs 32 --output $o --headless > $o.log 2>&1
  echo "[proxy] $c $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
done
echo PROXY_DONE
