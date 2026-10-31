#!/bin/bash
# U-pipeline dev check: GraspGenX-regrasped nominal (arm A) vs the human-rule nominal, same B1-se2 base, seeded protocol.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 REC_CAM=object
P=~/miniconda3/envs/isaaclab/bin/python; E=artifacts/m2/eval_u; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
for c in "$@"; do for s in 0 1; do
  o=$E/${UTAG:-uA}_B1se2_${c}_s$s; [ -e $o/summary.json ] && continue; rl/m2/isaac_gap.sh
  v=""; [ $s = 0 ] && v="--video"
  timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root ${UROOT:-artifacts/m3_rgb/nominal_u_A} --retarget se2 --perturb random --seed $s --num_envs 64 $v --output $o --headless > $o.log 2>&1
  echo "[u] $c s$s $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
done; done
echo U_DONE
