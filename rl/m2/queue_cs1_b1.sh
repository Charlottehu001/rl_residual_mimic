#!/bin/bash
# Module D, contact-scale v1 end-to-end regression (docs/knowledge/D_hand_object_registration.md sec.4.3 step 3): B1-se2 (rigid
# re-targeting, no residual) on the RGB nominals built from the contact-scaled chain (<obj>__cs1) vs the frozen chain (<obj>__fh),
# charter protocol (PHYSX_DET=0, REC_CAM=object), seeds 0-1 x 64, paired.  Dev-pool objects only (post-hoc).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 REC_CAM=object
P=~/miniconda3/envs/isaaclab/bin/python; RGB=artifacts/m3_rgb/nominal_rgb_v14; E=artifacts/module_d/cs1/sim; mkdir -p $E
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
for b in can_soup bottle_bbq carton_milk bottle_ranch oon_wooden vase; do for t in cs1 fh; do for s in 0 1; do
  d=$E/B1_${b}__${t}_s$s; [ -e $d/summary.json ] && continue
  c1=artifacts/m2/charter_v1/B1_rgb_${b}__fh_s$s
  [ $t = fh ] && [ -e $c1/summary.json ] && { ln -sfn ../../../../$c1 $d; continue; }
  rl/m2/isaac_gap.sh; v=""; [ $s = 0 ] && v="--video"
  timeout -s KILL 2400 $P -m rl.m2.eval --case ${b}__$t --nominal_root $RGB --perturb random --seed $s --num_envs 64 $v --output $d \
    --headless --retarget se2 > $d.log 2>&1
  echo "[B1] ${b}__$t s$s $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
done; done; done
echo CS1_B1_DONE
