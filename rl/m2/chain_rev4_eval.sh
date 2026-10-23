#!/bin/bash
# After rev.4 training: strict-success eval of the residual-on-B1-v14 policy, random protocol seeds 0-3 (video on s0).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python
until grep -q "DONE\|GAVE UP" artifacts/m2/watchdog_rev4.log; do sleep 60; done
R=artifacts/m2/eval_v14; mkdir -p $R
ck=artifacts/m2/runs/can_soup_rev4_b1base/model_final.pt
[ -e $ck ] || ck=$(ls artifacts/m2/runs/can_soup_rev4_b1base/model_*.pt | grep -v final | sort -V | tail -1)
echo "[eval] checkpoint $ck"
for s in 0 1 2 3; do
  v=""; [ $s = 0 ] && v="--video"
  o=$R/can_soup_rev4_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"
  rl/m2/isaac_gap.sh
  echo "[eval] s$s start $(date -u +%H:%M:%S)"
  timeout -s KILL 2400 $P -m rl.m2.eval --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 --retarget full \
     --checkpoint $ck --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
  echo "[eval] s$s exit=$? $(date -u +%H:%M:%S)"; grep -a '"success_rate"' $o.log
done
echo EVAL4_DONE
