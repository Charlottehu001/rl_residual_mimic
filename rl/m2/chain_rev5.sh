#!/bin/bash
# rev.5: residual on the B1-v14 base, reward restricted to what the base still gets wrong (graded withdraw-contact
# penalty) + action cost + fell + terminal success bonus. Removes the reach/track/place shaping noise from the critic.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python
RUN=can_soup_rev5_wdonly
rl/m2/train_watchdog.sh $RUN 120 --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 \
  --retarget full --num_envs 256 --steps_per_env 64 --lr 1e-4 --schedule fixed --gamma 0.95 --lam 0.9 \
  --dense_mode delta --reward_terms wd_contact,action,fell --save_interval 10 --seed 0
R=artifacts/m2/eval_v14; mkdir -p $R
ck=artifacts/m2/runs/$RUN/model_final.pt
[ -e $ck ] || ck=$(ls artifacts/m2/runs/$RUN/model_*.pt | grep -v final | sort -V | tail -1)
echo "[eval] checkpoint $ck"
for s in 0 1 2 3; do
  v=""; [ $s = 0 ] && v="--video"
  o=$R/${RUN}_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"
  rl/m2/isaac_gap.sh
  echo "[eval] s$s start $(date -u +%H:%M:%S)"
  timeout -s KILL 2400 $P -m rl.m2.eval --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 --retarget full \
     --checkpoint $ck --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
  echo "[eval] s$s exit=$? $(date -u +%H:%M:%S)"; grep -a '"success_rate"' $o.log
done
echo EVAL5_DONE
