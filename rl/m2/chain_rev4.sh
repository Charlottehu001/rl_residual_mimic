#!/bin/bash
# rev.4: residual on top of the B1-v14 rigid re-target base (can_soup), launched after the rev.3 watchdog finishes.
cd /home/jiajia/repos/rl_residual_mimic
until grep -q "DONE\|GAVE UP" artifacts/m2/watchdog_rev3.log; do sleep 30; done
echo "[chain] rev3 finished $(date -u +%H:%M:%S)"
rl/m2/train_watchdog.sh can_soup_rev4_b1base 150 --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 \
  --retarget full --num_envs 256 --steps_per_env 64 --lr 1e-4 --schedule fixed --gamma 0.95 --lam 0.9 \
  --dense_mode delta --save_interval 10 --seed 0
