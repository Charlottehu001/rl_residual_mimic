#!/bin/bash
# SAC-2: skrl SAC residual on the B1-v14 se2 base (shift + yaw), withdraw-only reward, gamma 0.99; then strict eval s0-s3.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python
RUN=can_soup_sac2_se2; D=artifacts/m2/runs/$RUN; LOG=$D.log; mkdir -p $D
rl/m2/isaac_gap.sh
echo "[sac2] start $(date -u +%H:%M:%S)"
$P -m rl.m2.train_sac --run_name $RUN --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 --retarget se2 \
   --reward_terms wd_contact,action,fell --num_envs 256 --timesteps 4500 --gamma 0.99 --checkpoint_interval 500 \
   --seed 0 --headless >> $LOG 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 60; age=$(( $(date +%s) - $(stat -c %Y $LOG) ))
  if [ $age -gt 900 ]; then echo "[sac2] log silent ${age}s -> kill -9 $pid $(date -u +%H:%M:%S)"; kill -9 $pid; sleep 5; break; fi
done
wait $pid 2>/dev/null; echo "[sac2] train exit $(date -u +%H:%M:%S)"
ck=$D/agent_final.pt
[ -e $ck ] || ck=$(ls $D/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
[ -n "$ck" ] || { echo "[sac2] NO CHECKPOINT"; echo SAC2_DONE; exit 0; }
echo "[eval] checkpoint $ck"
R=artifacts/m2/eval_v14; mkdir -p $R
for s in 0 1 2 3; do
  v=""; [ $s = 0 ] && v="--video"
  o=$R/${RUN}_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"
  rl/m2/isaac_gap.sh
  echo "[eval] s$s start $(date -u +%H:%M:%S)"
  timeout -s KILL 2400 $P -m rl.m2.eval --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 --retarget se2 \
     --sac_checkpoint $ck --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
  echo "[eval] s$s exit=$? $(date -u +%H:%M:%S)"; grep -a '"success_rate"' $o.log
done
echo SAC2_DONE
