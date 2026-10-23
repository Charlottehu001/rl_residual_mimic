#!/bin/bash
# SAC-2e: SAC-2d + TD3+BC actor loss (SACBC, bc_alpha 2.5: -2.5*Q/mean|Q| + ||mu||^2), actor lr 1e-4.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python
RUN=can_soup_sac2e_se2; D=artifacts/m2/runs/$RUN; LOG=$D.log; mkdir -p $D
rl/m2/isaac_gap.sh
echo "[sac2e] start $(date -u +%H:%M:%S)"
$P -m rl.m2.train_sac --run_name $RUN --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 --retarget se2 \
   --reward_terms wd_contact,action,fell --num_envs 256 --timesteps 4500 --gamma 0.99 --checkpoint_interval 500 \
   --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --headless >> $LOG 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 60; newest=$(stat -c %Y $LOG $D/events* $D/checkpoints/* 2>/dev/null | sort -n | tail -1); age=$(( $(date +%s) - newest ))
  if [ $age -gt 900 ]; then echo "[sac2e] log silent ${age}s -> kill -9 $pid $(date -u +%H:%M:%S)"; kill -9 $pid; sleep 5; break; fi
done
wait $pid 2>/dev/null; echo "[sac2e] train exit $(date -u +%H:%M:%S)"
ck=$D/agent_final.pt
[ -e $ck ] || ck=$(ls $D/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
[ -n "$ck" ] || { echo "[sac2e] NO CHECKPOINT"; echo SAC2E_DONE; exit 0; }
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
echo SAC2E_DONE
