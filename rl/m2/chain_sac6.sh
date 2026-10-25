#!/bin/bash
# SAC-6: SAC-5 on the v2 base B1-se2r (reachability fallback); SAC-4 + training-only per-axis object scale augmentation (--shape_aug 0.85,1.2, perception-error families of the RGB chain); ONE policy over the three ForeHOI dev nominals (can, bbq, carton; env i runs case i % 3) + se2 base.
# After training: strict eval on the dev objects (s0-s1). Held-out objects: rl/m2/eval_m4.sh once their fh nominals exist.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python
RUN=dev3_fh_sac6_se2r; D=artifacts/m2/runs/$RUN; LOG=$D.log; mkdir -p $D
N=artifacts/m3_rgb/nominal_rgb_v14
rl/m2/isaac_gap.sh
echo "[sac6] start $(date -u +%H:%M:%S)"
$P -m rl.m2.train_sac --run_name $RUN --case can_soup__fh,bottle_bbq__fh,carton_milk__fh --nominal_root $N --retarget se2r \
   --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 4500 --gamma 0.99 --checkpoint_interval 500 \
   --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --shape_aug 0.85,1.2 --headless >> $LOG 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 60; newest=$(stat -c %Y $LOG $D/events* $D/checkpoints/* 2>/dev/null | sort -n | tail -1); age=$(( $(date +%s) - newest ))
  if [ $age -gt 900 ]; then echo "[sac6] log silent ${age}s -> kill -9 $pid $(date -u +%H:%M:%S)"; kill -9 $pid; sleep 5; break; fi
done
wait $pid 2>/dev/null; echo "[sac6] train exit $(date -u +%H:%M:%S)"
ck=$D/agent_final.pt
[ -e $ck ] || ck=$(ls $D/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
if [ -z "$ck" ]; then echo "[sac6] NO CHECKPOINT"; echo SAC6_DONE; exit 0; fi
echo "[eval] checkpoint $ck"
R=artifacts/m2/eval_v14; mkdir -p $R
for c in can_soup__fh bottle_bbq__fh; do for s in 0 1; do
  v=""; [ $s = 0 ] && v="--video"
  o=$R/${RUN}_${c}_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"
  rl/m2/isaac_gap.sh
  echo "[eval] $c s$s start $(date -u +%H:%M:%S)"
  timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root $N --retarget se2r \
     --sac_checkpoint $ck --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
  echo "[eval] $c s$s exit=$? $(date -u +%H:%M:%S)"; grep -a '"success_rate"' $o.log
done; done
RETARGET=se2r rl/m2/eval_m4.sh $D/agent_final.pt sac6 bottle_ranch
echo SAC6_DONE
