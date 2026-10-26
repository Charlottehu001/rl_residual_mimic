#!/bin/bash
# SAC-11: SAC-10 with a weaker behaviour-cloning pull (TD3+BC alpha 2.5 is the offline-RL setting; online residual fine-tuning (Policy Decorator, ICLR 2025) uses a bounded residual and no BC). bc_alpha=10 (0 = plain SAC).
# SAC-10: SAC-8 trained only on GOID-filtered cases (zero-residual base success 10-90%, Florensa 2018 / PLR). SAC-8: SAC-7 + object bounding-box observation (planning extents + noisy true extents; Efficient Representations of Object Geometry for RL of Grasping, 2022). One residual over 72 training objects -- 69 procedural objects with simulated perception error
# (rl/m3/proc_nominal.py: Tobin et al. 2017 procedural objects; ResDex-style many-object residual) + the 3 ForeHOI dev
# nominals; base B1-se2r. 9000 steps. Then strict eval on dev can/bbq (s0-1) and frozen held-out eval on ranch (s0-3).
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python
RUN=goid_sac11_bc10; D=artifacts/m2/runs/$RUN; LOG=$D.log; mkdir -p $D
T=artifacts/m2/train_cases_v10; CASES=$(ls $T | tr '\n' ',' | sed 's/,$//')
N=artifacts/m3_rgb/nominal_rgb_v14
rl/m2/isaac_gap.sh
echo "[sac11_bc10] start $(date -u +%H:%M:%S)"
$P -m rl.m2.train_sac --run_name $RUN --case $CASES --nominal_root $T --retarget se2r \
   --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 9000 --gamma 0.99 --checkpoint_interval 1000 \
   --learning_starts 700 --min_std 0.08 --bc_alpha 10 --actor_lr 1e-4 --seed 0 --geom_obs --headless >> $LOG 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 60; newest=$(stat -c %Y $LOG $D/events* $D/checkpoints/* 2>/dev/null | sort -n | tail -1); age=$(( $(date +%s) - newest ))
  if [ $age -gt 900 ]; then echo "[sac11_bc10] log silent ${age}s -> kill -9 $pid"; kill -9 $pid; sleep 5; break; fi
done
wait $pid 2>/dev/null; echo "[sac11_bc10] train exit $(date -u +%H:%M:%S)"
ck=$D/agent_final.pt; [ -e $ck ] || ck=$(ls $D/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
[ -z "$ck" ] && { echo "[sac11_bc10] NO CHECKPOINT"; echo SAC11_BC10_DONE; exit 0; }
R=artifacts/m2/eval_v14; mkdir -p $R
for c in can_soup__fh bottle_bbq__fh; do for s in 0 1; do
  o=$R/${RUN}_${c}_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"; rl/m2/isaac_gap.sh
  v=""; [ $s = 0 ] && v="--video"
  timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root $N --retarget se2r --sac_checkpoint $ck --geom_obs --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
  echo "[eval] $c s$s $(grep -a '"success_rate"' $o.log)"
done; done
RETARGET=se2r EVAL_EXTRA=--geom_obs rl/m2/eval_m4.sh $ck sac11_bc10 bottle_ranch
echo SAC11_BC10_DONE
