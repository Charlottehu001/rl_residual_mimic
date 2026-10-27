#!/bin/bash
# R2S on a DEV object (can): residual trained in a simulator built from the RGB demo only (RGB mesh as the simulated object,
# rl/m3/r2s_case.py; Human2Sim2Robot / Video2Sim2Real), SAC-3 recipe (se2 base, 4500 steps), evaluated on the TRUE can
# (nominal_rgb_v14/can_soup__fh, HOT3D CAD) s0-3 under the seeded protocol, paired with base B1-se2 (eval_m5/basese2_det0_*).
# Two arms: no augmentation, and per-axis object-scale randomisation U(0.65,1.1) = the true/RGB size-ratio range measured on
# the dev objects (can 0.70-0.75, bbq 0.73-0.97, milk 0.80-1.41; domain randomisation, Tobin 2017). Waits for the GPU flock.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; R2S=artifacts/m3_rgb/nominal_rgb_v14_r2s; N=artifacts/m3_rgb/nominal_rgb_v14; E=artifacts/m2/eval_m5
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ts() { date -u +%H:%M:%S; }
for arm in noaug aug; do
  RUN=r2s_can_sac_$arm; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
  x=""; [ $arm = aug ] && x="--shape_aug 0.65,1.1"
  if [ ! -e $RD/agent_final.pt ]; then
    rl/m2/isaac_gap.sh; echo "[r2s $arm] train start $(ts)"
    timeout -s KILL 7200 $P -m rl.m2.train_sac --run_name $RUN --case can_soup__fh --nominal_root $R2S --retarget se2 \
      --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 4500 --gamma 0.99 --checkpoint_interval 500 \
      --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 $x --headless >> $RD.log 2>&1
    echo "[r2s $arm] train exit $(ts) $(grep -a -m1 Traceback $RD.log)"
  fi
  ck=$RD/agent_final.pt; [ -e $ck ] || { echo "[r2s $arm] NO CHECKPOINT"; continue; }
  for s in 0 1 2 3; do
    o=$E/r2s${arm}se2_det0_can_soup__fh_s$s; [ -e $o/summary.json ] && continue; rl/m2/isaac_gap.sh
    timeout -s KILL 2400 $P -m rl.m2.eval --case can_soup__fh --nominal_root $N --retarget se2 --perturb random --seed $s --num_envs 64 \
      --sac_checkpoint $ck --output $o --headless > $o.log 2>&1
    echo "[eval] r2s $arm s$s $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
  done
done
echo R2S_DONE
