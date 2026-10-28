#!/bin/bash
# Throughput probe: same SAC recipe at 1024 and 2048 parallel envs (30 GOID cases), 300 trainer steps each; logs wall time + GPU memory.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; T=artifacts/m2/train_cases_v10; CASES=$(ls $T | tr '\n' ',' | sed 's/,$//')
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
for n in 1024 2048; do
  RUN=scale_probe_$n; rm -rf artifacts/m2/runs/$RUN; rl/m2/isaac_gap.sh; t0=$(date +%s)
  ( while sleep 20; do nvidia-smi --query-gpu=memory.used --format=csv,noheader >> artifacts/m2/runs/$RUN.mem; done ) & mp=$!
  timeout -s KILL 3600 $P -m rl.m2.train_sac --run_name $RUN --case $CASES --nominal_root $T --retarget se2r \
    --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs $n --timesteps 300 --gamma 0.99 --checkpoint_interval 1000 \
    --learning_starts 100 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --headless > artifacts/m2/runs/$RUN.log 2>&1
  rc=$?; kill $mp; echo "[probe] envs=$n rc=$rc wall=$(( $(date +%s) - t0 ))s maxmem=$(sort -n artifacts/m2/runs/$RUN.mem | tail -1) $(grep -a -m1 -iE 'Traceback|out of memory' artifacts/m2/runs/$RUN.log)"
done
echo PROBE_DONE
