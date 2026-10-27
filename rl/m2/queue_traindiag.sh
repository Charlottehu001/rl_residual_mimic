#!/bin/bash
# Diagnostic: does the many-object residual beat the base ON ITS OWN TRAINING CASES? (separates "cannot fit many objects" from
# "cannot generalise"). Same seeded episodes for base and residual; 256 envs over ~213-228 cases, seeds 0-1.
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; O=artifacts/m2/traindiag; mkdir -p $O
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
run() { local o=$1; shift; [ -e $o ] && return; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.diag_base_cases --retarget se2r --num_envs 256 --out $o "$@" --headless > $o.log 2>&1
  echo "[traindiag] $(basename $o) $(grep -a DIAG_DONE $o.log) $(grep -a -m1 Traceback $o.log)"; }
for s in 0 1; do
  run $O/v12_base_s$s.json --root artifacts/m2/train_cases_v12 --seed $s
  run $O/v12_sac12_s$s.json --root artifacts/m2/train_cases_v12 --seed $s --sac_checkpoint artifacts/m2/runs/m5_sac12_shape/agent_final.pt --shape_obs
  run $O/v14_base_s$s.json --root artifacts/m2/train_cases_v14gt --seed $s
  run $O/v14_sac14_s$s.json --root artifacts/m2/train_cases_v14gt --seed $s --sac_checkpoint artifacts/m2/runs/m6_sac14_gt/agent_final.pt --shape_obs
done
echo TRAINDIAG_DONE
