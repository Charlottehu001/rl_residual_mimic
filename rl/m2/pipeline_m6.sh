#!/bin/bash
# M6: RQ-U under ideal perception (charter RQ-P axis, labelled GT arm): GT nominals of the 5 held-out objects remove the perception
# failures that leave only one usable RGB held-out object. Same reproducible protocol (seeded obs noise, PHYSX_DET=0, se2r base).
#  A base B1-se2r on the held-out GT nominals (s0-3)
#  B SAC-12 (trained with simulated perception error) frozen, same episodes
#  C SAC-14 = SAC-12 recipe on the 97-demo set WITHOUT planning error (artifacts/m2/demo_nominal_gt) + the 3 dev GT nominals; same evals
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0
P=~/miniconda3/envs/isaaclab/bin/python; N=artifacts/m1_b0/nominal_gt_v14; E=artifacts/m2/eval_m6; mkdir -p $E
HELD="bottle_ranch carton_oj can_tomato_sauce whiteboard_eraser mouse"
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ts() { date -u +%H:%M:%S; }
ev() { local o=$1; shift; [ -e $o/summary.json ] && return; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --nominal_root $N --retarget se2r --perturb random --num_envs 64 --output $o --headless "$@" > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"; }
for o in $HELD; do for s in 0 1 2 3; do ev $E/base_${o}_s$s --case $o --seed $s; done; done
for o in $HELD; do for s in 0 1 2 3; do ev $E/sac12_${o}_s$s --case $o --seed $s --sac_checkpoint artifacts/m2/runs/m5_sac12_shape/agent_final.pt --shape_obs; done; done
echo "[m6] wait for GT demo build $(ts)"
until [ $(grep -l DEMO_DONE artifacts/m5_data/build_gt_*.log 2>/dev/null | wc -l) -eq 6 ]; do sleep 60; done
T=artifacts/m2/train_cases_v14gt; rm -rf $T; mkdir -p $T
python3 - <<'PY'
import os, collections
from pathlib import Path
R = Path('artifacts/m2/demo_nominal_gt'); T = Path('artifacts/m2/train_cases_v14gt')
by = collections.defaultdict(list)
for d in sorted(R.iterdir()):
    if (d / 'meta.json').exists():
        by[d.name.split('__')[0]].append(d)
pick = []
while len(pick) < 253 and any(by.values()):
    for k in sorted(by):
        if by[k] and len(pick) < 253:
            pick.append(by[k].pop(0))
for d in pick:
    os.symlink(d.resolve(), T / d.name)
for c in ('can_soup', 'bottle_bbq', 'carton_milk'):
    os.symlink(Path('artifacts/m1_b0/nominal_gt_v14', c).resolve(), T / c)
print('[m6] training cases', len(list(T.iterdir())))
PY
RUN=m6_sac14_gt; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
CASES=$(ls $T | tr '\n' ',' | sed 's/,$//'); rl/m2/isaac_gap.sh; echo "[sac14] start $(ts)"
$P -m rl.m2.train_sac --run_name $RUN --case $CASES --nominal_root $T --retarget se2r \
   --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 12000 --gamma 0.99 --checkpoint_interval 1000 \
   --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --shape_obs --headless >> $RD.log 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do sleep 60; newest=$(stat -c %Y $RD.log $RD/events* $RD/checkpoints/* 2>/dev/null | sort -n | tail -1)
  [ $(( $(date +%s) - newest )) -gt 900 ] && { echo "[sac14] log silent -> kill"; kill -9 $pid; sleep 5; break; }; done
wait $pid 2>/dev/null; echo "[sac14] train exit $(ts) $(grep -a -m1 Traceback $RD.log)"
ck=$RD/agent_final.pt; [ -e $ck ] || ck=$(ls $RD/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
[ -z "$ck" ] && { echo "[sac14] NO CHECKPOINT"; echo M6_DONE; exit 0; }
for o in $HELD; do for s in 0 1 2 3; do ev $E/sac14_${o}_s$s --case $o --seed $s --sac_checkpoint $ck --shape_obs; done; done
echo M6_DONE
