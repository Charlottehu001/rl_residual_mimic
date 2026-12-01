#!/bin/bash
# Module D, contact-depth v1 (V2): solve on the 16 dev-pool objects, GT-scored evaluation, RGB nominals from <obj>__cs2, then
# B1-se2 (rigid re-targeting, no residual) on every plannable __cs2 nominal, charter protocol, seeds 0-1 x 64 (paired with
# artifacts/module_d/cs1/sim/B1_<obj>__fh_s*).  Dev-pool objects only (post-hoc).
cd /home/jiajia/repos/rl_residual_mimic
export NOMINAL_WITHDRAW=retreat OMP_NUM_THREADS=8 PYTHONPATH=tools/hand_tracking_toolkit:.
P=~/miniconda3/envs/isaaclab/bin/python; O=artifacts/module_d/cs2; mkdir -p $O/sim
$P -m perception.contact_depth 2>&1 | grep -v Warn > $O/contact_depth.log
$P scripts/eval_registration_d.py --gt --tag __cs2 --out $O 2>&1 | grep -v Warn > $O/eval.log
for d in artifacts/m3_rgb/*__cs2; do
  b=$(basename $d __cs2); grep -q '"status": "ok"' $d/contact_depth.json || continue
  echo "[nominal] $b: $(timeout 900 $P -c "
import sys,json;sys.setrecursionlimit(10000)
import rl.m1.gt_nominal as G, rl.m3.rgb_nominal as RN
G.IDS.setdefault('$b',int(json.load(open('artifacts/m1_b0/nominal_gt_v14/$b/meta.json'))['clip_key'].split(':')[0])); RN.build('${b}__cs2')" 2>&1 | grep -v Warn | tail -1 | cut -c1-200)"
done > $O/nominal.log
echo NOMINALS_DONE
unset PYTHONPATH OMP_NUM_THREADS
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 REC_CAM=object; RGB=artifacts/m3_rgb/nominal_rgb_v14
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
for n in $RGB/*__cs2; do c=$(basename $n); [ -e $n/meta.json ] || continue; for s in 0 1; do
  d=$O/sim/B1_${c}_s$s; [ -e $d/summary.json ] && continue; rl/m2/isaac_gap.sh; v=""; [ $s = 0 ] && v="--video"
  timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root $RGB --perturb random --seed $s --num_envs 64 $v --output $d \
    --headless --retarget se2 > $d.log 2>&1
  echo "[B1] $c s$s $(grep -a '"success_rate"' $d.log) $(grep -a -m1 Traceback $d.log)"
done; done
echo CS2_DONE
