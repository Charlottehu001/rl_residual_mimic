#!/bin/bash
# M4 held-out evaluation: a FROZEN residual checkpoint (trained on dev objects only) applied to held-out objects' RGB(ForeHOI)
# nominals + se2 base, strict random perturbations s0-s3 (same seeds/protocol as every B1-se2 arm). No training here.
# usage: rl/m2/eval_m4.sh CHECKPOINT RUN_TAG OBJ [OBJ ...]      e.g. rl/m2/eval_m4.sh artifacts/m2/runs/dev3_fh_sac4_se2/agent_final.pt sac4 bottle_ranch carton_oj
set -u
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python
CK=$1; TAG=$2; shift 2
RT=${RETARGET:-se2}   # B1 base of the residual (se2, or se2r for v2)
N=artifacts/m3_rgb/nominal_rgb_v14; R=artifacts/m2/eval_m4; mkdir -p $R
[ -e "$CK" ] || { echo "no checkpoint $CK"; exit 1; }
for obj in "$@"; do
  c=${obj}__fh
  [ -e $N/$c/meta.json ] || { echo "SKIP $c: nominal missing"; continue; }
  for s in 0 1 2 3; do
    v=""; [ $s = 0 ] && v="--video"
    o=$R/${TAG}_${c}_random_s$s; [ -e $o/summary.json ] && continue; rm -rf "${o:?}"
    rl/m2/isaac_gap.sh
    echo "[m4 $TAG] $c s$s start $(date -u +%H:%M:%S)"
    timeout -s KILL 2400 $P -m rl.m2.eval --case $c --nominal_root $N --retarget $RT --sac_checkpoint $CK ${EVAL_EXTRA:-} \
       --num_envs 64 --perturb random --seed $s $v --output $o --headless > $o.log 2>&1
    echo "[m4 $TAG] $c s$s exit=$? $(date -u +%H:%M:%S) $(grep -a '"success_rate"' $o.log)"
  done
done
echo M4_EVAL_DONE
