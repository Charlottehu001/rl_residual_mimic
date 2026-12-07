#!/bin/bash
# Module F test: U-pipeline v1.2 = v1.1 with (a) robot-side cloud by true line-of-sight ray casting (U_CLOUD=raycast) and
# (b) rehearsal object = free-space carved cloud instead of its convex hull (U_PROXY_SHAPE=carve, perception/u_carve.py).
# Dev pool, post-hoc. usage: scripts/module_f/u12.sh OUTDIR "NOMINAL_ROOT:case ..."   (placeholder-grasp nominals must exist)
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES PHYSX_DET=0 PIP_CONFIG_FILE=/dev/null U_CLOUD=raycast U_PROXY_SHAPE=carve
PI=~/miniconda3/envs/isaaclab/bin/python; PG=tools/graspgenx_env/bin/python; PC=tools/rgbtrack_env/bin/python
F=$1; mkdir -p $F/grasps
ts() { date -u +%H:%M:%S; }
for rc in $2; do R=${rc%%:*}; c=${rc##*:}
  G=$F/grasps/rgb_$c.json
  if [ -n "$U12_CANDS" ]; then   # v1.2b (adopted): candidates from the v1.1 cloud in $U12_CANDS; the line-of-sight cloud is used only for carving
    C=$F/cloud/rgb_$c.json; mkdir -p $F/cloud
    [ -e $G ] || cp $U12_CANDS/rgb_$c.json $U12_CANDS/rgb_$c.pc.npy $F/grasps/
    [ -e ${G%.json}.carve.ply ] || { [ -e $C ] || $PG perception/u_grasp_gen.py $R/$c $C --arm A 2>&1 | grep -E "arm A|Error"
      $PC perception/u_carve.py $C | tail -1; cp ${C%.json}.carve.ply ${G%.json}.carve.ply; }
  else
    [ -e $G ] || $PG perception/u_grasp_gen.py $R/$c $G --arm A 2>&1 | grep -E "arm A|Error"
    [ -e ${G%.json}.carve.ply ] || $PC perception/u_carve.py $G | tail -1
  fi
  $PI -m perception.u_proxy_cases $R/$c $G $F/proxy_rgb 5 2>&1 | grep -E "__k|Error|NO_"
done
exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
ev() {  # out root case seed nenv
  local o=$1; [ -e $o/summary.json ] && return; rm -rf $o; mkdir -p $(dirname $o); rl/m2/isaac_gap.sh
  local v=""; [ "$4" = 0 ] && v="--video"
  REC_CAM=object timeout -s KILL 2400 $PI -m rl.m2.eval --case $3 --nominal_root $2 --retarget se2 --perturb random --seed $4 --num_envs $5 $v --output $o --headless > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
}
for d in $F/proxy_rgb/*; do ev $F/proxy_eval_rgb/$(basename $d) $F/proxy_rgb $(basename $d) 100 32; done
for rc in $2; do R=${rc%%:*}; c=${rc##*:}
  $PI -m perception.u_proxy_pick $R/$c $F/grasps/rgb_$c.json $F/proxy_rgb $F/proxy_eval_rgb $F/nominal_U_rgb 2>&1 | grep picked
done
for rc in $2; do c=${rc##*:}; for s in 0 1; do ev $F/eval/U_rgb_${c}_s$s $F/nominal_U_rgb $c $s 64; done; done
echo U12_DONE $(ts)
