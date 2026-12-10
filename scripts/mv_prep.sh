#!/bin/bash
# Prepare new demonstrations for scripts/mv_case.sh: demonstration record (GT object motion only), stereo pairs, frame links, learned stereo depth.
# usage: scripts/mv_prep.sh CASE:OBJECT_ID ...
cd /home/jiajia/repos/rl_residual_mimic
IL=~/miniconda3/envs/isaaclab/bin/python
for co in "$@"; do
  C=${co%%:*}; O=${co##*:}; D=artifacts/mv/$C; M=artifacts/req_wp4/nominal_req_v5/$C; mkdir -p $M $D/frames $D/reg
  python3 scripts/select_clip_objmotion.py $O | python3 -c "
import json,sys;d=json.load(sys.stdin)
m=dict(case_id='$C',selection='object_motion',rule='scripts/select_clip_objmotion.py (GT object motion only; no hand annotation, no image)',clip_key=d['clip_key'],run=d['run'],move_start=d['move_start'],move_end=d['move_end'],disp_m=d['disp_m'],frames=d['frames'],skipped=d['skipped'],active_hand=None)
json.dump(m,open('$M/meta.json','w'),indent=1);print('$C',m['clip_key'],m['run'],m['move_start'],m['move_end'])"
  PYTHONPATH=tools/hand_tracking_toolkit:. $IL perception/mv/stereo_depth.py $C --save 2>&1 | tail -1
  i=0; for f in $(ls $D/stereo/*_rgb.png | sort); do ln -sfn $PWD/$f $D/frames/$(printf %06d $i).png; i=$((i+1)); done
  python3 -c "import json;json.dump({'frames':list(range($i))},open('$D/frames/undistort_report.json','w'))"
  echo "[$C] $i frames; learned stereo $(date +%H:%M)"
  tools/foundationstereo_env/bin/python perception/mv/stereo_learned.py $D/stereo >> $D/stereo_learned.log 2>&1
  echo "PREP_DONE $C $(date +%H:%M)"
done
echo MV_PREP_ALL_DONE
