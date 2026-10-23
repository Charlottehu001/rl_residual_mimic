#!/bin/bash
# ForeHOI dev runs (low-VRAM offload), one at a time
cd /home/jiajia/repos/rl_residual_mimic
run() {  # CASE INPUTS RUN
  local O=artifacts/m3_rgb/forehoi/$1; local I=$O/$2
  [ -e $O/$3/report.json ] && return
  V=$(python3 -c "import json;print(','.join(map(str,json.load(open('$I/views.json'))['views'])))")
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout 3600 tools/forehoi_env/bin/python perception/forehoi_run.py --frames-dir $PWD/$I/frames \
    --obj-mask-dir $PWD/$I/obj_masks --hand-mask-dir $PWD/$I/hand_masks --frames $V --out-dir $PWD/$O/$3 --lowvram > $O/$3.log 2>&1
  echo "$1 $3 $(grep -c DONE $O/$3.log)"
}
for a in "$@"; do run $a; done
