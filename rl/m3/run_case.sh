#!/bin/bash
# One RGB perception chain for one demo (frozen rules as used on the dev objects, 2026-10-23):
#   undistort frames of the run -> text-prompt box (no-border rule) + SAM mask on the input frame -> SAM 3D (seed 42)
#   -> hand ruler v2 -> SAM2 propagation -> tracker v2d -> HaWoR window -> camera motion v1.1.
# The RGB nominal is then built with  python -m rl.m3.rgb_nominal NAME  (needs DEV/meta entries for NAME).
# usage: rl/m3/run_case.sh NAME "CLIP1,CLIP2,..." INPUT_RUN_FRAME FIRST_RUN_FRAME LAST_RUN_FRAME "PROMPT."
set -eu
cd "$(dirname "$0")/../.."
NAME=$1; RUN=$2; IN=$3; FIRST=$4; LAST=$5; PROMPT=$6
M=artifacts/m3_rgb/$NAME; mkdir -p $M/_tmp
HM=tools/hand_mesh_env/bin/python; RGB=tools/hot3d_rgb_env/bin/python
export PYTHONPATH=. YOLO_AUTOINSTALL=false
IFS=, read -ra CL <<< "$RUN"
# 1. frames: run index i lives in clip CL[i/150], frame i%150
for k in "${!CL[@]}"; do
  lo=$(( k * 150 )); hi=$(( lo + 149 ))
  a=$(( FIRST > lo ? FIRST : lo )); b=$(( LAST < hi ? LAST : hi ))
  [ $a -gt $b ] && continue
  [ -e $M/_tmp/c$k/undistort_report.json ] || $RGB perception/undistort_aria.py --frames tools/hot3d_data/clip-$(printf %06d ${CL[$k]}).tar $((a-lo)) $((b-lo)) $M/_tmp/c$k > /dev/null
done
python3 - "$M" "$RUN" <<'EOF'
import json, os, sys
from pathlib import Path
M = Path(sys.argv[1]); clips = sys.argv[2].split(','); out = M / 'frames'; out.mkdir(exist_ok=True); fr = []; rep = None
for k in range(len(clips)):
    d = M / '_tmp' / f'c{k}'
    if not (d / 'undistort_report.json').exists():
        continue
    r = json.load(open(d / 'undistort_report.json')); rep = rep or r
    for f in r['frames']:
        q = out / f'{f + 150 * k:06d}.png'
        if not q.exists():
            os.link(d / f'{f:06d}.png', q)
        fr.append(f + 150 * k)
json.dump(dict(rep, frames=fr, frame_numbering='index in the concatenated HOT3D run'), open(out / 'undistort_report.json', 'w'), indent=1)
EOF
python3 -m rl.m3.localize $M
OFF=$(python3 -c "import json;print(json.load(open('$M/local/offset.json'))['run_offset'])"); LIN=$((IN - OFF))
# 2. mask, SAM 3D, hand ruler
[ -e $M/input/mask.png ] || $HM perception/detect_mask.py $M/frames/$(printf %06d $IN).png "$PROMPT" $M/input --no-border
if [ ! -e $M/sam3d/mesh.glb ]; then
  E=$PWD/tools/sam3d_env
  (cd tools/sam-3d-objects && CONDA_PREFIX=$E PATH=$E/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $E/bin/python ../../perception/sam3d_run.py 42 ../../$M/frames/$(printf %06d $IN).png ../../$M/input/mask.png ../../$M/sam3d)
fi
python3 - "$M" "$IN" <<'EOF'
import json, os, sys
from pathlib import Path
M = Path(sys.argv[1]); inp = int(sys.argv[2]); src = M / 'frames'; dst = M / 'ruler_frames'; dst.mkdir(exist_ok=True)
r = json.load(open(src / 'undistort_report.json')); fr = [f for f in range(inp - 15, inp + 1) if f in r['frames']]
for f in fr:
    if not (dst / f'{f:06d}.png').exists():
        os.link(src / f'{f:06d}.png', dst / f'{f:06d}.png')
json.dump(dict(r, frames=fr), open(dst / 'undistort_report.json', 'w'), indent=1)
EOF
[ -e $M/hand_ruler/hand_ruler.json ] || $HM perception/hand_ruler.py $M/ruler_frames $M/input/mask.png $M/sam3d $M/hand_ruler
# 3. SAM2 (list-position start) -> local + run-indexed masks
if [ ! -d $M/sam2/masks ]; then
  $HM -m perception.sam2_propagate $M/local/frames $LIN $M/input/mask.png $M/sam2_local
  python3 - "$M" "$OFF" <<'EOF'
import os, sys
from pathlib import Path
M = Path(sys.argv[1]); off = int(sys.argv[2])
(M / 'local/masks').mkdir(exist_ok=True); (M / 'sam2/masks').mkdir(parents=True, exist_ok=True)
for p in (M / 'sam2_local/masks').glob('*.png'):
    os.link(p, M / 'local/masks' / p.name); os.link(p, M / 'sam2/masks' / f'{int(p.stem) + off:06d}.png')
EOF
fi
# 4. tracker v2d, hands, camera
[ -e $M/track_v2d/track.json ] || PYOPENGL_PLATFORM=egl $HM -m perception.track_object_6d $M/local/frames $LIN $M/input/mask.png $M/sam3d $M/hand_ruler/hand_ruler.json $M/track_v2d v2d $M/local/masks
[ -e $M/hands/hands.npz ] || $HM -m perception.hand_track_window $M/frames $IN $M/input/mask.png $M/hands
[ -e $M/camera/camera_motion.npz ] || $HM -m perception.camera_motion $M/frames $IN $M/sam2/masks $M/hands/hands.npz $M/track_v2d $M/camera $OFF
echo "CASE_DONE $NAME"
