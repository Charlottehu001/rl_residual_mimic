#!/bin/bash
# ForeHOI object line -> frozen tracker v2d -> camera motion v1.1, on a host case dir (all other chain products reused)
# usage: chain.sh CASE HOST_DIR
set -eu
cd /home/jiajia/repos/rl_residual_mimic
C=$1; M=$2; F=artifacts/m3_rgb/forehoi/$C; HM=tools/hand_mesh_env/bin/python; export PYTHONPATH=. PYOPENGL_PLATFORM=egl
OFF=$(python3 -c "import json;print(json.load(open('$M/local/offset.json'))['run_offset'])")
IN=$(python3 -c "import json;r=json.load(open('$M/hand_ruler/hand_ruler.json'));print(int(r['frames'][-1].split('.')[0]))")
[ -e $F/sam3d_fh/register.json ] || $HM -m perception.forehoi_register $M/sam3d $F/run_s42/mesh.glb $M/input/mask.png $M/frames $M/hand_ruler/hand_ruler.json $F/sam3d_fh
[ -e $F/track_v2d/track.json ] || $HM -m perception.track_object_6d $M/local/frames $((IN - OFF)) $M/input/mask.png $F/sam3d_fh $M/hand_ruler/hand_ruler.json $F/track_v2d v2d $M/local/masks
[ -e $F/camera/camera_motion.npz ] || $HM -m perception.camera_motion $M/frames $IN $M/sam2/masks $M/hands/hands.npz $F/track_v2d $F/camera $OFF
echo "CHAIN_DONE $C"
