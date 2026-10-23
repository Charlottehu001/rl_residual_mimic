#!/bin/bash
# M4 held-out objects: frozen RGB chain (docs/paper_log.md "M4 协议"), one object at a time.
#   run_case.sh (SAM 3D line + hands + camera) -> ForeHOI inputs/run -> register + tracker + camera (forehoi/chain.sh)
#   -> <name>__fh case dir -> nominal v1.4.   usage: m4_chain.sh NAME "CLIPS" MOVE_START MOVE_END "PROMPT."
set -u
cd /home/jiajia/repos/rl_residual_mimic
NAME=$1; CLIPS=$2; MS=$3; ME=$4; PROMPT=$5
N=$(( $(echo $CLIPS | tr ',' '\n' | wc -l) * 150 - 1 ))
FIRST=$(( MS - 30 < 0 ? 0 : MS - 30 )); LAST=$(( ME + 60 > N ? N : ME + 60 ))
gpu_free() {  # wait until >= $1 GB of GPU memory is free (other sessions' Kit processes share the card)
  while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $(( $1 * 1024 )) ]; do sleep 30; done
}
echo "== $NAME clips $CLIPS input $MS window $FIRST-$LAST prompt '$PROMPT'"
LOCK=artifacts/m3_rgb/.gpu.lock   # one GPU-heavy job of this session at a time (shared with m4_eval.sh)
gpu_free 10
flock $LOCK rl/m3/run_case.sh $NAME "$CLIPS" $MS $FIRST $LAST "$PROMPT" || { echo "FAIL run_case $NAME"; exit 1; }
F=artifacts/m3_rgb/forehoi/$NAME; M=artifacts/m3_rgb/$NAME
[ -e $F/inputs/views.json ] || tools/hand_mesh_env/bin/python perception/forehoi_inputs.py $M $MS $F/inputs
V=$(python3 -c "import json;print(','.join(map(str,json.load(open('$F/inputs/views.json'))['views'])))")
gpu_free 9
[ -e $F/run_s42/report.json ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock $LOCK timeout 3600 tools/forehoi_env/bin/python perception/forehoi_run.py \
  --frames-dir $PWD/$F/inputs/frames --obj-mask-dir $PWD/$F/inputs/obj_masks --hand-mask-dir $PWD/$F/inputs/hand_masks \
  --frames $V --out-dir $PWD/$F/run_s42 --lowvram > $F/run_s42.log 2>&1
[ -e $F/run_s42/mesh.glb ] || { echo "FAIL forehoi $NAME"; exit 1; }
artifacts/m3_rgb/forehoi/chain.sh $NAME $M || { echo "FAIL fh-chain $NAME"; exit 1; }
D=artifacts/m3_rgb/${NAME}__fh; mkdir -p $D
for s in hands local frames input sam2 hand_ruler; do ln -sfn ../$NAME/$s $D/$s; done
ln -sfn ../forehoi/$NAME/track_v2d $D/track_v2d; ln -sfn ../forehoi/$NAME/camera $D/camera; ln -sfn ../forehoi/$NAME/sam3d_fh $D/sam3d
echo "M4_PERCEPTION_DONE $NAME"
