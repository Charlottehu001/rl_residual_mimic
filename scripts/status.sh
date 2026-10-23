#!/bin/bash
# Progress panel for the background jobs (read-only). Run:  watch -n 60 bash scripts/status.sh
cd "$(dirname "$0")/.."
echo "===== $(date '+%H:%M:%S %Z')  后台进度 ====="
echo
echo "[GPU] 已用 / 总显存: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
echo
echo "[正在运行的任务]"
pgrep -fa "isaaclab/bin/python -m rl|sam3d_run.py|forehoi_run.py|perception\.(track_object_6d|camera_motion|hand_track_window|forehoi_register|sam2_propagate)|hand_ruler.py|detect_mask.py|undistort_aria" \
  | grep -v pgrep | sed -E 's#/home/[^ ]*/bin/python ##; s#--headless.*##' | cut -c1-150 | sed 's/^/  /'
echo
echo "[M4 留出物体感知链]  日志 artifacts/m3_rgb/m4.log"
grep -E "^==|M4_PERCEPTION_DONE|FAIL|M4_ALL_DONE|M4_NOMINALS_DONE|SKIP" artifacts/m3_rgb/m4.log 2>/dev/null | tail -6 | sed 's/^/  /'
for o in can_tomato_sauce bottle_ranch carton_oj whiteboard_eraser mouse; do
  M=artifacts/m3_rgb/$o; F=artifacts/m3_rgb/forehoi/$o; s=""
  for step in "frames:$M/frames/undistort_report.json" "mask:$M/input/mask.png" "SAM3D:$M/sam3d/mesh.glb" "手尺:$M/hand_ruler/hand_ruler.json" \
              "SAM2:$M/sam2/masks" "跟踪:$M/track_v2d/track.json" "手:$M/hands/hands.npz" "相机:$M/camera/camera_motion.npz" \
              "ForeHOI:$F/run_s42/mesh.glb" "FH跟踪:$F/track_v2d/track.json" "名义:artifacts/m3_rgb/nominal_rgb_v14/${o}__fh/nominal.npz"; do
    n=${step%%:*}; p=${step#*:}; [ -e "$p" ] && s="$s ✔$n" || s="$s ·$n"
  done
  printf "  %-18s%s\n" $o "$s"
done
echo
echo "[Isaac 评估结果，最近 6 条]  日志 artifacts/m3_rgb/v14_batch.log"
grep -E " done " artifacts/m3_rgb/v14_batch.log | tail -6 | sed 's/^/  /'
echo
echo "[残差 RL 训练（另一个会话）]"
for f in $(ls -t artifacts/m2/runs/*/checkpoints 2>/dev/null -d | head -2); do
  echo "  $(basename $(dirname $f)): 最新检查点 $(ls -t $f | head -1)"
done
for d in $(ls -td artifacts/m2/eval_v14/*/ 2>/dev/null | head -4); do
  [ -e $d/summary.json ] && echo "  评估 $(basename $d): 严格成功率 $(python3 -c "import json;print(round(json.load(open('$d/summary.json'))['success_rate']*100,1))")%"
done
