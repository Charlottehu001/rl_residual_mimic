#!/bin/bash
# M4 evals (protocol in paper_log): B1-se2 random s0-s3 on the RGB ForeHOI nominal and the GT nominal of each held-out object.
# Waits for each object's fh nominal; never starts a Kit while SAM 3D / ForeHOI is running (shared 16 GB GPU).
cd /home/jiajia/repos/rl_residual_mimic
for o in "$@"; do
  until [ -e artifacts/m3_rgb/nominal_rgb_v14/${o}__fh/nominal.npz ] || grep -q "FAIL.* $o\|SKIP nominal $o" artifacts/m3_rgb/m4.log; do sleep 60; done
  for arm in rgb gt; do
    c=$o; [ $arm = rgb ] && c=${o}__fh
    [ $arm = rgb ] && [ ! -e artifacts/m3_rgb/nominal_rgb_v14/$c/nominal.npz ] && { echo "SKIP eval $c (no nominal)"; continue; }
    for s in 0 1 2 3; do
      while pgrep -f "sam3d_run.py|forehoi_run.py" > /dev/null; do sleep 30; done
      flock artifacts/m3_rgb/.gpu.lock rl/m3/run_v14_batch.sh $arm b1se2 "$s" $c | grep -v BATCH_DONE
    done
  done
done
echo M4_EVAL_DONE
