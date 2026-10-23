#!/bin/bash
# Wait until no Isaac Kit python process is younger than 90 s (two Kit processes starting together crash with a carb
# mutex assertion).  Matches only real interpreter processes (cmdline anchored), not shells that mention the path.
# Also wait while the M3/M4 perception chain (SAM 3D / ForeHOI, peak ~9 GB) is running: a Kit start beside it OOMs it.
while true; do
  young=0
  for pid in $(pgrep -f "^/home/jiajia/miniconda3/envs/isaaclab/bin/python"); do
    et=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$et" ] && [ "$et" -lt 90 ] && young=1
  done
  pgrep -f "sam3d_run.py|forehoi_run.py" > /dev/null && young=1
  [ "$young" = 0 ] && break
  sleep 10
done
