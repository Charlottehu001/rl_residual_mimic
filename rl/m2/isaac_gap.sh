#!/bin/bash
# Wait until no Isaac Kit python process is younger than 90 s (two Kit processes starting together crash with a carb
# mutex assertion).  Matches only real interpreter processes (cmdline anchored), not shells that mention the path.
while true; do
  young=0
  for pid in $(pgrep -f "^/home/jiajia/miniconda3/envs/isaaclab/bin/python"); do
    et=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$et" ] && [ "$et" -lt 90 ] && young=1
  done
  [ "$young" = 0 ] && break
  sleep 10
done
