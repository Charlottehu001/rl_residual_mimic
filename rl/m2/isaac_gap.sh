#!/bin/bash
# Wait until no isaaclab python process is younger than 90 s (two Kit processes starting together crash with a carb mutex assertion).
while true; do
  young=0
  for pid in $(pgrep -f "miniconda3/envs/isaaclab/bin/python" ); do
    [ "$pid" = "$$" ] && continue
    et=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$et" ] && [ "$et" -lt 90 ] && young=1
  done
  [ "$young" = 0 ] && break
  sleep 10
done
