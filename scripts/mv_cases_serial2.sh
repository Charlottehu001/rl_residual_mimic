#!/bin/bash
# After the eraser chain: soup can, parmesan can, puzzle toy, one after another.
cd /home/jiajia/repos/rl_residual_mimic
until grep -q MV_CASES_SERIAL_DONE artifacts/mv_cases_serial.log; do sleep 60; done
for a in can_soup:152:450 can_parmesan:159:300 puzzle_toy:62:300; do IFS=: read C REG N <<< "$a"; bash scripts/mv_case.sh $C $REG $N >> artifacts/mv/$C/chain.log 2>&1; done
echo MV_CASES_SERIAL2_DONE
