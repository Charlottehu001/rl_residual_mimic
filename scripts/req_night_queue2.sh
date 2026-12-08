#!/bin/bash
# Ordered GPU queue (2026-12-08 21:20): v5 nominal (yaw-robust heading), palm recipe. Milk carton first, then BBQ bottle,
# then the old-mapping on/off comparison and the soup can.
cd /home/jiajia/repos/rl_residual_mimic
L=artifacts/req_wp5
for C in carton_milk bottle_bbq; do
  scripts/req_wp5_b1v5.sh $C >> $L/chain7.log 2>&1
  for S in 0 1 2; do CASES=$C SEED=$S scripts/req_wp5_chain7.sh >> $L/chain7.log 2>&1; done
  echo "V5_DONE $C" >> $L/chain7.log
done
scripts/req_wp5_chain2.sh >> $L/chain2.log 2>&1
scripts/req_wp5_chain.sh >> $L/chain.log 2>&1
echo NIGHT_QUEUE2_DONE >> $L/queue.log
