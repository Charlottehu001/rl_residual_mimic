#!/bin/bash
# Ordered GPU queue (2026-12-08 16:10): palm-penalty recipe first (BBQ 3rd seed, then milk carton 3 seeds),
# then the old-mapping on/off comparison and the soup can.
cd /home/jiajia/repos/rl_residual_mimic
L=artifacts/req_wp5
CASES=bottle_bbq SEED=2 scripts/req_wp5_chain6.sh >> $L/chain6.log 2>&1
CASES=carton_milk SEED=0 scripts/req_wp5_chain6.sh >> $L/chain6.log 2>&1
CASES=carton_milk SEED=1 scripts/req_wp5_chain6.sh >> $L/chain6.log 2>&1
CASES=carton_milk SEED=2 scripts/req_wp5_chain6.sh >> $L/chain6.log 2>&1
scripts/req_wp5_chain2.sh >> $L/chain2.log 2>&1
scripts/req_wp5_chain.sh >> $L/chain.log 2>&1
echo DAY_QUEUE2_DONE >> $L/queue.log
