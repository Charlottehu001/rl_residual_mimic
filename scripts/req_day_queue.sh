#!/bin/bash
# Ordered GPU queue (2026-12-08 12:10), replaces the tail of req_night_queue.sh: waits for training seed 2, then
# palm-contact-penalty runs on the BBQ bottle, then the old-mapping on/off comparison and the soup can.
cd /home/jiajia/repos/rl_residual_mimic
L=artifacts/req_wp5
until grep -q "CHAIN5_DONE seed=2 track=1" $L/chain5.log; do sleep 30; done
CASES=bottle_bbq SEED=1 scripts/req_wp5_chain6.sh >> $L/chain6.log 2>&1
CASES=bottle_bbq SEED=0 scripts/req_wp5_chain6.sh >> $L/chain6.log 2>&1
scripts/req_wp5_chain2.sh >> $L/chain2.log 2>&1
scripts/req_wp5_chain.sh >> $L/chain.log 2>&1
echo DAY_QUEUE_DONE >> $L/queue.log
