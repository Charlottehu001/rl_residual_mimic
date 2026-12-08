#!/bin/bash
# Ordered GPU queue for the night of 2026-12-08: main objects first, code-test object after.
cd /home/jiajia/repos/rl_residual_mimic
CASES="carton_milk bottle_bbq" scripts/req_wp5_chain3.sh >> artifacts/req_wp5/chain3.log 2>&1   # new mapping + residual with tracking reward
scripts/req_wp5_chain2.sh >> artifacts/req_wp5/chain2.log 2>&1                                  # old mapping: tracking reward on/off
scripts/req_wp5_chain.sh >> artifacts/req_wp5/chain.log 2>&1                                    # soup can, 3 seeds
CASES=carton_oj scripts/req_wp5_chain3.sh >> artifacts/req_wp5/chain3.log 2>&1
echo NIGHT_QUEUE_DONE >> artifacts/req_wp5/queue.log
