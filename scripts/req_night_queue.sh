#!/bin/bash
# Ordered GPU queue (restarted 2026-12-08 06:00): runs after the chain4 job that holds the GPU lock.
cd /home/jiajia/repos/rl_residual_mimic
L=artifacts/req_wp5
TRACK=0 SEED=0 scripts/req_wp5_chain5.sh >> $L/chain5.log 2>&1   # v4 mapping, residual without tracking reward (ablation)
TRACK=1 SEED=1 scripts/req_wp5_chain5.sh >> $L/chain5.log 2>&1   # v4 mapping, residual with tracking reward, 2nd training seed
TRACK=1 SEED=2 scripts/req_wp5_chain5.sh >> $L/chain5.log 2>&1   # 3rd training seed
scripts/req_wp5_chain2.sh >> $L/chain2.log 2>&1                  # old mapping: tracking reward on/off
scripts/req_wp5_chain.sh >> $L/chain.log 2>&1                    # soup can (code-test object), 3 seeds
echo NIGHT_QUEUE_DONE >> $L/queue.log
