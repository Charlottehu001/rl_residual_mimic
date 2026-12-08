#!/bin/bash
# Ordered GPU queue (2026-12-08 22:35, user decision: ablations only on the final mapping; no old-mapping comparison, no soup can).
# v5 nominal: baseline + palm recipe x 3 seeds (milk carton, BBQ bottle), then the tracking-reward-off arm x 3 seeds on both.
# Finished trainings / evals are skipped by the chain scripts, so this can restart after req_night_queue2.sh was stopped.
cd /home/jiajia/repos/rl_residual_mimic
L=artifacts/req_wp5
for C in carton_milk bottle_bbq; do
  scripts/req_wp5_b1v5.sh $C >> $L/chain7.log 2>&1
  for S in 0 1 2; do CASES=$C SEED=$S scripts/req_wp5_chain7.sh >> $L/chain7.log 2>&1; done
  echo "V5_DONE $C" >> $L/chain7.log
done
for S in 0 1 2; do for C in carton_milk bottle_bbq; do CASES=$C SEED=$S scripts/req_wp5_chain8.sh >> $L/chain8.log 2>&1; done; done
echo NIGHT_QUEUE3_DONE >> $L/queue.log
