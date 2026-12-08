#!/bin/bash
cd /home/jiajia/repos/rl_residual_mimic
ROOT=artifacts/req_wp4/nominal_req_v2 OUTDIR=artifacts/req_wp4/replay_v2 scripts/req_wp4_replay.sh carton_milk bottle_bbq carton_oj
ROOT=artifacts/req_wp4/nominal_req_v2f OUTDIR=artifacts/req_wp4/replay_v2f scripts/req_wp4_replay.sh carton_milk bottle_bbq carton_oj
echo V2_ALL_DONE
