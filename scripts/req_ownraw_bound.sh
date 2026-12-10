#!/bin/bash
# Bound test: BBQ bottle, uncorrected own-perception nominal (grasp point 2.6 cm too high, on the cap). With the default residual position bound
# (+-2 cm) the residual cannot reach the body: 0/16 -> 0/16. One variable changed: position bound +-4 cm. Same recipe, seed 0.
cd /home/jiajia/repos/rl_residual_mimic
RES_POS_M=0.04 ROOT=artifacts/req_wp4/nominal_own_v1 E=artifacts/req_ownraw4 CASE=bottle_bbq SEEDS="0" TAG=ownraw4cm EXTRA="--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1" bash scripts/req_own.sh
echo OWNRAW_BOUND_DONE
