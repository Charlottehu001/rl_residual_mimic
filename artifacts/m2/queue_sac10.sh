#!/bin/bash
# diag on the SAC-8 training set (v7, 2 seeds) -> GOID filter (base success in [0.1, 0.9]) -> SAC-10 -> SAC-8 training-seed replicate
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES; P=~/miniconda3/envs/isaaclab/bin/python
for s in 0 1; do
  o=artifacts/m2/report/diag_base_cases_v7_s$s.json; [ -e $o ] && continue
  rl/m2/isaac_gap.sh; timeout -s KILL 2400 $P -m rl.m2.diag_base_cases --root artifacts/m2/train_cases_v7 --retarget se2r --num_envs 256 --seed $s --out $o --headless 2>&1 | grep -E "DIAG_DONE|Traceback"
done
python3 - <<'PY'
import json, os
d0=json.load(open('artifacts/m2/report/diag_base_cases_v7_s0.json')); d1=json.load(open('artifacts/m2/report/diag_base_cases_v7_s1.json'))
T='artifacts/m2/train_cases_v10'; os.makedirs(T, exist_ok=True); keep=[]
for c in d0:
    s=d0[c]['success']+d1.get(c,{}).get('success',0); n=d0[c]['n']+d1.get(c,{}).get('n',0); r=s/max(n,1)
    if c.endswith('__fh') or 0.1 <= r <= 0.9:
        keep.append(c); os.symlink(os.path.realpath(f'artifacts/m2/train_cases_v7/{c}'), f'{T}/{c}') if not os.path.exists(f'{T}/{c}') else None
json.dump(dict(rule='GOID: keep procedural cases with zero-residual base success in [0.1, 0.9] over 2 diag seeds (+ the 3 dev fh cases)', kept=sorted(keep)),
          open('artifacts/m2/report/goid_filter_v10.json','w'), indent=1)
print('GOID kept', len(keep), 'of', len(d0))
PY
rl/m2/chain_sac10.sh
rl/m2/chain_sac8b.sh
echo QUEUE10_DONE
