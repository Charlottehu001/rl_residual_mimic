#!/bin/bash
# M5 pipeline, runs unattended (nohup): more demonstrations + planning-mesh shape code, then train and evaluate.
#  1 wait for the HOT3D clip download; index + screen every local clip (single-hand pick-move-place, non-held-out objects)
#  2 build training nominals (rl/m3/demo_nominal.py: real object + 2 procedural variants per demo, simulated perception error)
#  3 PhysX enhanced determinism ON if the two repeat runs agreed episode by episode (artifacts/m2/repeat/det_*)
#  4 base B1-se2r re-evaluated under the same physics setting (paired comparisons need the same simulator)
#  5 SAC-12 = SAC-10 recipe (bc_alpha 2.5, se2r base) with --shape_obs instead of --geom_obs, on the many-demo set
#  6 evaluate SAC-12 on dev can/bbq (s0-1) and held-out ranch (s0-3)
# usage: nohup rl/m2/pipeline_m5.sh > artifacts/m2/pipeline_m5.log 2>&1 &
cd /home/jiajia/repos/rl_residual_mimic
export OMNI_KIT_ACCEPT_EULA=YES
P=~/miniconda3/envs/isaaclab/bin/python; D=artifacts/m5_data; N=artifacts/m3_rgb/nominal_rgb_v14
ts() { date -u +%H:%M:%S; }

exec 9>artifacts/m3_rgb/.gpu.lock; flock 9
# determinism: observation noise now has its own seeded RNG; repeat the base twice per physics setting and keep the first
# setting whose two runs agree episode by episode (DET=0 default PhysX, DET=1 PhysX enhanced determinism)
agree() { python3 -c "import json,sys;a,b=(json.load(open(f'$1_r{k}/per_env.json')) for k in (1,2));n=sum(x['success']==y['success'] for x,y in zip(a,b));print('[m5] agreement',n,'/',len(a));sys.exit(n!=len(a))"; }
DET=1
for d in 0 1; do
  for k in 1 2; do
    o=artifacts/m2/repeat/seeded_det${d}_ranch_s1_r$k; [ -e $o/summary.json ] && continue; rl/m2/isaac_gap.sh
    PHYSX_DET=$d timeout -s KILL 2400 $P -m rl.m2.eval --case bottle_ranch__fh --nominal_root $N --retarget se2r --perturb random --seed 1 --num_envs 64 --output $o --headless > $o.log 2>&1
    echo "[m5] det$d r$k $(grep -a '"success_rate"' $o.log)"
  done
  if agree artifacts/m2/repeat/seeded_det${d}_ranch_s1; then DET=$d; break; fi
done
export PHYSX_DET=$DET; echo "[m5] PHYSX_DET=$PHYSX_DET $(ts)"
echo "[m5] wait download $(ts)"
until grep -q DL_DONE $D/dl.log; do sleep 60; done
echo "[m5] index $(ts)"
python3 scripts/index_local_clips_motion.py tools/hot3d_data $D/local_index_full.json
python3 - <<'EOF'
import json
TEST = {'11', '12', '15', '18', '29', '31'}
L = json.load(open('artifacts/m5_data/local_index_full.json')); cid = {int(k[5:]): v for k, v in L.items()}
runs = {}
for c, v in cid.items():
    for o, s in v['objects'].items():
        if o in TEST or s['path_len_m'] < 0.15 or s['max_disp_from_start_m'] < 0.10:
            continue
        runs[f'{o}:{c}'] = [x for x in (c - 1, c, c + 1) if x in cid and cid[x]['sequence_id'] == v['sequence_id']]
ks = sorted(runs)
for i in range(6):
    json.dump({k: runs[k] for k in ks[i::6]}, open(f'artifacts/m5_data/runs_full_{i}.json', 'w'))
print('[m5]', len(runs), 'candidate runs')
EOF
for i in 0 1 2 3 4 5; do python3 scripts/screen_pickplace_clips.py $D/runs_full_$i.json tools/hot3d_data $D/screen_full_$i.json > $D/screen_full_$i.log 2>&1 & done; wait
python3 - <<'EOF'
import json, glob
s = {}
for f in glob.glob('artifacts/m5_data/screen_full_*.json'):
    s.update(json.load(open(f)))
ok = {k: v for k, v in s.items() if v.get('ok')}
seen = {}
for k, v in sorted(ok.items()):
    seen.setdefault((k.split(':')[0], v['run'][0] * 150 + v['move_start']), k)
U = sorted(seen.values())
for i in range(6):
    json.dump({k: ok[k] for k in U[i::6]}, open(f'artifacts/m5_data/screen_unique_full_{i}.json', 'w'), indent=1)
print('[m5] screened ok', len(ok), 'unique demos', len(U), 'objects', len({k.split(':')[0] for k in U}))
EOF

echo "[m5] build nominals $(ts)"
for i in 0 1 2 3 4 5; do
  DEMO_OUT=artifacts/m2/demo_nominal PYTHONPATH=tools/hand_tracking_toolkit:. $P -m rl.m3.demo_nominal $D/screen_unique_full_$i.json 2 $i > $D/build_$i.log 2>&1 &
done; wait
echo "[m5] built $(ls artifacts/m2/demo_nominal/*/meta.json | wc -l) cases; fails $(cat $D/build_*.log | grep -c FAIL)"

# training root: up to 253 demo cases (round robin over demos) + the 3 ForeHOI dev RGB cases
T=artifacts/m2/train_cases_v12; rm -rf $T; mkdir -p $T
python3 - <<'EOF'
import os, collections
from pathlib import Path
R = Path('artifacts/m2/demo_nominal'); T = Path('artifacts/m2/train_cases_v12')
by = collections.defaultdict(list)
for d in sorted(R.iterdir()):
    if (d / 'meta.json').exists():
        by[d.name.split('__')[0]].append(d)
pick, i = [], 0
while len(pick) < 253 and any(by.values()):
    for k in sorted(by):
        if by[k] and len(pick) < 253:
            pick.append(by[k].pop(0))
for d in pick:
    os.symlink(d.resolve(), T / d.name)
for c in ('can_soup__fh', 'bottle_bbq__fh', 'carton_milk__fh'):
    if (Path('artifacts/m3_rgb/nominal_rgb_v14') / c).exists():
        os.symlink((Path('artifacts/m3_rgb/nominal_rgb_v14') / c).resolve(), T / c)
print('[m5] training cases', len(list(T.iterdir())), 'demos', len(by))
EOF

E=artifacts/m2/eval_m5; mkdir -p $E
ev() {  # out, then eval args
  local o=$1; shift; [ -e $o/summary.json ] && return; rl/m2/isaac_gap.sh
  timeout -s KILL 2400 $P -m rl.m2.eval --nominal_root $N --retarget se2r --perturb random --num_envs 64 --output $o --headless "$@" > $o.log 2>&1
  echo "[eval] $(basename $o) $(grep -a '"success_rate"' $o.log) $(grep -a -m1 Traceback $o.log)"
}
for c in bottle_ranch__fh:0,1,2,3 can_soup__fh:0,1 bottle_bbq__fh:0,1; do
  for s in $(echo ${c#*:} | tr ',' ' '); do ev $E/base_det${DET}_${c%%:*}_s$s --case ${c%%:*} --seed $s; done
done

RUN=m5_sac12_shape; RD=artifacts/m2/runs/$RUN; mkdir -p $RD
CASES=$(ls $T | tr '\n' ',' | sed 's/,$//')
rl/m2/isaac_gap.sh; echo "[sac12] start $(ts)"
$P -m rl.m2.train_sac --run_name $RUN --case $CASES --nominal_root $T --retarget se2r \
   --reward_terms wd_contact,action,fell,contact,lift_bonus --num_envs 256 --timesteps 12000 --gamma 0.99 --checkpoint_interval 1000 \
   --learning_starts 700 --min_std 0.08 --bc_alpha 2.5 --actor_lr 1e-4 --seed 0 --shape_obs --headless >> $RD.log 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 60; newest=$(stat -c %Y $RD.log $RD/events* $RD/checkpoints/* 2>/dev/null | sort -n | tail -1)
  [ $(( $(date +%s) - newest )) -gt 900 ] && { echo "[sac12] log silent -> kill"; kill -9 $pid; sleep 5; break; }
done
wait $pid 2>/dev/null; echo "[sac12] train exit $(ts) $(grep -a -m1 Traceback $RD.log)"
ck=$RD/agent_final.pt; [ -e $ck ] || ck=$(ls $RD/checkpoints/agent_*.pt 2>/dev/null | sort -V | tail -1)
[ -z "$ck" ] && { echo "[sac12] NO CHECKPOINT"; echo M5_DONE; exit 0; }
for c in bottle_ranch__fh:0,1,2,3 can_soup__fh:0,1 bottle_bbq__fh:0,1; do
  for s in $(echo ${c#*:} | tr ',' ' '); do ev $E/sac12_det${DET}_${c%%:*}_s$s --case ${c%%:*} --seed $s --sac_checkpoint $ck --shape_obs; done
done
echo M5_DONE
