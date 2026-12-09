"""Stage 3 table: per object and step, success and carry tracking of the re-targeted nominal vs each residual seed (4 x 64 episodes)."""
import json, sys, glob
import numpy as np
E = 'artifacts/req_stage3'
for name in sys.argv[1:]:
    for case in ('bottle_bbq', 'carton_milk'):
        for arm in ('nominal', 'res0', 'res1', 'res2'):
            ds = sorted(glob.glob(f'{E}/{case}_{name}_{arm}_s*/summary.json'))
            if not ds: continue
            S = [json.load(open(d)) for d in ds]
            n = sum(s['num_envs'] for s in S); ok = sum(round(s['success_rate'] * s['num_envs']) for s in S)
            pos = np.mean([s['track']['track_pos_carry_mean_m'] for s in S]) * 1000
            rot = np.degrees(np.mean([s['track']['track_rot_carry_mean_rad'] for s in S]))
            ck = {k: round(float(np.mean([s['check_rates'][k] for s in S])), 2) for k in S[0]['check_rates']}
            low = {k: v for k, v in ck.items() if v < 0.97}
            print(f'{name:14s} {case:12s} {arm:8s} {ok:3d}/{n} = {100*ok/n:5.1f} %  per-seed {[round(100*s["success_rate"]) for s in S]}  carry pos {pos:4.1f} mm rot {rot:4.1f} deg  checks<97%: {low}')
