"""U-pipeline: take the candidate with the highest proxy-verification success (ties -> earlier = higher selection score)
and write the regrasped nominal for execution on the real object (the case's own object.usda).

usage (isaaclab env): python -m perception.u_proxy_pick CASE_DIR GRASP_JSON PROXY_ROOT PROXY_EVAL_ROOT OUT_ROOT
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'tools/hand_tracking_toolkit')
from rl.m3.regrasp_nominal import regrasp  # noqa: E402


def main(case, gj, proxy_root, eval_root, out_root):
    case = Path(case)
    best = None
    for d in sorted(Path(proxy_root).glob(f'{case.name}__k*')):
        s = Path(eval_root) / d.name / 'summary.json'
        if not s.exists():
            continue
        rate = json.loads(s.read_text())['success_rate']
        cand = json.loads((d / 'meta.json').read_text())['proxy']['candidate']
        print(d.name, 'proxy success', rate, 'cand', cand['i'])
        if best is None or rate > best[0]:
            best = (rate, cand, d.name)
    if best is None:
        raise SystemExit('no proxy results')
    T = np.array(json.loads(Path(gj).read_text())['T_world_tcp'])
    out = Path(out_root) / case.name
    regrasp(case, out, T[best[1]['i']], source=f'proxy-verified ({best[2]}, proxy success {best[0]}), {gj}')
    m = json.loads((out / 'meta.json').read_text()); m['regrasp']['proxy_pick'] = dict(case=best[2], proxy_success=best[0], candidate=best[1])
    (out / 'meta.json').write_text(json.dumps(m, indent=2))
    print('picked', best[2], best[0])


if __name__ == '__main__':
    main(*sys.argv[1:])
