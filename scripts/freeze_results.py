"""Freeze the current result set: SHA256 of every eval output, checkpoint and RGB nominal the reported numbers come from,
plus the headline paired results recomputed from those files. Writes docs/freeze/<NAME>.json (committed; artifacts/ is gitignored).
usage: python scripts/freeze_results.py NAME"""
import glob, hashlib, json, subprocess, sys
from math import comb
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def succ(p):
    return [e['success'] for e in json.load(open(p))]


def paired(run, base):
    w = sum(x and not y for x, y in zip(run, base)); l = sum(y and not x for x, y in zip(run, base)); n = w + l
    p = min(1, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    return dict(success=sum(run), n=len(run), base_success=sum(base), wins=w, losses=l, mcnemar_exact_p=p)


GLOBS = ['artifacts/m2/eval_m4/*/per_env.json', 'artifacts/m2/eval_m4/*/summary.json', 'artifacts/m2/eval_v14/*/per_env.json',
         'artifacts/m2/eval_v14/*/summary.json', 'artifacts/m3_rgb/runs_rgb_v14/*/per_env.json', 'artifacts/m3_rgb/runs_rgb_v14/*/summary.json',
         'artifacts/m2/runs/*/agent_final.pt', 'artifacts/m3_rgb/nominal_rgb_v14/*/*', 'artifacts/m2/train_cases_v10/*/meta.json']
files = sorted({p for g in GLOBS for p in glob.glob(g) if Path(p).is_file()})
B = 'artifacts/m3_rgb/runs_rgb_v14/{o}__fh_B1se2r_random_s{s}/per_env.json'
head = {}
for tag in ['sac8', 'sac8b', 'sac10', 'sac11_bc10', 'sac11_bc0']:
    r = sum((succ(f'artifacts/m2/eval_m4/{tag}_bottle_ranch__fh_random_s{s}/per_env.json') for s in range(4)), [])
    head[f'ranch_heldout/{tag}_vs_B1se2r'] = paired(r, sum((succ(B.format(o='bottle_ranch', s=s)) for s in range(4)), []))
out = dict(name=sys.argv[1], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
           note='Freeze before the SuperMimic literature check. Numbers below are recomputed from the hashed files; '
                'B1-se2r and all residual-on-ranch results are post-hoc w.r.t. the frozen M4 protocol (reported separately). '
                'geom_obs runs use a simulated robot-side size sensor (true hull extents x 5% noise), not RGB-only.',
           headline_paired=head, files={p: sha(p) for p in files})
Path(f'docs/freeze/{sys.argv[1]}.json').write_text(json.dumps(out, indent=1))
print(len(files), 'files hashed'); print(json.dumps(head, indent=1))
