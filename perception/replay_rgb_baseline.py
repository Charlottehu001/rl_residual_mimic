"""One-command replay of frozen RGB-predicted engineering cases, not new perception.

Example: tools/hand_mesh_env/bin/python -m perception.replay_rgb_baseline
  --suite nominal --output artifacts/rgb_only/my_baseline_replay
"""
import argparse,json,subprocess,sys
from pathlib import Path
from perception.dev_full_episodes import ROOT
from perception.dev_identity_pipeline import sha
from perception.rgb_grasp_case import validate_case,checked_rgb_path

SUITES={'nominal':'curve_plan_v2','placement':'perturb_plan_v2','load-friction':'load_friction_plan_v1'}

def validate(suite):
    if suite not in SUITES:raise ValueError('Unknown frozen suite')
    plan=ROOT/SUITES[suite];lock_path=ROOT/'load_friction_plan_v1/execution_lock.json' if suite=='load-friction' else ROOT/'perturbation_execution_lock.json';lock=json.loads(lock_path.read_text())
    for name,digest in lock['files'].items():
        if sha(name)!=digest:raise ValueError('Frozen source changed: '+name)
    cases=[]
    for row in json.loads((plan/'summary.json').read_text())['results']:
        if not row['ready']:continue
        p=plan/row['clip']/'case.json';case=validate_case(p)
        if case.get('gt_inputs_used') is not False or case.get('network_finetuned') is not False or case.get('residual_enabled') is not False:raise ValueError('Not the frozen no-training RGB baseline')
        checked_rgb_path(case['geometry']['path'],case['geometry']['sha256'])
        for source in case['sources']:checked_rgb_path(source['path'],source['sha256'])
        cases.append(dict(id=row['clip'],case_sha256=sha(p)))
    expected={'nominal':3,'placement':6,'load-friction':3}[suite]
    if len(cases)!=expected or len({r['id'] for r in cases})!=expected:raise ValueError('Frozen suite is incomplete or has duplicate identities')
    return plan,cases

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',choices=SUITES,default='nominal');p.add_argument('--output',type=Path);p.add_argument('--validate-only',action='store_true');a=p.parse_args();plan,cases=validate(a.suite)
    print(json.dumps(dict(suite=a.suite,cases=cases,perception_reused=True,new_model_inference=False,strict_zero_shot_certified=False),indent=2),flush=True)
    if a.validate_only:return
    if a.output is None:raise ValueError('--output is required for replay')
    allowed=Path('artifacts/rgb_only').resolve()
    if a.output.exists() or a.output.resolve()==allowed or not a.output.resolve().is_relative_to(allowed):raise ValueError('Use a new output directory under artifacts/rgb_only')
    cmd=[sys.executable,'-m','perception.dev_success_execute','--plan',str(plan),'--output',str(a.output),'--contact-audit','--gentle-contact','--drive-effort-limit','6','--robot-adjacent-filter','--robot-tracking-gate']
    subprocess.run(cmd,check=True)

if __name__=='__main__':main()
