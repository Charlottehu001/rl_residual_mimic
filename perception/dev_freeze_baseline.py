"""Post-development release freeze. This does not retroactively create a blind test."""
import json,time
from pathlib import Path
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL
from perception.dev_identity_pipeline import dump,sha
from perception.dev_result_matrix import collect
from perception.replay_rgb_baseline import validate

def main():
    out=ROOT/'BASELINE-ENGINEERING-v1.lock.json'
    if out.exists():raise ValueError('A released baseline must not be overwritten')
    rows=collect()
    if any(r['status']=='pending' for r in rows):raise ValueError('Wait for all predeclared probes')
    assert all(r['status']=='pass' for r in rows[:3]),'The three nominal full-episode trials must pass'
    checks=json.loads((ROOT/'release_checks.json').read_text());assert checks['all_passed']
    verification=json.loads((ROOT/'verification.json').read_text());assert not verification['missing_page_links']
    files=set(Path('perception').glob('dev_*.py'))
    files.update(Path(p) for p in ['perception/isaac_demo_grasp.py','perception/replay_rgb_baseline.py','perception/instantmesh_run.py','perception/dev_round1_mesh_resume.py','perception/hawor_benchmark.py','franka_robotiq_env/isaac_ros2_control.py'])
    files.update(Path(p) for p in checks['test_file_sha256'])
    for suite in ['nominal','placement','load-friction']:
        plan,cases=validate(suite);files.update([plan/'summary.json',plan/'protocol.json'])
        for item in cases:
            p=plan/item['id']/'case.json';case=json.loads(p.read_text());files.add(p);files.add(Path(case['geometry']['path']));files.update(Path(s['path']) for s in case['sources'])
    for row in rows:
        p=Path(row['trial'])
        for name in ['report.json','contact_audit.json','protocol.json','entry_source.py','failure.json']:
            if (p/name).exists():files.add(p/name)
    for root in [ROOT,FULL]:files.update((root/'source').glob('*/input/rgb_manifest.json'))
    for name in ['baseline_successes.mp4','baseline_three_parallel.mp4','baseline_isaac_assets.zip','baseline_result_matrix.json','release_checks.json','verification.json','usd_asset_readback.json']:
        files.add(ROOT/name)
    missing=[str(p) for p in files if not p.exists()]
    if missing:raise FileNotFoundError(missing)
    result=dict(name='BASELINE-ENGINEERING-v1',created_unix=time.time(),freeze_timing='after development results, not pre-registered or blind evaluation',nominal_identities=['D01','D03','D04'],development_identity_screened_but_rejected='D02; incompatible top-down grasp geometry, no artificial rescaling',nominal_successes=3,predeclared_probe_results=rows,strict_unseen_zero_shot_certified=False,network_updates=0,rl_updates=0,heldout_test_used_for_tuning=False,object_CAD_used=False,object_GT_used=False,simulator_object_state_used_for_control=False,assumptions=['RGB-reviewed development windows and generic task text prompt','Generated hidden surfaces and learned scale unverified','Virtual stable initial object layout, not recovered human pose','Top-down grasp with soft human-direction prior, not human contact truth','Planarized RGB visible-surface motion and bounded workspace mapping','Assumed physical properties; public-pretraining overlap unknown'],next_baseline_extension='Keep this reference fixed; remove virtual-layout and 6D ambiguity on development data, then object-level isolated evaluation. Human-derived RL reward only on training/development objects, never test adaptation.',files={str(p):sha(p) for p in sorted(files)})
    dump(out,result);print('BASELINE_FROZEN',len(files),'files',sum(r['status']=='pass' for r in rows),'of',len(rows),'fixed engineering conditions',flush=True)

if __name__=='__main__':main()
