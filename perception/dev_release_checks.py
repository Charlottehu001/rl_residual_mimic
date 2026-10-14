"""Record repeatable regression commands and the actual three Python environments."""
import json,subprocess,sys,time
from pathlib import Path
from perception.dev_success_round import ROOT
from perception.dev_identity_pipeline import dump,sha

TESTS=['tests/test_baseline_replay.py','tests/test_dev_stable_plan.py','tests/test_dev_identity.py','tests/test_multiobject_frozen.py','tests/test_category_free_candidates.py','tests/test_interaction_motion.py']

def main():
    commands=[[sys.executable,'-m','pytest',*TESTS,'-q']]+[[sys.executable,'-m','perception.replay_rgb_baseline','--suite',s,'--validate-only'] for s in ['nominal','placement','load-friction']]
    outcomes=[]
    for cmd in commands:
        start=time.time();r=subprocess.run(cmd,capture_output=True,text=True);outcomes.append(dict(command=cmd,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,started_unix=start,duration_s=time.time()-start))
    code="""import importlib.metadata as m,json,sys
result={'python':sys.version,'executable':sys.executable,'packages':{}}
for name in ['torch','torchvision','transformers','trimesh','numpy','scipy','isaacsim','isaaclab','diffusers','xformers','flash_attn','av','python-fcl']:
 try:result['packages'][name]=m.version(name)
 except m.PackageNotFoundError:result['packages'][name]=None
print(json.dumps(result))
"""
    environments={}
    for name,python in [('hand','tools/hand_mesh_env/bin/python'),('mesh','tools/object_mesh_env/bin/python'),('isaac','/home/jiajia/miniconda3/envs/isaaclab/bin/python')]:
        r=subprocess.run([python,'-c',code],capture_output=True,text=True,check=True);environments[name]=json.loads(r.stdout)
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],capture_output=True,text=True,check=True)
    report=dict(checks=outcomes,all_passed=all(r['returncode']==0 for r in outcomes),test_file_sha256={p:sha(p) for p in TESTS},environments=environments,gpu=gpu.stdout.strip(),project_local_fcl='tools/robot_collision_deps, not installed in shared Isaac environment',implementation_sha256=sha(__file__))
    dump(ROOT/'release_checks.json',report)
    assert report['all_passed'];print('RELEASE_CHECKS',outcomes[0]['stdout'].strip(),flush=True)

if __name__=='__main__':main()
