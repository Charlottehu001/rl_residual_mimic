"""Run only eligible whole-object engineering cases; retain every excluded case."""
import json,os,subprocess
from pathlib import Path
from perception.dev_whole_resume import ROOT
from perception.dev_identity_pipeline import dump,sha

def main():
    summary=json.loads((ROOT/'case_summary.json').read_text());out=ROOT/'physics';out.mkdir(exist_ok=True);rows=[]
    for r in summary['results']:
        path=ROOT/'cases'/r['id']/'case.json'
        if not path.exists() or not r.get('engineering_case_ready'):
            rows.append(dict(id=r['id'],executed=False,reasons=r.get('reasons',[r.get('error','case_not_ready')])));continue
        case=json.loads(path.read_text())
        if case.get('whole_object_proposal') is not True:raise ValueError('Only whole-object proposals allowed')
        target=out/r['id'];log=out/(r['id']+'.log')
        if target.exists():
            report=target/'report.json';rows.append(dict(id=r['id'],executed=True,complete=report.exists(),existing_trial=True));continue
        cmd=['/home/jiajia/miniconda3/envs/isaaclab/bin/python','-m','perception.isaac_demo_grasp','--case',str(path),'--output',str(target),'--headless','--enable_cameras','--auto-continue','--withdraw-after-place','--drive-stiffness','80','--drive-damping','1']
        env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES')
        try:
            with open(log,'w') as f:result=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=480)
            row=dict(id=r['id'],executed=True,exit_code=result.returncode,case_sha256=sha(path),complete=(target/'report.json').exists())
        except subprocess.TimeoutExpired:row=dict(id=r['id'],executed=True,complete=False,timeout=True)
        rows.append(row);print('PHYSICS',row,flush=True)
    dump(out/'batch.json',dict(cases=rows,execution_code_sha256=sha('perception/isaac_demo_grasp.py'),strict_task_successes=0,notes='Engineering execution is not rigid-identity, human-contact, true6D or strict-unseen certification.'))
    print('EXECUTION_BATCH_DONE',sum(r['executed'] for r in rows),flush=True)

if __name__=='__main__':main()
