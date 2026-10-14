"""Complete every eligible development physical trial, preserving every result."""
import argparse,json,os,subprocess,time
from pathlib import Path
from perception.dev_success_round import ROOT,CLIPS
from perception.dev_identity_pipeline import sha,dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,default=ROOT/'stable_plan_v1');p.add_argument('--output',type=Path,default=ROOT/'physics_v1');p.add_argument('--contact-audit',action='store_true');p.add_argument('--gentle-contact',action='store_true');p.add_argument('--drive-effort-limit',type=float);p.add_argument('--robot-adjacent-filter',action='store_true');p.add_argument('--robot-tracking-gate',action='store_true');a=p.parse_args()
    a.output.mkdir(exist_ok=False);rows=[]
    dump(a.output/'protocol.json',dict(created_unix=time.time(),planner=str(a.plan),planner_summary_sha256=sha(a.plan/'summary.json'),controller_sha256=sha('perception/isaac_demo_grasp.py'),control_object_pose_feedback=False,object_forced_follow=False,attachment=False,all_eligible_cases=True,gt_used=False,drive_stiffness=17 if a.gentle_contact else 80,drive_damping=1,requested_effort_limit=a.drive_effort_limit if a.drive_effort_limit is not None else (1 if a.gentle_contact else None),solver_iterations=64 if a.gentle_contact else None,physics_dt=.0025 if a.gentle_contact else .005,robot_adjacent_filter=a.robot_adjacent_filter,robot_tracking_gate=a.robot_tracking_gate))
    summary=json.loads((a.plan/'summary.json').read_text())
    def save():
        dump(a.output/'batch.json',dict(cases=rows,legacy_check_passes=sum(r.get('single_trial_pass',False) for r in rows),engineering_successes=sum(r.get('contact_qualified_success',False) for r in rows),strict_goal_successes=0,engineering_success_requires_contact_audit=True))
    for r in summary['results']:
        clip=r['clip'];path=a.plan/clip/'case.json'
        if not r.get('ready') or not path.exists():rows.append(dict(clip=clip,executed=False,reason=r.get('error','not_ready')));continue
        target=a.output/clip;cmd=['/home/jiajia/miniconda3/envs/isaaclab/bin/python','-m','perception.isaac_demo_grasp','--case',str(path),'--output',str(target),'--headless','--enable_cameras','--auto-continue','--withdraw-after-place','--drive-stiffness','80','--drive-damping','1']
        if a.contact_audit:cmd.append('--contact-audit')
        if a.gentle_contact:
            cmd[cmd.index('--drive-stiffness')+1]='17';cmd[cmd.index('--drive-damping')+1]='1'
            cmd+=['--drive-effort-limit','1','--solver-iterations','64','--physics-dt','.0025']
        if a.drive_effort_limit is not None:
            if '--drive-effort-limit' in cmd:cmd[cmd.index('--drive-effort-limit')+1]=str(a.drive_effort_limit)
            else:cmd+=['--drive-effort-limit',str(a.drive_effort_limit)]
        if a.robot_adjacent_filter:cmd.append('--robot-adjacent-filter')
        if a.robot_tracking_gate:cmd.append('--robot-tracking-gate')
        row=dict(clip=clip,case_sha256=sha(path),executed=True,command=cmd)
        try:
            with open(a.output/(clip+'.log'),'w') as log:
                result=subprocess.run(cmd,env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES'),stdout=log,stderr=subprocess.STDOUT,timeout=720)
            row['exit_code']=result.returncode
        except subprocess.TimeoutExpired:row['timeout']=True
        report=target/'report.json';row['complete']=report.exists()
        if report.exists():
            data=json.loads(report.read_text());row.update(single_trial_pass=data['single_trial_pass'],checks=data['checks'],report_sha256=sha(report))
            if a.contact_audit:
                from perception.dev_contact_audit import run
                audit=run(target);row['contact_qualified_success']=audit['physical_contact_qualified_success']
        rows.append(row);save();print('TRIAL',clip,row,flush=True)
    save();print('ALL_TRIALS_COMPLETE',flush=True)

if __name__=='__main__':main()
