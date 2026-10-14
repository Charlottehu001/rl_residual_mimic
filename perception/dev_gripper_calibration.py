"""Known robot free-space closure calibration, no target-object reward/selection."""
import json,os,subprocess
from pathlib import Path
from perception.dev_success_round import ROOT
from perception.dev_identity_pipeline import sha,dump

def main():
    out=ROOT/'robot_calibration_v1';out.mkdir(exist_ok=False);case=ROOT/'curve_plan_v1/D01/case.json';rows=[]
    dump(out/'protocol.json',dict(levels_Nm=[1,3,6,12],criterion='reference gap <15mm after3s close +1s hold, zero finger-object contact; no object pose used',selection='first passing free-space torque cap; task cap double this value to leave frictional-load margin',implementation_sha256=sha(__file__),object_case_used_only_to_instantiate_existing_scene=True,not_object_grasp_trials=True))
    for level in [1,3,6,12]:
        dest=out/f'effort_{level}';cmd=['/home/jiajia/miniconda3/envs/isaaclab/bin/python','-m','perception.isaac_demo_grasp','--case',str(case),'--output',str(dest),'--headless','--enable_cameras','--auto-continue','--contact-audit','--air-close-test','--drive-stiffness','17','--drive-damping','1','--drive-effort-limit',str(level),'--solver-iterations','64','--physics-dt','.0025']
        with open(out/f'effort_{level}.log','w') as log:r=subprocess.run(cmd,env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES'),stdout=log,stderr=subprocess.STDOUT,timeout=300)
        if not (dest/'calibration.json').exists():raise RuntimeError('Preserved incomplete calibration '+str(dest))
        result=json.loads((dest/'calibration.json').read_text());rows.append(result);print('ROBOT_CALIBRATION',result,flush=True)
        if result['free_closure_pass']:
            dump(out/'report.json',dict(results=rows,selected_free_space_effort_Nm=level,selected_task_effort_Nm=2*level,parameter_selection_from_robot_only=True,not_physical_hardware_calibration=True));return
    dump(out/'report.json',dict(results=rows,selected_task_effort_Nm=None,reason='No free-space closure at bounded levels'))

if __name__=='__main__':main()
