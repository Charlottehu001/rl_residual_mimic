"""One predeclared stronger physical-property probe per nominal development case."""
import copy,json
from pathlib import Path
from perception.dev_full_episodes import ROOT
from perception.dev_identity_pipeline import sha,dump

def main():
    source=ROOT/'curve_plan_v2';out=ROOT/'load_friction_plan_v1';out.mkdir(exist_ok=False);rows=[]
    condition=dict(name='load_friction',mass_factor=2.,friction_factor=.5,offset_xy_m=[0.,0.])
    dump(out/'protocol.json',dict(condition=condition,selected_before_any_load_friction_probe=True,selection='all three geometry-eligible full-episode cases; one common condition',control_parameters_unchanged=True,not_physical_object_property_estimation=True,not_statistical_robustness_rate=True,implementation_sha256=sha(__file__)))
    for row in json.loads((source/'summary.json').read_text())['results']:
        if not row['ready']:continue
        clip=row['clip'];path=source/clip/'case.json';original=json.loads(path.read_text());case=copy.deepcopy(original);case['simulation']['mass_kg']*=2
        for k in ['static_friction','dynamic_friction']:case['simulation'][k]*=.5
        assert case['grasp']==original['grasp'] and case['motion']==original['motion']
        assert case['simulation']['planned_rest_center_world_m']==original['simulation']['planned_rest_center_world_m']
        case['robustness_probe']=dict(**condition,not_seen_by_control=True,development_only=True);case['sources'].append(dict(path=str(path),sha256=sha(path)));case['sources'].append(dict(path=str(out/'protocol.json'),sha256=sha(out/'protocol.json')));name=clip+'_load_friction';dest=out/name;dest.mkdir();dump(dest/'case.json',case);rows.append(dict(clip=name,source_identity=clip,ready=True,case_sha256=sha(dest/'case.json')))
    dump(out/'summary.json',dict(results=rows,ready=len(rows),strict_goal_successes=0))
    paths=list(out.glob('*/*.json'))+[out/'protocol.json',out/'summary.json',Path('perception/isaac_demo_grasp.py'),Path('perception/dev_success_execute.py'),Path('perception/dev_contact_audit.py')]
    dump(out/'execution_lock.json',dict(files={str(p):sha(p) for p in paths},created_before_trials=True))

if __name__=='__main__':main()
