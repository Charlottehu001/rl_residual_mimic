"""Predeclared small environment perturbations, invisible to planned robot targets.

Development robustness probes, not unseen-object tests or a statistical success rate.
"""
import argparse,copy,json
from pathlib import Path
from perception.dev_identity_pipeline import sha,dump

CONDITIONS=[dict(name='plus',offset_xy_m=[.003,-.003],mass_factor=1.2),dict(name='minus',offset_xy_m=[-.003,.003],mass_factor=.8)]

def perturb(case,condition):
    c=copy.deepcopy(case);initial=c['simulation']['initial_object_center_world_m']
    for i in range(2):initial[i]+=condition['offset_xy_m'][i]
    c['simulation']['mass_kg']*=condition['mass_factor']
    c['robustness_probe']=dict(**condition,not_seen_by_control=True,development_only=True)
    assert c['grasp']==case['grasp'] and c['motion']==case['motion']
    assert c['simulation']['planned_rest_center_world_m']==case['simulation']['planned_rest_center_world_m']
    return c

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
    dump(a.output/'protocol.json',dict(conditions=CONDITIONS,source_plan=str(a.plan),source_summary_sha256=sha(a.plan/'summary.json'),all_geometry_eligible_cases_included=True,selection_not_based_on_nominal_physics_result=True,gt_used=False,policy_parameters_unchanged=True,implementation_sha256=sha(__file__),scope='Two deterministic small placement/mass perturbations per development identity, not unseen/real-world robustness rate'))
    rows=[]
    for r in json.loads((a.plan/'summary.json').read_text())['results']:
        if not r['ready']:rows.append(r);continue
        source=a.plan/r['clip']/'case.json';case=json.loads(source.read_text())
        for condition in CONDITIONS:
            name=r['clip']+'_'+condition['name'];out=a.output/name;out.mkdir();c=perturb(case,condition);c['sources'].append(dict(path=str(source),sha256=sha(source)));dump(out/'case.json',c);rows.append(dict(clip=name,source_identity=case['case'],ready=True,condition=condition,case_sha256=sha(out/'case.json')))
    dump(a.output/'summary.json',dict(results=rows,ready=sum(r['ready'] for r in rows),strict_goal_successes=0))

if __name__=='__main__':main()
