"""Feasible robot grasp first, hand-direction agreement as a soft ranking cost.

Development adaptation motivated by robot embodiment, not a test-set parameter search.
Use the same visibility-selected model meshes; do not resample networks.
"""
import json
from perception.dev_success_round import ROOT
from perception.dev_identity_pipeline import sha,dump

def main():
    from perception import dev_stable_plan as p
    p.ROUND=ROOT/'visibility_mesh_v1';p.OUT=ROOT/'stable_plan_v3';p.SOFT_DIRECTION=True;p.main()
    protocol=json.loads((p.OUT/'protocol.json').read_text());protocol.update(soft_hand_direction=True,angle_candidates_deg=[0,-15,15,-30,30,-45,45,-60,60,-75,75,90],adapter_sha256=sha(__file__),robot_only_closure_center_compensation=True)
    dump(p.OUT/'protocol.json',protocol)
    for path in p.OUT.glob('*/case.json'):
        c=json.loads(path.read_text());c['simulation']['maintain_pad_center_during_closure']=True
        c['adaptation']['grasp']='Feasible antipodal hull section; soft HaWoR direction ranking over fixed 15-degree azimuth grid, not hard five-finger mimicry'
        c['sources'].append(dict(path=str(p.OUT/'protocol.json'),sha256=sha(p.OUT/'protocol.json')));dump(path,c)
        rp=path.parent/'report.json';r=json.loads(rp.read_text());r['case_sha256']=sha(path);dump(rp,r)

if __name__=='__main__':main()
