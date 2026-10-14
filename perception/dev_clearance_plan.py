"""Robot-feasible central surface grasps, with predicted hand orientation as a prior."""
import json
from perception.dev_success_round import ROOT
from perception.dev_identity_pipeline import sha,dump

def main():
    from perception import dev_stable_plan as p
    p.ROUND=ROOT/'reference_mesh_v1';p.OUT=ROOT/'stable_plan_v6';p.SOFT_DIRECTION=True;p.REFERENCE_SCALE=True;p.OCCLUSION_AWARE=True;p.VISIBLE_ANCHOR=True;p.SURFACE_CONTACTS=True;p.ROBOT_CLEARANCE=True;p.main()
    protocol=json.loads((p.OUT/'protocol.json').read_text());protocol.update(soft_hand_direction=True,reference_scale=True,anchor_min_unoccluded_fraction=.30,collision='PhysX convexDecomposition of original generated mesh',contact_surface='original model mesh',robot_sweep='18 vertical rays in fixed open-pad footprints; conservative approximate screen, not full robot collision proof',rank='central grasp mass balance + hand orientation prior + opposed normals',adapter_sha256=sha(__file__),robot_only_closure_center_compensation=True);dump(p.OUT/'protocol.json',protocol)
    for path in p.OUT.glob('*/case.json'):
        c=json.loads(path.read_text());c['simulation'].update(maintain_pad_center_during_closure=True,collision_approximation='convexDecomposition',collision='automatic convex decomposition of unchanged generated mesh')
        c['adaptation']['grasp']='Central opposed original mesh contacts, sampled open-finger descent clearance; soft HaWoR orientation prior'
        c['sources'].append(dict(path=str(p.OUT/'protocol.json'),sha256=sha(p.OUT/'protocol.json')));dump(path,c)
        rp=path.parent/'report.json';r=json.loads(rp.read_text());r['case_sha256']=sha(path);dump(rp,r)

if __name__=='__main__':main()
