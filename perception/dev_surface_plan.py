"""Concavity-preserving mesh contacts and automatic convex decomposition.

A single enclosing convex hull fills handles/waists. Use original predicted surface
for geometric contacts and PhysX decomposition for dynamic collision, no CAD edits.
"""
import json
from perception.dev_success_round import ROOT
from perception.dev_identity_pipeline import sha,dump

def main():
    from perception import dev_stable_plan as p
    p.ROUND=ROOT/'reference_mesh_v1';p.OUT=ROOT/'stable_plan_v5';p.SOFT_DIRECTION=True;p.REFERENCE_SCALE=True;p.OCCLUSION_AWARE=True;p.VISIBLE_ANCHOR=True;p.SURFACE_CONTACTS=True;p.main()
    protocol=json.loads((p.OUT/'protocol.json').read_text());protocol.update(soft_hand_direction=True,reference_scale=True,anchor_min_unoccluded_fraction=.30,collision='PhysX convexDecomposition of original generated mesh',contact_surface='original model mesh, not enclosing hull',adapter_sha256=sha(__file__),robot_only_closure_center_compensation=True);dump(p.OUT/'protocol.json',protocol)
    for path in p.OUT.glob('*/case.json'):
        c=json.loads(path.read_text());c['simulation'].update(maintain_pad_center_during_closure=True,collision_approximation='convexDecomposition',collision='automatic convex decomposition of unchanged generated mesh')
        c['adaptation']['grasp']='Opposed original mesh surface contacts, soft HaWoR direction; no filled-in handle or waist'
        c['sources'].append(dict(path=str(p.OUT/'protocol.json'),sha256=sha(p.OUT/'protocol.json')));dump(path,c)
        rp=path.parent/'report.json';r=json.loads(rp.read_text());r['case_sha256']=sha(path);dump(rp,r)

if __name__=='__main__':main()
