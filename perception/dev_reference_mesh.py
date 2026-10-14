"""Reference-before-interaction view rule, using the same tracked identities.

Prefer the earliest clear fixed sample, rather than a large close-up during handling.
This development rule avoids interpreting a close-up of one end as the whole object.
"""
import argparse,json
from perception.dev_success_round import ROOT,CLIPS
from perception.dev_identity_pipeline import sha,dump
from perception.dev_round1_depth import FRAMES
OUT=ROOT/'reference_mesh_v1'

def prepare():
    from perception import dev_visibility_mesh as v
    old=v.choose_view
    def choose(masks,locator):
        _,rows=old(masks,locator);sampled=[r for r in rows if r['frame'] in FRAMES]
        clear=[r for r in sampled if r['clear']]
        if not clear:raise ValueError('no_clear_fixed_reference_sample')
        return min(clear,key=lambda r:r['frame']),rows
    v.OUT=OUT;v.choose_view=choose;v.prepare()
    p=OUT/'protocol.json';d=json.loads(p.read_text());d.update(selection='earliest clear fixed sample in 0/5/.../145/149; same identities, no category or geometry prompt',adapter_sha256=sha(__file__),development_change_after_viewing_previous_input_arms=True);dump(p,d)
    p=OUT/'selection.json';d=json.loads(p.read_text());d['rule']='earliest clear fixed reference';d['adapter_sha256']=sha(__file__);dump(p,d)

def mesh():
    from perception import dev_visibility_mesh as v
    v.OUT=OUT;v.mesh()

def plan():
    from perception import dev_stable_plan as p
    p.ROUND=OUT;p.OUT=ROOT/'stable_plan_v4';p.SOFT_DIRECTION=True;p.REFERENCE_SCALE=True;p.OCCLUSION_AWARE=True;p.main()
    protocol=json.loads((p.OUT/'protocol.json').read_text());protocol.update(soft_hand_direction=True,geometry_scale='same-frame clear mesh-source RGB depth and silhouette; not the held/occluded anchor',occlusion_aware_anchor_fit=True,adapter_sha256=sha(__file__),robot_only_closure_center_compensation=True)
    dump(p.OUT/'protocol.json',protocol)
    for path in p.OUT.glob('*/case.json'):
        c=json.loads(path.read_text());c['simulation']['maintain_pad_center_during_closure']=True
        c['adaptation']['scale']='MoGe2 and fixed mesh projection in clear reference image; hand-anchor scale not used'
        c['adaptation']['grasp']='Feasible antipodal hull section; soft HaWoR direction ranking over fixed 15-degree azimuth grid'
        c['sources'].append(dict(path=str(p.OUT/'protocol.json'),sha256=sha(p.OUT/'protocol.json')));dump(path,c)
        rp=path.parent/'report.json';r=json.loads(rp.read_text());r['case_sha256']=sha(path);dump(rp,r)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','mesh','plan']);a=p.parse_args();globals()[a.stage]()
