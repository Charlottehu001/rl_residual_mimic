"""Complete-episode RGB geometry/motion adapter; isolated development outputs."""
import argparse,json,os,sys,shutil
from pathlib import Path
from perception.dev_full_episodes import ROOT,DEV,CLIPS
from perception.dev_identity_pipeline import sha,dump
ROUND=ROOT/'reconstruction'

def depth():
    from perception import dev_round1_depth as d
    depth_root=ROOT/'depth_motion';depth_root.mkdir(exist_ok=True);(depth_root/'depth').mkdir(exist_ok=True);(depth_root/'motion').mkdir(exist_ok=True)
    rows=[]
    for clip in CLIPS:
        n=len(json.loads((DEV/clip/'input/rgb_manifest.json').read_text())['frames']);d.ROOT=depth_root/('depth_job_'+clip);d.ROOT.mkdir(exist_ok=True);d.DEV=DEV;d.CLIPS=[clip];d.FRAMES=list(range(0,n,5))+[n-1];d.infer();d.motion()
        shutil.copytree(d.ROOT/'depth'/clip,depth_root/'depth'/clip,copy_function=os.link);os.link(d.ROOT/'motion'/(clip+'.json'),depth_root/'motion'/(clip+'.json'));rows.append(dict(clip=clip,frames=d.FRAMES,source_protocol=str(d.ROOT/'depth/protocol.json')))
    dump(depth_root/'depth/protocol.json',dict(jobs=rows,gt_used=False,implementation_sha256=sha(__file__)));dump(depth_root/'depth/report.json',dict(completed_maps=sum(len(r['frames']) for r in rows),jobs=rows,new_predictions_include_repeated_prefix=True))

def prepare():
    from perception import dev_round1 as r,dev_visibility_mesh as v
    r.ROOT=ROUND;r.DEV=DEV;r.CLIPS=CLIPS;r.prepare()
    for name in ['depth','motion']:shutil.copytree(ROOT/'depth_motion'/name,ROUND/name,copy_function=os.link)
    v.OUT=ROOT/'reference_mesh_v1';v.ROUND=ROUND;v.DEV=DEV;v.CLIPS=CLIPS;old=v.choose_view
    def choose(masks,loc):
        _,rows=old(masks,loc);frames=set(range(0,len(masks),5))|{len(masks)-1};clear=[r for r in rows if r['clear'] and r['frame'] in frames]
        if not clear:raise ValueError('no_clear_reference')
        return min(clear,key=lambda r:r['frame']),rows
    v.choose_view=choose;v.prepare()

def mesh():
    from perception import dev_visibility_mesh as v
    v.OUT=ROOT/'reference_mesh_v1';v.DEV=DEV;v.CLIPS=CLIPS;v.Path=Path;v.mesh()

def plan():
    from perception import dev_stable_plan as p,dev_action_evidence as a
    p.ROOT=ROOT;p.DEV=DEV;p.ROUND=ROOT/'reference_mesh_v1';p.OUT=ROOT/'stable_plan_v2';p.CLIPS=CLIPS
    p.SOFT_DIRECTION=p.REFERENCE_SCALE=p.OCCLUSION_AWARE=p.VISIBLE_ANCHOR=p.SURFACE_CONTACTS=p.ROBOT_CLEARANCE=True
    p.PERIPHERAL_GRASPS=True
    from perception import dev_round1_cases as anchors
    def actual_sample_anchor(case,masks,handfolder):
        anchors.FRAMES=sorted(int(f.stem) for f in (p.ROUND/'depth'/case.name).glob('*.npz'))
        return anchors.select_anchor(case,masks,handfolder)
    p.select_anchor=actual_sample_anchor
    a.DEV=DEV
    for clip in CLIPS:
        n=len(json.loads((DEV/clip/'input/rgb_manifest.json').read_text())['frames']);cached=DEV/clip/'action_evidence/report.json'
        if cached.exists():
            report=json.loads(cached.read_text());assert report['mask_sha256']==sha(DEV/clip/'identity_tracks/track_00.npz') and report['implementation_sha256']==sha(a.__file__)
        else:a.run(clip,list(range(0,n,5))+[n-1])
    p.main()
    protocol=json.loads((p.OUT/'protocol.json').read_text());protocol.update(anchor_frames='all actual predicted-depth samples for this episode, not hard-coded150-frame list',grasp_offset_grid=[0,-.2,.2,-.4,.4],peripheral_rule='same extra peripheral section samples for all shapes; no category/geometry input and no resizing',development_change=True,adapter_sha256=sha(__file__));dump(p.OUT/'protocol.json',protocol)
    for path in p.OUT.glob('*/case.json'):
        c=json.loads(path.read_text());c['simulation'].update(maintain_pad_center_during_closure=True,collision_approximation='convexDecomposition');c['motion']['human_full_pick_place_confirmed']=False;c['adaptation']['episode']='Extended RGB includes release, but automated event certification remains a proxy';dump(path,c)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['depth','prepare','mesh','plan']);a=p.parse_args();globals()[a.stage]()
