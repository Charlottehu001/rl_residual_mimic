"""Preserve the original first150-frame contact window while extending motion.

The two repeated RGB frame149 maps are reused from identical earlier inputs. No
new network inference, target tuning, source overwrite, or simulator state input.
"""
import json,os,shutil
from pathlib import Path
from perception.dev_full_episodes import ROOT,DEV,CLIPS
from perception.dev_success_round import ROOT as SHORT
from perception.dev_identity_pipeline import sha,dump

def main():
    from perception import dev_round1_depth as d,dev_stable_plan as p,dev_round1_cases as anchors
    source=ROOT/'reference_mesh_v1';out=ROOT/'anchor_compatible_v1';out.mkdir(exist_ok=False)
    for name in ['inputs','meshes_completed','depth']:shutil.copytree(source/name,out/name,copy_function=os.link)
    shutil.copyfile(source/'protocol.json',out/'protocol.json');reused=[]
    for clip in ['D01','D03']:
        rgb=DEV/clip/'input/000149.png';old_rgb=SHORT/'perception'/clip/'input/000149.png';assert sha(rgb)==sha(old_rgb)
        original=SHORT/'reconstruction/depth'/clip/'000149.npz';stamp=json.loads(original.with_suffix('.json').read_text());assert stamp['npz_sha256']==sha(original) and stamp['rgb_sha256']==sha(rgb)
        for path in [original,original.with_suffix('.json')]:os.link(path,out/'depth'/clip/path.name)
        reused.append(dict(clip=clip,frame=149,source=str(original),source_sha256=sha(original),rgb_sha256=sha(rgb)))
    dump(out/'reuse_manifest.json',dict(mesh_inferences_reused=3,new_mesh_inferences=0,old_depth_maps_reused=reused,first150_contact_anchor_policy_preserved=True,full_episode_motion_extended=True,implementation_sha256=sha(__file__)))
    d.ROOT=out;d.DEV=DEV
    for clip in CLIPS:
        d.CLIPS=[clip];d.FRAMES=sorted(int(f.stem) for f in (out/'depth'/clip).glob('*.npz'));d.motion()
    p.ROOT=ROOT;p.DEV=DEV;p.ROUND=out;p.OUT=ROOT/'stable_plan_v3';p.CLIPS=CLIPS;p.SOFT_DIRECTION=p.REFERENCE_SCALE=p.OCCLUSION_AWARE=p.VISIBLE_ANCHOR=p.SURFACE_CONTACTS=p.ROBOT_CLEARANCE=p.PERIPHERAL_GRASPS=True
    def choose(case,masks,handfolder):
        anchors.FRAMES=[f for f in list(range(0,150,5))+[149] if (out/'depth'/case.name/f'{f:06d}.npz').exists()]
        return anchors.select_anchor(case,masks,handfolder)
    p.select_anchor=choose;p.main()
    protocol=json.loads((p.OUT/'protocol.json').read_text());protocol.update(contact_anchor_pool='unchanged first150 fixed sampling; available RGB point maps only',extra_149_depth='exact-source RGB reuse; no new model inference',peripheral_section_offsets=[0,-.2,.2,-.4,.4],adapter_sha256=sha(__file__),full_motion=True);dump(p.OUT/'protocol.json',protocol)
    for path in p.OUT.glob('*/case.json'):
        c=json.loads(path.read_text());c['simulation'].update(maintain_pad_center_during_closure=True,collision_approximation='convexDecomposition');c['sources'].append(dict(path=str(out/'reuse_manifest.json'),sha256=sha(out/'reuse_manifest.json')));dump(path,c)
        rp=path.parent/'report.json';r=json.loads(rp.read_text());r['case_sha256']=sha(path);dump(rp,r)

if __name__=='__main__':main()
