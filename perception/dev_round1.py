"""Development round: unchanged pretrained mesh inference on every identity group."""
import argparse,copy,json,os,shutil,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.dev_identity_pipeline import ROOT as DEV,CLIPS,FONT,sha,dump

ROOT=Path('artifacts/rgb_only/DEV-BASELINE-ROUND1')

def prepare():
    ROOT.mkdir(exist_ok=False)
    dest=ROOT/'inputs';dest.mkdir()
    protocol=dict(split='previously viewed development only',clips=CLIPS,created_unix=time.time(),gt_used=False,network_training=False,manual_class=False,manual_geometry=False,manual_frame_selection=False,source_windows_previously_manual=True,selection='first member of every temporal hypothesis group; no quality-based replacement',mesh=dict(model='InstantMesh instant_mesh_large',steps=75,seed=42),scope='first-round engineering experiment, strict unseen and physical identity unverified',implementation_sha256={s:sha(s) for s in ['perception/dev_round1.py','perception/instantmesh_run.py','perception/dev_identity_tracks.py']},physics_gate=dict(min_retained_surface=.95,min_projection_iou=.70,min_axis_ratio=.10,max_grasp_width_m=.08,mesh_must_be_watertight=True),camera='new RGB-only learned geometry; never dataset calibration',contact='prediction-derived hypothesis, never true contact certification')
    dump(ROOT/'protocol.json',protocol)
    rows=[];allclips=[]
    for clip in CLIPS:
        case=DEV/clip;rep=json.loads((case/'identity_tracks/report.json').read_text());entries=json.loads((case/'automatic_refined_inputs_v1/manifest.json').read_text())['entries']
        assert rep['gt_used'] is False
        allclips.append(dict(clip=clip,group_count=rep['group_count'],status='no_candidates' if not rep['group_count'] else 'queued'))
        for gi,group in enumerate(rep['temporal_hypothesis_groups']):
            k=group[0];e=copy.deepcopy(entries[k]);src=case/'automatic_refined_inputs_v1'/e['image']
            assert sha(src)==e['sha256']
            n=len(rows);name=f'{n:06d}_candidate_{k:03d}.png';shutil.copyfile(src,dest/name)
            e.update(image=name,sha256=sha(dest/name),development=dict(clip=clip,group=gi,track=k,group_members=group,original_rgba=str(src),original_rgba_sha256=sha(src),identity_report_sha256=sha(case/'identity_tracks/report.json'),track_sha256=sha(case/'identity_tracks'/f'track_{k:02d}.npz')))
            rows.append(e)
    dump(dest/'manifest.json',dict(entries=rows,gt_used=False,network_training=False,manual_class=False,manual_geometry=False))
    dump(ROOT/'clips.json',allclips)
    font=ImageFont.truetype(FONT,17);board=Image.new('RGB',(1280,360*((len(rows)+3)//4)),'#142231')
    for n,e in enumerate(rows):
        im=Image.open(dest/e['image']).convert('RGBA');bg=Image.new('RGBA',im.size,'#dddddd');bg.alpha_composite(im);p=ImageOps.contain(bg.convert('RGB'),(308,300));x=n%4*320;y=n//4*360
        board.paste(p,(x+(320-p.width)//2,y+45));ImageDraw.Draw(board).text((x+5,y+5),f"{e['development']['clip']} / 组{e['development']['group']} / 候选{e['development']['track']}",font=font,fill='white')
    board.save(ROOT/'inputs.jpg',quality=92)
    print('ROUND1_PREPARED',len(rows),flush=True)

def validate(source):
    source=Path(source)
    if source.is_symlink() or source.resolve()!=(ROOT/'inputs').resolve():raise ValueError('Round-one development input only')
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for s,h in protocol['implementation_sha256'].items():
        if sha(s)!=h:raise ValueError('Round implementation changed: '+s)
    m=json.loads((source/'manifest.json').read_text());assert m['gt_used'] is False
    for e in m['entries']:
        p=source/e['image'];assert p.parent==source and not p.is_symlink() and sha(p)==e['sha256']
        d=e['development'];assert d['clip'] in CLIPS
        case=DEV/d['clip'];assert sha(case/'identity_tracks'/f"track_{d['track']:02d}.npz")==d['track_sha256']
        assert sha(case/'identity_tracks/report.json')==d['identity_report_sha256']
    return m['entries']

def mesh():
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from perception import instantmesh_run as runner
    # Scoped allowlist adapter only; old frozen runner and network code stay unchanged.
    runner.validate_source=validate
    sys.argv=['instantmesh_run','--input',str(ROOT/'inputs'),'--output',str(ROOT/'meshes'),'--mesh-variant','--limit','16','--steps','75']
    runner.main()

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','mesh']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:mesh()

if __name__=='__main__':main()
