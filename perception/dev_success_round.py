"""Bounded development continuation on three RGB manipulation windows.

No held-out test, annotations, CAD, category names or simulator state enters perception.
Windows were visually selected by the assistant; this is NOT a blind benchmark.
"""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from perception.dev_identity_pipeline import sha,dump,FONT

ROOT=Path('artifacts/rgb_only/DEV-SUCCESS-2026-10-10')
INPUT=ROOT/'source'
DEV=ROOT/'perception'
ROUND=ROOT/'reconstruction'
CLIPS=['D01','D02','D03']
WINDOWS=[('P0001_10a27bf7/dumbbell_23_31',24.,29.),
         ('P0003_c701bd11/phone_12_21',14.,19.),
         ('P0002_016222d1/cylinder_66_74',68.,73.)]

def prepare():
    ROOT.mkdir(exist_ok=False)
    dump(ROOT/'protocol.json',dict(created_unix=time.time(),split='development',
        windows=WINDOWS,clips=CLIPS,window_selection='assistant RGB review of existing previews, not automated or blind',
        frames_per_window=150,resize=[960,960],gt_used=False,training=False,
        manual_category_or_geometry_input=False,full_object_identity_unseen_certified=False,
        frozen_test_excluded='MULTIOBJECT-FROZEN-v1',hand='HaWoR primary; unchanged pretrained weights',
        task_prompt='an object held in hands.',selection='one fixed detector winner per window; all outcomes retained',
        goal='physical lift, hold, transport, place and withdraw; no simulator object feedback for control',
        scope='development engineering baseline; RGB-only scale and contacts remain predictions',
        implementation_sha256=sha(__file__)))
    board=Image.new('RGB',(1500,3*350),'#142231');font=ImageFont.truetype(FONT,19)
    for k,(clip,(folder,start,end)) in enumerate(zip(CLIPS,WINDOWS)):
        src=Path('artifacts/rgb_only/hot3d_long_v1')/folder;m=json.loads((src/'rgb_manifest.json').read_text());assert m['gt_used'] is False
        chosen=[r for r in m['frames'] if start-1e-6<=r['source_time_s']<end-1e-6];assert len(chosen)==150
        out=INPUT/clip/'input';out.mkdir(parents=True);rows=[]
        for i,r in enumerate(chosen):
            p=src/r['image'];assert sha(p)==r['sha256'];im=Image.open(p).convert('RGB');assert im.width==im.height
            dest=out/f'{i:06d}.png';im.resize((960,960),Image.Resampling.LANCZOS).save(dest)
            rows.append(dict(image=dest.name,input_sha256=sha(dest),source_rgb=str(p),source_sha256=sha(p),source_time_seconds=r['source_time_s']))
            if i in [0,37,74,111,149]:
                j=[0,37,74,111,149].index(i);board.paste(Image.open(dest).resize((290,290)),(j*300,k*350+40));ImageDraw.Draw(board).text((j*300+3,k*350+5),f'{clip} / {r["source_time_s"]:.2f}s',font=font,fill='white')
        dump(out/'rgb_manifest.json',dict(protocol='RGB_ONLY_ZERO_SHOT_V1',annotation_payloads_read=False,camera_parameters_used=False,gt_inputs_used=False,metric_scale_known=False,sequence_contiguous=True,playback_fps=30.,source_is_preview=True,frames=rows,selection='assistant selected fixed time window; no target class/geometry supplied to models'))
    board.save(ROOT/'inputs.jpg',quality=93)

def hands():
    py='tools/hand_mesh_env/bin/python'
    for clip in CLIPS:
        c=INPUT/clip
        for mod,args,out in [('perception.hand_locator_v2',['--input',str(c/'input'),'--output',str(c/'locator')],c/'locator'),('perception.hawor_benchmark',['--source',clip,'--input',str(c/'input'),'--locator',str(c/'locator/report.json'),'--output',str(c/'hawor'),'--limit','150'],c/'hawor')]:
            if (out/'report.json').exists():continue
            with open(c/(out.name+'.log'),'a') as log:subprocess.run([py,'-m',mod,*args],stdout=log,stderr=subprocess.STDOUT,check=True)
            print('HANDS',clip,out.name,flush=True)
        dump(c/'hand_link.json',dict(rgb_manifest_sha256=sha(c/'input/rgb_manifest.json'),hand_report=str(c/'hawor/report.json'),hand_report_sha256=sha(c/'hawor/report.json'),locator_sha256=sha(c/'locator/report.json'),same_rgb_verified=True,world_alignment_verified=False,gt_used=False))

def detect():
    from perception import dev_whole_round1 as w
    w.DEV=DEV;w.OLD=INPUT;w.CLIPS=CLIPS;w.detect()

def tracks():
    from perception import dev_identity_tracks as t
    t.ROOT=DEV;t.CLIPS=CLIPS
    for c in CLIPS:t.run(c)

def mesh():
    from perception import dev_whole_resume as w,dev_round1 as r
    w.ROOT=ROUND;w.DEV=DEV;r.CLIPS=CLIPS
    sys.argv=['mesh'];w.main()

def depth():
    from perception import dev_round1_depth as d
    d.ROOT=ROUND;d.DEV=DEV;d.CLIPS=CLIPS;d.infer();d.motion()

def batch():
    env=dict(os.environ,XFORMERS_IGNORE_FLASH_VERSION_CHECK='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for stage in ['hands','detect','tracks','mesh','depth']:
        py='tools/object_mesh_env/bin/python' if stage=='mesh' else 'tools/hand_mesh_env/bin/python'
        with open(ROOT/(stage+'.log'),'a') as log:
            r=subprocess.run([py,'-m','perception.dev_success_round',stage],env=env,stdout=log,stderr=subprocess.STDOUT)
        print('STAGE',stage,r.returncode,flush=True)
        if r.returncode:raise RuntimeError('Preserved stage log '+stage)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','hands','detect','tracks','mesh','depth','batch']);a=p.parse_args();globals()[a.stage]()

if __name__=='__main__':main()
