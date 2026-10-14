"""Fixed existing RGB candidate, direct body grasp; no GT payloads."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.contact_hawor_bridge import sha
from perception.cup_body_proxy import FONT

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
SOURCE=Path('artifacts/rgb_only/hot3d_long_v1/P0002_016222d1/cylinder_66_74')
CLIP='cylinder'

def freeze():
    ROOT.mkdir(exist_ok=False);dest=ROOT/'input';dest.mkdir()
    original=json.loads((SOURCE/'rgb_manifest.json').read_text());assert original['gt_used'] is False
    rows=[];board=Image.new('RGB',(1500,1050),'#14202e');d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,23)
    for i,r in enumerate(original['frames'][60:210]):
        src=SOURCE/r['image'];assert sha(src)==r['sha256'];p=dest/f'{i:06d}.png';shutil.copyfile(src,p)
        rows.append(dict(image=p.name,input_sha256=sha(p),source_time_seconds=r['source_time_s'],source_image=r['image']))
        if i in [0,30,60,90,120,149]:
            j=[0,30,60,90,120,149].index(i);im=ImageOps.contain(Image.open(p),(490,470));x=j%3*500;y=j//3*525;board.paste(im,(x,y+45));d.text((x+10,y+10),f"{r['source_time_s']:.2f}秒 / 帧{i}",font=font,fill='white')
    manifest=dict(protocol='RGB_ONLY_ZERO_SHOT_V1',annotation_payloads_read=False,camera_parameters_used=False,
                  metric_scale_known=False,sequence_contiguous=True,playback_fps=30.,dataset='HOT3D official RGB preview',
                  source_is_preview=True,frames=rows,selection='fixed68-73s from prior RGB candidate, before new model inference; target right hand/yellow-lid cylinder; left bottle retained as distractor')
    (dest/'rgb_manifest.json').write_text(json.dumps(manifest,indent=2));board.save(ROOT/'fixed_rgb.jpg',quality=94)
    print('FIXED',len(rows))

def crops():
    src=ROOT/'input';m=json.loads((src/'rgb_manifest.json').read_text());loc=json.loads((ROOT/'locator/report.json').read_text())
    assert loc['manifest_sha256']==sha(src/'rgb_manifest.json') and loc['gt_inputs_used'] is False
    assert len(m['frames'])==len(loc['frames'])==150, 'Do not silently truncate paired frames'
    dest=ROOT/'crops'/CLIP;dest.mkdir(parents=True,exist_ok=False);frames=[];instances=[]
    for i,(r,l) in enumerate(zip(m['frames'],loc['frames'])):
        assert r['image']==l['image'] and sha(src/r['image'])==r['input_sha256']==l['input_sha256']
        im=np.array(Image.open(src/r['image']).convert('RGB'));h,w=im.shape[:2]
        frames.append(dict(clip=CLIP,frame=i,rgb=str((src/r['image']).relative_to(ROOT)),rgb_sha256=r['input_sha256'],width=w,height=h))
        for side in ['Left','Right']:
            candidates=[x for x in l['hands'] if x['handedness']==side]
            if not candidates:continue
            hand=max(candidates,key=lambda x:x['handedness_score']);b=np.array(hand['predicted_box']);center=(b[:2]+b[2:])/2;wh=b[2:]-b[:2]
            size=float(max(wh[0]/.75,wh[1])*2);a=256/size;aff=np.array([[a,0,128-a*center[0]],[0,a,128-a*center[1]]],np.float32)
            crop=cv2.warpAffine(im,aff,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            if side=='Left':crop=crop[:,::-1].copy()
            crop[:,:32]=0;crop[:,224:]=0;p=dest/f'{i:06d}_{side}.png';Image.fromarray(crop).save(p)
            instances.append(dict(id=f'{CLIP}_{i:06d}_{side}',clip=CLIP,frame=i,side=side,crop=str(p.relative_to(ROOT)),crop_sha256=sha(p),
                                  center=center.tolist(),box_size=size,width=w,height=h,predicted_box=b.tolist(),affine_before_flip=aff.tolist()))
    protocol=dict(name='contact_cylinder_v1',clips=[CLIP],methods=['hawor','wilor'],gt_inference=False,
                  active_hand='Right',target='yellow-lid cylinder body; assistant RGB choice',not_benchmark=True,
                  input_policy='same canonical crop procedure as fixed evaluation; no new model selection; no GT evaluation',
                  source_is_preview=True,missing_fill=False)
    (ROOT/'inputs.json').write_text(json.dumps(dict(frames=frames,instances=instances),indent=2))
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (ROOT/'input_lock.json').write_text(json.dumps({f:sha(ROOT/f) for f in ['inputs.json','protocol.json']},indent=2))
    print('CROPS',len(instances),'RIGHT',sum(r['side']=='Right' for r in instances))

def object_samples():
    """RGB-only exploratory object views, not chosen using GT or mesh scores."""
    src=ROOT/'input';dest=ROOT/'object_input';dest.mkdir(exist_ok=False)
    m=json.loads((src/'rgb_manifest.json').read_text())
    chosen=[0,30,60,90,120,149];rows=[]
    for i in chosen:
        r=m['frames'][i];p=src/r['image'];assert sha(p)==r['input_sha256']
        shutil.copyfile(p,dest/p.name);rows.append(r)
    m.update(frames=rows,sequence_contiguous=False,
             selection='six predetermined evenly spaced RGB views; exploratory visible object segmentation only')
    (dest/'rgb_manifest.json').write_text(json.dumps(m,indent=2))
    print('OBJECT_RGB_SAMPLES',len(rows))

def identity_review():
    source=ROOT/'object_detection/report.json';report=json.loads(source.read_text())
    row=next(r for r in report['frames'] if r['image']=='000149.png')
    # Explicit RGB review: candidate 2 is the full can on the shelf;
    # candidate 0 is the wrong bottle; candidate 1 is only the lid.
    index=2;box=row['boxes_xyxy'][index];score=row['scores'][index]
    assert 850<box[0]<880 and 790<box[3]<830, 'Candidate ordering changed: stop'
    report.update(frames=[dict(row,boxes_xyxy=[box],scores=[score])],
                  manual_identity_selection=True,original_candidate_index=index,
                  original_detection_report_sha256=sha(source),
                  selection_note='Assistant RGB visual review chose existing full-can candidate on shelf; no hand-drawn or GT box; not automatic tracking')
    out=ROOT/'object_identity_review';out.mkdir(exist_ok=False)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    im=Image.open(ROOT/'input'/row['image']).convert('RGB');d=ImageDraw.Draw(im)
    d.rectangle(box,outline='#00ffff',width=5)
    d.text((20,20),'MANUAL RGB IDENTITY REVIEW: existing candidate 2, NOT automatic tracking',fill='white')
    im.save(out/'selected.jpg',quality=93)
    print('MANUAL_IDENTITY_SELECTION',row['image'],index,score)

if __name__=='__main__':
    stages={'freeze':freeze,'crops':crops,'object_samples':object_samples,'identity_review':identity_review}
    p=argparse.ArgumentParser();p.add_argument('stage',choices=list(stages));a=p.parse_args()
    stages[a.stage]()
