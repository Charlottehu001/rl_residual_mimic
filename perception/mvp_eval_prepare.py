"""Freeze RGB-only inputs/canonical crops; never opens source tar/GT payloads."""
import hashlib
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path('artifacts/rgb_only/HOT3D-MVP-EVAL-v1')
OLD=Path('artifacts/rgb_only/hand_bench/expanded_v1')
CLIPS=['001849','001949','002199','002350','002549']
METHODS=['hawor','wilor','hamba','hamer','mobrecon']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ROOT.mkdir(exist_ok=False)
    records=[]; discarded=[]; frames=[]
    board=Image.new('RGB',(1500,5*340),'#14202e');d=ImageDraw.Draw(board)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
    for ci,clip in enumerate(CLIPS):
        name='hot3d_clip-'+clip;src=OLD/'inputs'/name
        manifest=json.loads((src/'rgb_manifest.json').read_text())
        locpath=OLD/'locators'/name/'report.json';loc=json.loads(locpath.read_text())
        assert manifest['annotation_payloads_read'] is False and loc['gt_inputs_used'] is False
        assert sha(src/'rgb_manifest.json')==loc['manifest_sha256']
        assert len(manifest['frames'])==len(loc['frames'])==150
        target=ROOT/'rgb'/clip;target.mkdir(parents=True)
        crops=ROOT/'crops'/clip;crops.mkdir(parents=True)
        for i,(r,l) in enumerate(zip(manifest['frames'],loc['frames'])):
            assert r['image']==l['image'] and sha(src/r['image'])==r['input_sha256']==l['input_sha256']
            shutil.copyfile(src/r['image'],target/r['image'])
            im=np.array(Image.open(target/r['image']).convert('RGB'));h,w=im.shape[:2]
            frames.append(dict(clip=clip,frame=i,rgb=str((target/r['image']).relative_to(ROOT)),
                               rgb_sha256=r['input_sha256'],source_rgb_member=r['source_rgb_member'],
                               source_rgb_sha256=r['source_sha256'],width=w,height=h))
            for side in ['Left','Right']:
                hs=[x for x in l['hands'] if x['handedness']==side]
                if not hs: continue
                hs=sorted(hs,key=lambda x:-x['handedness_score'])
                if len(hs)>1:discarded.append(dict(clip=clip,frame=i,side=side,count=len(hs)-1))
                box=np.array(hs[0]['predicted_box'],dtype=float);center=(box[:2]+box[2:])/2
                wh=box[2:]-box[:2]
                if wh.min()<2:continue
                # Square support chosen so central 192/256 columns contain expanded hand box.
                size=float(max(wh[0]/.75,wh[1])*2.)
                a=256/size
                affine=np.array([[a,0,128-a*center[0]],[0,a,128-a*center[1]]],np.float32)
                crop=cv2.warpAffine(im,affine,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                if side=='Left':crop=crop[:,::-1].copy()
                crop[:,:32]=0;crop[:,224:]=0
                p=crops/f'{i:06d}_{side}.png';Image.fromarray(crop).save(p)
                records.append(dict(id=f'{clip}_{i:06d}_{side}',clip=clip,frame=i,side=side,
                                    crop=str(p.relative_to(ROOT)),crop_sha256=sha(p),
                                    center=center.tolist(),box_size=size,predicted_box=box.tolist(),
                                    affine_before_flip=affine.tolist(),left_mirrored=side=='Left',
                                    width=w,height=h,score=hs[0]['handedness_score']))
            if i in [0,75,149]:
                col=[0,75,149].index(i);pic=Image.fromarray(im).resize((310,310))
                board.paste(pic,(col*320,ci*340+30))
                d.text((col*320+3,ci*340+3),f'{clip} / 帧{i}',font=font,fill='white')
        sample=[r for r in records if r['clip']==clip and r['frame']==75]
        for k,r in enumerate(sample[:2]):
            board.paste(Image.open(ROOT/r['crop']).resize((256,256)),(970+k*265,ci*340+45))
            d.text((970+k*265,ci*340+5),r['side']+' 统一裁剪',font=font,fill='white')
    protocol=dict(name='HOT3D-MVP-EVAL-v1',status='inputs_and_scoring_frozen',methods=METHODS,
        clips=CLIPS,frame_count=len(frames),instance_count=len(records),gt_inference=False,
        evaluation_gt_authorized=True,gt_payloads_read=False,
        sample_status='previously inspected development clips; not held-out, no claim of unseen pretraining',
        crop_policy='same 256 square PNG; central192 columns visible; outside zero; 4 backbones internally trim zero margins; MobRecon resize128 including zero margins',
        identity_policy='predicted side, max score per side per frame; same for all; split temporal runs at missing frames; no filling',
        temporal_policy='HaWoR offline16 blocks, repeat last crop at run end, remove padded outputs; others framewise; no output smoothing',
        metrics=dict(accuracy='per-clip mean wrist-relative camera-frame 21-joint Euclidean error; equal weight clips; no per-frame rotation/scale alignment for primary',
                     stability='per-clip RMS difference of predicted and GT wrist-relative joint velocities and accelerations on contiguous common valid triples; true timestamps required',
                     contact_proxy='per-clip mean five-fingertip error plus p95, valid output coverage; NOT contact accuracy',
                     diagnostics='similarity-aligned pose error separate; no claims about absolute world trajectory or metric scale recovery'),
        decision='rank complete models by equal-clip fingertip error primary, joint error then acceleration error tie-break; main first, backup second; separately state accuracy/stability winners; no significant superiority claim from five clips',
        missing_policy='report all input misses; joint/temporal accuracy on common valid GT/prediction intersection; never hide failures; do not replace unavailable GT clips',
        failure_policy='no winner if GT coordinate/unit/joint mapping cannot be validated; contact winner only proxy recommendation',
        camera_inference='assumed focal sqrt(w*w+h*h), image center; no calibration/pose inputs',
        discarded_duplicate_candidates=discarded)
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (ROOT/'inputs.json').write_text(json.dumps(dict(frames=frames,instances=records),indent=2))
    (ROOT/'input_lock.json').write_text(json.dumps({p:sha(ROOT/p) for p in ['protocol.json','inputs.json']},indent=2))
    board.save(ROOT/'input_crops.jpg',quality=93)
    print(json.dumps(dict(frames=len(frames),instances=len(records),discarded=len(discarded))))

if __name__=='__main__':main()
