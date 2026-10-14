"""Class-free DINO crop similarity hypotheses; NOT verified object identity."""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image, ImageOps, ImageDraw, ImageFont
from torchvision import transforms
from perception.triposg_run import sha

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
DEST=ROOT/'appearance_proposals_v1'

def main():
    DEST.mkdir(exist_ok=True)
    if any(DEST.iterdir()):raise FileExistsError('Refusing to overwrite appearance results')
    torch.set_num_threads(4)
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text())
    locator=json.loads((ROOT/'locator/report.json').read_text())
    assert manifest['annotation_payloads_read'] is False and locator['gt_inputs_used'] is False
    assert locator['manifest_sha256']==sha(ROOT/'input/rgb_manifest.json')
    candidates=[];images=[]
    for frame in [0,30,60,90,120,149]:
        rgbpath=ROOT/'input'/f'{frame:06d}.png'
        assert sha(rgbpath)==manifest['frames'][frame]['input_sha256']
        rgb=np.asarray(Image.open(rgbpath).convert('RGB'));h,w=rgb.shape[:2]
        rp=ROOT/'category_free_v1'/f'{frame:06d}'/'report.json';report=json.loads(rp.read_text())
        assert report['rgb_sha256']==sha(rgbpath)
        boxes=[x['predicted_box'] for x in locator['frames'][frame]['hands']]
        for item in report['candidates']:
            mp=rp.parent/item['mask'];assert sha(mp)==item['mask_sha256']
            mask=cv2.resize(np.asarray(Image.open(mp)),(w,h),interpolation=cv2.INTER_NEAREST)>0
            ys,xs=np.where(mask);overlap=0.
            for b in boxes:
                overlap=max(overlap,float(((xs>=b[0])&(xs<=b[2])&(ys>=b[1])&(ys<=b[3])).mean()))
            border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
            rgba=Image.fromarray(np.concatenate([rgb,(mask*255).astype(np.uint8)[...,None]],2)).crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
            side=max(rgba.size);out=Image.new('RGBA',(int(side*1.2)+2,)*2,(0,0,0,0));out.paste(rgba,((out.width-rgba.width)//2,(out.height-rgba.height)//2))
            candidates.append(dict(frame=frame,candidate_id=int(Path(item['mask']).stem.split('_')[-1]),hand_box_overlap=overlap,border=border,mask_sha256=sha(mp)))
            images.append(out)
    # Same encoder family already required by TRELLIS; no new task-specific weights.
    model=torch.hub.load(str(Path('tools/dinov2').resolve()),'dinov2_vitl14_reg',source='local',pretrained=False)
    model.load_state_dict(torch.load('tools/rgb_models/dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
    model.eval().cuda()
    tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    feats=[]
    with torch.inference_mode():
        for start in range(0,len(images),8):
            tensors=[]
            for im in images[start:start+8]:
                bg=Image.new('RGBA',im.size,(0,0,0,255));bg.alpha_composite(im);tensors.append(tf(bg.convert('RGB')))
            f=model(torch.stack(tensors).cuda());feats.append(torch.nn.functional.normalize(f,dim=-1).cpu().numpy())
            print('ENCODED',min(start+8,len(images)),flush=True)
    features=np.concatenate(feats);np.save(DEST/'features.npy',features)
    source=json.loads((ROOT/'object_mesh_inputs_v1/manifest.json').read_text())
    proposals=[];selected={}
    for entry in source['entries']:
        idx=next(i for i,c in enumerate(candidates) if c['frame']==entry['frame'] and c['candidate_id']==entry['candidate_id'])
        eligible=[i for i,c in enumerate(candidates) if c['frame']!=entry['frame'] and c['hand_box_overlap']<.1 and not c['border']]
        ranked=sorted(eligible,key=lambda i:-float(features[idx]@features[i]))
        top=[dict(**candidates[i],similarity=float(features[idx]@features[i]),index=i) for i in ranked[:3]]
        proposals.append(dict(source=dict(frame=entry['frame'],candidate_id=entry['candidate_id']),top=top))
        if top and top[0]['similarity']>=.65:
            i=top[0]['index'];selected[i]=max(selected.get(i,0),top[0]['similarity'])
    # Bounded exploratory queue: six unique proposals in similarity order. No acceptance assertion.
    queue=[];tiles=[];font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',18)
    for i,sim in sorted(selected.items(),key=lambda p:-p[1])[:6]:
        c=candidates[i];name=f'{c["frame"]:06d}_candidate_{c["candidate_id"]:03d}.png';images[i].save(DEST/name)
        queue.append(dict(image=name,sha256=sha(DEST/name),quality_approved=False,source=c,similarity=sim))
        tile=Image.new('RGB',(400,450),'#142231');bg=Image.new('RGBA',images[i].size,'white');bg.alpha_composite(images[i]);im=ImageOps.contain(bg.convert('RGB'),(380,380));tile.paste(im,((400-im.width)//2,50));ImageDraw.Draw(tile).text((10,10),f'{name[:-4]} 相似度 {sim:.3f}',font=font,fill='white');tiles.append(tile)
    if tiles:
        board=Image.new('RGB',(400*len(tiles),450),'#142231')
        for i,t in enumerate(tiles):board.paste(t,(400*i,0))
        board.save(DEST/'proposals.jpg',quality=92)
    (DEST/'manifest.json').write_text(json.dumps(dict(entries=queue,gt_used=False,manual_class=False,manual_geometry=False,selection='DINO similarity top unique six, min .65, other frame, hand-box overlap <.1, not border; not accepted identity'),indent=2))
    (DEST/'report.json').write_text(json.dumps(dict(candidates=candidates,proposals=proposals,accepted_identity=False,uses_future_frames=True,gt_used=False,encoder='dinov2_vitl14_reg',resolution=224,similarity='normalized CLS dot product',limitation='Semantic similarity may confuse different objects or parts. Scores are not probabilities or accuracy.'),indent=2))
    print('QUEUED',len(queue),flush=True)

if __name__=='__main__':main()
