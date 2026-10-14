"""Automatic appearance bridge from moving regions to detached RGB observations.

No class names, active-hand choice or original prompted masks. Proposed identities
remain hypotheses; a detached view plus matches does not prove physical contact.
"""
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from perception.category_free_candidates import ROOT, OUT, FONT, sha
from perception.interaction_motion_audit import DEST

RESULT=ROOT/'identity_bridge_v1'

def main():
    RESULT.mkdir(exist_ok=False)
    cv2.setNumThreads(4);cv2.setRNGSeed(0)
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text())
    locator=json.loads((ROOT/'locator/report.json').read_text())
    assert manifest['annotation_payloads_read'] is False and locator['gt_inputs_used'] is False
    assert locator['manifest_sha256']==sha(ROOT/'input/rgb_manifest.json')
    sif=cv2.SIFT_create(nfeatures=8000,contrastThreshold=.012,edgeThreshold=12)
    frames=[0,30,60,90,120,149];data={};sources=[]
    for frame in frames:
        p=ROOT/'input'/f'{frame:06d}.png';assert sha(p)==manifest['frames'][frame]['input_sha256']
        rgb=np.asarray(Image.open(p).convert('RGB'));h,w=rgb.shape[:2]
        key,desc=sif.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None)
        points=np.float32([k.pt for k in key]);xy=np.rint(points).astype(int)
        candidates=json.loads((OUT/f'{frame:06d}/report.json').read_text())
        assert candidates['rgb_sha256']==sha(p)
        masks=[];detached=[]
        boxes=[x['predicted_box'] for x in locator['frames'][frame]['hands']]
        for c in candidates['candidates']:
            mp=OUT/f'{frame:06d}'/c['mask'];assert sha(mp)==c['mask_sha256']
            mask=cv2.resize(np.asarray(Image.open(mp)),(w,h),interpolation=cv2.INTER_NEAREST)>0
            masks.append(mask)
            ys,xs=np.where(mask);near=False
            for b in boxes:
                near |= bool(((xs>=b[0]-10)&(xs<=b[2]+10)&(ys>=b[1]-10)&(ys<=b[3]+10)).any())
            border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
            detached.append(not near and not border)
        member=np.array([m[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1)] for m in masks])
        data[frame]=dict(rgb=rgb,key=key,desc=desc,points=points,masks=masks,member=member,detached=detached)
        if frame!=149:
            motion=json.loads((DEST/f'{frame:06d}/report.json').read_text())
            assert motion['protocol']['prediction_source_sha256']==sha(OUT/f'{frame:06d}/report.json')
            sources.extend([dict(frame=frame,candidate_id=c['candidate_id'],motion_evidence=c['evidence_frames']) for c in motion['candidates'] if c['passes_exploratory_gate']])
    matcher=cv2.BFMatcher();records=[];tiles=[];queue=[]
    font=ImageFont.truetype(FONT,18)
    for source in sources:
        frame=source['frame'];cid=source['candidate_id'];a=data[frame]
        indices=np.flatnonzero(a['member'][cid]);hyp=[]
        if len(indices)>=4:
            for dest in frames:
                if dest==frame:continue
                b=data[dest];raw=matcher.knnMatch(a['desc'][indices],b['desc'],k=2)
                matches=[pair[0] for pair in raw if len(pair)==2 and pair[0].distance<.72*pair[1].distance]
                # Distinct destination keypoints, so one feature is not counted repeatedly.
                used=set();unique=[]
                for m in sorted(matches,key=lambda x:x.distance):
                    if m.trainIdx not in used:used.add(m.trainIdx);unique.append(m)
                if len(unique)<4:continue
                srcpts=np.array([a['points'][indices[m.queryIdx]] for m in unique],np.float32)
                dstpts=np.array([b['points'][m.trainIdx] for m in unique],np.float32)
                for dc,mask in enumerate(b['masks']):
                    if not b['detached'][dc]:continue
                    inside=b['member'][dc][[m.trainIdx for m in unique]]
                    if inside.sum()<4:continue
                    M,inliers=cv2.estimateAffinePartial2D(srcpts[inside],dstpts[inside],method=cv2.RANSAC,ransacReprojThreshold=4.)
                    if M is None or inliers is None or inliers.sum()<4 or inliers.mean()<.6:continue
                    warped=cv2.warpAffine(a['masks'][cid].astype(np.uint8),M,(mask.shape[1],mask.shape[0]),flags=cv2.INTER_NEAREST)>0
                    iou=float((warped&mask).sum()/max((warped|mask).sum(),1))
                    if iou<.15:continue
                    hyp.append(dict(frame=dest,candidate_id=dc,matches=int(inside.sum()),inliers=int(inliers.sum()),
                                    warped_mask_iou=iou,score=int(inliers.sum())*iou,transform=M.tolist()))
        hyp.sort(key=lambda x:-x['score'])
        # Keep all hypotheses. The best detached observation is a proposal, not approval.
        record=dict(source=source,hypotheses=hyp,selected=hyp[0] if hyp else None)
        records.append(record)
        if hyp:
            chosen=hyp[0];b=data[chosen['frame']];mask=b['masks'][chosen['candidate_id']]
            ys,xs=np.where(mask);crop=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
            rgba=Image.fromarray(np.concatenate([b['rgb'],(mask*255).astype(np.uint8)[...,None]],2)).crop(crop)
            side=max(rgba.size);pad=max(2,round(side*.1));square=Image.new('RGBA',(side+2*pad,side+2*pad),(255,255,255,0));square.paste(rgba,((square.width-rgba.width)//2,(square.height-rgba.height)//2))
            name=f'{frame:06d}_{cid:03d}_to_{chosen["frame"]:06d}_{chosen["candidate_id"]:03d}.png';square.save(RESULT/name)
            queue.append(dict(image=name,sha256=sha(RESULT/name),quality_approved=False,source=source,matched_view=chosen))
        tile=Image.new('RGB',(800,420),'#142231');draw=ImageDraw.Draw(tile)
        for j,(d,mask,label) in enumerate([(a,a['masks'][cid],f'运动候选 {frame}/{cid}'),(data[hyp[0]['frame']],data[hyp[0]['frame']]['masks'][hyp[0]['candidate_id']],f'脱手匹配 {hyp[0]["frame"]}/{hyp[0]["candidate_id"]}') ] if hyp else [(a,a['masks'][cid],f'{frame}/{cid}：无匹配')]):
            ys,xs=np.where(mask);cut=np.where(mask[...,None],d['rgb'],255).astype(np.uint8)[ys.min():ys.max()+1,xs.min():xs.max()+1]
            im=ImageOps.contain(Image.fromarray(cut),(390,360));tile.paste(im,(j*400+(390-im.width)//2,50));draw.text((j*400+8,10),label,font=font,fill='white')
        tiles.append(tile)
        print('SOURCE',frame,cid,'MATCHES',len(hyp),'BEST',hyp[0] if hyp else None,flush=True)
    board=Image.new('RGB',(1600,420*((len(tiles)+1)//2)),'#142231')
    for i,tile in enumerate(tiles):board.paste(tile,(i%2*800,i//2*420))
    board.save(RESULT/'matches.jpg',quality=92)
    (RESULT/'report.json').write_text(json.dumps(dict(records=records,uses_future_frames=True,manual_class=False,manual_target=False,
        gt_used=False,accepted_identity=False,limitation='Appearance/2D transform evidence only; no rigid 3D pose, contact or unique object count'),indent=2))
    (RESULT/'manifest.json').write_text(json.dumps(dict(entries=queue,gt_used=False,manual_class=False,manual_geometry=False,
        mesh_generated=False,quality_approved=False,selection='Best detached RGB mask matched to every motion-gated region; all sources retained in report'),indent=2))

if __name__=='__main__':main()
