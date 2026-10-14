"""Fixed initial-RGB appearance check for every detector candidate."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')

def normalized(im):
    im=ImageOps.contain(im,(320,320))
    arr=np.array(im.convert('RGB'));return arr,cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)

def main():
    cv2.setNumThreads(4);cv2.setRNGSeed(0)
    out=ROOT/'identity_match_v1';out.mkdir(exist_ok=False)
    detections=json.loads((ROOT/'tracking_detections_v1/report.json').read_text())
    first=detections['frames'][0]
    refim=Image.open(ROOT/'input'/first['image']).convert('RGB').crop(tuple(map(int,first['boxes_xyxy'][0])))
    ref,gray=normalized(refim)
    sift=cv2.SIFT_create(nfeatures=500,contrastThreshold=.02)
    kp0,des0=sift.detectAndCompute(gray,None);matcher=cv2.BFMatcher();rows=[]
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',18)
    boards=[]
    for n,row in enumerate(detections['frames']):
        if n%4==0:boards.append(Image.new('RGB',(1280,1080),'#142331'))
        board=boards[-1];draw=ImageDraw.Draw(board);y=n%4*270
        im=Image.open(ROOT/'input'/row['image']).convert('RGB');candidates=[]
        draw.text((10,y+5),f"帧{int(row['image'][:6])}：初始标签匹配（开发诊断，不是准确率）",font=font,fill='white')
        for k,(box,score) in enumerate(zip(row['boxes_xyxy'],row['scores'])):
            rgb,g=normalized(im.crop(tuple(map(int,box))));kp,des=sift.detectAndCompute(g,None)
            matches=[]
            if des is not None and len(des)>=2:
                matches=[a for a,b in matcher.knnMatch(des0,des,k=2) if a.distance<.75*b.distance]
            # Keep target matches one-to-one to avoid counting duplicated texture.
            matches=sorted(matches,key=lambda m:m.distance);seen=set();unique=[]
            for m in matches:
                if m.trainIdx not in seen:unique.append(m);seen.add(m.trainIdx)
            matches=unique;inliers=0;H=None;inlier_mask=None;coverage=0.
            if len(matches)>=4:
                a=np.float32([kp0[m.queryIdx].pt for m in matches]);b=np.float32([kp[m.trainIdx].pt for m in matches])
                H,inlier_mask=cv2.findHomography(a,b,cv2.RANSAC,3.0)
                if H is not None:
                    good=inlier_mask.ravel().astype(bool);inliers=int(good.sum())
                    coverage=float(cv2.contourArea(cv2.convexHull(a[good]))/(gray.shape[0]*gray.shape[1]))
            passed=inliers>=6 and inliers/max(len(matches),1)>=.5 and coverage>=.03
            c=dict(candidate=k,detector_score=score,ratio_matches=len(matches),geometric_inliers=inliers,
                   reference_coverage=coverage,appearance_gate=passed,box=box)
            candidates.append(c)
            tile=ImageOps.contain(Image.fromarray(rgb),(280,185));board.paste(tile,(k*320+12,y+75))
            draw.text((k*320+12,y+32),f'候选{k}：匹配{len(matches)} / 一致{inliers}',font=font,fill='#ffdf91')
            draw.text((k*320+12,y+54),'有匹配证据' if passed else '证据不足',font=font,fill='#9de9bd' if passed else '#ffb49b')
            viz=cv2.drawMatches(ref,kp0,rgb,kp,matches,None,matchesMask=None if inlier_mask is None else inlier_mask.ravel().tolist(),flags=2)
            Image.fromarray(viz).save(out/f"{row['image'][:6]}_candidate{k}.jpg",quality=92)
        accepted=[c['candidate'] for c in candidates if c['appearance_gate']]
        # Multiple passing hypotheses are ambiguous, never use detector score as a tiebreak.
        rows.append(dict(frame=int(row['image'][:6]),candidates=candidates,selected=accepted[0] if len(accepted)==1 else None,
                         status='single_appearance_candidate' if len(accepted)==1 else ('ambiguous' if accepted else 'no_evidence')))
    for i,b in enumerate(boards):b.save(out/f'candidates_{i}.jpg',quality=94)
    report=dict(gt_inputs_used=False,network_training=False,manual_reference_selection=True,reference_frame=0,
                uses_future_frames=False,thresholds=dict(ratio=.75,ransac_pixels=3,min_inliers=6,min_ratio=.5,min_reference_coverage=.03),
                selection_not_accuracy=True,frames=rows,
                limitation='Reference label is approximately planar. Matching does not recover full object pose/shape or prove identity under all distractors.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps([dict(frame=r['frame'],selected=r['selected'],status=r['status'],inliers=[c['geometric_inliers'] for c in r['candidates']]) for r in rows]))

if __name__=='__main__':main()
