"""RGB motion/hand-coupling screen; explicitly not contact or action ground truth."""
import json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
from perception.dev_success_round import ROOT,DEV,CLIPS
from perception.dev_identity_pipeline import sha,dump,FONT

def supported(rows):
    return sum(bool(r.get('hand_near') and r.get('residual_object_radii',0)>.10) for r in rows)>=3

def run(clip,frames=None):
    c=DEV/clip;out=c/'action_evidence';out.mkdir(exist_ok=False)
    masks=np.load(c/'identity_tracks/track_00.npz')['masks'];loc=json.loads((c/'locator/report.json').read_text());sift=cv2.SIFT_create(nfeatures=4000);bf=cv2.BFMatcher();previous=None;rows=[]
    font=ImageFont.truetype(FONT,20)
    with imageio.get_writer(out/'evidence.mp4',fps=6,codec='libx264',macro_block_size=1) as video:
        for f in (list(range(0,150,5))+[149] if frames is None else frames):
            im=np.array(Image.open(c/'input'/f'{f:06d}.png').convert('RGB').resize((512,512)));mask=cv2.resize(masks[f].astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST)>0
            bg=~cv2.dilate(mask.astype(np.uint8),np.ones((19,19),np.uint8)).astype(bool);y,x=np.where(mask);center=np.array([x.mean(),y.mean()]) if len(x) else None;radius=float(np.sqrt(len(x)/np.pi));near=False
            for h in loc['frames'][f]['hands']:
                b=np.array(h['predicted_box'])*512/960;lo=np.clip(b[:2].astype(int)-12,0,512);hi=np.clip(b[2:].astype(int)+12,0,512);bg[lo[1]:hi[1],lo[0]:hi[0]]=False
                if center is not None:
                    box=np.array([x.min(),y.min(),x.max(),y.max()]);sep=np.maximum(0,np.maximum(box[:2]-b[2:],b[:2]-box[2:]));near|=np.linalg.norm(sep)<.5*radius
            kp,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(bg*255).astype(np.uint8));r=dict(frame=f,area=len(x),hand_near=bool(near),background_verified=False,residual_object_radii=0.,residual_pixels=None)
            if previous is not None and center is not None and desc is not None:
                pk,pd,pc=previous
                if pd is not None and pc is not None:
                    matches=[a for pair in bf.knnMatch(pd,desc,k=2) if len(pair)==2 for a,b in [pair] if a.distance<.7*b.distance]
                    if len(matches)>=20:
                        a=np.array([pk[m.queryIdx].pt for m in matches]);b=np.array([kp[m.trainIdx].pt for m in matches]);H,inliers=cv2.findHomography(a,b,cv2.RANSAC,3.)
                        if H is not None and inliers.sum()>=20 and inliers.mean()>=.4:
                            static=cv2.perspectiveTransform(pc[None,None,:].astype(np.float64),H)[0,0];res=float(np.linalg.norm(center-static));r.update(background_verified=True,background_matches=len(matches),background_inliers=int(inliers.sum()),residual_pixels=res,residual_object_radii=res/max(radius,1.))
                            cv2.line(im,tuple(static.astype(int)),tuple(center.astype(int)),(255,170,0),3)
            previous=(kp,desc,center);rows.append(r)
            im[mask]=(.65*im[mask]+.35*np.array([0,255,130])).astype(np.uint8)
            board=Image.new('RGB',(960,620),'#142231');board.paste(Image.fromarray(im),(10,60));d=ImageDraw.Draw(board);d.text((10,10),f'{clip} / 帧{f}：目标运动与手部关联检查',font=font,fill='white')
            texts=[f'近手：{r["hand_near"]}',f'背景匹配通过：{r["background_verified"]}',f'相对背景位移/区域半径：{r["residual_object_radii"]:.3f}','橙线：静态背景预期位置 → 区域中心','只是二维筛查，不是真实接触或完整动作认证']
            for j,t in enumerate(texts):d.text((535,90+j*70),t,font=font,fill='white' if j<3 else '#ffc878')
            video.append_data(np.asarray(board))
    report=dict(clip=clip,frames=rows,manipulation_proxy_supported=supported(rows),rule='at least3 samples with predicted hand near and background-compensated centroid displacement >0.10 object radii',full_pick_place_certified=False,limitations='Centroid shifts can arise from occlusion, segmentation, rotation or parallax. This screen is necessary evidence, not semantic/rigidity/contact certification.',gt_used=False,implementation_sha256=sha(__file__),mask_sha256=sha(c/'identity_tracks/track_00.npz'))
    dump(out/'report.json',report);return report

def main():
    rows=[]
    for clip in CLIPS:
        if (DEV/clip/'identity_tracks/track_00.npz').exists():
            row=run(clip);rows.append(row);print('ACTION',clip,row['manipulation_proxy_supported'],flush=True)
    dump(ROOT/'action_summary.json',dict(results=rows))

if __name__=='__main__':main()
