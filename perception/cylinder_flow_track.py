"""RGB-only fixed-seed optical flow diagnostic; lost state is terminal."""
import hashlib
import json
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    cv2.setNumThreads(4);cv2.setRNGSeed(0)
    out=ROOT/'flow_track_v1';out.mkdir(exist_ok=False)
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text())
    assert manifest['annotation_payloads_read'] is False
    seed=ROOT/'object_segmentation/000000_mask.png'
    sr=json.loads((ROOT/'object_segmentation/report.json').read_text())
    assert sr['gt_inputs_used'] is False and sha(seed)==sr['frames'][0]['mask_sha256']
    mask=cv2.imread(str(seed),0);h,w=mask.shape
    eroded=cv2.erode(mask,np.ones((7,7),np.uint8))
    corners=dict(maxCorners=150,qualityLevel=.01,minDistance=5,blockSize=5)
    lk=dict(winSize=(25,25),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    ys,xs=np.where(mask>0);polygon=np.float32([[xs.min(),ys.min()],[xs.max(),ys.min()],[xs.max(),ys.max()],[xs.min(),ys.max()]])
    rows=[];prev=None;points=None;lost=False;first_lost=None;panels=[]
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    with imageio.get_writer(out/'tracking.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for i,r in enumerate(manifest['frames']):
            p=ROOT/'input'/r['image'];assert p.name==f'{i:06d}.png' and sha(p)==r['input_sha256']
            rgb=np.array(Image.open(p).convert('RGB'));gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            stats={};reason=None
            if i==0:
                points=cv2.goodFeaturesToTrack(gray,mask=eroded,**corners)
                assert points is not None and len(points)>=8
            elif not lost:
                nxt,st,_=cv2.calcOpticalFlowPyrLK(prev,gray,points,None,**lk)
                back,sb,_=cv2.calcOpticalFlowPyrLK(gray,prev,nxt,None,**lk)
                fb=np.linalg.norm(back-points,axis=2).ravel()
                ok=(st.ravel()==1)&(sb.ravel()==1)&np.isfinite(fb)&(fb<1.5)
                a=points.reshape(-1,2)[ok];b=nxt.reshape(-1,2)[ok]
                stats.update(forward_backward_survivors=len(a),previous_points=len(points))
                if len(a)<8:reason='fewer_than_8_consistent_points'
                else:
                    M,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2,maxIters=2000,confidence=.99)
                    if M is None:reason='no_consistent_transform'
                    else:
                        good=inliers.ravel().astype(bool);scale=float(np.linalg.norm(M[:,0]));ratio=float(good.mean())
                        stats.update(inliers=int(good.sum()),inlier_ratio=ratio,frame_scale=scale)
                        if good.sum()<8 or ratio<.6:reason='insufficient_transform_support'
                        elif not .8<scale<1.25:reason='implausible_single_frame_scale'
                        else:
                            candidate=cv2.transform(polygon[None],M)[0]
                            if (candidate[:,0]<0).any() or (candidate[:,0]>=w).any() or (candidate[:,1]<0).any() or (candidate[:,1]>=h).any():reason='predicted_box_leaves_image'
                            else:polygon=candidate;points=b[good].reshape(-1,1,2)
                if reason:lost=True;first_lost=i
            canvas=rgb.copy()
            if not lost:
                cv2.polylines(canvas,[polygon.astype(int)],True,(0,255,255),3)
                for x,y in points.reshape(-1,2):cv2.circle(canvas,(round(float(x)),round(float(y))),3,(255,70,180),-1)
            view=Image.fromarray(canvas).resize((704,704));d=ImageDraw.Draw(view);d.rectangle((0,0,704,85),fill='#142331')
            d.text((12,8),f'帧 {i} | '+('已丢失：不补框、不自动换目标' if lost else f'数值检查通过 | 纹理点 {len(points)}'),font=font,fill='white')
            d.text((12,45),'黄色：预测区域；粉色：跟踪点；并非准确率或三维接触',font=font,fill='#ffdf91')
            writer.append_data(np.array(view))
            if i in [0,30,60,90,120,149] or (first_lost==i):view.save(out/f'{i:06d}.jpg',quality=93)
            rows.append(dict(frame=i,status='lost' if lost else 'tracked_numeric_only',reason=reason,
                             polygon=None if lost else polygon.tolist(),points=0 if lost else len(points),**stats))
            prev=gray
    with imageio.get_reader(out/'tracking.mp4') as rd:decoded=sum(1 for _ in rd)
    assert decoded==150
    result=dict(gt_inputs_used=False,network_training=False,seed_source=str(seed),seed_sha256=sha(seed),
                manual_target_selection=True,uses_future_frames=False,point_replenishment=False,reacquisition=False,
                thresholds=dict(min_points=8,fb_pixels=1.5,ransac_pixels=2,min_inlier_ratio=.6,scale_bounds=[.8,1.25]),
                first_lost_frame=first_lost,tracked_frames=sum(r['status']!='lost' for r in rows),decoded_frames=decoded,
                limitation='Numeric consistency cannot rule out drift onto the hand/background. No object pose, segmentation or geometry recovered.',frames=rows)
    (out/'report.json').write_text(json.dumps(result,indent=2))
    picks=[0,30,60,90,120,149];board=Image.new('RGB',(1408,2112))
    for j,i in enumerate(picks):board.paste(Image.open(out/f'{i:06d}.jpg'),(j%2*704,j//2*704))
    board.save(out/'overview.jpg',quality=92)
    print(json.dumps({k:v for k,v in result.items() if k!='frames'}))

if __name__=='__main__':main()
