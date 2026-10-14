"""Explicit circular-cylinder prior fitted to RGB-predicted silhouettes only."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,cv2
from scipy.optimize import differential_evolution,minimize
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.cup_body_proxy import frustum_mesh,silhouette,camera_geometry,project,FONT

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
OUT=ROOT/'circular_proxy_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(stage):
    cv2.setNumThreads(2)
    gate=json.loads((ROOT/'shape_view_gate_v1/report.json').read_text())
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text())
    if stage=='reference':
        OUT.mkdir(exist_ok=False)
        policy=dict(gt_inputs_used=False,network_training=False,geometric_optimization=True,
            circular_cross_section_assumed=True,solid_body_assumed=True,lid_rim_omitted=True,
            metric_scale_known=False,camera='assumed pinhole focal hypot(W,H), no calibration or distortion correction',
            reference_frame=0,check_frames=[11,23],radius_bounds=[.15,.75],
            uses_future_frames_for_prior_candidate_screen=True,
            geometry_approved=False,robot_commands=False,
            interpretation='simplified RGB-fitted proxy; not recovered CAD or verified contact geometry')
        (OUT/'policy.json').write_text(json.dumps(policy,indent=2))
        frames=[0];radius=None
    else:
        assert not (OUT/'checks.json').exists()
        radius=json.loads((OUT/'reference.json').read_text())['radius_per_height'];frames=[11,23]
    results=[]
    for fi in frames:
        assert fi in gate['candidate_frames']
        rgb=ROOT/'input'/f'{fi:06d}.png';assert sha(rgb)==manifest['frames'][fi]['input_sha256']
        mp=ROOT/'sam2_track_v1/masks'/rgb.name
        im=Image.open(rgb).convert('RGB');mask=np.array(Image.open(mp))>0
        ys,xs=np.where(mask);lo=np.array([xs.min(),ys.min()]);hi=np.array([xs.max()+1,ys.max()+1]);wh=hi-lo;center=(lo+hi)/2
        size=int(max(wh)*1.5);start=np.floor(center-size/2).astype(int);crop=list(map(int,np.r_[start,start+size]))
        target=np.array(Image.fromarray(mask).crop(crop).resize((128,128),Image.Resampling.NEAREST))>0
        f=np.hypot(*im.size);K=np.array([[f,0,im.width/2],[0,f,im.height/2],[0,0,1.]])
        # Only reference may change radius. All subsequent views share its mesh.
        bounds=[(0,80),(-90,90),(wh[1]*.5,wh[1]*2),
                (center[0]-wh[0]*.3,center[0]+wh[0]*.3),(center[1]-wh[1]*.3,center[1]+wh[1]*.3)]
        if radius is None:bounds=[(.15,.75)]+bounds
        def unpack(x):
            r=x[0] if radius is None else radius
            return np.r_[r,r,x[1:] if radius is None else x]
        def objective(x):
            pred=silhouette(unpack(x),K,crop,128)
            return 1-np.count_nonzero(pred&target)/max(1,np.count_nonzero(pred|target))
        de=differential_evolution(objective,bounds,seed=13,maxiter=100,popsize=8,polish=False)
        local=minimize(objective,de.x,method='Powell',bounds=bounds,options={'maxiter':60})
        best=min([de,local],key=lambda r:r.fun);p=unpack(best.x)
        v,faces,_,_,_=camera_geometry(p,1.,K);uv=project(v,K)
        pred=np.zeros(mask.shape,np.uint8);cv2.fillConvexPoly(pred,cv2.convexHull(np.round(uv).astype(np.int32)),1);pred=pred>0
        overlap=float(np.count_nonzero(pred&mask)/np.count_nonzero(pred|mask))
        mesh=frustum_mesh(p[0],p[0]);assert mesh.is_watertight
        if stage=='reference':mesh.export(OUT/'cylinder_assumed_normalized.ply')
        arr=np.array(im)
        for region,color in [(mask,(40,255,100)),(pred,(255,170,30))]:
            contours,_=cv2.findContours(region.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,color,2)
        board=Image.new('RGB',(1200,710),'#142331');d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,23)
        for col,pic in enumerate([im,Image.fromarray(arr)]):board.paste(ImageOps.contain(pic.crop(crop),(570,540)),(col*600+10,55))
        d.text((15,12),f'帧{fi} 原图 / 绿：预测区域；橙：圆柱假设投影',font=font,fill='white')
        d.text((15,600),f'固定半径/高度 {p[0]:.3f}；轮廓重合率 {overlap:.3f}，不是三维准确率',font=font,fill='#ffe099')
        d.text((15,643),'圆形截面与实心封闭是人为假设；无真实尺寸、接触或机器人命令',font=font,fill='#ffe099')
        board.save(OUT/f'{fi:06d}.jpg',quality=94)
        row=dict(frame=fi,radius_per_height=float(p[0]),parameters=p.tolist(),forward_mask_iou=overlap,
                 optimizer_success=bool(best.success),evaluations=int(de.nfev+local.nfev),
                 rgb_sha256=sha(rgb),predicted_mask_sha256=sha(mp),watertight_by_construction=True,
                 geometry_approved=False,scale_known=False)
        results.append(row);print(json.dumps(row),flush=True)
    (OUT/('reference.json' if stage=='reference' else 'checks.json')).write_text(json.dumps(results[0] if stage=='reference' else results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['reference','check']);run(p.parse_args().stage)
