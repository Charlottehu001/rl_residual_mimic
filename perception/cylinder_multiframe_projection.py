"""Fixed predicted mesh fitted to three preselected visible outline candidates."""
import json,time,hashlib
from pathlib import Path
import numpy as np,cv2,trimesh
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.grasp_shape_projection import fit,project,raster,iou

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    cv2.setNumThreads(4);out=ROOT/'multiframe_projection_v1';out.mkdir(exist_ok=False)
    frames=[0,11,23]
    gate=json.loads((ROOT/'shape_view_gate_v1/report.json').read_text())
    assert all(i in gate['candidate_frames'] for i in frames)
    meshpath=ROOT/'mesh_frame0/predicted_mesh.ply';digest=sha(meshpath)
    mesh=trimesh.load(meshpath,process=False);vertices=np.array(mesh.vertices)-mesh.bounds.mean(axis=0)
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text())
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',21)
    board=Image.new('RGB',(1440,1570),'#142331');d=ImageDraw.Draw(board);rows=[]
    for j,i in enumerate(frames):
        p=ROOT/'input'/f'{i:06d}.png';assert sha(p)==manifest['frames'][i]['input_sha256']
        im=Image.open(p).convert('RGB')
        a=np.array(Image.open(ROOT/'sam2_track_v1/masks'/p.name))>0
        b=np.array(Image.open(ROOT/'sam2_reverse_v1/masks'/p.name))>0
        # Fit the forward prediction. Reverse output is only a disagreement check,
        # not an independent ground-truth evaluation.
        ys,xs=np.where(a);center=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2]);size=int(np.ceil(max(np.ptp(xs)+1,np.ptp(ys)+1)*1.5))
        lo=np.floor(center-size/2).astype(int);crop=tuple(map(int,np.r_[lo,lo+size]));side=128
        target=np.array(Image.fromarray(a).crop(crop).resize((side,side),Image.Resampling.NEAREST))>0
        started=time.monotonic();params,stats=fit(vertices,target)
        uv=project(vertices,params);exact=raster(uv,side,mesh.faces)
        stats['triangle_iou_128']=iou(exact,target)
        fulluv=uv*size/side+lo;full=np.zeros(a.shape,np.uint8)
        for tri in np.round(fulluv).astype(np.int32)[mesh.faces]:cv2.fillConvexPoly(full,tri,1)
        full=full>0;stats['forward_mask_iou']=iou(full,a);stats['reverse_mask_iou']=iou(full,b)
        overlay=np.array(im)
        for mask,color in [(a,[0,255,100]),(full,[255,165,30])]:
            contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,color,2)
        y=j*500+45
        d.text((15,y-33),f'帧{i} 原RGB；同一固定网格，分别调整投影',font=font,fill='white')
        d.text((495,y-33),'绿：视频预测轮廓；橙：网格投影',font=font,fill='white')
        d.text((975,y-33),f'投影重合率 {stats["forward_mask_iou"]:.3f}',font=font,fill='#ffdf91')
        for col,image in enumerate([im,Image.fromarray(overlay),Image.fromarray((full*255).astype(np.uint8)).convert('RGB')]):
            board.paste(ImageOps.contain(image.crop(crop),(465,450)),(col*480+8,y))
        row=dict(frame=i,parameters=params.tolist(),parameter_order=['rx','ry','rz','pixel_scale','u','v'],crop=list(crop),
                 seconds=time.monotonic()-started,**stats);rows.append(row);print(json.dumps(row),flush=True)
    d.text((15,1515),'对预测轮廓的拟合，不是三维准确率；独立视角与简化相机不能验证真实厚度、背面或接触。',font=font,fill='#ffdf91')
    board.save(out/'comparison.jpg',quality=94)
    result=dict(gt_inputs_used=False,network_training=False,geometry_optimization=True,mesh_changed=False,
                mesh_sha256=digest,uses_future_frames_for_candidate_screen=True,frame_selection='first/middle/last of 0-23 gate: fixed 0,11,23 before fits',
                camera='independent orthographic approximation per frame, not calibrated',metric_scale_known=False,
                source_mesh_rejected_for_contact=True,geometry_approved=False,results=rows,
                limitations=['Fit uses predicted masks, not ground truth.','No temporal camera or pose constraint.',
                             'Convex-hull objective; final triangle union separately checked.',
                             'Finite search can fail; low overlap alone does not isolate the cause.'])
    assert sha(meshpath)==digest
    (out/'report.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
