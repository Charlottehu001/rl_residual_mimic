"""Single frozen-frame depth ambiguity test; body proxy, no contact assertion."""
import json
import numpy as np
import trimesh
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from perception.contact_hawor_bridge import OUT,EVAL,sha
from perception.cup_body_proxy import CASE,FONT,fit,camera_geometry,project
from perception.cup_pose_sequence import fit_pose

def main():
    dest=OUT/'depth_audit';dest.mkdir(exist_ok=False)
    hr=json.loads((OUT/'hand_report.json').read_text());assert hr['gt_inputs_used'] is False
    hand=np.load(OUT/'hand_camera.npz');assert hand['present'][49]
    hv=hand['vertices'][49];K=hand['K'];hf=hand['faces']
    radius=float(np.sqrt(np.mean(np.sum((hv-hv.mean(0))**2,axis=1))))
    # New camera assumption -> refit reference silhouette, not reuse old scale/pose.
    ref=CASE/'empty_cup_segmentation';rr=json.loads((ref/'report.json').read_text());assert rr['gt_inputs_used'] is False
    row=next(r for r in rr['frames'] if r['image']=='000100.png');mp=ref/'000100_mask.png';assert sha(mp)==row['mask_sha256']
    best,attempts=fit(np.array(Image.open(mp))>0,K);radii=best['parameters'][:2]
    mask=np.array(Image.open(CASE/'first50_segmentation/000049_mask.png'))>0
    q,iou,success=fit_pose(mask,K,radii,np.array(best['parameters'][2:]));params=[*radii,*q]
    depth=float(np.median(hv[:,2]));tip_ids=[745,317,444,556,673];tips=hv[tip_ids]
    cases=[];geometry=[];projections=[]
    for factor in [.75,1.,1.25]:
        v,f,R,t,s=camera_geometry(params,depth*factor,K)
        near,dist,_=trimesh.proximity.closest_point_naive(trimesh.Trimesh(v,f,process=False),tips)
        projections.append(project(v,K));geometry.append((v,f,near))
        cases.append(dict(object_depth_factor=factor,assumed_object_height_in_hand_model_units=float(s),
                          tip_gap_hand_radii=(dist/radius).tolist(),nearest_point_definition='closest body-proxy triangle, not contact',
                          minimum_tip_gap_hand_radii=float(dist.min()/radius)))
    delta=max(float(np.max(np.abs(x-projections[1]))) for x in projections)
    assert delta<1e-8
    # Centered/scaled for rendering only; plot all hypotheses on identical axes.
    center=hv.mean(0);allpts=np.concatenate([hv]+[v for v,_,_ in geometry]);scaled=(allpts-center)/radius
    low=scaled.min(0);high=scaled.max(0);mid=(low+high)/2;extent=float((high-low).max())*.55
    fig=plt.figure(figsize=(15,5),dpi=100)
    for j,(case,(v,f,near)) in enumerate(zip(cases,geometry)):
        ax=fig.add_subplot(1,3,j+1,projection='3d')
        h=(hv-center)/radius;o=(v-center)/radius;tp=(tips-center)/radius;npnt=(near-center)/radius
        ax.add_collection3d(Poly3DCollection(h[hf],facecolor='#e7ad78',alpha=.13,linewidths=0))
        ax.add_collection3d(Poly3DCollection(o[f],facecolor='#58bbe6',alpha=.35,linewidths=0))
        ax.scatter(*tp.T,color='#e44932',s=30)
        for a,b in zip(tp,npnt):ax.plot(*np.stack([a,b]).T,color='#e44932',lw=2)
        for k,setter in enumerate([ax.set_xlim,ax.set_ylim,ax.set_zlim]):setter(mid[k]-extent,mid[k]+extent)
        ax.set_box_aspect([1,1,1]);ax.view_init(elev=18,azim=-15);ax.set_axis_off()
        ax.set_title(f"Depth x{case['object_depth_factor']} | min gap {case['minimum_tip_gap_hand_radii']:.2f} hand radii")
    fig.tight_layout();fig.canvas.draw();arr=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();plt.close(fig)
    board=Image.new('RGB',(1500,740),'#14202e');board.paste(Image.fromarray(arr),(0,130));d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,24)
    d.text((15,15),'同一个画面轮廓，可以对应不同的三维手物间距',font=font,fill='white')
    d.text((15,58),'橙：同一份预测手；蓝：杯身近似；红：五指尖到近似表面的最短连线（不是接触）',font=font,fill='white')
    d.text((15,650),f'三种物体投影最大差 {delta:.2e} 像素；尺寸随深度一起变，照片无法区分这些假设。',font=font,fill='#ffe099')
    d.text((15,690),'不含杯把、空腔、内容物；手投影偏差仍未解决。不产生机器人命令。',font=font,fill='#ffe099')
    board.save(dest/'depth_ambiguity.jpg',quality=95)
    report=dict(gt_inputs_used=False,network_finetuned=False,target_geometry_optimization=True,
        frame=49,reference_frame=100,future_reference_used=True,shape_assumption='circular solid frustum body only; not whole mug',
        camera_assumption=hr['camera'],hand_sha256=sha(OUT/'hand_camera.npz'),reference_mask_sha256=sha(mp),
        frame_mask_sha256=sha(CASE/'first50_segmentation/000049_mask.png'),best_shape_fit=best,fit_attempts=attempts,
        frame_projection_fit=q.tolist(),predicted_mask_iou=iou,solver_success=success,hand_radius=radius,
        depth_anchor='median predicted hand vertex depth at preselected frame49; NOT measured object depth',
        hypotheses=cases,max_projection_difference_pixels=delta,contact_verified=False,robot_commands=False,
        decision='DO_NOT_RETARGET: hand reprojection visibly wrong, missing handle geometry, depth/scale unobservable from this single view')
    (dest/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
