"""Assumption-explicit cylinder task adaptation, not recovered true contacts."""
import json
from pathlib import Path
import numpy as np,cv2,trimesh
from scipy.optimize import differential_evolution
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.cup_body_proxy import camera_geometry,silhouette,project,FONT
from perception.contact_hawor_bridge import sha
from perception.rgb_grasp_case import validate_case

ROOT=Path.cwd();BASE=Path('artifacts/rgb_only/contact_cylinder_v1');OUT=BASE/'baseline_case_v1'

def main():
    OUT.mkdir(exist_ok=False);fi=75
    policy=dict(reference_frame=fi,manual_rgb_task_choice=True,gt_inputs_used=False,
        assumptions=['solid circular cylinder; lid rim omitted','assumed pinhole camera, no distortion calibration',
        'center depth anchored to predicted right-hand median depth','convex hull of visible predicted object mask used for pose fit; occlusion uncertain',
        'top-down body grasp rule, not exact human contact or wrist trajectory replay',
        'virtual size/mass/friction and placement are assumptions; settled simulator pose feedback allowed'])
    (OUT/'policy.json').write_text(json.dumps(policy,indent=2))
    ref=json.loads((BASE/'circular_proxy_v1/reference.json').read_text());r=ref['radius_per_height']
    hp=BASE/'hawor_native_crop'/f'{fi:06d}_predicted_mesh.npz'
    hr=json.loads((hp.parent/'report.json').read_text());assert hr['gt_inputs_used'] is False
    z=np.load(hp,allow_pickle=False);ix=np.flatnonzero(z['right']==1);assert len(ix)==1;i=ix[0]
    hand=z['vertices'][i]+z['camera_translation'][i]
    rgb=BASE/'input'/f'{fi:06d}.png';im=Image.open(rgb).convert('RGB')
    manifest=json.loads((BASE/'input/rgb_manifest.json').read_text());assert sha(rgb)==manifest['frames'][fi]['input_sha256']
    mp=BASE/'sam2_track_v1/masks'/rgb.name;mask=np.array(Image.open(mp))>0
    ys,xs=np.where(mask);center=np.array([xs.mean(),ys.mean()]);size=int(max(np.ptp(xs),np.ptp(ys))*1.5)
    lo=np.floor(center-size/2).astype(int);crop=list(map(int,np.r_[lo,lo+size]))
    target=np.array(Image.fromarray(mask).crop(crop).resize((128,128),Image.Resampling.NEAREST)).astype(np.uint8)
    points=cv2.findNonZero(target);cv2.fillConvexPoly(target,cv2.convexHull(points),1);target=target>0
    f=float(z['focal_length']);K=np.array([[f,0,im.width/2],[0,f,im.height/2],[0,0,1.]])
    height=np.ptp(ys)+1;width=np.ptp(xs)+1
    bounds=[(0,80),(-90,90),(.5*height,2*height),(center[0]-.3*width,center[0]+.3*width),(center[1]-.3*height,center[1]+.3*height)]
    def loss(q):
        p=silhouette(np.r_[r,r,q],K,crop,128)
        return 1-np.count_nonzero(p&target)/max(1,np.count_nonzero(p|target))
    fit=differential_evolution(loss,bounds,seed=13,popsize=8,maxiter=100,polish=False)
    p=np.r_[r,r,fit.x];depth=float(np.median(hand[:,2]));v,faces,R,t,scale=camera_geometry(p,depth,K)
    local=(hand-t)@R/scale;tips=local[[745,317]];closing=tips[1]-tips[0];closing[2]=0
    assert np.linalg.norm(closing)>1e-5;closing/=np.linalg.norm(closing)
    h=float(np.clip(tips[:,2].mean(),-.2,.2));center3=np.array([0,0,h]);contacts=np.array([center3-r*closing,center3+r*closing])
    approach=np.array([0,0,-1]);robotR=np.column_stack([np.cross(closing,approach),closing,approach])
    assert np.allclose(robotR.T@robotR,np.eye(3)) and np.linalg.det(robotR)>0
    geometry=BASE/'circular_proxy_v1/cylinder_assumed_normalized.ply';mesh=trimesh.load(geometry,process=False)
    near,gaps,_=trimesh.proximity.closest_point_naive(mesh,tips)
    np.savez_compressed(OUT/'mapping.npz',hand_camera=hand,hand_object=local,object_camera=v,object_faces=faces,
        K=K,object_rotation=R,object_translation=t,object_scale=scale,human_tips_object=tips,robot_contacts_object=contacts)
    def source(path):return dict(path=str(path),sha256=sha(path))
    case=dict(protocol='RGB_TO_ISAAC_BODY_PROXY_V1',gt_inputs_used=False,network_finetuned=False,
        case='cylinder_rgb_simplified',human_reference_frame=fi,
        geometry=dict(path=str(geometry),sha256=sha(geometry),type='RGB-fitted assumed solid cylinder',bottom_radius_per_height=r,top_radius_per_height=r),
        sources=[source(hp),source(rgb),source(mp),source(BASE/'circular_proxy_v1/reference.json'),source(OUT/'policy.json')],
        adaptation=policy,contact_diagnostics=dict(true_contacts_verified=False,fingertip_gaps_object_height_units=gaps.tolist(),
            silhouette_hull_iou_not_accuracy=1-float(fit.fun),optimizer_success=bool(fit.success),parameters=p.tolist()),
        grasp=dict(center_object_height_units=center3.tolist(),contacts_object_height_units=contacts.tolist(),rotation_object_from_hand=robotR.tolist(),
            opening_m=.085,body_width_at_grasp_m=2*r*.10,close_command_m=0.),
        simulation=dict(assumed_object_height_m=.10,physical_size_measured=False,initial_object_center_world_m=[.50,0,.07],
            mass_kg=.10,static_friction=.9,dynamic_friction=.7,parameters_measured_from_real_object=False,
            world_placement='chosen virtual placement, not RGB world recovery',feedback='privileged settled simulator object placement'),
        predeclared_acceptance=dict(hold_min_object_bottom_m=.04,hold_max_relative_drift_m=.015,after_release_max_bottom_m=.015,
            release_min_drop_m=.04,release_min_pad_gap_extra_m=.005),residual_enabled=False)
    (OUT/'case.json').write_text(json.dumps(case,indent=2));validate_case(OUT/'case.json')
    from perception.mint_rgb_review import overlay
    pic=overlay(im,hand[None],z['faces'],K);arr=np.array(pic);uv=project(v,K)
    cv2.polylines(arr,[cv2.convexHull(np.round(uv).astype(np.int32))],True,(255,170,30),3)
    contactcam=(contacts@R.T)*scale+t;uvc=project(contactcam,K).astype(int)
    for point in uvc:cv2.circle(arr,tuple(point),8,(0,255,90),-1)
    region=(int(xs.min())-100,int(ys.min())-100,int(xs.max())+180,int(ys.max())+180)
    board=Image.new('RGB',(1300,790),'#142331');d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,23)
    for col,pic in enumerate([im,Image.fromarray(arr)]):board.paste(ImageOps.contain(pic.crop(region),(630,610)),(col*650+10,55))
    d.text((15,12),'RGB → 预测手 + 圆柱假设 → 绿色任务级夹持点（非真实接触）',font=font,fill='white')
    d.text((15,680),f'仿真假设高10cm，直径{2*r*100:.1f}mm；深度锚定预测手，未恢复真实尺度',font=font,fill='#ffe099')
    d.text((15,725),'方向取预测拇指—食指；高度限于中段；从上向下接近是机器人规则',font=font,fill='#ffe099')
    board.save(OUT/'mapping.jpg',quality=94);print(json.dumps(case['grasp']),flush=True)

if __name__=='__main__':main()
