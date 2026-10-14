"""Engineering grasp with a network-generated mesh; explicit scale/pose assumptions."""
from pathlib import Path
import json
import numpy as np
import cv2,trimesh
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.instantmesh_run import sha
from perception.grasp_shape_projection import fit,project
from perception.rgb_grasp_case import validate_case
BASE=Path('artifacts/rgb_only/contact_cylinder_v1')
OUT=BASE/'instantmesh_grasp_case_v2'
def main():
    OUT.mkdir(exist_ok=False)
    source=BASE/'instantmesh_direct_v2';pred=json.loads((source/'report.json').read_text())['results'][0]
    rawpath=source/Path(pred['source']['image']).stem/'mesh.ply'
    assert sha(rawpath)==pred['mesh_sha256'] and pred['gt_used'] is False
    projections=json.loads((source/'projection_normalized.json').read_text())
    assert min(r['native_iou'] for r in projections['results'])>=.80
    raw=trimesh.load(rawpath,process=False);components=raw.split(only_watertight=False)
    mesh=max(components,key=lambda m:m.area).copy()
    retained=float(mesh.area/raw.area)
    gate=dict(main_component_surface_fraction=retained,watertight=bool(mesh.is_watertight),positive_volume=bool(mesh.volume>0),projection_iou_min=min(r['native_iou'] for r in projections['results']),allowed_scope='engineering simulation only; not accurate real geometry/contact',source_sha256=sha(rawpath))
    (OUT/'geometry_gate.json').write_text(json.dumps(gate,indent=2))
    assert retained>.95 and mesh.is_watertight and mesh.volume>0
    # Only rigid origin translation and uniform normalization; no shape template.
    origin=mesh.bounds.mean(0);height=float(mesh.extents[2]);mesh.vertices=(mesh.vertices-origin)/height
    fullmesh=mesh.copy()
    assert mesh.is_watertight and mesh.volume>0
    mesh.export(OUT/'predicted_body_normalized.ply')
    # Retain the previous fixed development contact frame/crop for execution comparability.
    fi=75;hp=BASE/'hawor_native_crop'/f'{fi:06d}_predicted_mesh.npz'
    handreport=json.loads((hp.parent/'report.json').read_text());assert handreport['gt_inputs_used'] is False
    z=np.load(hp,allow_pickle=False);ix=np.flatnonzero(z['right']==1);assert len(ix)==1
    hand=z['vertices'][ix[0]]+z['camera_translation'][ix[0]]
    rgbpath=BASE/'input'/f'{fi:06d}.png';im=Image.open(rgbpath).convert('RGB')
    manifest=json.loads((BASE/'input/rgb_manifest.json').read_text());assert sha(rgbpath)==manifest['frames'][fi]['input_sha256']
    maskpath=BASE/'sam2_automatic_v1/masks'/rgbpath.name;mask=np.array(Image.open(maskpath))>0
    ys,xs=np.where(mask);c=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2]);size=int(max(np.ptp(xs)+1,np.ptp(ys)+1)*1.5);lo=np.floor(c-size/2).astype(int);crop=tuple(map(int,np.r_[lo,lo+size]))
    target=np.array(Image.fromarray(mask).crop(crop).resize((128,128),Image.Resampling.NEAREST))>0
    q,stats=fit(mesh.convex_hull.vertices,target);R=Rotation.from_euler('xyz',q[:3]).as_matrix()
    focal=float(z['focal_length']);depth=float(np.median(hand[:,2]));pixelscale=q[3]*size/128;scale=pixelscale*depth/focal
    center_pixel=q[4:6]*size/128+lo;t=np.r_[(center_pixel-np.array(im.size)/2)*depth/focal,depth]
    local=(hand-t)@R/scale;tips=local[[745,317]]
    closing=tips[1]-tips[0];closing[2]=0
    if np.linalg.norm(closing)<1e-5:raise ValueError('Degenerate hand constraint')
    closing/=np.linalg.norm(closing);h=float(np.clip(tips[:,2].mean(),-.2,.2));center=np.array([0.,0.,h])
    segments=trimesh.intersections.mesh_plane(mesh,plane_normal=[0,0,1],plane_origin=center)
    normal=np.array([-closing[1],closing[0],0.]);signed=segments@normal
    cross=(signed[:,0]*signed[:,1]<=0)&(np.abs(signed[:,0]-signed[:,1])>1e-10)
    seg=segments[cross];s=signed[cross];alpha=s[:,0]/(s[:,0]-s[:,1]);points=seg[:,0]+alpha[:,None]*(seg[:,1]-seg[:,0])
    coord=points@closing
    if len(coord)<2:raise ValueError('No opposed body surface intersections')
    contacts=center+np.array([coord.min(),coord.max()])[:,None]*closing
    center=contacts.mean(0);approach=np.array([0,0,-1.]);robotR=np.column_stack([np.cross(closing,approach),closing,approach])
    assumed_height=.08;width=float(np.ptp(coord)*assumed_height)
    assert width+.005<.085
    near,gaps,_=trimesh.proximity.closest_point_naive(mesh,tips)
    geometry=OUT/'predicted_body_normalized.ply'
    np.savez_compressed(OUT/'mapping.npz',hand_camera=hand,hand_object=local,human_tips_object=tips,robot_contacts_object=contacts,object_rotation=R,object_translation=t,object_scale=scale)
    def src(p):return dict(path=str(p),sha256=sha(p))
    case=dict(protocol='RGB_TO_ISAAC_BODY_PROXY_V1',gt_inputs_used=False,network_finetuned=False,case='automatic_generated_mesh_engineering',human_reference_frame=fi,
        geometry=dict(path=str(geometry),sha256=sha(geometry),model_generated=True,type='InstantMesh neural shape; unchanged largest component; no cylinder template',normalization_height_raw=height,source_raw_mesh_sha256=sha(rawpath),retained_surface_fraction=retained,full_faces=len(fullmesh.faces),simulation_faces=len(mesh.faces)),
        sources=[src(rawpath),src(hp),src(rgbpath),src(maskpath),src(OUT/'geometry_gate.json')],
        adaptation=dict(manual_development_frame_and_hand=True,reference='same previously fixed frame75 right-hand author-crop prediction; not automatic full-video contact selection',object_selection='first automatic appearance-ranked candidate; no manual category/geometry',depth='predicted hand median; uncertain same-depth anchor',camera='orthographic pose fit + assumed pinhole focal from hand pipeline',grasp='thumb-index direction horizontal projection; height clipped central40%; mesh-plane intersections; top-down task rule',trajectory='virtual task-level path, not demonstrated world motion'),
        contact_diagnostics=dict(true_contacts_verified=False,fingertip_gaps_object_height_units=gaps.tolist(),silhouette_hull_iou_not_accuracy=stats['hull_iou'],optimizer_success=stats['solver_success']),
        grasp=dict(center_object_height_units=center.tolist(),contacts_object_height_units=contacts.tolist(),rotation_object_from_hand=robotR.tolist(),opening_m=.085,body_width_at_grasp_m=width,close_command_m=0.),
        simulation=dict(assumed_object_height_m=assumed_height,physical_size_measured=False,initial_object_center_world_m=[.50,0.,assumed_height/2+.02],mass_kg=.10,static_friction=.9,dynamic_friction=.7,parameters_measured_from_real_object=False,world_placement='chosen virtual placement; NOT RGB world recovery',feedback='privileged settled simulator placement',collision='convex hull approximation of predicted mesh; concavities not represented'),
        predeclared_acceptance=dict(hold_min_object_bottom_m=.04,hold_max_relative_drift_m=.015,after_release_max_bottom_m=.015,release_min_drop_m=.04,release_min_pad_gap_extra_m=.005),residual_enabled=False,final_goal_complete=False)
    (OUT/'case.json').write_text(json.dumps(case,indent=2));validate_case(OUT/'case.json')
    from perception.mint_rgb_review import overlay
    K=np.array([[focal,0,im.width/2],[0,focal,im.height/2],[0,0,1.]])
    arr=np.asarray(overlay(im,hand[None],z['faces'],K)).copy();uv=project(mesh.vertices,q)*size/128+lo
    cv2.polylines(arr,[cv2.convexHull(np.round(uv).astype(np.int32))],True,(255,165,30),2)
    robotuv=project(contacts,q)*size/128+lo
    for p in robotuv.astype(int):cv2.circle(arr,tuple(p),7,(0,255,80),-1)
    board=Image.new('RGB',(1300,800),'#142331');font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    region=(max(0,crop[0]-80),max(0,crop[1]-80),crop[2]+100,crop[3]+100)
    for j,pic in enumerate([im,Image.fromarray(arr)]):board.paste(ImageOps.contain(pic.crop(region),(630,630)),(j*650+10,55))
    d=ImageDraw.Draw(board);d.text((12,10),'RGB → 预测人手 + 模型生成物体 → 任务级夹持约束',font=font,fill='white')
    d.text((12,705),f'无人工圆柱；仿真假设高8cm，拟夹持宽度{width*1000:.1f}mm；绿色点来自网格截面',font=font,fill='#ffd18a')
    d.text((12,752),'仍有手深度锚点、固定开发帧、顶部接近和虚拟搬运假设；不是已验证真实接触',font=font,fill='#ffd18a')
    board.save(OUT/'mapping.jpg',quality=94)
    print('CASE_READY',json.dumps(case['grasp']),flush=True)
if __name__=='__main__':main()
