"""Predictive hand/mesh registration and gated engineering cases, no GT inputs."""
import json
from pathlib import Path
import cv2,numpy as np,trimesh
from PIL import Image,ImageDraw,ImageFont,ImageOps
from scipy.spatial.transform import Rotation
from perception.dev_round1 import ROOT,DEV,validate
from perception.dev_round1_depth import FRAMES
from perception.dev_identity_pipeline import sha,dump,FONT
from perception.grasp_shape_projection import fit,project,raster,iou

def plane(points):
    if len(points)<100:raise ValueError('insufficient_plane_points')
    rng=np.random.default_rng(0)
    if len(points)>5000:points=points[rng.choice(len(points),5000,replace=False)]
    threshold=max(.008,.01*np.median(np.linalg.norm(points,axis=1)));best=np.zeros(len(points),bool)
    for _ in range(200):
        q=points[rng.choice(len(points),3,replace=False)];n=np.cross(q[1]-q[0],q[2]-q[0]);norm=np.linalg.norm(n)
        if norm<1e-8:continue
        n/=norm;good=np.abs((points-q[0])@n)<threshold
        if good.sum()>best.sum():best=good
    if best.mean()<.5:raise ValueError('no_dominant_support_plane')
    p=points[best];center=p.mean(0);n=np.linalg.svd(p-center,full_matrices=False)[2][-1]
    if n@center>0:n=-n
    x=np.array([1.,0,0]);x-=n*(n@x);x/=np.linalg.norm(x);y=np.cross(n,x)
    return np.column_stack([x,y,n]),dict(inliers=int(best.sum()),fraction=float(best.mean()),median_residual_m=float(np.median(np.abs((p-center)@n))),center_camera=center.tolist(),normal_camera=n.tolist())

def select_anchor(case,masks,handfolder):
    choices=[]
    for f in FRAMES:
        mask=masks[f];hp=handfolder/f'{f:06d}_predicted_mesh.npz'
        if not hp.exists() or mask.sum()<30 or mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():continue
        z=np.load(hp);distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)
        for k,hand in enumerate(z['vertices']+z['camera_translation'][:,None,:]):
            uv=hand[[745,317],:2]/hand[[745,317],2:]*float(z['focal_length'])+480
            pix=np.round(uv*352/960).astype(int)
            if (pix<0).any() or (pix>=352).any():continue
            score=float(distance[pix[:,1],pix[:,0]].sum()/np.sqrt(mask.sum()))
            choices.append((score,f,k))
    if not choices:raise ValueError('no_valid_hand_object_anchor')
    return min(choices)

def containment_masks(a,b):
    area=a.sum((1,2));barea=b.sum((1,2));joint=(area>0)&(barea>0)
    if joint.sum()<5:return False
    coverage=(a&b).sum((1,2))[joint]/area[joint];ratio=area[joint]/barea[joint]
    return bool(((coverage>.9)&(ratio<.65)).mean()>=.8)

def make(entry,record):
    d=entry['development'];clip=d['clip'];track=d['track'];case=DEV/clip;dest=ROOT/'cases'/Path(entry['image']).stem;dest.mkdir(parents=True,exist_ok=False)
    ir=json.loads((case/'identity_tracks/report.json').read_text());handfolder=Path(ir['same_rgb_hand_provenance']['hand_report']).parent;masks=np.load(case/'identity_tracks'/f'track_{track:02d}.npz')['masks']
    group_masks=[np.load(case/'identity_tracks'/f'track_{g[0]:02d}.npz')['masks'] for g in ir['temporal_hypothesis_groups']]
    reasons=[];part_of=[gi for gi,m in enumerate(group_masks) if gi!=d['group'] and containment_masks(masks,m)]
    if part_of:reasons.append('likely_contained_part')
    tr=ir['tracks'][track];overlap=[max([h['mask_fraction_inside_hand_box'] or 0 for h in f['hand_candidates']]+[0]) for f in tr['frames'] if f['area']]
    hand_overlap=float(np.median(overlap)) if overlap else 0
    if hand_overlap>.8:reasons.append('likely_human_region')
    rawpath=ROOT/'meshes_completed'/Path(entry['image']).stem/'mesh.ply';assert sha(rawpath)==record['mesh_sha256']
    raw=trimesh.load(rawpath,process=False);parts=raw.split(only_watertight=False);mesh=max(parts,key=lambda m:m.area).copy();retained=mesh.area/raw.area
    spans=np.ptp((mesh.vertices-mesh.vertices.mean(0))@np.linalg.svd(mesh.vertices-mesh.vertices.mean(0),full_matrices=False)[2].T,axis=0)
    if retained<.95:reasons.append('fragmented_mesh')
    if not mesh.is_watertight or mesh.volume<=0:reasons.append('invalid_closed_volume')
    if spans.min()/spans.max()<.1:reasons.append('thin_geometry')
    row=dict(id=dest.name,clip=clip,group=d['group'],track=track,retained_surface_fraction=float(retained),watertight=bool(mesh.is_watertight),principal_spans=spans.tolist(),hand_overlap_median=hand_overlap,contained_in_groups=part_of,reasons=reasons,full_object_certified=False,true_contact_verified=False,gt_used=False)
    dump(dest/'screen.json',row)
    score,f,k=select_anchor(case,masks,handfolder);row.update(anchor_frame=f,hand_index=k,hand_proximity_score=score)
    if score>2:reasons.append('weak_hand_object_proximity')
    z=np.load(ROOT/'depth'/clip/f'{f:06d}.npz');points=z['points'];valid=z['mask']&np.isfinite(points).all(-1);mask=cv2.resize(masks[f].astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST)>0
    ys,xs=np.where(mask);center=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2]);size=int(np.ceil(max(np.ptp(xs)+1,np.ptp(ys)+1)*1.5));lo=np.floor(center-size/2).astype(int);crop=tuple(map(int,np.r_[lo,lo+size]));target=np.array(Image.fromarray(mask).crop(crop).resize((128,128),Image.Resampling.NEAREST))>0
    origin=mesh.bounds.mean(0);extent=mesh.extents.max();mesh.vertices=(mesh.vertices-origin)/extent
    q,stats=fit(mesh.convex_hull.vertices,target);R=Rotation.from_euler('xyz',q[:3]).as_matrix();exact=raster(project(mesh.vertices,q),128,mesh.faces);projection_iou=iou(exact,target)
    if projection_iou<.7:reasons.append('low_mesh_silhouette_agreement')
    K=z['intrinsics'].copy();K[:2]*=512
    objectpoints=points[mask&valid]
    if len(objectpoints)<20:raise ValueError('no_predicted_object_depth')
    depth=float(np.median(objectpoints[:,2]));scale=float(q[3]*size/128*depth/np.mean([K[0,0],K[1,1]]));centerpix=q[4:6]*size/128+lo;t=np.r_[(centerpix-K[:2,2])*depth/np.array([K[0,0],K[1,1]]),depth]
    ring=(cv2.dilate(mask.astype(np.uint8),np.ones((61,61),np.uint8))>0)&~(cv2.dilate(mask.astype(np.uint8),np.ones((11,11),np.uint8))>0)&valid
    for m in group_masks:ring&=~(cv2.resize(m[f].astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST)>0)
    loc=json.loads((case/'locator/report.json').read_text())
    for h in loc['frames'][f]['hands']:
        b=np.array(h['predicted_box'])*512/960;low=np.maximum(b[:2].astype(int)-5,0);hi=np.minimum(b[2:].astype(int)+5,512);ring[low[1]:hi[1],low[0]:hi[0]]=False
    basis,plane_report=plane(points[ring]);cam_vertices=mesh.vertices@R.T*scale;table_vertices=cam_vertices@basis;mesh.vertices=table_vertices
    origin2=mesh.bounds.mean(0);mesh.vertices-=origin2;height=float(mesh.extents[2]);mesh.vertices/=height
    hp=handfolder/f'{f:06d}_predicted_mesh.npz';hz=np.load(hp);hand=hz['vertices'][k]+hz['camera_translation'][k];uv=hand[:,:2]/hand[:,2:]*float(hz['focal_length'])+480
    # Preserve the original hand's image evidence; anchor depth to a separate RGB geometry prediction.
    uv512=uv*512/960;pix=np.clip(np.round(uv512).astype(int),0,511);good=valid[pix[:,1],pix[:,0]];hzvals=points[pix[good,1],pix[good,0],2]
    if len(hzvals)<30:raise ValueError('hand_depth_unavailable')
    handdepth=float(np.median(hzvals));factor=handdepth/np.median(hand[:,2]);newz=hand[:,2]*factor;handcam=np.column_stack([(uv512[:,0]-K[0,2])/K[0,0]*newz,(uv512[:,1]-K[1,2])/K[1,1]*newz,newz]);handlocal=((handcam-t)@basis-origin2)/height
    tips=handlocal[[745,317]];closing=tips[1]-tips[0];closing[2]=0
    if np.linalg.norm(closing)<1e-6:raise ValueError('degenerate_hand_direction')
    closing/=np.linalg.norm(closing);h=float(np.clip(tips[:,2].mean(),-.2,.2));center=np.array([0.,0.,h]);segments=trimesh.intersections.mesh_plane(mesh,[0,0,1],center);normal=np.array([-closing[1],closing[0],0]);signed=segments@normal;cross=(signed[:,0]*signed[:,1]<=0)&(np.abs(signed[:,0]-signed[:,1])>1e-10);seg=segments[cross];s=signed[cross]
    if len(seg)<2:raise ValueError('no_opposed_mesh_intersections')
    alpha=s[:,0]/(s[:,0]-s[:,1]);coord=(seg[:,0]+alpha[:,None]*(seg[:,1]-seg[:,0]))@closing;contacts=center+np.array([coord.min(),coord.max()])[:,None]*closing;center=contacts.mean(0);width=float(np.ptp(coord)*height)
    if width>.08:reasons.append('wider_than_gripper')
    if height<.02 or height>.25:reasons.append('predicted_size_outside_engineering_envelope')
    motion=json.loads((ROOT/'motion'/(clip+'.json')).read_text());anchor=next(r for r in motion['frames'] if r['frame']==f);observations=[(r,next(o for o in r['objects'] if o['group']==d['group'])) for r in motion['frames'] if r['segment']==anchor['segment'] and any(o['group']==d['group'] and o['valid'] for o in r['objects'])]
    if len(observations)<5:raise ValueError('insufficient_connected_object_motion')
    delta_ref=np.array(observations[-1][1]['visible_surface_center_reference'])-observations[0][1]['visible_surface_center_reference'];delta_cam=np.linalg.solve(np.array(anchor['camera_to_segment_reference'])[:3,:3],delta_ref);delta=delta_cam@basis;original_delta=delta.copy();delta[2]=0
    if np.linalg.norm(delta[:2])<.01:reasons.append('no_resolved_transfer')
    if np.linalg.norm(delta[:2])>.3:reasons.append('transfer_exceeds_workspace')
    if motion['segments']>1:reasons.append('disconnected_camera_motion')
    geometry=dest/'predicted_body_normalized.ply';mesh.export(geometry);approach=np.array([0.,0.,-1.]);robotR=np.column_stack([np.cross(closing,approach),closing,approach]);np.savez_compressed(dest/'mapping.npz',hand_camera=handcam,hand_object=handlocal,object_camera_rotation=R,object_camera_translation=t,object_scale=scale,table_basis_camera=basis,robot_contacts_object=contacts,source_tip_pixels=uv[[745,317]])
    row.update(projection_iou=projection_iou,predicted_height_m=height,grasp_width_m=width,place_displacement_world_m=delta.tolist(),predicted_original_displacement_m=original_delta.tolist(),support_plane=plane_report,engineering_case_ready=not reasons)
    def src(p):return dict(path=str(p),sha256=sha(p))
    execution=dict(protocol='RGB_TO_ISAAC_BODY_PROXY_V1',gt_inputs_used=False,network_finetuned=False,case=dest.name,human_reference_frame=f,geometry=dict(path=str(geometry),sha256=sha(geometry),model_generated=True,type='InstantMesh unchanged largest connected surface, similarity transformed only',retained_surface_fraction=float(retained)),sources=[src(rawpath),src(hp),src(ROOT/'depth'/clip/f'{f:06d}.npz'),src(ROOT/'motion'/(clip+'.json')),src(dest/'mapping.npz')],adaptation=dict(frame_selection='minimum normalized predicted fingertip-to-mask distance over fixed 31 frames and either predicted hand',mesh_pose='single-image orthographic silhouette fit; depth and focal from MoGe2',hand_registration='depth-anchored reprojection; not a rigid correction nor verified contact',grasp='thumb-index horizontal direction, central40% height, opposed mesh section, top-down controller',object_motion='visible-surface centroid displacement after background Sim3; not true rigid 6D pose'),grasp=dict(center_object_height_units=center.tolist(),contacts_object_height_units=contacts.tolist(),rotation_object_from_hand=robotR.tolist(),opening_m=.085,body_width_at_grasp_m=width,close_command_m=0.),simulation=dict(assumed_object_height_m=height,physical_size_measured=False,initial_object_center_world_m=[.5,0,height/2+.02],planned_rest_center_world_m=[.5,0,height/2],initial_object_rotation_wxyz=[1.,0,0,0],mass_kg=.1,static_friction=.9,dynamic_friction=.7,parameters_measured_from_real_object=False,world_placement='virtual tabletop layout; scale predicted, not measured',feedback='robot only for control; no settled object pose feedback',collision='convex hull of predicted largest component'),motion=dict(place_displacement_world_m=delta.tolist(),source_camera_motion_segment=anchor['segment'],source_frames=[observations[0][0]['frame'],observations[-1][0]['frame']],human_full_pick_place_confirmed=False),predeclared_acceptance=dict(hold_min_object_bottom_m=.04,hold_max_relative_drift_m=.015,after_release_max_bottom_m=.015,release_min_drop_m=.04,release_min_pad_gap_extra_m=.005),engineering_execution_allowed=not reasons,strict_rgb_zero_shot_goal_complete=False,residual_enabled=False)
    dump(dest/'case.json',execution);dump(dest/'report.json',row)
    rgb=Image.open(case/'input'/f'{f:06d}.png').convert('RGB').resize((512,512));arr=np.array(rgb);poly=project((raw.vertices-origin)/extent,q)*size/128+lo
    cv2.polylines(arr,[cv2.convexHull(np.round(poly).astype(np.int32))],True,(255,180,30),2)
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(0,240,140),2)
    for p in np.round(uv512[[745,317]]).astype(int):cv2.circle(arr,tuple(p),5,(0,180,255),-1)
    board=Image.new('RGB',(1200,700),'#142231');font=ImageFont.truetype(FONT,20);board.paste(rgb,(10,50));board.paste(Image.fromarray(arr),(620,50));draw=ImageDraw.Draw(board);draw.text((10,10),f'{clip} / 组{d["group"]} / 自动选帧{f}：RGB → 手部线索 + 固定网格投影',font=font,fill='white');draw.text((10,575),f'预测高 {height*1000:.1f}mm / 夹持宽 {width*1000:.1f}mm / 轮廓重合 {projection_iou:.3f}',font=font,fill='white');draw.text((10,610),'预测尺度、支持平面与运动均未经真值认证；工程门槛：'+('通过' if not reasons else '未通过'),font=font,fill='#ffcf8a');board.save(dest/'mapping.jpg',quality=93)
    return row

def main():
    entries=validate(ROOT/'inputs');records=json.loads((ROOT/'meshes_completed/report.json').read_text())['results'];rows=[]
    dump(ROOT/'case_protocol.json',dict(created_before_case_fits=True,implementation_sha256=sha(__file__),gt_used=False,frame_rule='minimum fingertip-mask distance on fixed31frames',scale='MoGe2 point-map predicted scale',plane='local background RANSAC',motion='same-segment first-to-last visible-surface median, projected to predicted support plane',notes='All thresholds global engineering heuristics. Development only, not blind evaluation. No geometry resampling after results.'))
    for e,r in zip(entries,records):
        assert e['image']==r['source']['image']
        dest=ROOT/'cases'/Path(e['image']).stem
        if (dest/'report.json').exists():rows.append(json.loads((dest/'report.json').read_text()));continue
        try:row=make(e,r)
        except Exception as exc:
            row=dict(id=dest.name,clip=e['development']['clip'],engineering_case_ready=False,error=repr(exc),strict_goal_complete=False)
            dest.mkdir(parents=True,exist_ok=True);dump(dest/'report.json',row)
        rows.append(row);print('CASE',row['id'],row.get('engineering_case_ready'),row.get('reasons',row.get('error')),flush=True)
    dump(ROOT/'case_summary.json',dict(results=rows,engineering_ready=sum(r.get('engineering_case_ready',False) for r in rows),full_goal_completed=0))

if __name__=='__main__':main()
