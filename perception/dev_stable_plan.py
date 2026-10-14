"""Geometry-stable tabletop planning from model outputs, before physics.

Stable pose is a virtual task arrangement, NOT recovered RGB initial 6D pose.
The mesh scale, hand direction and transport displacement come from predictions.
No simulator object state is available to this module.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np,trimesh
from PIL import Image,ImageDraw,ImageFont,ImageOps
from scipy.spatial.transform import Rotation
from scipy.optimize import differential_evolution,minimize
from perception.dev_success_round import ROOT,DEV,ROUND,CLIPS
from perception.dev_identity_pipeline import sha,dump,FONT
from perception.dev_round1_cases import select_anchor
from perception.grasp_shape_projection import fit,project,raster,iou

OUT=ROOT/'stable_plan_v1'

def fit_visible(vertices,target,valid):
    """Same bounded silhouette search, ignoring predicted hand occlusion pixels."""
    side=target.shape[0]
    if (target&valid).sum()<max(25,.25*target.sum()):raise ValueError('too_little_unoccluded_anchor_silhouette')
    bounds=[(-np.pi,np.pi)]*3+[(side*.4,side*1.4),(side*.25,side*.75),(side*.25,side*.75)]
    objective=lambda q:1-iou(raster(project(vertices,q),side)&valid,target&valid)
    de=differential_evolution(objective,bounds,seed=13,maxiter=90,popsize=8,tol=.0001,polish=False)
    local=minimize(objective,de.x,method='Powell',bounds=bounds,options={'maxiter':60,'xtol':.0001,'ftol':.00001});best=min([de,local],key=lambda r:r.fun)
    return best.x,dict(visible_hull_iou=1-float(best.fun),unoccluded_target_fraction=float((target&valid).sum()/target.sum()))

def reference_scale(mesh,entry,clip,dest):
    f=entry['source']['frame'];p=ROUND/'depth'/clip/f'{f:06d}.npz';z=np.load(p)
    rgba=Image.open(entry['development']['original_rgba']).convert('RGBA');mask=np.array(rgba.getchannel('A').resize((512,512),Image.Resampling.NEAREST))>0
    y,x=np.where(mask);mid=np.array([(x.min()+x.max())/2,(y.min()+y.max())/2]);side=int(np.ceil(max(np.ptp(x)+1,np.ptp(y)+1)*1.5));lo=np.floor(mid-side/2).astype(int)
    target=np.array(Image.fromarray(mask).crop(tuple(np.r_[lo,lo+side])).resize((128,128),Image.Resampling.NEAREST))>0
    q,stats=fit(mesh.convex_hull.vertices,target);overlap=iou(raster(project(mesh.vertices,q),128,mesh.faces),target)
    if overlap<.7:raise ValueError('clear_reference_projection_below_0.7')
    points=z['points'][mask&z['mask']];points=points[np.isfinite(points).all(1)]
    if len(points)<30:raise ValueError('insufficient_clear_reference_depth')
    K=z['intrinsics'].copy();K[:2]*=512;depth=float(np.median(points[:,2]));scale=float(q[3]*side/128*depth/np.mean([K[0,0],K[1,1]]))
    dump(dest/'reference_scale.json',dict(frame=f,depth_m=depth,scale=scale,projection_iou=overlap,parameters=q.tolist(),depth_path=str(p),depth_sha256=sha(p),rgba_sha256=sha(entry['development']['original_rgba']),physical_scale_verified=False))
    return scale

def stable_geometry(mesh):
    """Most probable quasi-static pose of predicted uniform-density convex hull."""
    hull=mesh.convex_hull
    poses,prob=hull.compute_stable_poses(sigma=0,n_samples=1,threshold=.005)
    if not len(poses):raise ValueError('no_mesh_stable_pose')
    idx=int(np.argmax(prob));T=poses[idx];result=mesh.copy();result.apply_transform(T)
    center=result.bounds.mean(0);result.vertices-=center
    return result,T,center,dict(selected=idx,probabilities=prob.tolist(),transforms=poses.tolist(),
        assumption='uniform-density predicted convex hull; highest-probability pose; not observed world pose')

def section_contacts(mesh,closing,point):
    seg=trimesh.intersections.mesh_plane(mesh,[0,0,1],point)
    normal=np.array([-closing[1],closing[0],0.]);s=(seg-point)@normal
    cross=(s[:,0]*s[:,1]<=0)&(np.abs(s[:,0]-s[:,1])>1e-10)
    seg=seg[cross];s=s[cross]
    if len(seg)<2:return None
    alpha=s[:,0]/(s[:,0]-s[:,1]);q=seg[:,0]+alpha[:,None]*(seg[:,1]-seg[:,0]);coord=(q-point)@closing
    return point+np.array([coord.min(),coord.max()])[:,None]*closing

def finger_sweep_clear(mesh,center,closing):
    """Conservative open-pad vertical sweep; fixed robot-sized sampling, no object template."""
    tri=mesh.triangles;a=tri[:,0];b=tri[:,1]-a;d=tri[:,2]-a;det=b[:,0]*d[:,1]-b[:,1]*d[:,0];valid=np.abs(det)>1e-12
    axis=np.array([-closing[1],closing[0],0.]);bottom=center[2]-.020
    for side in [-1,1]:
        for du in [-.008,0,.008]:
            for dv in [-.013,0,.013]:
                xy=(center+side*.051*closing+du*closing+dv*axis)[:2];w=xy-a[:,:2]
                u=np.divide(w[:,0]*d[:,1]-w[:,1]*d[:,0],det,out=np.zeros(len(det)),where=valid);v=np.divide(b[:,0]*w[:,1]-b[:,1]*w[:,0],det,out=np.zeros(len(det)),where=valid)
                hit=valid&(u>=0)&(v>=0)&(u+v<=1)
                if np.any(hit & (a[:,2]+u*b[:,2]+v*d[:,2]>bottom)):return False
    return True

def grasp_candidates(mesh,hand_direction,soft_direction=False,surface_contacts=False,robot_clearance=False,peripheral=False):
    """Bounded hand-direction neighborhood, collision-hull contacts, table clearance."""
    direction=np.array(hand_direction,float);direction[2]=0
    if np.linalg.norm(direction)<1e-6:raise ValueError('degenerate_hand_closing_direction')
    direction/=np.linalg.norm(direction);hull=mesh if surface_contacts else mesh.convex_hull;lo,hi=mesh.bounds
    options=[]
    angles=[0,-15,15,-30,30] if not soft_direction else [0,-15,15,-30,30,-45,45,-60,60,-75,75,90]
    for angle in angles:
        c=Rotation.from_euler('z',angle,degrees=True).apply(direction);axis=np.array([-c[1],c[0],0.])
        axial=hull.vertices@axis
        for frac in [.5,.65,.35,.8]:
            z=float(lo[2]+frac*(hi[2]-lo[2]))
            # Reference target at least 18mm above table; conservative geometry gate.
            if z-lo[2]<.018:continue
            for offset in ([0.,-.2,.2,-.4,.4] if peripheral else [0.,-.2,.2]):
                p=np.array([0.,0.,z])+offset*np.ptp(axial)*axis
                contacts=section_contacts(hull,c,p)
                if contacts is None:continue
                width=float(np.linalg.norm(contacts[1]-contacts[0]))
                if not .008<width<.078:continue
                _,_,tri=trimesh.proximity.closest_point_naive(hull,contacts)
                normals=hull.face_normals[tri]
                opposition=float(min(-normals[0]@c,normals[1]@c))
                if opposition<.75:continue
                center=contacts.mean(0)
                if robot_clearance and not finger_sweep_clear(mesh,center,c):continue
                # Prefer hand direction and a central, high-support grasp, not narrowest only.
                score=abs(angle)/30+.5*abs(frac-.5)+abs(offset)+.15*width/.078
                if robot_clearance:
                    score=.2*abs(angle)/90+2*np.linalg.norm((center-mesh.center_mass)[:2])/mesh.extents.max()+.2*abs(frac-.5)+.2*(1-opposition)+.1*width/.078
                options.append(dict(score=score,angle_deg=angle,height_fraction=frac,offset_fraction=offset,
                    width_m=width,normal_opposition_cosine=opposition,closing=c.tolist(),center=center.tolist(),contacts=contacts.tolist()))
    if not options:raise ValueError('no_hand_conditioned_collision_hull_grasp_in_robot_envelope')
    options.sort(key=lambda r:r['score']);return options

def source(p):return dict(path=str(p),sha256=sha(p))

def make(entry,record):
    clip=entry['development']['clip'];c=DEV/clip;dest=OUT/clip;dest.mkdir(exist_ok=False)
    action_path=c/'action_evidence/report.json';action=json.loads(action_path.read_text())
    if not action['manipulation_proxy_supported']:raise ValueError('no_rgb_hand_coupled_object_motion_support')
    ir=json.loads((c/'identity_tracks/report.json').read_text());handdir=Path(ir['same_rgb_hand_provenance']['hand_report']).parent
    masks=np.load(c/'identity_tracks/track_00.npz')['masks'];anchor_masks=masks
    if globals().get('VISIBLE_ANCHOR',False):
        anchor_masks=masks.copy();loc=json.loads((c/'locator/report.json').read_text())
        for fi,mask in enumerate(masks):
            clear=mask.copy()
            for hb in loc['frames'][fi]['hands']:
                b=np.array(hb['predicted_box'])*352/960;ll=np.clip(np.floor(b[:2]).astype(int),0,352);hh=np.clip(np.ceil(b[2:]).astype(int),0,352);clear[ll[1]:hh[1],ll[0]:hh[0]]=False
            if clear.sum()<max(25,.30*mask.sum()):anchor_masks[fi]=False
    score,f,k=select_anchor(c,anchor_masks,handdir)
    if score>2:raise ValueError('weak_hand_object_anchor')
    path=ROUND/'meshes_completed'/Path(entry['image']).stem/'mesh.ply';assert sha(path)==record['mesh_sha256']
    raw=trimesh.load(path,process=False);parts=raw.split(only_watertight=False);mesh=max(parts,key=lambda m:m.area).copy();retained=float(mesh.area/raw.area)
    if retained<.95 or not mesh.is_watertight or mesh.volume<=0:raise ValueError('mesh_not_single_dominant_closed_body')
    mesh.vertices=(mesh.vertices-mesh.bounds.mean(0))/mesh.extents.max()
    z=np.load(ROUND/'depth'/clip/f'{f:06d}.npz');mask=cv2.resize(masks[f].astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST)>0
    valid=z['mask']&np.isfinite(z['points']).all(-1);pts=z['points'][mask&valid]
    if len(pts)<30:raise ValueError('insufficient_object_depth')
    ys,xs=np.where(mask);mid=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2]);size=int(np.ceil(max(np.ptp(xs)+1,np.ptp(ys)+1)*1.5));low=np.floor(mid-size/2).astype(int)
    target=np.array(Image.fromarray(mask).crop(tuple(np.r_[low,low+size])).resize((128,128),Image.Resampling.NEAREST))>0
    unoccluded=np.ones_like(target)
    if globals().get('OCCLUSION_AWARE',False):
        full_valid=np.ones((512,512),np.uint8);loc=json.loads((c/'locator/report.json').read_text())
        for handbox in loc['frames'][f]['hands']:
            b=np.array(handbox['predicted_box'])*512/960;ll=np.clip(np.floor(b[:2]).astype(int),0,512);hh=np.clip(np.ceil(b[2:]).astype(int),0,512);full_valid[ll[1]:hh[1],ll[0]:hh[0]]=0
        unoccluded=np.array(Image.fromarray(full_valid).crop(tuple(np.r_[low,low+size])).resize((128,128),Image.Resampling.NEAREST))>0
        q,stats=fit_visible(mesh.convex_hull.vertices,target,unoccluded)
    else:q,stats=fit(mesh.convex_hull.vertices,target)
    R=Rotation.from_euler('xyz',q[:3]).as_matrix();overlap=iou(raster(project(mesh.vertices,q),128,mesh.faces)&unoccluded,target&unoccluded)
    if overlap<.7:raise ValueError('mesh_projection_below_0.7')
    K=z['intrinsics'].copy();K[:2]*=512;depth=float(np.median(pts[:,2]));scale=float(q[3]*size/128*depth/np.mean([K[0,0],K[1,1]]))
    if globals().get('REFERENCE_SCALE',False):scale=reference_scale(mesh,entry,clip,dest)
    mesh.vertices*=scale
    stable,T,center,stable_info=stable_geometry(mesh);height=float(stable.extents[2])
    dump(dest/'geometry_debug.json',dict(height_m=height,extents_m=stable.extents.tolist(),retained_surface=retained,projection_iou=overlap,scale=scale,stable_pose=stable_info))
    if stable.extents.max()>.4 or height>.25 or height<.012:raise ValueError('predicted_geometry_outside_engineering_size_envelope')
    hp=handdir/f'{f:06d}_predicted_mesh.npz';hz=np.load(hp);hand=hz['vertices'][k]+hz['camera_translation'][k]
    hand_direction=(hand[317]-hand[745])@R@T[:3,:3].T
    dump(dest/'hand_direction_debug.json',dict(hand_direction_stable=hand_direction.tolist()))
    grasps=grasp_candidates(stable,hand_direction,soft_direction=globals().get('SOFT_DIRECTION',False),surface_contacts=globals().get('SURFACE_CONTACTS',False),robot_clearance=globals().get('ROBOT_CLEARANCE',False),peripheral=globals().get('PERIPHERAL_GRASPS',False));grasp=grasps[0]
    motionpath=ROUND/'motion'/(clip+'.json');motion=json.loads(motionpath.read_text());anchor=next(r for r in motion['frames'] if r['frame']==f)
    observed=[(r,r['objects'][0]) for r in motion['frames'] if r['segment']==anchor['segment'] and r['objects'] and r['objects'][0]['valid']]
    if len(observed)<10:raise ValueError('insufficient_connected_motion')
    first,last=observed[0],observed[-1]
    delta_ref=np.array(last[1]['visible_surface_center_reference'])-first[1]['visible_surface_center_reference']
    delta_cam=np.linalg.solve(np.array(anchor['camera_to_segment_reference'])[:3,:3],delta_ref)
    delta=delta_cam@R@T[:3,:3].T;raw_delta=delta.copy();delta[2]=0
    norm=float(np.linalg.norm(delta));workspace_scale=min(1.,.18/max(norm,1e-9));delta*=workspace_scale
    if norm<.01:raise ValueError('no_resolved_planar_transfer')
    span=np.ptp(np.array([o['visible_surface_center_reference'] for _,o in observed]),axis=0)
    geom=dest/'body_normalized.ply';stable.vertices/=height;stable.export(geom)
    closing=np.array(grasp['closing']);approach=np.array([0.,0.,-1.]);robotR=np.column_stack([np.cross(closing,approach),closing,approach])
    np.savez_compressed(dest/'mapping.npz',fitted_camera_rotation=R,stable_transform=T,stable_center=center,hand_direction_camera=hand[317]-hand[745],hand_direction_stable=hand_direction,robot_contacts_m=grasp['contacts'],robot_center_m=grasp['center'],anchor_projection_parameters=q,anchor_crop_low=low,anchor_crop_size=size,predicted_mesh_uniform_scale=scale)
    execution=dict(protocol='RGB_TO_ISAAC_BODY_PROXY_V1',gt_inputs_used=False,network_finetuned=False,
        case=clip,human_reference_frame=f,whole_object_proposal=True,whole_object_proposal_is_not_rigidity_certification=True,
        engineering_execution_allowed=True,strict_rgb_zero_shot_goal_complete=False,residual_enabled=False,
        geometry=dict(path=str(geom),sha256=sha(geom),model_generated=True,type='unchanged dominant InstantMesh component, uniform RGB scale and geometry-derived stable-pose transform',retained_surface_fraction=retained),
        sources=[source(path),source(hp),source(ROUND/'depth'/clip/f'{f:06d}.npz'),source(motionpath),source(c/'detection.json'),source(dest/'mapping.npz'),source(ROOT/'protocol.json'),source(action_path)],
        adaptation=dict(stable_pose='highest-probability uniform-density convex-hull resting pose before simulator starts; virtual standardized arrangement, not RGB pose recovery',hand='HaWoR thumb-index direction transformed through predicted mesh-camera orientation; not true contact',grasp='fixed bounded neighborhood around predicted hand direction; collision-hull section; table-clearance gate',motion='background-compensated visible-surface endpoint displacement projected into virtual stable tabletop; bounded workspace scaling',generic_task_text='an object held in hands.'),
        grasp=dict(center_object_height_units=(np.array(grasp['center'])/height).tolist(),contacts_object_height_units=(np.array(grasp['contacts'])/height).tolist(),rotation_object_from_hand=robotR.tolist(),opening_m=.085,body_width_at_grasp_m=grasp['width_m'],close_command_m=0.),
        simulation=dict(assumed_object_height_m=height,physical_size_measured=False,initial_object_center_world_m=[.5,0,height/2+.002],planned_rest_center_world_m=[.5,0,height/2],initial_object_rotation_wxyz=[1.,0,0,0],mass_kg=.1,static_friction=.9,dynamic_friction=.7,parameters_measured_from_real_object=False,world_placement='virtual standardized stable geometry pose',feedback='robot only; simulator object state for scoring only',collision='convex hull'),
        motion=dict(place_displacement_world_m=delta.tolist(),raw_predicted_displacement_m=raw_delta.tolist(),workspace_scale=workspace_scale,source_frames=[first[0]['frame'],last[0]['frame']],source_camera_motion_segment=anchor['segment'],human_full_pick_place_confirmed=False),
        predeclared_acceptance=dict(hold_min_object_bottom_m=.04,hold_max_relative_drift_m=.015,after_release_max_bottom_m=.015,release_min_drop_m=.04,release_min_pad_gap_extra_m=.005))
    dump(dest/'case.json',execution)
    report=dict(clip=clip,ready=True,anchor_frame=f,hand_index=k,hand_proximity_score=score,projection_iou=overlap,predicted_scale=scale,height_m=height,extents_m=(stable.extents*height).tolist(),stable_pose=stable_info,grasp_candidates=grasps,chosen_grasp=0,observed_surface_span_m=span.tolist(),motion_segments=motion['segments'],case_sha256=sha(dest/'case.json'),strict_goal_complete=False)
    dump(dest/'report.json',report);return report

def main():
    OUT.mkdir(exist_ok=False);dump(OUT/'protocol.json',dict(implementation_sha256=sha(__file__),created_before_planning=True,gt_used=False,simulator_state_used=False,selection='highest stable probability; lowest fixed hand-conditioned grasp cost; no physics-dependent candidate search',workspace_max_transfer_m=.18,scale='predicted MoGe2 and projected generated mesh; not manual object dimensions',development_only=True))
    manifest=json.loads((ROUND/'inputs/manifest.json').read_text());results=json.loads((ROUND/'meshes_completed/report.json').read_text())['results'];rows=[]
    for e,r in zip(manifest['entries'],results):
        assert e['image']==r['source']['image']
        try:row=make(e,r)
        except Exception as exc:
            row=dict(clip=e['development']['clip'],ready=False,error=repr(exc));dest=OUT/row['clip'];dest.mkdir(exist_ok=True);dump(dest/'report.json',row)
        rows.append(row);print('PLAN',row['clip'],row.get('ready'),row.get('error'),flush=True)
    dump(OUT/'summary.json',dict(results=rows,ready=sum(r['ready'] for r in rows),successes_not_yet_measured=True))

if __name__=='__main__':main()
