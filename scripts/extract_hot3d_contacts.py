"""MVP-001 unsigned surface-proximity baseline and two-contact grasp candidates.

Uses official UmeTrack skinning. No learned contact prediction or robot feasibility claim.
"""
import json
import tarfile
from pathlib import Path
import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh
from hand_tracking_toolkit.camera import from_json as camera_from_json
from hand_tracking_toolkit.hand_models.umetrack_hand_model import UmeTrackHandPose, forward_kinematics, from_json
from inspect_hot3d_clip import transform


def main():
    torch.set_num_threads(2)
    out=Path('artifacts/hot3d/MVP-001/contact');out.mkdir(parents=True,exist_ok=True)
    mesh=trimesh.load('tools/hot3d_data/obj_000030.glb',force='scene').to_geometry()
    query=trimesh.proximity.ProximityQuery(mesh)
    records=[];cache=[]
    with tarfile.open('tools/hot3d_data/clip-001889.tar') as tar:
        def read(name):return json.load(tar.extractfile(name))
        shape=from_json(read('__hand_shapes.json__')['umetrack'])
        # Assign surface vertices to digit using nearest rest-pose finger landmarks.
        # Official canonical indices: tips 0..4; thumb 6,7; index 8..10; etc.
        landmark_groups=[[0,6,7],[1,8,9,10],[2,11,12,13],[3,14,15,16],[4,17,18,19]]
        rest=shape.mesh_vertices.numpy();land=shape.landmark_rest_positions.numpy()
        group_distance=np.stack([np.linalg.norm(rest[:,None]-land[g][None],axis=2).min(axis=1) for g in landmark_groups],axis=1)
        groups=group_distance.argmin(axis=1)
        # Restrict to within 22 mm of distal/tip landmarks; exclude palm/proximal areas.
        distal=[[0,7],[1,10],[2,13],[3,16],[4,19]]
        eligible=np.zeros(len(rest),dtype=bool)
        for g,ids in enumerate(distal):
            eligible|=(groups==g)&(np.linalg.norm(rest[:,None]-land[ids][None],axis=2).min(axis=1)<.022)
        for frame in range(15,86):
            key=f'{frame:06d}'
            hp=read(key+'.hands.json')['left']['umetrack_pose']
            pose=UmeTrackHandPose(torch.tensor(0),torch.tensor(hp['joint_angles']),torch.tensor(transform(hp['T_world_from_wrist']),dtype=torch.float32))
            _,verts,_=forward_kinematics(pose,shape);vw=verts.numpy()
            obj=read(key+'.objects.json')['30'][0]
            T=transform(obj['T_world_from_object'])
            vo=(vw-T[:3,3])@T[:3,:3]
            closest,distance,faces=query.on_surface(vo)
            minimum=[float(distance[(groups==g)&eligible].min()) for g in range(5)]
            contacts=[]
            for g in range(5):
                mask=(groups==g)&eligible&(distance<.005)
                if mask.sum()>=3:
                    center=closest[mask].mean(axis=0)
                    point,_,fi=query.on_surface(center[None])
                    contacts.append({'digit':g,'count':int(mask.sum()),'point_object_m':point[0].tolist(),'face':int(fi[0])})
            candidate=None
            thumb=next((c for c in contacts if c['digit']==0),None)
            if thumb:
                options=[]
                for c in contacts:
                    if c['digit']==0:continue
                    p1=np.array(thumb['point_object_m']);p2=np.array(c['point_object_m'])
                    span=np.linalg.norm(p2-p1)
                    if span<1e-6:continue
                    axis=(p2-p1)/span
                    # Local outward heuristic appropriate only to this near-convex cube.
                    normals=[]
                    for contact in (thumb,c):
                        n=mesh.face_normals[contact['face']].copy()
                        if np.dot(n,np.array(contact['point_object_m'])-mesh.centroid)<0:n=-n
                        normals.append(n)
                    alignment=min(float(np.dot(-normals[0],axis)),float(np.dot(normals[1],axis)))
                    if span+.010<=.085 and alignment>=.8:
                        # Approach cue: wrist -> midpoint, projected perpendicular to closing axis.
                        wrist=(np.array(hp['T_world_from_wrist']['translation_xyz'])-T[:3,3])@T[:3,:3]
                        center=(p1+p2)/2;approach=center-wrist;approach-=np.dot(approach,axis)*axis
                        if np.linalg.norm(approach)<1e-6:continue
                        approach/=np.linalg.norm(approach)
                        R=np.column_stack((axis,np.cross(approach,axis),approach))
                        options.append({'opposing_digit':c['digit'],'points_object_m':[p1.tolist(),p2.tolist()],
                            'center_object_m':center.tolist(),'rotation_object_from_candidate':R.tolist(),
                            'contact_span_m':float(span),'pregrasp_opening_m':float(span+.010),'normal_alignment':alignment})
                if options:candidate=max(options,key=lambda c:c['normal_alignment'])
            info=read(key+'.info.json')
            records.append({'frame':frame,'timestamp_ns':info['ref_timestamp_ns'],'minimum_distances_m':minimum,'contacts':contacts,'candidate':candidate})
            cache.append((key,vw,eligible&(distance<.005),T,obj))
        # Require five consecutive frames with the SAME opposing digit; no smoothing across gaps.
        for i,r in enumerate(records):
            candidate=r['candidate'];run=0
            for j in range(i,-1,-1):
                c=records[j]['candidate']
                if candidate is None or c is None or c['opposing_digit']!=candidate['opposing_digit']:break
                run+=1
            r['stable_candidate']=run>=5
        fps=1e9/np.median(np.diff([r['timestamp_ns'] for r in records]))
        with imageio.get_writer(out/'contact_overlay.mp4',fps=fps,codec='libx264') as writer:
            for r,(key,vw,near,T,obj) in zip(records,cache):
                im=imageio.imread(tar.extractfile(key+'.image_214-1.jpg'))
                cam=camera_from_json(read(key+'.cameras.json')['214-1'])
                def project(points):return np.round(cam.world_to_window(points)).astype(int)
                visible=near&(cam.world_to_eye(vw)[:,2]>0)
                for x,y in project(vw[visible]):
                    if 0<=x<im.shape[1] and 0<=y<im.shape[0]:cv2.circle(im,(x,y),4,(255,50,40),-1)
                if r['candidate']:
                    p=np.array(r['candidate']['points_object_m'])@T[:3,:3].T+T[:3,3]
                    pixels=project(p);color=(40,255,40) if r['stable_candidate'] else (255,220,0)
                    cv2.line(im,tuple(pixels[0]),tuple(pixels[1]),color,5)
                    for xy in pixels:cv2.circle(im,tuple(xy),9,color,2)
                im=cv2.resize(cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE),(704,704))
                cv2.rectangle(im,(0,0),(704,80),(0,0,0),-1)
                cv2.putText(im,f'Frame {r["frame"]} | surface proximity < 5 mm (red)',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
                cv2.putText(im,'Pair: green = 5 consecutive frames; yellow = provisional',(10,52),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
                writer.append_data(im)
                if r['frame']==50:imageio.imwrite(out/'contact_frame50.png',im)
    d=np.array([r['minimum_distances_m'] for r in records]);frames=np.array([r['frame'] for r in records])
    fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for i,name in enumerate(['thumb','index','middle','ring','little']):axs[0].plot(frames,d[:,i]*1000,label=name)
    axs[0].axhline(5,color='gray',ls='--');axs[0].set(ylabel='Minimum surface distance (mm)',ylim=(0,40));axs[0].legend()
    axs[1].step(frames,[r['candidate'] is not None for r in records],label='geometric pair')
    axs[1].step(frames,[r['stable_candidate'] for r in records],label='5-frame persistent pair');axs[1].legend()
    axs[1].set(xlabel='Source frame',ylabel='Candidate available')
    fig.suptitle('Unsigned proximity, not measured force contact; robot tests pending')
    fig.tight_layout();fig.savefig(out/'contact_validation.png',dpi=140);plt.close(fig)
    summary={'frames':len(records),'threshold_m':.005,'min_vertices_per_digit':3,'persistence_frames':5,
        'raw_candidate_frames':[r['frame'] for r in records if r['candidate']],
        'stable_candidate_frames':[r['frame'] for r in records if r['stable_candidate']],
        'threshold_sensitivity_both_sides_frames':{str(mm):int(((d[:,0]<mm/1000)&(d[:,1:].min(axis=1)<mm/1000)).sum()) for mm in [2,5,10]},
        'frame50_distances_mm':(d[35]*1000).tolist(),
        'robot_validated':False,'region_method':'nearest rest digit landmarks, distal radius 22mm; anatomical heuristic',
        'candidate_axes':'x closing; z wrist-derived approach; y=z cross x; NOT calibrated robot TCP',
        'normal_method':'triangle normals oriented from mesh centroid (near-convex cube heuristic only)'}
    (out/'contacts.json').write_text(json.dumps(records,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
