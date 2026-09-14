"""Freeze the visually reviewed object-centric pick/place subsegment of clip 1889."""
import hashlib
import json
import tarfile
from pathlib import Path
import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh


def main():
    out=Path('artifacts/hot3d/MVP-001'); out.mkdir(parents=True,exist_ok=True)
    source=Path('tools/hot3d_data/clip-001889.tar')
    rows=json.loads(Path('artifacts/hot3d/clip-001889/geometry.json').read_text())
    mesh=trimesh.load('tools/hot3d_data/obj_000030.glb',force='scene').to_geometry()
    pos=np.array([r['objects']['30'][0]['pose']['translation_xyz'] for r in rows])
    times=np.array([r['time_s'] for r in rows])
    distances={s:np.array([np.linalg.norm(np.array(r['hands_world_m'][s])-pos[i],axis=1).min() for i,r in enumerate(rows)]) for s in ['left','right']}
    start,end=15,85
    def phase(i):
        if i<30:return 'APPROACH'
        if i<40:return 'GRASP (visual estimate)'
        if i<61:return 'LIFT / TRANSFER'
        if i<69:return 'PLACE / RELEASE'
        return 'WITHDRAW / OBJECT RESTS'
    panels=[]
    with tarfile.open(source) as tar, imageio.get_writer(out/'pick_place.mp4',fps=1/np.median(np.diff(times)),codec='libx264') as writer:
        for i in range(start,end+1):
            raw=imageio.imread(tar.extractfile(f'{i:06d}.image_214-1.jpg'))
            ann=json.load(tar.extractfile(f'{i:06d}.objects.json'))['30'][0]
            x0,y0,x1,y1=ann['boxes_amodal']['214-1']
            upright=cv2.rotate(raw,cv2.ROTATE_90_CLOCKWISE)
            cx=round(raw.shape[0]-1-(y0+y1)/2); cy=round((x0+x1)/2)
            # Fixed-size moving crop is for inspection, not a calibrated new camera.
            radius=250
            pad=cv2.copyMakeBorder(upright,radius,radius,radius,radius,cv2.BORDER_CONSTANT)
            crop=pad[cy:cy+2*radius,cx:cx+2*radius]
            crop=cv2.resize(crop,(640,640))
            full=cv2.resize(upright,(640,640))
            for panel,label in [(full,'FULL VIEW: other hand holds phone'),(crop,'TARGET CROP: left hand + puzzle toy')]:
                cv2.rectangle(panel,(0,0),(640,72),(0,0,0),-1)
                cv2.putText(panel,label,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                cv2.putText(panel,f'frame {i} | source {times[i]:.2f}s | {phase(i)}',(10,49),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            writer.append_data(np.concatenate((full,crop),axis=1))
            if i in [15,25,35,43,50,57,65,72,85]:panels.append(cv2.resize(crop,(400,400)))
    imageio.imwrite(out/'phases.png',np.concatenate([np.concatenate(panels[i:i+3],axis=1) for i in range(0,9,3)],axis=0))
    fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=True)
    sl=slice(start,end+1)
    axs[0].plot(times[sl],1000*(pos[sl]-pos[start]),label=['world x','world y','world z'])
    axs[0].set_ylabel('Object displacement (mm)');axs[0].legend()
    for side,dist in distances.items():axs[1].plot(times[sl],1000*dist[sl],label=side)
    axs[1].set(xlabel='Source clip time (s)',ylabel='Nearest hand landmark to object origin (mm)')
    axs[1].legend()
    for ax in axs:
        ax.grid(alpha=.3)
        for i in [30,40,61,69]:ax.axvline(times[i],color='gray',alpha=.5,ls='--')
    fig.suptitle('MVP-001 screening: distance to origin is NOT surface contact')
    fig.tight_layout();fig.savefig(out/'validation.png',dpi=130);plt.close(fig)
    def spread(a):return float(np.max(np.linalg.norm(a-a.mean(axis=0),axis=1)))
    manifest={'id':'MVP-001','status':'selected_object_centric_video_demo_robot_feasibility_pending',
        'source_url':'https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/clip-001889.tar',
        'sequence':'P0001_8d136980','clip_id':1889,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'frame_start_inclusive':start,'frame_end_inclusive':end,'time_start_s':float(times[start]),'time_end_s':float(times[end]),
        'object_id':30,'object_name':'puzzle_toy','hand':'left','mesh_local':'tools/hot3d_data/obj_000030.glb',
        'mesh_extents_m':mesh.extents.tolist(),'mesh_watertight':bool(mesh.is_watertight),
        'net_displacement_m':float(np.linalg.norm(pos[end]-pos[start])),
        'initial_rest_max_deviation_m':spread(pos[15:30]),'final_rest_max_deviation_m':spread(pos[72:86]),
        'world_z_excursion_m':float(pos[start:end+1,2].max()-pos[start,2]),
        'nearest_right_landmark_during_transport_min_m':float(distances['right'][40:66].min()),
        'final_left_landmark_distance_m':float(distances['left'][end]),
        'phase_boundaries_source_frames':[15,30,40,61,69,86],
        'limitations':['Other hand holds a phone: object-centric single-hand task, not a single-hand-only scene.',
          'Phase boundaries are visual estimates, not force/contact ground truth.',
          'No visible puzzle-layer twisting in sampled frames; treat as rigid for this short transfer only.',
          'Non-watertight mesh; surface contacts, collision geometry, IK, gripper calibration remain unvalidated.',
          'World z excursion is not a calibrated table-normal lift measurement.']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
