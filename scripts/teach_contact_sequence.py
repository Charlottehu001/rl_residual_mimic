"""Compare per-frame contact estimates with an object-fixed reference on source RGB."""
import json
import tarfile
from pathlib import Path
from datetime import datetime, timezone
import cv2
import imageio.v2 as imageio
import numpy as np
from hand_tracking_toolkit.camera import from_json as camera_from_json
from inspect_hot3d_clip import transform

OUT = Path('artifacts/hot3d/MVP-001/teaching/sequence')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contacts = json.loads(Path('artifacts/hot3d/MVP-001/contact/contacts.json').read_text())
    frozen = json.loads(Path('artifacts/hot3d/MVP-001/contact/frozen_grasp.json').read_text())
    points = np.array(frozen['candidate']['points_object_m'])
    records = []; preview = []; roundtrip = []; centers = []; objects = []
    with tarfile.open('tools/hot3d_data/clip-001889.tar') as tar, imageio.get_writer(OUT/'contact_reference.mp4',fps=10,codec='libx264') as writer:
        def read(name): return json.load(tar.extractfile(name))
        for row in contacts:
            key = f'{row["frame"]:06d}'
            raw = imageio.imread(tar.extractfile(key+'.image_214-1.jpg'))
            cam = camera_from_json(read(key+'.cameras.json')['214-1'])
            T = transform(read(key+'.objects.json')['30'][0]['T_world_from_object'])
            world = points@T[:3,:3].T+T[:3,3]
            objects.append(T[:3,3])
            roundtrip.append(float(np.abs((world-T[:3,3])@T[:3,:3]-points).max()))
            assert (cam.world_to_eye(world)[:,2]>0).all()
            projected = cam.world_to_window(world)
            assert np.isfinite(projected).all()
            center = projected.mean(axis=0)
            # One shared object-centred crop for all panels; movement within the image
            # is not a world-space trajectory measurement.
            rotated = cv2.rotate(raw,cv2.ROTATE_90_CLOCKWISE)
            cx,cy = raw.shape[0]-1-center[1],center[0]
            size = min(round(raw.shape[0]*.36),*rotated.shape[:2])
            x0=int(np.clip(cx-size/2,0,rotated.shape[1]-size)); y0=int(np.clip(cy-size/2,0,rotated.shape[0]-size))
            def make_panel(title, subtitle, pair=None, color=(0,255,255)):
                im=raw.copy()
                if pair is not None:
                    pixels=cam.world_to_window(pair)
                    if not np.isfinite(pixels).all() or not (cam.world_to_eye(pair)[:,2]>0).all():
                        raise ValueError('Invalid contact projection')
                    xy=np.round(pixels).astype(int)
                    cv2.line(im,tuple(xy[0]),tuple(xy[1]),color,4)
                    for p in xy:cv2.circle(im,tuple(p),9,color,3)
                im=cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE)
                im=cv2.resize(im[y0:y0+size,x0:x0+size],(480,480))
                panel=np.zeros((544,480,3),dtype=np.uint8);panel[64:]=im
                cv2.putText(panel,title,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
                cv2.putText(panel,subtitle,(10,49),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
                return panel
            candidate=row['candidate']; stable=row['stable_candidate']
            observed=None if candidate is None else np.array(candidate['points_object_m'])@T[:3,:3].T+T[:3,3]
            status='no candidate' if candidate is None else ('5-frame persistent' if stable else 'provisional only')
            original=make_panel(f'Original RGB | frame {row["frame"]}', 'Same moving crop | replay ~1/3 source speed')
            estimated=make_panel('Per-frame geometry estimate',status,observed,(40,255,40) if stable else (255,180,0))
            reference=make_panel('Frozen frame-55 object-relative pair',
                'Reference only; NOT a grasp command',world,(0,230,255) if stable else (170,170,170))
            frame=np.concatenate([original,estimated,reference],axis=1);writer.append_data(frame)
            if row['frame'] in [25,40,55,75]:
                imageio.imwrite(OUT/f'frame_{row["frame"]}.png',frame)
                preview.append(cv2.resize(frame,(1080,408)))
            if stable:centers.append(candidate['center_object_m'])
            records.append({'source_frame':row['frame'],'timestamp_ns':row['timestamp_ns'],
                'persistent_candidate':stable,'candidate_available':candidate is not None,
                'frozen_points_world_m':world.tolist(),'robot_command_enabled':False})
    imageio.imwrite(OUT/'four_stages.png',np.concatenate(preview,axis=0))
    with imageio.get_reader(OUT/'contact_reference.mp4') as video:
        decoded=video.count_frames(); assert decoded==len(contacts)
        assert video.get_data(decoded-1).shape==(544,1440,3)
    source_fps=1e9/np.median(np.diff([r['timestamp_ns'] for r in records]))
    centers=np.array(centers); reference_center=np.array(frozen['candidate']['center_object_m'])
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),'source':'clip-001889; official hand/object annotations',
        'source_frames':[contacts[0]['frame'],contacts[-1]['frame']], 'decoded_frames':decoded,
        'source_fps':float(source_fps),'playback_fps':10,'playback_duration_s':decoded/10,
        'reference_selected_offline_from_frame':frozen['source_frame'],
        'persistent_frames':[r['source_frame'] for r in records if r['persistent_candidate']],
        'object_origin_net_displacement_m':float(np.linalg.norm(objects[-1]-objects[0])),
        'persistent_center_max_distance_from_frozen_m':float(np.linalg.norm(centers-reference_center,axis=1).max()),
        'coordinate_roundtrip_max_error_m':max(roundtrip),'robot_commands_sent':False,
        'limitations':['Offline reference uses future frame 55; not causal online detection.',
            'Persistent candidate is not force contact or full grasp phase truth.',
            'Grey reference remains attached even without contact; must not command a closed gripper.',
            'Moving crop removes image translation; use logged world coordinates for motion.',
            'Occluded points are projected; no pixel visibility or force inference.']}
    assert max(roundtrip)<1e-10
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'trajectory.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
