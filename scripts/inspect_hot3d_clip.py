"""Render HOT3D RGB and official UmeTrack geometry without a remote viewer.

Run in isaaclab with tools/hand_tracking_toolkit on PYTHONPATH.
This decodes dataset annotations; it does not estimate hands from RGB.
"""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from hand_tracking_toolkit.camera import from_json as camera_from_json
from hand_tracking_toolkit.hand_models.umetrack_hand_model import (
    UmeTrackHandPose, forward_kinematics, from_json as hand_from_json,
)


def transform(pose):
    matrix = np.eye(4)
    q = pose['quaternion_wxyz']
    matrix[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    matrix[:3, 3] = pose['translation_xyz']
    return matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('clip', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    records, previews = [], []
    with tarfile.open(args.clip) as archive:
        def read(name):
            return json.load(archive.extractfile(name))
        keys = sorted(n[:-10] for n in archive.getnames() if n.endswith('.info.json'))
        shape = hand_from_json(read('__hand_shapes.json__')['umetrack'])
        timestamps = [read(k + '.info.json')['ref_timestamp_ns'] for k in keys]
        fps = 1e9 / np.median(np.diff(timestamps))
        writer = imageio.get_writer(args.output / 'rgb_hand_overlay.mp4', fps=fps, codec='libx264')
        try:
            for index, key in enumerate(keys):
                raw = imageio.imread(archive.extractfile(key + '.image_214-1.jpg'))
                cam = camera_from_json(read(key + '.cameras.json')['214-1'])
                overlay = raw.copy()
                hands = {}
                for side, annotation in read(key + '.hands.json').items():
                    if not annotation or 'umetrack_pose' not in annotation:
                        continue
                    p = annotation['umetrack_pose']
                    pose = UmeTrackHandPose(torch.tensor(int(side == 'right')),
                        torch.tensor(p['joint_angles']), torch.tensor(transform(p['T_world_from_wrist']), dtype=torch.float32))
                    landmarks, vertices, faces = forward_kinematics(pose, shape)
                    vertices, landmarks = vertices.numpy(), landmarks.numpy()
                    color = (0, 255, 130) if side == 'right' else (255, 150, 0)
                    for points, radius in ((vertices[::12], 2), (landmarks, 6)):
                        visible = cam.world_to_eye(points)[:, 2] > 0
                        pixels = cam.world_to_window(points[visible])
                        for x, y in pixels[np.isfinite(pixels).all(axis=1)]:
                            if 0 <= x < raw.shape[1] and 0 <= y < raw.shape[0]:
                                cv2.circle(overlay, (round(x), round(y)), radius, color, -1)
                    hands[side] = landmarks.tolist()
                objects = read(key + '.objects.json')
                object_data = {uid: [{'name': o['object_name'], 'pose': o['T_world_from_object']}
                    for o in instances] for uid, instances in objects.items()}
                records.append({'frame': key, 'time_s': (timestamps[index]-timestamps[0])/1e9,
                    'hands_world_m': hands, 'objects': object_data})
                # Aria RGB sensor is rotated; rotate both panels identically for viewing.
                panels = [cv2.resize(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), (640,640)) for im in (raw, overlay)]
                for panel, label in zip(panels, ('Original RGB', 'GT UmeTrack: hand surface + landmarks')):
                    cv2.rectangle(panel,(0,0),(640,58),(0,0,0),-1)
                    cv2.putText(panel,label,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
                    cv2.putText(panel,f'{args.clip.stem} | {records[-1]["time_s"]:.2f}s',(12,48),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                frame = np.concatenate(panels, axis=1)
                writer.append_data(frame)
                if index in (0, len(keys)//2, len(keys)-1):
                    previews.append(cv2.resize(frame,(768,384)))
        finally:
            writer.close()
    imageio.imwrite(args.output / 'preview.png', np.concatenate(previews, axis=0))
    (args.output/'geometry.json').write_text(json.dumps(records))
    summary = {'clip': args.clip.name, 'sha256': hashlib.file_digest(args.clip.open('rb'),'sha256').hexdigest(),
        'frames':len(keys),'fps':float(fps),'hand_source':'HOT3D GT UmeTrack, official forward_kinematics',
        'mvp_selected':False,'world_units':'metres','objects':sorted({v['name'] for r in records for vv in r['objects'].values() for v in vv})}
    (args.output/'manifest.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
