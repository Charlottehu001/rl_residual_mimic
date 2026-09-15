"""One-stage-at-a-time visual evidence from existing HOT3D annotations."""
import argparse
import json
import tarfile
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hand_tracking_toolkit.camera import from_json as camera_from_json
from hand_tracking_toolkit.hand_models.umetrack_hand_model import UmeTrackHandPose, forward_kinematics, from_json
from inspect_hot3d_clip import transform

OUT = Path('artifacts/hot3d/MVP-001/teaching')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['hand', 'contact', 'mesh', 'mapping'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    key = '000055'
    with tarfile.open('tools/hot3d_data/clip-001889.tar') as tar:
        def read(name): return json.load(tar.extractfile(name))
        raw = imageio.imread(tar.extractfile(key+'.image_214-1.jpg'))
        cam = camera_from_json(read(key+'.cameras.json')['214-1'])
        shape = from_json(read('__hand_shapes.json__')['umetrack'])
        hp = read(key+'.hands.json')['left']['umetrack_pose']
        pose = UmeTrackHandPose(torch.tensor(0), torch.tensor(hp['joint_angles']), torch.tensor(transform(hp['T_world_from_wrist']), dtype=torch.float32))
        landmarks, vertices, faces = forward_kinematics(pose, shape)
        landmarks, vertices, faces = landmarks.numpy(), vertices.numpy(), faces.numpy()
        T = transform(read(key+'.objects.json')['30'][0]['T_world_from_object'])
    mesh = trimesh.load('tools/hot3d_data/obj_000030.glb', force='scene').to_geometry()
    candidate = json.loads(Path('artifacts/hot3d/MVP-001/contact/frozen_grasp.json').read_text())['candidate']
    points = np.array(candidate['points_object_m'])
    vo = (vertices-T[:3,3])@T[:3,:3]
    def dots(im, world, color, radius):
        world = world[cam.world_to_eye(world)[:,2]>0]
        for x,y in cam.world_to_window(world):
            if np.isfinite([x,y]).all() and 0<=x<im.shape[1] and 0<=y<im.shape[0]:
                cv2.circle(im, (round(x),round(y)), radius, color, -1)
    def panel(im, title):
        im = cv2.resize(cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE),(704,704))
        cv2.rectangle(im,(0,0),(704,60),(0,0,0),-1)
        cv2.putText(im,title,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        cv2.putText(im,'clip-001889 | frame 55 | annotation-based, NOT RGB prediction',(12,48),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
        return im
    if args.stage == 'hand':
        overlay = raw.copy()
        dots(overlay,vertices[::4],(255,150,0),2)
        dots(overlay,landmarks,(40,255,100),7)
        imageio.imwrite(OUT/'01_hand.png',np.concatenate([panel(raw,'Original RGB'),panel(overlay,'Orange: GT hand surface | Green: GT landmarks')],axis=1))
        # Export the SAME frame's hand in object coordinates for the later Isaac explanation.
        np.savez(OUT/'frame55_geometry.npz',hand_vertices_object=vo,hand_faces=faces,
            landmarks_object=(landmarks-T[:3,3])@T[:3,:3],object_vertices=mesh.vertices,object_faces=mesh.faces,
            contact_points_object=points)
    elif args.stage == 'contact':
        with imageio.get_reader('artifacts/hot3d/MVP-001/contact/contact_overlay.mp4') as reader:
            im = reader.get_data(55-15)
        imageio.imwrite(OUT/'02_contact.png',np.concatenate([panel(raw,'Original RGB: same frame'),im],axis=1))
    elif args.stage == 'mesh':
        overlay=raw.copy()
        dots(overlay,mesh.vertices@T[:3,:3].T+T[:3,3],(0,220,255),2)
        imageio.imwrite(OUT/'03_mesh_projection.png',np.concatenate([panel(raw,'Original RGB: same frame'),panel(overlay,'Cyan: provided object mesh + annotated pose')],axis=1))
        fig=plt.figure(figsize=(7,6));ax=fig.add_subplot(projection='3d')
        ax.plot_trisurf(*(mesh.vertices*1000).T,triangles=mesh.faces,color='skyblue',alpha=.7)
        ax.set(xlabel='Object x (mm)',ylabel='Object y (mm)',zlabel='Object z (mm)',title='Provided HOT3D mesh; NOT reconstructed from RGB')
        ax.set_box_aspect(np.ptp(mesh.vertices,axis=0));fig.tight_layout();fig.savefig(OUT/'03_mesh_3d.png',dpi=130);plt.close(fig)
    else:
        fig=plt.figure(figsize=(13,6))
        for index in [1,2]:
            ax=fig.add_subplot(1,2,index,projection='3d')
            ax.plot_trisurf(*(mesh.vertices*1000).T,triangles=mesh.faces,color='skyblue',alpha=.25)
            if index==1:
                ax.plot_trisurf(*(vo*1000).T,triangles=faces,color='orange',alpha=.35)
                ax.set_title('Human hand: official annotation, frame 55')
            else:
                R=np.array(candidate['rotation_object_from_candidate'])
                for p in points:
                    ax.plot(*(np.array([p-R[:,2]*.065,p])*1000).T,color='orange',lw=5)
                ax.plot(*((points-R[:,2]*.065)*1000).T,color='orange',lw=5)
                ax.set_title('Schematic gripper: retain contact pair, not fingers')
            ax.scatter(*(points*1000).T,color=['red','purple'],s=65)
            ax.plot(*(points*1000).T,color='green',lw=3)
            ax.set(xlabel='Object x (mm)',ylabel='Object y (mm)',zlabel='Object z (mm)')
            ax.set_xlim(-100,100);ax.set_ylim(-80,120);ax.set_zlim(-90,110);ax.set_box_aspect((1,1,1))
        fig.suptitle('Same object frame, same contact points | span 57.55 mm | abstract fingers, NOT collision geometry')
        fig.tight_layout();fig.savefig(OUT/'04_mapping.png',dpi=140);plt.close(fig)
    print('Saved stage:',args.stage,'to',OUT)


if __name__=='__main__': main()
