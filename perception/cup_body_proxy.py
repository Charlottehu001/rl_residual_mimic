"""RGB-mask-fitted circular body proxy, with explicit geometry/scale assumptions.

This is geometric fitting, not target network training and not a recovered mug CAD.
The handle, cavity, contents and physical scale are NOT recovered by this proxy.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import trimesh

from perception.hand_benchmark import load_inputs
from perception.pinch_diagnostics import BENCH, prediction_folder, digest

CASE = BENCH / 'single_gripper_v1'
DEST = CASE / 'body_proxy_v1'
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def frustum_mesh(bottom_radius, top_radius, sections=96):
    if not (bottom_radius > 0 and top_radius > 0):
        raise ValueError('Radii must be positive')
    angle = np.arange(sections) * 2 * np.pi / sections
    lower = np.column_stack((bottom_radius*np.cos(angle), bottom_radius*np.sin(angle),
                             np.full(sections, -.5)))
    upper = np.column_stack((top_radius*np.cos(angle), top_radius*np.sin(angle),
                             np.full(sections, .5)))
    v = np.concatenate([lower, upper, [[0, 0, -.5], [0, 0, .5]]])
    faces = []
    for i in range(sections):
        j = (i+1) % sections
        faces.extend([[i, j, sections+i], [j, sections+j, sections+i],
                      [2*sections, j, i], [2*sections+1, sections+i, sections+j]])
    mesh = trimesh.Trimesh(v, np.array(faces), process=False)
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def body_rotation(elevation, image_roll):
    a = np.deg2rad(elevation)
    # Camera coordinates: x right, y down, z forward. Local cup z is up.
    R = np.array([[1, 0, 0], [0, -np.sin(a), -np.cos(a)],
                  [0, np.cos(a), -np.sin(a)]])
    return Rotation.from_rotvec([0, 0, np.deg2rad(image_roll)]).as_matrix() @ R


def camera_geometry(parameters, depth, K):
    rb, rt, elev, roll, pixels_per_height, cx, cy = parameters
    R = body_rotation(elev, roll)
    scale = pixels_per_height * depth / K[0, 0]
    t = np.array([(cx-K[0, 2])*depth/K[0, 0],
                  (cy-K[1, 2])*depth/K[1, 1], depth])
    mesh = frustum_mesh(rb, rt)
    v = (mesh.vertices @ R.T) * scale + t
    return v, mesh.faces, R, t, scale


def project(v, K):
    q = v @ K.T
    if (q[:, 2] <= 0).any():
        raise ValueError('Projection behind camera')
    return q[:, :2] / q[:, 2:]


def silhouette(parameters, K, crop, side):
    v, faces, _, _, _ = camera_geometry(parameters, 1., K)
    uv = project(v, K)
    xy = (uv - np.array(crop[:2])) * side / (crop[2]-crop[0])
    mask = np.zeros((side, side), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(xy).astype(np.int32)), 1)
    return mask.astype(bool)


def fit(mask, K):
    ys, xs = np.where(mask)
    lo, hi = np.array([xs.min(), ys.min()]), np.array([xs.max()+1, ys.max()+1])
    center = (lo+hi)/2
    width, height = hi-lo
    size = int(max(width, height)*1.5)
    start = np.floor(center-size/2).astype(int)
    crop = [*start, *(start+size)]
    target = np.array(Image.fromarray(mask.astype('uint8')*255).crop(crop).resize((160,160), Image.Resampling.NEAREST)) > 0
    def iou(parameters):
        pred = silhouette(parameters, K, crop, 160)
        return np.count_nonzero(pred & target)/max(np.count_nonzero(pred | target),1)
    # Bounds are generic declared shape priors, not measured dimensions of the mug.
    bounds = [(.15,.75),(.15,.75),(10,75),(-40,40),
              (height*.65,height*1.8),(center[0]-width*.25,center[0]+width*.3),
              (center[1]-height*.25,center[1]+height*.25)]
    fits = []
    for angle in [20,45,65]:
        initial = [.35,.4,angle,0.,height,center[0]+width*.04,center[1]]
        objective = lambda p: 1-iou(p)
        solved = minimize(objective, initial, method='Powell', bounds=bounds,
                          options={'maxiter':75, 'xtol':.0005, 'ftol':.0001})
        fits.append({'parameters':solved.x.tolist(), 'mask_iou':iou(solved.x),
                     'initial_elevation_degrees':angle,'solver_success':bool(solved.success),
                     'evaluations':int(solved.nfev)})
    best = max(fits,key=lambda x:x['mask_iou'])
    return best, fits


def load_reference():
    case = json.loads((CASE/'case.json').read_text())
    assert case['example']=='hot3d_clip-001949' and case['active_hand']=='Left'
    src = BENCH/'expanded_v1/inputs'/case['example']
    manifest = load_inputs(src)
    frame = 100
    rgb = src/f'{frame:06d}.png'
    assert digest(rgb)==manifest['frames'][frame]['input_sha256']
    segmentation = CASE/'empty_cup_segmentation'
    sr = json.loads((segmentation/'report.json').read_text())
    assert sr['gt_inputs_used'] is False and sr['network_finetuned'] is False
    row = next(r for r in sr['frames'] if r['image']==rgb.name)
    mp = segmentation/f'{frame:06d}_mask.png'
    assert digest(mp)==row['mask_sha256']
    hand_dir = prediction_folder(case['example'],'wilor')
    hr = json.loads((hand_dir/'report.json').read_text())
    assert hr['gt_inputs_used'] is False and hr['network_finetuned'] is False
    assert hr['manifest_sha256']==digest(src/'rgb_manifest.json')
    hp = hand_dir/f'{frame:06d}_predicted_mesh.npz'
    with np.load(hp,allow_pickle=False) as z:
        ids = np.flatnonzero(z['right']==0)
        if len(ids)!=1:raise ValueError('Exactly one predicted active hand is required')
        hand = z['vertices'][ids[0]].astype(float)+z['camera_translation'][ids[0]]
        hand_faces=z['faces'].copy();focal=float(z['focal_length'])
    image=Image.open(rgb).convert('RGB')
    K=np.array([[focal,0,image.width/2],[0,focal,image.height/2],[0,0,1.]])
    return image,np.array(Image.open(mp))>0,K,hand,hand_faces,{
        'rgb_path':str(rgb),'rgb_sha256':digest(rgb),'mask_path':str(mp),'mask_sha256':digest(mp),
        'hand_prediction_path':str(hp),'hand_prediction_sha256':digest(hp),
        'hand_report_sha256':digest(hand_dir/'report.json'),
        'segmentation_report_sha256':digest(segmentation/'report.json')}


def render_evidence(image,mask,mesh_camera,params,K,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import imageio.v2 as imageio
    uv=project(mesh_camera.vertices,K)
    pred=np.zeros(mask.shape,np.uint8);cv2.fillConvexPoly(pred,cv2.convexHull(np.round(uv).astype(np.int32)),255)
    arr=np.array(image);colored=arr.copy();covered=pred>0
    colored[covered]=(arr[covered]*.6+np.array([80,175,245])*.4).astype(np.uint8)
    for m,color in [(mask.astype(np.uint8)*255,(70,255,110)),(pred,(255,175,60))]:
        contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(colored,contours,-1,color,2)
    ys,xs=np.where(mask);crop=(int(xs.min())-35,int(ys.min())-25,int(xs.max())+36,int(ys.max())+26)
    board=Image.new('RGB',(1500,870),'#14202e');draw=ImageDraw.Draw(board)
    font=ImageFont.truetype(FONT,24);small=ImageFont.truetype(FONT,21)
    labels=['原始杯子局部','绿线：预测可见区域；橙线：杯身近似']
    for j,pic in enumerate([image,Image.fromarray(colored)]):
        tile=ImageOps.contain(pic.crop(crop),(480,590));board.paste(tile,(j*500+(500-tile.width)//2,85))
        draw.text((j*500+10,28),labels[j],font=small,fill='white')
    canonical=frustum_mesh(params[0],params[1]);fig=plt.figure(figsize=(5,6),dpi=100);ax=fig.add_subplot(projection='3d')
    def plot(angle):
        ax.clear();ax.add_collection3d(Poly3DCollection(canonical.triangles,facecolor='#68b8ef',edgecolor='#345e78',linewidth=.15,alpha=.9))
        ax.set(xlim=(-.8,.8),ylim=(-.8,.8),zlim=(-.6,.6));ax.set_box_aspect((1.6,1.6,1.2));ax.view_init(elev=25,azim=angle);ax.set_axis_off();ax.set_title('RGB-mask-fitted BODY PROXY\nCircular section assumed; no handle or cavity',fontsize=11)
        fig.canvas.draw();return np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
    with imageio.get_writer(dest/'body_proxy_turntable.mp4',fps=12,codec='libx264',macro_block_size=1) as writer:
        for i in range(36):
            frame=plot(i*10);writer.append_data(frame)
            if i==3:board.paste(Image.fromarray(frame),(1000,80))
    plt.close(fig)
    draw.text((1010,28),'三维杯身近似：不是完整杯子恢复',font=small,fill='#ffbd66')
    draw.text((15,715),'只拟合照片里的预测轮廓；圆形横截面来自建模假设，不能证明背面厚度准确。',font=font,fill='white')
    draw.text((15,755),'杯把、杯内空腔、花叶均未建模；适用目标改为夹住杯身，不宣称复现人抓杯把。',font=font,fill='#ffbd66')
    draw.text((15,795),'当前大小相对于预测手；没有真实厘米尺度，尚未生成机器人控制指令。',font=font,fill='white')
    board.save(dest/'body_fit.png')


def main():
    if DEST.exists():raise ValueError('Refusing to overwrite proxy experiment')
    DEST.mkdir(parents=True)
    image,mask,K,hand,hand_faces,provenance=load_reference()
    best,alternatives=fit(mask,K);p=np.asarray(best['parameters'])
    hand_radius=float(np.sqrt(np.mean(np.sum((hand-hand.mean(0))**2,axis=1))))
    depth=float(np.median(hand[:,2]))
    v,faces,R,t,scale=camera_geometry(p,depth,K)
    mesh=trimesh.Trimesh(v,faces,process=False)
    canonical=frustum_mesh(p[0],p[1]);canonical.export(DEST/'body_proxy_normalized.ply')
    mesh.export(DEST/'body_proxy_camera.ply')
    np.savez_compressed(DEST/'aligned_reference.npz',object_vertices=v,object_faces=faces,
        hand_vertices=hand,hand_faces=hand_faces,K=K,object_rotation_camera=R,
        object_translation_camera=t,object_scale_relative_hand=scale)
    results=[]
    tips=hand[[744,320]]
    for offset in [-1.,-.5,0.,.5,1.]:
        vv,ff,rr,tt,ss=camera_geometry(p,depth+offset*hand_radius,K)
        mm=trimesh.Trimesh(vv,ff,process=False)
        near,dist,tri=trimesh.proximity.closest_point_naive(mm,tips)
        local=(tips-tt)@rr/ss
        radii=p[0]+(p[1]-p[0])*(local[:,2]+.5)
        inside=(np.abs(local[:,2])<.5)&(np.linalg.norm(local[:,:2],axis=1)<radii)
        results.append({'depth_offset_hand_radii':offset,'tip_surface_distance_hand_radii':(dist/hand_radius).tolist(),
                        'tips_inside_solid_proxy':inside.tolist(),'nearest_surface_points_camera':near.tolist(),
                        'note':'Same image projection; depth/contact ambiguity, not a ground-truth contact test.'})
    report={'method':'RGB-predicted-mask fitted circular frustum body proxy',
        'frame':100,'input':provenance,'gt_inputs_used':False,'network_finetuned':False,
        'target_geometry_optimization':True,'optimization':'Powell over seven geometric shape/projection variables, three fixed initial elevations; maximize IoU with predicted SAM mask, not GT.',
        'parameters_order':['bottom_radius_per_height','top_radius_per_height','elevation_degrees','image_roll_degrees','pixels_per_unit_height','center_u','center_v'],
        'best_fit':best,'alternative_initializations':alternatives,'metric_accuracy_evaluated':False,
        'assumptions':['Circular cross-section, straight outer wall, closed solid body collision proxy.',
            'Handle, cavity, contents and wall thickness NOT recovered. Target is body grasp, not exact human handle contact replay.',
            'Yaw about circular axis unobservable; fixed gauge zero, not a fully observed 6D pose.',
            'Pinhole K inherited from WiLoR assumed focal length; source fisheye remains uncalibrated.',
            'Object center depth initially set to median predicted left-hand depth. Scale relative to unverified MANO hand, not real metres.',
            'Single later-frame fitting; NOT a video object pose tracker. Uses future RGB offline.'],
        'rotation_camera':R.tolist(),'translation_camera':t.tolist(),'relative_height_scale':scale,
        'hand_radius':hand_radius,'depth_hypotheses':results,'robot_commands_generated':False,
        'watertight':bool(canonical.is_watertight),'simulation_grasp_verified':False}
    (DEST/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    render_evidence(image,mask,mesh,p,K,DEST)
    print('BODY_PROXY_READY',json.dumps({'mask_iou_not_accuracy':best['mask_iou'],'parameters':p.tolist(),'relative_height':scale,'depth_hypotheses':results}),flush=True)


if __name__=='__main__':main()
