"""Fit a fixed RGB-derived body proxy through 50 RGB frames; expose depth/yaw assumptions."""
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from scipy.optimize import minimize

from perception.cup_body_proxy import CASE,DEST as BODY,frustum_mesh,body_rotation,camera_geometry,project,FONT
from perception.hand_benchmark import load_inputs
from perception.pinch_diagnostics import BENCH,digest,prediction_folder
from perception.mint_rgb_review import overlay

OUT=CASE/'pose_sequence_v1'


def fit_pose(mask,K,radii,previous):
    ys,xs=np.where(mask);lo=np.array([xs.min(),ys.min()]);hi=np.array([xs.max()+1,ys.max()+1]);center=(hi+lo)/2;w,h=hi-lo
    size=int(max(w,h)*1.5);start=np.floor(center-size/2).astype(int);crop=[*start,*(start+size)]
    target=np.array(Image.fromarray(mask.astype('uint8')*255).crop(crop).resize((160,160),Image.Resampling.NEAREST))>0
    canonical=frustum_mesh(*radii).vertices
    def render(p):
        elevation,roll,s,cx,cy=p;R=body_rotation(elevation,roll)
        v=canonical@R.T*s/K[0,0]+np.array([(cx-K[0,2])/K[0,0],(cy-K[1,2])/K[1,1],1.])
        uv=(project(v,K)-start)*160/size
        pred=np.zeros((160,160),np.uint8);cv2.fillConvexPoly(pred,cv2.convexHull(np.round(uv).astype(np.int32)),1)
        pred=pred.astype(bool)
        return np.count_nonzero(pred&target)/max(np.count_nonzero(pred|target),1)
    bounds=[(5,80),(-45,45),(h*.5,h*2),(center[0]-w*.3,center[0]+w*.3),(center[1]-h*.3,center[1]+h*.3)]
    start_p=np.array([*previous[:2],previous[2],*center],float)
    start_p=np.clip(start_p,np.array(bounds)[:,0]+1e-5,np.array(bounds)[:,1]-1e-5)
    result=minimize(lambda p:1-render(p),start_p,method='Powell',bounds=bounds,
                    options={'maxiter':45,'xtol':.001,'ftol':.0001})
    return result.x,float(render(result.x)),bool(result.success)


def main():
    if OUT.exists():raise ValueError('Refusing overwrite')
    OUT.mkdir()
    src=CASE/'cup_first50_rgb';manifest=load_inputs(src);assert len(manifest['frames'])==50
    model=json.loads((BODY/'report.json').read_text());assert model['gt_inputs_used'] is False
    radii=model['best_fit']['parameters'][:2]
    with np.load(BODY/'aligned_reference.npz') as data:K=data['K'].copy()
    segmentation=CASE/'first50_segmentation';sr=json.loads((segmentation/'report.json').read_text());assert sr['gt_inputs_used'] is False
    seg_by={r['image']:r for r in sr['frames']};assert len(seg_by)==50
    hd=prediction_folder('hot3d_clip-001949','wilor');hr=json.loads((hd/'report.json').read_text());assert hr['gt_inputs_used'] is False
    original_manifest=BENCH/'expanded_v1/inputs/hot3d_clip-001949/rgb_manifest.json'
    assert hr['manifest_sha256']==digest(original_manifest)
    masks=[];fits=[];previous=np.array(model['best_fit']['parameters'][2:])
    for i,row in enumerate(manifest['frames']):
        assert row['image']==f'{i:06d}.png' and digest(src/row['image'])==row['input_sha256']
        mp=segmentation/f'{i:06d}_mask.png';assert digest(mp)==seg_by[row['image']]['mask_sha256']
        mask=np.array(Image.open(mp))>0;masks.append(mask)
        q,score,success=fit_pose(mask,K,radii,previous);previous=q
        fits.append({'frame':i,'projection_parameters':q.tolist(),'predicted_mask_iou':score,'solver_success':success})
        if i%10==0:print('POSE_FIT',i,round(score,4),flush=True)
    # The end of the previously fixed pickup component anchors a relative scale hypothesis.
    anchor=49
    with np.load(hd/f'{anchor:06d}_predicted_mesh.npz') as z:
        ids=np.flatnonzero(z['right']==0);assert len(ids)==1
        anchor_hand=z['vertices'][ids[0]]+z['camera_translation'][ids[0]]
    anchor_depth=float(np.median(anchor_hand[:,2]))
    fixed_scale=fits[anchor]['projection_parameters'][2]*anchor_depth/K[0,0]
    assert fixed_scale>0
    font=ImageFont.truetype(FONT,22);small=ImageFont.truetype(FONT,19)
    objects=[];hands=[];hand_faces=None;frames=[];distances=[]
    with imageio.get_writer(OUT/'pose_video.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as normal, imageio.get_writer(OUT/'pose_video_slow.mp4',fps=manifest['playback_fps']/3,codec='libx264',macro_block_size=1) as slow:
        for i,fit in enumerate(fits):
            im=Image.open(src/f'{i:06d}.png').convert('RGB');p=[*radii,*fit['projection_parameters']]
            depth=K[0,0]*fixed_scale/p[4]
            v,faces,R,t,scale=camera_geometry(p,depth,K);assert np.isclose(scale,fixed_scale)
            hand=np.empty((0,778,3));hp=hd/f'{i:06d}_predicted_mesh.npz'
            if hp.exists():
                with np.load(hp) as z:
                    ids=np.flatnonzero(z['right']==0)
                    if len(ids)==1:hand=z['vertices'][ids]+z['camera_translation'][ids,None,:];hand_faces=z['faces'].copy()
            pic=overlay(im,hand,hand_faces,K) if len(hand) else im.copy()
            arr=np.array(pic);uv=project(v,K);poly=cv2.convexHull(np.round(uv).astype(np.int32));pm=np.zeros(masks[i].shape,np.uint8);cv2.fillConvexPoly(pm,poly,255);sel=pm>0
            arr[sel]=(arr[sel]*.65+np.array([245,165,55])*.35).astype('uint8');cv2.polylines(arr,[poly],True,(255,175,55),2)
            contours,_=cv2.findContours(masks[i].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(60,250,100),1)
            pic=Image.fromarray(arr);ys,xs=np.where(masks[i]);crop=(max(0,int(xs.min())-90),max(0,int(ys.min())-90),min(im.width,int(xs.max())+90),min(im.height,int(ys.max())+90))
            board=Image.new('RGB',(1500,900),'#14202e');d=ImageDraw.Draw(board)
            d.text((12,8),f'固定杯身形状、逐帧预测位置和朝向 | 第{i}/49帧 | 轮廓重叠 {fit["predicted_mask_iou"]:.3f}',font=font,fill='white')
            for n,(picture,label) in enumerate([(im,'原始 RGB'),(pic,'蓝：指定左手；橙：杯身近似；绿：预测区域'),(pic.crop(crop),'局部放大：二维贴合不等于三维接触')]):
                d.text((n*500+8,53),label,font=small,fill='white');tile=ImageOps.contain(picture,(486,660));board.paste(tile,(n*500+(500-tile.width)//2,100+(660-tile.height)//2))
            d.text((12,790),'物体高宽比例在50帧内固定；姿态来自预测轮廓拟合；绕圆轴的转角未知。',font=font,fill='white')
            d.text((12,828),'尺度由第49帧预测手的深度假设确定；无真实尺寸/相机标定；机器人动作尚未执行。',font=font,fill='#ffbd66')
            normal.append_data(np.asarray(board));slow.append_data(np.asarray(board))
            if i in [0,10,20,30,40,49]:board.save(OUT/f'{i:06d}.png')
            hand_obj=(hand[0]-t)@R/scale if len(hand) else np.empty((0,3))
            np.savez_compressed(OUT/f'{i:06d}_prediction.npz',object_vertices_camera=v,object_faces=faces,object_rotation_camera=R,object_translation_camera=t,object_scale=scale,hand_vertices_camera=hand,hand_vertices_object=hand_obj,K=K)
            fit.update(rotation_camera=R.tolist(),translation_camera=t.tolist(),object_height_model_units=scale,active_hand_unique=bool(len(hand)),hand_prediction_sha256=digest(hp) if hp.exists() else None)
    for name in ['pose_video.mp4','pose_video_slow.mp4']:
        with imageio.get_reader(OUT/name) as video:assert video.count_frames()==50;assert video.get_data(49).shape[:2]==(900,1500)
    result={'method':'Fixed RGB-fitted circular body + independent per-frame silhouette pose fitting; warm-started by previous fit',
        'gt_inputs_used':False,'network_finetuned':False,'target_geometry_optimization':True,
        'shape_report_sha256':digest(BODY/'report.json'),'input_manifest_sha256':digest(src/'rgb_manifest.json'),
        'segmentation_report_sha256':digest(segmentation/'report.json'),'anchor_frame':anchor,
        'scale_assumption':'Object centre depth equals median predicted left-hand depth at preselected frame49; the resulting relative body height is fixed for all50 frames. Not measured scale.',
        'yaw_observable':False,'camera':'Inherited WiLoR focal assumption. Pinhole approximation to uncalibrated fisheye RGB; no camera JSON.',
        'motion_frame':'camera-relative per frame; no world camera trajectory; object-relative hand coordinates are approximate.',
        'hand_contact_verified':False,'robot_commands_generated':False,'frames':fits,
        'summary':{'frames':50,'mean_predicted_mask_iou':float(np.mean([x['predicted_mask_iou'] for x in fits])),
                   'min_predicted_mask_iou':min(x['predicted_mask_iou'] for x in fits),'fixed_relative_height':fixed_scale,
                   'active_hand_frames':sum(x['active_hand_unique'] for x in fits),'video_frames_verified':50,
                   'slow_video_playback_factor':3,'original_playback_fps_assumed':manifest['playback_fps']}}
    (OUT/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('POSE_SEQUENCE_READY',json.dumps(result['summary']),flush=True)


if __name__=='__main__':main()
