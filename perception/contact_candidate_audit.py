"""RGB body-proxy proximity candidates and uncertainty; never true handle contact."""
import json
import numpy as np
import trimesh
import cv2
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.contact_hawor_bridge import OUT,EVAL,sha
from perception.contact_translation_fit import DEST as FIT
from perception.contact_camera_audit import DEST as CAM
from perception.cup_body_proxy import CASE,FONT,camera_geometry,project
from perception.cup_pose_sequence import fit_pose
from perception.mint_rgb_review import overlay

DEST=OUT/'candidate_audit_v1'

def main():
    DEST.mkdir(exist_ok=False)
    policy=dict(gt_inputs_used=False,threshold_hand_radii=.2,scale_factors=[.9,1.,1.1],persistence_frames=3,
                reason='exploratory fixed sensitivity checks, not measured contact thresholds',robot_commands=False,
                geometry='body proxy only, missing human-grasped handle; proximity must NOT be labeled human contact')
    (DEST/'policy.json').write_text(json.dumps(policy,indent=2))
    hand=np.load(FIT/'adapted.npz');orig=np.load(CAM/'predictions.npz');K=hand['K'];present=hand['present']
    for p in [FIT/'report.json',CAM/'report.json',OUT/'depth_audit/report.json']:assert json.loads(p.read_text())['gt_inputs_used'] is False
    shape=json.loads((OUT/'depth_audit/report.json').read_text());radii=shape['best_shape_fit']['parameters'][:2]
    seg=CASE/'first50_segmentation';sr=json.loads((seg/'report.json').read_text());assert sr['gt_inputs_used'] is False
    sm={r['image']:r for r in sr['frames']};masks=[];fits=[];previous=np.array(shape['best_shape_fit']['parameters'][2:])
    for fi in range(50):
        mp=seg/f'{fi:06d}_mask.png';assert sha(mp)==sm[f'{fi:06d}.png']['mask_sha256']
        mask=np.array(Image.open(mp))>0;masks.append(mask);q,iou,ok=fit_pose(mask,K,radii,previous);previous=q
        fits.append(dict(frame=fi,parameters=q.tolist(),predicted_mask_iou=iou,solver_success=ok))
    height=fits[49]['parameters'][2]*float(np.median(hand['vertices'][49,:,2]))/K[0,0]
    gaps=np.full((50,3,5),np.nan);nearest=np.full((50,5,3),np.nan);object_vertices=[];tipids=[745,317,444,556,673]
    for fi in range(50):
        q=fits[fi]['parameters'];depth=K[0,0]*height/q[2];p=[*radii,*q]
        v,faces,_,_,_=camera_geometry(p,depth,K);object_vertices.append(v)
        if not present[fi]:continue
        hv=hand['vertices'][fi];rad=np.sqrt(np.mean(np.sum((hv-hv.mean(0))**2,axis=1)))
        for k,factor in enumerate(policy['scale_factors']):
            vv,ff,_,_,_=camera_geometry(p,depth*factor,K)
            points,dist,_=trimesh.proximity.closest_point_naive(trimesh.Trimesh(vv,ff,process=False),hv[tipids])
            gaps[fi,k]=dist/rad
            if k==1:nearest[fi]=points
    nominal=gaps[:,1]<.2;robust=np.all(gaps<.2,axis=1);persistent=np.zeros_like(robust)
    for fi in range(2,50):persistent[fi]=np.all(robust[fi-2:fi+1],axis=0)
    # No GT or true timestamps: raw second differences only, not a stability accuracy score.
    triple=present[:-2]&present[1:-1]&present[2:]
    jitter={}
    for name,verts in [('original_hawor',orig['vertices'][0]),('translation_adapted',hand['vertices'])]:
        wrist=verts.mean(1);d2=np.diff(wrist,n=2,axis=0)[triple]
        jitter[name]=float(np.sqrt(np.mean(np.sum(d2*d2,axis=1))))
    data=json.loads((EVAL/'inputs.json').read_text());frames=[r for r in data['frames'] if r['clip']=='001949' and r['frame']<50]
    font=ImageFont.truetype(FONT,22)
    with imageio.get_writer(DEST/'candidate_sequence.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for r in frames:
            fi=r['frame'];rgb=EVAL/r['rgb'];assert sha(rgb)==r['rgb_sha256'];im=Image.open(rgb).convert('RGB')
            pic=overlay(im,hand['vertices'][fi][None],hand['faces'],K) if present[fi] else im.copy()
            arr=np.array(pic);uv=project(object_vertices[fi],K);poly=cv2.convexHull(np.round(uv).astype(np.int32));cv2.polylines(arr,[poly],True,(245,170,40),3)
            if present[fi]:
                tipuv=project(hand['vertices'][fi,tipids],K)
                for j,xy in enumerate(tipuv):
                    color=(70,240,80) if persistent[fi,j] else ((255,220,0) if nominal[fi,j] else (230,70,70))
                    cv2.circle(arr,tuple(np.round(xy).astype(int)),5,color,-1)
            pic=Image.fromarray(arr);ys,xs=np.where(masks[fi]);box=(max(0,int(xs.min())-120),max(0,int(ys.min())-100),min(im.width,int(xs.max())+100),min(im.height,int(ys.max())+100))
            board=Image.new('RGB',(1200,650),'#14202e');d=ImageDraw.Draw(board)
            for col,(image,label) in enumerate([(im,'原始RGB局部'),(pic,'蓝：适配手；橙：无杯把的杯身近似')]):
                tile=ImageOps.contain(image.crop(box),(580,510));board.paste(tile,(col*600+(600-tile.width)//2,60));d.text((col*600+10,12),label,font=font,fill='white')
            d.text((10,582),f'帧{fi} | 黄点：单一假设下靠近；绿点：三种假设且连续3帧靠近',font=font,fill='white')
            d.text((10,615),'这些不是已验证接触。人抓杯把，近似没有杯把；不生成夹爪命令。',font=font,fill='#ffe099')
            writer.append_data(np.array(board))
            if fi in [15,30,40,49]:board.save(DEST/f'{fi:06d}.jpg',quality=95)
    np.savez_compressed(DEST/'proximity.npz',gaps_hand_radii=gaps,nominal=nominal,robust=robust,persistent=persistent,
                        object_vertices=np.array(object_vertices),object_faces=faces,nearest_body_points=nearest,present=present)
    result=dict(**policy,source_hand_sha256=sha(FIT/'adapted.npz'),shape_report_sha256=sha(OUT/'depth_audit/report.json'),
                active_frames=int(present.sum()),nominal_near_frame_count=int(nominal.any(1).sum()),
                robust_near_frame_count=int(robust.any(1).sum()),persistent_near_frame_count=int(persistent.any(1).sum()),
                absolute_position_second_difference=jitter,second_difference_units='nominal model length per frame squared; includes real motion, not GT stability',
                assumed_fixed_body_height=float(height),scale_anchor='adapted predicted hand median depth at frame49',
                mean_predicted_mask_iou=float(np.mean([f['predicted_mask_iou'] for f in fits])),frames=fits,
                contact_verified=False,decision='proxy diagnostic only; no human handle geometry, depth unverified, no retargeting')
    (DEST/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='frames'}))
    with imageio.get_reader(DEST/'candidate_sequence.mp4') as video:assert sum(1 for _ in video)==50

if __name__=='__main__':main()
