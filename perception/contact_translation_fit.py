"""Translation-only exploratory adapter; backup predicted pixels, never GT."""
import json,argparse
import numpy as np
from scipy.optimize import least_squares
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageOps,ImageFont
from perception.contact_camera_audit import DEST as SOURCE
from perception.contact_hawor_bridge import OUT,EVAL,sha
from perception.cup_body_proxy import CASE,FONT,project
from perception.mint_rgb_review import overlay

DEST=OUT/'translation_fit_v1'

def solve_translation(local_joints,target_uv,K,initial,bounded=False):
    """Only tx,ty,tz change; no rotation, shape, scale or network weights."""
    min_z=max(.02,float(-local_joints[:,2].min()+.02))
    def residual(t):return (project(local_joints+t,K)-target_uv).ravel()
    initial=np.asarray(initial,float)
    lower=np.array([-np.inf,-np.inf,min_z]);upper=np.array([np.inf,np.inf,np.inf])
    if bounded:
        radius=float(np.sqrt(np.mean(np.sum((local_joints-local_joints.mean(0))**2,axis=1))))
        lower=np.array([initial[0]-2*radius,initial[1]-2*radius,max(min_z,.5*initial[2])])
        upper=np.array([initial[0]+2*radius,initial[1]+2*radius,2*initial[2]])
    result=least_squares(residual,initial,bounds=(lower,upper),
                         loss='soft_l1',f_scale=8.,max_nfev=100)
    result['bound_hit']=bool(np.any(np.minimum(result.x-lower,upper-result.x)<1e-5)) if bounded else False
    result['accepted']=bool(result.success and not result['bound_hit'])
    return result

def main():
    global DEST
    parser=argparse.ArgumentParser();parser.add_argument('--bounded',action='store_true');args=parser.parse_args()
    if args.bounded:DEST=OUT/'translation_fit_v2'
    DEST.mkdir(exist_ok=False)
    sr=json.loads((SOURCE/'report.json').read_text());assert sr['gt_inputs_used'] is False
    z=np.load(SOURCE/'predictions.npz');K=z['K'];present=z['present'];faces=z['faces']
    data=json.loads((EVAL/'inputs.json').read_text());frames=[r for r in data['frames'] if r['clip']=='001949' and r['frame']<50]
    adjusted=z['vertices'][0].copy();translations=z['translations'][0].copy();rows=[];accepted=present.copy()
    (DEST/'policy.json').write_text(json.dumps(dict(bounded=args.bounded,lateral_bounds='initial tx/ty plus/minus2predicted joint radii',
        depth_bounds='0.5to2times initial predicted depth; all joints in front',reject='nonconvergence or bound hit within1e-5',gt_used=False),indent=2))
    font=ImageFont.truetype(FONT,22)
    with imageio.get_writer(DEST/'before_after.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for r in frames:
            fi=r['frame'];im=Image.open(EVAL/r['rgb']).convert('RGB');assert sha(EVAL/r['rgb'])==r['rgb_sha256']
            if present[fi]:
                initial=z['translations'][0,fi];local=z['joints'][0,fi]-initial
                target=project(z['joints'][1,fi],K)
                fit=solve_translation(local,target,K,initial,bounded=args.bounded)
                before=np.linalg.norm(project(local+initial,K)-target,axis=1)
                after=np.linalg.norm(project(local+fit.x,K)-target,axis=1)
                adjusted[fi]+=fit.x-initial;translations[fi]=fit.x
                accepted[fi]=fit['accepted']
                # A translation must leave every pairwise vertex offset intact.
                np.testing.assert_allclose(adjusted[fi]-adjusted[fi,:1],z['vertices'][0,fi]-z['vertices'][0,fi,:1],atol=1e-12)
                rows.append(dict(frame=fi,mean_agreement_error_before_px=float(before.mean()),mean_agreement_error_after_px=float(after.mean()),
                                 fit_success=bool(fit.success),translation_delta=(fit.x-initial).tolist(),accepted=bool(accepted[fi]),bound_hit=fit['bound_hit'],
                                 fixed_shape=True,fixed_rotation=True,gt_used=False))
            pics=[im]+[overlay(im,h[None],faces,K) if present[fi] else im for h in [z['vertices'][0,fi],adjusted[fi]]]
            mask=np.array(Image.open(CASE/'first50_segmentation'/f'{fi:06d}_mask.png'))>0;ys,xs=np.where(mask)
            crop=(max(0,int(xs.min())-120),max(0,int(ys.min())-140),min(im.width,int(xs.max())+110),min(im.height,int(ys.max())+130))
            board=Image.new('RGB',(1500,640),'#14202e');d=ImageDraw.Draw(board)
            for col,(pic,label) in enumerate(zip(pics,['原始RGB','原始 HaWoR 位置','仅平移适配后（非真值修正）'])):
                tile=ImageOps.contain(pic.crop(crop),(490,500));board.paste(tile,(col*500+(500-tile.width)//2,60));d.text((col*500+8,15),label,font=font,fill='white')
            msg=f"帧{fi} | 无左手预测，未补齐" if not present[fi] else f"帧{fi} | 与备用二维预测的平均差：{before.mean():.1f} → {after.mean():.1f}像素（不是准确率）"
            d.text((12,575),msg,font=font,fill='#ffe099');d.text((12,607),'手形与朝向未改；相机、真实尺度和接触仍未验证。',font=font,fill='white')
            if args.bounded and present[fi] and not accepted[fi]:d.text((1010,535),'拒绝：碰界或未收敛',font=font,fill='#ff5050')
            writer.append_data(np.array(board))
            if fi in [10,15,30,40,49]:board.save(DEST/f'{fi:06d}.jpg',quality=95)
    np.savez_compressed(DEST/'adapted.npz',vertices=adjusted,translations=translations,present=accepted,source_present=present,K=K,faces=faces)
    result=dict(gt_inputs_used=False,network_finetuned=False,target_geometry_optimization=True,
                source_sha256=sha(SOURCE/'predictions.npz'),objective='21 projected HaWoR joints agree with WiLoR predicted 2D under same assumed camera',
                fixed_parameters=['hand mesh','joint pose','global rotation','camera intrinsics'],optimized_parameters=['translation_x','translation_y','translation_z'],
                loss='soft_l1 with f_scale8px, max100evaluations, positive camera depths',bounded=args.bounded,
                frames=rows,summary=dict(present_frames=len(rows),mean_before_px=float(np.mean([r['mean_agreement_error_before_px'] for r in rows])),
                                        mean_after_px=float(np.mean([r['mean_agreement_error_after_px'] for r in rows])),
                                        accepted_frames=int(accepted.sum()),rejected_frames=[r['frame'] for r in rows if not r['accepted']]),
                limitations=['predicted targets can be wrong; lower residual is not accuracy','framewise optimization may add jitter','does not recover real scale or object geometry','not a revised benchmark prediction'],
                contacts_verified=False,robot_commands=False)
    (DEST/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['summary']))
    with imageio.get_reader(DEST/'before_after.mp4') as video:assert sum(1 for _ in video)==50

if __name__=='__main__':main()
