"""ISOLATED SCORING ONLY. No inference calls; refuse GT IO before predictions lock."""
from perception.mvp_eval_metrics import require_prediction_lock
from perception.mvp_eval_prepare import ROOT,sha
import json,sys,tarfile,hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def main():
    require_prediction_lock()  # Must precede every source annotation access.
    # Load only installed model/library code after completion gate.
    from perception import mesh_benchmark  # NumPy/chumpy compatibility only.
    import torch
    sys.path.insert(0,str(Path('tools/hand_tracking_toolkit').resolve()))
    from hand_tracking_toolkit.hand_models.mano_hand_model import MANOHandModel
    from hand_tracking_toolkit.camera import from_json as camera_from_json
    torch.set_num_threads(4)
    out=ROOT/'evaluation_gt';out.mkdir(exist_ok=False)
    model=MANOHandModel('tools/mano')
    inputs=json.loads((ROOT/'inputs.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
    # Match standard MANO/OpenPose anatomical order. GT joints use the same tip vertices
    # as installed smplx prediction wrappers, not toolkit's different fingertip convention.
    from smplx.vertex_ids import vertex_ids
    tip_ids=list(vertex_ids['mano'].values())
    order=[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]
    audit=dict(prediction_lock_sha256=sha(ROOT/'prediction_lock.json'),started_utc=datetime.now(timezone.utc).isoformat(),
               allowed_payloads=['hands.json','cameras.json','info.json','__hand_shapes.json__'],
               inference_uses_gt=False,official_hand_format='MANO, meter units',tip_vertices=tip_ids,
               image_transform='raw RGB rotated clockwise90 then aspect resize; camera XYZ rotate x=-y,y=x,z=z',clips=[])
    previews=Image.new('RGB',(1500,640),'#14202e');draw=ImageDraw.Draw(previews)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',19)
    for ci,clip in enumerate(protocol['clips']):
        frames=[f for f in inputs['frames'] if f['clip']==clip]
        annotation_records=[];cameras={};times={};hashes={};missing=[]
        archive=Path('tools/hot3d_data')/f'clip-{clip}.tar'
        with tarfile.open(archive) as tar:
            names=set(tar.getnames())
            def read(name):
                assert name=='__hand_shapes.json__' or name.endswith(('.hands.json','.cameras.json','.info.json'))
                payload=tar.extractfile(name).read();hashes[name]=hashlib.sha256(payload).hexdigest();return json.loads(payload)
            if '__hand_shapes.json__' not in names:raise ValueError('Official hand shape unavailable; do not replace clip: '+clip)
            shapes=read('__hand_shapes.json__')
            for f in frames:
                key=f['source_rgb_member'].split('.')[0]
                cam=read(key+'.cameras.json')['214-1'];cameras[f['frame']]=camera_from_json(cam)
                info=read(key+'.info.json');times[f['frame']]=info['image_timestamps_ns']['214-1']*1e-9
                if key+'.hands.json' not in names:missing.append(f['frame']);continue
                hands=read(key+'.hands.json')
                for side in ['left','right']:
                    entry=hands.get(side)
                    if not entry or 'mano_pose' not in entry:continue
                    pose=entry['mano_pose']
                    annotation_records.append(dict(id=f"{clip}_{f['frame']:06d}_{side.title()}",frame=f['frame'],
                                                    side=side,thetas=pose['thetas'],wrist=pose['wrist_xform']))
        assert annotation_records,'No MANO GT in fixed clip'
        betas=torch.tensor(shapes['mano'],dtype=torch.float32).reshape(1,-1).repeat(len(annotation_records),1)
        theta=torch.tensor([r['thetas'] for r in annotation_records],dtype=torch.float32)
        wrist=torch.tensor([r['wrist'] for r in annotation_records],dtype=torch.float32)
        right=torch.tensor([r['side']=='right' for r in annotation_records])
        with torch.no_grad():v,j=model(betas,theta,wrist,right)
        # Same surface-derived landmarks for all predictions and GT; no mixed FK/regression definitions.
        reg=model.mano_layer_right.J_regressor
        assert torch.allclose(reg,model.mano_layer_left.J_regressor)
        native=torch.cat([torch.einsum('jv,nvc->njc',reg,v),v[:,tip_ids]],dim=1)[:,order].numpy()
        camera_j=[];uvs=[];visible=[];timestamps=[]
        for idx,r in enumerate(annotation_records):
            cam=cameras[r['frame']];xyz=cam.world_to_eye(native[idx]);uv=cam.world_to_window(native[idx])
            # Display coordinate transform must mirror RGB exporter exactly.
            uvrot=np.column_stack([cam.height-1-uv[:,1],uv[:,0]])
            f=frames[r['frame']];uvrot=(uvrot+.5)*np.array([f['width']/cam.height,f['height']/cam.width])-.5
            camera_j.append(np.column_stack([-xyz[:,1],xyz[:,0],xyz[:,2]]));uvs.append(uvrot)
            visible.append(int(np.sum((xyz[:,2]>0)&(uvrot[:,0]>=0)&(uvrot[:,0]<f['width'])&(uvrot[:,1]>=0)&(uvrot[:,1]<f['height']))))
            timestamps.append(times[r['frame']])
        np.savez_compressed(out/f'{clip}.npz',ids=np.array([r['id'] for r in annotation_records]),
                            joints=np.array(camera_j),uv=np.array(uvs),timestamps=np.array(timestamps),visible_joint_count=np.array(visible))
        # Calibration visualization: GT overlay only, deliberately no predictions or ranking.
        for ri,fi in enumerate([0,75]):
            pic=Image.open(ROOT/frames[fi]['rgb']).convert('RGB');pd=ImageDraw.Draw(pic)
            for idx,r in enumerate(annotation_records):
                if r['frame']!=fi:continue
                uv=uvs[idx];color='#00ff80' if r['side']=='left' else '#ffb050'
                for base in [1,5,9,13,17]:
                    chain=[0]+list(range(base,base+4))
                    pd.line([tuple(uv[k]) for k in chain],fill=color,width=3)
                for x,y in uv:
                    if np.isfinite([x,y]).all():pd.ellipse((x-3,y-3,x+3,y+3),fill=color)
            previews.paste(pic.resize((300,300)),(ci*300,ri*320+20))
            draw.text((ci*300+3,ri*320),f'{clip} 帧{fi} GT仅评分',font=font,fill='white')
        audit['clips'].append(dict(clip=clip,gt_hands=len(annotation_records),missing_hand_frames=missing,
                                   annotation_sha256=hashes,median_dt_seconds=float(np.median(np.diff(list(times.values()))))))
        print('GT_DECODED',clip,len(annotation_records),flush=True)
    previews.save(out/'gt_coordinate_check.jpg',quality=95)
    (out/'audit.json').write_text(json.dumps(audit,indent=2));print('GT_READY_FOR_COORDINATE_REVIEW')

if __name__=='__main__':main()
