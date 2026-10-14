"""RGB-only contact preparation; no evaluation GT/camera/score payloads permitted."""
import json
import hashlib
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageOps,ImageFont
from perception.cup_body_proxy import CASE,FONT
from perception.mint_rgb_review import overlay

EVAL=Path('artifacts/rgb_only/HOT3D-MVP-EVAL-v1')
OUT=Path('artifacts/rgb_only/contact_hawor_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def full_translation(row,crop_translation,crop_focal,crop_size):
    """Invert saved crop camera to predicted weak camera, apply author get_trans."""
    tx,ty,tz=np.asarray(crop_translation,float)
    if not np.isfinite([tx,ty,tz]).all() or tz<=0:raise ValueError('Invalid predicted camera')
    s=2*crop_focal/(crop_size*tz)
    focal=np.hypot(row['width'],row['height']);cx,cy=row['center'];bs=row['box_size']*s
    if row['side']=='Left':tx=-tx
    return np.array([tx+2*(cx-row['width']/2)/bs,ty+2*(cy-row['height']/2)/bs,2*focal/bs])

def main():
    OUT.mkdir(exist_ok=False)
    data=json.loads((EVAL/'inputs.json').read_text());lock=json.loads((EVAL/'prediction_lock.json').read_text())
    npz=EVAL/'predictions/hawor/001949.npz';rp=EVAL/'predictions/hawor/report.json'
    assert sha(npz)==lock['files']['predictions/hawor/001949.npz']
    assert sha(rp)==lock['files']['predictions/hawor/report.json']
    assert json.loads(rp.read_text())['gt_read'] is False
    frames=[r for r in data['frames'] if r['clip']=='001949' and r['frame']<50]
    hands={r['id']:r for r in data['instances'] if r['clip']=='001949' and r['side']=='Left' and r['frame']<50}
    z=np.load(npz,allow_pickle=False);indices={s:i for i,s in enumerate(z['ids'])}
    seg=CASE/'first50_segmentation';sr=json.loads((seg/'report.json').read_text());assert sr['gt_inputs_used'] is False
    masks={r['image']:r for r in sr['frames']}
    vertices=np.zeros((50,778,3));present=np.zeros(50,bool);translations=np.zeros((50,3));records=[]
    W,H=frames[0]['width'],frames[0]['height'];f=np.hypot(W,H);K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1.]])
    font=ImageFont.truetype(FONT,22)
    with imageio.get_writer(OUT/'hand_camera.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for r in frames:
            fi=r['frame'];p=EVAL/r['rgb'];assert sha(p)==r['rgb_sha256'];im=Image.open(p).convert('RGB')
            old=CASE/'cup_first50_rgb'/f'{fi:06d}.png';assert sha(old)==r['rgb_sha256']
            mp=seg/f'{fi:06d}_mask.png';assert sha(mp)==masks[mp.name.replace('_mask','')]['mask_sha256']
            mask=np.array(Image.open(mp))>0;ys,xs=np.where(mask)
            identifier=f'001949_{fi:06d}_Left';pic=im.copy()
            if identifier in hands:
                row=hands[identifier];i=indices[identifier]
                t=full_translation(row,z['crop_camera_translation'][i],float(z['crop_focal']),int(z['crop_size']))
                hand=z['vertices'][i]+t;assert (hand[:,2]>0).all()
                vertices[fi]=hand;translations[fi]=t;present[fi]=True
                pic=overlay(im,hand[None],z['faces'],K)
            # Predicted object silhouette only, not a GT mask or 3D surface.
            arr=np.array(pic);arr[mask]=(arr[mask]*.6+np.array([70,235,100])*.4).astype('uint8');pic=Image.fromarray(arr)
            box=(max(0,int(xs.min())-100),max(0,int(ys.min())-100),min(W,int(xs.max())+100),min(H,int(ys.max())+100))
            board=Image.new('RGB',(1500,650),'#14202e');d=ImageDraw.Draw(board)
            for j,(img,label) in enumerate([(im,'原始RGB'),(pic,'蓝：HaWoR左手；绿：预测杯子区域'),(pic.crop(box),'局部：只检查投影，不认定接触')]):
                tile=ImageOps.contain(img,(490,540));board.paste(tile,(j*500+(500-tile.width)//2,55))
                d.text((j*500+8,12),label,font=font,fill='white')
            d.text((12,607),f'帧{fi} | 左手输出：{bool(present[fi])} | 假设焦距，无真实尺度；未读取评分真值',font=font,fill='#ffe099')
            writer.append_data(np.array(board))
            if fi in [0,15,30,40,49]:board.save(OUT/f'hand_{fi:06d}.jpg',quality=95)
            records.append(dict(frame=fi,rgb_sha256=r['rgb_sha256'],mask_sha256=sha(mp),left_present=bool(present[fi])))
    np.savez_compressed(OUT/'hand_camera.npz',vertices=vertices,present=present,translation=translations,K=K,faces=z['faces'])
    report=dict(protocol='RGB_CONTACT_HAWOR_DIAGNOSTIC_V1',gt_inputs_used=False,network_finetuned=False,
                hand_prediction_sha256=sha(npz),input_manifest_sha256=sha(EVAL/'inputs.json'),mask_report_sha256=sha(seg/'report.json'),
                camera='assumed focal hypot(width,height), image center; author weak-camera to full-image translation; no dataset calibration',
                scale='nominal predicted hand scale, not verified physical scale',
                model_choice='HaWoR selected by prior authorized isolated development evaluation; no evaluation payload read here',
                active_hand='Left fixed before this stage',frames=records,hand_frames=int(present.sum()),
                contacts_verified=False,robot_commands=False,limitations=['RGB projection consistency not3D accuracy','finger occlusion retained','only first50-frame pickup component, not complete pick-place'])
    (OUT/'hand_report.json').write_text(json.dumps(report,indent=2))
    with imageio.get_reader(OUT/'hand_camera.mp4') as reader:assert sum(1 for _ in reader)==50
    print('HAND_CAMERA_COMPLETE',int(present.sum()),'/50')

if __name__=='__main__':main()
