"""Same renderer/camera for the cylinder's three prediction variants; no GT."""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import imageio.v2 as imageio
from perception.contact_cylinder_prepare import ROOT
from perception.contact_hawor_bridge import full_translation, sha
from perception.cup_body_proxy import FONT
from perception.mint_rgb_review import overlay

def main():
    out=ROOT/'hand_review';out.mkdir(exist_ok=False)
    data=json.loads((ROOT/'inputs.json').read_text())
    rows={r['frame']:r for r in data['instances'] if r['side']=='Right'}
    predictions={m:np.load(ROOT/'predictions'/m/'cylinder.npz',allow_pickle=False) for m in ['hawor','wilor']}
    indexes={m:{s:i for i,s in enumerate(z['ids'])} for m,z in predictions.items()}
    font=ImageFont.truetype(FONT,21)
    report=dict(gt_inputs_used=False,robot_commands=False,contact_verified=False,
                methods=['RGB','HaWoR common crop','HaWoR official crop','WiLoR common crop'],
                camera='assumed focal hypot(W,H); no calibration; full perspective overlay',
                interpretation='qualitative RGB reprojection only; not accuracy or physical contact',frames=150)
    with imageio.get_writer(out/'synchronized.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for r in data['frames']:
            fi=r['frame'];p=ROOT/r['rgb'];assert sha(p)==r['rgb_sha256'];im=Image.open(p).convert('RGB')
            w,h=im.size;f=np.hypot(w,h);K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
            row=rows[fi];pics={}
            for m,z in predictions.items():
                i=indexes[m][row['id']];t=full_translation(row,z['crop_camera_translation'][i],float(z['crop_focal']),int(z['crop_size']))
                pics[m]=overlay(im,(z['vertices'][i]+t)[None],z['faces'],K)
            native=np.load(ROOT/'hawor_native_crop'/f'{fi:06d}_predicted_mesh.npz',allow_pickle=False)
            ix=np.flatnonzero(native['right']==1);assert len(ix)==1;i=ix[0]
            official=overlay(im,(native['vertices'][i]+native['camera_translation'][i])[None],native['faces'],K)
            b=np.array(row['predicted_box']);c=(b[:2]+b[2:])/2;size=max(b[2:]-b[:2])*1.7
            crop=tuple(np.r_[c-size/2,c+size/2].astype(int));board=Image.new('RGB',(1600,480),'#14202e');d=ImageDraw.Draw(board)
            for col,(pic,label) in enumerate(zip([im,pics['hawor'],official,pics['wilor']],['原图：右手目标','HaWoR 统一裁剪','HaWoR 作者裁剪','WiLoR 统一裁剪'])):
                tile=ImageOps.contain(pic.crop(crop),(390,390));board.paste(tile,(400*col+5,48));d.text((400*col+8,10),label,font=font,fill='white')
            d.text((10,444),f'帧 {fi} | 同一显示方法、假设相机；未拟合到备用模型，未验证三维接触',font=font,fill='#ffe099')
            writer.append_data(np.array(board))
            if fi in [30,60,75,90,110]:board.save(out/f'{fi:06d}.jpg',quality=94)
    with imageio.get_reader(out/'synchronized.mp4') as reader:report['decoded_frames']=sum(1 for _ in reader)
    assert report['decoded_frames']==150
    (out/'report.json').write_text(json.dumps(report,indent=2));print(report)

if __name__=='__main__':main()
