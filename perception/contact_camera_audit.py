"""Author-formula audit and fixed main/backup RGB reprojection. No GT access."""
import ast,json
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageOps,ImageFont
import imageio.v2 as imageio
from perception.contact_hawor_bridge import EVAL,OUT,sha,full_translation
from perception.cup_body_proxy import FONT,CASE,project
from perception.mint_rgb_review import overlay
from pathlib import Path

DEST=OUT/'camera_audit_v1'

def author_translation_function():
    path=Path('tools/HaWoR/lib/models/hawor.py');tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='HAWOR')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_trans')
    scope={'torch':torch};exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),scope)
    return scope['get_trans'],sha(path)

def main():
    DEST.mkdir(exist_ok=False)
    data=json.loads((EVAL/'inputs.json').read_text());lock=json.loads((EVAL/'prediction_lock.json').read_text())
    frames=[r for r in data['frames'] if r['clip']=='001949' and r['frame']<50]
    rows={r['frame']:r for r in data['instances'] if r['clip']=='001949' and r['frame']<50 and r['side']=='Left'}
    author,codehash=author_translation_function();W=frames[0]['width'];H=frames[0]['height'];f=np.hypot(W,H)
    K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1.]])
    vv=np.zeros((2,50,778,3));tt=np.zeros((2,50,3));jj=np.zeros((2,50,21,3));present=np.zeros(50,bool)
    checks=[];sources={};methods=['hawor','wilor']
    for mi,m in enumerate(methods):
        p=EVAL/'predictions'/m/'001949.npz';assert sha(p)==lock['files'][str(p.relative_to(EVAL))];sources[m]=sha(p)
        assert json.loads((p.parent/'report.json').read_text())['gt_read'] is False
        z=np.load(p,allow_pickle=False);ids={s:i for i,s in enumerate(z['ids'])}
        for fi,row in rows.items():
            i=ids[f'001949_{fi:06d}_Left'];ct=z['crop_camera_translation'][i]
            t=full_translation(row,ct,float(z['crop_focal']),int(z['crop_size']))
            pc=np.array([2*float(z['crop_focal'])/(int(z['crop_size'])*ct[2]),-ct[0],ct[1]])
            official=author(None,torch.tensor(pc)[None],torch.tensor([row['center']],dtype=torch.float64),
                torch.tensor([row['box_size']/200],dtype=torch.float64),torch.tensor([f],dtype=torch.float64),torch.tensor([[W/2,H/2]],dtype=torch.float64)).numpy()[0,0]
            diff=float(np.max(np.abs(t-official)));assert diff<1e-6
            checks.append(dict(method=m,frame=fi,max_author_formula_difference=diff))
            vv[mi,fi]=z['vertices'][i]+t;jj[mi,fi]=z['joints'][i]+t;tt[mi,fi]=t;present[fi]=True
        faces=z['faces']
    np.savez_compressed(DEST/'predictions.npz',vertices=vv,joints=jj,translations=tt,present=present,K=K,faces=faces)
    font=ImageFont.truetype(FONT,23)
    with imageio.get_writer(DEST/'main_backup.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for r in frames:
            fi=r['frame'];p=EVAL/r['rgb'];assert sha(p)==r['rgb_sha256'];im=Image.open(p).convert('RGB')
            mask=np.array(Image.open(CASE/'first50_segmentation'/f'{fi:06d}_mask.png'))>0;ys,xs=np.where(mask)
            crop=(max(0,int(xs.min())-120),max(0,int(ys.min())-140),min(W,int(xs.max())+110),min(H,int(ys.max())+130))
            pics=[im]+[overlay(im,vv[mi,fi][None],faces,K) if present[fi] else im for mi in range(2)]
            board=Image.new('RGB',(1500,610),'#14202e');d=ImageDraw.Draw(board)
            for col,(pic,label) in enumerate(zip(pics,['原图局部','主模型 HaWoR','备用 WiLoR'])):
                tile=ImageOps.contain(pic.crop(crop),(490,500));board.paste(tile,(col*500+(500-tile.width)//2,60))
                d.text((col*500+12,14),label,font=font,fill='white')
            d.text((12,565),f'帧{fi} | 两者用相同假设相机、相同原始裁剪；只检查投影，不是真实接触',font=font,fill='#ffe099')
            writer.append_data(np.array(board))
            if fi in [15,30,40,49]:board.save(DEST/f'{fi:06d}.jpg',quality=95)
    with imageio.get_reader(DEST/'main_backup.mp4') as v:assert sum(1 for _ in v)==50
    report=dict(gt_inputs_used=False,network_finetuned=False,predictions_modified=False,source_hashes=sources,
                author_code_sha256=codehash,formula_checks=checks,max_author_formula_difference=max(x['max_author_formula_difference'] for x in checks),
                camera='shared assumed focal hypot(W,H), center W/2,H/2; WiLoR adapted to same assumed camera for comparison',
                frames=50,left_present=int(present.sum()),contacts_verified=False,robot_commands=False)
    (DEST/'report.json').write_text(json.dumps(report,indent=2));print('AUTHOR_FORMULA_AUDIT',report['max_author_formula_difference'],'checks',len(checks))

if __name__=='__main__':main()
