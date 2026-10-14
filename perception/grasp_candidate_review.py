"""Auditable teaching artifacts for the selected RGB-only screening candidate."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path('artifacts/rgb_only/grasp_selection_v1')
SRC = ROOT/'windows/hot3d_clip-001855/000000_end'
FIXED = [0,15,30,38,45,55,70,90,104,115]
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
PHASES = [(0,30,'前置动作：笔放入容器'),(31,43,'右手靠近并围住容器'),
          (44,60,'右手抬起；左手靠近'),(61,87,'右手搬运到桌面后方'),
          (88,103,'放置与逐渐松开'),(104,115,'右手撤离；容器留在桌面'),
          (116,149,'后续动作：转向键盘')]


def phase(i):
    return next(text for a,b,text in PHASES if a<=i<=b)


def f(size):
    return ImageFont.truetype(FONT,size)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw():
    manifest=json.loads((SRC/'rgb_manifest.json').read_text())
    dest=ROOT/'reference_input';dest.mkdir(exist_ok=False)
    rows=[]
    for i in FIXED:
        row=manifest['frames'][i].copy()
        assert sha(SRC/row['image'])==row['input_sha256']
        shutil.copyfile(SRC/row['image'],dest/row['image'])
        rows.append(row)
    result={**manifest,'frames':rows,'sequence_contiguous':False,
            'selection':'10 fixed RGB stage references selected visually before object inference',
            'sampling':'source indices '+str(FIXED),'source_manifest_sha256':sha(SRC/'rgb_manifest.json')}
    (dest/'rgb_manifest.json').write_text(json.dumps(result,indent=2))
    teaching=ROOT/'teaching';teaching.mkdir(exist_ok=True)
    board=Image.new('RGB',(1600,5*400),'#14202e')
    with imageio.get_writer(teaching/'candidate_raw_explained.mp4',fps=15,codec='libx264',macro_block_size=1) as writer:
        for i,row in enumerate(manifest['frames']):
            im=Image.open(SRC/row['image']).convert('RGB')
            canvas=Image.new('RGB',(1600,960),'#14202e');d=ImageDraw.Draw(canvas)
            d.text((20,10),f'HOT3D 001855 | RGB {i}/149 | 2倍慢放（源播放率假设30fps）',font=f(30),fill='white')
            canvas.paste(im.resize((850,850)),(0,60))
            # Fixed display crop only. Never used as model input or contact data.
            crop=ImageOps.contain(im.crop((200,450,900,880)),(730,510))
            canvas.paste(crop,(860,90))
            d.text((875,630),phase(i),font=f(30),fill='#8ee6ff')
            for y,t in [(700,'阶段由助手目视解释，边界近似；不是自动识别'),(750,'内部笔、左手靠近、相机移动均完整保留'),(800,'局部放大只用于看图，不进入模型推理')]:
                d.text((875,y),t,font=f(22),fill='white')
            writer.append_data(np.asarray(canvas))
            if i in FIXED:
                j=FIXED.index(i);x=j%2*800;y=j//2*400
                tile=ImageOps.contain(im.crop((200,450,900,880)),(790,325))
                board.paste(tile,(x+(800-tile.width)//2,y+65))
                bd=ImageDraw.Draw(board);bd.text((x+8,y+5),f'RGB {i} | {phase(i)}',font=f(24),fill='white')
    board.save(teaching/'candidate_phases.jpg',quality=90)
    (teaching/'phase_notes.json').write_text(json.dumps({'source':str(SRC),'fixed_reference_frames':FIXED,
        'phase_ranges_inclusive':PHASES,'phase_source':'assistant RGB visual interpretation; approximate boundaries, not contact ground truth',
        'display_crop_only':[200,450,900,880],'known_limitations':['pen inside container','left hand close at lift','monocular depth/scale ambiguity','camera moving'],
        'robot_executed':False},ensure_ascii=False,indent=2))
    print('RAW_TEACHING_READY',flush=True)


def hand():
    from perception.pinch_diagnostics import side_record
    mesh=ROOT/'wilor';report=json.loads((mesh/'report.json').read_text())
    manifest=json.loads((SRC/'rgb_manifest.json').read_text())
    assert report['manifest_sha256']==sha(SRC/'rgb_manifest.json')
    rows=[];teaching=ROOT/'teaching';board=Image.new('RGB',(1600,5*480),'#14202e')
    with imageio.get_writer(teaching/'right_hand_diagnostic.mp4',fps=15,codec='libx264',macro_block_size=1) as video:
        for i,source in enumerate(manifest['frames']):
            path=mesh/f'{i:06d}_predicted_mesh.npz'
            im=Image.open(SRC/source['image']).convert('RGB');annotated=im.copy();dr=ImageDraw.Draw(annotated)
            assert sha(SRC/source['image'])==source['input_sha256']
            if path.exists():
                with np.load(path,allow_pickle=False) as z:
                    v=z['vertices'].astype(float)+z['camera_translation'][:,None,:]
                    focal=float(z['focal_length']);K=np.array([[focal,0,im.width/2],[0,focal,im.height/2],[0,0,1]])
                    r=side_record(v,z['right'],K,im.width,im.height,1)
                    r['predicted_left_count']=int(np.sum(z['right']==0))
                    r['mesh_sha256']=sha(path)
                if r['tip_uv'] is not None:
                    for p,color,label in zip(r['tip_uv'],['#ffcc00','#00eaff'],['thumb','index']):
                        x,y=p;dr.ellipse((x-5,y-5,x+5,y+5),fill=color);dr.text((x+6,y),label,font=f(17),fill=color,stroke_width=1,stroke_fill='black')
            else:
                r={'candidate_count':0,'reason':'missing','relative_gap':None,'tip_uv':None,'trace_valid':False,'predicted_left_count':0}
            rows.append({'index':i,**r})
            canvas=Image.new('RGB',(1600,900),'#14202e');d=ImageDraw.Draw(canvas)
            d.text((15,10),f'RGB {i} | {phase(i)} | 右手指尖预测（黄色拇指 / 青色食指）',font=f(28),fill='white')
            canvas.paste(ImageOps.contain(annotated,(800,800)),(0,75))
            canvas.paste(ImageOps.contain(annotated.crop((200,450,900,880)),(780,530)),(810,80))
            for y,t in [(620,f'右手候选数：{r["candidate_count"]}；计算状态：{r["reason"]}'),(680,'点是预测，遮挡处不代表真实接触'),(735,'相对指间距没有毫米单位，不能直接作夹爪开口'),(790,'本图未估计手物三维对齐或机器人目标')]:
                d.text((810,y),t,font=f(23),fill='white')
            video.append_data(np.asarray(canvas))
            if i in FIXED:
                j=FIXED.index(i);board.paste(canvas.resize((800,450)),(j%2*800,j//2*480))
    board.save(teaching/'right_hand_phases.jpg',quality=90)
    stage=[]
    for a,b,label in PHASES:
        rr=rows[a:b+1]
        stage.append({'start':a,'end':b,'phase':label,'frames':len(rr),'unique_right':sum(x['candidate_count']==1 for x in rr),'computable_tips':sum(x['trace_valid'] for x in rr)})
    (teaching/'right_hand_metrics.json').write_text(json.dumps({'method':'WiLoR','stages':stage,'frames':rows,
        'accuracy_evaluated':False,'contact_evaluated':False,'meaning':'unique right-side candidate and finite in-frame tips are computability only, not correctness'},ensure_ascii=False,indent=2))
    print(json.dumps(stage,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['raw','hand']);a=p.parse_args()
    raw() if a.mode=='raw' else hand()
