"""Post-hoc teaching crops, NEVER model inputs or evaluation sample selection."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from perception.hand_benchmark import draw_prediction


def main():
    root=Path('artifacts/rgb_only/hand_bench'); output=root/'lessons_v1'
    output.mkdir(parents=True,exist_ok=False)
    cases=[('hot3d',59,(.17,.55,.46,.91),'握魔方的手：两种方法都没有恢复它'),
           ('hot3d',125,(.35,.56,.85,.98),'手重叠：MediaPipe 产生三个候选，警惕重复预测'),
           ('egohos',119,(.30,.43,1.,1.),'使用勺子：两种方法都没有手部输出')]
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    board=Image.new('RGB',(1350,1230),'#111927'); d=ImageDraw.Draw(board)
    d.text((15,8),'失败教学图：真实 RGB 与保存的预测；不是手网格',font=font,fill='white')
    d.text((15,38),'结果后选取的诊断案例；裁剪仅用于放大显示，没有重跑或修改模型。',font=font,fill='#63d2de')
    records=[]
    for row,(source,idx,roi,title) in enumerate(cases):
        path=root/f'{source}_video_input_v1'/f'{idx:06d}.png'; im=Image.open(path).convert('RGB')
        digest=hashlib.sha256(path.read_bytes()).hexdigest(); results=[]
        for method in ('mediapipe','rtmpose'):
            report=json.loads((root/f'{method}_{source}_video_v1'/'report.json').read_text())
            prediction=report['frames'][idx]; assert prediction['input_sha256']==digest
            results.append(prediction)
        panels=[im]+[draw_prediction(im,r['hands']) for r in results]
        crop=(round(roi[0]*im.width),round(roi[1]*im.height),round(roi[2]*im.width),round(roi[3]*im.height))
        top=78+row*380; d.text((15,top),f'{source} 第 {idx} 帧：'+title,font=font,fill='white')
        for col,(panel,label) in enumerate(zip(panels,['原始 RGB','MediaPipe','RTMPose'])):
            d.text((col*450+15,top+34),label,font=font,fill='#ffd66c')
            zoom=ImageOps.contain(panel.crop(crop),(430,300))
            board.paste(zoom,(col*450+(450-zoom.width)//2,top+70+(300-zoom.height)//2))
        records.append({'source':source,'frame':idx,'display_crop_normalized':roi,
            'input_sha256':digest,'selection':'post-hoc failure explanation only','model_input_crop_changed':False})
    board.save(output/'failure_closeups.png')
    (output/'cases.json').write_text(json.dumps(records,indent=2)); print(output)


if __name__=='__main__': main()
