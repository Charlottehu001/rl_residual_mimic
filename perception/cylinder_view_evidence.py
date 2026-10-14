from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
import json
r=Path('artifacts/rgb_only/contact_cylinder_v1');o=r/'multiframe_evidence_v1';o.mkdir(exist_ok=False)
f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
b=Image.new('RGB',(1500,1040),'#142331');d=ImageDraw.Draw(b)
notes=['0：无手遮挡；可见罐盖和正面','30：手接近；右侧轮廓受遮挡','60：手持；右侧/背面不可直接测','90：手持；可见面变化且有遮挡','149：放置后；人工选回正确罐子']
rows=[]
for j,i in enumerate([0,30,60,90,149]):
 s=r/('object_segmentation_reviewed' if i==149 else 'object_segmentation');row=next(x for x in json.loads((s/'report.json').read_text())['frames'] if x['image']==f'{i:06d}.png')
 im=Image.open(r/'input'/row['image']).convert('RGB').crop(row['crop_xyxy']);tile=ImageOps.contain(im,(440,385));x=j%3*500;y=j//3*500
 b.paste(tile,(x+(480-tile.width)//2,y+70));d.text((x+10,y+15),notes[j],font=f,fill='white');rows.append({'frame':i,'manual_rgb_observation':notes[j],'mask_source':str(s),'manual_identity_selection':i==149})
d.text((1010,550),'120：原检测框认成纸盒，拒绝使用',font=f,fill='#ffb8a1')
d.text((1010,600),'多帧 ≠ 已知相机角度',font=f,fill='white');d.text((1010,645),'不同大小 ≠ 真实尺寸变化',font=f,fill='white');d.text((1010,690),'手挡住的边 ≠ 物体表面',font=f,fill='white')
d.text((15,1000),'实际RGB裁剪，保持长宽比例；人工观察不是标注真值，尚无多视角三维恢复。',font=f,fill='#ffdf91')
b.save(o/'views.jpg',quality=94);(o/'observations.json').write_text(json.dumps({'gt_inputs_used':False,'uses_future_frames':True,'frames':rows,'geometry_recovered':False},ensure_ascii=False,indent=2))
