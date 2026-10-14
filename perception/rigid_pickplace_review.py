"""Honest bounded screening delivery, with no untested mesh-quality ranking."""
import json
from html.parser import HTMLParser
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from perception.grasp_candidate_review import f,sha
from perception.rigid_pickplace_screen import DEST

OBS={
'001850':('扁长键盘','双手托举，片段末尾仍在手中。'),
'001851':('扁长键盘','开头已持物，后段放下；缺独立初始抓取。'),
'001852':('白板上的块状物','贴着白板操作，不是桌面抓放。'),
'001856':('黑色薄板与笔','双手/多物体功能操作，初始已持物。'),
'001887':('白色杯、黑色带把容器','换物和倾转；并非一个简单刚体完整搬运。'),
'001888':('白色杯、桌上方块与黑色薄板','连续末50帧复核：右手主要转向黑色薄板，不能把旁边方块计作已完成抓放。前段杯具双手操作。'),
'001889':('黑色薄板、彩色方块','薄板双手功能操作；方块不是独立完整单物体任务。'),
'002197':('带把杯','开头已持杯，反复翻转靠近脸部，非简单搬运。'),
'002198':('带把杯、彩色方块','杯子开头已持；方块有双手旋转，不能认定简单单手抓放。'),
'002200':('玩具房屋与另一物体','双手、多物体互动，轮廓与突出结构复杂。'),
'002348':('碗、工具和内容物','工具操作和内容物，非单刚体搬运。'),
'002349':('水果样物体、碗和工具','外形多样但RGB不能确认刚性，且涉及工具和多物体。'),
'002351':('带把壶状物','双手拿起翻转，末尾没有放下。'),
'002201':('玩具房屋与另一物体','双手、多物体持续操作，不能独立为简单抓放。'),
'002202':('玩具房屋与另一物体','初始已操作，持续互动，单物体完整抓放未建立。'),
'002352':('带把壶状物','开头已持物，持续双手翻转。'),
'002353':('带把壶、彩色方块','壶是已持物后放下；方块之后双手操作，缺简单完整独立周期。'),
}


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):self.links.extend(v for k,v in attrs if k in ['src','href'])


def main():
    rows=[];verified=0
    for number,(obj,reason) in OBS.items():
        folder=DEST/'screen'/('hot3d_clip-'+number);m=json.loads((folder/'rgb_manifest.json').read_text())
        assert m['annotation_payloads_read'] is False
        for r in m['frames']:
            assert sha(folder/r['image'])==r['input_sha256'];verified+=1
        rows.append({'clip':number,'observed_object':obj,'decision':'not promoted to qualified pick/place',
                     'reason':reason,'evidence':str(folder/'timeline.jpg'),'rgb_frames_screened':len(m['frames']),
                     'review_scope':'20 uniform RGB frames, exploratory qualitative review; not exhaustive frame-by-frame action labeling'})
    # Representative shape evidence, not a collection of approved examples.
    chosen=[('001888',18,'桌上方块：未建立抓放动作'),('001889',9,'薄板候选：双手、薄边'),
            ('002351',10,'壶状候选：把手、空腔、双手'),('002200',8,'不规则玩具：突出结构复杂')]
    board=Image.new('RGB',(1500,1040),'#14202e');d=ImageDraw.Draw(board)
    d.text((20,10),'看到了形状多样性 ≠ 找到了合格的单手抓放示范',font=f(31),fill='#ffda92')
    for j,(number,idx,label) in enumerate(chosen):
        folder=DEST/'screen'/('hot3d_clip-'+number);m=json.loads((folder/'rgb_manifest.json').read_text())
        row=m['frames'][idx];im=Image.open(folder/row['image']).convert('RGB')
        crop=(130,300,940,960) # Display-only enlargement, not a model input.
        tile=ImageOps.contain(im.crop(crop),(730,380));x=j%2*750;y=70+j//2*470
        board.paste(tile,(x+(750-tile.width)//2,y+50))
        d.text((x+10,y),label,font=f(25),fill='white')
        d.text((x+10,y+435),f'clip {number} | RGB {row["source_index"]} | 未通过完整动作门槛',font=f(20),fill='#9bdff3')
    board.save(DEST/'shape_candidates_not_qualified.jpg',quality=93)
    details=[];videos={}
    for number in ['001888','002198']:
        folder=DEST/'windows'/('hot3d_clip-'+number)/'000000_end'
        m=json.loads((folder/'rgb_manifest.json').read_text());assert len(m['frames'])==150
        for r in m['frames']:assert sha(folder/r['image'])==r['input_sha256'];verified+=1
        # All-frame contact sheets preserve evidence; not claimed as manually reviewed in entirety.
        for start in [0,50,100]:
            sheet=Image.new('RGB',(2000,10*230),'#14202e')
            for j,i in enumerate(range(start,start+50)):
                im=Image.open(folder/f'{i:06d}.png').convert('RGB').crop((130,300,940,960))
                tile=ImageOps.contain(im,(390,200));x=j%5*400;y=j//5*230
                sheet.paste(tile,(x,y+25));ImageDraw.Draw(sheet).text((x+4,y),f'{number} RGB {i}',font=f(18),fill='white')
            name=f'detail_{number}_{start:03d}.jpg';sheet.save(DEST/name,quality=90);details.append(name)
        with imageio.get_reader(folder/'rgb.mp4') as reader:
            count=sum(1 for _ in reader);assert count==150
        videos[number]={'decoded_frames':count,'sha256':sha(folder/'rgb.mp4')}
    result={'screened_clips':len(rows),'screened_images':340,'fully_exported_clips':2,'new_qualified_examples':0,
            'four_shape_goal_complete':False,'gt_used':False,'new_mesh_inference':False,'new_robot_execution':False,
            'criteria':['one active hand and one rigid target','complete approach/pick/place/withdrawal',
                        'unoccluded reference, observable surface and sufficient image size',
                        'gripper clearance and scale separately require validation'],
            'rows':rows,'rgb_hashes_verified':verified,'videos':videos,
            'decision':'Do not force four classes from unsuitable short windows; prioritize longer RGB demonstrations next. Existing black cup remains conditional, not a new approved example.'}
    (DEST/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>刚体简单抓放：候选与缺口</title><style>body{max-width:1400px;margin:30px auto;background:#14202e;color:white;font:19px/1.7 sans-serif;padding:20px}img,video{max-width:100%}a{color:#9bdff3}td,th{border:1px solid #668;padding:10px}table{border-collapse:collapse}</style>',
          '<h1>刚体简单抓放：先检查动作，再比较手和物体网格</h1><p>本轮13段本地短片＋4段补充短片，340张均匀取样图；2段另完整导出150帧。没有新增满足全部条件的案例，尚未完成四类形状目标。不把存在某种形状等同于动作或网格合格。</p>',
          '<img src="shape_candidates_not_qualified.jpg"><h2>逐例证据</h2><table><tr><th>片段</th><th>RGB物体描述</th><th>未入选原因</th></tr>']
    for r in rows:page.append(f'<tr><td><a href="screen/hot3d_clip-{r["clip"]}/timeline.jpg">{r["clip"]}</a></td><td>{r["observed_object"]}</td><td>{r["reason"]}</td></tr>')
    page+=['</table><h2>两段连续RGB复核入口</h2><p>30fps为展示假设。没有拼接相邻编号片段；完整解码不等于动作通过或手部准确。下方提供全部帧接触表供复核，不能把稀疏目视筛查描述为人工逐帧接触标注。</p>']
    for number in videos:page.append(f'<h3>{number}</h3><video controls preload="metadata" src="windows/hot3d_clip-{number}/000000_end/rgb.mp4"></video>')
    for name in details:page.append(f'<p><a href="{name}">{name}：连续50帧放大</a></p>')
    page+=['<h2>下一步</h2><p>优先筛更长的原始RGB，寻找简单盒块、圆柱、厚板和一体不规则刚体的单手完整搬运。先定动作窗口，再运行已有手网格模型及物体分割/重建。不继续把黑杯作为唯一主线，不用GT姿态或CAD筛选。</p><p><a href="report.json">机器可读报告</a> · <a href="https://github.com/facebookresearch/hot3d/tree/main/hot3d/clips">官方文档：每片150帧/5秒</a></p></html>']
    page='\n'.join(page);(DEST/'index.html').write_text(page)
    parser=Links();parser.feed(page)
    for link in parser.links:
        if not link.startswith('https://'):assert (DEST/link).exists(),link
    print(json.dumps({'clips':len(rows),'rgb_hashes_verified':verified,'videos':videos,'new_qualified':0,'links':len(parser.links)}),flush=True)


if __name__=='__main__':main()
