"""Manual RGB shape-family inventory, not automatic classification or dataset census."""
import json
from pathlib import Path
from html.parser import HTMLParser
from PIL import Image,ImageDraw,ImageFont,ImageOps

BASE=Path('artifacts/rgb_only')
LONG=BASE/'hot3d_long_v1'
OUT=BASE/'shape_inventory_v1'
# Frozen manual taxonomy of observed silhouettes/structure; geometry/rigidity unverified.
CASES=[
 ('box','盒块类','方块；包装盒也归此类','P0003_1fa0bb65',24.5,'方块是否旋拧/换手未复核；包装盒刚性未知'),
 ('cylinder','圆柱类','圆柱罐','P0002_016222d1',69.23,'搬运有另一只手同时操作；倾倒段排除'),
 ('shouldered_bottle','带肩瓶类','有收窄瓶颈的瓶子','P0002_016222d1',73.3,'完整单手动作、刚性、尺度待验证'),
 ('thin_plate','薄板类','手机；不按品牌计数','P0003_c701bd11',16.,'薄边贴桌，夹指插入余量未知'),
 ('dumbbell','两端膨大型','哑铃状物体','P0001_10a27bf7',95.2,'边缘截断/接触可见性问题；重量未知'),
 ('rounded_body','圆润不规则主体','鼠标','P0001_10a27bf7',49.67,'固定45–51秒原始RGB已跑手网格，抓起漏检和放置错位未通过'),
 ('handled_hollow','带把中空类','杯、壶；本轮不细分','P0003_c701bd11',32.,'把手/内腔遮挡；已有杯重建失败，简化实心杯身不算完整形状'),
]


def main():
    OUT.mkdir(exist_ok=True)
    font=lambda n:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n)
    board=Image.new('RGB',(1600,4*560),'#14202e');draw=ImageDraw.Draw(board);rows=[]
    for j,(key,label,obj,seq,t,blocker) in enumerate(CASES):
        folder=LONG/seq;m=json.loads((folder/'rgb_manifest.json').read_text())
        assert m['gt_payloads_read'] is False
        r=min(m['frames'],key=lambda x:abs(x['source_time_s']-t));source=folder/r['image']
        im=Image.open(source).convert('RGB');im=ImageOps.contain(im,(770,410));x=j%2*800;y=j//2*560
        board.paste(im,(x+(800-im.width)//2,y+75))
        draw.text((x+15,y+5),f'{j+1}. {label} | 候选，未验收',font=font(28),fill='#ffdc96')
        draw.text((x+15,y+42),obj,font=font(22),fill='white')
        draw.text((x+15,y+495),f'{seq} | {r["source_time_s"]:.2f}s',font=font(22),fill='white')
        rows.append({'family_id':key,'manual_family':label,'example':obj,'source_image':str(source),
                     'source_time_s':r['source_time_s'],'manual_rgb_only':True,'qualified_sequence':False,
                     'accepted_object_mesh':False,'full_pipeline_isaac_verified':False,'blocker':blocker})
    draw.text((815,3*560+120),'7 类只是已观察到的外形类别',font=font(28),fill='#ffdc96')
    draw.text((815,3*560+190),'合格网格：0 类；完整流程验收：0 类',font=font(26),fill='white')
    draw.text((815,3*560+255),'另有 1 个简化杯身物理原型，不混计',font=font(25),fill='white')
    draw.text((815,3*560+320),'不是数据集全部物体/形状的统计',font=font(25),fill='white')
    board.save(OUT/'shape_families.jpg',quality=92)
    proxy=BASE/'hand_bench/single_gripper_v1/isaac_rgb_v3/rgb_body_proxy.usda'
    assert proxy.is_file()
    report={'scope':'current visually reviewed HOT3D RGB candidates; not full HOT3D or all three datasets',
            'taxonomy':'manual coarse geometry families; box includes thick slabs; mugs/kettles grouped; thin phones separate; not measured mesh clustering',
            'observed_candidate_families':len(rows),'qualified_sequence_families':0,'accepted_object_mesh_families':0,
            'full_rgb_hand_object_to_isaac_verified_families':0,
            'separate_approximate_proxy_physics_prototypes':1,'proxy_asset':str(proxy),
            'proxy_limitations':'solid cup-body approximation; no handle/cavity; assumed scale/mass/friction; privileged simulated object pose; not full RGB recovery',
            'required_gates':['RGB action and hand prediction usable','object shape/pose and hand-object alignment validated within disclosed uncertainty',
                              'mesh import/scale/collision properties audited','actual grasp hold release checked'],
            'rows':rows}
    (OUT/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>形状与Isaac验收清单</title><style>body{max-width:1500px;margin:30px auto;padding:20px;background:#14202e;color:white;font:19px/1.7 sans-serif}img{max-width:100%}a{color:#8ee6ff}td,th{padding:12px;border:1px solid #667}</style>',
          '<h1>形状统计：先分清发现、网格和物理验收</h1><p>当前已观察到7个人工粗分外形类别；不是数据集全部形状数，不是7个合格刚体。几何刚性、实际尺寸和夹爪余量不能仅凭类别认定。同一物体多帧或多次重建只算一次，不按网格文件数计数。</p>',
          '<p>当前满足全部门槛的示范类别0，可接受的完整预测物体网格类别0，完整RGB手物到Isaac流程验收0。另有1个简化实心杯身的物理原型，不能算完整杯形恢复或成功率。</p><img src="shape_families.jpg">',
          '<table><tr><th>形状类</th><th>例子</th><th>未通过原因</th></tr>']
    for row in rows:page.append(f'<tr><td>{row["manual_family"]}</td><td>{row["example"]}</td><td>{row["blocker"]}</td></tr>')
    page+=['</table><h2>后续交付顺序</h2><p>固定RGB片段 → 验证手预测 → 提取预测物体网格/位姿并统一手物坐标尺度 → 导出Isaac可读资产 → 检查碰撞/落稳 → 实际抓起保持释放。仅导入能显示不算物理验证。手网格用于示范/接触参考，不当成机器人控制指令。</p>',
           '<p>默认仍是RGB-only：不得拿数据集CAD/姿态或已知尺寸填充缺口。尺度、质量、摩擦等未恢复的量应单列为假设。暂不将已知失败形状作为合格资产导入；调试导入也必须单独标记。</p>',
           '<p><a href="inventory.json">机器可读计数清单</a> · <a href="../hot3d_long_v1/P0001_10a27bf7/raw_v1/review/index.html">鼠标手预测实际失败</a> · <a href="../hand_bench/single_gripper_v1/isaac_rgb_v3/explained.html">旧杯身近似物理原型</a></p></html>']
    html='\n'.join(page);(OUT/'index.html').write_text(html)
    class Check(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href'):assert (OUT/v).is_file(),v
    Check().feed(html)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','required_gates')},ensure_ascii=False))


if __name__=='__main__':main()
