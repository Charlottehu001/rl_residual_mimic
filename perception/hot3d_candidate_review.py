"""Evidence-backed review of the second bounded HOT3D preview batch."""
import json
from html.parser import HTMLParser
from pathlib import Path
import imageio.v2 as imageio
from perception.grasp_candidate_review import sha

ROOT=Path('artifacts/rgb_only/hot3d_long_v1')
SEQUENCES=['P0001_10a27bf7','P0002_016222d1','P0003_1fa0bb65']
CASES=[
 ('P0001_10a27bf7/mouse_45_51','优先动作候选：鼠标','桌面初始状态、右手接近、拿起转动、移向架子、撤手可见。放置区靠近右侧边缘，精确释放与接触未验证。不是手网格或机器人验收通过。'),
 ('P0002_016222d1/cylinder_66_74','保留干扰案例：圆柱罐','右手把罐移向架子，左手同时拿起另一只瓶子；不是最干净的单物体首例。'),
 ('P0001_10a27bf7/dumbbell_23_31','形状备选：哑铃状物体','有拿起放桌，但搬运时手物多次靠近画面边缘，放下后另一只手靠近。质量、材质、夹爪余量未知。'),
 ('P0002_016222d1/cylinder_31_37','不作简单抓放：圆柱罐倾斜','连续图显示罐在盘上方倾斜摆动，疑似倾倒/撒料，不能把用途改写成单纯拿起查看。'),
 ('P0001_10a27bf7/mouse_48_56','保留错误窗口与更正','起点时鼠标已拿起，后半段搬的是键盘。不可拼成鼠标完整抓放，已另存45–51秒窗口。'),
]


class Links(HTMLParser):
    def __init__(self): super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links.extend(v for k,v in attrs if k in ('src','href'))


def main():
    audits=[];count=0
    for name in SEQUENCES+[r[0] for r in CASES]:
        folder=ROOT/name;m=json.loads((folder/'rgb_manifest.json').read_text())
        assert m.get('gt_used',m.get('gt_payloads_read')) is False
        assert m['camera_parameters_used'] is False
        rows=m['frames']
        assert all(b['source_time_s']>a['source_time_s'] for a,b in zip(rows,rows[1:]))
        for row in rows:assert sha(folder/row['image'])==row['sha256'];count+=1
        item={'path':name,'rgb_files':len(rows),'manifest_sha256':sha(folder/'rgb_manifest.json')}
        if 'decoded_output_frames' in m:
            with imageio.get_reader(folder/'rgb.mp4') as reader:n=sum(1 for _ in reader)
            assert n==len(rows)==m['decoded_output_frames'];item['decoded_video_frames']=n
        audits.append(item)
    report={'selection':'first eligible manifest sequence per P0001/P0002/P0003 prefix; previous tutorial sequence excluded; fixed before RGB screening',
            'new_preview_sequences':SEQUENCES,'screening_frames':90,'verified_rgb_files':count,
            'overlapping_windows_not_independent':True,'audits':audits,'cases':CASES,
            'review_scope':'all displayed timelines reviewed; continuous videos decoded, not exhaustive manual frame/contact annotation',
            'raw_vrs_downloaded_this_round':False,'mesh_inference_run':False,'robot_executed':False,
            'easy_to_operate_validated_cases':0,'four_shape_goal_complete':False,
            'download_failure':'P0001 first connection BrokenPipeError; retry passed official SHA-1',
            'next_step':'prioritize fixed mouse45–51 RGB window for original-recording inspection and hand/object prediction; do not read GT or change task intent'}
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>多形状刚体：第二批真实筛查</title><style>body{max-width:1250px;margin:30px auto;padding:20px;background:#14202e;color:white;font:19px/1.7 sans-serif}img,video{max-width:100%}a{color:#8ee6ff}</style>',
          '<h1>第二批：三条长RGB预览、五个连续复核窗口</h1><p>先按清单顺序为P0001/P0002/P0003各固定一条新记录，再看RGB。共90张均匀粗筛图，不能当作连续动作标注。五个窗口1080帧，其中鼠标窗口重叠，不能算独立样本。全部为官方预览，不是原始VRS。</p>',
          '<p>结果：鼠标45–51秒优先进入下一步感知验证；圆柱罐和哑铃状物体保留条件候选。没有任何新案例通过手网格、物体几何或机器人验证；四类刚体目标未完成。板擦、方块、包装盒仍只是粗筛线索。</p>']
    for name,title,note in CASES:
        page.extend([f'<h2>{title}</h2><p>{note}</p>',f'<video controls preload="metadata" src="{name}/rgb.mp4"></video>',f'<a href="{name}/timeline.jpg"><img src="{name}/timeline.jpg"></a>'])
    for name in SEQUENCES:
        page.append(f'<h2>完整粗筛：{name}</h2>')
        for start in ('000','015'):page.append(f'<img src="{name}/timeline_{start}.jpg">')
    page.append('<p>未使用GT、相机参数、CAD、已知尺寸或标注衍生筛选。阶段描述为助手人工RGB观察，不是自动接触标签。下一步检查优先窗口原始RGB和手物预测，不跳到仿真。</p><a href="candidate_review.json">检查记录</a> · <a href="index.html">第一批入口</a></html>')
    (ROOT/'candidate_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    text='\n'.join(page);(ROOT/'candidates_v2.html').write_text(text)
    parser=Links();parser.feed(text)
    for link in parser.links:assert (ROOT/link).is_file(),link
    print(json.dumps({'verified_rgb_files':count,'checked_links':len(parser.links),'video_frames':1080}))


if __name__=='__main__':main()
