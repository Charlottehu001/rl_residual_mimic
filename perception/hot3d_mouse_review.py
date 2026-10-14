"""Deliver raw mouse input and hand predictions, retaining empty frames."""
import json
from pathlib import Path
from html.parser import HTMLParser
import hashlib
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path('artifacts/rgb_only/hot3d_long_v1/P0001_10a27bf7/raw_v1')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    inputs=json.loads((ROOT/'mouse_input/rgb_manifest.json').read_text())
    loc=json.loads((ROOT/'hand_locator/report.json').read_text())
    mesh=json.loads((ROOT/'wilor/report.json').read_text())
    assert loc['manifest_sha256']==mesh['manifest_sha256']==sha(ROOT/'mouse_input/rgb_manifest.json')
    assert len(inputs['frames'])==len(loc['frames'])==len(mesh['frames'])==180
    right=[]
    for a,b,c in zip(inputs['frames'],loc['frames'],mesh['frames']):
        assert a['image']==b['image']==c['image']
        assert sha(ROOT/'mouse_input'/a['image'])==a['input_sha256']==b['input_sha256']==c['input_sha256']
        assert c['hand_count']==len(b['hands'])
        n=sum(h['handedness']=='Right' for h in b['hands']);right.append(n)
        p=ROOT/'wilor'/(Path(a['image']).stem+'_predicted_mesh.npz')
        if c['hand_count']:
            with np.load(p,allow_pickle=False) as z:
                assert z['vertices'].shape==(c['hand_count'],778,3) and np.isfinite(z['vertices']).all()
                assert int(np.sum(z['right']))==n
        else:assert not p.exists()
    checks={}
    for name in ['mouse_input/input.mp4','hand_locator/detection_comparison.mp4','wilor/continuous.mp4']:
        with imageio.get_reader(ROOT/name) as r:n=sum(1 for _ in r)
        assert n==180;checks[name]=n
    stages=[]
    for title,a,b in [('开始与接近前',0,30),('接近与抓起线索',30,75),('持物与搬运线索',75,140),('放置与撤手线索',140,180)]:
        stages.append({'manual_approximate_stage':title,'frames':[a,b],'unique_predicted_right':sum(n==1 for n in right[a:b]),'total_frames':b-a})
    out=ROOT/'review';out.mkdir(exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24)
    board=Image.new('RGB',(1200,4*850),'#14202e');d=ImageDraw.Draw(board)
    for j,(i,note) in enumerate([(59,'接近时可见右手，却没有预测网格'),(75,'持物：检查手指与物体边缘，不把叠加当真实接触'),(119,'搬运：白底侧视图来自预测，不是另一视角真值'),(145,'放置附近：仍须检查遮挡与精确释放时刻')]):
        im=Image.open(ROOT/'wilor'/f'{i:06d}_viz.png').convert('RGB')
        im=ImageOps.contain(im,(1200,810));im.save(out/f'{i:06d}_viz.jpg',quality=92)
        board.paste(im,(0,j*850+40));d.text((10,j*850+4),f'RGB {i} | {note}',font=font,fill='white')
    board.save(out/'hand_stages.jpg',quality=91)
    report={'hand_mesh_summary':mesh['summary'],'right_prediction_stages':stages,'video_decode_checks':checks,
            'unique_right_frames':sum(n==1 for n in right),'right_missing_frames':sum(n==0 for n in right),
            'duplicates_right_frames':sum(n>1 for n in right),'gt_used':False,'accuracy_measured':False,
            'not_done':['object mesh/pose','hand-object alignment/contact','robot mapping/execution'],
            'cautions':['stage boundaries are approximate manual RGB descriptions','initial empty detections can be true absence; frame59 visibly misses hand',
                        'fisheye RGB retained; model assumed projection and scale unverified','pretraining overlap unknown',
                        'raw and preview both1408x1408; not a resolution improvement']}
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>鼠标：原始RGB与手预测</title>
<style>body{max-width:1250px;margin:30px auto;padding:20px;background:#14202e;color:white;font:19px/1.7 sans-serif}img,video{max-width:100%}a{color:#8ee6ff}</style>
<h1>鼠标45–51秒：原始RGB → 手位置 → 手网格</h1>
<p>原始记录已通过官方SHA-1校验，只有main_vrs；未下载手物标注或CAD。原始与预览同为1408×1408，不是分辨率提升。四个固定时刻通过RGB对照，顺时针旋转90°；原始鱼眼畸变保留，不用相机标定。读取库会解析容器配置，但未请求标定/姿态API输出用于推理。</p>
<img src="../rgb_check/raw_vs_preview.jpg"><p>180张连续原始图，约44.99985–50.96651秒，视频按30fps显示；没有补帧。</p>
<video controls preload="metadata" src="../mouse_input/input.mp4"></video>
<h2>预测手位置：框只是模型猜测</h2><p>WiLoR作者检测器从RGB预测左右手框，再由WiLoR网络输出三维手表面。使用已有公开权重，无训练、无人工补框、无补帧。133/180帧有至少一只手，213个手实例；这些数字是输出覆盖，不是准确率。初始34帧全空不等于34帧漏手，但第59帧可见右手而没有检测，是实际失败。</p>
<video controls preload="metadata" src="../hand_locator/detection_comparison.mp4"></video>
<h2>预测手表面：看漏检，也看对齐误差</h2><p>上排左原图、右预测叠加；下排局部原图、叠加、预测侧视图。原图栏0 hands指未画框，不是标注无手。白底侧视图只是预测网格换角度，不能证明被挡手指正确。</p>
<video controls preload="metadata" src="../wilor/continuous.mp4"></video><img src="hand_stages.jpg">
<p>当前仅完成手侧初始验证；没有物体网格、位姿、手物三维接触或仿真。模型采用假设投影/尺度，未校正鱼眼。下一步先处理抓起阶段可见手却漏检的问题，或明确有限人工提示作为单独对照，不将猜出的接触直接发送机器人。</p>
<a href="audit.json">本轮统计与解码检查</a> · <a href="../../../../candidates_v2.html">候选筛查</a></html>'''
    # Correct relative path from sequence/raw_v1/review to long root.
    page=page.replace('../../../../candidates_v2.html','../../../candidates_v2.html')
    (out/'index.html').write_text(page)
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('href','src'):assert (out/v).is_file(),v
    Links().feed(page)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
