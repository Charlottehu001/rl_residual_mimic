"""Deliver existing motion windows without claiming object identities."""
import json
import imageio.v2 as imageio
from PIL import Image
from perception.interaction_motion_audit import DEST

def main():
    sections=[]; summaries=[]
    board=Image.new('RGB',(1104,780*5))
    with imageio.get_writer(DEST/'all_windows.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for slot,start in enumerate([0,30,60,90,120]):
            folder=DEST/f'{start:06d}'
            report=json.loads((folder/'report.json').read_text())
            n=0
            with imageio.get_reader(folder/'motion.mp4') as reader:
                for frame in reader: writer.append_data(frame);n+=1
            assert n==report['decoded_frames']==30
            picture=folder/f'frame_{start+14:06d}.jpg'
            board.paste(Image.open(picture),(0,slot*780))
            passed=sum(r['passes_exploratory_gate'] for r in report['candidates'])
            summaries.append(dict(start=start,candidates=len(report['candidates']),passing_regions=passed,frames=n))
            sections.append(f'<h2>帧{start}–{start+29}：{passed}个初筛区域</h2><img src="{start:06d}/{picture.name}"><video controls src="{start:06d}/motion.mp4"></video><a href="{start:06d}/report.json">全部候选与逐帧记录</a>')
    with imageio.get_reader(DEST/'all_windows.mp4') as reader: decoded=sum(1 for _ in reader)
    assert decoded==150
    board.save(DEST/'overview.jpg',quality=90)
    result=dict(windows=summaries,decoded_frames=decoded,unique_objects=None,identity_complete=False,rl_reward_ready=False)
    (DEST/'delivery.json').write_text(json.dumps(result,indent=2))
    (DEST/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>无类别运动诊断</title><style>body{background:#142231;color:white;max-width:1104px;margin:auto;font:18px sans-serif}img,video{width:100%}a{color:cyan}</style><h1>全候选短窗运动诊断</h1><p>只读取RGB、预测手框及无类别SAM候选；视频窗口本身此前人工选择。没有指定目标类别、左右手、几何或读取GT。</p><p>跟踪区域纹理点，扣除手框外点估计的整体二维运动。至少6个有效点、运动残差中位数≥2像素、离任一手框中位距离≤50像素，29次变化中至少5次满足即初筛通过。是工程规则，不是接触概率。远近视差、手臂和重复区域均可误选。</p><p>第0窗首选为手/前臂；60窗罐身与盖子进入前列，左手/前臂仍混入。此为目视诊断，不是精度评分。15个通过区域不是15个物体。</p><p>每30帧重新起始，编号只在窗口内有效；排序使用未来帧。尚无跨窗口身份、三维运动或可用RL奖励。</p><video controls src="all_windows.mp4"></video>'''+''.join(sections)+'</html>')
    print(json.dumps(result))

if __name__=='__main__':main()
