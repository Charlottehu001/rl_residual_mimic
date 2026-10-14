"""Deliver actual long-video evidence with explicit coverage and failed gates."""
import json
from html.parser import HTMLParser
import numpy as np
from PIL import Image,ImageDraw,ImageOps
import imageio.v2 as imageio
from perception.rigid_long_rgb import ROOT
from perception.grasp_candidate_review import f,sha


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):self.links.extend(v for k,v in attrs if k in ('href','src'))


def main():
    paths=['screen/P02_01_0_300','screen/P03_02_10_130','windows/P02_01_30_45']
    audits=[];count=0
    for name in paths:
        folder=ROOT/name;m=json.loads((folder/'rgb_manifest.json').read_text())
        assert m['annotation_payloads_read'] is False and m['gt_inputs_used'] is False
        rows=m['frames'];times=np.array([r['source_time_seconds'] for r in rows]);assert np.all(np.diff(times)>0)
        for r in rows:assert sha(folder/r['image'])==r['input_sha256'];count+=1
        row={'path':name,'frames':len(rows),'first_source_s':float(times[0]),'last_source_s':float(times[-1]),
             'source_duration_s':m['source_duration_seconds'],'continuous':m['sequence_contiguous'],
             'downloaded_bytes':m['downloaded_bytes'],'manifest_sha256':sha(folder/'rgb_manifest.json')}
        if m['sequence_contiguous']:
            steps=np.diff(times);assert np.allclose(steps,1/m['playback_fps'],atol=2e-5)
            with imageio.get_reader(folder/'rgb.mp4') as reader:decoded=sum(1 for _ in reader)
            assert decoded==len(rows);row.update(decoded_video_frames=decoded,max_timestep_error_s=float(np.max(np.abs(steps-1/m['playback_fps']))))
        audits.append(row)
    folder=ROOT/'windows/P02_01_30_45';m=json.loads((folder/'rgb_manifest.json').read_text());rows=m['frames']
    # Approximate visual narrative, not inferred or annotated contact state.
    key=[(34.7,'接近：手伸向柜内碗'),(35.5,'抓持：可见手与碗沿'),(36.3,'取出：碗离开堆叠'),
         (37.9,'搬运：物体在下沿被截断'),(40.0,'接近台面：可见持碗'),(44.2,'后续画面：碗留在台面')]
    board=Image.new('RGB',(1600,3*540+90),'#14202e');draw=ImageDraw.Draw(board)
    draw.text((20,15),'长视频中的碗搬运候选：动作线索较全，但接触仍有缺口',font=f(30),fill='#ffda92')
    stage=[]
    for j,(t,label) in enumerate(key):
        r=min(rows,key=lambda r:abs(r['source_time_seconds']-t));im=Image.open(folder/r['image']).convert('RGB')
        tile=ImageOps.contain(im,(780,450));x=j%2*800;y=85+j//2*540
        board.paste(tile,(x+10,y+45));draw.text((x+10,y),f'{r["source_time_seconds"]:.2f}s | {label}',font=f(25),fill='white')
        stage.append({'time_s':r['source_time_seconds'],'image':r['image'],'manual_description':label})
    board.save(ROOT/'bowl_candidate_stages.jpg',quality=93)
    report={'status':'long RGB acquired, one conditional action candidate; no newly qualified mesh/grasp case',
        'four_shape_goal_complete':False,'new_qualified':0,'audits':audits,'verified_rgb_files':count,
        'stages':stage,'visual_review_scope':'sparse full-video screening plus selected continuous-window keyframes, not exhaustive manual contact labels',
        'candidate_blockers':['contact and object clipped by image boundary during transport',
                              'single-hand identity throughout transfer not confirmed','release instant not clearly observed',
                              'stacked initial objects; initial geometry partially occluded; scale and gripper clearance unknown'],
        'hot3d_long_access':'official registration/download-links JSON needed; none found in project; no registration attempted',
        'failures':['initial P03 0-300 read interrupted, two PNGs lack complete manifest and are excluded',
                    'initial P02 interruption was recovered by decoder; completed47-sample manifest validated separately'],
        'gt_used':False,'mesh_inference_run':False,'robot_executed':False}
    (ROOT/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>长RGB筛查与动作候选</title><style>body{max-width:1400px;margin:30px auto;background:#14202e;color:white;font:19px/1.7 sans-serif;padding:20px}img,video{max-width:100%}a{color:#9bdff3}</style>',
          '<h1>从5秒窗口转到较长RGB：还缺什么证据？</h1><p>P02完整源视频约233秒，每5秒取样，共47张；P03只筛10–130秒，共24张，不是其完整视频。先读像素找动作，不使用动作标签或手物标注。</p>',
          '<h2>待核实候选：柜内取碗，搬向台面</h2><p>30–45秒连续899帧，原视频约59.94fps。阶段由助手目视解释，不是自动接触标签。转身时手物落到画面下沿，不能确认全程单手；放置瞬间不清楚，后续可见碗留在桌上。</p>',
          '<video controls preload="metadata" src="windows/P02_01_30_45/rgb.mp4"></video><img src="bowl_candidate_stages.jpg">',
          '<h2>为什么不立即提取网格？</h2><p>长视频解决了动作被5秒截断的问题，但未解决手物接触不可见。当前仅保留候选，不算合格案例；不把模型补出的手或背面当真实观察。四类刚体目标尚未完成。</p><h2>长时间线证据</h2>']
    for name in paths[:2]:
        page.append(f'<h3>{name}</h3>')
        for p in sorted((ROOT/name).glob('timeline_*.jpg')):page.append(f'<a href="{p.relative_to(ROOT)}"><img src="{p.relative_to(ROOT)}"></a>')
    page+=['<h2>下一步与访问条件</h2><p>优先取得HOT3D原始长记录的合法下载清单，或继续在现有长RGB来源找接触持续可见的简单盒块/圆柱搬运。不要把仍未合格的碗作为唯一主线。已有测试示例VRS文件不能当作全量长记录已获得。</p>',
           '<p><a href="https://github.com/facebookresearch/hot3d#step-2-sign-up-and-get-the-download-links-file">官方长记录访问流程</a> · <a href="review.json">实际覆盖与失败记录</a> · <a href="../rigid_pickplace_v1/index.html">上一轮短片筛查</a></p></html>']
    page='\n'.join(page);(ROOT/'index.html').write_text(page);parser=Links();parser.feed(page)
    for link in parser.links:
        if not link.startswith('https://'):assert (ROOT/link).exists(),link
    print(json.dumps({'verified_rgb_files':count,'audits':audits,'links':len(parser.links)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
