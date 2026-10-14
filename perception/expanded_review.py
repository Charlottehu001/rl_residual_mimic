"""Detailed real comparisons and integrity metrics for the frozen 5x3x5 experiment."""
from perception.mesh_benchmark import ROOT as REPO
from perception.render_cache import enable
enable()
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np,cv2,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageOps,ImageFont
from yacs.config import CfgNode
from hamer.utils.renderer import Renderer
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1');METHODS=['hamer','wilor','hamba','mobrecon','hawor']
from perception.expanded_summary import names as curated_names
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(n):return ImageFont.truetype(FONT,n)
def longest(flags):
 best=n=0
 for x in flags:n=n+1 if x else 0;best=max(best,n)
 return best

def analyze(name):
 src=ROOT/'inputs'/name;manifest=json.loads((src/'rgb_manifest.json').read_text());loc=json.loads((ROOT/'locators'/name/'report.json').read_text());dirs={m:ROOT/'meshes'/name/m for m in METHODS}
 reports={m:json.loads((p/'report.json').read_text()) for m,p in dirs.items()};N=len(manifest['frames']);assert N==150
 out=ROOT/'comparisons'/name;out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return
 metrics=[]
 for m,r in reports.items():
  assert r['summary']['video_frames_verified']==N
  counts=[f['hand_count'] for f in r['frames']];invalid=0
  for i,n in enumerate(counts):
   if not n:continue
   with np.load(dirs[m]/f'{i:06d}_predicted_mesh.npz') as x:
    assert x['vertices'].shape==(n,778,3);assert np.isfinite(x['vertices']).all();assert np.isfinite(x['camera_translation']).all()
  times=[v for f in r['frames'] for v in f['mesh_forward_ms']][1:]
  metrics.append({'example':name,'method':m,'frames':N,'output_frames':sum(n>0 for n in counts),'output_percent':100*sum(n>0 for n in counts)/N,'predicted_hands':sum(counts),'longest_all_empty':longest(n==0 for n in counts),'frames_2plus':sum(n>=2 for n in counts),'p50_model_ms':float(np.median(times)) if times else None,'p95_model_ms':float(np.percentile(times,95)) if times else None,'mesh_integrity_pass':True,'accuracy':None})
 # Fixed time points, native RGB rerender, per-hand closeups. No inference selection.
 board_rows=[]
 for idx in [0,49,99,149]:
  im=Image.open(src/f'{idx:06d}.png').convert('RGB');panels=[im]
  for m in METHODS:
   mp=dirs[m]/f'{idx:06d}_predicted_mesh.npz';pic=im.copy()
   if mp.exists():
    with np.load(mp) as x:
     r=Renderer(CfgNode({'MODEL':{'IMAGE_SIZE':256},'EXTRA':{'FOCAL_LENGTH':5000}}),faces=x['faces'])
     rgba=r.render_rgba_multiple(x['vertices'],cam_t=x['camera_translation'],render_res=im.size,is_right=x['right'],focal_length=float(x['focal_length']),mesh_base_color=(.55,.8,1.))
     alpha=rgba[:,:,3:]*.4;arr=(np.clip(np.asarray(im)/255*(1-alpha)+rgba[:,:,:3]*alpha,0,1)*255).astype('uint8')
     contours,_=cv2.findContours((rgba[:,:,3]>.1).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(0,240,255),2);pic=Image.fromarray(arr)
   panels.append(pic)
  hands=loc['frames'][idx]['hands']
  rois=[]
  for h in sorted(hands,key=lambda h:h['predicted_box'][0])[:2]:
   b=np.array(h['predicted_box']);c=(b[:2]+b[2:])/2;s=max(b[2:]-b[:2])*1.45;rois.append(tuple(np.r_[c-s/2,c+s/2].astype(int)))
  if not rois:rois=[(0,0,im.width,im.height)]
  for j,roi in enumerate(rois):
   strip=Image.new('RGB',(2400,430),'#14202e');d=ImageDraw.Draw(strip);d.text((12,8),f'{name} frame {idx} hand crop {j+1} | cyan = prediction contour, NOT truth',font=font(22),fill='white')
   for k,(m,pic) in enumerate(zip(['RGB input']+METHODS,panels)):
    d.text((k*400+12,45),m,font=font(22),fill='#ffcc66');tile=ImageOps.contain(pic.crop(roi),(390,340));strip.paste(tile,(k*400+(400-tile.width)//2,82+(340-tile.height)//2))
   board_rows.append(strip)
 board=Image.new('RGB',(2400,430*len(board_rows)),'#14202e')
 for j,pic in enumerate(board_rows):board.paste(pic,(0,j*430))
 board.save(out/'hand_closeups.png',compress_level=1)
 # Synchronized overview, only drawing existing predictions, every input frame retained.
 with imageio.get_writer(out/'five_methods_sync.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as writer:
  for i in range(N):
   canvas=Image.new('RGB',(1800,1060),'#14202e');d=ImageDraw.Draw(canvas)
   for j,m in enumerate(['rgb']+METHODS):
    pic=Image.open(src/f'{i:06d}.png') if m=='rgb' else Image.open(dirs[m]/f'{i:06d}_viz.png').crop((700,65,1400,545))
    tile=ImageOps.contain(pic,(590,475));x=j%3*600;y=j//3*530;canvas.paste(tile,(x+(600-tile.width)//2,y+45+(475-tile.height)//2));label='RGB input' if m=='rgb' else f'{m}: {reports[m]["frames"][i]["hand_count"]} hands';d.text((x+10,y+10),f'{label} | {i}',font=font(22),fill='white')
   writer.append_data(np.asarray(canvas))
   if i in [0,49,99,149]:canvas.save(out/f'{i:06d}_overview.png',compress_level=1)
 with imageio.get_reader(out/'five_methods_sync.mp4') as v:assert v.count_frames()==N
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
 html=f'<!doctype html><meta charset="utf-8"><style>body{{background:#14202e;color:white;font:18px sans-serif;max-width:1800px;margin:20px auto}}video,img{{max-width:100%}}a{{color:#6df}}td,th{{padding:8px;border:1px solid #567}}</style><h1>{name}：五种模型，150帧</h1><p>青色为预测轮廓，不是正确答案。有输出比例不是准确率。空画面可能真实无手。原图与五种预测同步播放。</p><video controls src="five_methods_sync.mp4"></video><h2>固定0/49/99/149帧：逐手高清局部图</h2><a href="hand_closeups.png"><img src="hand_closeups.png"></a><h2>每种方法的原图、表面、侧视图与连续视频</h2>'
 for m in METHODS:html+=f'<p><a href="../../meshes/{name}/{m}/continuous.mp4">{m}：连续详细视频</a> · <a href="../../meshes/{name}/{m}/000099_viz.png">第99帧原图/局部/侧视</a></p>'
 html+='<p>相机与尺度为假设；没有三维精度或接触正确答案评估。模型速度可能受并行运行影响，不作公平速度排名。</p><a href="metrics.json">数值及完整性检查</a>'
 (out/'index.html').write_text(html);(out/'complete.json').write_text(json.dumps({'frames_verified':N,'methods':METHODS,'input_sha256':hashlib.sha256((src/'rgb_manifest.json').read_bytes()).hexdigest()}));print('REVIEW_READY',name,flush=True)
def index():
 rows=[];html='<!doctype html><meta charset="utf-8"><style>body{font:18px sans-serif;max-width:1400px;margin:30px auto;background:#14202e;color:white}a{color:#6df}td,th{padding:8px;border:1px solid #567}</style><h1>五模型 × 三数据集 × 五段视频</h1><p>计划2250张输入帧、75组模型运行；实际完成状态以下表及指标文件为准。每段150连续帧。模型预训练交集未排除，没有目标视频训练。仅RGB进入推理。</p><p>手框入口已换为WiLoR作者检测器，没有复制帧或插值补手。模型输出覆盖率不是准确率。Hamba使用参考扫描计算；HaWoR仅视频手模块；MobRecon含预测关节驱动的相机位置优化。</p><table><tr><th>例子</th><th>五方法详细对比</th><th>旧/新有输出帧</th><th>旧/新最长全空</th></tr>'
 for p in [ROOT/'inputs'/n/'rgb_manifest.json' for n in curated_names()]:
  name=p.parent.name;loc=ROOT/'locators'/name/'report.json';old=ROOT/'baseline'/name/'report.json'
  if not loc.exists():continue
  new=json.loads(loc.read_text());oc=json.loads(old.read_text()) if old.exists() else None
  before=sum(bool(f['hands']) for f in oc['frames']) if oc else None;gap=longest(not f['hands'] for f in oc['frames']) if oc else None
  ready=(ROOT/'comparisons'/name/'complete.json').exists();after=new['summary']['frames_with_predictions'];ngap=new['summary']['longest_all_empty']
  rows.append({'example':name,'old_output_frames':before,'new_output_frames':after,'old_longest_all_empty':gap,'new_longest_all_empty':ngap,'comparison_complete':ready})
  link=(f'<a href="comparisons/{name}/index.html">视频、逐手放大、五方法</a>' if ready else '运行中')+f' · <a href="detection_reviews/{name}/old_new.mp4">旧/新检测视频</a> · <a href="inputs/{name}/input.mp4">原视频</a>'
  html+=f'<tr><td>{name}</td><td>{link}</td><td>{before} / {after}</td><td>{gap} / {ngap}</td></tr>'
 html+='</table><p>例子经原始RGB内容检查选择，属于探索性测试，不是独立盲测。HOT3D按不同操作内容取样；EPIC分别固定30/210/30/90/30秒；OakInk2选第一视角中段。所有旧片段保留作补充，不计正式75组。详细来源见 <a href=curated_plan.json>取样记录</a> 与各输入清单。</p><p><a href=final_metrics.json>全部数值与输入核验</a> · <a href=mesh_metrics.csv>五模型指标表</a> · <a href=detector_curated.csv>改进前后检测表</a> · <a href=report.md>中文阅读说明</a></p><img style="max-width:100%" src=detector_metrics.png>'
 (ROOT/'index.html').write_text(html);(ROOT/'detector_comparison.json').write_text(json.dumps(rows,indent=2))
 with open(ROOT/'detector_comparison.csv','w') as f:
  if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--example');a=p.parse_args()
 if a.example:analyze(a.example)
 else:
  for src in [ROOT/'inputs'/n/'rgb_manifest.json' for n in curated_names()]:
   name=src.parent.name;paths=[ROOT/'meshes'/name/m/'report.json' for m in METHODS]
   if all(p.exists() and 'summary' in json.loads(p.read_text()) for p in paths):analyze(name)
 index()
