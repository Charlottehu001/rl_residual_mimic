"""Detailed, source-grounded diagnostics; no GT accuracy claims."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,json,csv
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from yacs.config import CfgNode
from hamer.utils.renderer import Renderer

METHODS=['hamer','wilor','hamba','mobrecon','hawor']
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

def max_empty(counts):
 longest=cur=0
 for n in counts:
  cur=cur+1 if n==0 else 0;longest=max(longest,cur)
 return longest

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',choices=['hot3d','egohos'],default='hot3d');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 root=Path('artifacts/rgb_only/hand_bench');a.output.mkdir(parents=True,exist_ok=True)
 dirs={m:root/f'{m}_{a.source}_mesh_v1' for m in METHODS};reports={m:json.loads((d/'report.json').read_text()) for m,d in dirs.items()}
 source=root/f'{a.source}_video_input_v1';manifest=json.loads((source/'rgb_manifest.json').read_text());loc=json.loads((root/f'mediapipe_{a.source}_video_v1/report.json').read_text())
 assert all(r['summary']['video_frames_verified']==150 for r in reports.values())
 assert len({r['manifest_sha256'] for r in reports.values()})==1
 font=ImageFont.truetype(FONT,22);small=ImageFont.truetype(FONT,18);fp=FontProperties(fname=FONT)
 metrics=[];counts=[]
 for m,r in reports.items():
  c=np.array([x['hand_count'] for x in r['frames']]);counts.append(c)
  times=[t for f in r['frames'] for t in f['mesh_forward_ms']][1:]  # actual first network invocation, not first empty frame
  invalid=0;nonfinite=0;totalmeshes=0
  for f in r['frames']:
   path=dirs[m]/(Path(f['image']).stem+'_predicted_mesh.npz')
   if path.exists():
    with np.load(path) as z:
     invalid+=int(z['vertices'].shape[1:]!=(778,3));nonfinite+=int(not np.isfinite(z['vertices']).all());totalmeshes+=len(z['vertices'])
  data={'method':m,'frames':len(c),'frames_with_mesh':int((c>0).sum()),'output_frame_percent':round(float((c>0).mean()*100),2),'empty_frames':int((c==0).sum()),'at_least_two_hands_frames':int((c>=2).sum()),'total_hand_meshes':int(c.sum()),'longest_all_hands_missing_frames':max_empty(c),'per_hand_call_p50_ms_excluding_first':float(np.median(times)) if times else None,'per_hand_call_p95_ms_excluding_first':float(np.percentile(times,95)) if times else None,'nonfinite_mesh_files':nonfinite,'invalid_mesh_shape_files':invalid,'accuracy':None}
  if m=='hawor':data['sequence_rgb_read_crop_inference_total_ms']=sum(s['rgb_load_crop_and_inference_ms'] for s in r['segments'])
  if m=='mobrecon':data['alignment_failures']=sum(not v for f in r['frames'] for v in f.get('alignment_solver_success',[]))
  metrics.append(data)
 limits=['All inputs are RGB pixels plus public pretrained generic model assets; no target GT, camera JSON, object size or network fitting.', 'The same cached MediaPipe locator gates outputs. Output rate is not accuracy/recall and cannot rank the mesh models.', 'HaWoR uses only its official video hand module: predicted per-side tracks split at gaps, highest score retained per side, 16-frame end padding. No SLAM/world trajectory.', 'HaWoR training config names HOT3D; exact clip overlap is unknown. Other pretraining intersections were not audited.', 'Hamba uses official PyTorch reference scan; compiled-kernel numerical equivalence was not tested, speed is not paper speed.', 'MobRecon times include predicted-UV camera translation optimization; other single-frame times are forward calls. No end-to-end speed claim; timings may share GPU with another job.', 'Per-hand first call removed (including initialization). No detector/read/render/encoding time in single-frame method timing.', 'No GT accuracy, no verified physical scale, no validated 3D contact.', 'Qualitative review crops are chosen after viewing outputs, for explanation only, never inference or numerical test sample selection.']
 (a.output/'metrics.json').write_text(json.dumps({'source':a.source,'metrics':metrics,'limitations':limits},indent=2))
 keys=list(dict.fromkeys(k for r in metrics for k in r))
 with (a.output/'metrics.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(metrics)
 fig,axs=plt.subplots(3,1,figsize=(14,10),gridspec_kw={'height_ratios':[1.3,1,1]})
 fig.suptitle('五种 RGB 手网格方法：输出覆盖与运行诊断（不是准确率）',fontproperties=fp,fontsize=17)
 v=axs[0].imshow(np.asarray(counts),aspect='auto',interpolation='nearest',vmin=0,vmax=3,cmap='viridis');axs[0].set_yticks(range(5),METHODS);axs[0].set_xlabel('连续视频帧编号',fontproperties=fp);fig.colorbar(v,ax=axs[0],ticks=[0,1,2,3],label='Predicted hands')
 axs[1].bar(METHODS,[d['frames_with_mesh'] for d in metrics]);axs[1].set_ylim(0,160);axs[1].set_ylabel('有手表面输出的帧数 / 150',fontproperties=fp)
 for i,d in enumerate(metrics):axs[1].text(i,d['frames_with_mesh']+2,str(d['frames_with_mesh']),ha='center')
 for m,r in reports.items():
  if m=='hawor':continue
  ts=[(i,float(np.median(f['mesh_forward_ms']))) for i,f in enumerate(r['frames']) if f['mesh_forward_ms']][1:]
  axs[2].plot([x[0] for x in ts],[x[1] for x in ts],label=m,linewidth=1)
 axs[2].set_xlabel('有输出的帧；首个网络调用已排除',fontproperties=fp);axs[2].set_ylabel('每只手模型调用耗时 / 毫秒',fontproperties=fp);axs[2].legend()
 fig.text(.03,.012,'共用找手程序，所以覆盖率相近。Hamba 使用参考计算；MobRecon 含位置优化；HaWoR 按视频段计时，不放入单手速度排名。',fontproperties=fp,fontsize=10)
 fig.tight_layout(rect=(0,.04,1,.96));fig.savefig(a.output/'metrics.png',dpi=150);plt.close(fig)
 # True native-resolution rerender for detailed review crops, not enlarged small panel screenshots.
 cases=[(18,(.52,.55,.78,.82),'单手大特写：握手机的手指'),(18,(.34,.76,.58,1.),'单手大特写：另一只手的弯曲'),(59,(.17,.55,.46,.91),'魔方附近的手：检查定位缺失'),(125,(.35,.56,.85,.98),'手重叠：检查重复候选与表面错位')] if a.source=='hot3d' else [(18,(.38,.43,.82,.98),'拧瓶盖的手：单手轮廓特写'),(75,(.28,.35,.95,1.),'厨房动作：遮挡'),(119,(.30,.43,1.,1.),'勺子附近：检查无输出帧')]
 board=Image.new('RGB',(2400,len(cases)*450+100),'#14202e');d=ImageDraw.Draw(board);d.text((15,8),'真实局部细节比较：原图 + 五个不同模型；浅蓝色是预测手表面',font=font,fill='white');d.text((15,42),'后验选图用于教学；橙框来自预测找手程序；无框不代表真实没有手。',font=small,fill='#64d8e6')
 contour_board=Image.new('RGB',board.size,'#14202e');cd=ImageDraw.Draw(contour_board);cd.text((15,8),'半透明投影 + 青色轮廓：对照原照片观察错位（不是正确答案轮廓）',font=font,fill='white')
 for row,(idx,roi,title) in enumerate(cases):
  im=Image.open(source/f'{idx:06d}.png').convert('RGB');panels=[im.copy()];draw=ImageDraw.Draw(panels[0])
  for hand in loc['frames'][idx]['hands']:
   xy=np.asarray(hand['xy']);draw.rectangle(tuple(np.r_[xy.min(0),xy.max(0)]),outline='#ffb347',width=5)
  contour_panels=[panels[0].copy()]
  for m in METHODS:
   transparent=im.copy()
   mp=dirs[m]/f'{idx:06d}_predicted_mesh.npz';ov=im.copy()
   if mp.exists():
    with np.load(mp) as mesh:
     cfg=CfgNode({'MODEL':{'IMAGE_SIZE':256},'EXTRA':{'FOCAL_LENGTH':5000}});renderer=Renderer(cfg,faces=mesh['faces'])
     focal=float(mesh['focal_length']) if 'focal_length' in mesh else ((500/128) if m=='mobrecon' else (5000/256))*max(im.size)
     rgba=renderer.render_rgba_multiple(mesh['vertices'],cam_t=mesh['camera_translation'],render_res=im.size,is_right=mesh['right'],focal_length=focal,mesh_base_color=(.55,.8,1.),scene_bg_color=(1,1,1))
     ov=Image.fromarray((np.clip(np.asarray(im)/255*(1-rgba[:,:,3:])+rgba[:,:,:3]*rgba[:,:,3:],0,1)*255).astype('uint8'))
     alpha=rgba[:,:,3:]*.38
     trans=np.clip(np.asarray(im)/255*(1-alpha)+rgba[:,:,:3]*alpha,0,1)
     trans=(trans*255).astype('uint8')
     contours,_=cv2.findContours((rgba[:,:,3]>.1).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
     cv2.drawContours(trans,contours,-1,(0,240,255),2)
     transparent=Image.fromarray(trans)
   panels.append(ov);contour_panels.append(transparent)
  top=100+row*450;d.text((15,top),f'第 {idx} 帧：{title}',font=font,fill='white');crop=tuple(int(v*s) for v,s in zip(roi,[im.width,im.height,im.width,im.height]))
  for col,(pic,label) in enumerate(zip(panels,['原图 / 预测框']+METHODS)):
   d.text((col*400+10,top+36),label,font=font,fill='#ffd478');tile=ImageOps.contain(pic.crop(crop),(390,350));board.paste(tile,(col*400+(400-tile.width)//2,top+78+(350-tile.height)//2))
   cd.text((15,top),f'第 {idx} 帧：{title}',font=font,fill='white')
  for col,(pic,label) in enumerate(zip(contour_panels,['原图 / 预测框']+METHODS)):
   cd.text((col*400+10,top+36),label,font=font,fill='#ffd478');tile=ImageOps.contain(pic.crop(crop),(390,350));contour_board.paste(tile,(col*400+(400-tile.width)//2,top+78+(350-tile.height)//2))
 board.save(a.output/'detailed_closeups.png');contour_board.save(a.output/'contour_closeups.png')
 (a.output/'review_cases.json').write_text(json.dumps({'selection':'post-hoc explanation only; never inference or metric sample selection','cases':cases},ensure_ascii=False,indent=2))
 # Synchronized 2x3 comparison from already verified per-frame evidence.
 with imageio.get_writer(a.output/'five_methods_sync.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as writer:
  for idx in range(150):
   canvas=Image.new('RGB',(1920,1100),'#14202e');draw=ImageDraw.Draw(canvas)
   for j,m in enumerate(['rgb']+METHODS):
    x=j%3*640;y=j//3*550
    if m=='rgb':pic=Image.open(source/f'{idx:06d}.png').convert('RGB');label='原始彩色图像'
    else:pic=Image.open(dirs[m]/f'{idx:06d}_viz.png').crop((700,65,1400,545));label=m+'：'+str(reports[m]['frames'][idx]['hand_count'])+' 只预测手'
    tile=ImageOps.contain(pic,(630,480));canvas.paste(tile,(x+(640-tile.width)//2,y+50+(480-tile.height)//2));draw.text((x+12,y+12),f'{label} | 帧 {idx}',font=font,fill='white')
   writer.append_data(np.asarray(canvas))
 with imageio.get_reader(a.output/'five_methods_sync.mp4') as v:assert v.count_frames()==150
 html=['<!doctype html><meta charset="utf-8"><title>五种手网格真实测试</title><style>body{font-family:sans-serif;max-width:1400px;margin:30px auto;background:#14202e;color:#eee}img,video{max-width:100%}td,th{padding:9px;border:1px solid #456}a{color:#80daff}</style>',f'<h1>{a.source}：五种手网格真实测试</h1><p>纯彩色图像输入；以下覆盖率不是准确率。HaWoR 为视频手模块，Hamba 为参考计算兼容版本。</p><video controls src="five_methods_sync.mp4"></video><h2>细节放大</h2><a href="detailed_closeups.png"><img src="detailed_closeups.png"></a><h2>半透明轮廓特写</h2><a href="contour_closeups.png"><img src="contour_closeups.png"></a><h2>指标</h2><img src="metrics.png"><table><tr><th>方法</th><th>有输出帧</th><th>最长全空段</th><th>手实例</th><th>单手 P50 / P95 毫秒</th></tr>']
 for r in metrics:html.append(f"<tr><td>{r['method']}</td><td>{r['frames_with_mesh']}/150</td><td>{r['longest_all_hands_missing_frames']}</td><td>{r['total_hand_meshes']}</td><td>{r['per_hand_call_p50_ms_excluding_first']} / {r['per_hand_call_p95_ms_excluding_first']}</td></tr>")
 html.append('</table><p>P50 是中位耗时；P95 表示约 95% 调用不超过该耗时。HaWoR 按段运行，不能直接比较。准确率未测。</p><h2>每个方法的完整局部视频</h2>')
 for m in METHODS:
  video_rel='review_centered/continuous.mp4' if (dirs[m]/'review_centered/continuous.mp4').exists() else 'continuous.mp4'
  html.append(f'<h3>{m}</h3><video controls preload="none" src="../{dirs[m].name}/{video_rel}"></video>')
 html.append('<h2>限制与复现</h2><ul>'+''.join('<li>'+x+'</li>' for x in limits)+'</ul><a href="metrics.json">完整指标与边界</a>')
 (a.output/'index.html').write_text('\n'.join(html));print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
