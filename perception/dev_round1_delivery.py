"""Complete evidence ledger for the development first round; no success inflation."""
import argparse,json
from pathlib import Path
import cv2,numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from perception.dev_round1 import ROOT,DEV,CLIPS
from perception.dev_round1_depth import FRAMES
from perception.dev_identity_pipeline import FONT,sha,dump

def videos(root,dev):
    font=ImageFont.truetype(FONT,18);out=root/'visuals';out.mkdir(exist_ok=True)
    colors=[(0,220,160),(255,190,40),(70,150,255),(240,90,170),(180,130,255),(240,100,70)]
    for clip in CLIPS:
        motion=json.loads((root/'motion'/(clip+'.json')).read_text());ir=json.loads((dev/clip/'identity_tracks/report.json').read_text());masks=[np.load(dev/clip/'identity_tracks'/f'track_{g[0]:02d}.npz')['masks'] for g in ir['temporal_hypothesis_groups']]
        trajectories=[]
        for gi in range(len(masks)):
            xy=[o['visible_surface_center_reference'][:2] for r in motion['frames'] for o in r['objects'] if o['group']==gi and o['valid']]
            p=np.asarray(xy);trajectories.append(p-p[0] if len(p) else np.empty((0,2)))
        extent=max([float(np.abs(t).max()) for t in trajectories if len(t)]+[.01])
        with imageio.get_writer(out/(clip+'.mp4'),fps=6,codec='libx264',macro_block_size=1) as writer:
            for f in FRAMES:
                rgb=Image.open(dev/clip/'input'/f'{f:06d}.png').convert('RGB').resize((512,512));arr=np.array(rgb);z=np.load(root/'depth'/clip/f'{f:06d}.npz');depth=z['depth'];valid=z['mask']&np.isfinite(depth);v=depth[valid];lo,hi=np.quantile(v,[.02,.98]);gray=np.clip((np.nan_to_num(depth,nan=lo,posinf=hi)-lo)/max(hi-lo,1e-6),0,1);color=cv2.cvtColor(cv2.applyColorMap((gray*255).astype(np.uint8),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB);color[~valid]=0
                for gi,mask in enumerate(masks):
                    m=cv2.resize(mask[f].astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST);contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,colors[gi],2)
                board=Image.new('RGB',(1440,660),'#142231');d=ImageDraw.Draw(board);d.text((10,10),f'{clip} / RGB 帧{f}：候选区域 → MoGe2 深度 → 背景运动补偿后的表面中心位移',font=font,fill='white');board.paste(Image.fromarray(arr),(5,70));board.paste(Image.fromarray(color),(525,70));d.text((10,42),'原RGB + 预测区域',font=font,fill='white');d.text((530,42),'独立RGB预测深度；逐帧色阶',font=font,fill='white');d.text((1045,75),'共同参考坐标中的 XY',font=font,fill='white');d.text((1045,104),'完整离线轨迹；非6D位姿',font=font,fill='#ffcf8a');d.line((1050,350,1430,350),fill='#657789');d.line((1240,160,1240,540),fill='#657789')
                for gi,t in enumerate(trajectories):
                    if len(t)>1:d.line([tuple(q) for q in (t/extent*180+np.array([1240,350]))],fill=colors[gi],width=3)
                    d.text((1045,545+gi*15),f'组{gi}',font=ImageFont.truetype(FONT,12),fill=colors[gi])
                d.text((10,595),f'仅开发实验；预测尺度未经实测；相机连续段 {motion["segments"]}；每5帧采样，未补帧。',font=font,fill='#ffcf8a');d.text((10,626),'表面中心受遮挡影响，不是刚体原点；深度与轨迹不等于真实接触或抓放成功。',font=font,fill='#ffcf8a');writer.append_data(np.asarray(board))
                if f in (0,75,149):board.save(out/f'{clip}_{f:06d}.jpg',quality=92)

def main():
    p=argparse.ArgumentParser();p.add_argument('--whole',action='store_true');p.add_argument('--root',type=Path);p.add_argument('--dev',type=Path);a=p.parse_args()
    if a.whole:
        from perception.dev_whole_round1 import ROUND as root,DEV as dev
    else:root,dev=ROOT,DEV
    if a.root:root=a.root
    if a.dev:dev=a.dev
    videos(root,dev)
    cases=json.loads((root/'case_summary.json').read_text());mesh=json.loads((root/'meshes_completed/report.json').read_text());entries=json.loads((root/'inputs/manifest.json').read_text())['entries'];physics=[]
    for report in sorted((root/'physics').glob('*/report.json')) if (root/'physics').exists() else []:
        physics.append(dict(path=str(report),report=json.loads(report.read_text())))
    result=dict(development_only=True,rgb_frames=750,depth_maps=155,mesh_predictions=len(mesh['results']),candidate_case_records=len(cases['results']),numerical_engineering_gate_passes=cases['engineering_ready'],physical_trials=len(physics),physical_passes=sum(bool(p['report'].get('single_trial_pass')) for p in physics),certified_complete_rigid_objects=None,strict_unseen_certified=False,complete_zero_shot_pick_place_successes=0,rl_updates=0,gt_used=False,network_training=False,important='Numeric shape/grasp gates cannot certify complete rigid object identity. The original round numeric-pass region 002199/group0 is visibly a part/hole and is NOT approved as full-object success.')
    dump(root/'summary.json',result)
    rows=[]
    for e,r in zip(entries,cases['results']):
        name=r['id'];links=f'<a href="meshes_completed/{name}/mesh.glb">GLB</a> · <a href="meshes_completed/{name}/mesh.ply">PLY</a>'
        if (root/'cases'/name/'mapping.jpg').exists():links+=f' · <a href="cases/{name}/mapping.jpg">配准图</a>'
        if (root/'meshes_completed'/name/'turntable.mp4').exists():links+=f' · <a href="meshes_completed/{name}/turntable.mp4">网格视频</a>'
        state=', '.join(r.get('reasons',[])) or r.get('error') or '数值工程检查通过；完整物体另需审核'
        rows.append(f'<tr><td>{e["development"]["clip"]} / 组{e["development"]["group"]}</td><td>{state}</td><td>{links}</td></tr>')
    sections=''.join(f'<h2>{c}：RGB几何与运动</h2><video controls preload="metadata" poster="visuals/{c}_000075.jpg" src="visuals/{c}.mp4"></video><p><a href="motion/{c}.json">逐帧运动记录</a></p>' for c in CLIPS)
    physical=''.join(f'<h2>工程仿真 {Path(p["path"]).parent.name}</h2><video controls src="physics/{Path(p["path"]).parent.name}/continuous.mp4"></video>' for p in physics)
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RGB baseline 首轮开发结果</title><style>body{{max-width:1440px;margin:25px auto;background:#142231;color:#eef4ff;font:18px/1.7 sans-serif;padding:20px}}a{{color:#9be1ff}}video,img{{width:100%}}td,th{{padding:12px;border-bottom:1px solid #567}}.note{{background:#344355;padding:18px}}</style><h1>RGB → 物体网格／运动 → 人手约束：首轮开发结果</h1><p>5 段旧开发示范，750 RGB，155 张预测点图，{len(mesh['results'])} 个候选网格，{len(cases['results'])} 条案例终态记录。</p><p class="note">这是首轮组件联调结果，不是最终 zero-shot 抓放验收。候选、网格和完整刚体不能混为一谈；物体6D运动、接触与真实尺度尚未认证。本轮物理试验 {len(physics)} 次，严格目标成功数 0。</p><p>HaWoR 主／WiLoR 备不变。物体采用已复现的 InstantMesh，单次75步seed42；MoGe2预测深度、尺度与相机参数，SIFT+背景3D相似变换估计相机运动。全部为公开预训练推理，无目标网络训练、CAD、GT或测试集调参。相机鱼眼畸变未校正；局部表面中心运动不是物体完整6D轨迹。</p><p>手物配准用自动选帧、网格轮廓拟合及独立RGB深度锚定；顶部接近、中央高度限制、虚拟桌面和摩擦质量仍是工程规则。新机器人入口使用计划放置位姿，不用仿真物体实时位置控制；该入口是否执行以实际物理报告为准。</p><p><a href="summary.json">总统计</a> · <a href="protocol.json">网格协议</a> · <a href="case_summary.json">全部案例终态</a> · <a href="verification.json">视频核验</a> · <a href="inputs.jpg">全部实际网格输入</a></p><table><tr><th>视频／候选组</th><th>终态与约束</th><th>实际产物</th></tr>{''.join(rows)}</table>{sections}{physical}<p>官方几何模型依据：<a href="https://github.com/microsoft/MoGe">MoGe 官方代码</a>、<a href="https://huggingface.co/Ruicheng/moge-2-vitl-normal">实际使用的 MoGe2 权重</a>。未使用 MoGe3。此前冻结测试集未参与本轮开发；预训练对象重叠未知。人手奖励RL尚未启动。</p></html>'''
    (root/'index.html').write_text(page)
    checks=[]
    paths=list((root/'visuals').glob('*.mp4'))+list((root/'meshes_completed').glob('*/turntable.mp4'))+list((root/'physics').glob('*/continuous.mp4'))
    for path in paths:
        with imageio.get_reader(path) as reader:count=sum(1 for _ in reader)
        assert count>0;checks.append(dict(path=str(path.relative_to(root)),decoded_frames=count,sha256=sha(path)))
    from perception.dev_identity_delivery import Links
    links=Links();links.feed(page);missing=[s for s in links.targets if not (root/s).exists() and s!='verification.json']
    dump(root/'verification.json',dict(videos=checks,video_count=len(checks),decoded_frames=sum(c['decoded_frames'] for c in checks),missing_links=missing));assert not missing
    print('DELIVERED',str(root),result,flush=True)

if __name__=='__main__':main()
