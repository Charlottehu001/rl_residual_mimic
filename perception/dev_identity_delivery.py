"""Readable, audited delivery of development-only RGB identity hypotheses."""
import json
from html.parser import HTMLParser
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from perception.dev_identity_pipeline import CLIPS, FONT, ROOT, dump, sha


def display_crop(mask, width, height):
    """Square display-only crop; never fed back into a predictor."""
    y, x = np.where(mask)
    if not len(x):
        return None
    sx, sy = width / mask.shape[1], height / mask.shape[0]
    cx, cy = (x.min() + x.max() + 1) * sx / 2, (y.min() + y.max() + 1) * sy / 2
    side = min(max(width, height), max(240, 2.2 * max((x.max()-x.min()+1)*sx, (y.max()-y.min()+1)*sy)))
    return (round(cx-side/2), round(cy-side/2), round(cx+side/2), round(cy+side/2))


def render_zoom(case, report):
    from perception.mint_rgb_review import overlay
    out = case / 'identity_tracks'
    n = report['candidate_regions']
    masks = [np.load(out / f'track_{i:02d}.npz', allow_pickle=False)['masks'] for i in range(n)]
    handfolder = Path(report['same_rgb_hand_provenance']['hand_report']).parent
    font = ImageFont.truetype(FONT, 18)
    colors = [(0,220,160), (255,190,40), (70,150,255), (240,90,170), (180,130,255), (240,100,70)]
    with imageio.get_writer(out/'closeup.mp4', fps=30, codec='libx264', macro_block_size=1) as writer:
        for f in range(150):
            rgb = Image.open(case/'input'/f'{f:06d}.png').convert('RGB')
            hand = rgb
            hp = handfolder/f'{f:06d}_predicted_mesh.npz'
            if hp.exists():
                with np.load(hp, allow_pickle=False) as z:
                    focal = float(z['focal_length'])
                    K = np.array([[focal,0,rgb.width/2],[0,focal,rgb.height/2],[0,0,1.]])
                    hand = overlay(rgb,z['vertices']+z['camera_translation'][:,None,:],z['faces'],K)
            canvas = Image.new('RGB',(1280,900),'#142231')
            draw = ImageDraw.Draw(canvas)
            draw.text((12,10), f'HOT3D 开发片段 {case.name} / 帧 {f:03d} / 同帧人手 + 全部候选',font=font,fill='white')
            draw.text((12,38),'青色：HaWoR手投影；彩色：SAM2预测区域。放大窗仅供展示，不改变推理输入。',font=font,fill='white')
            draw.text((12,66),'这是二维关联，不是三维接触、刚体认证或机器人执行结果。',font=font,fill='#ffcf8a')
            canvas.paste(rgb.resize((312,312)),(4,142))
            draw.text((8,112),'原始RGB：保留全景上下文',font=font,fill='white')
            for i in range(n):
                slot = i+1
                x,y = slot%4*320, slot//4*380+112
                group = next(j for j,g in enumerate(report['temporal_hypothesis_groups']) if i in g)
                draw.text((x+6,y),f'候选 {i} / 时间假设组 {group}',font=font,fill=colors[i])
                mask = masks[i][f]
                box = display_crop(mask,rgb.width,rgb.height)
                if box is None:
                    draw.text((x+8,y+120),'该帧无预测区域；未补齐',font=font,fill='white')
                    continue
                im = np.asarray(hand).copy()
                full = cv2.resize(mask.astype(np.uint8),rgb.size,interpolation=cv2.INTER_NEAREST)>0
                im[full] = (.65*im[full]+.35*np.array(colors[i])).astype(np.uint8)
                canvas.paste(Image.fromarray(im).crop(box).resize((312,312)),(x+4,y+30))
            draw.multiline_text((968,515),f'{n} 个候选区域\n{report["group_count"]} 组时间假设\n\n完整刚体数：未认证\n接触点：未认证\n新物理抓放：0\n\n空候选片段同样保留',font=font,fill='white',spacing=9)
            writer.append_data(np.asarray(canvas))
            if f in (0,49,99,149):
                canvas.save(out/f'closeup_{f:06d}.jpg',quality=93)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        self.targets.extend(v for k,v in attrs if k in ('href','src') and v and not v.startswith(('#','https:','http:')))


def main():
    rows = []
    sections = []
    outputs = {}
    total_hand_instances = 0
    for clip in CLIPS:
        case = ROOT/clip
        report = json.loads((case/'identity_tracks/report.json').read_text())
        assert report['gt_used'] is False and report['physical_execution_allowed'] is False
        assert report['tracking_code_sha256'] == sha('perception/dev_identity_tracks.py')
        for i in range(report['candidate_regions']):
            cache = case/'identity_tracks'/f'track_{i:02d}.npz'
            stamp = json.loads(cache.with_suffix('.json').read_text())
            assert stamp['mask_npz_sha256'] == sha(cache)
            assert stamp['implementation_sha256'] == report['tracking_code_sha256']
            assert stamp['rgb_manifest_sha256'] == sha(case/'input/rgb_manifest.json')
            assert stamp['candidate_manifest_sha256'] == sha(case/'automatic_refined_inputs_v1/manifest.json')
        handfolder = Path(report['same_rgb_hand_provenance']['hand_report']).parent
        linked_frames = 0
        instances = 0
        for f in range(150):
            hp = handfolder/f'{f:06d}_predicted_mesh.npz'
            if hp.exists():
                linked_frames += 1
                with np.load(hp,allow_pickle=False) as z:
                    instances += len(z['vertices'])
                outputs[str(hp)] = sha(hp)
        total_hand_instances += instances
        render_zoom(case,report)
        row = dict(clip=clip,rgb_frames=150,candidates=report['candidate_regions'],groups=report['group_count'],group_members=report['temporal_hypothesis_groups'],hand_prediction_frames=linked_frames,hand_instances=instances,track_nonempty_frames=[t['nonempty_frames'] for t in report['tracks']])
        rows.append(row)
        sections.append(f'''<section><h2>{clip}：{row['candidates']} 区域 → {row['groups']} 组假设</h2>
<p>HaWoR 输出 {linked_frames}/150 帧、{instances} 个手实例。此数量不代表预测准确率。</p>
<video controls preload="metadata" poster="{clip}/identity_tracks/closeup_000049.jpg" src="{clip}/identity_tracks/closeup.mp4"></video>
<p><a href="{clip}/identity_tracks/identity.mp4">全部候选全景视频</a> · <a href="{clip}/identity_tracks/report.json">逐帧预测与同帧手文件</a></p>
<details><summary>四个固定时间点（非挑选最佳帧）</summary>''' + ''.join(f'<img loading="lazy" src="{clip}/identity_tracks/closeup_{f:06d}.jpg">' for f in (0,49,99,149)) + '</details></section>')
        for p in (case/'identity_tracks').iterdir():
            if p.is_file():
                outputs[str(p)] = sha(p)
    summary = dict(split='development only',clips=rows,rgb_frames=750,candidate_regions=sum(r['candidates'] for r in rows),temporal_hypothesis_groups=sum(r['groups'] for r in rows),hand_instances=total_hand_instances,hand_prediction_frames=sum(r['hand_prediction_frames'] for r in rows),nonempty_track_frames=sum(sum(r['track_nonempty_frames']) for r in rows),possible_track_frames=150*sum(r['candidates'] for r in rows),rigid_objects_certified=None,contact_verified=False,new_meshes=0,new_robot_trials=0,network_training=False,gt_used=False,strict_unseen_certified=False)
    dump(ROOT/'summary.json',summary)
    table = ''.join(f"<tr><td>{r['clip']}</td><td>150</td><td>{r['candidates']}</td><td>{r['groups']}</td><td>{r['hand_prediction_frames']}</td></tr>" for r in rows)
    page = f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>多视频手物关联｜开发实验</title>
<style>body{{max-width:1280px;margin:30px auto;background:#142231;color:#eef4ff;font:18px/1.7 sans-serif;padding:20px}}a{{color:#87dcff}}video,img{{width:100%}}section{{margin:38px 0;border-top:1px solid #698;padding-top:16px}}td,th{{padding:8px 25px;border-bottom:1px solid #789}}.note{{padding:18px;background:#344355}}</style>
<h1>多视频手物关联：真实预测交付</h1>
<p>HOT3D 既有开发集 · 5 视频 / 750 RGB · {summary['candidate_regions']} 候选区域 → {summary['temporal_hypothesis_groups']} 组时间一致性假设</p>
<p class="note">本轮完成的是跨帧候选关联与同帧 HaWoR 手预测接口，不是 {summary['temporal_hypothesis_groups']} 个完整刚体，也不是新机器人抓放成功数。</p>
<h2>为什么做这一步</h2><p>网格生成前必须知道不同帧是否指向同一目标，并把目标与操作手放回同一 RGB 时间轴。否则同一个杯子、杯口和花叶可能被分别当作多个物体，后续接触约束会错配。本轮不再增加网格模型，保持 HaWoR 主、WiLoR 备。</p>
<h2>数据与边界</h2><p>使用全部五段已看过的 HOT3D 开发片段，而不是从新冻结测试结果里挑成功案例。原视频窗口曾人工选定；本轮候选不输入人工类别、几何或点击。手与物体必须来自同一帧，预训练数据集不必相同。未读取 GT、CAD 或相机轨迹。公开预训练重叠未知，不能声称严格训练未见。</p>
<p><a href="inputs.jpg">五段原始 RGB 总览</a> · <a href="protocol.json">协议</a> · <a href="summary.json">统计</a> · <a href="verification.json">交付核验</a> · <a href="implementation.json">代码及预测摘要</a></p>
<table><tr><th>片段</th><th>RGB 帧</th><th>候选区域</th><th>时间假设组</th><th>有手预测帧</th></tr>{table}</table>
<h2>实际方法</h2><p>SAM 自动区域 → 光流运动残差 → DINO 跨帧外观匹配 → 局部 SAM 细化 → SAM2 从每个候选起点向前和向后跟踪。跟踪读取整段示范，含未来帧，不是在线因果跟踪。</p>
<p>两条轨迹至少有 5 帧同时非空，其中至少 80% 帧的区域 IoU ≥ 0.8 才支持合并。每组所有成员须两两支持，按固定候选顺序贪心分组；没有跨视频身份合并。这是预测一致性规则，不是身份准确率、刚性证明或完整物体认证。种子帧的前后跟踪只保留后写入结果，未做两个方向的独立一致性检验。</p>
<p>全部候选均保留。彩色区域和青色手投影显示二维关系，使用已有预测相机假设；没有恢复共同米制世界坐标，不能把重叠当作真实接触。放大窗口逐帧随区域变化，仅影响展示；原始全景视频可同时核对。</p>
{''.join(sections)}
<h2>下一步与最终验收的距离</h2><p>继续在开发数据上处理完整刚体与部件/人体的区分，并估计共同坐标下的手物关系；随后冻结实现，使用新的对象级隔离示范做验证。本轮新增网格 0、新物理抓放 0、RL 更新 0。旧罐子的物理结果不计入本轮。测试示范不得用于训练人手奖励策略后再声称 zero-shot。</p></html>'''
    (ROOT/'index.html').write_text(page)
    videos = []
    for c in CLIPS:
        for name in ('identity.mp4','closeup.mp4'):
            p = ROOT/c/'identity_tracks'/name
            with imageio.get_reader(p) as reader:
                frames = sum(1 for _ in reader)
            assert frames == 150
            videos.append(dict(path=str(p),decoded_frames=frames,sha256=sha(p)))
    links = Links()
    links.feed(page)
    # The two audit files are written below; verify all links after writing them.
    sources = ['perception/dev_identity_pipeline.py','perception/dev_identity_tracks.py',__file__]
    dump(ROOT/'implementation.json',dict(recorded_after_predictions=True,protocol_sha256=sha(ROOT/'protocol.json'),source_sha256={s:sha(s) for s in sources},output_sha256=outputs))
    dump(ROOT/'verification.json',dict(videos=videos,video_count=len(videos),decoded_frames=sum(v['decoded_frames'] for v in videos),all_local_links_exist=all((ROOT/p).exists() for p in links.targets if p!='verification.json'),link_count=len(links.targets)))
    assert all((ROOT/p).exists() for p in links.targets)
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
