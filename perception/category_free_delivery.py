"""Expose every saved candidate and the failed static ranking, without selection."""
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from perception.category_free_candidates import ROOT, OUT, FONT, sha

def main():
    frames = [0, 30, 60, 90, 120, 149]
    board = Image.new('RGB', (1200, 880), '#142231')
    font = ImageFont.truetype(FONT, 19)
    draw = ImageDraw.Draw(board)
    links, counts = [], []
    for slot, frame in enumerate(frames):
        folder = OUT / f'{frame:06d}'
        report = json.loads((folder / 'report.json').read_text())
        path = ROOT / 'input' / f'{frame:06d}.png'
        assert sha(path) == report['rgb_sha256'] and report['selected_target'] is None
        rgb = np.asarray(Image.open(path).convert('RGB'))
        assert report['candidate_count'] == len(report['candidates'])
        counts.append(report['candidate_count'])
        tiles = []
        for item in report['candidates']:
            mp = folder / item['mask']
            assert mp.parent == folder and sha(mp) == item['mask_sha256']
            mask = cv2.resize(np.asarray(Image.open(mp)), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            overlay = rgb.copy()
            overlay[mask] = (.45 * rgb[mask] + .55 * np.array([0, 255, 130])).astype(np.uint8)
            if item['rank'] == 0:
                x, y = slot % 3 * 400, slot // 3 * 440
                board.paste(Image.fromarray(overlay).resize((390, 390)), (x, y + 40))
                draw.text((x + 6, y + 9), f'帧{frame}：最高排序候选（非正确标签）', font=font, fill='white')
            tile = Image.new('RGB', (240, 275), '#142231')
            tile.paste(Image.fromarray(overlay).resize((240, 240)), (0, 35))
            ImageDraw.Draw(tile).text((4, 6), f'#{item["rank"]} score={item["score"]:.3f}', fill='white')
            tiles.append(tile)
        sheet = Image.new('RGB', (240 * 6, 275 * ((len(tiles) + 5) // 6)), '#142231')
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (i % 6 * 240, i // 6 * 275))
        sheet.save(folder / 'all_candidates.jpg', quality=90)
        links.append(f'<h2>帧{frame}：{len(tiles)}个候选</h2><p><a href="{frame:06d}/all_candidates.jpg">全部候选（含低排序区域）</a> · <a href="{frame:06d}/report.json">数值</a></p><img src="{frame:06d}/candidates.jpg">')
    board.save(OUT / 'top_ranked_summary.jpg', quality=92)
    html = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>无类别候选：首轮失败诊断</title>
<style>body{background:#142231;color:#eee;max-width:1200px;margin:30px auto;font:18px sans-serif}img{max-width:100%}a{color:#85dfff}</style>
<h1>取消类别文字与人工目标指定：候选提取已运行，自动身份识别尚未完成</h1>
<p>固定原开发视频六帧；整图24×24自动点网格，使用已有SAM公开权重。只读取RGB及预测手框，不读取旧文字检测、人工物体掩码、GT或CAD。视频窗口本身此前人工选定，不能称全自动数据发现。</p>
<p>绿色是候选区域。初始排序按离任一手框的距离和手框覆盖比例计算，不代表接触概率或目标准确率。手还没接近物体时会错选椅子；手框包住目标时惩罚也会误伤目标。全部失败保留，未指定最终目标、未驱动机器人。</p>
<img src="top_ranked_summary.jpg"><p>下一步：跨帧身份及运动证据。六帧不是连续跟踪，不报告身份成功率。</p>
<p><a href="protocol.json">固定方法与限制</a></p>''' + ''.join(links) + '</html>'
    (OUT / 'index.html').write_text(html)
    result = dict(frames=frames, candidate_counts=counts, masks_checked=sum(counts),
                  target_identity_complete=False, network_trained=False, robot_executed=False)
    (OUT / 'delivery.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))

if __name__ == '__main__':
    main()
