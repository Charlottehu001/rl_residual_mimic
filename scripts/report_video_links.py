"""Copy each experiment's 16-tile video (seed 0, first 16 of 64 episodes) into the report folder and write per-section
link tables into index.html (between <!--V:key--> ... <!--/V:key--> markers). usage: python scripts/report_video_links.py REPORT_DIR"""
import json, re, shutil, sys
from pathlib import Path

R = Path(sys.argv[1]); V = R / 'videos' / 'full'; V.mkdir(parents=True, exist_ok=True)
A = Path('artifacts')
DEV = [('can_soup', '汤罐'), ('bottle_bbq', 'BBQ 瓶'), ('carton_milk', '牛奶盒')]
HELD = [('can_tomato_sauce', '番茄酱罐'), ('mouse', '鼠标'), ('bottle_ranch', 'ranch 瓶'), ('carton_oj', '橙汁盒'), ('whiteboard_eraser', '板擦')]
EXT = [('o05_c2124__v00', '压薯器'), ('o09_c3246__v00', '白杯'), ('o30_c2113__v00', '拼图玩具'), ('o01_c1855__v00', '黑色支架'),
       ('o25_c2076__v00', '灰色支架'), ('o16_c1895__v00', '花瓶'), ('o08_c1946__v00', '花纹杯'), ('o04_c2159__v00', '木勺'),
       ('o07_c2728__v00', '咖啡壶'), ('o27_c2203__v00', '恐龙玩具')]
RGB_FORMAL = [('rqu_final', 'bottle_ranch__fh', 'ranch 瓶'), ('rqu_final', 'carton_oj__fh12', '橙汁盒'),
              ('rqu_ext_rgb', 'vase__fh', '花瓶'), ('rqu_ext_rgb', 'spoon_wooden__fh', '木勺')]
RGB_POST = [('puzzle_toy', '拼图玩具'), ('holder_black', '黑色支架'), ('holder_gray', '灰色支架'), ('mouse', '鼠标'),
            ('potato_masher', '压薯器'), ('mug_white', '白杯'), ('dino_toy', '恐龙玩具'), ('whiteboard_eraser', '板擦')]


def link(src_dir, name):
    src = A / src_dir / 'grid16.mp4'
    if not src.exists():
        return '—'
    shutil.copy(src, V / f'{name}.mp4')
    r = json.loads((A / src_dir / 'summary.json').read_text())['success_rate']
    return f'<a href="videos/full/{name}.mp4" target="_blank">▶ 视频</a> <span class="cap">（种子 0：{round(100 * r)}%）</span>'


def table(head, rows):
    h = ''.join(f'<th>{x}</th>' for x in head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table class="vids"><tr>{h}</tr>{b}</table></div>'


blocks = {}
for arm, sfx, lab in [('rgb', '__fh', 'RGB 臂'), ('gt', '', '理想感知臂')]:
    rows = [[f'{zh}（{lab}）'] + [link(f'm2/charter_v1/{m}_{arm}_{o}{sfx}_s0', f'{m}_{arm}_{o}') for m in ('B0', 'B1', 'RES')] for o, zh in DEV]
    blocks.setdefault('rq1', []).append(table(['物体', 'B0 开环', 'B1-se2', 'B1-se2 + 残差'], rows))
blocks['rqp'] = [table(['物体', 'B1-se2（RGB 估计）', 'B1-se2（理想感知）'],
    [[zh, link(f'm2/charter_v1/B1_rgb_{o}__fh_s0', f'B1_rgb_{o}'), link(f'm2/charter_v1/B1_gt_{o}_s0', f'B1_gt_{o}')] for o, zh in DEV])]
blocks['abl'] = [table(['汤罐（RGB）', '视频'], [
    ['主方案：残差', link('m2/charter_v1/RES_rgb_can_soup__fh_s0', 'RES_rgb_can_soup')],
    ['加入“模仿人手”奖励项', link('m2/charter_v1/RESmimic_rgb_can_soup__fh_s0', 'RESmimic_rgb_can_soup')],
    ['去掉动作幅度惩罚', link('m2/charter_v1/RESnoact_rgb_can_soup__fh_s0', 'RESnoact_rgb_can_soup')]])]
rows = [[f'{zh}（留出）'] + [link(f'rqu_final/eval/{m}_gt_{o}_s0', f'{m}_gt_{o}') for m in ('HUMAN', 'U')] for o, zh in HELD]
rows += [[f'{zh}（从未用过）'] + [link(f'rqu_extended/eval/{m}_gt_{o}_s0', f'{m}_gt_{o}') for m in ('HUMAN', 'U')] for o, zh in EXT]
blocks['rqu_gt'] = [table(['物体', '原方法：人手规则抓取', 'U 流程'], rows)]
rows = [[f'{zh}（正式）'] + [link(f'{d}/eval/{m}_rgb_{o}_s0', f'{m}_rgb_{o}') for m in ('HUMAN', 'U')] for d, o, zh in RGB_FORMAL]
rows += [[f'{zh} <span class="tag post">事后</span>'] + [link(f'rqu_rgb_u11/eval/{m}_rgb_{o}__fh_s0', f'{m}_rgbpost_{o}') for m in ('HUMAN', 'U')] for o, zh in RGB_POST]
blocks['rqu_rgb'] = [table(['物体', '原方法：人手规则抓取', 'U 流程'], rows)]

html = (R / 'index.html').read_text()
for k, v in blocks.items():
    new = f'<!--V:{k}--><p class="cap">下面每个“▶ 视频”是该实验的完整录像：画面分成 4×4 共 16 格，每格是机器人在一种随机条件下完整抓放一次（怎么读见页首“怎么看完整录像”）。点击会在新标签页播放。</p>' + ''.join(v) + f'<!--/V:{k}-->'
    html, n = re.subn(rf'<!--V:{k}-->.*?<!--/V:{k}-->', new, html, flags=re.S)
    assert n == 1, k
(R / 'index.html').write_text(html)
print('videos', len(list(V.glob('*.mp4'))))
