import json,html
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
r=Path('artifacts/rgb_only/hand_bench/expanded_v1');d=json.loads((r/'final_metrics.json').read_text());assert d['completed_runs']==75 and not d['missing']
lines=['# 五模型、三套数据、每套五例：结果交付','', '已完成75组运行，2250张不同RGB输入，每例150连续帧。网络未在目标视频上训练；没有用数据集正确答案进行推理或评估。', '', '[打开完整可视化入口](index.html) · [全部逐模型数值CSV](mesh_metrics.csv) · [机器可读指标与核验](final_metrics.json)', '', '## 这次改了什么', '', '将原来依赖手指关节点的定位步骤，替换为WiLoR作者公开的专用手框检测器。五种网格网络共享新预测框。没有复制上一帧、插值补手或目标视频训练。改进发生在共同入口，不代表五个网络本身均提高了三维精度。', '', '## 检测连续性：有输出，不等于准确', '', '|数据来源（每套750帧）|改进前有输出|改进后有输出|最长全空区间：旧→新|','|---|---:|---:|---:|']
for a in d['dataset_detection_summary']:
 lines.append(f"|{a['dataset']}|{a['old_output']}/750 ({a['old_output']/7.5:.1f}%)|{a['new_output']}/750 ({a['new_output']/7.5:.1f}%)|{a['old_max_empty']}→{a['new_max_empty']}帧|")
lines+=['', '全体有输出帧：1493/2250（66.4%）→2127/2250（94.5%）。空帧可能本来没有手；至少一只手有输出也不能证明两只手都正确。', '', '![逐例前后指标](detector_metrics.png)', '', '## 五种方法的实际产出', '', '|模型|完成例数|有网格帧/2250|网格手实例数|有效连续比较对数|','|---|---:|---:|---:|---:|']
for m in ['hamer','wilor','hamba','mobrecon','hawor']:
 a=[x for x in d['mesh_metrics'] if x['method']==m];lines.append(f"|{m}|{len(a)}|{sum(x['output_frames'] for x in a)}|{sum(x['mesh_hands'] for x in a)}|{sum(x['temporal_pairs'] for x in a)}|")
lines+=['', '前四种方法产出数量相同，因为共用手框；这不是三维质量相同。HaWoR每侧只保留一个候选，所以手实例总数较少。连续比较只接受相邻帧同侧唯一候选，其可比较数量也因此不同。', '', '所有输出网格均通过778点形状、数值有限和输入摘要一致性检查。所有75条方法视频逐次运行时核验为150帧。完整性通过不能证明解剖或动作正确。', '', '## 15例逐段查看', '', '|例子|原始RGB|旧/新检测|五模型同步|高清逐手放大|', '|---|---|---|---|---|']
board=Image.new('RGB',(1500,5*340),'#14202e');font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
for i,a in enumerate(d['detection']):
 n=a['example'];lines.append(f'|{n}|[原视频](inputs/{n}/input.mp4)|[检测对比](detection_reviews/{n}/old_new.mp4)|[五方法](comparisons/{n}/five_methods_sync.mp4)|[放大图](comparisons/{n}/hand_closeups.png)|')
 # Columns datasets, rows example number.
 x=i//5*500;y=i%5*340;im=Image.open(r/'inputs'/n/'000075.png');im=ImageOps.contain(im,(490,295));board.paste(im,(x+(500-im.width)//2,y+35));ImageDraw.Draw(board).text((x+8,y+8),n,font=font,fill='white')
board.save(r/'fifteen_rgb_examples.png',compress_level=1)
lines+=['', '## 怎么看图，怎样理解数值', '', '先看原图里究竟有几只手，再看预测是否覆盖对应位置；播放连续视频观察是否整只消失、左右翻转、手指突然跳动。放大图的青色线是预测轮廓，不是正确答案。侧视图只是预测模型的另一角度，不是实拍。', '', '每个例子页面另外提供五种方法各自的详细视频，包含原图、表面叠加、手部裁剪和侧视图。固定0、49、99、149帧生成逐手放大，未按模型好坏筛图。', '', '相邻变化指标：先移除手网格中心和整体大小，再量相邻帧对应点变化，占手半径的百分比。中位数表示典型变化，95百分位表示较大变化。它同时包含真实动作、镜头旋转和预测错误；数值小不等于准确，不用于模型精度排名。没有检测的区间不跨越比较，同侧重复候选不强行跟踪。', '', '模型耗时同样保存在CSV：去除首次调用，记录中位数及95百分位。但运行时有并行任务，速度仅作诊断。HaWoR整段计时包含读取、裁剪和补帧，不与逐手时间比较。', '', '## 必须看到的失败', '', '[厨房P03第99帧失败](comparisons/epic_P03_02/000099_overview.png)：两只手都被检测器标成左手，HaWoR每侧一个候选因此丢掉一只；其他方法也受到错误左右标签影响。前四种多生成一只不等于方向正确。', '', '最长全空仍有24帧；部分区间是手离开画面，不能全部称漏检。遮挡下的手指形状和左右手识别仍需改进；没有三维正确答案支持毫米精度、可靠接触或“最优模型”结论。', '', 'HaMeR最后水槽例首跑中断，原26帧结果保存在interrupted，重跑完整150帧后才计入75组。', '', '## 方法和数据适用范围', '', 'HOT3D是第一视角手物操作视频，OakInk2是多视角操作集合（本轮只取第一视角），EPIC-KITCHENS是头戴相机厨房操作。每套固定五段操作内容；这些是人工检查RGB后的探索性例子，不是独立盲测或全数据集排名。取样和替换记录见[curated_plan.json](curated_plan.json)。', '', 'HaMeR、WiLoR、Hamba、MobRecon主要按单帧恢复手表面；HaWoR使用连续片段。本轮Hamba运行参考计算版本，MobRecon包含由自身二维预测驱动的几何相机平移优化，HaWoR仅视频手模块。公开预训练可能见过相关数据；HaWoR训练配置包含HOT3D和DexYCB，不宣称严格未见过。', '', '相机焦距为方法假设，无真实尺度验证，无相机世界轨迹、手物三维接触或机器人执行。检测精确率、召回率及三维误差未测。完整说明见项目docs/hand_mesh_expanded_2026-09-18.md。', '', '## 各例逐模型数值', '', '姿态变化为相邻点变化占手半径的百分比，不能用作精度。速度为每次模型调用毫秒，不能当完整流水线速度；“—”表示不适用。', '', '|例子|方法|有网格帧|手实例|最长空帧|变化中位数%|变化95百分位%|模型耗时中位数ms|', '|---|---|---:|---:|---:|---:|---:|---:|']
def fmt(x):return '—' if x is None else f'{x:.2f}'
for a in d['mesh_metrics']:
 lines.append(f"|{a['example']}|{a['method']}|{a['output_frames']}|{a['mesh_hands']}|{a['longest_empty_frames']}|{fmt(a['pose_shape_change_p50_percent_radius'])}|{fmt(a['pose_shape_change_p95_percent_radius'])}|{fmt(a['forward_p50_ms'])}|")
(r/'report.md').write_text('\n'.join(lines)+'\n')
print('REPORT_READY',len(d['mesh_metrics']))
