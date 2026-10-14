"""Evidence-backed screening report; no changes to model or simulation outputs."""
import hashlib
import html
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
from html.parser import HTMLParser

import imageio.v2 as imageio
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont, ImageOps

from perception.grasp_candidate_review import ROOT, SRC, FIXED, PHASES, phase, sha, f


ASSESSMENTS = {
 'hot3d_clip-001849':('双手键盘操作','不优先','物体扁长，双手抬起、翻转和敲击，不是单夹爪简单搬运。'),
 'hot3d_clip-001949':('带把白杯与杯内物','保留旧案例','缺完整放下撤手；杯把、空腔、内容物和遮挡已导致旧重建失败。'),
 'hot3d_clip-002199':('玩具房屋','不优先','两手操作；屋顶、孔洞和突出结构增加形状与碰撞复杂度。'),
 'hot3d_clip-002350':('玩具房屋','不优先','主要是双手翻转，末尾放下不能补齐开头已持物的过程。'),
 'hot3d_clip-002549':('带把壶状容器','不优先','开头已持物；翻转与双手参与；无完整独立单手抓放。'),
 'oakink2_01':('工具、方块、餐具','后续工具案例','方块形状简单，但通过工具夹取；映射工具端接触会增加一层任务。'),
 'oakink2_02':('白色插接件','不优先','双手插接；即使外形规则，也涉及孔位对准和第二只手支撑。'),
 'oakink2_03':('细长透明管','后续困难案例','可见单手取出并放回；透明、细薄、孔位插入增加感知与控制难度。'),
 'oakink2_04':('牙膏与牙刷','不优先','软管形变、开盖、挤出与双手动作，不符合简单刚性搬运。'),
 'oakink2_05':('可分离片状物与工具','不优先','双手支撑和切分；物体结构在任务中变化。'),
 'hot3d_clip-002049':('碗与盒状物','不优先','混合多个物体与双手操作；完整单物体单手抓放未建立。'),
 'hot3d_clip-002550':('带把花纹杯','不优先','开头已持物；以转动观察为主，杯把和空腔仍存在。'),
 'hot3d_clip-002600':('黑色长柄工具','不优先','工具功能动作、细长手柄；后续未释放，几何复杂。'),
 'hot3d_clip-002601':('黑色长柄工具','不优先','延续已持物操作，缺接近和起始抓取。'),
 'hot3d_clip-002602':('黑色工具与红色铲状物','不优先','黑色工具放下后换红色工具；单片段缺完整同物体抓放。'),
 'hot3d_clip-001853':('黑色圆柱容器','形状参考备选','取起后双手交接并取出笔；任务复杂度高于001855。'),
 'hot3d_clip-001854':('容器与细长笔','不优先','容器开头已在手中并很快放下；后面主要操作笔。'),
 'hot3d_clip-001855':('无明显杯把的黑色圆柱容器','首选，但有条件','右手接近、抬起、移动、放下和撤手；初始空容器清楚。搬运时内部有笔，手遮挡仍显著。'),
 'hot3d_clip-001857':('黑色薄板状物与笔','后续形状备选','薄板外形简单，但双手参与翻转；薄边贴桌，夹爪接近余量小。'),
 'hot3d_clip-001858':('细长笔','不优先','可见放下和再次拿起，但物体细小，接触位置和厚度恢复更难。'),
}

EPIC_REVIEW = [
 ('epic_P01_01','取物后转身，手持多个蔬菜样物体；当前预览未建立单物体完整抓放。'),
 ('epic_P02_01_t210','手持浅色杯，背景杂物密集；短窗口内未建立完整接近到撤手。'),
 ('epic_P03_02','镜头转动后双手取纸；柔软纸张不适合首个刚性物体搬运。'),
 ('epic_P04_01_t090','水槽附近双手操作罐状物；虽有规则形状，双手功能动作增加难度。'),
 ('epic_P05_01','杯具和餐具密集，手在台面边缘操作；局部遮挡和场景拥挤。'),
]


def mesh_audit(folder):
    original_sha=sha(folder/'predicted_mesh.ply')
    mesh=trimesh.load(folder/'predicted_mesh.ply',process=False)
    edges=np.sort(mesh.edges,axis=1)
    unique,counts=np.unique(edges,axis=0,return_counts=True)
    boundary=unique[counts==1]
    # Count original faces directly: split() may repair submeshes and add faces.
    components=trimesh.graph.connected_components(
        mesh.face_adjacency,nodes=np.arange(len(mesh.faces)),min_len=1)
    assert sum(len(c) for c in components)==len(mesh.faces)
    result={'vertices':len(mesh.vertices),'faces':len(mesh.faces),'watertight':bool(mesh.is_watertight),
            'boundary_edges':len(boundary),'nonmanifold_edges':int(np.sum(counts>2)),
            'components':len(components),'largest_component_faces':max(len(c) for c in components),
            'extents_normalized':mesh.extents.tolist(),'scale_known':False,
            'mesh_sha256':sha(folder/'predicted_mesh.ply'),
            'note':'Surface topology only, not geometric accuracy or proof of valid collision.'}
    # Diagnostic orthographic projections: red segments are actual boundary edges.
    board=Image.new('RGB',(1500,550),'#14202e');draw=ImageDraw.Draw(board)
    for j,axes in enumerate([(0,1),(0,2),(1,2)]):
        points=mesh.vertices[:,axes];lo=points.min(0);hi=points.max(0)
        scale=420/max(hi-lo);uv=(points-(lo+hi)/2)*scale+np.array([j*500+250,300])
        for a,b in uv[::3]:draw.ellipse((a-1,b-1,a+1,b+1),fill='#83bed4')
        for a,b in boundary:draw.line([tuple(uv[a]),tuple(uv[b])],fill='#ff4d5e',width=2)
        draw.text((j*500+15,15),f'{axes} 投影 | 红色：未闭合边界',font=f(23),fill='white')
    draw.text((15,505),f'{folder.name}：{len(boundary)}条边界边；仅拓扑检查，不是几何精度',font=f(24),fill='white')
    board.save(folder/'topology.jpg',quality=90)
    (folder/'topology.json').write_text(json.dumps(result,indent=2))
    assert sha(folder/'predicted_mesh.ply')==original_sha
    return result


def closeups():
    det=json.loads((ROOT/'object_detection/report.json').read_text())
    hand=json.loads((ROOT/'teaching/right_hand_metrics.json').read_text())['frames']
    loc=json.loads((ROOT/'hand_detector/report.json').read_text())['frames']
    board=Image.new('RGB',(1500,8*420),'#14202e')
    for j,i in enumerate([30,38,45,55,70,90,104,115]):
        row=next(r for r in det['frames'] if r['image']==f'{i:06d}.png')
        box=np.array(row['boxes_xyxy'][int(np.argmax(row['scores']))])
        boxes=[box]+[np.array(h['predicted_box']) for h in loc[i]['hands'] if h['handedness']=='Right']
        lo=np.min([b[:2] for b in boxes],axis=0)-25;hi=np.max([b[2:] for b in boxes],axis=0)+25
        crop=tuple(np.r_[np.maximum(lo,0),np.minimum(hi,960)].astype(int))
        im=Image.open(SRC/f'{i:06d}.png').convert('RGB');tips=im.copy();d=ImageDraw.Draw(tips)
        if hand[i]['tip_uv']:
            for p,color in zip(hand[i]['tip_uv'],['#ffcc00','#00eaff']):
                x,y=p;d.ellipse((x-4,y-4,x+4,y+4),fill=color)
        mask=np.array(Image.open(ROOT/'object_segmentation'/f'{i:06d}_mask.png'))>0
        overlay=np.array(im).copy();overlay[mask]=(.55*overlay[mask]+.45*np.array([30,255,80])).astype('uint8')
        for k,(pic,label) in enumerate([(im,'原始RGB'),(tips,'右手预测指尖'),(Image.fromarray(overlay),'物体预测可见区域')]):
            tile=ImageOps.contain(pic.crop(crop),(480,350));x=k*500;y=j*420
            board.paste(tile,(x+(500-tile.width)//2,y+55+(350-tile.height)//2))
            ImageDraw.Draw(board).text((x+10,y+8),f'帧{i} | {label}',font=f(25),fill='white')
    board.save(ROOT/'teaching/contact_closeups.jpg',quality=92)


class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links.extend(v for k,v in attrs if k in ('href','src') and v)


def main():
    topology={}
    for n in [0,15]:
        folder=ROOT/f'object_mesh_frame{n}'
        if (folder/'report.json').exists():topology[str(n)]=mesh_audit(folder)
    closeups()
    rows=[]
    for name,(obj,status,reason) in ASSESSMENTS.items():
        p=ROOT/'screen'/name/'rgb_manifest.json';m=json.loads(p.read_text())
        rows.append({'example':name,'object_rgb_description':obj,'decision':status,'reason':reason,
                     'source_rgb_frames':m['archive_rgb_frames'],'screened_rgb_frames':len(m['frames']),
                     'timeline':f'screen/{name}/timeline.jpg','manifest_sha256':sha(p)})
    hand=json.loads((ROOT/'teaching/right_hand_metrics.json').read_text())
    detection=json.loads((ROOT/'object_detection/report.json').read_text())
    segmentation=json.loads((ROOT/'object_segmentation/report.json').read_text())
    result={'selection_type':'assistant qualitative exploratory RGB screening; not a benchmark',
            'sources_screened':len(rows),'uniform_screen_images':sum(r['screened_rgb_frames'] for r in rows),
            'original_benchmark_unchanged':True,'gt_inputs_used':False,'camera_calibration_used':False,
            'metric_scale_known':False,'new_robot_execution':False,
            'selected_example':'hot3d_clip-001855','candidate_status':'conditional; not end-to-end approved',
            'shape_families_observed':'cylindrical containers, box/plate shapes, thin rods, utensils, hollow/complex toys; qualitative descriptions only',
            'selection_criteria':['visible full approach/lift/place/withdrawal','simple rigid exterior and unoccluded initial reference',
                                  'one active manipulation hand','room for two-finger approach; actual metric clearance unverified'],
            'hand_stages':hand['stages'],'object_reference_frames':FIXED,
            'object_detections':len(detection['frames']),'object_nonempty_masks':len([r for r in segmentation['frames'] if r.get('mask_area_px',0)>0]),
            'prompt':detection['prompt'],'topology':topology,'screening':rows,
            'epic_existing_windows_review':{'scope':'six frames each from five existing150-frame windows, not full original videos',
                                           'observations':EPIC_REVIEW,'preview':'teaching/epic_fixed_windows.jpg'},
            'blockers':['visible fingertip mismatch and hidden contact not validated',
                        'non-watertight reconstructed mesh and uncertain inner/back surfaces',
                        'pen inside container: omitting contents would be task simplification',
                        'moving camera, unknown metric scale and unestimated object 6D pose',
                        'existing robot joint-limit/tracking issues remain independent of dataset selection'],
            'failures_retained':['first object detection environment incompatible; succeeded in existing compatible environment',
                                  'frame90 duplicated object boxes and strong hand occlusion',
                                  'hand occlusion cuts object mask; pen sometimes included',
                                  'no passing physical geometry/3D-contact result claimed'],
            'next_step':'validate hidden/visible hand contact and reconstruct collision-suitable shape before gripper mapping; do not launch Isaac with unverified mesh'}
    repair_path=ROOT/'connectivity_fix_v1/report.json'
    repair=json.loads(repair_path.read_text()) if repair_path.exists() else None
    if repair:
        result['connectivity_update']=repair
        result['blockers'][1]='numerical seams repaired separately; flattened shape and uncertain inner/back surfaces remain'
    (ROOT/'selection_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    lines=['# 面向机器人复现的RGB案例筛选（2026-09-22）','',
        '已筛选本地20段来源、400张均匀取样RGB；选出HOT3D clip-001855作为有条件首选。对首选完整150帧运行手预测，对10张固定阶段帧运行物体检测/分割，并用两张初始未遮挡图检查三维形状。没有新增Isaac执行。',
        '', '## 为什么不是原来的15例直接送入机器人','',
        '此前例子用于手部模型比较。长序列检查发现：OakInk2现有五例多数为工具操作、双手插接、透明管插孔、挤牙膏和切片；HOT3D原五例有键盘、带把杯和复杂玩具。手输出多不等于任务适合两指夹爪。',
        '', '## 数据链与假设','',
        '仅从本地tar解码允许的RGB图片；HOT3D只读image_214-1，OakInk2只读既有第一视角104422070969。相机、手物姿态、CAD、尺寸、接触标签等均未读。30fps是本次展示假设；取样时间线是稀疏预览，不是连续录像。',
        '', 'WiLoR手框检测器：完整RGB→预测左右手框。WiLoR手表面网络：预测框内图像→每手778点表面和假设相机下的位置。150帧均有唯一右手与可计算指尖，但这不是三维准确率。',
        '', 'Grounding DINO：完整RGB和人工文字提示a black cylindrical cup.→候选框。SAM：原图和最高分预测框→可见区域。10/10有区域，但遮挡帧缺口和笔污染保留。模型分数不是实测准确率。',
        '', 'TripoSR：第0/15帧预测分割图→任意尺度三维网格。使用作者前景缩放方法，未训练或微调。背面和内腔是模型推测，两次结果都保留。预训练片段交集未知。',
        '', '阶段来自助手目视解释，边界近似；固定展示裁剪仅用于放大，未作为模型输入。手物尚未共同对齐，未生成夹爪目标或执行机器人。',
        '', '## 首选与门槛','',
        'clip-001855黑色圆柱容器：初始空杯清楚；右手完成接近、抬起、移到后方、放下并撤手。另一只手出现并靠近，已检查关键画面没有看到必需的支撑。搬运时杯内有笔，忽略它属于简化任务。',
        '', '通过初筛：动作阶段可见、初始轮廓清楚、右手输出持续。未通过最终验收：指尖/接触准确性、闭合且合理的碰撞几何、世界姿态和尺度、实际夹爪余量。原v3关节限位和控制误差仍需独立修复。',
        '', '## 逐例判断','', '|来源|RGB观察对象|决定|理由|','|---|---|---|---|']
    for r in rows:lines.append(f'|{r["example"]}|{r["object_rgb_description"]}|{r["decision"]}|{r["reason"]}|')
    lines+=['','## 第三来源：既有厨房短窗口补查','',
            'EPIC-KITCHENS是第一视角厨房操作视频。本次另外查看既有五个150帧窗口各六张RGB（30张），没有扩展原始长视频，不能据此评价整个数据集。以下均为预览观察，不是完整事件标注。',
            '', '[五例原始画面对照](teaching/epic_fixed_windows.jpg)','']
    for name,observation in EPIC_REVIEW:lines.append(f'- {name}：{observation}')
    lines+=['','## 三维网格拓扑检查','', '|参考帧|顶点/面|边界边|分离组件|封闭|','|---|---|---|---|---|']
    for n,r in topology.items():lines.append(f'|{n}|{r["vertices"]}/{r["faces"]}|{r["boundary_edges"]}|{r["components"]}|{r["watertight"]}|')
    lines+=['','边界边表示只有一面连接的网格边；非封闭是几何输入问题。即使网格封闭，也不能证明形状真实或适合抓取。杯口开口不必然意味着材料表面应有断边：理想有厚度杯壁可由外壁、杯沿、内壁和底面组成闭合表面。',
            '', '## 下一步决策','', '暂停扩展模型和全数据集。首选进入手物几何核查，先明确允许的任务简化与尺度假设，修复或替换已失败的形状恢复步骤，再验证物体姿态/接触与机器人映射。当前不能称为新的端到端成功案例。']
    if repair:
        lines+=['','## 后续更正：连接缝已修复，形状未修复','',
                '原始144/164条断边不能直接解释为缺失杯壁。按距离合并36/41个近重合顶点后，两份网格断边均为0，三角面保持18272/15720；没有补面。最大对应顶点移动2.384e-7/1.192e-7模型单位，非米制。旧结果保留。',
                '', '简单四舍五入出现误合并，最终用3e-7实际距离阈值，并拒绝跨度超阈值、面塌缩和重复面。阈值来自本次数值诊断，不是通用保证。四项合成安全测试通过。',
                '', '仅解决连接问题，不证明无自交、内腔准确或可安全碰撞。压扁、不同参考图的形状不一致、尺度与接触仍未解决。后续应验证形状，而不是继续补缝或直接执行机器人。',
                '', '[修复后形状视频](connectivity_fix_v1/repaired_shape_comparison.mp4) · [检查记录](connectivity_fix_v1/report.json)']
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n')
    sections=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RGB抓取候选筛选</title>
<style>body{font:18px/1.65 system-ui,sans-serif;max-width:1320px;margin:30px auto;padding:0 24px;background:#13202d;color:#eef4f8}a{color:#87ddff}img,video{max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #486070;padding:10px;text-align:left}section{margin:35px 0;padding:22px;background:#1b2d3d;border-radius:12px}.notice{color:#ffdc91}button{margin:5px;padding:10px;background:#26485e;color:white;border:1px solid #80cdea;border-radius:6px;cursor:pointer}</style>
<h1>先选适合抓取的示范，再恢复手和物体</h1>
<p>20段本地来源、400张RGB筛选图；1个有条件首选：HOT3D 001855黑色圆柱容器搬运。</p>
<p class="notice">目前是案例与感知检查，尚未通过完整形状/接触验收，没有新增机器人执行。原75组手模型结果保留。</p>
<p><a href="report.md">完整中文笔记</a> · <a href="selection_report.json">逐例判断与数值</a> · <a href="delivery_audit.json">文件核验</a></p>
<section><h2>1. 先看人的完整动作</h2><p>输入为HOT3D原始RGB。前面把笔放入容器，随后右手搬运容器；内部笔保留。阶段由助手看图解释，并非模型自动识别。视频按15fps慢放，30fps源播放率为假设。</p>
<video id="raw" controls preload="metadata" src="teaching/candidate_raw_explained.mp4"></video><div>''']
    for a,b,label in PHASES:sections.append(f'<button onclick="document.getElementById(\'raw\').currentTime={a/15};document.getElementById(\'raw\').play()">{html.escape(label)}</button>')
    sections+=['</div><a href="teaching/candidate_phases.jpg"><img loading="lazy" src="teaching/candidate_phases.jpg"></a></section>',
        '<section><h2>2. 手是否足够可靠？</h2><p>WiLoR先从RGB找左右手框，再预测手表面。150帧均有唯一右手，指尖可计算。但画面中的黄/青点是预测；被遮住的接触位置仍不确定。不能把两点距离直接当夹爪开口。</p><video controls preload="metadata" src="teaching/right_hand_diagnostic.mp4"></video><p><a href="wilor/continuous.mp4">原图、完整手网格、局部和侧视视频</a> · <a href="teaching/right_hand_metrics.json">逐阶段手部指标</a></p><a href="teaching/contact_closeups.jpg"><img loading="lazy" src="teaching/contact_closeups.jpg"></a></section>',
        '<section><h2>3. 物体哪里看得清？</h2><p>人工提示“a black cylindrical cup.”送入Grounding DINO得到预测框，再由SAM标记物体像素。绿色表示预测区域。第0/15帧未被手遮挡；抓取中出现缺口，笔也可能混入。可见区域不是完整三维表面。</p><a href="object_segmentation/segmentation.png"><img loading="lazy" src="object_segmentation/segmentation.png"></a></section>',
        '<section><h2>4. 单张图恢复的三维物体通过了吗？</h2><p>TripoSR从预测分割图推测物体三维表面。外轮廓呈圆柱，但内腔和背面仍不确定。旋转视频是观察预测网格，并非真实多相机录像。无真实尺寸，无手物三维对齐。</p>']
    for n,r in topology.items():
        sections.append(f'<h3>参考帧{n}：边界边{r["boundary_edges"]}，分离组件{r["components"]}，封闭={r["watertight"]}</h3><video controls preload="metadata" src="object_mesh_frame{n}/mesh_turntable.mp4"></video><img loading="lazy" src="object_mesh_frame{n}/mesh_views.png"><p>下面红色是实际断边；检查的是网格结构，不是实测精度。</p><img loading="lazy" src="object_mesh_frame{n}/topology.jpg">')
    sections+=['</section><section><h2>5. 为什么淘汰其他候选？</h2><p>以下是20帧均匀采样的目视初筛。只评价这些片段，不给整个数据集或模型排名。点击时间线可核对原始证据。</p><table><tr><th>来源</th><th>对象</th><th>判断</th><th>理由</th></tr>']
    for r in rows:sections.append(f'<tr><td><a href="{r["timeline"]}">{r["example"]}</a></td><td>{r["object_rgb_description"]}</td><td>{r["decision"]}</td><td>{r["reason"]}</td></tr>')
    sections+=['</table></section><section><h2>第三来源：厨房五个既有短窗口</h2><p>EPIC-KITCHENS是第一视角厨房操作视频。这里只补查原来五个150帧窗口各六张RGB，不是全视频筛查。规则形状与杂物、遮挡、双手操作并存，不能凭这些窗口给整个数据集排名。</p><img src="teaching/epic_fixed_windows.jpg"><ul>']
    for name,observation in EPIC_REVIEW:sections.append(f'<li>{name}：{observation}</li>')
    sections+=['</ul></section><section><h2>回看三个数据集的五模型同屏汇报视频</h2><p>这是此前手模型对比，不是本次新候选的五模型试验。</p><ul>']
    for name in ['hot3d','oakink2','epic_kitchens']:
        sections.append(f'<li><a href="../hand_bench/expanded_v1/dataset_report_v1/{name}_five_examples_five_models.mp4">{name}：五例、五模型</a></li>')
    sections+=['</ul></section><section><h2>接下来解决什么</h2><p>保持首选与原始失败证据。先解决物体表面的断边/内腔问题和手物接触不确定性，再恢复物体位置朝向、讨论尺度并映射夹爪。现有机器人关节限位和定位误差是独立问题，换数据集不会自动修好。</p><p>主线推理没有读取标注、CAD、已知尺寸或相机世界参数；没有目标视频训练。文字提示、阶段解读、选例和显示裁剪是人工参与。省略内部笔将是明确的任务简化。</p></section></html>']
    page='\n'.join(sections)
    if repair:
        notice='<section><h2>最新进展：数值连接已修复，形状仍未通过</h2><p>只合并36/41个近重合点，144/164条断边均降到0；没有补面，源文件保留。闭合不是形状准确或碰撞验收。下方旧检查保留为修复前记录。</p><img src="connectivity_fix_v1/repair_summary.jpg"><video controls preload="metadata" src="connectivity_fix_v1/repaired_shape_comparison.mp4"></video><p>左右来自第0/15帧；侧面偏薄仍存在，杯内几何、尺度与接触未验证。本轮没有机器人执行。</p><a href="connectivity_fix_v1/report.json">检查记录</a> · <a href="connectivity_audit_v1/diagnostic.jpg">连接诊断</a></section>'
        page=page.replace('<section><h2>1.',notice+'<section><h2>1.',1)
    projection_path=ROOT/'shape_projection_v1/report.json'
    ambiguity_path=ROOT/'depth_ambiguity_v1/report.json'
    if projection_path.exists() and ambiguity_path.exists():
        projection=json.loads(projection_path.read_text())
        ambiguity=json.loads(ambiguity_path.read_text())
        result['projection_diagnostic']=projection
        result['depth_counterexample']=ambiguity
        (ROOT/'selection_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        notice='<section><h2>最新诊断：轮廓对齐不能证明厚度正确</h2><p>真实四组拟合：第0帧网格对两张RGB重合率0.946/0.936；偏薄的第15帧网格反而为0.967/0.966。绿线是预测区域，橙线是网格投影。没有修改形状；使用未标定的平行投影，每帧独立拟合，搜索未确认收敛，不能当作真实姿态或准确率。</p><img src="shape_projection_v1/projection_comparison.jpg"><p>下面是人为几何反例，不是模型新输出：仅改变相机前后方向厚度，正面投影仍相同。下排统一比例，没有把人为形状作为抓取资产。</p><img src="depth_ambiguity_v1/depth_counterexample.jpg"><p>下一步先检查原视频是否提供足够视角变化和可追踪纹理，再用固定形状解释多帧；不按轮廓分数直接验收物体。</p><a href="shape_projection_v1/report.json">真实拟合记录</a> · <a href="depth_ambiguity_v1/report.json">人为反例记录</a> · <a href="../../../docs/grasp_shape_projection_2026-09-22.md">完整中文解释</a></section>'
        page=page.replace('<section><h2>1.',notice+'<section><h2>1.',1)
        lines+=['','## 最新形状诊断','',
            '真实四组固定网格投影：第0帧网格为0.946/0.936；偏薄的第15帧网格为0.967/0.966。这是对预测区域的拟合，不是准确率。搜索未确认收敛，相机为近似平行投影，各帧独立拟合。不能按该分数判定厚度正确。',
            '', '人为厚度反例在此投影下保持0像素正面差异，但不代表真实RGB、透视及多视角都无法区分；没有导出反例作为抓取资产。下一步检查视频视角差和可追踪特征，再约束共同形状。',
            '', '[真实投影对照](shape_projection_v1/projection_comparison.jpg) · [人为反例](depth_ambiguity_v1/depth_counterexample.jpg) · [详细解释](../../../docs/grasp_shape_projection_2026-09-22.md)']
        (ROOT/'report.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'index.html').write_text(page)
    videos={}
    for p in sorted(ROOT.rglob('*.mp4')):
        with imageio.get_reader(p) as reader:
            count=0
            for frame in reader:
                assert frame.ndim==3 and frame.shape[2]==3
                count+=1
            fps=reader.get_meta_data()['fps']
        expected=36 if p.name in ('mesh_turntable.mp4','repaired_shape_comparison.mp4') else 150
        assert count==expected,(p,count,expected)
        videos[str(p.relative_to(ROOT))]={'decoded_frames':count,'fps':fps,'duration_seconds':count/fps,'sha256':sha(p)}
    payloads=0
    for p in list((ROOT/'screen').glob('*/rgb_manifest.json'))+[SRC/'rgb_manifest.json',ROOT/'reference_input/rgb_manifest.json']:
        m=json.loads(p.read_text());assert m['annotation_payloads_read'] is False
        for r in m['frames']:
            assert sha(p.parent/r['image'])==r['input_sha256'];payloads+=1
    parser=Links();parser.feed(page)
    epic_inputs=json.loads((ROOT/'teaching/epic_review_inputs.json').read_text())
    for record in epic_inputs['frames']:
        assert sha(Path(record['path']))==record['sha256']
        payloads+=1
    missing=[]
    for link in parser.links:
        parsed=urlsplit(link)
        if parsed.scheme or not parsed.path or parsed.path=='delivery_audit.json':continue
        if not (ROOT/unquote(parsed.path)).exists():missing.append(link)
    assert not missing,missing
    audit={'videos':videos,'rgb_hashes_verified':payloads,'page_links_checked':len(parser.links),
           'missing_links':missing,'gt_used':False,'source_selection_is_exploratory':True}
    (ROOT/'delivery_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps({'sources':len(rows),'topology':topology,'videos':len(videos),'rgb_hashes':payloads},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
