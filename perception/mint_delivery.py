"""Write and verify the completed new-model comparison, with no accuracy claims."""
import json,hashlib,re,csv
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import numpy as np,imageio.v2 as imageio
from perception.expanded_summary import names
ROOT=Path('artifacts/rgb_only/hand_bench');BASE=ROOT/'expanded_v1';MINT=ROOT/'mint_v1';TMP=ROOT/'temporal_v1'
def main():
 metrics=json.loads((MINT/'metrics.json').read_text());assert len(metrics['completed_examples'])==15;rows=metrics['metrics'];aggregates=[]
 for ds in ['hot3d','oakink2','epic']:
  b=[x for x in rows if x['dataset']==ds and x['method']=='wilor_baseline'];n=[x for x in rows if x['dataset']==ds and x['method']=='mint'];aggregates.append({'dataset':ds,'baseline_output':sum(x['output_frames'] for x in b),'mint_output':sum(x['output_frames'] for x in n),'baseline_hands':sum(x['hands'] for x in b),'mint_hands':sum(x['hands'] for x in n),'baseline_max_gap':max(x['longest_empty_frames'] for x in b),'mint_max_gap':max(x['longest_empty_frames'] for x in n)})
 details=[]
 for name in names():
  out=MINT/(name+'_w32');report=json.loads((out/'report.json').read_text());manifest=BASE/'inputs'/name/'rgb_manifest.json';assert hashlib.sha256(manifest.read_bytes()).hexdigest()==report['input_manifest_sha256'];assert report['gt_inputs_used'] is False and report['network_finetuned'] is False
  with np.load(out/'decoded_camera_meshes.npz') as z:assert z['vertices'].shape==(150,2,778,3) and np.isfinite(z['vertices']).all() and np.isfinite(z['K']).all()
  with imageio.get_reader(out/'review/comparison.mp4') as video:assert video.count_frames()==150
  details.append({'example':name,'video_frames':150,'output_frames':report['summary']['output_frames'],'hands':report['summary']['hands']})
 label=json.loads((TMP/'suite_metrics.json').read_text());changed=[x['example'] for x in label if x['changed_labels']]
 for name in changed:
  for m in ['wilor','hawor']:
   report=json.loads((TMP/'meshes'/name/m/'report.json').read_text());assert report['summary']['video_frames_verified']==150
  assert (TMP/'comparisons'/name/'mesh_before_after.mp4').exists()
 lines=['# 新模型和左右手修复：2026-09-21交付','','已完成MINT在原15段视频上的运行，以及四段标签有变化视频的WiLoR/HaWoR重跑。每段150连续RGB帧；未进行目标视频训练，也没有读取数据集正确答案。','','[全部15段视频、局部图和两指距离曲线](index.html) · [完整指标表](metrics.csv)','','## 目前的判断','','MINT已成为可运行的新候选，但没有足够证据证明其三维精度全面优于WiLoR，暂不全面替换原方法。可见的左右手冲突有部分修复；模糊和遮挡下的形状错误仍存在。主线继续保留现有方法作为对照。','','## 输出覆盖与空缺（不是准确率）','','|数据源，各750帧|原WiLoR有输出|MINT有输出|原/MINT手实例|原/MINT最长空帧|','|---|---:|---:|---:|---:|']
 for x in aggregates:lines.append(f"|{x['dataset']}|{x['baseline_output']} ({x['baseline_output']/7.5:.1f}%)|{x['mint_output']} ({x['mint_output']/7.5:.1f}%)|{x['baseline_hands']}/{x['mint_hands']}|{x['baseline_max_gap']}/{x['mint_max_gap']}|")
 total_before=sum(x['baseline_output'] for x in aggregates);total_after=sum(x['mint_output'] for x in aggregates)
 lines+=['',f'本轮总有输出帧{total_before}/2250（{total_before/22.5:.1f}%）→{total_after}/2250（{total_after/22.5:.1f}%）；但OakInk2和EPIC最长全空24→25帧，不能说所有连续性指标改善。','','单段失败也需保留：厨房P05片段两种方法都有128/150帧输出，但最长连续空缺由8帧增加到22帧。因此总帧数相同也可能有很不同的使用体验。','','更多输出可能既包括找回真实手，也包括误检；空缺可能是手真的不在画面中。不能据此宣布准确率提升。','','## 直接看真实结果','','![厨房失败片段新模型对照](epic_P03_02_w32/review/000099.png)','','![相同画法的逐手放大](epic_P03_02_w32/review/hand_closeups_frame99.png)','','[该段连续视频](epic_P03_02_w32/review/comparison.mp4) · [手指相对间距曲线](epic_P03_02_w32/review/pinch_gap.png)','','图中青色线是预测轮廓。MINT恢复两只手，但运动模糊右手的形状仍不确定。手部裁剪仅用于显示，来自之前的RGB预测框，没有作为MINT输入。','','## 左右手标签修复','','在15段中的4段调整45个预测标签，同侧多候选帧66→42；其他11段没有改动。检测框和有输出帧数全部保持不变。没有按画面左右位置指派左右，也没有强制一左一右。用相邻框重叠/运动关联，再对完整轨迹进行置信分数加权投票。这利用未来帧，是离线规则；多数标签或关联错误时也会出错。','','厨房P03第99帧原两手均标Left。修复后HaWoR恢复两只手；该段手实例165→187，WiLoR211→211，输出帧都是109/150。','','[左右标签前后视频](../temporal_v1/label_reviews/epic_P03_02/labels_before_after.mp4) · [网格前后视频](../temporal_v1/comparisons/epic_P03_02/mesh_before_after.mp4)','','四段完整前后对照：']
 for n in changed:lines.append(f'- [{n}](../temporal_v1/comparisons/{n}/mesh_before_after.mp4)')
 lines+=['','## 指尖指标为什么有用','','两指距离=预测网格上拇指尖到食指尖的距离/手网格均方根半径。没有毫米单位；以后可用来检查夹爪开合意图。曲线空白表示缺失或左右身份不明确。相邻变化的中位数/95百分位写入CSV，包含真实动作和预测错误，不当纯抖动或精度。顶点编号使用当前smplx MANO的thumb=744、index=320，已核对两个方法模板。','','## 模型与运行限制','','MINT从整段RGB预测双手、存在性及相机；没有外部检测器。官方权重和所有参数核验通过；32帧原窗口、官方hard拼接、存在性阈值0.5，没有平滑/插值填手。每帧焦距由模型预测，未读取相机JSON。仅展示相机系结果，世界轨迹和物理尺度未验证。','','官方要求24GB显存，本机16GB离线任务实际跑通；首段最高已分配约7.8GiB。不是一般最低配置承诺。使用既有独立Python3.11环境，作者配置面向3.10；没有改Isaac环境。部分任务并行，运行时间不用于公平速度排名。','','MINT预训练包含EPIC-KITCHENS，具体片段交集未知。ViDiHand官方仓库仍未发布运行代码，本轮没有实测它。11项输入/连续性/左右标签边界测试通过。','','[MINT官方代码](https://github.com/wuji-technology/wuji-ego-mint) · [ViDiHand官方代码状态](https://github.com/NTUYWANG103/ViDiHand)','','三维误差多少毫米仍未测；正确答案评估保持关闭。此次有证据支持的是可运行性、部分标签冲突减少和输出连续性变化，尚不能给三维精度冠军。']
 (MINT/'report.md').write_text('\n'.join(lines)+'\n');(MINT/'delivery_audit.json').write_text(json.dumps({'completed_mint_examples':15,'verified_video_frames':2250,'gt_evaluation':False,'datasets':aggregates,'temporal_changed_examples':changed,'examples':details},indent=2))
 class Links(HTMLParser):
  def handle_starttag(self,tag,attrs):
   for k,v in attrs:
    if k in ['src','href'] and v and not urlsplit(v).scheme:assert (MINT/unquote(urlsplit(v).path)).exists(),v
 Links().feed((MINT/'index.html').read_text());print(json.dumps(aggregates,indent=2));print('DELIVERY_AUDIT_PASS')
if __name__=='__main__':main()
