"""Readable failed-candidate audit, preserving original benchmark predictions."""
import json
from html.parser import HTMLParser
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from perception.contact_hawor_bridge import OUT
from perception.cup_body_proxy import FONT

def main():
    folder=OUT/'candidate_audit_v1';z=np.load(folder/'proximity.npz');r=json.loads((folder/'report.json').read_text())
    fit=json.loads((OUT/'translation_fit_v1/report.json').read_text())
    # Each curve is min over fingers for that hypothesis; robust test below requires SAME finger.
    gaps=z['gaps_hand_radii'];mins=np.min(gaps,axis=2)
    fig,ax=plt.subplots(figsize=(12,4),dpi=100)
    for j,(label,color) in enumerate([('depth/size x0.9','#2b83ba'),('nominal x1.0','#d9a500'),('depth/size x1.1','#ab3e48')]):
        ax.plot(np.arange(50),mins[:,j],label=label,color=color,marker='.',markersize=4)
    ax.axhline(.2,ls='--',c='black',label='exploratory near threshold0.2')
    ax.set(xlabel='RGB frame',ylabel='Nearest tip-to-body gap / hand radius',xlim=(0,49),ylim=(0,max(1,float(np.nanmax(mins))*1.05)))
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.canvas.draw();arr=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();plt.close(fig)
    board=Image.new('RGB',(1200,630),'#14202e');board.paste(Image.fromarray(arr),(0,110));d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,23)
    frames=np.flatnonzero(z['nominal'].any(1)).tolist()
    d.text((15,12),'接触候选审核：改变深度假设后，近距离不能保持',font=font,fill='white')
    d.text((15,55),f'单一假设近距离帧：{frames}；三假设同一指尖通过：0帧',font=font,fill='#ffe099')
    d.text((15,535),'曲线断开处没有左手输出；没有补帧。虚线是探索阈值，不是真实接触标签。',font=font,fill='white')
    d.text((15,577),'杯把未重建，因此这个杯身距离测试也不能验证人抓杯把。',font=font,fill='#ffe099')
    board.save(folder/'gap_curves.jpg',quality=94)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>接触诊断推进：结果与门槛</title>
<style>body{max-width:1500px;margin:30px auto;padding:20px;background:#14202e;color:white;font:19px/1.7 sans-serif}img,video{max-width:100%}a{color:#8ee6ff}</style>
<h1>相机换算 → 平移适配 → 连续接触候选审核</h1>
<p>本轮未用真值修正推理，未改五模型评测预测，未新增模型。固定主HaWoR、备WiLoR，同一001949前50帧、左手。</p>
<h2>1. 换算公式没有发现偏差</h2><img src="camera_audit_v1/000049.jpg"><p>直接提取作者get_trans函数，74次输入对照最大差0。它验证局部换算，不验证原始网络相机预测、输入裁剪适配或焦距假设。两模型本页均采用hypot(W,H)假设焦距，WiLoR也转换到这一共同相机。</p><video controls preload="metadata" src="camera_audit_v1/main_backup.mp4"></video>
<h2>2. 只改位置的受限对照</h2><img src="translation_fit_v1/000049.jpg"><p>保留HaWoR形状、姿态、旋转，只优化三维平移，使21关节投影接近WiLoR二维预测。37帧平均一致性残差41.05→8.52像素；第49帧32.8→8.2像素。是预测之间的几何拟合，不是三维准确率提升，不是网络微调。手指仍有可见偏差。</p><video controls preload="metadata" src="translation_fit_v1/before_after.mp4"></video>
<p>代价：手表面中心的逐帧二阶差分RMS从0.0554升到0.0765模型长度单位/帧²，约增38%。它包含真实运动，不是GT稳定性误差；但不能认为画面对齐改善就可直接控制机器人。</p>
<h2>3. 连续候选仍未通过</h2><img src="candidate_audit_v1/000049.jpg"><img src="candidate_audit_v1/gap_curves.jpg">
<p>固定杯身相对形状，逐帧只用预测轮廓拟合位置/朝向。大小以第49帧适配后手深度作假设锚点；三种整段大小/深度为0.9、1、1.1倍，同一相机投影无法区分。阈值0.2预测手半径、连续3帧规则在计算前写入policy.json。37帧有手；5帧名义上有近点；0帧同一指尖在三种假设下都近，连续通过也为0。</p><video controls preload="metadata" src="candidate_audit_v1/candidate_sequence.mp4"></video>
<p>这个结果只拒绝当前假设下的候选，不能证明视频里没有真实接触：人抓的是杯把，而当前网格没有杯把。红点表示未过近距离阈值；黄点仅名义上近；绿点需多假设及连续性通过。</p>
<h2>明确决策</h2><p>当前杯子+无杯把近似不具备验证人手接触所需的几何，不能继续调整阈值把它变成“通过”。相机公式与位置适配的结果保留；此候选不进入Robotiq或新Isaac执行。下一阶段必须补足抓握部位的RGB几何证据，或从已有RGB候选中固定一个直接抓主体的物体；这不是新增手模型或更改冻结评测。</p>
<p><a href="camera_audit_v1/report.json">作者公式核验</a> · <a href="translation_fit_v1/report.json">平移适配记录</a> · <a href="candidate_audit_v1/report.json">逐帧几何与候选统计</a> · <a href="candidate_audit_v1/policy.json">计算前固定规则</a> · <a href="index.html">上一轮深度歧义诊断</a></p></html>'''
    class Check(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('href','src'):assert (OUT/v).is_file(),v
    Check().feed(page);(OUT/'progress.html').write_text(page)
    print('NOMINAL_FRAMES',frames,'ROBUST',r['robust_near_frame_count'])

if __name__=='__main__':main()
