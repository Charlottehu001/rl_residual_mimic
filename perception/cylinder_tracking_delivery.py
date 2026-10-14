"""Publish checked local evidence for the cylinder video tracking step."""
import hashlib,html,json,re
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
def main():
    detections=json.loads((ROOT/'tracking_detections_v1/report.json').read_text())
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',18)
    for page in range(4):
        board=Image.new('RGB',(1280,1040),'#142331');draw=ImageDraw.Draw(board)
        for j,row in enumerate(detections['frames'][page*4:page*4+4]):
            im=Image.open(ROOT/'input'/row['image']);draw.text((10,j*260+5),f"帧{int(row['image'][:6])}：全部候选，未按最高分选目标",font=font,fill='white')
            for k,(box,score) in enumerate(zip(row['boxes_xyxy'],row['scores'])):
                tile=ImageOps.contain(im.crop(tuple(map(int,box))),(280,195));board.paste(tile,(k*320+15,j*260+60))
                draw.text((k*320+15,j*260+33),f'候选{k} / 分数{score:.3f}',font=font,fill='#ffdf91')
        board.save(ROOT/'tracking_detections_v1'/f'candidates_{page}.jpg',quality=93)
    sections=[
      ('1. 视频实际提供哪些观察','固定RGB裁剪中正面可见，手持时轮廓缺口来自遮挡；149帧目标此前经过人工身份选择。尚没有充分背面观察。','multiframe_evidence_v1/views.jpg',None),
      ('2. 简单纹理点跟踪失败','仅初始预测区域作为起点。第11帧因可靠点不足停止；11帧数值通过不是11帧正确。','flow_track_v1/000011.jpg','flow_track_v1/tracking.mp4'),
      ('3. 重新检测也会认错目标','16个预先固定时刻重新检测，权重与提示固定。120、130帧没有正确候选，140、149正确罐子不是最高分。','tracking_detections_v1/candidates_3.jpg',None),
      ('4. 标签纹理匹配仍不足','固定初始参考、固定条件；非初始帧仅20帧有唯一通过候选，不能恢复完整轨迹。初始罐盖与整罐同时通过，表明局部匹配不等于完整身份。','identity_match_v1/candidates_0.jpg',None),
      ('5. SAM 2 正向视频区域预测','公开预训练tiny权重，不训练。仅第0帧给旧预测区域，122/150帧有非空输出。122帧后为空，重新出现后没有自动找回。','sam2_track_v1/overview_0.jpg','sam2_track_v1/tracking.mp4'),
      ('6. 倒序追踪：明确额外信息','以已人工确认的149帧预测区域为第二起点，倒序处理；使用未来帧。130帧留下边界小碎片，不能称可靠观察。视频按倒序播放。','sam2_reverse_v1/review/000130.jpg','sam2_reverse_v1/tracking.mp4'),
      ('7. 前后对照与可疑帧','119帧区域重合率过0.8且不触边；17帧触边、4帧双方为空、10帧仅一方有输出。这是数值分类，不是准确率。90帧重合0.828仍有局部错误。','bidirectional_review_v1/000090.jpg','bidirectional_review_v1/comparison.mp4'),
      ('8. 轮廓候选筛查','已有RGB预测手框作保守风险提示；0–23共24帧进入轮廓复核候选。零重叠不证明没有遮挡，也未批准三维几何。','shape_view_gate_v1/000060.jpg',None),
      ('9. 固定失败网格的多帧投影诊断','固定0/11/23帧和原网格，只优化独立正交投影参数。重合0.933/0.861/0.904；搜索用完预算。高重合不能消除真实厚度、背面和相机歧义。没有修正网格或批准接触。','multiframe_projection_v1/comparison.jpg',None)]
    blocks=[]
    for title,desc,img,video in sections:
        block=f'<section><h2>{html.escape(title)}</h2><p>{html.escape(desc)}</p><a href="{img}"><img src="{img}"></a>'
        if video:block+=f'<video controls preload="metadata" src="{video}"></video>'
        blocks.append(block+'</section>')
    page='''<!doctype html><meta charset="utf-8"><title>圆柱罐：视频区域跟踪与多帧几何诊断</title><style>body{max-width:1200px;margin:30px auto;background:#142331;color:#eee;font:18px/1.7 sans-serif}img,video{max-width:100%}section{margin:40px 0;padding:20px;background:#203449}a{color:#9ee5ff}.warning{padding:20px;background:#553822}</style><h1>从单图失败推进到连续区域与多帧检查</h1><p class="warning">本页没有新的机器人执行或合格物体几何。全部区域均为RGB预测；手框、掩码不是真值。倒序分支使用未来帧和人工第二起点。两个方向使用同一模型，不是独立准确率验证。</p>'''+''.join(blocks)
    dest=ROOT/'tracking_progress.html';dest.write_text(page)
    for target in re.findall(r'(?:href|src)="([^"]+)"',page):assert (ROOT/target).is_file(),target
    reports=['flow_track_v1','identity_match_v1','sam2_track_v1','sam2_reverse_v1','bidirectional_review_v1','shape_view_gate_v1','multiframe_projection_v1']
    ledger={}
    for name in reports:
        p=ROOT/name/'report.json';r=json.loads(p.read_text());assert r['gt_inputs_used'] is False
        ledger[name]=dict(report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),decoded_frames=r.get('decoded_video_frames',r.get('decoded_frames')))
    (ROOT/'tracking_delivery.json').write_text(json.dumps(dict(gt_inputs_used=False,links_checked=True,reports=ledger,new_approved_geometry=0,robot_commands_generated=False),indent=2))
    index=ROOT/'index.html';content=index.read_text();marker='<!-- tracking_progress_v1 -->'
    if marker not in content:
        link=marker+'<p><a href="tracking_progress.html">新增：视频区域跟踪、失败对照、遮挡筛查与多帧几何检查</a></p>'
        # Preserve the existing entry and all prior failure notices.
        position=content.find('</body>')
        content=content[:position]+link+content[position:] if position>=0 else content+link
        index.write_text(content)
    print(json.dumps(dict(page=str(dest),sections=len(sections),report_checks=len(ledger))))

if __name__=='__main__':main()
