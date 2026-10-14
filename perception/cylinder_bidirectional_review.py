"""Show disagreement between two seeded video predictions; never fill gaps."""
import hashlib,json,argparse
from pathlib import Path
import cv2,imageio.v2 as imageio,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from collections import Counter

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def classify(a,b):
    union=a|b;both=a&b
    area=int(union.sum());iou=float(both.sum()/area) if area else None
    border=bool(union[0].any() or union[-1].any() or union[:,0].any() or union[:,-1].any())
    if not area:status='both_empty'
    elif border:status='image_edge'
    elif not a.any() or not b.any():status='one_direction_only'
    elif iou<.8:status='disagreement'
    else:status='consistent_2d_only'
    return status,iou,border

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--automatic',action='store_true');args=ap.parse_args()
    out=ROOT/('bidirectional_automatic_v1' if args.automatic else 'bidirectional_review_v1');out.mkdir(exist_ok=False)
    forward=ROOT/('sam2_automatic_v1' if args.automatic else 'sam2_track_v1');reverse=ROOT/('sam2_automatic_reverse_v1' if args.automatic else 'sam2_reverse_v1')
    fr=json.loads((forward/'report.json').read_text());rr=json.loads((reverse/'report.json').read_text())
    assert fr['revision']==rr['revision'] and fr['gt_inputs_used'] is rr['gt_inputs_used'] is False
    index=[{row['frame']:row for row in report['frames']} for report in [fr,rr]]
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
    labels=dict(both_empty='双方都为空',image_edge='区域碰到画面边界',one_direction_only='仅一个方向有输出',disagreement='前后预测分歧',consistent_2d_only='二维预测一致；仍非三维验证')
    rows=[]
    with imageio.get_writer(out/'comparison.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for i in range(150):
            rgb=np.array(Image.open(ROOT/'input'/f'{i:06d}.png').convert('RGB'));masks=[]
            for k,p in enumerate([forward,reverse]):
                mp=p/'masks'/f'{i:06d}.png';assert sha(mp)==index[k][i]['mask_sha256'];masks.append(np.array(Image.open(mp))>0)
            a,b=masks;status,iou,border=classify(a,b);union=a|b
            overlay=rgb.copy()
            for mask,color in [(a&b,[0,255,120]),(a&~b,[0,210,255]),(b&~a,[255,70,210])]:overlay[mask]=(.5*rgb[mask]+.5*np.array(color)).astype(np.uint8)
            canvas=Image.new('RGB',(1104,764),'#142331');canvas.paste(Image.fromarray(overlay).resize((704,704)),(0,60));d=ImageDraw.Draw(canvas)
            d.text((10,6),f'帧{i}：{labels[status]}',font=font,fill='white')
            d.text((10,32),'绿：双方一致 / 青：仅正向 / 紫：仅倒序；'+('自动两个起点，含未来帧' if args.automatic else '含未来帧与人工第二起点'),font=font,fill='#ffdf91')
            ys,xs=np.where(union)
            if len(xs):
                crop=[max(0,int(xs.min())-25),max(0,int(ys.min())-25),min(rgb.shape[1],int(xs.max())+26),min(rgb.shape[0],int(ys.max())+26)]
                tile=ImageOps.contain(Image.fromarray(overlay).crop(crop),(390,440));canvas.paste(tile,(710,150))
            d.text((715,90),'区域重合率：'+('无' if iou is None else f'{iou:.3f}'),font=font,fill='white')
            writer.append_data(np.array(canvas))
            if i%10==0 or i in [11,29,121,122,139,149]:canvas.save(out/f'{i:06d}.jpg',quality=94)
            rows.append(dict(frame=i,forward_area=int(a.sum()),reverse_area=int(b.sum()),iou=iou,status=status,
                             touches_image_edge=border,approved_for_3d_geometry=False))
    with imageio.get_reader(out/'comparison.mp4') as rd:decoded=sum(1 for _ in rd)
    assert decoded==150
    result=dict(gt_inputs_used=False,uses_future_frames=True,manual_seed_frames=[] if args.automatic else [0,149],automatic_seed_frames=[0,149] if args.automatic else [],iou_threshold=.8,
                threshold_purpose='development disagreement flag, not calibrated accuracy',decoded_video_frames=decoded,
                status_counts=dict(Counter(r['status'] for r in rows)),frames=rows,
                limitation='No automatic identity guarantee; same-model agreement cannot establish shape/contact truth. No merged mask invented.')
    (out/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['status_counts']))

if __name__=='__main__':main()
