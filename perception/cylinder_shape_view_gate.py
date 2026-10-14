"""Conservative predicted-hand-box screening, not occlusion ground truth."""
import hashlib,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
from collections import Counter

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    out=ROOT/'shape_view_gate_v1';out.mkdir(exist_ok=False)
    inputs=json.loads((ROOT/'inputs.json').read_text());lock=json.loads((ROOT/'input_lock.json').read_text())
    assert sha(ROOT/'inputs.json')==lock['inputs.json']
    review=json.loads((ROOT/'bidirectional_review_v1/report.json').read_text());hands={i:[] for i in range(150)}
    for instance in inputs['instances']:hands[instance['frame']].append(instance['predicted_box'])
    rows=[];font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
    for r in review['frames']:
        i=r['frame'];rgb=np.array(Image.open(ROOT/'input'/f'{i:06d}.png').convert('RGB'))
        a=np.array(Image.open(ROOT/'sam2_track_v1/masks'/f'{i:06d}.png'))>0
        b=np.array(Image.open(ROOT/'sam2_reverse_v1/masks'/f'{i:06d}.png'))>0
        union=a|b;area=int(union.sum());h,w=union.shape;handmask=np.zeros_like(union)
        for box in hands[i]:
            x0,y0,x1,y1=box;x0=max(0,int(np.floor(x0)));y0=max(0,int(np.floor(y0)));x1=min(w,int(np.ceil(x1)));y1=min(h,int(np.ceil(y1)))
            handmask[y0:y1,x0:x1]=True
        overlap=int((union&handmask).sum());ratio=overlap/max(1,area)
        eligible=r['status']=='consistent_2d_only' and area>=500 and overlap==0
        status='candidate_outline_view' if eligible else ('possible_hand_occlusion' if overlap else r['status'])
        rows.append(dict(frame=i,status=status,mask_area=area,pixels_inside_predicted_hand_boxes=overlap,
                         possible_occlusion_fraction=ratio,outline_review_candidate=eligible,
                         geometry_validated=False,source_mask='two_direction_union_for_screening_only'))
        if i in [0,10,20,30,60,90,110,120,140,149]:
            ys,xs=np.where(union)
            if len(xs):
                margin=60;crop=(max(0,int(xs.min())-margin),max(0,int(ys.min())-margin),min(w,int(xs.max())+margin),min(h,int(ys.max())+margin))
            else:crop=(0,0,w,h)
            overlay=rgb.copy();overlay[union]=(.65*rgb[union]+.35*np.array([0,255,120])).astype(np.uint8)
            for box in hands[i]:cv2.rectangle(overlay,tuple(np.array(box[:2],int)),tuple(np.array(box[2:],int)),(255,80,60),3)
            tile=ImageOps.contain(Image.fromarray(overlay).crop(crop),(540,480));board=Image.new('RGB',(580,600),'#142331');d=ImageDraw.Draw(board)
            board.paste(tile,((580-tile.width)//2,95));d.text((15,10),f'帧{i}：'+('进入轮廓复核候选' if eligible else '不进入完整轮廓候选'),font=font,fill='white')
            d.text((15,40),f'预测区域落入预测手框比例：{ratio:.3f}',font=font,fill='#ffdf91')
            d.text((15,70),'绿：物体预测 / 红框：手预测；不是遮挡真值',font=font,fill='white')
            board.save(out/f'{i:06d}.jpg',quality=94)
    report=dict(gt_inputs_used=False,uses_future_frames=True,hand_input_sha256=sha(ROOT/'inputs.json'),
                thresholds=dict(min_union_area=500,required_hand_box_overlap_pixels=0),
                interpretation='Conservative development screen only; zero overlap does not prove absence of occlusion.',
                frames=rows,candidate_frames=[r['frame'] for r in rows if r['outline_review_candidate']],
                status_counts=dict(Counter(r['status'] for r in rows)),approved_geometry=False)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='frames'}))

if __name__=='__main__':main()
