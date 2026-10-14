"""Recover report from saved predictions and audit every mask/video frame."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    out=ROOT/'sam2_track_v1';protocol=json.loads((out/'protocol.json').read_text())
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text());rows=[]
    for i,row in enumerate(manifest['frames']):
        p=ROOT/'input'/row['image'];assert sha(p)==row['input_sha256']
        mp=out/'masks'/f'{i:06d}.png';mask=np.array(Image.open(mp));assert set(np.unique(mask)).issubset({0,255})
        assert mask.shape==np.array(Image.open(p)).shape[:2]
        ys,xs=np.where(mask>0);box=None if not len(xs) else [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
        rows.append(dict(frame=i,rgb_sha256=sha(p),mask_sha256=sha(mp),area=int((mask>0).sum()),box=box,
                         touches_image_edge=bool(len(xs) and (xs.min()==0 or ys.min()==0 or xs.max()==mask.shape[1]-1 or ys.max()==mask.shape[0]-1))))
    with imageio.get_reader(out/'tracking.mp4') as rd:decoded=sum(1 for _ in rd)
    assert len(rows)==decoded==150
    protocol.update(frames=rows,decoded_video_frames=decoded,nonempty_frames=sum(r['area']>0 for r in rows),
                    report_recovered_from_saved_masks=True,original_failure='JSON serialization of loading_info set; predictions unchanged',
                    empty_frames=[r['frame'] for r in rows if r['area']==0])
    (out/'report.json').write_text(json.dumps(protocol,indent=2))
    picks=[0,11,30,60,90,110,120,130,140,149];board=Image.new('RGB',(1656,1910),'#142331')
    for j,i in enumerate(picks):
        im=Image.open(out/'review'/f'{i:06d}.jpg').resize((828,573))
        # Separate pages keep detail legible instead of an unreadable large sheet.
        if j%4==0:page=Image.new('RGB',(1656,1146),'#142331')
        page.paste(im,((j%4)%2*828,(j%4)//2*573))
        if j%4==3 or j==len(picks)-1:page.save(out/f'overview_{j//4}.jpg',quality=94)
    print(json.dumps(dict(nonempty=protocol['nonempty_frames'],empty=protocol['empty_frames'],decoded=decoded)))

if __name__=='__main__':main()
