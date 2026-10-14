"""One fixed RGB-only continuous preview window; not original VRS frames."""
import argparse
import json
from pathlib import Path
import av
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from perception.grasp_candidate_review import f, sha


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sequence',default='P0003_c701bd11')
    p.add_argument('--start',type=float,default=12)
    p.add_argument('--stop',type=float,default=21)
    p.add_argument('--name',default='phone_12_21')
    a=p.parse_args()
    if not 0<=a.start<a.stop or a.stop-a.start>20:raise ValueError('Window must be <=20s')
    if any(Path(v).name!=v or v in ('.','..') for v in (a.sequence,a.name)):raise ValueError('Invalid path name')
    root = Path('artifacts/rgb_only/hot3d_long_v1')/a.sequence
    out = root/a.name
    out.mkdir(exist_ok=False)
    rows=[]
    with av.open(str(root/'official_rgb_preview.mp4')) as c:
        s=c.streams.video[0]; fps=float(s.average_rate)
        c.seek(int(a.start/s.time_base),stream=s)
        with imageio.get_writer(out/'rgb.mp4',fps=fps,codec='libx264',macro_block_size=1) as writer:
            for frame in c.decode(s):
                if frame.time is None or frame.time<a.start:continue
                if frame.time>=a.stop:break
                im=frame.to_image().convert('RGB');path=out/f'{len(rows):06d}.png';im.save(path,compress_level=1)
                writer.append_data(np.asarray(im))
                rows.append({'image':path.name,'source_time_s':float(frame.time),'sha256':sha(path)})
    with imageio.get_reader(out/'rgb.mp4') as reader: decoded=sum(1 for _ in reader)
    assert decoded==len(rows) and len(rows)>0
    assert np.allclose(np.diff([r['source_time_s'] for r in rows]),1/fps,atol=1e-5)
    board=Image.new('RGB',(1440,6*350),'#14202e');d=ImageDraw.Draw(board)
    for j,t in enumerate(np.linspace(a.start,a.stop-1/fps,18)):
        row=min(rows,key=lambda r:abs(r['source_time_s']-t));x=j%3*480;y=j//3*350
        im=ImageOps.contain(Image.open(out/row['image']),(470,300));board.paste(im,(x+(480-im.width)//2,y+40))
        d.text((x+8,y+4),f"RGB preview | {row['source_time_s']:.2f}s",font=f(22),fill='white')
    board.save(out/'timeline.jpg',quality=94)
    report={'source_video_sha256':sha(root/'official_rgb_preview.mp4'),'source_is_preview':True,
            'window_s':[a.start,a.stop],'selection':'assistant RGB visual screening, before model inference',
            'gt_used':False,'camera_parameters_used':False,'fps':fps,'decoded_output_frames':decoded,'frames':rows}
    (out/'rgb_manifest.json').write_text(json.dumps(report,indent=2))
    print('VERIFIED_CONTINUOUS_WINDOW',len(rows),'frames',fps,'fps')


if __name__=='__main__':main()
