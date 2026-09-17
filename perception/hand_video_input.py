"""Freeze short RGB-only sequences before model results are inspected."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from perception.rgb_input import RGB_MEMBER, read_rgb_member


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',choices=['hot3d','egohos_demo'],required=True)
    p.add_argument('--archive',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=150); a=p.parse_args()
    if not 1<=a.limit<=300: raise ValueError('Small-test limit must be 1..300')
    a.output.mkdir(parents=True,exist_ok=False); rows=[]; images=[]
    if a.source=='hot3d':
        with tarfile.open(a.archive) as tar:
            names=sorted(n for n in tar.getnames() if RGB_MEMBER.fullmatch(n))[:a.limit]
            for name in names:
                im,digest=read_rgb_member(tar,name)
                images.append(im.transpose(Image.Transpose.ROTATE_270)); rows.append({'source_rgb_member':name,'source_sha256':digest})
        fps=30.; cadence='Playback at assumed 30 fps; no GT camera/timestamp JSON read; timing not independently verified'
        dataset='HOT3D clip-001889 familiar development clip'
    else:
        # Only the first raw demo video, chosen by name before inference. No masks.
        name='testvideos/testvideo1_short.mp4'
        with zipfile.ZipFile(a.archive) as z:
            payload=z.read(name)
        video_path=a.output/'source_video.mp4'; video_path.write_bytes(payload)
        cap=cv2.VideoCapture(str(video_path)); fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not cap.isOpened() or not 0<fps<241: raise ValueError('Invalid source video')
        for i in range(a.limit):
            ok,bgr=cap.read()
            if not ok: break
            images.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
            rows.append({'source_rgb_member':name+f'#frame={i}'})
        cap.release(); cadence='FPS from video container, not GT annotations'
        dataset='EgoHOS official raw video demo; underlying benchmark split unverified'
    if not images: raise ValueError('Empty sequence')
    for i,(im,row) in enumerate(zip(images,rows)):
        row['image']=f'{i:06d}.png'; im.save(a.output/row['image'])
        row['input_sha256']=hashlib.sha256((a.output/row['image']).read_bytes()).hexdigest()
    selected=np.linspace(0,len(images)-1,min(6,len(images)),dtype=int)
    preview=Image.new('RGB',(1200,640),'#141a24')
    for j,i in enumerate(selected):
        tile=Image.new('RGB',(400,320),'#141a24'); small=ImageOps.contain(images[i],(400,285))
        tile.paste(small,((400-small.width)//2,30)); ImageDraw.Draw(tile).text((8,8),f'{a.source} RGB frame {i} | NO GT',fill='white')
        preview.paste(tile,((j%3)*400,(j//3)*320))
    preview.save(a.output/'input_preview.png')
    with imageio.get_writer(a.output/'input.mp4',fps=fps,codec='libx264',macro_block_size=1) as w:
        for im in images: w.append_data(np.array(ImageOps.pad(im,(768,768))))
    manifest={'protocol':'RGB_ONLY_ZERO_SHOT_V1','dataset':dataset,'annotation_payloads_read':False,
        'camera_parameters_used':False,'metric_scale_known':False,'sequence_contiguous':True,
        'sampling':f'first {len(images)} consecutive RGB frames, frozen before inference',
        'playback_fps':fps,'cadence_note':cadence,'archive_sha256':hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        'source_url':'https://github.com/owenzlz/EgoHOS/blob/main/download_testvideos.sh' if a.source=='egohos_demo' else 'existing tools/hot3d_data/clip-001889.tar',
        'frames':rows}
    (a.output/'rgb_manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps({k:v for k,v in manifest.items() if k!='frames'},indent=2))


if __name__=='__main__': main()
