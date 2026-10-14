"""Bounded label-free long-video screening and contiguous RGB windows."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path
import av
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from perception.epic_rgb_fetch import HTTPFile
from perception.grasp_candidate_review import sha,f

ROOT=Path('artifacts/rgb_only/rigid_long_v1')


class BoundedVideo(HTTPFile):
    def __init__(self,url):
        super().__init__(url)
        self.block=8*1024**2
    def read(self,n=-1):
        n=self.size-self.pos if n<0 else min(n,self.size-self.pos)
        out=bytearray()
        while len(out)<n:
            k=self.pos//self.block
            if k not in self.cache:
                start=k*self.block;end=min(self.size-1,start+self.block-1)
                if self.downloaded+end-start+1>512*1024**2:raise RuntimeError('512 MiB budget exceeded')
                for attempt in range(2):
                    try:
                        req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
                        with urllib.request.urlopen(req,timeout=15) as r:
                            if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                                raise RuntimeError('Invalid range response')
                            data=r.read()
                        if len(data)!=end-start+1:raise RuntimeError('Incomplete range')
                        self.cache[k]=data;self.downloaded+=len(data);break
                    except Exception:
                        if attempt==1:raise
            block=self.cache[k];offset=self.pos%self.block;m=min(n-len(out),len(block)-offset)
            if m<=0:break
            out.extend(block[offset:offset+m]);self.pos+=m
        return bytes(out)


def main():
    p=argparse.ArgumentParser();p.add_argument('--video',choices=['P02_01','P03_02'],required=True)
    p.add_argument('--start',type=float,default=0);p.add_argument('--stop',type=float,default=300)
    p.add_argument('--step',type=float,default=5);p.add_argument('--continuous',action='store_true');a=p.parse_args()
    if not 0<=a.start<a.stop<=600:raise ValueError('Bounded first ten minutes only')
    if a.continuous and a.stop-a.start>30:raise ValueError('Continuous windows limited to30s')
    if not a.continuous and a.step<2:raise ValueError('Screening cadence must be >=2s')
    mode='windows' if a.continuous else 'screen'
    out=ROOT/mode/f'{a.video}_{a.start:g}_{a.stop:g}';out.mkdir(parents=True,exist_ok=False)
    url=f'https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/train/{a.video.split("_")[0]}/{a.video}.MP4'
    try:remote=BoundedVideo(url)
    except urllib.error.HTTPError as e:
        if e.code!=404:raise
        url=url.replace('/train/','/test/');remote=BoundedVideo(url)
    rows=[];writer=None
    with av.open(remote) as container:
        stream=container.streams.video[0];fps=float(stream.average_rate)
        duration=float(stream.duration*stream.time_base) if stream.duration else None
        def record(frame,requested=None):
            i=len(rows);im=ImageOps.contain(frame.to_image().convert('RGB'),(960,960));name=f'{i:06d}.png';im.save(out/name)
            rows.append({'image':name,'source_time_seconds':float(frame.time),'source_pts':int(frame.pts),
                         'requested_time_seconds':requested,'input_sha256':sha(out/name)})
            (out/'progress.json').write_text(json.dumps({'status':'partial until rgb_manifest.json exists',
                'source_url':url,'annotation_payloads_read':False,'frames':rows},indent=2))
            if writer is not None:writer.append_data(np.asarray(ImageOps.pad(im,(960,544))))
        try:
            if a.continuous:
                writer=imageio.get_writer(out/'rgb.mp4',fps=fps,codec='libx264',macro_block_size=1)
                container.seek(int(a.start/stream.time_base),stream=stream)
                for frame in container.decode(stream):
                    if frame.time is None or frame.time<a.start:continue
                    if frame.time>=a.stop:break
                    record(frame)
            else:
                for t in np.arange(a.start,min(a.stop,duration or a.stop),a.step):
                    container.seek(int(t/stream.time_base),stream=stream)
                    for frame in container.decode(stream):
                        if frame.time is not None and frame.time>=t:
                            record(frame,float(t));break
                    print(json.dumps({'video':a.video,'requested_s':float(t),'saved':len(rows),'network_MiB':remote.downloaded/1024**2}),flush=True)
        finally:
            if writer is not None:writer.close()
    if not rows:raise ValueError('No RGB decoded')
    for start in range(0,len(rows),20 if not a.continuous else len(rows)):
        indices=list(range(start,min(start+20,len(rows)))) if not a.continuous else np.linspace(0,len(rows)-1,20,dtype=int).tolist()
        board=Image.new('RGB',(1600,5*280),'#14202e');d=ImageDraw.Draw(board)
        for j,i in enumerate(indices):
            row=rows[i];im=Image.open(out/row['image']);tile=ImageOps.contain(im,(392,235));x=j%4*400;y=j//4*280
            board.paste(tile,(x,y+35));d.text((x+5,y+4),f'{a.video} | {row["source_time_seconds"]:.2f}s',font=f(22),fill='white')
        board.save(out/f'timeline_{start:03d}.jpg',quality=91)
    report={'protocol':'RGB_ONLY_ZERO_SHOT_V1','source_url':url,'source_duration_seconds':duration,
            'annotation_payloads_read':False,'camera_parameters_used':False,'gt_inputs_used':False,
            'sequence_contiguous':a.continuous,'playback_fps':fps,'metric_scale_known':False,
            'sampling':'all decoded frames in selected time window' if a.continuous else f'every {a.step:g}s, NOT continuous',
            'selection':'RGB exploratory review; no action labels; window before any new model inference',
            'source_video_bytes':remote.size,'downloaded_bytes':remote.downloaded,'frames':rows}
    if a.continuous:
        with imageio.get_reader(out/'rgb.mp4') as r:assert sum(1 for _ in r)==len(rows)
    (out/'rgb_manifest.json').write_text(json.dumps(report,indent=2));print('READY',out,len(rows),flush=True)


if __name__=='__main__':main()
