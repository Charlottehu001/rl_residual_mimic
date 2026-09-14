"""Download a small explicit set of training clips and export visual screening sheets."""
import argparse
import json
import tarfile
import subprocess
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np

ROOT = 'https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('ids', nargs='+', type=int)
    a = p.parse_args()
    dest = Path('tools/hot3d_data'); dest.mkdir(parents=True, exist_ok=True)
    out = Path('artifacts/hot3d/screening'); out.mkdir(parents=True, exist_ok=True)
    for cid in a.ids:
        name = f'clip-{cid:06d}'
        path = dest / (name+'.tar')
        if not path.exists():
            tmp = path.with_suffix('.part')
            subprocess.run(['curl','-fsSL','--retry','3','--max-time','180','-o',str(tmp),ROOT+'train_aria/'+name+'.tar'],check=True)
            tmp.rename(path)
        with tarfile.open(path) as tar:
            keys = sorted(n[:-10] for n in tar.getnames() if n.endswith('.info.json'))
            def read(key, suffix):
                return json.load(tar.extractfile(key+'.'+suffix+'.json'))
            times = [read(k,'info')['ref_timestamp_ns'] for k in keys]
            rows = []
            panels = []
            writer = imageio.get_writer(out/(name+'.mp4'),fps=1e9/np.median(np.diff(times)),codec='libx264')
            try:
                for i,k in enumerate(keys):
                    im = imageio.imread(tar.extractfile(k+'.image_214-1.jpg'))
                    im = cv2.resize(cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE),(480,480))
                    cv2.rectangle(im,(0,0),(480,28),(0,0,0),-1)
                    cv2.putText(im,f'{cid} frame {i}  {(times[i]-times[0])/1e9:.2f}s',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                    writer.append_data(im)
                    if i in np.linspace(0,len(keys)-1,12,dtype=int):
                        panels.append(cv2.resize(im,(320,320)))
                    objects=read(k,'objects')
                    hands=read(k,'hands')
                    rows.append({'frame':i,'time_s':(times[i]-times[0])/1e9,
                        'objects':{oid:[{'name':x['object_name'],'pose':x['T_world_from_object']} for x in xs] for oid,xs in objects.items()},
                        'wrists':{side:x['umetrack_pose']['T_world_from_wrist']['translation_xyz'] for side,x in hands.items() if x and 'umetrack_pose' in x}})
            finally:
                writer.close()
            imageio.imwrite(out/(name+'.png'),np.concatenate([np.concatenate(panels[j:j+4],axis=1) for j in range(0,12,4)],axis=0))
            (out/(name+'.json')).write_text(json.dumps({'info':read(keys[0],'info'),'frames':rows}))
            print(name,read(keys[0],'info')['sequence_id'],flush=True)


if __name__=='__main__':
    main()
