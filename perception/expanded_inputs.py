"""RGB-only preparation; no annotation loaders, pose files, meshes, calibration."""
import argparse,json,hashlib,tarfile,io
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import numpy as np,imageio.v2 as imageio,cv2
from perception.rgb_input import RGB_MEMBER,read_rgb_member
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
def save_input(out,images,rows,dataset,source,fps,cadence,extra=None):
 out.mkdir(parents=True,exist_ok=True)
 for i,(im,row) in enumerate(zip(images,rows)):
  im=ImageOps.contain(im,(960,960));row['image']=f'{i:06d}.png';im.save(out/row['image']);row['input_sha256']=hashlib.sha256((out/row['image']).read_bytes()).hexdigest()
 manifest={'protocol':'RGB_ONLY_ZERO_SHOT_V1','dataset':dataset,'annotation_payloads_read':False,'camera_parameters_used':False,'metric_scale_known':False,'sequence_contiguous':True,'sampling':'150 consecutive RGB frames; sequence selection frozen before inference','playback_fps':fps,'cadence_note':cadence,'source_url':source,'resize':'aspect preserved, max dimension960','frames':rows,**(extra or {})}
 (out/'rgb_manifest.json').write_text(json.dumps(manifest,indent=2));board=Image.new('RGB',(1200,680),'#14202e')
 with imageio.get_writer(out/'input.mp4',fps=fps,codec='libx264',macro_block_size=1) as w:
  for row in rows:w.append_data(np.asarray(ImageOps.pad(Image.open(out/row['image']),(768,768))))
 for j,i in enumerate(np.linspace(0,len(rows)-1,6,dtype=int)):
  im=ImageOps.contain(Image.open(out/rows[i]['image']),(390,300));x=j%3*400;y=j//3*340;board.paste(im,(x+(400-im.width)//2,y+30));ImageDraw.Draw(board).text((x+8,y+8),f'{out.name} frame {i} | RGB only',fill='white')
 board.save(out/'input_preview.png');print('FROZEN',out,len(rows),flush=True)
def hot3d():
 plan=json.loads((ROOT/'selection_plan.json').read_text())
 for name in plan['hot3d']:
  out=ROOT/'inputs'/('hot3d_'+name)
  if (out/'rgb_manifest.json').exists():continue
  archive=Path('tools/hot3d_data')/(name+'.tar');images=[];rows=[]
  with tarfile.open(archive) as tar:
   for member in sorted(n for n in tar.getnames() if RGB_MEMBER.fullmatch(n))[:150]:
    im,digest=read_rgb_member(tar,member);images.append(im.transpose(Image.Transpose.ROTATE_270));rows.append({'source_rgb_member':member,'source_sha256':digest})
  save_input(out,images,rows,'HOT3D',str(archive),30.,'Playback30fps assumed; no timestamp/camera JSON read',{'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()})
def oak_preview():
 for tarpath in sorted((ROOT/'downloads').glob('*.tar')):
  out=ROOT/'camera_review'/tarpath.stem;out.mkdir(parents=True,exist_ok=True)
  images={}
  with tarfile.open(tarpath) as tar:
   for m in tar:
    parts=Path(m.name).parts
    if m.isfile() and len(parts)==3 and parts[2].endswith('.png') and parts[1] not in images:
     im=Image.open(io.BytesIO(tar.extractfile(m).read())).convert('RGB');images[parts[1]]=im;im.save(out/(parts[1]+'.png'))
  board=Image.new('RGB',(1200,800),'#14202e')
  for j,(cam,im) in enumerate(images.items()):
   tile=ImageOps.contain(im,(590,350));board.paste(tile,(j%2*600,j//2*400+40));ImageDraw.Draw(board).text((j%2*600+10,j//2*400+10),cam+' RGB ONLY',fill='white')
  board.save(out/'camera_views.png');print('CAMERAS',tarpath.stem,list(images),flush=True)
def oak(cam):
 plan=json.loads((ROOT/'selection_plan.json').read_text())
 for j,item in enumerate(plan['oakink2']):
  tarpath=ROOT/'downloads'/Path(item['path']).name;out=ROOT/'inputs'/f'oakink2_{j+1:02d}'
  if (out/'rgb_manifest.json').exists():continue
  images=[];rows=[]
  with tarfile.open(tarpath) as tar:
   members=sorted([m for m in tar.getmembers() if m.isfile() and len(Path(m.name).parts)==3 and Path(m.name).parts[1]==cam and m.name.endswith('.png')],key=lambda m:m.name)
   start=max(0,(len(members)-150)//2);members=members[start:start+150]
   for m in members:
    b=tar.extractfile(m).read();images.append(Image.open(io.BytesIO(b)).convert('RGB'));rows.append({'source_rgb_member':m.name,'source_sha256':hashlib.sha256(b).hexdigest()})
  assert len(rows)==150
  save_input(out,images,rows,'OakInk2','https://huggingface.co/datasets/kelvin34501/OakInk-v2/resolve/main/'+item['path'],30.,'Official RGB30fps; source frame numbering follows120Hz mocap clock, no mocap data read',{'camera_stream':cam,'temporal_selection':'middle150frames; changed before any OakInk inference because raw first frame shows calibration pose','camera_selection':'visual review of raw RGB views only; no calibration/pose annotations read','archive_sha256':item['lfs']['oid']})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['hot3d','oak_preview','oak']);p.add_argument('--camera');a=p.parse_args()
 if a.mode=='hot3d':hot3d()
 elif a.mode=='oak_preview':oak_preview()
 else:oak(a.camera)
