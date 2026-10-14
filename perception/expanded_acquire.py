"""Fetch only official RGB archives/video segments selected before predictions."""
import json,subprocess,hashlib,concurrent.futures
from pathlib import Path
import imageio_ffmpeg
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
plan=json.loads((ROOT/'selection_plan.json').read_text());downloads=ROOT/'downloads';downloads.mkdir(exist_ok=True)
def oak(item):
 name=item['path'].split('/')[-1];target=downloads/name
 if not target.exists():
  subprocess.run(['curl','-fL','--retry','3','--max-time','600','-o',str(target)+'.part','https://huggingface.co/datasets/kelvin34501/OakInk-v2/resolve/main/'+item['path']+'?rgb_only_full=1'],check=True,stdout=subprocess.DEVNULL,stderr=open(downloads/(name+'.log'),'w'))
  h=hashlib.sha256()
  with open(str(target)+'.part','rb') as f:
   for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
  assert h.hexdigest()==item['lfs']['oid'],'Archive SHA mismatch'
  Path(str(target)+'.part').rename(target)
 print('OAK_READY',name,flush=True)
def epic(vid):
 out=ROOT/'inputs'/('epic_'+vid);out.mkdir(parents=True,exist_ok=True)
 url='https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/train/'+vid.split('_')[0]+'/'+vid+'.MP4'
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','warning','-ss','30','-i',url,'-frames:v','150','-an','-vf','scale=960:-2','-start_number','0',str(out/'%06d.png')],check=True,stdout=subprocess.DEVNULL,stderr=open(out/'decode.log','w'),timeout=240)
 (out/'source.json').write_text(json.dumps({'url':url,'start_seconds':30,'resize':'width960 aspect preserved','fps_note':'read from decoder log/container; no temporal subsampling'},indent=2));print('EPIC_READY',vid,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(oak,x) for x in plan['oakink2']]+[pool.submit(epic,x) for x in plan['epic_kitchens']]
  for f in concurrent.futures.as_completed(futures):
   try:f.result()
   except Exception as e:print('ACQUISITION_ERROR',repr(e),flush=True)
