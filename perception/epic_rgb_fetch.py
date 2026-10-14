"""Range-read RGB video; no action labels, hand detections or camera metadata."""
import io,json,urllib.request,concurrent.futures,time
from pathlib import Path
import av
from perception.expanded_inputs import save_input,ROOT
class HTTPFile(io.RawIOBase):
 def __init__(self,url):
  self.url=url;self.pos=0;self.cache={};self.block=2**20;self.downloaded=0
  with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=30) as r:self.size=int(r.headers['Content-Length'])
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,off,whence=0):
  self.pos=off if whence==0 else self.pos+off if whence==1 else self.size+off
  return self.pos
 def read(self,n=-1):
  n=self.size-self.pos if n<0 else min(n,self.size-self.pos);out=bytearray()
  while len(out)<n:
   k=self.pos//self.block
   if k not in self.cache:
    start=k*self.block;end=min(self.size-1,start+self.block-1)
    for attempt in range(4):
     try:
      with urllib.request.urlopen(urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'}),timeout=90) as r:
       if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise RuntimeError('Invalid byte range response')
       self.cache[k]=r.read();self.downloaded+=len(self.cache[k])
      break
     except Exception:
      if attempt==3:raise
      time.sleep(1)
   chunk=self.cache[k];offset=self.pos%self.block;m=min(n-len(out),len(chunk)-offset)
   if m<=0:break
   out.extend(chunk[offset:offset+m]);self.pos+=m
  return bytes(out)
def fetch(vid,start_seconds=30,name=None):
 name=name or vid
 if (ROOT/'inputs'/('epic_'+name)/'rgb_manifest.json').exists():return
 url=f'https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/train/{vid.split("_")[0]}/{vid}.MP4'
 try:f=HTTPFile(url)
 except urllib.error.HTTPError as e:
  if e.code!=404:raise
  url=url.replace('/videos/train/','/videos/test/');f=HTTPFile(url)
 images=[];rows=[]
 with av.open(f) as c:
  stream=c.streams.video[0];fps=float(stream.average_rate);c.seek(int(start_seconds/stream.time_base),stream=stream)
  for frame in c.decode(stream):
   if frame.time<start_seconds:continue
   images.append(frame.to_image());rows.append({'source_rgb_member':vid+f'#pts={frame.pts}','source_time_seconds':frame.time})
   if len(images)==150:break
 assert len(images)==150
 save_input(ROOT/'inputs'/('epic_'+name),images,rows,'EPIC-KITCHENS',url,fps,f'Native fps from video stream; consecutive decoded frames starting at {start_seconds}s',{'source_video_bytes':f.size,'downloaded_video_bytes':f.downloaded,'source_view':'head-mounted egocentric','start_seconds':start_seconds})
if __name__=='__main__':
 plan=json.loads((ROOT/'selection_plan.json').read_text())
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  fs={pool.submit(fetch,v):v for v in plan['epic_kitchens']}
  for f in concurrent.futures.as_completed(fs):
   try:f.result()
   except Exception as e:print('FAILED',fs[f],repr(e),flush=True)
