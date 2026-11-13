"""Read only meta.yaml files from HO-Cap subject zips via HTTP range requests (no RGB downloaded)."""
import io, sys, zipfile, requests, yaml, json, pathlib
class RangeFile(io.RawIOBase):
    def __init__(s, url):
        s.s=requests.Session(); r=s.s.get(url, headers={'Range':'bytes=0-0'}, stream=True, allow_redirects=True)
        s.url=r.url; s.size=int(r.headers['Content-Range'].split('/')[1]); s.pos=0; r.close()
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0):
        s.pos = o if w==0 else (s.pos+o if w==1 else s.size+o); return s.pos
    def read(s,n=-1):
        if n<0: n=s.size-s.pos
        if n==0 or s.pos>=s.size: return b''
        e=min(s.size,s.pos+n)-1
        b=s.s.get(s.url, headers={'Range':f'bytes={s.pos}-{e}'}).content; s.pos+=len(b); return b
    def readinto(s,b):
        d=s.read(len(b)); b[:len(d)]=d; return len(d)
cfg=yaml.safe_load(open(sys.argv[1])); out={}
for k in sorted(c for c in cfg if c.startswith('subject_')):
    f=RangeFile(cfg[k]); z=zipfile.ZipFile(io.BufferedReader(f, buffer_size=1<<16))
    for n in z.namelist():
        if n.endswith('meta.yaml'):
            out[n]=yaml.safe_load(z.read(n))
    print(k, f.size/1e9, 'GB', sum(1 for n in out if k in n), flush=True)
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=str))
