"""Acquire only the already-selected mouse case's raw recording. No GT downloads."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

SEQUENCE = 'P0001_10a27bf7'
ROOT = Path('artifacts/rgb_only/hot3d_long_v1') / SEQUENCE / 'raw_v1'


def digest(path):
    h = hashlib.sha1()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''): h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--links',type=Path,required=True);a=p.parse_args()
    item=json.loads(a.links.read_text())['sequences'][SEQUENCE]['main_vrs']
    size=int(item['file_size_bytes'])
    if not 0<size<3*1024**3:raise ValueError('Raw recording exceeds bounded budget')
    ROOT.mkdir(parents=True,exist_ok=True)
    target=ROOT/'recording.vrs';part=ROOT/'recording.vrs.partial'
    if not target.exists():
        for attempt in range(2):
            try:
                count=0;last=time.monotonic()
                with urllib.request.urlopen(item['download_url'],timeout=30) as r,part.open('wb') as w:
                    while block:=r.read(8*1024**2):
                        count+=len(block)
                        if count>size:raise ValueError('Response exceeds manifest size')
                        w.write(block)
                        if time.monotonic()-last>10:
                            print(json.dumps({'downloaded_MiB':round(count/1024**2,1),'total_MiB':round(size/1024**2,1)}),flush=True);last=time.monotonic()
                if count!=size or digest(part)!=item['sha1sum']:raise ValueError('Integrity check failed')
                part.rename(target);break
            except Exception as e:
                print('DOWNLOAD_ATTEMPT_FAILED',attempt+1,type(e).__name__,flush=True)
                if attempt==1:raise SystemExit('No verified raw file; signed URL suppressed') from None
    if target.stat().st_size!=size or digest(target)!=item['sha1sum']:raise ValueError('Existing recording checksum mismatch')
    report={'sequence':SEQUENCE,'selected_preview_window_s':[45,51],'data_group':'main_vrs',
            'file_bytes':size,'official_sha1_verified':item['sha1sum'],
            'annotation_groups_downloaded':False,'assets_downloaded':False,
            'note':'VRS contains multiple sensor streams/configuration; downstream must decode RGB only. No poses/calibration used for inference.'}
    (ROOT/'download_audit.json').write_text(json.dumps(report,indent=2))
    print('RAW_RECORDING_VERIFIED',size,flush=True)


if __name__=='__main__':main()
