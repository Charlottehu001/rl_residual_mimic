"""Download HOT3D train_aria clip tars (dev/training data) listed in a JSON id list, 4 parallel, resumable.
usage: python scripts/download_hot3d_clips.py IDS_JSON"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = 'https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/'
DEST = Path('tools/hot3d_data')


def get(cid):
    path = DEST / f'clip-{cid:06d}.tar'
    if path.exists():
        return cid, 'exists'
    tmp = path.with_suffix('.part')
    r = subprocess.run(['curl', '-fsSL', '--retry', '3', '--max-time', '600', '-o', str(tmp), ROOT + path.name])
    if r.returncode:
        tmp.unlink(missing_ok=True); return cid, f'FAIL {r.returncode}'
    tmp.rename(path); return cid, 'ok'


if __name__ == '__main__':
    ids = json.load(open(sys.argv[1]))
    with ThreadPoolExecutor(4) as ex:
        for i, (cid, s) in enumerate(ex.map(get, ids)):
            print(i + 1, len(ids), cid, s, flush=True)
    print('DL_DONE')
