"""Index every local HOT3D clip tar: sequence id + per-object motion (dev-data GT, design-time only: clip/object selection
for training nominals; no GT enters RGB inference). usage: python scripts/index_local_clips_motion.py TAR_DIR OUT_JSON"""
import json, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def one(path):
    pos, seq = {}, None
    with tarfile.open(path) as tar:
        for m in tar:
            if m.name.endswith('.objects.json'):
                i = int(m.name.split('.')[0]); o = json.load(tar.extractfile(m))
                for k, v in o.items():
                    v = v[0] if isinstance(v, list) else v
                    pos.setdefault(k, {})[i] = v['T_world_from_object']['translation_xyz']
            elif seq is None and m.name.endswith('.info.json'):
                seq = json.load(tar.extractfile(m)).get('sequence_id')
    objs = {}
    for k, d in pos.items():
        p = np.array([d[i] for i in sorted(d)])
        objs[k] = dict(frames_visible=len(p), path_len_m=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.,
                       max_disp_from_start_m=float(np.linalg.norm(p - p[0], axis=1).max()))
    return Path(path).stem, dict(sequence_id=seq, objects=objs)


if __name__ == '__main__':
    tars = sorted(Path(sys.argv[1]).glob('clip-*.tar'))
    with ProcessPoolExecutor(8) as ex:
        res = dict(ex.map(one, tars))
    json.dump(res, open(sys.argv[2], 'w'), indent=0); print(len(res), 'clips')
