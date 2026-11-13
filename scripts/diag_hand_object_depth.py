import json, sys, numpy as np
from pathlib import Path
R = Path('artifacts/m3_rgb')
for case in sys.argv[1:]:
    d = R / case
    try:
        tr = json.load(open(d/'track_v2d/track.json'))
        npz = np.load(d/'track_v2d/object_mesh_metric.npz')
        h = np.load(d/'hands/hands.npz')
    except Exception as e:
        print(case, 'missing', e); continue
    V = npz['vertices']; ext = sorted((V.max(0)-V.min(0))*1000, reverse=True)
    off = json.load(open(d/'local/offset.json'))['run_offset'] if (d/'local/offset.json').exists() else 0
    H = {int(f): lm for f, lm in zip(h['frames'], h['landmarks_thumb_index_wrist'])}
    base=case.split('__')[0]
    gm=json.load(open(f'artifacts/m1_b0/nominal_gt_v14/{base}/meta.json'))
    a0,b0=gm['move_start'],gm['move_end']
    rows = []
    for p in tr['poses']:
        if 'R_cam_from_obj' not in p: continue
        f = p['frame'] + off
        # hands frames index: may be in run coordinates; try both
        lm = H.get(f)
        if not (a0 <= f <= b0): continue
        if lm is None: continue
        Rm = np.array(p['R_cam_from_obj']); t = np.array(p['t_cam_from_obj_m'])
        Vc = V @ Rm.T + t
        tips = lm[:2]
        dist = np.min(np.linalg.norm(Vc[None, ::max(1,len(Vc)//5000)] - tips[:, None], axis=2), axis=1)
        zt = tips[:, 2].mean(); zo = np.median(Vc[:, 2]); zmin = Vc[:,2].min()
        # lateral (image-plane) distance: project tip midpoint and object centroid
        c = Vc.mean(0); m = tips.mean(0)
        lat = np.linalg.norm(m[:2]/m[2]*zo - c[:2])
        rows.append((dist.max(), zt, zo, zmin, lat))
    if not rows: print(case, 'no overlap frames'); continue
    a = np.array(rows)
    print(f"{case:22s} ext={[round(x) for x in ext]} n={len(a)} maxTipDist med={np.median(a[:,0])*1000:.0f}mm "
          f"zTip med={np.median(a[:,1]):.3f} zObjMed={np.median(a[:,2]):.3f} zObjFront={np.median(a[:,3]):.3f} "
          f"zTip-zFront={np.median(a[:,1]-a[:,3])*1000:.0f}mm lateral={np.median(a[:,4])*1000:.0f}mm "
          f"ratio zFront/zTip={np.median(a[:,3]/a[:,1]):.2f} bestFrameTipDist={a[:,0].min()*1000:.0f}mm p10={np.percentile(a[:,0],10)*1000:.0f}mm")
