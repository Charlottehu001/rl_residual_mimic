"""Module D (hand-object registration) baseline evaluation on the HOT3D development pool -- GT used ONLY for scoring.

Plan: docs/knowledge/D_hand_object_registration.md sec.2.4/4.3; docs/module_optimization_plan.md (module D).
Reads the existing frozen-chain outputs artifacts/m3_rgb/<case>__fh (HaWoR hands, ForeHOI mesh + tracker v2d, camera frame)
and, behind --gt, the HOT3D GT (object CAD + pose, UmeTrack hand landmarks, camera). Nothing is fed back into any chain.

Frames scored ('GT holding frames'): inside the GT move window [move_start, move_end] of the case's GT nominal, both GT
fingertips (UmeTrack landmarks 0 thumb / 1 index) within 15 mm of the GT object surface (rl/m1/gt_nominal.TIP_NEAR).
All quantities in the undistorted upright pinhole camera of the RGB chain (rl/m3/rgb_nominal.gt_cam_from_obj).

Metrics per object (median over scored frames):
  MD1  pred tips -> pred object surface, max over the two tips   (does the closing line land on the RGB object?)
  MD1h GT tips   -> pred object surface                           (object-side error only)
  MD1o pred tips -> GT object surface                             (hand-side error only)
  MD2  depth error of the hand-object offset along the camera z: (z_tip - z_obj)_pred - (z_tip - z_obj)_GT
  MD3  e_hand = z_tip_pred - z_tip_GT ; e_obj = z_obj_pred - z_obj_GT (bbox centres) ; size ratio s = geo-mean(sorted OBB
       extents pred / GT)
  MD5  hand side pred vs GT; image-plane offsets (px) of tip midpoint and object centre, pred vs GT
  MD7  plannable: an RGB nominal v1.4 exists (artifacts/m3_rgb/nominal_rgb_v14/<case>/meta.json), human-rule grasp only

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python scripts/eval_registration_d.py --gt \
          [--out artifacts/module_d/baseline] [--cases mouse,can_soup]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

import rl.m1.gt_nominal as G
import rl.m3.rgb_nominal as R

ROOT = Path('artifacts/m3_rgb')
GT_NOM = Path('artifacts/m1_b0/nominal_gt_v14')
DEV = {'can_soup', 'carton_milk', 'bottle_bbq'}


def obb_ext(V):
    return np.sort(trimesh.Trimesh(V, process=False).bounding_box_oriented.primitive.extents)


def proj(K, p):
    return K[:2, :2] @ (p[:2] / p[2]) + K[:2, 2]


def evaluate(base, tag='__fh'):
    case = base + tag
    d = ROOT / case
    gm = json.load(open(GT_NOM / base / 'meta.json'))
    oid = int(gm['clip_key'].split(':')[0])
    run, a0, b0, gt_side = gm['run'], gm['move_start'], gm['move_end'], gm['active_hand']
    out = dict(case=case, oid=oid, dev=base in DEV, gt_side=gt_side, plannable=(ROOT / 'nominal_rgb_v14' / case / 'meta.json').exists())
    if not (d / 'track_v2d/track.json').exists() or not (d / 'hands/hands.npz').exists():
        out['error'] = 'no RGB chain output'
        return out
    tr = json.load(open(d / 'track_v2d/track.json'))
    npz = np.load(d / 'track_v2d/object_mesh_metric.npz')
    pmesh = R.cluster_simplify(trimesh.Trimesh(npz['vertices'], npz['faces'], process=False), R.CLUSTER_M)
    hands = np.load(d / 'hands/hands.npz')
    H = {int(f): v for f, v in zip(hands['frames'], hands['landmarks_thumb_index_wrist'])}
    off = json.load(open(d / 'local/offset.json'))['run_offset'] if (d / 'local/offset.json').exists() else 0
    out['pred_side'] = str(hands['side']).lower()
    K = np.array(tr['intrinsics']) if 'intrinsics' in tr else None
    cad = trimesh.load(G.MODELS / f'obj_{oid:06d}.glb', force='mesh')
    out['size_ratio'] = float(np.exp(np.mean(np.log(obb_ext(pmesh.vertices) / obb_ext(cad.vertices)))))
    out['pred_ext_mm'] = (obb_ext(pmesh.vertices) * 1000).round(1).tolist()
    out['gt_ext_mm'] = (obb_ext(cad.vertices) * 1000).round(1).tolist()
    gframes = G.load_run(run, oid, gt_side)
    qp, qg = trimesh.proximity.ProximityQuery(pmesh), trimesh.proximity.ProximityQuery(cad)
    cad_c = 0.5 * (cad.vertices.min(0) + cad.vertices.max(0))
    p_c = 0.5 * (pmesh.vertices.min(0) + pmesh.vertices.max(0))
    rows, n_window = [], 0
    for p in tr['poses']:
        if 'R_cam_from_obj' not in p:
            continue
        f = p['frame'] + off
        if not (a0 <= f <= b0) or f not in H or f >= len(gframes) or 'landmarks' not in gframes[f]:
            continue
        n_window += 1
        g = gframes[f]
        T_cw = R.UPRIGHT_FROM_RAW @ np.linalg.inv(G.T_of(g['cam']['T_world_from_camera']))
        T_go = R.gt_cam_from_obj(run, f, oid)                                  # GT object in camera
        gt_tips = g['landmarks'][[G.THUMB, G.INDEX]] @ T_cw[:3, :3].T + T_cw[:3, 3]
        gt_tips_o = (gt_tips - T_go[:3, 3]) @ T_go[:3, :3]
        dg = np.abs(qg.signed_distance(gt_tips_o))
        if not (dg < G.TIP_NEAR).all():
            continue                                                          # not a GT holding frame
        Rp, tp = np.array(p['R_cam_from_obj']), np.array(p['t_cam_from_obj_m'])
        pr_tips = H[f][:2]                                                    # HaWoR thumb, index (camera)
        to_p = lambda x: (x - tp) @ Rp                                        # camera -> pred object frame
        to_g = lambda x: (x - T_go[:3, 3]) @ T_go[:3, :3]
        md1 = np.abs(qp.signed_distance(to_p(pr_tips))).max()
        md1h = np.abs(qp.signed_distance(to_p(gt_tips))).max()
        md1o = np.abs(qg.signed_distance(to_g(pr_tips))).max()
        zo_p = (Rp @ p_c + tp)[2]
        zo_g = (T_go[:3, :3] @ cad_c + T_go[:3, 3])[2]
        zt_p, zt_g = pr_tips[:, 2].mean(), gt_tips[:, 2].mean()
        row = dict(frame=f, md1=md1, md1h=md1h, md1o=md1o, md2=(zt_p - zo_p) - (zt_g - zo_g), e_hand=zt_p - zt_g, e_obj=zo_p - zo_g,
                   z_obj_gt=zo_g)
        if K is not None:
            row['px_tip'] = float(np.linalg.norm(proj(K, pr_tips.mean(0)) - proj(K, gt_tips.mean(0))))
            row['px_obj'] = float(np.linalg.norm(proj(K, Rp @ p_c + tp) - proj(K, T_go[:3, :3] @ cad_c + T_go[:3, 3])))
        rows.append(row)
    out['n_window_frames'], out['n_scored'] = n_window, len(rows)
    if rows:
        for k in rows[0]:
            if k != 'frame':
                out[k] = float(np.median([r[k] for r in rows]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', action='store_true', help='required: reads HOT3D GT for scoring only')
    ap.add_argument('--out', type=Path, default=Path('artifacts/module_d/baseline'))
    ap.add_argument('--cases', default=None)
    ap.add_argument('--tag', default='__fh', help="chain variant suffix, e.g. __cs1 (contact-scale v1)")
    a = ap.parse_args()
    if not a.gt:
        raise SystemExit('GT evaluation is off by default; pass --gt (scoring only, AGENTS.md GT isolation)')
    bases = a.cases.split(',') if a.cases else sorted(p.name for p in GT_NOM.iterdir() if (p / 'meta.json').exists())
    res = []
    for b in bases:
        try:
            r = evaluate(b, a.tag)
        except Exception as e:                                                # keep every failure visible
            r = dict(case=b + a.tag, error=f'{type(e).__name__}: {e}')
        res.append(r)
        fm = lambda k, s=1000: f"{r[k] * s:7.0f}" if k in r else '      -'
        print(f"{r['case']:24s} plan={str(r.get('plannable', '-')):5s} side {r.get('pred_side', '-')}/{r.get('gt_side', '-')} "
              f"n={r.get('n_scored', 0):3d} MD1 {fm('md1')} MD1h {fm('md1h')} MD1o {fm('md1o')} MD2 {fm('md2')} "
              f"e_hand {fm('e_hand')} e_obj {fm('e_obj')} s={r.get('size_ratio', float('nan')):.2f} "
              f"px tip/obj {r.get('px_tip', float('nan')):.0f}/{r.get('px_obj', float('nan')):.0f} {r.get('error', '')}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'registration_d.json').write_text(json.dumps(dict(results=res, note='GT for scoring only; dev-pool results (post-hoc)'), indent=1))


if __name__ == '__main__':
    main()
