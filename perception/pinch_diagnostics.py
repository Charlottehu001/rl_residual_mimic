"""Read only frozen RGB and RGB-derived predictions; export diagnostic pinch traces.

These are NOT contact labels, grasp phases, metric distances or robot commands.
Missing/ambiguous/out-of-image predictions stay missing, including in differences.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from perception.expanded_summary import names, longest
from perception.hand_benchmark import load_inputs

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'artifacts/rgb_only/hand_bench'
OUT = BENCH / 'pinch_diagnostic_v1'
METHODS = ('wilor', 'hawor', 'mint')
TIP_IDS = (744, 320)  # Installed smplx MANO thumb/index surface vertices.


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adjacent_delta(curve):
    curve = np.asarray(curve, dtype=float)
    delta = np.full_like(curve, np.nan)
    delta[1:] = curve[1:] - curve[:-1]
    return delta


def side_record(vertices, side, K, width, height, requested_side):
    """Basic computation/projection checks, not a calibrated correctness score."""
    ids = np.flatnonzero(side == requested_side)
    row = {'candidate_count': len(ids), 'reason': 'missing', 'relative_gap': None,
           'raw_relative_gap': None, 'tip_xyz': None, 'tip_uv': None,
           'radius': None, 'trace_valid': False}
    if len(ids) != 1:
        row['reason'] = 'ambiguous_side' if len(ids) > 1 else 'missing'
        return row
    v = np.asarray(vertices[ids[0]], dtype=float)
    if v.shape != (778, 3) or not np.isfinite(v).all():
        row['reason'] = 'invalid_geometry'
        return row
    radius = float(np.sqrt(np.mean(np.sum((v - v.mean(0)) ** 2, axis=1))))
    if radius <= 1e-12:
        row['reason'] = 'degenerate_geometry'
        return row
    tips = v[list(TIP_IDS)]
    row.update(radius=radius, tip_xyz=tips.tolist(),
               raw_relative_gap=float(np.linalg.norm(tips[0] - tips[1]) / radius))
    projected = tips @ np.asarray(K).T
    if not np.isfinite(projected).all() or (projected[:, 2] <= 0).any():
        row['reason'] = 'behind_camera'
        return row
    uv = projected[:, :2] / projected[:, 2:]
    row['tip_uv'] = uv.tolist()
    if not ((uv[:, 0] >= 0) & (uv[:, 0] < width) &
            (uv[:, 1] >= 0) & (uv[:, 1] < height)).all():
        row['reason'] = 'tips_outside_image'
        return row
    row.update(reason='computable', trace_valid=True,
               relative_gap=row['raw_relative_gap'])
    return row


def prediction_folder(example, method):
    if example not in names() or method not in METHODS:
        raise ValueError('Only the frozen RGB example/method allowlist is accepted')
    if method == 'mint':
        return BENCH / 'mint_v1' / (example + '_w32')
    reviewed = BENCH / 'temporal_v1/meshes' / example / method
    if (reviewed / 'report.json').exists():
        report = json.loads((reviewed / 'report.json').read_text())
        if 'summary' in report:
            return reviewed
    return BENCH / 'expanded_v1/meshes' / example / method


def load_prediction(folder, index, width, height, expected_hands):
    p = folder / f'{index:06d}_predicted_mesh.npz'
    if not p.exists():
        if expected_hands:
            raise ValueError(f'Missing expected prediction: {p}')
        return np.empty((0, 778, 3)), np.empty(0, int), np.eye(3), None, None
    with np.load(p, allow_pickle=False) as z:
        vertices = z['vertices'].astype(float) + z['camera_translation'][:, None, :]
        side = z['right'].copy()
        if len(vertices) != expected_hands or not np.isin(side, [0, 1]).all():
            raise ValueError(f'Prediction/report inconsistency: {p}')
        if 'K' in z:
            K = z['K'].copy()
        else:
            f = float(z['focal_length'])
            K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
        faces = z['faces'].copy()
    return vertices, side, K, faces, digest(p)


def extract(example):
    from PIL import Image
    from smplx.vertex_ids import vertex_ids
    assert TIP_IDS == (vertex_ids['mano']['thumb'], vertex_ids['mano']['index'])
    if example not in names():
        raise ValueError('Example is outside frozen RGB allowlist')
    src = BENCH / 'expanded_v1/inputs' / example
    manifest = load_inputs(src)
    assert len(manifest['frames']) == 150
    for row in manifest['frames']:
        if digest(src / row['image']) != row['input_sha256']:
            raise ValueError('Frozen RGB image changed')
    with Image.open(src / manifest['frames'][0]['image']) as im:
        width, height = im.size
    records, geometry, provenance, summary = {}, {}, {}, []
    for method in METHODS:
        folder = prediction_folder(example, method)
        report_path = folder / 'report.json'
        report = json.loads(report_path.read_text())
        assert report['gt_inputs_used'] is False and report['network_finetuned'] is False
        manifest_hash = report.get('input_manifest_sha256', report.get('manifest_sha256'))
        assert manifest_hash == digest(src / 'rgb_manifest.json')
        assert len(report['frames']) == 150
        local, meshes, hashes = [], [], []
        for i, old in enumerate(report['frames']):
            v, side, K, faces, sha = load_prediction(folder, i, width, height, old['hand_count'])
            local.append([side_record(v, side, K, width, height, s) for s in [0, 1]])
            meshes.append((v, side, K, faces))
            hashes.append(sha)
        curve = np.array([[np.nan if r['relative_gap'] is None else r['relative_gap']
                           for r in frame] for frame in local])
        delta = adjacent_delta(curve)
        for i, frame in enumerate(local):
            for s, r in enumerate(frame):
                r['delta_from_previous_frame'] = float(delta[i, s]) if np.isfinite(delta[i, s]) else None
        for s in [0, 1]:
            counts = Counter(f[s]['reason'] for f in local)
            valid = np.isfinite(curve[:, s])
            differences = np.abs(delta[np.isfinite(delta[:, s]), s])
            summary.append({'example': example, 'method': method, 'side': ['left', 'right'][s],
                            'frames': 150, 'computable_frames': int(valid.sum()),
                            'longest_unavailable_frames': longest(~valid),
                            'valid_adjacent_pairs': len(differences),
                            'absolute_step_p95': float(np.percentile(differences, 95)) if len(differences) else None,
                            'reason_counts': dict(counts)})
        records[method], geometry[method] = local, meshes
        provenance[method] = {'folder': str(folder.relative_to(ROOT)),
                              'report_sha256': digest(report_path), 'prediction_sha256': hashes,
                              'labels_reviewed': 'temporal_v1' in str(folder),
                              'source_report': report}
    result = {'example': example, 'frames': 150, 'image_size': [width, height],
              'playback_fps': manifest['playback_fps'], 'input_manifest_sha256': digest(src / 'rgb_manifest.json'),
              'gt_evaluation': False, 'network_training': False, 'new_geometry_optimization': False,
              'human_clicks_or_labels_used': False, 'robot_commands_generated': False,
              'tip_vertex_ids_thumb_index': list(TIP_IDS),
              'definition': '3D thumb-index distance / per-frame RMS centered mesh radius. Unitless; denominator changes with pose. Not metric accuracy or contact.',
              'validity': 'Exactly one prediction for a side, finite nondegenerate mesh, both projected tips in front of camera and inside image. Computable does NOT mean correct or visibly unoccluded.',
              'camera': 'Inherited predicted/assumed intrinsics from RGB-only source reports. No dataset camera inputs.',
              'temporal': 'No filling, smoothing, cross-gap differences or phase thresholds. Reviewed labels and video networks may use future frames; offline only.',
              'provenance': provenance, 'summary': summary, 'records': records}
    destination = OUT / example
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'trace.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result, geometry
