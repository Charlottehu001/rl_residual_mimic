"""Read-only diagnostic of saved pad reference points, not collider contacts."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path('artifacts/rgb_only/contact_cylinder_v1')
RUN = BASE / 'isaac_withdraw_v1'

def rotation(q):
    q = np.asarray(q)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()

def measure(row, radius):
    pose = np.asarray(row['object_pose_world'])
    points = (np.asarray(row['pad_points_world']) - pose[:3]) @ rotation(pose[3:])
    projected = abs((np.asarray(row['pad_points_world'])[1] - np.asarray(row['pad_points_world'])[0]) @ rotation(row['hand_pose_world'][3:])[:, 1])
    assert np.isclose(projected, row['measured_pad_gap_m'], atol=1e-7)
    return dict(points_object_mm=(points * 1000).tolist(),
                projected_gap_mm=projected * 1000,
                point_distance_mm=float(np.linalg.norm(points[1] - points[0]) * 1000),
                radial_offset_from_cylinder_mm=((np.linalg.norm(points[:, :2], axis=1) - radius) * 1000).tolist())

def main():
    case = json.loads((BASE / 'baseline_case_v1/case.json').read_text())
    # Same explicitly assumed 0.10 m height as this saved simulation, not RGB scale.
    height = case['simulation']['assumed_object_height_m']
    radius = case['geometry']['bottom_radius_per_height'] * height
    phases = ['close', 'hold', 'transport']
    out = RUN / 'pad_reference_audit'
    out.mkdir(exist_ok=True)
    results = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, phase in zip(axes, phases):
        rows = json.loads((RUN / f'{phase}_physics.json').read_text())
        values = [measure(row, radius) for row in rows]
        result = values[-1]
        results[phase] = dict(final=result, checked_steps=len(rows))
        points = np.asarray(result['points_object_mm'])
        ax.add_patch(plt.Circle((0, 0), radius * 1000, fill=False, color='tab:blue'))
        ax.plot(points[:, 0], points[:, 1], 'o-', color='tab:red', label='Saved pad reference points')
        ax.scatter([0], [0], marker='+', color='black')
        for i, point in enumerate(points):
            ax.annotate(f'P{i}: z={point[2]:.1f} mm', point[:2], xytext=(3, 7), textcoords='offset points', fontsize=8)
        ax.set(xlim=(-42, 42), ylim=(-42, 42), xlabel='Object X (mm)', ylabel='Object Y (mm)', aspect='equal',
               title=f'{phase}: final saved step\nprojected {result["projected_gap_mm"]:.1f}; 3D {result["point_distance_mm"]:.1f} mm')
        ax.grid(alpha=.25)
    fig.suptitle('Saved simulation coordinates: top view of assumed cylinder (diameter 57.9 mm)')
    fig.text(.5, .02, 'Reference points are NOT measured collision contacts. This plot cannot establish penetration depth.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .14, 1, .93))
    fig.savefig(out / 'reference_points.png', dpi=140)
    report = dict(results=results, assumed_height_m=height, radius_m=radius,
                  limitation='Reference geometry only; no collider surface or contact-force data. Negative radial offset is not a penetration measurement.')
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
