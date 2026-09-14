"""Inspect a dataset mesh and its annotated trajectory; no physics claims."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mesh', type=Path)
    p.add_argument('geometry', type=Path)
    p.add_argument('--object-id', default='29')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    m = trimesh.load(a.mesh, force='scene').to_geometry()
    rows = json.loads(a.geometry.read_text())
    t = np.array([r['time_s'] for r in rows])
    xyz = np.array([r['objects'][a.object_id][0]['pose']['translation_xyz'] for r in rows])
    fig = plt.figure(figsize=(12,5))
    ax = fig.add_subplot(121,projection='3d')
    ax.plot_trisurf(*m.vertices.T,triangles=m.faces,color='steelblue',alpha=.7)
    ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='z (m)',title='Object 29: whiteboard eraser (GT mesh)')
    ax.set_box_aspect(m.extents.copy())
    ax2 = fig.add_subplot(122)
    ax2.plot(t,xyz-xyz[0],label=['world x','world y','world z'])
    ax2.set(xlabel='Time (s)',ylabel='Displacement from first frame (m)',title='Annotated object motion: clip-001853')
    ax2.legend(); ax2.grid(alpha=.3)
    fig.suptitle('Geometry inspection only: grasp feasibility not yet validated')
    fig.tight_layout(); a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=140); plt.close(fig)
    print(json.dumps({'extents_m':m.extents.tolist(),'watertight':bool(m.is_watertight),'frames':len(rows)}))


if __name__=='__main__':
    main()
