"""Freeze a representative contact candidate in the object frame, not robot TCP."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh


def main():
    out=Path('artifacts/hot3d/MVP-001/contact')
    records=json.loads((out/'contacts.json').read_text())
    stable=[r for r in records if r['stable_candidate']]
    if not stable:raise RuntimeError('No persistent contact pair; do not manufacture a grasp.')
    centers=np.array([r['candidate']['center_object_m'] for r in stable])
    selected=stable[np.argmin(np.linalg.norm(centers-np.median(centers,axis=0),axis=1))]
    c=selected['candidate'];R=np.array(c['rotation_object_from_candidate']);center=np.array(c['center_object_m'])
    points=np.array(c['points_object_m']);mesh=trimesh.load('tools/hot3d_data/obj_000030.glb',force='scene').to_geometry()
    np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-7)
    assert np.linalg.det(R)>.999999 and c['pregrasp_opening_m']<=.085
    assert trimesh.proximity.ProximityQuery(mesh).on_surface(points)[1].max()<1e-7
    result={'source_frame':selected['frame'],'frame':'object_30','candidate':c,
        'method':'select existing pair nearest median persistent center; freeze object-relative pose',
        'persistent_center_max_deviation_m':float(np.linalg.norm(centers-centers.mean(axis=0),axis=1).max()),
        'usage':'geometric prior only; robot TCP calibration, surface penetration, IK and collision checks pending',
        'robot_executable':False}
    (out/'frozen_grasp.json').write_text(json.dumps(result,indent=2))
    fig=plt.figure(figsize=(10,7));ax=fig.add_subplot(projection='3d')
    ax.plot_trisurf(*(mesh.vertices*1000).T,triangles=mesh.faces,color='lightsteelblue',alpha=.28)
    ax.scatter(*(points*1000).T,color=['red','purple'],s=70)
    ax.plot(*(points*1000).T,color='green',lw=3,label='Contact-pair closing axis')
    # Abstract fingers: centerlines only, NOT Robotiq collision or visual geometry.
    for p in points:
        line=np.array([p-R[:,2]*.065,p])
        ax.plot(*(line*1000).T,color='orange',lw=5)
    back=points-R[:,2]*.065;ax.plot(*(back*1000).T,color='orange',lw=5,label='Schematic gripper centerlines')
    for i,(color,label) in enumerate(zip(['r','g','b'],['x: close','y','z: approach'])):
        ax.quiver(*(center*1000),*(R[:,i]*35),color=color)
        ax.text(*(center*1000+R[:,i]*40),label,color=color)
    ax.set(xlabel='Object x (mm)',ylabel='Object y (mm)',zlabel='Object z (mm)')
    ax.set_box_aspect((1,1,1));ax.legend(loc='upper left')
    fig.suptitle(f'Frame {selected["frame"]}: span {c["contact_span_m"]*1000:.1f} mm; pre-open {c["pregrasp_opening_m"]*1000:.1f} mm\nGeometry proposal only: actual Robotiq alignment and collisions pending')
    fig.tight_layout();fig.savefig(out/'grasp_candidate.png',dpi=140);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
