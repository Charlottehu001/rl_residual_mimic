"""Map the predicted RGB object path into a bounded virtual tabletop trajectory.

No simulator object pose, GT or fixed displacement direction. This is not calibrated
world-space 6D reproduction: depth drift and visible-surface-centroid bias remain.
"""
import argparse,copy,json,shutil
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from perception.dev_identity_pipeline import sha,dump

def bounded_curve(points,max_radius=.18):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<7 or not np.isfinite(points).all():raise ValueError('Invalid predicted path')
    raw=points-points[0];raw[:,2]=0
    smooth=savgol_filter(raw,7,2,axis=0)
    progress=np.linspace(0,1,len(raw));smooth-=smooth[0]
    smooth+=(raw[-1]-smooth[-1])*progress[:,None]
    sample=np.linspace(0,1,11);path=np.column_stack([np.interp(sample,progress,smooth[:,k]) for k in range(3)])
    factor=min(1.,max_radius/max(np.linalg.norm(path,axis=1).max(),1e-9));path*=factor
    if np.linalg.norm(path[-1])<.01:raise ValueError('No resolved endpoint transfer')
    return path,sample,factor

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
    dump(a.output/'protocol.json',dict(implementation_sha256=sha(__file__),source_plan=str(a.plan),smoothing='fixed Savitzky-Golay window7 polynomial2, preserve endpoints; 11 uniform waypoints',workspace_max_radius_m=.18,gt_used=False,simulator_state_used=False,scope='predicted visible-surface motion mapped into virtual table plane, not true world6D'))
    summary=json.loads((a.plan/'summary.json').read_text());rows=[]
    for original in summary['results']:
        row=copy.deepcopy(original);clip=row['clip'];dest=a.output/clip;dest.mkdir();path=a.plan/clip/'case.json'
        if not row['ready'] or not path.exists():dump(dest/'report.json',row);rows.append(row);continue
        case=json.loads(path.read_text());mp=next(Path(s['path']) for s in case['sources'] if '/motion/' in s['path']);motion=json.loads(mp.read_text());anchor=next(r for r in motion['frames'] if r['frame']==case['human_reference_frame']);observed=[r for r in motion['frames'] if r['segment']==anchor['segment'] and r['objects'] and r['objects'][0]['valid']]
        z=np.load(a.plan/clip/'mapping.npz');points=np.array([r['objects'][0]['visible_surface_center_reference'] for r in observed]);cam=(points-points[0])@np.linalg.inv(np.array(anchor['camera_to_segment_reference'])[:3,:3]).T;stable=cam@z['fitted_camera_rotation']@z['stable_transform'][:3,:3].T
        try:curve,progress,factor=bounded_curve(stable)
        except ValueError as exc:row.update(ready=False,error=repr(exc));dump(dest/'report.json',row);rows.append(row);continue
        curve_path=dest/'rgb_transport_curve.json';dump(curve_path,dict(source_frames=[r['frame'] for r in observed],raw_predicted_stable_displacement_m=stable.tolist(),waypoints_relative_world_m=curve.tolist(),waypoint_progress=progress.tolist(),workspace_scale=factor,source_motion_sha256=sha(mp),gt_used=False))
        case['motion'].update(place_displacement_world_m=curve[-1].tolist(),transport_waypoints_relative_world_m=curve.tolist(),transport_waypoint_progress=progress.tolist(),workspace_scale=factor,method='RGB surface path, fixed smoothing and virtual-table projection; no object-pose feedback')
        case['sources'].append(dict(path=str(curve_path),sha256=sha(curve_path)));case['sources'].append(dict(path=str(path),sha256=sha(path)));dump(dest/'case.json',case);shutil.copyfile(a.plan/clip/'mapping.npz',dest/'mapping.npz');row['case_sha256']=sha(dest/'case.json');dump(dest/'report.json',row);rows.append(row)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(6,5));ax.plot(stable[:,0],stable[:,1],'.-',label='Raw predicted surface path');ax.plot(curve[:,0],curve[:,1],'o-',label='Workspace-mapped robot path');ax.scatter([0],[0],c='green',s=80,label='Start');ax.axis('equal');ax.set(xlabel='Virtual table X (m)',ylabel='Virtual table Y (m)',title=f'{clip}: RGB-derived transfer, not calibrated 6D');ax.legend();fig.tight_layout();fig.savefig(dest/'trajectory.png');plt.close(fig)
        print('CURVE',clip,curve[-1].tolist(),factor,flush=True)
    dump(a.output/'summary.json',dict(results=rows,ready=sum(r['ready'] for r in rows),strict_goal_successes=0))

if __name__=='__main__':main()
