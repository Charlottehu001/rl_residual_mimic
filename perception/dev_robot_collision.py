"""Read-only open-gripper collision check against predicted mesh, no sim object state."""
import sys,json,importlib
from pathlib import Path
sys.path.insert(0,str(Path('tools/robot_collision_deps').resolve()))
import fcl,numpy as np,trimesh
import trimesh.collision
importlib.reload(trimesh.collision)
from perception.dev_identity_pipeline import sha,dump
from perception.dev_success_round import ROOT

def check(case_path,robot_npz):
    case=json.loads(Path(case_path).read_text());mesh=trimesh.load(case['geometry']['path'],process=False);mesh.vertices*=case['simulation']['assumed_object_height_m'];z=np.load(robot_npz)
    manager=trimesh.collision.CollisionManager();manager.add_object('predicted_object',mesh)
    R=np.array(case['grasp']['rotation_object_from_hand']);center=np.array(case['grasp']['center_object_height_units'])*case['simulation']['assumed_object_height_m']
    target=json.loads((Path(robot_npz).parent/'target.json').read_text());offset=np.array(target['pad_center_offset_hand']);rows=[]
    for key in z.files:
        if not key.startswith('collision_'):continue
        part=trimesh.convex.convex_hull(z[key]);T=np.eye(4);T[:3,:3]=R
        hits=[]
        for height in np.linspace(.16,0,17):
            T[:3,3]=center-R@offset+[0,0,height]
            if manager.in_collision_single(part,transform=T):hits.append(float(height))
        rows.append(dict(part=key,colliding_approach_heights_m=hits))
    return dict(case_sha256=sha(case_path),robot_geometry_sha256=sha(robot_npz),implementation_sha256=sha(__file__),parts=rows,clear=not any(r['colliding_approach_heights_m'] for r in rows),known_robot_geometry_only=True,object_simulator_state_used=False,mesh_collision_is_not_PhysX_decomposition=True)

if __name__=='__main__':
    for clip in ['D01','D03']:
        out=ROOT/'curve_plan_v1'/clip/'robot_collision_audit.json'
        r=check(ROOT/'curve_plan_v1'/clip/'case.json',ROOT/'physics_curve_gentle_v1'/clip/'robot_open_geometry.npz');dump(out,r);print(clip,r,flush=True)
