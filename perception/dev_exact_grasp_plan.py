"""Check all open-gripper collision pieces against generated meshes before physics."""
import argparse,copy,json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path('tools/robot_collision_deps').resolve()))
import fcl,numpy as np,trimesh
from perception.dev_identity_pipeline import sha,dump
from perception.dev_success_round import ROOT as SHORT

def robot_parts(path):
    z=np.load(path);return [trimesh.convex.convex_hull(z[k]) for k in z.files if k.startswith('collision_')]

def clear(manager,parts,offset,grasp):
    c=np.array(grasp['closing']);down=np.array([0,0,-1.]);R=np.column_stack([np.cross(c,down),c,down]);T=np.eye(4);T[:3,:3]=R
    for dz in np.linspace(.16,0,17):
        T[:3,3]=np.array(grasp['center'])-R@offset+[0,0,dz]
        for i,part in enumerate(parts):
            if manager.in_collision_single(part,transform=T):return False,dict(robot_piece=i,approach_height_m=float(dz))
    return True,None

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
    robot=SHORT/'physics_robot_repaired_v1/D01/robot_open_geometry.npz';target=robot.parent/'target.json';parts=robot_parts(robot);offset=np.array(json.loads(target.read_text())['pad_center_offset_hand'])
    dump(a.output/'protocol.json',dict(source_plan=str(a.plan),implementation_sha256=sha(__file__),known_robot_geometry=str(robot),known_robot_geometry_sha256=sha(robot),allowed_robot_only_field='pad_center_offset_hand',robot_offset=offset.tolist(),object_simulator_state_read=False,all_object_inputs_model_generated=True,approach_sample_count=17,geometry='11 convex robot collision pieces; original generated object triangles',limitation='sampled path test, not continuous proof; PhysX object decomposition may differ from original triangles',selection='first collision-clear candidate in prior hand-conditioned geometry ranking; no physics outcome selection'))
    rows=[]
    for original in json.loads((a.plan/'summary.json').read_text())['results']:
        row=copy.deepcopy(original);clip=row['clip'];out=a.output/clip;out.mkdir()
        if not row['ready']:rows.append(row);dump(out/'report.json',row);continue
        case=json.loads((a.plan/clip/'case.json').read_text());mesh=trimesh.load(case['geometry']['path'],process=False);h=case['simulation']['assumed_object_height_m'];mesh.vertices*=h;manager=trimesh.collision.CollisionManager();manager.add_object('predicted_object',mesh);checks=[];selected=None
        for i,g in enumerate(row['grasp_candidates']):
            ok,hit=clear(manager,parts,offset,g);checks.append(dict(candidate=i,clear=ok,first_collision=hit))
            if ok:selected=i;break
        dump(out/'collision_checks.json',dict(candidates=checks,selected=selected,physics_outcomes_used=False))
        if selected is None:row.update(ready=False,error='no_open_robot_collision_clear_candidate');rows.append(row);dump(out/'report.json',row);continue
        g=row['grasp_candidates'][selected];c=np.array(g['closing']);down=np.array([0,0,-1.]);case['grasp'].update(center_object_height_units=(np.array(g['center'])/h).tolist(),contacts_object_height_units=(np.array(g['contacts'])/h).tolist(),rotation_object_from_hand=np.column_stack([np.cross(c,down),c,down]).tolist(),body_width_at_grasp_m=g['width_m'])
        case['adaptation']['collision_screen']='17 approach samples, all11 known robot convex collision pieces against generated mesh triangles';case['sources'] += [dict(path=str(a.plan/clip/'case.json'),sha256=sha(a.plan/clip/'case.json')),dict(path=str(out/'collision_checks.json'),sha256=sha(out/'collision_checks.json'))];dump(out/'case.json',case)
        z=dict(np.load(a.plan/clip/'mapping.npz'));z.update(robot_contacts_m=np.array(g['contacts']),robot_center_m=np.array(g['center']));np.savez_compressed(out/'mapping.npz',**z);row.update(chosen_grasp=selected,case_sha256=sha(out/'case.json'));dump(out/'report.json',row);rows.append(row);print('ROBOT_CLEAR',clip,selected,len(checks),flush=True)
    dump(a.output/'summary.json',dict(results=rows,ready=sum(r['ready'] for r in rows),strict_goal_successes=0))

if __name__=='__main__':main()
