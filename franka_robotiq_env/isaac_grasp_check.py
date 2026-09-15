"""Off-screen HOT3D grasp geometry diagnostic; reuses the WP1 scene and IK.

Run: python -m franka_robotiq_env.isaac_grasp_check --headless --enable_cameras
"""
from franka_robotiq_env import isaac_ros2_control as control
import json
from pathlib import Path
import numpy as np
import torch
import trimesh
import imageio.v2 as imageio
import cv2
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics, Gf

OUT=Path('artifacts/hot3d/MVP-001/isaac_check')


def rotation(q):
    return Rotation.from_quat([*q[1:],q[0]]).as_matrix()


def make_asset():
    mesh=trimesh.load('tools/hot3d_data/obj_000030.glb',force='scene').to_geometry()
    asset=OUT/'puzzle_toy.usda'
    stage=Usd.Stage.CreateNew(str(asset.resolve()))
    UsdGeom.SetStageMetersPerUnit(stage,1.0);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(stage,'/Object');stage.SetDefaultPrim(root.GetPrim())
    obj=UsdGeom.Mesh.Define(stage,'/Object/Mesh')
    obj.CreatePointsAttr(mesh.vertices.tolist());obj.CreateFaceVertexCountsAttr([3]*len(mesh.faces))
    obj.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist());obj.CreateSubdivisionSchemeAttr('none')
    obj.CreateDisplayColorAttr([(0.15,0.5,0.8)])
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
    # This diagnostic initially disables object contact: geometry must be aligned before physics.
    stage.GetRootLayer().Save()
    return mesh,asset


def inspect_geometry(c,stage):
    cache=UsdGeom.XformCache();result=[]
    hp=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy()
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or '/Robotiq_2F_85/' not in str(prim.GetPath()):continue
        ancestor=prim.GetParent()
        while ancestor and ancestor.GetName() not in c.robot.body_names:ancestor=ancestor.GetParent()
        if not ancestor:continue
        bp=c.robot.data.body_pose_w[0,c.robot.body_names.index(ancestor.GetName())].cpu().numpy()
        M=np.array(cache.ComputeRelativeTransform(prim,ancestor)[0])
        pts=np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        local=pts@M[:3,:3]+M[3,:3]
        world=local@rotation(bp[3:]).T+bp[:3]
        hand=(world-hp[:3])@rotation(hp[3:])
        result.append((str(prim.GetPath()),hand,world))
    return result


def measure_pads(geometry):
    pads=[]
    for name,h,w in geometry:
        if 'fingertipsstep' not in name:continue
        # Inner edge band of the rubber fingertip visual mesh, in panda_hand frame.
        toward=np.abs(h[:,1]);mask=toward<toward.min()+.001
        pads.append(h[mask].mean(axis=0))
    if len(pads)!=2:raise RuntimeError(f'Expected two fingertip meshes, found {len(pads)}')
    pads=np.array(sorted(pads,key=lambda p:p[1]))
    return {'gap_m':float(pads[1,1]-pads[0,1]),'center_hand_m':pads.mean(axis=0).tolist(),'pad_points_hand_m':pads.tolist()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    mesh,asset=make_asset()
    sim=control.sim_utils.SimulationContext(control.sim_utils.SimulationCfg(dt=.01,device=control.args_cli.device))
    cfg=control.FrankaRobotiqSceneCfg(num_envs=1,env_spacing=2)
    cfg.ground.init_state.pos=(0,0,-.12)
    cfg.cube=control.RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
        spawn=control.sim_utils.UsdFileCfg(usd_path=str(asset.resolve())),
        init_state=control.RigidObjectCfg.InitialStateCfg(pos=(.5,0,.03)))
    cfg.recording_camera=control._recording_camera_cfg()
    scene=control.InteractiveScene(cfg);sim.reset()
    c=control.FrankaRobotiqController(sim,scene,.165);c.reset()
    cam=scene['recording_camera']
    cam.set_world_poses_from_view(torch.tensor([[1.1,.8,.75]],device=sim.device),torch.tensor([[.4,0,.2]],device=sim.device))
    try:
        for _ in range(100):
            c.step();scene.write_data_to_sim();sim.step();scene.update(.01)
        stage=sim.stage
        handpose=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy()
        report={'body_names':c.robot.body_names,'body_pose_world':c.robot.data.body_pose_w[0].cpu().numpy().tolist(),'meshes':[]}
        cache=UsdGeom.XformCache()
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and '/Robot/' in str(prim.GetPath()):
                pts=np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                ancestor=prim.GetParent()
                while ancestor and ancestor.GetName() not in c.robot.body_names:ancestor=ancestor.GetParent()
                if not ancestor:continue
                bodyid=c.robot.body_names.index(ancestor.GetName())
                bp=c.robot.data.body_pose_w[0,bodyid].cpu().numpy()
                M=cache.ComputeRelativeTransform(prim,ancestor)[0]
                local=np.array([M.Transform(Gf.Vec3d(*map(float,p))) for p in pts])
                world=local@rotation(bp[3:]).T+bp[:3]
                inhand=(world-handpose[:3])@rotation(handpose[3:])
                report['meshes'].append({'path':str(prim.GetPath()),'body':ancestor.GetName(),
                    'bounds_hand_m':[inhand.min(axis=0).tolist(),inhand.max(axis=0).tolist()]})
        (OUT/'asset_probe.json').write_text(json.dumps(report,indent=2))
        imageio.imwrite(OUT/'asset_probe.png',cam.data.output['rgb'][0,:,:,:3].cpu().numpy())
        print('[RESULT] probe saved',flush=True)
        calibration=[]
        for width in [.085,.06755,.05755,.045,.025]:
            c.set_gripper_width(width)
            for _ in range(200):
                c.step();scene.write_data_to_sim();sim.step();scene.update(.01)
            row=measure_pads(inspect_geometry(c,stage));row['command_width_m']=width
            row['motor_rad']=float(c.robot.data.joint_pos[0,c.gripper_joint_ids[0]])
            calibration.append(row);print('[CALIBRATION]',json.dumps(row),flush=True)
        (OUT/'pad_calibration.json').write_text(json.dumps(calibration,indent=2))
        candidate=json.loads(Path('artifacts/hot3d/MVP-001/contact/frozen_grasp.json').read_text())['candidate']
        rows=json.loads(Path('artifacts/hot3d/clip-001889/geometry.json').read_text())
        source=rows[15]['objects']['30'][0]['pose'];Ro=rotation(source['quaternion_wxyz'])
        transformed=mesh.vertices@Ro.T
        to=np.array([.5,0,0.001])-np.array([transformed[:,0].mean(),transformed[:,1].mean(),transformed[:,2].min()])
        q=Rotation.from_matrix(Ro).as_quat();objpose=torch.tensor([[*to,q[3],*q[:3]]],device=sim.device,dtype=torch.float32)
        c.cube.write_root_pose_to_sim(objpose)
        target_center=Ro@np.array(candidate['center_object_m'])+to
        closing=Ro@np.array(candidate['rotation_object_from_candidate'])[:,0]
        original_approach=Ro@np.array(candidate['rotation_object_from_candidate'])[:,2]
        report={'object_position_world_m':to.tolist(),'object_rotation_world':Ro.tolist(),'target_center_world_m':target_center.tolist(),'trials':[],
            'object_collision_enabled':False,'object_kinematic':True,'grasp_success_validated':False}
        with imageio.get_writer(OUT/'alignment.mp4',fps=20,codec='libx264') as writer:
            for mode in ['human_approach','table_aware_approach','table_aware_refined']:
                c.reset()
                # Map candidate x (closing) to asset panda_hand y, not panda_hand x.
                approach=original_approach.copy() if mode=='human_approach' else np.array([0.,0.,-1.])
                approach-=closing*np.dot(approach,closing);approach/=np.linalg.norm(approach)
                Rh=np.column_stack((np.cross(closing,approach),closing,approach))
                desired_gap=candidate['pregrasp_opening_m']
                ordered=sorted(calibration,key=lambda r:r['gap_m'])
                if not ordered[0]['gap_m']<=desired_gap<=ordered[-1]['gap_m']:
                    raise RuntimeError('Requested gap outside measured calibration range')
                command=float(np.interp(desired_gap,[r['gap_m'] for r in ordered],[r['command_width_m'] for r in ordered]))
                c.set_gripper_width(command)
                for _ in range(150):
                    c.step();scene.write_data_to_sim();sim.step();scene.update(.01)
                pads=measure_pads(inspect_geometry(c,stage));offset=np.array(pads['center_hand_m'])
                hand_target=target_center-Rh@offset
                # Existing controller exposes its provisional +Z TCP; compensate to command the measured hand pose.
                tcp_target=hand_target+Rh@np.array([0,0,.165])
                quat=Rotation.from_matrix(Rh).as_quat();c.set_tcp_target(tcp_target.tolist(),[quat[3],*quat[:3]])
                cam.set_world_poses_from_view(torch.tensor([[.85,.5,.45]],device=sim.device),torch.tensor([[.5,0,.12]],device=sim.device))
                refinements=[]
                for step in range(800 if mode=='table_aware_refined' else 400):
                    c.step();scene.write_data_to_sim();sim.step();scene.update(.01)
                    if mode=='table_aware_refined' and step%100==99 and step<700:
                        measured=measure_pads(inspect_geometry(c,stage))
                        hp_now=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy()
                        actual=rotation(hp_now[3:])@np.array(measured['center_hand_m'])+hp_now[:3]
                        error=target_center-actual
                        command=float(np.clip(command+.6*(desired_gap-measured['gap_m']),0,.085))
                        c.set_gripper_width(command)
                        tcp_target=tcp_target+.6*error
                        c.set_tcp_target(tcp_target.tolist(),[quat[3],*quat[:3]])
                        refinements.append({'step':step,'measured_gap_m':measured['gap_m'],'center_error_m':float(np.linalg.norm(error)),'command_width_m':command})
                    if step%5==0:
                        im=cam.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
                        cv2.putText(im,mode+' | geometry only',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
                        writer.append_data(im)
                geometry=inspect_geometry(c,stage);actual_pads=measure_pads(geometry)
                hp=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy();Ra=rotation(hp[3:])
                actual_center=Ra@np.array(actual_pads['center_hand_m'])+hp[:3]
                trial={'mode':mode,'command_width_m':command,'measured_gap_m':actual_pads['gap_m'],
                    'pad_center_error_m':float(np.linalg.norm(actual_center-target_center)),
                    'orientation_error_deg':float(np.degrees(Rotation.from_matrix(Ra.T@Rh).magnitude())),
                    'gripper_visual_min_world_z_m':float(min(w[:,2].min() for _,_,w in geometry)),
                    'pad_center_hand_m':actual_pads['center_hand_m'],'actual_center_world_m':actual_center.tolist(),
                    'refinements':refinements,'desired_gap_m':desired_gap,
                    'static_center_and_gap_pass':bool(np.linalg.norm(actual_center-target_center)<.002 and abs(actual_pads['gap_m']-desired_gap)<.002)}
                report['trials'].append(trial);print('[TRIAL]',json.dumps(trial),flush=True)
                im=cam.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
                cv2.putText(im,mode+' | geometry only',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                imageio.imwrite(OUT/(mode+'.png'),im)
        (OUT/'alignment_report.json').write_text(json.dumps(report,indent=2))
        print('[RESULT] alignment finished',flush=True)
    finally:
        sim.stop()
        control.simulation_app.close()


if __name__=='__main__':main()
