"""Dynamic, contact-enabled continuation of the static HOT3D diagnostic."""
from franka_robotiq_env import isaac_grasp_check as geometry
from pxr import Usd, UsdPhysics, UsdShade
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
import cv2
from scipy.spatial.transform import Rotation, Slerp

control = geometry.control
OUT = Path('artifacts/hot3d/MVP-001/physical_grasp')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    geometry.OUT = OUT
    mesh, asset = geometry.make_asset()
    stage = Usd.Stage.Open(str(asset.resolve()))
    root = stage.GetPrimAtPath('/Object')
    UsdPhysics.RigidBodyAPI(root).CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(.10)
    collider = stage.GetPrimAtPath('/Object/Mesh')
    UsdPhysics.CollisionAPI.Apply(collider)
    UsdPhysics.MeshCollisionAPI.Apply(collider).CreateApproximationAttr('convexHull')
    material = UsdShade.Material.Define(stage, '/Object/PhysicsMaterial')
    props = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    props.CreateStaticFrictionAttr(.9); props.CreateDynamicFrictionAttr(.7)
    props.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose='physics')
    stage.GetRootLayer().Save()
    prior = json.loads(Path('artifacts/hot3d/MVP-001/isaac_check/alignment_report.json').read_text())
    candidate = json.loads(Path('artifacts/hot3d/MVP-001/contact/frozen_grasp.json').read_text())['candidate']
    Ro = np.array(prior['object_rotation_world'])
    to = np.array(prior['object_position_world_m'])
    oq = Rotation.from_matrix(Ro).as_quat()
    dt = .005
    sim = control.sim_utils.SimulationContext(control.sim_utils.SimulationCfg(dt=dt, device=control.args_cli.device))
    cfg = control.FrankaRobotiqSceneCfg(num_envs=1, env_spacing=2)
    cfg.ground.init_state.pos = (0, 0, -.12)
    cfg.cube = control.RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
        spawn=control.sim_utils.UsdFileCfg(usd_path=str(asset.resolve()),
            rigid_props=control.sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, max_depenetration_velocity=1.)),
        init_state=control.RigidObjectCfg.InitialStateCfg(pos=tuple(to), rot=(oq[3], *oq[:3])))
    cfg.recording_camera = control._recording_camera_cfg()
    scene = control.InteractiveScene(cfg); sim.reset()
    c = control.FrankaRobotiqController(sim, scene, .165); c.reset()
    cam = scene['recording_camera']
    cam.set_world_poses_from_view(torch.tensor([[.95,.65,.6]], device=sim.device), torch.tensor([[.48,0,.15]], device=sim.device))
    trace = []; frame_count = 0; step_count = 0
    writer = imageio.get_writer(OUT/'grasp.mp4', fps=20, codec='libx264')
    def run(name, seconds, start=None, end=None, qstart=None, qend=None, width_start=.085, width_end=.085):
        nonlocal step_count, frame_count
        n = round(seconds/dt)
        interp = None
        if qstart is not None:
            interp = Slerp([0,1], Rotation.from_quat([np.roll(qstart,-1), np.roll(qend,-1)]))
        for i in range(n):
            a = (i+1)/n; a = a*a*(3-2*a)
            if start is not None:
                quat = interp(a).as_quat() if interp is not None else np.roll(qend,-1)
                c.set_tcp_target(((1-a)*start+a*end).tolist(), [quat[3],*quat[:3]])
            c.set_gripper_width((1-a)*width_start+a*width_end)
            c.step(); scene.write_data_to_sim(); sim.step(); scene.update(dt)
            if step_count % 10 == 0:
                op = c.cube.data.root_pose_w[0].cpu().numpy()
                hp = c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy()
                points = mesh.vertices@geometry.rotation(op[3:]).T+op[:3]
                trace.append({'time_s':step_count*dt,'phase':name,'object_pose':op.tolist(),
                    'object_min_z_m':float(points[:,2].min()),'hand_pose':hp.tolist(),
                    'object_in_hand_m':((op[:3]-hp[:3])@geometry.rotation(hp[3:])).tolist(),
                    'command_width_m':c.gripper_width_m})
                im = cam.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
                cv2.putText(im, f'{name} | object bottom {points[:,2].min()*1000:.1f} mm', (12,28), cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
                writer.append_data(im); frame_count += 1
            step_count += 1
        imageio.imwrite(OUT/(name+'.png'), im)
        print('[PHASE]', name, json.dumps(trace[-1]), flush=True)
    try:
        run('settle', 1.)
        op = c.cube.data.root_pose_w[0].cpu().numpy()
        Ro = geometry.rotation(op[3:])
        target = Ro@np.array(candidate['center_object_m'])+op[:3]
        closing = Ro@np.array(candidate['rotation_object_from_candidate'])[:,0]
        approach = np.array([0.,0.,-1.]); approach -= closing*np.dot(approach,closing); approach /= np.linalg.norm(approach)
        Rh = np.column_stack((np.cross(closing,approach),closing,approach))
        q = Rotation.from_matrix(Rh).as_quat(); qw = np.array([q[3],*q[:3]])
        offset = np.array(prior['trials'][-1]['pad_center_hand_m'])
        tcp = target-Rh@offset+Rh@np.array([0,0,.165])
        above = tcp+np.array([0,0,.15])
        initial = c.tcp_pose_base()[0].cpu().numpy()
        run('approach_above',3., initial[:3], above, initial[3:], qw)
        # Measure open pads at the target orientation before descending; compensate TCP offset.
        pads = geometry.measure_pads(geometry.inspect_geometry(c, sim.stage))
        tcp = target-Rh@np.array(pads['center_hand_m'])+Rh@np.array([0,0,.165])
        above_actual = c.tcp_pose_base()[0,:3].cpu().numpy()
        run('descend',3.,above_actual,tcp,qend=qw)
        run('close',2.,tcp,tcp,qend=qw,width_end=0.)
        lifted = tcp+np.array([0,0,.12])
        run('lift',3.,tcp,lifted,qend=qw,width_start=0.,width_end=0.)
        run('hold',2.,lifted,lifted,qend=qw,width_start=0.,width_end=0.)
        run('release',1.,lifted,lifted,qend=qw,width_start=0.,width_end=.085)
        run('after_release',2.,lifted,lifted,qend=qw)
        held = [r for r in trace if r['phase']=='hold']
        rel = np.array([r['object_in_hand_m'] for r in held])
        min_height = min(r['object_min_z_m'] for r in held)
        drift = float(np.linalg.norm(rel-rel[0],axis=1).max())
        report = {'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'object_dynamic':True,
            'object_collision':'convexHull of source mesh','mass_kg':.1,'static_friction':.9,'dynamic_friction':.7,
            'parameters_measured_from_real_object':False,'object_pose_overwritten_during_run':False,
            'hold_min_object_bottom_m':min_height,'hold_relative_drift_m':drift,
            'lift_hold_pass':bool(min_height>.05 and drift<.02),
            'after_release_final_bottom_m':trace[-1]['object_min_z_m'],
            'frames':frame_count,'fps':20,'physics_dt_s':dt,'trace':trace}
        (OUT/'report.json').write_text(json.dumps(report,indent=2))
        print('[RESULT]',json.dumps({k:v for k,v in report.items() if k!='trace'}),flush=True)
    finally:
        writer.close()
        sim.stop(); control.simulation_app.close()


if __name__=='__main__': main()
