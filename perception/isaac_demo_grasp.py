"""Development simulator: RGB-predicted constraints, no object-pose feedback for control.

Simulation object state is recorded only for scoring and visualization. Planned virtual
placement and top-down task adaptation remain explicit engineering assumptions.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import hashlib
ENTRY_SOURCE_BYTES=Path(__file__).read_bytes()
ENTRY_SOURCE_SHA256=hashlib.sha256(ENTRY_SOURCE_BYTES).hexdigest()

# Derived from isaac_rgb_grasp.py; original entry is preserved unchanged.
from perception.rgb_grasp_case import validate_case,checked_rgb_path
from perception.pinch_diagnostics import digest

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--case',type=Path,default=Path('artifacts/rgb_only/hand_bench/single_gripper_v1/grasp_case_v1/case.json'))
parser.add_argument('--output',type=Path,default=Path('artifacts/rgb_only/hand_bench/single_gripper_v1/isaac_rgb_v1'))
parser.add_argument('--drive-stiffness',type=float,default=17.)
parser.add_argument('--drive-damping',type=float,default=.02)
parser.add_argument('--drive-effort-limit',type=float)
parser.add_argument('--solver-iterations',type=int)
parser.add_argument('--physics-dt',type=float,default=.005)
parser.add_argument('--place-offset-y',type=float,default=0.,help='Virtual tabletop transport, not human world trajectory')
parser.add_argument('--withdraw-after-place',action='store_true')
parser.add_argument('--auto-continue',action='store_true',help='Continue saved stages without interactive checkpoint files')
parser.add_argument('--contact-audit',action='store_true',help='Read-only simulator contact forces/points; never used by control')
parser.add_argument('--air-close-test',action='store_true',help='Robot-only empty-space closure calibration, not an object task')
parser.add_argument('--robot-adjacent-filter',action='store_true',help='Exclude only CAD-overlapping mechanical neighbors within Robotiq, preserve opposing fingers and all object contacts')
parser.add_argument('--robot-tracking-gate',action='store_true',help='Wait for robot-only TCP convergence before descent/closure; no object feedback')
parser.add_argument('--contact-last',action='store_true',help='PhysX documented manipulation solver ordering')
parser.add_argument('--air-disable-self-collisions',action='store_true',help='Empty-space diagnostic only; prohibited for object task')
parser.add_argument('--stop-after',choices=['settle','approach_above','descend','close','lift','hold','release','after_release'])
opts,remaining=parser.parse_known_args()
case=validate_case(opts.case)
if opts.air_disable_self_collisions and not opts.air_close_test:raise ValueError('Global self-collision disabling only permitted for empty-space diagnosis')
if case.get('engineering_execution_allowed') is not True:raise ValueError('Case did not pass engineering gates')
if case.get('whole_object_proposal') is not True:raise ValueError('Region-only proposal is not approved for this simulator entry')
if len(case['motion']['place_displacement_world_m'])!=3:raise ValueError('Requires a prediction-derived displacement')
if opts.output.exists():raise ValueError('Refusing to overwrite a physics trial')
opts.output.mkdir(parents=True)
sys.argv=[sys.argv[0],*remaining]
from franka_robotiq_env import isaac_ros2_control as control

import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema
from scipy.spatial.transform import Rotation,Slerp
import torch
import trimesh

OUT=opts.output
FONT=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
PHASES={'settle':'1 物体落稳','approach_above':'2 到达物体上方','descend':'3 下降接近',
        'close':'4 夹爪闭合','lift':'5 抬升','hold':'6 保持','release':'7 张开夹爪',
        'after_release':'8 松开后的状态'}
PHASES.update(transport='搬运到放置区域',lower_place='下降放置')
PHASES.update(withdraw='夹爪打开并撤离',observe_clear='撤离后独立落稳观察')


class DiagnosticStop(Exception):pass


def rotation(q):return Rotation.from_quat([*q[1:],q[0]]).as_matrix()


def make_asset():
    source=checked_rgb_path(case['geometry']['path'],case['geometry']['sha256'])
    mesh=trimesh.load(source,process=False);mesh.vertices*=case['simulation']['assumed_object_height_m']
    assert mesh.is_watertight and mesh.volume>0
    path=OUT/'rgb_body_proxy.usda';stage=Usd.Stage.CreateNew(str(path.resolve()))
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(stage,'/Object');stage.SetDefaultPrim(root.GetPrim())
    obj=UsdGeom.Mesh.Define(stage,'/Object/Mesh');obj.CreatePointsAttr(mesh.vertices.tolist())
    obj.CreateFaceVertexCountsAttr([3]*len(mesh.faces));obj.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist())
    obj.CreateSubdivisionSchemeAttr('none');obj.CreateDisplayColorAttr([(0.15,.55,.85)])
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(case['simulation']['mass_kg'])
    collision=case['simulation'].get('collision_approximation','convexHull')
    if collision not in ['convexHull','convexDecomposition']:raise ValueError('Unsupported declared collision representation')
    UsdPhysics.CollisionAPI.Apply(obj.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr(collision)
    cp=PhysxSchema.PhysxCollisionAPI.Apply(obj.GetPrim());cp.CreateContactOffsetAttr(.001);cp.CreateRestOffsetAttr(0.)
    material=UsdShade.Material.Define(stage,'/Object/PhysicsMaterial');props=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    props.CreateStaticFrictionAttr(case['simulation']['static_friction']);props.CreateDynamicFrictionAttr(case['simulation']['dynamic_friction']);props.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(material,materialPurpose='physics')
    stage.GetRootLayer().Save();return mesh,path


def pad_descriptors(c,stage):
    """Read actual robot asset pad geometry; no legacy object/candidate inputs."""
    cache=UsdGeom.XformCache();hp=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy();out=[]
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or '/Robotiq_2F_85/' not in str(prim.GetPath()) or 'fingertipsstep' not in str(prim.GetPath()):continue
        ancestor=prim.GetParent()
        while ancestor and ancestor.GetName() not in c.robot.body_names:ancestor=ancestor.GetParent()
        if not ancestor:continue
        index=c.robot.body_names.index(ancestor.GetName());bp=c.robot.data.body_pose_w[0,index].cpu().numpy()
        M=np.array(cache.ComputeRelativeTransform(prim,ancestor)[0]);points=np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        local=points@M[:3,:3]+M[3,:3];world=local@rotation(bp[3:]).T+bp[:3];inhand=(world-hp[:3])@rotation(hp[3:])
        axis=np.abs(inhand[:,1]);band=axis<axis.min()+.001
        out.append({'body_index':index,'local_point':local[band].mean(0),'local_vertices':local,'path':str(prim.GetPath())})
    if len(out)!=2:raise RuntimeError(f'Expected two fingertip pads, found {len(out)}')
    return out


def pad_state(c,descriptors):
    points=[]
    for item in descriptors:
        pose=c.robot.data.body_pose_w[0,item['body_index']].cpu().numpy()
        points.append(rotation(pose[3:])@item['local_point']+pose[:3])
    points=np.array(points);hp=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy();R=rotation(hp[3:])
    return {'points_world':points,'center_world':points.mean(0),'center_hand':(points.mean(0)-hp[:3])@R,
            'gap_m':float(abs((points[1]-points[0])@R[:,1]))}

def export_robot_gripper_geometry(c,stage,descriptors):
    """Known robot geometry only, in panda_hand coordinates; no object-state inputs."""
    hp=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy();R=rotation(hp[3:]);arrays={};rows=[];cache=UsdGeom.XformCache()
    for i,item in enumerate(descriptors):
        bp=c.robot.data.body_pose_w[0,item['body_index']].cpu().numpy();world=item['local_vertices']@rotation(bp[3:]).T+bp[:3];arrays[f'pad_{i}_vertices_hand']=(world-hp[:3])@R
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or '/Robotiq_2F_85/' not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        ancestor=prim.GetParent()
        while ancestor and ancestor.GetName() not in c.robot.body_names:ancestor=ancestor.GetParent()
        if not ancestor:continue
        index=c.robot.body_names.index(ancestor.GetName());bp=c.robot.data.body_pose_w[0,index].cpu().numpy();M=np.array(cache.ComputeRelativeTransform(prim,ancestor)[0]);obj=UsdGeom.Mesh(prim);points=np.array(obj.GetPointsAttr().Get());local=points@M[:3,:3]+M[3,:3];world=local@rotation(bp[3:]).T+bp[:3]
        key=f'collision_{len(rows)}';arrays[key]=(world-hp[:3])@R
        rows.append(dict(key=key,path=str(prim.GetPath()),body=ancestor.GetName(),approximation=str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())))
    np.savez_compressed(OUT/'robot_open_geometry.npz',**arrays);(OUT/'robot_open_geometry.json').write_text(json.dumps(dict(parts=rows,object_state_used=False,robot_hand_frame=True,source='known robot USD asset at open approach posture'),indent=2))


def main():
    mesh,asset=make_asset();cfg=control.FrankaRobotiqSceneCfg(num_envs=1,env_spacing=2)
    # Linear extrema (including lowest z) occur on the convex hull. Keep the full
    # mesh asset unchanged; avoid converting every surface vertex every physics step.
    measurement_vertices=mesh.convex_hull.vertices
    cfg.robot.actuators['gripper_drive'].stiffness=opts.drive_stiffness
    cfg.robot.actuators['gripper_drive'].damping=opts.drive_damping
    if opts.drive_effort_limit is not None:
        if opts.drive_effort_limit<=0:raise ValueError('Positive drive effort limit required')
        cfg.robot.actuators['gripper_drive'].effort_limit_sim=opts.drive_effort_limit
    if opts.solver_iterations is not None:
        cfg.robot.spawn.articulation_props.solver_position_iteration_count=opts.solver_iterations
        cfg.robot.spawn.articulation_props.solver_velocity_iteration_count=4
    if opts.air_disable_self_collisions:cfg.robot.spawn.articulation_props.enabled_self_collisions=False
    cfg.ground.init_state.pos=(0,0,-.12)
    cfg.cube=control.RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
        spawn=control.sim_utils.UsdFileCfg(usd_path=str(asset.resolve()),rigid_props=control.sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,solver_position_iteration_count=16,max_depenetration_velocity=1.)),
        init_state=control.RigidObjectCfg.InitialStateCfg(pos=tuple(case['simulation']['initial_object_center_world_m']),rot=tuple(case['simulation'].get('initial_object_rotation_wxyz',[1.,0.,0.,0.]))))
    if opts.contact_audit:
        from isaaclab.sensors import ContactSensorCfg
        cfg.cube.spawn.activate_contact_sensors=True
        prefix='{ENV_REGEX_NS}/Robot/Robotiq_2F_85_edit/Robotiq_2F_85/'
        cfg.object_contact_audit=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Object',update_period=0.,history_length=1,track_contact_points=True,max_contact_data_count_per_prim=128,filter_prim_paths_expr=[prefix+'left_inner_finger',prefix+'right_inner_finger','{ENV_REGEX_NS}/Table'])
    if opts.solver_iterations is not None:
        cfg.cube.spawn.rigid_props.solver_position_iteration_count=opts.solver_iterations
        cfg.cube.spawn.rigid_props.solver_velocity_iteration_count=4
    cfg.recording_camera=control._recording_camera_cfg();cfg.recording_camera.width=960;cfg.recording_camera.height=720
    dt=opts.physics_dt;stride=round(.05/dt)
    if dt<=0 or stride<1 or abs(stride*dt-.05)>1e-9:raise ValueError('Physics step must divide the 20fps capture period')
    sim=control.sim_utils.SimulationContext(control.sim_utils.SimulationCfg(dt=dt,device=control.args_cli.device))
    if opts.contact_last:
        from pxr import Sdf
        for prim in sim.stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):prim.CreateAttribute('physxScene:solveArticulationContactLast',Sdf.ValueTypeNames.Bool).Set(True)
    scene=control.InteractiveScene(cfg)
    robot_filtered=[]
    if opts.robot_adjacent_filter:
        # Known mechanical linkage neighbors, identified from robot CAD overlap.
        # No object geometry, pose, forces, or task outcomes select these pairs.
        prefix='/World/envs/env_0/Robot/Robotiq_2F_85_edit/Robotiq_2F_85/'
        for side in ['left','right']:
            for a,b in [('base_link',side+'_outer_knuckle'),('base_link',side+'_inner_knuckle'),(side+'_outer_knuckle',side+'_outer_finger'),(side+'_outer_finger',side+'_inner_finger'),(side+'_inner_finger',side+'_inner_knuckle')]:
                pa=sim.stage.GetPrimAtPath(prefix+a);pb=sim.stage.GetPrimAtPath(prefix+b)
                if not pa or not pb:raise ValueError('Missing known robot link')
                UsdPhysics.FilteredPairsAPI.Apply(pa).CreateFilteredPairsRel().AddTarget(pb.GetPath());robot_filtered.append([a,b])
    sim.reset();c=control.FrankaRobotiqController(sim,scene,.165);c.reset()
    # Observe the original solver output without changing the controller or clamps.
    original_ik_compute=c.ik.compute
    def measured_ik_compute(*args,**kwargs):
        result=original_ik_compute(*args,**kwargs)
        c.audit_raw_arm_target=result.detach().clone()
        return result
    c.ik.compute=measured_ik_compute
    cam=scene['recording_camera'];eye=np.array([.85,.45,.45]);look=np.array([.50,0,.13])
    cam.set_world_poses_from_view(torch.tensor([eye.tolist()],device=sim.device),torch.tensor([look.tolist()],device=sim.device))
    descriptors=pad_descriptors(c,sim.stage);trace=[];fine_trace=[];phase_results=[];steps=0;full=imageio.get_writer(OUT/'continuous.mp4',fps=20,codec='libx264',macro_block_size=1)
    reference_pad_center_hand=None
    (OUT/'entry_source.py').write_bytes(ENTRY_SOURCE_BYTES)
    (OUT/'protocol.json').write_text(json.dumps({'case':case,'case_sha256':digest(opts.case),'object_dynamic':True,
        'object_pose_overwritten_after_reset':False,'object_attached_to_robot':False,'object_collision':case['simulation'].get('collision_approximation','convexHull')+' of model-generated mesh',
        'control_feedback':'robot state only; planned virtual resting pose used, object simulator state is scoring/logging only',
        'simulation_assumptions_are_not_recovered_physical_properties':True,'residual_enabled':False,
        'robot_pad_paths':[x['path'] for x in descriptors],'physics_dt':dt,
        'entry_source_sha256':ENTRY_SOURCE_SHA256,
        'gripper_drive_stiffness':opts.drive_stiffness,'gripper_drive_damping':opts.drive_damping,
        'requested_drive_effort_limit':opts.drive_effort_limit,'requested_solver_iterations':opts.solver_iterations,
        'robot_mechanical_neighbor_filtered_pairs':robot_filtered,'opposing_finger_collision_preserved':True,
        'robot_tracking_gate':bool(opts.robot_tracking_gate),
        'solve_articulation_contact_last':bool(opts.contact_last),'air_global_self_collision_diagnostic':bool(opts.air_disable_self_collisions),
        'state_sample_hz':1/dt,'render_and_video_hz':20,'stop_after':opts.stop_after,
        'measurement_geometry':'convex-hull vertices for exact linear extrema and image crop only; full visual mesh unchanged',
        'contact_audit':bool(opts.contact_audit),'contact_filter_order':['left_inner_finger','right_inner_finger','table'] if opts.contact_audit else [],
        'arm_joint_names':[c.robot.joint_names[i] for i in c.arm_cfg.joint_ids],
        'arm_soft_limits_rad':c.robot.data.soft_joint_pos_limits[0,c.arm_cfg.joint_ids].cpu().tolist(),
        'tracking_audit':'Read-only capture of original IK output, commanded/actual base-frame TCP, arm state and clamps; no controller change.',
        'gripper_drive_effort_limit':cfg.robot.actuators['gripper_drive'].effort_limit_sim},indent=2))
    def screenshot(name,record):
        rgb=cam.data.output['rgb'][0,:,:,:3].cpu().numpy().copy();im=Image.fromarray(rgb)
        board=Image.new('RGB',(1440,850),'#14202e');board.paste(im,(0,75));d=ImageDraw.Draw(board)
        forward=(look-eye)/np.linalg.norm(look-eye);right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
        pts=np.array(record['object_vertices_world']);all_points=np.vstack([pts,np.array(record['pad_points_world'])]);q=all_points-eye;z=q@forward;f=960*24/20.955
        uv=np.stack([480+f*(q@right)/z,360-f*(q@up)/z],1)
        lo=np.floor(uv.min(0)-70).astype(int);hi=np.ceil(uv.max(0)+70).astype(int);lo=np.maximum(lo,[0,0]);hi=np.minimum(hi,[960,720])
        if (hi>lo).all():
            crop=ImageOps.contain(im.crop(tuple([*lo,*hi])),(470,660));board.paste(crop,(965+(470-crop.width)//2,100))
        label='RGB模型生成网格，非CAD' if case['geometry'].get('model_generated') else 'RGB拟合实体近似，非真实CAD'
        d.text((12,10),PHASES.get(name,name)+' | 真实 Isaac 仿真；'+label,font=FONT,fill='white')
        d.text((12,42),f"物体底部 {record['object_bottom_m']*1000:.1f} mm | 夹指参考点间距 {record['measured_pad_gap_m']*1000:.1f} mm",font=FONT,fill='white')
        d.text((974,78),'同一画面局部放大',font=FONT,fill='white')
        d.text((12,810),f"仿真高{case['simulation']['assumed_object_height_m']*100:.1f} cm、质量{case['simulation']['mass_kg']:.2f} kg为设定；非真实尺寸；无附着或强制跟随。",font=FONT,fill='#ffc16b')
        return np.asarray(board)
    def checkpoint(name,record):
        status={'phase':name,'waiting_for_next_stage':True,'last_record':{k:v for k,v in record.items() if k!='object_vertices_world'}}
        (OUT/'status.json').write_text(json.dumps(status,indent=2));print('PHASE_READY',name,flush=True)
        if opts.stop_after==name:raise DiagnosticStop(name)
        if opts.auto_continue:return
        if name=='observe_clear' or (name=='after_release' and not opts.withdraw_after_place):return
        token=OUT/f'continue_after_{name}';started=time.monotonic()
        while not token.exists():
            if time.monotonic()-started>1800:raise TimeoutError('No continuation received after displayed stage')
            time.sleep(.2)
        token.unlink()
    def run(name,seconds,start=None,end=None,qstart=None,qend=None,width_start=.085,width_end=.085):
        nonlocal steps
        local=[];fine_local=[];n=round(seconds/dt);interp=None
        if qstart is not None:interp=Slerp([0,1],Rotation.from_quat([np.roll(qstart,-1),np.roll(qend,-1)]))
        with imageio.get_writer(OUT/(name+'.mp4'),fps=20,codec='libx264',macro_block_size=1) as writer:
            for i in range(n):
                a=(i+1)/n;a=a*a*(3-2*a)
                if start is not None:
                    q=interp(a).as_quat() if interp is not None else np.roll(qend,-1)
                    command=(1-a)*start+a*end
                    if name=='transport' and 'transport_waypoints_relative_world_m' in case['motion']:
                        curve=np.array(case['motion']['transport_waypoints_relative_world_m']);progress=np.array(case['motion']['transport_waypoint_progress'])
                        if curve.shape!=(len(progress),3) or not np.isfinite(curve).all() or not np.all(np.diff(progress)>0):raise ValueError('Invalid RGB transfer curve')
                        if not np.allclose(curve[0],0) or not np.allclose(curve[-1],case['motion']['place_displacement_world_m']):raise ValueError('Curve endpoint disagreement')
                        command=start+np.array([np.interp(a,progress,curve[:,k]) for k in range(3)])
                    if case['simulation'].get('maintain_pad_center_during_closure') and reference_pad_center_hand is not None:
                        current_pad=pad_state(c,descriptors)['center_hand']
                        correction=Rotation.from_quat(q).as_matrix()@(reference_pad_center_hand-current_pad)
                        if np.linalg.norm(correction)>.04:raise ValueError('Unexpected robot-pad kinematic displacement')
                        command=command+correction
                    c.set_tcp_target(command.tolist(),[q[3],*q[:3]])
                c.set_gripper_width((1-a)*width_start+a*width_end);c.step();scene.write_data_to_sim()
                sim.step(render=False);scene.update(dt)
                if steps%stride==0:sim.render()
                # Record every physics step, including motion between video frames.
                op=c.cube.data.root_pose_w[0].cpu().numpy();hp=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy();pads=pad_state(c,descriptors)
                actual_tcp=c.tcp_pose_base()[0].cpu().numpy();command_tcp=c.tcp_command[0].cpu().numpy()
                arm_ids=c.arm_cfg.joint_ids
                raw_target=c.audit_raw_arm_target[0].cpu().numpy()
                arm_limits=c.robot.data.soft_joint_pos_limits[0,arm_ids].cpu().numpy()
                rotation_error=Rotation.from_matrix(rotation(command_tcp[3:]).T@rotation(actual_tcp[3:])).magnitude()
                v=measurement_vertices@rotation(op[3:]).T+op[:3]
                record={'time_s':steps*dt,'simulator_time_s':float(sim.current_time),'phase':name,'object_pose_world':op.tolist(),'object_bottom_m':float(v[:,2].min()),
                    'object_vertices_world':v.tolist(),'object_in_hand_m':((op[:3]-hp[:3])@rotation(hp[3:])).tolist(),
                    'measured_pad_gap_m':pads['gap_m'],'pad_points_world':pads['points_world'].tolist(),
                    'pad_center_world':pads['center_world'].tolist(),'command_width_m':c.gripper_width_m,
                    'motor_position_rad':float(c.robot.data.joint_pos[0,c.gripper_joint_ids[0]]),
                    'motor_target_rad':float(c.robot.data.joint_pos_target[0,c.gripper_joint_ids[0]]),
                    'motor_velocity_rad_s':float(c.robot.data.joint_vel[0,c.gripper_joint_ids[0]]),
                    'motor_applied_effort':float(c.robot.data.applied_torque[0,c.gripper_joint_ids[0]]),
                    'hand_pose_world':hp.tolist(),'robot_root_pose_world':c.robot.data.root_pose_w[0].cpu().tolist(),
                    'tcp_actual_base':actual_tcp.tolist(),'tcp_command_base':command_tcp.tolist(),
                    'tcp_position_error_m':(actual_tcp[:3]-command_tcp[:3]).tolist(),
                    'tcp_rotation_error_deg':float(np.rad2deg(rotation_error)),
                    'arm_position_rad':c.robot.data.joint_pos[0,arm_ids].cpu().tolist(),
                    'arm_target_rad':c.robot.data.joint_pos_target[0,arm_ids].cpu().tolist(),
                    'arm_raw_target_rad':raw_target.tolist(),
                    'arm_clamped':((raw_target<arm_limits[:,0])|(raw_target>arm_limits[:,1])).tolist(),
                    'arm_velocity_rad_s':c.robot.data.joint_vel[0,arm_ids].cpu().tolist(),
                    'arm_applied_effort':c.robot.data.applied_torque[0,arm_ids].cpu().tolist()}
                if opts.contact_audit:
                    sensor=scene['object_contact_audit']
                    contact=sensor.data
                    positions=contact.contact_pos_w[0,0].cpu().numpy()
                    record['contact_force_matrix_w_N']=contact.force_matrix_w[0,0].cpu().tolist()
                    record['contact_net_force_w_N']=contact.net_forces_w[0,0].cpu().tolist()
                    record['contact_positions_w_m']=[p.tolist() if np.isfinite(p).all() else None for p in positions]
                    forces,points,normals,separations,counts,starts=sensor.contact_physx_view.get_contact_data(dt=dt)
                    contact_counts=counts[0].cpu().numpy();contact_starts=starts[0].cpu().numpy();sep=separations.cpu().numpy().reshape(-1)
                    record['contact_counts']=contact_counts.tolist()
                    record['contact_min_separation_m']=[float(sep[s:s+n].min()) if n else None for s,n in zip(contact_starts,contact_counts)]
                clean={k:v for k,v in record.items() if k!='object_vertices_world'};fine_trace.append(clean);fine_local.append(clean)
                if steps%stride==0:
                    im=screenshot(name,record);writer.append_data(im);full.append_data(im)
                    trace.append(clean);local.append(clean)
                steps+=1
        imageio.imwrite(OUT/(name+'.png'),im);(OUT/(name+'.json')).write_text(json.dumps(local,indent=2))
        (OUT/(name+'_physics.json')).write_text(json.dumps(fine_local));phase_results.append(name)
        checkpoint(name,record)
    def tracking_gate(label,position,quaternion):
        if not opts.robot_tracking_gate:return
        for retry in range(6):
            actual=c.tcp_pose_base()[0].cpu().numpy();error=np.linalg.norm(actual[:3]-position);angular=Rotation.from_matrix(rotation(quaternion).T@rotation(actual[3:])).magnitude()
            if error<.003 and angular<np.deg2rad(2):return
            run(label+'_converge_'+str(retry),1.,position,position,qend=quaternion)
        actual=c.tcp_pose_base()[0].cpu().numpy()
        if np.linalg.norm(actual[:3]-position)>.005:raise ValueError('Robot TCP convergence gate not met; no blind closure')
    try:
        run('settle',1.5)
        if opts.air_close_test:
            initial=c.tcp_pose_base()[0].cpu().numpy()
            run('air_close',3.,initial[:3],initial[:3],qend=initial[3:],width_end=0.)
            run('air_hold',1.,initial[:3],initial[:3],qend=initial[3:],width_start=0.,width_end=0.)
            last=fine_trace[-1];empty_rows=[r for r in fine_trace if r['phase'] in ['air_close','air_hold']]
            max_force=max(np.linalg.norm(np.array(r.get('contact_force_matrix_w_N',[[0,0,0]]*3))[:2],axis=1).max() for r in empty_rows)
            result=dict(empty_space_calibration=True,not_object_task=True,drive_effort_limit_Nm=opts.drive_effort_limit,final_reference_gap_m=last['measured_pad_gap_m'],final_motor_position_rad=last['motor_position_rad'],max_finger_object_normal_force_N=float(max_force),free_closure_pass=bool(last['measured_pad_gap_m']<.015 and max_force<.1),object_state_not_used_for_control=True)
            result['robot_joints']=[dict(name=n,position=float(c.robot.data.joint_pos[0,j]),effort=float(c.robot.data.applied_torque[0,j])) for j,n in enumerate(c.robot.joint_names)]
            result['robot_filtered_pairs']=robot_filtered
            result['robot_joint_asset_properties']=[dict(path=str(p.GetPath()),attributes={a.GetName():str(a.Get()) for a in p.GetAttributes()},relationships={r.GetName():[str(t) for t in r.GetTargets()] for r in p.GetRelationships()}) for p in Usd.PrimRange.Stage(sim.stage,Usd.TraverseInstanceProxies()) if p.IsA(UsdPhysics.Joint) and 'Robotiq' in str(p.GetPath())]
            try:
                from pxr import UsdUtils,PhysicsSchemaTools
                from omni.physx import get_physx_cooking_interface
                cooked=[]
                def cooked_result(status,hulls):
                    for hull in hulls:cooked.append(np.array([[v.x,v.y,v.z] for v in hull.vertices]))
                get_physx_cooking_interface().request_convex_collision_representation(stage_id=UsdUtils.StageCache.Get().GetId(sim.stage).ToLongInt(),collision_prim_id=PhysicsSchemaTools.sdfPathToInt('/World/envs/env_0/Object/Mesh'),run_asynchronously=False,on_result=cooked_result)
                np.savez_compressed(OUT/'object_collision_geometry.npz',**{f'hull_{i}':v for i,v in enumerate(cooked)})
                result['predicted_mesh_collision_hulls']=len(cooked)
            except Exception as exc:result['collision_geometry_export_error']=repr(exc)
            (OUT/'calibration.json').write_text(json.dumps(result,indent=2));export_robot_gripper_geometry(c,sim.stage,descriptors)
            raise DiagnosticStop('air_hold')
        op=np.r_[case['simulation']['planned_rest_center_world_m'],case['simulation'].get('initial_object_rotation_wxyz',[1.,0.,0.,0.])];Ro=rotation(op[3:]);h=case['simulation']['assumed_object_height_m']
        target=Ro@(np.array(case['grasp']['center_object_height_units'])*h)+op[:3]
        Rh=Ro@np.array(case['grasp']['rotation_object_from_hand']);q=Rotation.from_matrix(Rh).as_quat();qw=np.array([q[3],*q[:3]])
        pads=pad_state(c,descriptors);tcp=target-Rh@pads['center_hand']+Rh@np.array([0,0,.165]);above=tcp+[0,0,.16]
        initial=c.tcp_pose_base()[0].cpu().numpy();run('approach_above',3.,initial[:3],above,initial[3:],qw)
        tracking_gate('approach',above,qw)
        pads=pad_state(c,descriptors)
        export_robot_gripper_geometry(c,sim.stage,descriptors)
        if pads['gap_m']<case['grasp']['body_width_at_grasp_m']+.005:raise ValueError('Actual open pad gap too small for body; stop before descent')
        tcp=target-Rh@pads['center_hand']+Rh@np.array([0,0,.165]);start=c.tcp_pose_base()[0,:3].cpu().numpy()
        reference_pad_center_hand=pads['center_hand'].copy()
        (OUT/'target.json').write_text(json.dumps({'target_world':target.tolist(),'tcp_world':tcp.tolist(),
            'pad_center_offset_hand':pads['center_hand'].tolist(),'actual_open_gap_m':pads['gap_m'],
            'feedback':'planned virtual resting pose + measured robot pad geometry; no simulator object pose feedback'},indent=2))
        run('descend',3.,start,tcp,qend=qw)
        tracking_gate('descend',tcp,qw)
        run('close',2.,tcp,tcp,qend=qw,width_end=0.)
        lifted=tcp+[0,0,.12];run('lift',3.,tcp,lifted,qend=qw,width_start=0.,width_end=0.)
        run('hold',2.,lifted,lifted,qend=qw,width_start=0.,width_end=0.)
        release_at=lifted
        if np.linalg.norm(case['motion']['place_displacement_world_m'])>0:
            delta=np.array(case['motion']['place_displacement_world_m'])
            transported=lifted+delta
            run('transport',3.,lifted,transported,qend=qw,width_start=0.,width_end=0.)
            release_at=tcp+delta+[0,0,.008]
            run('lower_place',3.,transported,release_at,qend=qw,width_start=0.,width_end=0.)
        run('release',1.5,release_at,release_at,qend=qw,width_start=0.,width_end=.085)
        run('after_release',2.,release_at,release_at,qend=qw,width_start=.085,width_end=.085)
        withdrawal=None
        if opts.withdraw_after_place:
            reference=fine_trace[-1]
            away=release_at+np.array([0.,0.,.15])
            start=c.tcp_pose_base()[0,:3].cpu().numpy()
            run('withdraw',3.,start,away,qend=qw,width_start=.085,width_end=.085)
            run('observe_clear',2.,away,away,qend=qw,width_start=.085,width_end=.085)
            from perception.withdrawal_metrics import evaluate_withdrawal
            withdrawal=evaluate_withdrawal(reference,[r for r in fine_trace if r['phase'] in ['withdraw','observe_clear']],mesh.vertices)
            (OUT/'withdrawal.json').write_text(json.dumps(withdrawal,indent=2))
        held=[r for r in fine_trace if r['phase']=='hold'];after=[r for r in fine_trace if r['phase']=='after_release']
        rel=np.array([r['object_in_hand_m'] for r in held]);drift=float(np.linalg.norm(rel-rel[0],axis=1).max());bottom=min(r['object_bottom_m'] for r in held);final=after[-1]
        limits=case['predeclared_acceptance'];release_drop=float(held[-1]['object_bottom_m']-final['object_bottom_m'])
        checks={'lift':bottom>limits['hold_min_object_bottom_m'],'hold':drift<limits['hold_max_relative_drift_m'],
            'release_drop':release_drop>limits['release_min_drop_m'],'released_near_table':abs(final['object_bottom_m'])<limits['after_release_max_bottom_m'],
            'actual_gripper_reopened':final['measured_pad_gap_m']>case['grasp']['body_width_at_grasp_m']+limits['release_min_pad_gap_extra_m']}
        placement=None
        if withdrawal is not None:checks.update(withdrawal['checks'])
        if np.linalg.norm(case['motion']['place_displacement_world_m'])>0:
            goal_xy=op[:2]+np.array(case['motion']['place_displacement_world_m'])[:2]
            error=float(np.linalg.norm(np.array(final['object_pose_world'])[:2]-goal_xy))
            checks['placed_within_30mm']=error<.03
            placement={'predicted_transfer_m':case['motion']['place_displacement_world_m'],'final_xy_error_m':error,'tolerance_m':.03,'human_world_trajectory_recovered':False,'predicted_background_compensated_surface_displacement_used':True}
        report={'withdrawal':withdrawal,'placement':placement,'case_sha256':digest(opts.case),'phases':phase_results,'hold_min_bottom_m':bottom,'hold_relative_drift_m':drift,
            'release_drop_m':release_drop,'after_release_bottom_m':final['object_bottom_m'],'after_release_gap_m':final['measured_pad_gap_m'],
            'checks':checks,'single_trial_pass':all(checks.values()),'not_robustness_rate':True,'physics_steps':steps,
            'object_forced_follow':False,'attachment_used':False,'gt_dataset_inputs_used':False,
            'scope':'Development engineering trial with predicted mesh, learned RGB scale, hand-derived direction and RGB surface displacement. Planned virtual layout and top-down path; no simulator object pose feedback for control. Not true 6D/contact or strict zero-shot certification.',
            'metric_sample_hz':1/dt,'video_sample_hz':20,
            'trace':trace}
        (OUT/'report.json').write_text(json.dumps(report,indent=2));(OUT/'status.json').write_text(json.dumps({'complete':True,'single_trial_pass':report['single_trial_pass']}));print('TRIAL_COMPLETE',json.dumps(checks),flush=True)
    except DiagnosticStop as exc:
        (OUT/'diagnostic.json').write_text(json.dumps({'stopped_after':str(exc),'not_full_grasp_trial':True,
            'physics_dt':dt,'samples':len(fine_trace),'phase_results':phase_results},indent=2))
        (OUT/'status.json').write_text(json.dumps({'diagnostic_complete':True,'stopped_after':str(exc)}))
    except BaseException as exc:
        import traceback
        (OUT/'failure.json').write_text(json.dumps({'error':repr(exc),'traceback':traceback.format_exc(),'completed_phases':phase_results,'trace':trace},indent=2));raise
    finally:
        full.close();print('VIDEO_CLOSED',flush=True)
        # Remove the local Isaac Lab stop callback that otherwise waits for play forever.
        control.sim_utils.SimulationContext.clear_instance()
        # Files are written synchronously; avoid waiting for an unused replicator workflow.
        control.simulation_app.close(wait_for_replicator=False)


if __name__=='__main__':main()
