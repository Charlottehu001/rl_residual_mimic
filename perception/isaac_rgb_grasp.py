"""Checkpointed off-screen Isaac test of an audited RGB-derived body-grasp case.

No dataset CAD, source object/world poses or legacy grasp candidates are read.
The simulator supplies the settled object's virtual placement to the controller;
this is explicitly not a test of recovered real-world absolute pose/scale.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from perception.rgb_grasp_case import validate_case,checked_rgb_path
from perception.pinch_diagnostics import digest

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--case',type=Path,default=Path('artifacts/rgb_only/hand_bench/single_gripper_v1/grasp_case_v1/case.json'))
parser.add_argument('--output',type=Path,default=Path('artifacts/rgb_only/hand_bench/single_gripper_v1/isaac_rgb_v1'))
parser.add_argument('--drive-stiffness',type=float,default=17.)
parser.add_argument('--drive-damping',type=float,default=.02)
parser.add_argument('--physics-dt',type=float,default=.005)
parser.add_argument('--place-offset-y',type=float,default=0.,help='Virtual tabletop transport, not human world trajectory')
parser.add_argument('--withdraw-after-place',action='store_true')
parser.add_argument('--auto-continue',action='store_true',help='Continue saved stages without interactive checkpoint files')
parser.add_argument('--stop-after',choices=['settle','approach_above','descend','close','lift','hold','release','after_release'])
opts,remaining=parser.parse_known_args()
case=validate_case(opts.case)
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
    UsdPhysics.CollisionAPI.Apply(obj.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr('convexHull')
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
        out.append({'body_index':index,'local_point':local[band].mean(0),'path':str(prim.GetPath())})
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


def main():
    mesh,asset=make_asset();cfg=control.FrankaRobotiqSceneCfg(num_envs=1,env_spacing=2)
    cfg.robot.actuators['gripper_drive'].stiffness=opts.drive_stiffness
    cfg.robot.actuators['gripper_drive'].damping=opts.drive_damping
    cfg.ground.init_state.pos=(0,0,-.12)
    cfg.cube=control.RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
        spawn=control.sim_utils.UsdFileCfg(usd_path=str(asset.resolve()),rigid_props=control.sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,solver_position_iteration_count=16,max_depenetration_velocity=1.)),
        init_state=control.RigidObjectCfg.InitialStateCfg(pos=tuple(case['simulation']['initial_object_center_world_m']),rot=(1.,0.,0.,0.)))
    cfg.recording_camera=control._recording_camera_cfg();cfg.recording_camera.width=960;cfg.recording_camera.height=720
    dt=opts.physics_dt;stride=round(.05/dt)
    if dt<=0 or stride<1 or abs(stride*dt-.05)>1e-9:raise ValueError('Physics step must divide the 20fps capture period')
    sim=control.sim_utils.SimulationContext(control.sim_utils.SimulationCfg(dt=dt,device=control.args_cli.device))
    scene=control.InteractiveScene(cfg);sim.reset();c=control.FrankaRobotiqController(sim,scene,.165);c.reset()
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
    (OUT/'entry_source.py').write_bytes(Path(__file__).read_bytes())
    (OUT/'protocol.json').write_text(json.dumps({'case':case,'case_sha256':digest(opts.case),'object_dynamic':True,
        'object_pose_overwritten_after_reset':False,'object_attached_to_robot':False,'object_collision':'convex hull of RGB-fitted solid body proxy',
        'control_feedback':'robot state, and settled simulator object pose for object-relative goal placement; no dataset GT',
        'simulation_assumptions_are_not_recovered_physical_properties':True,'residual_enabled':False,
        'robot_pad_paths':[x['path'] for x in descriptors],'physics_dt':dt,
        'entry_source_sha256':digest(Path(__file__)),
        'gripper_drive_stiffness':opts.drive_stiffness,'gripper_drive_damping':opts.drive_damping,
        'state_sample_hz':1/dt,'render_and_video_hz':20,'stop_after':opts.stop_after,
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
        d.text((12,10),PHASES[name]+' | 真实 Isaac 仿真；'+label,font=FONT,fill='white')
        d.text((12,42),f"物体底部 {record['object_bottom_m']*1000:.1f} mm | 实际夹指间距 {record['measured_pad_gap_m']*1000:.1f} mm",font=FONT,fill='white')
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
                    c.set_tcp_target(((1-a)*start+a*end).tolist(),[q[3],*q[:3]])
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
                v=mesh.vertices@rotation(op[3:]).T+op[:3]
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
                clean={k:v for k,v in record.items() if k!='object_vertices_world'};fine_trace.append(clean);fine_local.append(clean)
                if steps%stride==0:
                    im=screenshot(name,record);writer.append_data(im);full.append_data(im)
                    trace.append(clean);local.append(clean)
                steps+=1
        imageio.imwrite(OUT/(name+'.png'),im);(OUT/(name+'.json')).write_text(json.dumps(local,indent=2))
        (OUT/(name+'_physics.json')).write_text(json.dumps(fine_local));phase_results.append(name)
        checkpoint(name,record)
    try:
        run('settle',1.5)
        op=c.cube.data.root_pose_w[0].cpu().numpy();Ro=rotation(op[3:]);h=case['simulation']['assumed_object_height_m']
        target=Ro@(np.array(case['grasp']['center_object_height_units'])*h)+op[:3]
        Rh=Ro@np.array(case['grasp']['rotation_object_from_hand']);q=Rotation.from_matrix(Rh).as_quat();qw=np.array([q[3],*q[:3]])
        pads=pad_state(c,descriptors);tcp=target-Rh@pads['center_hand']+Rh@np.array([0,0,.165]);above=tcp+[0,0,.16]
        initial=c.tcp_pose_base()[0].cpu().numpy();run('approach_above',3.,initial[:3],above,initial[3:],qw)
        pads=pad_state(c,descriptors)
        if pads['gap_m']<case['grasp']['body_width_at_grasp_m']+.005:raise ValueError('Actual open pad gap too small for body; stop before descent')
        tcp=target-Rh@pads['center_hand']+Rh@np.array([0,0,.165]);start=c.tcp_pose_base()[0,:3].cpu().numpy()
        (OUT/'target.json').write_text(json.dumps({'target_world':target.tolist(),'tcp_world':tcp.tolist(),
            'pad_center_offset_hand':pads['center_hand'].tolist(),'actual_open_gap_m':pads['gap_m'],
            'feedback':'settled sim object pose + measured robot pad geometry; no original dataset poses'},indent=2))
        run('descend',3.,start,tcp,qend=qw)
        run('close',2.,tcp,tcp,qend=qw,width_end=0.)
        lifted=tcp+[0,0,.12];run('lift',3.,tcp,lifted,qend=qw,width_start=0.,width_end=0.)
        run('hold',2.,lifted,lifted,qend=qw,width_start=0.,width_end=0.)
        release_at=lifted
        if opts.place_offset_y:
            delta=np.array([0.,opts.place_offset_y,0.])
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
        if opts.place_offset_y:
            goal_xy=op[:2]+np.array([0.,opts.place_offset_y])
            error=float(np.linalg.norm(np.array(final['object_pose_world'])[:2]-goal_xy))
            checks['placed_within_30mm']=error<.03
            placement={'virtual_y_offset_m':opts.place_offset_y,'final_xy_error_m':error,'tolerance_m':.03,'human_world_trajectory_recovered':False}
        report={'withdrawal':withdrawal,'placement':placement,'case_sha256':digest(opts.case),'phases':phase_results,'hold_min_bottom_m':bottom,'hold_relative_drift_m':drift,
            'release_drop_m':release_drop,'after_release_bottom_m':final['object_bottom_m'],'after_release_gap_m':final['measured_pad_gap_m'],
            'checks':checks,'single_trial_pass':all(checks.values()),'not_robustness_rate':True,'physics_steps':steps,
            'object_forced_follow':False,'attachment_used':False,'gt_dataset_inputs_used':False,
            'scope':'Assumed-scale RGB-fitted body-proxy task adaptation with privileged simulator placement feedback, not true human contact reconstruction.',
            'metric_sample_hz':1/dt,'video_sample_hz':20,
            'trace':trace}
        (OUT/'report.json').write_text(json.dumps(report,indent=2));(OUT/'status.json').write_text(json.dumps({'complete':True,'single_trial_pass':report['single_trial_pass']}));print('TRIAL_COMPLETE',json.dumps(checks),flush=True)
    except DiagnosticStop as exc:
        (OUT/'diagnostic.json').write_text(json.dumps({'stopped_after':str(exc),'not_full_grasp_trial':True,
            'physics_dt':dt,'samples':len(fine_trace),'phase_results':phase_results},indent=2))
        (OUT/'status.json').write_text(json.dumps({'diagnostic_complete':True,'stopped_after':str(exc)}))
    except BaseException as exc:
        (OUT/'failure.json').write_text(json.dumps({'error':repr(exc),'completed_phases':phase_results,'trace':trace},indent=2));raise
    finally:
        full.close();print('VIDEO_CLOSED',flush=True)
        # Remove the local Isaac Lab stop callback that otherwise waits for play forever.
        control.sim_utils.SimulationContext.clear_instance()
        # Files are written synchronously; avoid waiting for an unused replicator workflow.
        control.simulation_app.close(wait_for_replicator=False)


if __name__=='__main__':main()
