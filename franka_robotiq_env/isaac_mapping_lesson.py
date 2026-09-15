"""Checkpointed off-screen human/contact/actual-Robotiq visualization, no grasp."""
from franka_robotiq_env import isaac_grasp_check as geometry
import json
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
import cv2
import faulthandler
import traceback
from scipy.spatial.transform import Rotation
from pxr import UsdGeom

control = geometry.control
OUT = Path('artifacts/hot3d/MVP-001/teaching')


def main():
    data = np.load(OUT/'frame55_geometry.npz')
    report = json.loads(Path('artifacts/hot3d/MVP-001/isaac_check/alignment_report.json').read_text())
    frozen = json.loads(Path('artifacts/hot3d/MVP-001/contact/frozen_grasp.json').read_text())['candidate']
    Ro = np.array(report['object_rotation_world']); to = np.array(report['object_position_world_m'])
    geometry.OUT = OUT
    _, asset = geometry.make_asset()
    sim = control.sim_utils.SimulationContext(control.sim_utils.SimulationCfg(dt=.01,device=control.args_cli.device))
    cfg = control.FrankaRobotiqSceneCfg(num_envs=1,env_spacing=2)
    cfg.ground.init_state.pos=(0,0,-.12)
    oq=Rotation.from_matrix(Ro).as_quat()
    cfg.cube=control.RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
        spawn=control.sim_utils.UsdFileCfg(usd_path=str(asset.resolve())),
        init_state=control.RigidObjectCfg.InitialStateCfg(pos=tuple(to),rot=(oq[3],*oq[:3])))
    cfg.recording_camera=control._recording_camera_cfg()
    cfg.recording_camera.update_latest_camera_pose=True
    scene=control.InteractiveScene(cfg)
    # A translated display copy keeps the human from occluding the actual robot.
    shift=np.array([0.,.28,0.])
    def mesh(name,vertices,faces,color):
        obj=UsdGeom.Mesh.Define(sim.stage,'/World/Lesson/'+name)
        obj.CreatePointsAttr(vertices.tolist());obj.CreateFaceVertexCountsAttr([3]*len(faces))
        obj.CreateFaceVertexIndicesAttr(faces.flatten().tolist());obj.CreateSubdivisionSchemeAttr('none')
        obj.CreateDisplayColorAttr([color]);obj.CreateDoubleSidedAttr(True)
    mesh('Human',data['hand_vertices_object']@Ro.T+to+shift,data['hand_faces'],(1.,.45,.08))
    mesh('HumanObject',data['object_vertices']@Ro.T+to+shift,data['object_faces'],(.1,.5,.8))
    points=data['contact_points_object']@Ro.T+to
    for side,offset in [('Human',shift),('Robot',np.zeros(3))]:
        for index,p in enumerate(points+offset):
            control.sim_utils.SphereCfg(radius=.004,visual_material=control.sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.,.03,.03) if index==0 else (.7,.05,1.))).func(
                    '/World/Lesson/'+side+str(index),control.sim_utils.SphereCfg(radius=.004,
                    visual_material=control.sim_utils.PreviewSurfaceCfg(diffuse_color=(1.,.03,.03) if index==0 else (.7,.05,1.))),translation=tuple(p))
    sim.reset();c=control.FrankaRobotiqController(sim,scene,.165);c.reset()
    cam=scene['recording_camera']
    def view(eye,target):
        cam.set_world_poses_from_view(torch.tensor([eye],device=sim.device),torch.tensor([target],device=sim.device))
    def step(n):
        for _ in range(n):c.step();scene.write_data_to_sim();sim.step();scene.update(.01)
    def save(name,label):
        im=cam.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
        imageio.imwrite(OUT/name.replace('.png','_raw.png'),im)
        faulthandler.dump_traceback_later(20, repeat=False)
        # X-ray target overlay: deliberately ignores occlusion, NOT measured contact.
        position=cam.data.pos_w[0].cpu().numpy()
        # Camera world convention is +X forward, +Z up. Convert explicitly
        # to ROS (+Z forward, +Y down), avoiding the lazy tensor conversion.
        rot=geometry.rotation(cam.data.quat_w_world[0].cpu().numpy())@np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        K=cam.data.intrinsic_matrices[0].cpu().numpy()
        for label_prefix,offset in [('H',shift),('R',np.zeros(3))]:
            camera_points=(points+offset-position)@rot
            pixels=camera_points@K.T;pixels=pixels[:,:2]/pixels[:,2:3]
            if (camera_points[:,2]>0).all() and np.isfinite(pixels).all():
                uv=np.round(pixels).astype(int)
                # Do not feed extreme off-screen projections to raster drawing.
                if not ((uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<480)).all():
                    continue
                cv2.line(im,tuple(uv[0]),tuple(uv[1]),(0,255,100),2)
                for j,xy in enumerate(uv):
                    cv2.circle(im,tuple(xy),6,(255,30,30) if j==0 else (190,50,255),-1)
                    cv2.putText(im,label_prefix+str(j+1),tuple(xy+np.array([7,-7])),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        cv2.putText(im,label,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1)
        cv2.putText(im,'H1/H2 and R1/R2: same targets; X-ray overlay, not sensed contact',(8,465),cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),1)
        imageio.imwrite(OUT/name,im)
        print('[IMAGE]',name,flush=True)
        faulthandler.cancel_dump_traceback_later()
    try:
        view([.85,.7,.4],[.5,.29,.07]);step(100)
        save('05_isaac_human.png','GT human (orange), object (blue), contact markers')
        print('[CHECKPOINT] human image saved; waiting for explanation before robot alignment',flush=True)
        input()
        target=np.array(report['target_center_world_m'])
        closing=Ro@np.array(frozen['rotation_object_from_candidate'])[:,0]
        approach=np.array([0.,0.,-1.]);approach-=closing*np.dot(approach,closing);approach/=np.linalg.norm(approach)
        Rh=np.column_stack((np.cross(closing,approach),closing,approach))
        q=Rotation.from_matrix(Rh).as_quat();qw=[q[3],*q[:3]]
        offset=np.array(report['trials'][-1]['pad_center_hand_m'])
        tcp=target-Rh@offset+Rh@np.array([0,0,.165])
        width=report['trials'][-1]['command_width_m']
        c.set_gripper_width(width);c.set_tcp_target(tcp.tolist(),qw)
        for iteration in range(8):
            step(100)
            pads=geometry.measure_pads(geometry.inspect_geometry(c,sim.stage))
            hp=c.robot.data.body_pose_w[0,c.arm_cfg.body_ids[0]].cpu().numpy()
            center=geometry.rotation(hp[3:])@np.array(pads['center_hand_m'])+hp[:3]
            if iteration<7:
                tcp+=.6*(target-center);width=float(np.clip(width+.6*(frozen['pregrasp_opening_m']-pads['gap_m']),0,.085))
                c.set_gripper_width(width);c.set_tcp_target(tcp.tolist(),qw)
        view([.85,.5,.45],[.5,0,.12]);step(10)
        save('06_isaac_robot.png','Actual Robotiq + same contact targets | geometry only')
        view([1.05,.7,.7],[.5,.14,.12]);step(10)
        save('06_isaac_both.png','Same object-relative contacts | human copy shifted 28 cm')
        result={'source_frame':55,'human_display_translation_m':shift.tolist(),'object_collision_enabled':False,
            'human_has_physics':False,'contact_marker_radius_m':.004,'center_error_m':float(np.linalg.norm(center-target)),
            'pad_gap_m':pads['gap_m'],'full_trajectory_retargeted':False}
        (OUT/'isaac_mapping_report.json').write_text(json.dumps(result,indent=2))
        print('[RESULT]',json.dumps(result),flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        control.simulation_app.close()


if __name__=='__main__':main()
