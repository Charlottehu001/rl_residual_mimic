"""Isaac Lab control server for Franka + Robotiq 2F-85.

Run this inside the Isaac Lab environment.  It deliberately has no ROS2
imports: ``ros2_bridge_node.py`` runs in the system ROS2 Python process and
forwards the ROS topics over a local TCP connection.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from isaaclab.app import AppLauncher

from franka_robotiq_env.socket_protocol import JsonLineServer


parser = argparse.ArgumentParser(description="Franka + Robotiq 2F-85 TCP controller with a ROS2 bridge.")
parser.add_argument("--bridge-host", default="127.0.0.1", help="Local TCP host for the external ROS2 bridge.")
parser.add_argument("--bridge-port", type=int, default=5557, help="Local TCP port for the external ROS2 bridge.")
parser.add_argument("--publish-hz", type=float, default=50.0, help="State publication frequency.")
parser.add_argument(
    "--tcp-offset-z",
    type=float,
    default=0.165,
    help="panda_hand to fingertip-centre TCP offset in metres; verify visually before hardware use.",
)
parser.add_argument("--builtin-circle", action="store_true", help="Move a small circle without ROS2 for IK smoke testing.")
parser.add_argument("--record-video", type=Path, help="Optional local MP4 path for an off-screen validation recording.")
parser.add_argument("--record-fps", type=float, default=20.0, help="Frame rate when --record-video is enabled.")
parser.add_argument(
    "--record-frames",
    type=int,
    default=0,
    help="Stop after this many recorded frames (0 keeps recording until interrupted).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms
from isaaclab_assets.robots.franka import FRANKA_ROBOTIQ_GRIPPER_CFG


GRIPPER_MAX_WIDTH_M = 0.085
# The USD's motor joint is 0 rad open and approximately 0.8 rad closed.  This
# mapping is an intentionally isolated calibration parameter, not a geometric claim.
GRIPPER_CLOSED_JOINT_RAD = 0.80


@configclass
class FrankaRobotiqSceneCfg(InteractiveSceneCfg):
    """One tabletop robot, a physical 5 cm cube, and no training-specific assets."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.4, 1.0, 0.10),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.28, 0.20)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, 0.0, -0.05)),
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                max_depenetration_velocity=1.0, solver_position_iteration_count=16
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.10),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.7),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.20, 0.80)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.0, 0.025)),
    )
    robot = FRANKA_ROBOTIQ_GRIPPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    def __post_init__(self):
        self.robot.init_state.pos = (0.0, 0.0, 0.0)


def _as_list(tensor: torch.Tensor) -> list[float]:
    return [float(value) for value in tensor.detach().cpu().flatten()]


class FrankaRobotiqController:
    """Maps absolute base-frame TCP goals and metres of width to Isaac actions."""

    def __init__(self, sim: sim_utils.SimulationContext, scene: InteractiveScene, tcp_offset_z: float):
        self.sim = sim
        self.scene = scene
        self.robot = scene["robot"]
        self.cube = scene["cube"]
        self.arm_cfg = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
        self.arm_cfg.resolve(scene)
        if len(self.arm_cfg.body_ids) != 1:
            raise RuntimeError(f"Expected exactly one panda_hand body, got {self.arm_cfg.body_ids}.")
        self.ee_jacobi_idx = self.arm_cfg.body_ids[0] - 1 if self.robot.is_fixed_base else self.arm_cfg.body_ids[0]
        self.gripper_joint_ids = self.robot.find_joints("finger_joint")[0]
        if len(self.gripper_joint_ids) != 1:
            raise RuntimeError(f"Expected one Robotiq drive joint, got {self.gripper_joint_ids}.")
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": 0.001}),
            num_envs=scene.num_envs,
            device=sim.device,
        )
        self.tcp_offset = torch.tensor([[0.0, 0.0, tcp_offset_z]], device=sim.device)
        self.identity_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
        self.tcp_command: torch.Tensor | None = None
        self.gripper_width_m = GRIPPER_MAX_WIDTH_M

    def reset(self) -> None:
        joint_pos = self.robot.data.default_joint_pos.clone()
        joint_vel = self.robot.data.default_joint_vel.clone()
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel)
        self.robot.reset()
        self.scene.update(self.sim.get_physics_dt())
        self.ik.reset()
        self.tcp_command = self.tcp_pose_base()
        self.ik.set_command(self._hand_command_from_tcp(self.tcp_command))
        self.set_gripper_width(GRIPPER_MAX_WIDTH_M)

    def set_tcp_target(self, position: list[float], orientation_wxyz: list[float]) -> None:
        if len(position) != 3 or len(orientation_wxyz) != 4:
            raise ValueError("TCP target requires position[3] and orientation_wxyz[4].")
        target = torch.tensor([position + orientation_wxyz], dtype=torch.float32, device=self.sim.device)
        target[:, 3:7] = target[:, 3:7] / torch.linalg.vector_norm(target[:, 3:7], dim=1, keepdim=True)
        self.tcp_command = target

    def set_gripper_width(self, width_m: float) -> None:
        self.gripper_width_m = max(0.0, min(GRIPPER_MAX_WIDTH_M, float(width_m)))

    def step(self) -> None:
        if self.tcp_command is None:
            self.tcp_command = self.tcp_pose_base()
        hand_pos_b, hand_quat_b = self.hand_pose_base()
        self.ik.set_command(self._hand_command_from_tcp(self.tcp_command))
        jacobian = self.robot.root_physx_view.get_jacobians()[:, self.ee_jacobi_idx, :, self.arm_cfg.joint_ids]
        joint_pos = self.robot.data.joint_pos[:, self.arm_cfg.joint_ids]
        arm_target = self.ik.compute(hand_pos_b, hand_quat_b, jacobian, joint_pos)
        arm_limits = self.robot.data.soft_joint_pos_limits[:, self.arm_cfg.joint_ids]
        arm_target = torch.clamp(arm_target, arm_limits[..., 0], arm_limits[..., 1])
        self.robot.set_joint_position_target(arm_target, joint_ids=self.arm_cfg.joint_ids)
        closed_fraction = 1.0 - self.gripper_width_m / GRIPPER_MAX_WIDTH_M
        gripper_target = torch.full(
            (self.scene.num_envs, 1), closed_fraction * GRIPPER_CLOSED_JOINT_RAD, device=self.sim.device
        )
        self.robot.set_joint_position_target(gripper_target, joint_ids=self.gripper_joint_ids)

    def hand_pose_base(self) -> tuple[torch.Tensor, torch.Tensor]:
        hand_pose_w = self.robot.data.body_pose_w[:, self.arm_cfg.body_ids[0]]
        return subtract_frame_transforms(
            self.robot.data.root_pose_w[:, 0:3],
            self.robot.data.root_pose_w[:, 3:7],
            hand_pose_w[:, 0:3],
            hand_pose_w[:, 3:7],
        )

    def tcp_pose_base(self) -> torch.Tensor:
        hand_pos_b, hand_quat_b = self.hand_pose_base()
        tcp_pos_b, tcp_quat_b = combine_frame_transforms(hand_pos_b, hand_quat_b, self.tcp_offset, self.identity_quat)
        return torch.cat((tcp_pos_b, tcp_quat_b), dim=1)

    def _hand_command_from_tcp(self, tcp_command: torch.Tensor) -> torch.Tensor:
        # T_base_hand = T_base_tcp * inverse(T_hand_tcp).  The offset has identity rotation.
        hand_pos, hand_quat = combine_frame_transforms(
            tcp_command[:, 0:3], tcp_command[:, 3:7], -self.tcp_offset, self.identity_quat
        )
        return torch.cat((hand_pos, hand_quat), dim=1)

    def state_message(self) -> dict:
        tcp = self.tcp_pose_base()[0]
        cube_pose = self.cube.data.root_pose_w[0]
        gripper_joint = float(self.robot.data.joint_pos[0, self.gripper_joint_ids[0]])
        measured_width = GRIPPER_MAX_WIDTH_M * max(0.0, min(1.0, 1.0 - gripper_joint / GRIPPER_CLOSED_JOINT_RAD))
        return {
            "type": "state",
            "stamp_ns": time.time_ns(),
            "tcp_pose": {"position": _as_list(tcp[:3]), "orientation_wxyz": _as_list(tcp[3:7])},
            "joint_names": list(self.robot.joint_names),
            "joint_position": _as_list(self.robot.data.joint_pos[0]),
            "joint_velocity": _as_list(self.robot.data.joint_vel[0]),
            "gripper_width_m": measured_width,
            "object_pose_world": {"position": _as_list(cube_pose[:3]), "orientation_wxyz": _as_list(cube_pose[3:7])},
        }


def _apply_messages(controller: FrankaRobotiqController, messages: list[dict]) -> None:
    for message in messages:
        try:
            if message.get("type") == "tcp_target":
                controller.set_tcp_target(message["position"], message["orientation_wxyz"])
            elif message.get("type") == "gripper_command":
                controller.set_gripper_width(message["width_m"])
            else:
                print(f"[WARN] Ignoring unknown bridge message: {message.get('type')}")
        except (KeyError, TypeError, ValueError) as error:
            print(f"[WARN] Ignoring invalid bridge message {message}: {error}")


def _circle_target(now_s: float) -> tuple[list[float], list[float]]:
    return [0.48, 0.08 * math.cos(0.6 * now_s), 0.34 + 0.04 * math.sin(0.6 * now_s)], [0.0, 1.0, 0.0, 0.0]


def _recording_camera_cfg() -> CameraCfg:
    """A fixed table view used only for saved, off-screen validation videos."""
    return CameraCfg(
        prim_path="/World/RecordingCamera",
        update_period=0.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        ),
        # Fixed oblique view of the robot, tabletop, and cube.  Quaternion is in ROS camera convention.
        offset=CameraCfg.OffsetCfg(
            pos=(1.4, 1.8, 1.2), rot=(-0.1393, 0.2025, 0.8185, -0.5192), convention="ros"
        ),
    )


def main() -> None:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device=args_cli.device))
    sim.set_camera_view([1.6, 1.2, 1.1], [0.35, 0.0, 0.15])
    scene_cfg = FrankaRobotiqSceneCfg(num_envs=1, env_spacing=2.0)
    if args_cli.record_video is not None:
        if args_cli.record_fps <= 0:
            raise ValueError("--record-fps must be positive.")
        if args_cli.record_frames < 0:
            raise ValueError("--record-frames cannot be negative.")
        scene_cfg.recording_camera = _recording_camera_cfg()
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    controller = FrankaRobotiqController(sim, scene, args_cli.tcp_offset_z)
    controller.reset()
    bridge = JsonLineServer(args_cli.bridge_host, args_cli.bridge_port)
    publish_every = max(1, round(1.0 / (sim.get_physics_dt() * args_cli.publish_hz)))
    recorder = None
    record_every = 1
    recorded_frames = 0
    if args_cli.record_video is not None:
        import imageio.v2 as imageio

        args_cli.record_video.parent.mkdir(parents=True, exist_ok=True)
        recorder = imageio.get_writer(args_cli.record_video, fps=args_cli.record_fps, macro_block_size=1)
        record_every = max(1, round(1.0 / (sim.get_physics_dt() * args_cli.record_fps)))
        print(f"[INFO] recording local video to {args_cli.record_video} at {args_cli.record_fps:g} fps")
    print("[INFO] WP1 scene ready")
    print(f"[INFO] robot bodies: {controller.robot.body_names}")
    print(f"[INFO] robot joints: {controller.robot.joint_names}")
    print(f"[INFO] TCP offset: {args_cli.tcp_offset_z:.3f} m along panda_hand +Z")
    print(f"[INFO] waiting for ROS2 TCP bridge at {args_cli.bridge_host}:{args_cli.bridge_port}")
    step_count = 0
    try:
        while simulation_app.is_running():
            _apply_messages(controller, bridge.poll())
            if args_cli.builtin_circle:
                position, orientation = _circle_target(time.monotonic())
                controller.set_tcp_target(position, orientation)
            controller.step()
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())
            step_count += 1
            if recorder is not None and step_count % record_every == 0:
                frame = scene["recording_camera"].data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
                recorder.append_data(frame)
                recorded_frames += 1
                if args_cli.record_frames and recorded_frames >= args_cli.record_frames:
                    print(f"[INFO] recorded {recorded_frames} frames; ending validation run")
                    break
            if step_count % publish_every == 0:
                bridge.send(controller.state_message())
    finally:
        if recorder is not None:
            recorder.close()
        bridge.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
