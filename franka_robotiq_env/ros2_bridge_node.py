"""ROS2 Rolling process for the Franka-Robotiq Isaac Lab TCP control server.

Run this with system Python after ``source /opt/ros/rolling/setup.bash``.
"""

from __future__ import annotations

import argparse
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32

from franka_robotiq_env.socket_protocol import JsonLineClient


def _ros_stamp(node: Node):
    return node.get_clock().now().to_msg()


class Ros2TcpBridge(Node):
    """Translate the project ROS2 interface to/from the isolated Isaac process."""

    def __init__(self, host: str, port: int):
        super().__init__("franka_robotiq_isaac_bridge")
        self.client = JsonLineClient(host, port)
        self.pending: list[dict] = []
        self.create_subscription(PoseStamped, "/tcp_target", self._on_tcp_target, 10)
        self.create_subscription(Float32, "/gripper_cmd", self._on_gripper_command, 10)
        self.tcp_pub = self.create_publisher(PoseStamped, "/tcp_pose", 10)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.gripper_pub = self.create_publisher(Float32, "/gripper_state", 10)
        self.object_pub = self.create_publisher(PoseStamped, "/object_pose", 10)
        self.create_timer(0.01, self._pump)  # 100 Hz polling; Isaac publishes state at 50 Hz.
        self._last_connect_log_ns = 0

    def _on_tcp_target(self, msg: PoseStamped) -> None:
        if msg.header.frame_id not in ("", "base", "base_link"):
            self.get_logger().warning("/tcp_target is interpreted in base_link; received frame '%s'." % msg.header.frame_id)
        self.pending.append(
            {
                "type": "tcp_target",
                "position": [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
                "orientation_wxyz": [
                    msg.pose.orientation.w,
                    msg.pose.orientation.x,
                    msg.pose.orientation.y,
                    msg.pose.orientation.z,
                ],
            }
        )

    def _on_gripper_command(self, msg: Float32) -> None:
        self.pending.append({"type": "gripper_command", "width_m": float(msg.data)})

    def _pump(self) -> None:
        if not self.client.connected and not self.client.connect():
            now = time.time_ns()
            if now - self._last_connect_log_ns > 5_000_000_000:
                self.get_logger().info("Waiting for Isaac Lab TCP server...")
                self._last_connect_log_ns = now
            return
        while self.pending:
            if not self.client.send(self.pending[0]):
                return
            self.pending.pop(0)
        for message in self.client.poll():
            if message.get("type") == "state":
                self._publish_state(message)

    def _publish_state(self, state: dict) -> None:
        tcp = PoseStamped()
        tcp.header.stamp = _ros_stamp(self)
        tcp.header.frame_id = "base_link"
        tcp.pose.position.x, tcp.pose.position.y, tcp.pose.position.z = state["tcp_pose"]["position"]
        qw, qx, qy, qz = state["tcp_pose"]["orientation_wxyz"]
        tcp.pose.orientation.w, tcp.pose.orientation.x, tcp.pose.orientation.y, tcp.pose.orientation.z = qw, qx, qy, qz
        self.tcp_pub.publish(tcp)

        joints = JointState()
        joints.header.stamp = tcp.header.stamp
        joints.name = state["joint_names"]
        joints.position = state["joint_position"]
        joints.velocity = state["joint_velocity"]
        self.joint_pub.publish(joints)
        self.gripper_pub.publish(Float32(data=float(state["gripper_width_m"])))

        obj = PoseStamped()
        obj.header.stamp = tcp.header.stamp
        obj.header.frame_id = "world"
        obj.pose.position.x, obj.pose.position.y, obj.pose.position.z = state["object_pose_world"]["position"]
        qw, qx, qy, qz = state["object_pose_world"]["orientation_wxyz"]
        obj.pose.orientation.w, obj.pose.orientation.x, obj.pose.orientation.y, obj.pose.orientation.z = qw, qx, qy, qz
        self.object_pub.publish(obj)

    def destroy_node(self) -> bool:
        self.client.close()
        return super().destroy_node()


def main() -> None:
    parser = argparse.ArgumentParser(description="ROS2 bridge for franka_robotiq_env.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5557)
    args = parser.parse_args()
    rclpy.init()
    node = Ros2TcpBridge(args.host, args.port)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
