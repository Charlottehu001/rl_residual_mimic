"""Publish a 50 Hz circular TCP target and gripper width over the WP1 ROS2 API."""

from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float32


class CircleDemo(Node):
    def __init__(self):
        super().__init__("franka_robotiq_circle_demo")
        self.pose_pub = self.create_publisher(PoseStamped, "/tcp_target", 10)
        self.gripper_pub = self.create_publisher(Float32, "/gripper_cmd", 10)
        self.started_s = time.monotonic()
        self.create_timer(0.02, self._tick)

    def _tick(self) -> None:
        elapsed_s = time.monotonic() - self.started_s
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = "base_link"
        pose.pose.position.x = 0.48
        pose.pose.position.y = 0.08 * math.cos(0.6 * elapsed_s)
        pose.pose.position.z = 0.34 + 0.04 * math.sin(0.6 * elapsed_s)
        # Quaternion x=1 is the usual downward Franka tool orientation in this scene.
        pose.pose.orientation.x = 1.0
        self.pose_pub.publish(pose)
        self.gripper_pub.publish(Float32(data=0.085 if int(elapsed_s) % 4 < 2 else 0.035))


def main() -> None:
    rclpy.init()
    node = CircleDemo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
