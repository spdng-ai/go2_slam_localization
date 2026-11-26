#!/usr/bin/env python3
"""Save ROS 2 Odometry topics to TUM trajectory files for evo_ape / evo_rpe evaluation."""

import argparse
import os
from typing import Dict, TextIO

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node


class TrajectorySaverNode(Node):
    def __init__(self, out_dir: str) -> None:
        super().__init__("trajectory_saver_evo")
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

        topics = {
            "/go2/odom_kinematic": "kinematic_odom.tum",
            "/lio/odom": "lio_iekf.tum",
            "/localization/odom": "localization_ndt.tum",
        }
        self.files: Dict[str, TextIO] = {}
        self.counts: Dict[str, int] = {}

        for topic, fname in topics.items():
            path = os.path.join(self.out_dir, fname)
            self.files[topic] = open(path, "w", encoding="utf-8")
            self.counts[topic] = 0
            self.create_subscription(
                Odometry,
                topic,
                lambda msg, t=topic: self._cb(t, msg),
                50,
            )

        self.get_logger().info(f"Recording TUM trajectories into {self.out_dir}")

    def _cb(self, topic: str, msg: Odometry) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.files[topic].write(
            f"{t:.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} {q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n"
        )
        self.counts[topic] += 1

    def close_all(self) -> None:
        for topic, f in self.files.items():
            f.flush()
            f.close()
            self.get_logger().info(f"Saved {self.counts[topic]} poses for {topic}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Save Odometry streams to TUM files for evo.")
    parser.add_argument("--out-dir", default="/ros2_ws/maps/go2_room/trajectories")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = TrajectorySaverNode(args.out_dir)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close_all()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
