#!/usr/bin/env python3
"""Benchmark per-frame localization latency and log detailed metrics to CSV."""

import argparse
import csv
import math
import os
import statistics
import time
from typing import Optional

from geometry_msgs.msg import PoseWithCovarianceStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Float64

try:
    import psutil
except ImportError:
    psutil = None


def quat_to_yaw_deg(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


class LocalizationBenchmarkNode(Node):
    def __init__(self, output_csv: str, mode: str) -> None:
        super().__init__("localization_benchmark")
        self.output_csv = output_csv
        self.mode = mode

        self.last_cloud_wall_ns: Optional[int] = None
        self.last_algo_latency_ms: Optional[float] = None
        self.frame_idx = 0

        self.algo_latencies = []
        self.e2e_latencies = []

        os.makedirs(os.path.dirname(os.path.abspath(self.output_csv)), exist_ok=True)
        self.csv_file = open(self.output_csv, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            "frame_idx",
            "mode",
            "ros_stamp_sec",
            "algo_latency_ms",
            "e2e_latency_ms",
            "pos_x",
            "pos_y",
            "pos_z",
            "yaw_deg",
            "sys_cpu_pct",
            "proc_rss_mb",
        ])

        self.proc = psutil.Process(os.getpid()) if psutil else None

        if mode == "ndt":
            self.create_subscription(
                PointCloud2, "/go2/cloud_deskewed_base", self._on_input_frame, 20
            )
            self.create_subscription(
                Float64, "/localization/latency_ms", self._on_algo_latency, 50
            )
            self.create_subscription(
                PoseWithCovarianceStamped, "/localization/pose", self._on_pose, 20
            )
        else:
            self.create_subscription(
                LaserScan, "/scan", self._on_input_frame, qos_profile_sensor_data
            )
            self.create_subscription(
                PoseWithCovarianceStamped, "/amcl_pose", self._on_pose, 20
            )

        self.get_logger().info(
            f"Benchmark started (mode={mode}), logging per-frame latencies to {self.output_csv}"
        )

    def _on_input_frame(self, _msg) -> None:
        self.last_cloud_wall_ns = time.perf_counter_ns()

    def _on_algo_latency(self, msg: Float64) -> None:
        self.last_algo_latency_ms = float(msg.data)

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        now_ns = time.perf_counter_ns()
        if self.last_cloud_wall_ns is None:
            return
        e2e_ms = (now_ns - self.last_cloud_wall_ns) * 1e-6
        algo_ms = (
            self.last_algo_latency_ms
            if (self.mode == "ndt" and self.last_algo_latency_ms is not None)
            else e2e_ms
        )
        self.last_cloud_wall_ns = None

        # Discard outliers caused by startup buffer warm-up (> 2000 ms)
        if e2e_ms > 2000.0:
            return

        self.frame_idx += 1
        self.algo_latencies.append(algo_ms)
        self.e2e_latencies.append(e2e_ms)

        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw_deg = quat_to_yaw_deg(q.x, q.y, q.z, q.w)

        cpu_pct = psutil.cpu_percent(interval=None) if psutil else -1.0
        rss_mb = (
            self.proc.memory_info().rss / (1024.0 * 1024.0) if self.proc else -1.0
        )

        self.writer.writerow([
            self.frame_idx,
            self.mode,
            f"{stamp_sec:.6f}",
            f"{algo_ms:.3f}",
            f"{e2e_ms:.3f}",
            f"{p.x:.4f}",
            f"{p.y:.4f}",
            f"{p.z:.4f}",
            f"{yaw_deg:.2f}",
            f"{cpu_pct:.1f}",
            f"{rss_mb:.1f}",
        ])

        if self.frame_idx % 50 == 0:
            self.csv_file.flush()
            self.get_logger().info(
                f"Frame {self.frame_idx}: algo={algo_ms:.2f} ms, e2e={e2e_ms:.2f} ms"
            )

    def summarize_and_close(self) -> None:
        self.csv_file.flush()
        self.csv_file.close()
        if not self.algo_latencies:
            print("No localization frames recorded.")
            return
        sorted_algo = sorted(self.algo_latencies)
        sorted_e2e = sorted(self.e2e_latencies)
        n = len(sorted_algo)
        p95_algo = sorted_algo[min(n - 1, int(0.95 * n))]
        p99_algo = sorted_algo[min(n - 1, int(0.99 * n))]
        p95_e2e = sorted_e2e[min(n - 1, int(0.95 * n))]

        # Unitree L1 scan period at ~13.9 Hz is ~71.9 ms
        budget_ms = 1000.0 / 13.95
        within_rt = sum(1 for x in self.algo_latencies if x <= budget_ms) * 100.0 / n

        print("\n=== Localization Timing Benchmark Summary ===")
        print(f"Mode           : {self.mode}")
        print(f"Frames logged  : {n}")
        print(f"CSV file       : {self.output_csv}")
        print(
            f"Algo latency   : mean={statistics.mean(sorted_algo):.2f} ms | "
            f"median={statistics.median(sorted_algo):.2f} ms | "
            f"p95={p95_algo:.2f} ms | p99={p99_algo:.2f} ms | max={max(sorted_algo):.2f} ms"
        )
        print(
            f"E2E latency    : mean={statistics.mean(sorted_e2e):.2f} ms | "
            f"median={statistics.median(sorted_e2e):.2f} ms | p95={p95_e2e:.2f} ms"
        )
        print(f"Real-time <= {budget_ms:.1f} ms (14 Hz budget): {within_rt:.1f}% frames")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark localization latency to CSV.")
    parser.add_argument(
        "--output",
        default="/ros2_ws/maps/go2_room/localization_benchmark.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--mode",
        choices=["ndt", "amcl"],
        default="ndt",
        help="Localization pipeline mode (ndt or amcl)",
    )
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = LocalizationBenchmarkNode(args.output, args.mode)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.summarize_and_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
