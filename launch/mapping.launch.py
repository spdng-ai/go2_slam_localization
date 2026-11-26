import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("go2_slam_localization")
    pipeline_cfg = os.path.join(pkg_share, "config", "go2_pipeline.yaml")
    p2l_cfg = os.path.join(pkg_share, "config", "pointcloud_to_laserscan.yaml")
    rviz_cfg = os.path.join(pkg_share, "rviz", "go2_slam.rviz")

    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    use_rviz = LaunchConfiguration("use_rviz")
    map_save_dir = ParameterValue(LaunchConfiguration("map_save_dir"), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("map_save_dir", default_value="/ros2_ws/maps/go2_room"),

        Node(
            package="go2_slam_localization",
            executable="sync_calib_node",
            name="sync_calib_node",
            output="screen",
            parameters=[pipeline_cfg, {"use_sim_time": use_sim_time}],
        ),

        Node(
            package="go2_slam_localization",
            executable="lio_iekf_node",
            name="lio_iekf_node",
            output="screen",
            parameters=[pipeline_cfg, {"use_sim_time": use_sim_time}],
        ),

        Node(
            package="go2_slam_localization",
            executable="gtsam_pose_graph_node",
            name="gtsam_pose_graph_node",
            output="screen",
            parameters=[
                pipeline_cfg,
                {
                    "use_sim_time": use_sim_time,
                    "map_save_dir": map_save_dir,
                },
            ],
        ),

        # Optional 2D laser scan projection for live 2D visualization in RViz2
        Node(
            package="pointcloud_to_laserscan",
            executable="pointcloud_to_laserscan_node",
            name="pointcloud_to_laserscan_node",
            output="screen",
            parameters=[p2l_cfg, {"use_sim_time": use_sim_time}],
            remappings=[
                ("cloud_in", "/go2/cloud_window_base"),
                ("scan", "/scan"),
            ],
        ),

        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            condition=IfCondition(use_rviz),
            arguments=["-d", rviz_cfg],
            parameters=[{"use_sim_time": use_sim_time}],
        ),
    ])
