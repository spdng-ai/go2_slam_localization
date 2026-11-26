import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("go2_slam_localization")
    slam_toolbox_dir = get_package_share_directory("slam_toolbox")

    pipeline_cfg = os.path.join(pkg_share, "config", "go2_pipeline.yaml")
    ekf_cfg = os.path.join(pkg_share, "config", "ekf_robot_localization.yaml")
    p2l_cfg = os.path.join(pkg_share, "config", "pointcloud_to_laserscan.yaml")
    slam_cfg = os.path.join(pkg_share, "config", "slam_toolbox_mapping.yaml")
    rviz_cfg = os.path.join(pkg_share, "rviz", "go2_slam.rviz")

    use_sim_time_str = LaunchConfiguration("use_sim_time")
    use_sim_time = ParameterValue(use_sim_time_str, value_type=bool)
    use_rviz = LaunchConfiguration("use_rviz")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="true"),

        Node(
            package="go2_slam_localization",
            executable="sync_calib_node",
            name="sync_calib_node",
            output="screen",
            parameters=[pipeline_cfg, {"use_sim_time": use_sim_time}],
        ),

        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            output="screen",
            parameters=[ekf_cfg, {"use_sim_time": use_sim_time}],
        ),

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

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(slam_toolbox_dir, "launch", "online_async_launch.py")
            ),
            launch_arguments={
                "use_sim_time": use_sim_time_str,
                "slam_params_file": slam_cfg,
            }.items(),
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
