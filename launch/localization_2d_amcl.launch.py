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
    ekf_cfg = os.path.join(pkg_share, "config", "ekf_robot_localization.yaml")
    p2l_cfg = os.path.join(pkg_share, "config", "pointcloud_to_laserscan.yaml")
    amcl_cfg = os.path.join(pkg_share, "config", "amcl_localization.yaml")
    rviz_cfg = os.path.join(pkg_share, "rviz", "go2_slam.rviz")

    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    use_rviz = LaunchConfiguration("use_rviz")
    map_yaml = ParameterValue(LaunchConfiguration("map_yaml"), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("map_yaml", default_value="/ros2_ws/maps/go2_room/map_2d.yaml"),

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

        Node(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            output="screen",
            parameters=[amcl_cfg, {"use_sim_time": use_sim_time, "yaml_filename": map_yaml}],
        ),

        Node(
            package="nav2_amcl",
            executable="amcl",
            name="amcl",
            output="screen",
            parameters=[amcl_cfg, {"use_sim_time": use_sim_time}],
        ),

        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_localization",
            output="screen",
            parameters=[amcl_cfg, {"use_sim_time": use_sim_time}],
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
