import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("go2_slam_localization")
    pipeline_cfg = os.path.join(pkg_share, "config", "go2_pipeline.yaml")
    p2l_cfg = os.path.join(pkg_share, "config", "pointcloud_to_laserscan.yaml")
    amcl_cfg = os.path.join(pkg_share, "config", "amcl_localization.yaml")
    rviz_cfg = os.path.join(pkg_share, "rviz", "go2_slam.rviz")

    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    use_rviz = LaunchConfiguration("use_rviz")
    map_dir = LaunchConfiguration("map_dir")
    enable_map_2d_overlay = LaunchConfiguration("enable_map_2d_overlay")

    map_pcd_path = ParameterValue(PathJoinSubstitution([map_dir, "map_3d.pcd"]), value_type=str)
    sc_db_path = ParameterValue(PathJoinSubstitution([map_dir, "keyframes_sc.txt"]), value_type=str)
    map_2d_yaml = ParameterValue(PathJoinSubstitution([map_dir, "map_2d.yaml"]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("map_dir", default_value="/ros2_ws/maps/go2_room"),
        DeclareLaunchArgument("enable_map_2d_overlay", default_value="true"),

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
            executable="ndt_localization_node",
            name="ndt_localization_node",
            output="screen",
            parameters=[
                pipeline_cfg,
                {
                    "use_sim_time": use_sim_time,
                    "map_pcd_path": map_pcd_path,
                    "scan_context_db_path": sc_db_path,
                },
            ],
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

        # Publish the saved 2D occupancy grid on /map for simultaneous 2D+3D visualization
        Node(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            output="screen",
            condition=IfCondition(enable_map_2d_overlay),
            parameters=[amcl_cfg, {"use_sim_time": use_sim_time, "yaml_filename": map_2d_yaml}],
        ),

        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_map_overlay",
            output="screen",
            condition=IfCondition(enable_map_2d_overlay),
            parameters=[
                {
                    "use_sim_time": use_sim_time,
                    "autostart": True,
                    "node_names": ["map_server"],
                }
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
