cmake_minimum_required(VERSION 3.8)
project(go2_slam_localization)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(unitree_go REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters io kdtree registration)
find_package(GTSAM REQUIRED)

include_directories(
  include
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
)
add_definitions(${PCL_DEFINITIONS})

set(COMMON_ROS_DEPS
  rclcpp
  std_msgs
  std_srvs
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  tf2
  tf2_ros
  tf2_eigen
  tf2_geometry_msgs
  pcl_conversions
  unitree_go
)

add_executable(sync_calib_node src/sync_calib_node.cpp)
ament_target_dependencies(sync_calib_node ${COMMON_ROS_DEPS})
target_link_libraries(sync_calib_node ${PCL_LIBRARIES})

add_executable(lio_iekf_node src/lio_iekf_node.cpp)
ament_target_dependencies(lio_iekf_node ${COMMON_ROS_DEPS})
target_link_libraries(lio_iekf_node ${PCL_LIBRARIES})

add_executable(gtsam_pose_graph_node src/gtsam_pose_graph_node.cpp)
ament_target_dependencies(gtsam_pose_graph_node ${COMMON_ROS_DEPS})
target_link_libraries(gtsam_pose_graph_node ${PCL_LIBRARIES} gtsam)

add_executable(ndt_localization_node src/ndt_localization_node.cpp)
ament_target_dependencies(ndt_localization_node ${COMMON_ROS_DEPS})
target_link_libraries(ndt_localization_node ${PCL_LIBRARIES})

install(TARGETS
  sync_calib_node
  lio_iekf_node
  gtsam_pose_graph_node
  ndt_localization_node
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/benchmark_localization.py
  scripts/save_trajectory_evo.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  config
  launch
  rviz
  include
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
