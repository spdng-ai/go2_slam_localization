#include "go2_slam_localization/scan_context.hpp"

#include <Eigen/Dense>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <visualization_msgs/msg/marker_array.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace go2_slam {

using gtsam::symbol_shorthand::X;
using PointT = pcl::PointXYZI;

struct VoxelKey {
  int32_t x, y, z;
  bool operator==(const VoxelKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct VoxelKeyHash {
  size_t operator()(const VoxelKey& k) const {
    uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL ^
                 static_cast<uint64_t>(k.y) * 19349663ULL ^
                 static_cast<uint64_t>(k.z) * 83492791ULL;
    return static_cast<size_t>(h);
  }
};

struct DynVoxelStats {
  uint32_t occ_count = 0;
  uint32_t free_count = 0;
};

struct Keyframe {
  int id = 0;
  double stamp = 0.0;
  Eigen::Isometry3d odom_pose = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d map_pose = Eigen::Isometry3d::Identity();
  pcl::PointCloud<PointT>::Ptr cloud_base;
  Eigen::MatrixXf sc_desc;
};

inline gtsam::Pose3 eigenToGtsam(const Eigen::Isometry3d& T) {
  return gtsam::Pose3(gtsam::Rot3(T.linear()), gtsam::Point3(T.translation()));
}

inline Eigen::Isometry3d gtsamToEigen(const gtsam::Pose3& p) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = p.rotation().matrix();
  T.translation() = p.translation();
  return T;
}

/**
 * @brief GTSAM ISAM2 Pose-Graph Optimizer + Scan Context + 3D ICP Loop Closure
 *        + Ray-Clearing Dynamic Human Filter + 3D PCD & 2D Occupancy Grid Exporter.
 */
class GtsamPoseGraphNode : public rclcpp::Node {
public:
  GtsamPoseGraphNode() : Node("gtsam_pose_graph_node") {
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/lio/odom");
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/go2/cloud_deskewed_base");
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    publish_tf_ = declare_parameter<bool>("publish_tf", true);

    kf_dist_thresh_ = declare_parameter<double>("keyframe_dist_thresh", 0.35);
    kf_angle_thresh_rad_ = declare_parameter<double>("keyframe_angle_thresh_deg", 12.0) * M_PI / 180.0;

    int sc_rings = declare_parameter<int>("sc_num_rings", 20);
    int sc_sectors = declare_parameter<int>("sc_num_sectors", 60);
    double sc_min_r = declare_parameter<double>("sc_min_radius", 0.4);
    double sc_max_r = declare_parameter<double>("sc_max_radius", 15.0);
    sc_dist_thresh_ = declare_parameter<double>("sc_dist_thresh", 0.32);
    loop_exclude_recent_kf_ = declare_parameter<int>("loop_exclude_recent_kf", 20);
    loop_search_submap_radius_ = declare_parameter<int>("loop_search_submap_radius", 5);
    icp_max_corr_dist_ = declare_parameter<double>("icp_max_corr_dist", 0.6);
    icp_fitness_thresh_ = declare_parameter<double>("icp_fitness_thresh", 0.18);
    loop_cooldown_kf_ = declare_parameter<int>("loop_closure_cooldown_kf", 5);

    map_voxel_size_ = declare_parameter<double>("map_voxel_size", 0.08);
    dyn_ray_voxel_size_ = declare_parameter<double>("dynamic_ray_voxel_size", 0.12);
    min_static_hits_ = declare_parameter<int>("min_static_hits", 2);
    min_static_occ_ratio_ = declare_parameter<double>("min_static_occupancy_ratio", 0.42);
    enable_sor_filter_ = declare_parameter<bool>("enable_sor_filter", true);

    grid_resolution_ = declare_parameter<double>("grid_resolution", 0.05);
    grid_z_min_ = declare_parameter<double>("grid_z_min", 0.12);
    grid_z_max_ = declare_parameter<double>("grid_z_max", 1.45);
    grid_free_raytrace_ = declare_parameter<bool>("grid_free_space_raytrace", true);

    map_save_dir_ = declare_parameter<std::string>("map_save_dir", "/ros2_ws/maps/go2_room");
    save_on_shutdown_ = declare_parameter<bool>("save_on_shutdown", true);

    sc_mgr_ = std::make_unique<ScanContextManager>(sc_rings, sc_sectors, sc_min_r, sc_max_r, 0.5);

    gtsam::ISAM2Params isam_params;
    isam_params.relinearizeThreshold = 0.05;
    isam_params.relinearizeSkip = 1;
    isam_ = std::make_unique<gtsam::ISAM2>(isam_params);

    tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    auto latched_qos = rclcpp::QoS(1).transient_local().reliable();
    pub_map_3d_ = create_publisher<sensor_msgs::msg::PointCloud2>("/slam/map_3d", latched_qos);
    pub_grid_2d_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/map", latched_qos);
    pub_path_ = create_publisher<nav_msgs::msg::Path>("/slam/path", 10);
    pub_loop_markers_ = create_publisher<visualization_msgs::msg::MarkerArray>("/slam/loop_closures", 10);

    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, rclcpp::QoS(50).reliable(),
        std::bind(&GtsamPoseGraphNode::odomCallback, this, std::placeholders::_1));
    sub_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, rclcpp::QoS(20).reliable(),
        std::bind(&GtsamPoseGraphNode::cloudCallback, this, std::placeholders::_1));

    srv_save_ = create_service<std_srvs::srv::Trigger>(
        "/slam/save_map",
        std::bind(&GtsamPoseGraphNode::saveMapService, this, std::placeholders::_1, std::placeholders::_2));

    map_timer_ = create_wall_timer(std::chrono::seconds(2),
                                   std::bind(&GtsamPoseGraphNode::publishMapsTimer, this));

    RCLCPP_INFO(get_logger(), "GtsamPoseGraphNode ready. Maps will save to %s", map_save_dir_.c_str());
  }

  ~GtsamPoseGraphNode() override {
    if (save_on_shutdown_ && !keyframes_.empty()) {
      std::lock_guard<std::mutex> lk(mtx_);
      saveAllArtifacts(map_save_dir_);
    }
  }

private:
  void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    latest_odom_stamp_ = msg->header.stamp;
    latest_odom_ = Eigen::Isometry3d::Identity();
    latest_odom_.translation() =
        Eigen::Vector3d(msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z);
    Eigen::Quaterniond q(msg->pose.pose.orientation.w, msg->pose.pose.orientation.x,
                         msg->pose.pose.orientation.y, msg->pose.pose.orientation.z);
    if (q.norm() > 0.5) {
      q.normalize();
      latest_odom_.linear() = q.toRotationMatrix();
    }
    has_odom_ = true;

    if (publish_tf_) {
      geometry_msgs::msg::TransformStamped ts;
      ts.header.stamp = msg->header.stamp;
      ts.header.frame_id = map_frame_;
      ts.child_frame_id = odom_frame_;
      ts.transform.translation.x = T_map_odom_.translation().x();
      ts.transform.translation.y = T_map_odom_.translation().y();
      ts.transform.translation.z = T_map_odom_.translation().z();
      Eigen::Quaterniond qmo(T_map_odom_.linear());
      qmo.normalize();
      ts.transform.rotation.x = qmo.x();
      ts.transform.rotation.y = qmo.y();
      ts.transform.rotation.z = qmo.z();
      ts.transform.rotation.w = qmo.w();
      tf_broadcaster_->sendTransform(ts);
    }
  }

  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!has_odom_) {
      return;
    }
    pcl::PointCloud<PointT>::Ptr scan(new pcl::PointCloud<PointT>());
    pcl::fromROSMsg(*msg, *scan);
    if (scan->empty()) {
      return;
    }

    // Keep short buffer of 2 recent scans to enrich Scan Context & ICP density
    recent_scans_.push_back({latest_odom_, scan});
    while (recent_scans_.size() > 2) {
      recent_scans_.pop_front();
    }

    bool take_kf = keyframes_.empty();
    if (!take_kf) {
      const Eigen::Isometry3d delta = keyframes_.back().odom_pose.inverse() * latest_odom_;
      const double dist = delta.translation().norm();
      const double ang = Eigen::AngleAxisd(delta.linear()).angle();
      if (dist >= kf_dist_thresh_ || ang >= kf_angle_thresh_rad_) {
        take_kf = true;
      }
    }
    if (!take_kf) {
      return;
    }

    // Build enriched keyframe cloud in current base_link
    pcl::PointCloud<PointT>::Ptr kf_cloud(new pcl::PointCloud<PointT>());
    const Eigen::Isometry3d T_cur_inv = latest_odom_.inverse();
    for (const auto& s : recent_scans_) {
      const Eigen::Isometry3f T_rel = (T_cur_inv * s.first).cast<float>();
      for (const auto& pt : s.second->points) {
        Eigen::Vector3f p = T_rel * Eigen::Vector3f(pt.x, pt.y, pt.z);
        PointT np;
        np.x = p.x();
        np.y = p.y();
        np.z = p.z();
        np.intensity = pt.intensity;
        kf_cloud->push_back(np);
      }
    }

    pcl::PointCloud<PointT>::Ptr kf_ds(new pcl::PointCloud<PointT>());
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(static_cast<float>(map_voxel_size_), static_cast<float>(map_voxel_size_),
                   static_cast<float>(map_voxel_size_));
    vg.setInputCloud(kf_cloud);
    vg.filter(*kf_ds);

    const int kf_id = static_cast<int>(keyframes_.size());
    Keyframe kf;
    kf.id = kf_id;
    kf.stamp = rclcpp::Time(msg->header.stamp).seconds();
    kf.odom_pose = latest_odom_;
    kf.map_pose = T_map_odom_ * latest_odom_;
    kf.cloud_base = kf_ds;
    kf.sc_desc = sc_mgr_->makeDescriptor(*kf_ds);

    // Add GTSAM factor
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_vals;
    if (kf_id == 0) {
      auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
          (gtsam::Vector(6) << 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3).finished());
      new_factors.add(gtsam::PriorFactor<gtsam::Pose3>(X(0), eigenToGtsam(kf.map_pose), prior_noise));
      new_vals.insert(X(0), eigenToGtsam(kf.map_pose));
    } else {
      const Eigen::Isometry3d rel_odom = keyframes_.back().odom_pose.inverse() * kf.odom_pose;
      auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(
          (gtsam::Vector(6) << 0.03, 0.03, 0.04, 0.05, 0.05, 0.05).finished());
      new_factors.add(gtsam::BetweenFactor<gtsam::Pose3>(
          X(kf_id - 1), X(kf_id), eigenToGtsam(rel_odom), odom_noise));
      new_vals.insert(X(kf_id), eigenToGtsam(kf.map_pose));
    }

    keyframes_.push_back(kf);
    sc_mgr_->addKeyframe(kf_id, kf.stamp, kf.map_pose.matrix().cast<float>(), kf.sc_desc);

    bool loop_added = false;
    if (kf_id - last_loop_kf_ >= loop_cooldown_kf_) {
      loop_added = tryLoopClosure(kf_id, new_factors);
    }

    isam_->update(new_factors, new_vals);
    if (loop_added) {
      isam_->update();
    }
    const gtsam::Values est = isam_->calculateEstimate();
    for (int i = 0; i <= kf_id; ++i) {
      keyframes_[i].map_pose = gtsamToEigen(est.at<gtsam::Pose3>(X(i)));
    }
    T_map_odom_ = keyframes_.back().map_pose * keyframes_.back().odom_pose.inverse();

    publishPath(msg->header.stamp);
    if (loop_added) {
      publishLoopMarkers(msg->header.stamp);
    }
  }

  bool tryLoopClosure(int cur_id, gtsam::NonlinearFactorGraph& new_factors) {
    const auto matches = sc_mgr_->queryTopK(keyframes_[cur_id].sc_desc, loop_exclude_recent_kf_, 10, 2);
    for (const auto& m : matches) {
      if (m.distance > sc_dist_thresh_) {
        continue;
      }
      const int cand_id = m.keyframe_id;
      // Build local submap around candidate keyframe in candidate frame
      pcl::PointCloud<PointT>::Ptr cand_submap(new pcl::PointCloud<PointT>());
      const Eigen::Isometry3d T_cand_inv = keyframes_[cand_id].map_pose.inverse();
      const int s_min = std::max(0, cand_id - loop_search_submap_radius_);
      const int s_max = std::min(cur_id - 1, cand_id + loop_search_submap_radius_);
      for (int j = s_min; j <= s_max; ++j) {
        const Eigen::Isometry3f T_rel = (T_cand_inv * keyframes_[j].map_pose).cast<float>();
        for (const auto& pt : keyframes_[j].cloud_base->points) {
          Eigen::Vector3f p = T_rel * Eigen::Vector3f(pt.x, pt.y, pt.z);
          PointT np;
          np.x = p.x();
          np.y = p.y();
          np.z = p.z();
          np.intensity = pt.intensity;
          cand_submap->push_back(np);
        }
      }

      // Initial guess T_cand_cur from current poses (fallback to SC yaw if far)
      Eigen::Isometry3d T_init = keyframes_[cand_id].map_pose.inverse() * keyframes_[cur_id].map_pose;
      if (T_init.translation().norm() > 6.0) {
        T_init.setIdentity();
        T_init.linear() = Eigen::AngleAxisd(-m.yaw_diff_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      }

      pcl::IterativeClosestPoint<PointT, PointT> icp;
      icp.setMaxCorrespondenceDistance(icp_max_corr_dist_);
      icp.setMaximumIterations(35);
      icp.setTransformationEpsilon(1e-5);
      icp.setInputSource(keyframes_[cur_id].cloud_base);
      icp.setInputTarget(cand_submap);

      pcl::PointCloud<PointT> aligned;
      icp.align(aligned, T_init.matrix().cast<float>());
      if (!icp.hasConverged() || icp.getFitnessScore() > icp_fitness_thresh_) {
        continue;
      }

      Eigen::Isometry3d T_cand_cur = Eigen::Isometry3d::Identity();
      const Eigen::Matrix4d M = icp.getFinalTransformation().cast<double>();
      T_cand_cur.linear() = M.block<3, 3>(0, 0);
      T_cand_cur.translation() = M.block<3, 1>(0, 3);

      const double score = std::max(icp.getFitnessScore(), 0.02);
      auto base_noise = gtsam::noiseModel::Diagonal::Sigmas(
          (gtsam::Vector(6) << score, score, score, score, score, score).finished());
      auto robust_noise = gtsam::noiseModel::Robust::Create(
          gtsam::noiseModel::mEstimator::Cauchy::Create(1.0), base_noise);

      new_factors.add(gtsam::BetweenFactor<gtsam::Pose3>(
          X(cand_id), X(cur_id), eigenToGtsam(T_cand_cur), robust_noise));
      loop_pairs_.emplace_back(cand_id, cur_id);
      last_loop_kf_ = cur_id;
      RCLCPP_INFO(get_logger(), "Loop closure accepted: KF %d <-> KF %d (SC=%.3f, ICP=%.4f)",
                  cur_id, cand_id, m.distance, icp.getFitnessScore());
      return true;
    }
    return false;
  }

  /**
   * @brief Build static 3D map with ray-clearing dynamic object (human) removal.
   */
  pcl::PointCloud<PointT>::Ptr buildStaticMap3D() const {
    std::unordered_map<VoxelKey, DynVoxelStats, VoxelKeyHash> dyn_grid;
    const double inv_res = 1.0 / dyn_ray_voxel_size_;

    auto to_key = [inv_res](const Eigen::Vector3d& p) -> VoxelKey {
      return {static_cast<int32_t>(std::floor(p.x() * inv_res)),
              static_cast<int32_t>(std::floor(p.y() * inv_res)),
              static_cast<int32_t>(std::floor(p.z() * inv_res))};
    };

    for (const auto& kf : keyframes_) {
      const Eigen::Vector3d origin = kf.map_pose.translation();
      for (const auto& pt : kf.cloud_base->points) {
        const Eigen::Vector3d pw = kf.map_pose * Eigen::Vector3d(pt.x, pt.y, pt.z);
        const VoxelKey end_key = to_key(pw);
        dyn_grid[end_key].occ_count += 1;

        const Eigen::Vector3d ray = pw - origin;
        const double len = ray.norm();
        if (len > dyn_ray_voxel_size_ * 2.0) {
          const Eigen::Vector3d dir = ray / len;
          const double max_clear = len - dyn_ray_voxel_size_ * 1.5;
          for (double d = dyn_ray_voxel_size_; d < max_clear; d += dyn_ray_voxel_size_) {
            const VoxelKey vk = to_key(origin + dir * d);
            if (!(vk == end_key)) {
              dyn_grid[vk].free_count += 1;
            }
          }
        }
      }
    }

    pcl::PointCloud<PointT>::Ptr raw_static(new pcl::PointCloud<PointT>());
    for (const auto& kf : keyframes_) {
      for (const auto& pt : kf.cloud_base->points) {
        const Eigen::Vector3d pw = kf.map_pose * Eigen::Vector3d(pt.x, pt.y, pt.z);
        const VoxelKey vk = to_key(pw);
        const auto it = dyn_grid.find(vk);
        if (it == dyn_grid.end()) {
          continue;
        }
        const uint32_t occ = it->second.occ_count;
        const uint32_t tot = occ + it->second.free_count;
        const double ratio = tot > 0 ? static_cast<double>(occ) / static_cast<double>(tot) : 0.0;
        if (static_cast<int>(occ) >= min_static_hits_ && ratio >= min_static_occ_ratio_) {
          PointT wp;
          wp.x = static_cast<float>(pw.x());
          wp.y = static_cast<float>(pw.y());
          wp.z = static_cast<float>(pw.z());
          wp.intensity = pt.intensity;
          raw_static->push_back(wp);
        }
      }
    }

    pcl::PointCloud<PointT>::Ptr voxel_map(new pcl::PointCloud<PointT>());
    if (raw_static->empty()) {
      return voxel_map;
    }
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(static_cast<float>(map_voxel_size_), static_cast<float>(map_voxel_size_),
                   static_cast<float>(map_voxel_size_));
    vg.setInputCloud(raw_static);
    vg.filter(*voxel_map);

    if (enable_sor_filter_ && voxel_map->size() > 50) {
      pcl::PointCloud<PointT>::Ptr sor_out(new pcl::PointCloud<PointT>());
      pcl::StatisticalOutlierRemoval<PointT> sor;
      sor.setInputCloud(voxel_map);
      sor.setMeanK(16);
      sor.setStddevMulThresh(2.0);
      sor.filter(*sor_out);
      return sor_out;
    }
    return voxel_map;
  }

  nav_msgs::msg::OccupancyGrid buildOccupancyGrid2D(const pcl::PointCloud<PointT>::Ptr& map3d) const {
    nav_msgs::msg::OccupancyGrid grid;
    grid.header.stamp = latest_odom_stamp_;
    grid.header.frame_id = map_frame_;
    grid.info.resolution = static_cast<float>(grid_resolution_);
    if (map3d->empty() || keyframes_.empty()) {
      return grid;
    }

    double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9;
    for (const auto& p : map3d->points) {
      min_x = std::min(min_x, static_cast<double>(p.x));
      max_x = std::max(max_x, static_cast<double>(p.x));
      min_y = std::min(min_y, static_cast<double>(p.y));
      max_y = std::max(max_y, static_cast<double>(p.y));
    }
    for (const auto& kf : keyframes_) {
      min_x = std::min(min_x, kf.map_pose.translation().x());
      max_x = std::max(max_x, kf.map_pose.translation().x());
      min_y = std::min(min_y, kf.map_pose.translation().y());
      max_y = std::max(max_y, kf.map_pose.translation().y());
    }
    min_x -= 1.0;
    min_y -= 1.0;
    max_x += 1.0;
    max_y += 1.0;

    const int width = std::max(1, static_cast<int>(std::ceil((max_x - min_x) / grid_resolution_)));
    const int height = std::max(1, static_cast<int>(std::ceil((max_y - min_y) / grid_resolution_)));
    grid.info.width = static_cast<uint32_t>(width);
    grid.info.height = static_cast<uint32_t>(height);
    grid.info.origin.position.x = min_x;
    grid.info.origin.position.y = min_y;
    grid.info.origin.position.z = 0.0;
    grid.info.origin.orientation.w = 1.0;
    grid.data.assign(static_cast<size_t>(width) * static_cast<size_t>(height), -1);

    auto cell_idx = [&](double x, double y, int& gx, int& gy) -> bool {
      gx = static_cast<int>(std::floor((x - min_x) / grid_resolution_));
      gy = static_cast<int>(std::floor((y - min_y) / grid_resolution_));
      return gx >= 0 && gx < width && gy >= 0 && gy < height;
    };

    if (grid_free_raytrace_) {
      for (const auto& kf : keyframes_) {
        const double ox = kf.map_pose.translation().x();
        const double oy = kf.map_pose.translation().y();
        const double oz = kf.map_pose.translation().z();
        for (const auto& pt : kf.cloud_base->points) {
          const Eigen::Vector3d pw = kf.map_pose * Eigen::Vector3d(pt.x, pt.y, pt.z);
          const double dz = pw.z() - oz;
          if (dz < grid_z_min_ - 0.35 || dz > grid_z_max_) {
            continue;
          }
          const double dx = pw.x() - ox;
          const double dy = pw.y() - oy;
          const double len = std::hypot(dx, dy);
          if (len < 0.2) continue;
          const int steps = static_cast<int>(len / (grid_resolution_ * 0.7));
          for (int s = 0; s < steps; ++s) {
            const double frac = static_cast<double>(s) / static_cast<double>(std::max(steps, 1));
            int gx, gy;
            if (cell_idx(ox + dx * frac, oy + dy * frac, gx, gy)) {
              const size_t idx = static_cast<size_t>(gy) * width + gx;
              if (grid.data[idx] < 50) {
                grid.data[idx] = 0;
              }
            }
          }
        }
      }
    }

    // Project static obstacles from 3D map
    for (const auto& p : map3d->points) {
      if (p.z < grid_z_min_ || p.z > grid_z_max_) {
        continue;
      }
      int gx, gy;
      if (cell_idx(p.x, p.y, gx, gy)) {
        grid.data[static_cast<size_t>(gy) * width + gx] = 100;
      }
    }
    return grid;
  }

  void publishMapsTimer() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (keyframes_.empty()) {
      return;
    }
    const auto map3d = buildStaticMap3D();
    if (!map3d->empty()) {
      sensor_msgs::msg::PointCloud2 msg;
      pcl::toROSMsg(*map3d, msg);
      msg.header.stamp = latest_odom_stamp_;
      msg.header.frame_id = map_frame_;
      pub_map_3d_->publish(msg);
      pub_grid_2d_->publish(buildOccupancyGrid2D(map3d));
    }
  }

  void publishPath(const rclcpp::Time& stamp) {
    nav_msgs::msg::Path path;
    path.header.stamp = stamp;
    path.header.frame_id = map_frame_;
    for (const auto& kf : keyframes_) {
      geometry_msgs::msg::PoseStamped ps;
      ps.header.stamp = rclcpp::Time(static_cast<int64_t>(kf.stamp * 1e9));
      ps.header.frame_id = map_frame_;
      ps.pose.position.x = kf.map_pose.translation().x();
      ps.pose.position.y = kf.map_pose.translation().y();
      ps.pose.position.z = kf.map_pose.translation().z();
      Eigen::Quaterniond q(kf.map_pose.linear());
      q.normalize();
      ps.pose.orientation.x = q.x();
      ps.pose.orientation.y = q.y();
      ps.pose.orientation.z = q.z();
      ps.pose.orientation.w = q.w();
      path.poses.push_back(ps);
    }
    pub_path_->publish(path);
  }

  void publishLoopMarkers(const rclcpp::Time& stamp) {
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker m;
    m.header.stamp = stamp;
    m.header.frame_id = map_frame_;
    m.ns = "loop_closures";
    m.id = 0;
    m.type = visualization_msgs::msg::Marker::LINE_LIST;
    m.action = visualization_msgs::msg::Marker::ADD;
    m.scale.x = 0.05;
    m.color.r = 0.1f;
    m.color.g = 0.9f;
    m.color.b = 1.0f;
    m.color.a = 1.0f;
    for (const auto& lp : loop_pairs_) {
      geometry_msgs::msg::Point p1, p2;
      const auto& t1 = keyframes_[lp.first].map_pose.translation();
      const auto& t2 = keyframes_[lp.second].map_pose.translation();
      p1.x = t1.x(); p1.y = t1.y(); p1.z = t1.z() + 0.15;
      p2.x = t2.x(); p2.y = t2.y(); p2.z = t2.z() + 0.15;
      m.points.push_back(p1);
      m.points.push_back(p2);
    }
    ma.markers.push_back(m);
    pub_loop_markers_->publish(ma);
  }

  bool saveAllArtifacts(const std::string& dir) {
    std::filesystem::create_directories(dir);
    const auto map3d = buildStaticMap3D();
    if (map3d->empty()) {
      return false;
    }

    const std::string pcd_path = dir + "/map_3d.pcd";
    pcl::io::savePCDFileBinary(pcd_path, *map3d);

    const auto grid = buildOccupancyGrid2D(map3d);
    const std::string pgm_path = dir + "/map_2d.pgm";
    std::ofstream pgm(pgm_path, std::ios::binary);
    pgm << "P5\n" << grid.info.width << " " << grid.info.height << "\n255\n";
    for (int y = static_cast<int>(grid.info.height) - 1; y >= 0; --y) {
      for (int x = 0; x < static_cast<int>(grid.info.width); ++x) {
        const int8_t val = grid.data[static_cast<size_t>(y) * grid.info.width + x];
        uint8_t px = 205;
        if (val == 0) px = 254;
        else if (val >= 50) px = 0;
        pgm.put(static_cast<char>(px));
      }
    }
    pgm.close();

    std::ofstream yaml(dir + "/map_2d.yaml");
    yaml << "image: map_2d.pgm\n"
         << "mode: trinary\n"
         << "resolution: " << grid.info.resolution << "\n"
         << "origin: [" << grid.info.origin.position.x << ", "
         << grid.info.origin.position.y << ", 0.0]\n"
         << "negate: 0\n"
         << "occupied_thresh: 0.65\n"
         << "free_thresh: 0.196\n";
    yaml.close();

    // Update SC DB poses with GTSAM-optimized poses before saving
    ScanContextManager optimized_sc(sc_mgr_->numRings(), sc_mgr_->numSectors(), 0.4, 15.0, 0.5);
    for (const auto& kf : keyframes_) {
      optimized_sc.addKeyframe(kf.id, kf.stamp, kf.map_pose.matrix().cast<float>(), kf.sc_desc);
    }
    optimized_sc.saveDatabase(dir + "/keyframes_sc.txt");

    std::ofstream tum(dir + "/trajectory_slam.tum");
    tum << std::fixed << std::setprecision(6);
    for (const auto& kf : keyframes_) {
      Eigen::Quaterniond q(kf.map_pose.linear());
      q.normalize();
      tum << kf.stamp << " " << kf.map_pose.translation().x() << " "
          << kf.map_pose.translation().y() << " " << kf.map_pose.translation().z() << " "
          << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
    }
    tum.close();

    RCLCPP_INFO(get_logger(), "Saved 3D map (%zu pts), 2D map (%ux%u), SC DB (%zu KFs), and TUM trajectory to %s",
                map3d->size(), grid.info.width, grid.info.height, keyframes_.size(), dir.c_str());
    return true;
  }

  void saveMapService(const std_srvs::srv::Trigger::Request::SharedPtr,
                      std_srvs::srv::Trigger::Response::SharedPtr res) {
    std::lock_guard<std::mutex> lk(mtx_);
    res->success = saveAllArtifacts(map_save_dir_);
    res->message = res->success ? ("Saved map artifacts to " + map_save_dir_) : "Map is empty";
  }

  std::string odom_topic_, cloud_topic_, map_frame_, odom_frame_, base_frame_;
  bool publish_tf_ = true;
  double kf_dist_thresh_ = 0.35;
  double kf_angle_thresh_rad_ = 0.21;
  double sc_dist_thresh_ = 0.32;
  int loop_exclude_recent_kf_ = 20;
  int loop_search_submap_radius_ = 5;
  double icp_max_corr_dist_ = 0.6;
  double icp_fitness_thresh_ = 0.18;
  int loop_cooldown_kf_ = 5;

  double map_voxel_size_ = 0.08;
  double dyn_ray_voxel_size_ = 0.12;
  int min_static_hits_ = 2;
  double min_static_occ_ratio_ = 0.42;
  bool enable_sor_filter_ = true;

  double grid_resolution_ = 0.05;
  double grid_z_min_ = 0.12;
  double grid_z_max_ = 1.45;
  bool grid_free_raytrace_ = true;
  std::string map_save_dir_;
  bool save_on_shutdown_ = true;

  std::mutex mtx_;
  bool has_odom_ = false;
  rclcpp::Time latest_odom_stamp_;
  Eigen::Isometry3d latest_odom_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();

  std::deque<std::pair<Eigen::Isometry3d, pcl::PointCloud<PointT>::Ptr>> recent_scans_;
  std::vector<Keyframe> keyframes_;
  std::vector<std::pair<int, int>> loop_pairs_;
  int last_loop_kf_ = -100;

  std::unique_ptr<ScanContextManager> sc_mgr_;
  std::unique_ptr<gtsam::ISAM2> isam_;

  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_map_3d_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr pub_grid_2d_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_path_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_loop_markers_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_save_;
  rclcpp::TimerBase::SharedPtr map_timer_;
};

}  // namespace go2_slam

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_slam::GtsamPoseGraphNode>());
  rclcpp::shutdown();
  return 0;
}
