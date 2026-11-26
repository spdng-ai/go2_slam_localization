#include "go2_slam_localization/scan_context.hpp"

#include <Eigen/Dense>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/ndt.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include <chrono>
#include <cmath>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace go2_slam {

using PointT = pcl::PointXYZ;

/**
 * @brief Real-time 3D NDT + ICP Localization Node with:
 *        - Scan-Context + multi-candidate NDT automatic global relocalization
 *        - Dynamic obstacle / human outlier rejection against static 3D map
 *        - Odometry/iEKF prediction prior and degeneracy/jump guard
 *        - Per-frame compute latency publishing on /localization/latency_ms
 */
class NdtLocalizationNode : public rclcpp::Node {
public:
  NdtLocalizationNode() : Node("ndt_localization_node") {
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/go2/cloud_deskewed_base");
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/lio/odom");
    initialpose_topic_ = declare_parameter<std::string>("initialpose_topic", "/initialpose");

    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    publish_tf_ = declare_parameter<bool>("publish_tf", true);

    map_pcd_path_ = declare_parameter<std::string>("map_pcd_path", "/ros2_ws/maps/go2_room/map_3d.pcd");
    sc_db_path_ = declare_parameter<std::string>("scan_context_db_path", "/ros2_ws/maps/go2_room/keyframes_sc.txt");

    auto_relocalize_ = declare_parameter<bool>("auto_global_relocalize", true);
    relocalize_accum_scans_ = declare_parameter<int>("relocalize_accum_scans", 5);
    sc_relocalize_top_k_ = declare_parameter<int>("sc_relocalize_top_k", 4);

    scan_accum_count_ = declare_parameter<int>("scan_accum_count", 2);
    scan_voxel_size_ = declare_parameter<double>("scan_voxel_size", 0.08);
    map_voxel_size_ = declare_parameter<double>("map_voxel_size", 0.10);
    ndt_resolution_ = declare_parameter<double>("ndt_resolution", 0.55);
    ndt_step_size_ = declare_parameter<double>("ndt_step_size", 0.10);
    ndt_epsilon_ = declare_parameter<double>("ndt_epsilon", 0.01);
    ndt_max_iters_ = declare_parameter<int>("ndt_max_iterations", 28);
    use_icp_refine_ = declare_parameter<bool>("use_icp_refine", true);
    icp_refine_max_corr_ = declare_parameter<double>("icp_refine_max_corr", 0.35);
    icp_refine_max_iters_ = declare_parameter<int>("icp_refine_max_iters", 8);

    dynamic_reject_dist_ = declare_parameter<double>("dynamic_reject_dist", 0.38);
    min_static_inlier_ratio_ = declare_parameter<double>("min_static_inlier_ratio", 0.30);
    max_corr_fitness_ = declare_parameter<double>("max_corr_fitness", 0.35);
    max_pose_jump_m_ = declare_parameter<double>("max_pose_jump_m", 1.2);
    max_yaw_jump_rad_ = declare_parameter<double>("max_yaw_jump_rad", 0.65);

    loadStaticMap();

    tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    auto latched_qos = rclcpp::QoS(1).transient_local().reliable();
    pub_map_cloud_ = create_publisher<sensor_msgs::msg::PointCloud2>("/localization/map_cloud", latched_qos);
    pub_pose_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/localization/pose", 20);
    pub_odom_ = create_publisher<nav_msgs::msg::Odometry>("/localization/odom", 50);
    pub_path_ = create_publisher<nav_msgs::msg::Path>("/localization/path", 10);
    pub_aligned_ = create_publisher<sensor_msgs::msg::PointCloud2>("/localization/aligned_scan", 10);
    pub_dynamic_ = create_publisher<sensor_msgs::msg::PointCloud2>("/localization/dynamic_points", 10);
    pub_latency_ = create_publisher<std_msgs::msg::Float64>("/localization/latency_ms", 50);

    if (!map_cloud_->empty()) {
      sensor_msgs::msg::PointCloud2 map_msg;
      pcl::toROSMsg(*map_cloud_, map_msg);
      map_msg.header.frame_id = map_frame_;
      pub_map_cloud_->publish(map_msg);
    }

    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, rclcpp::QoS(50).reliable(),
        std::bind(&NdtLocalizationNode::odomCallback, this, std::placeholders::_1));
    sub_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, rclcpp::QoS(20).reliable(),
        std::bind(&NdtLocalizationNode::cloudCallback, this, std::placeholders::_1));
    sub_initpose_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        initialpose_topic_, 10,
        std::bind(&NdtLocalizationNode::initialPoseCallback, this, std::placeholders::_1));
  }

private:
  void loadStaticMap() {
    pcl::PointCloud<PointT>::Ptr raw_map(new pcl::PointCloud<PointT>());
    map_cloud_.reset(new pcl::PointCloud<PointT>());
    map_kdtree_.reset(new pcl::KdTreeFLANN<PointT>());

    if (pcl::io::loadPCDFile<PointT>(map_pcd_path_, *raw_map) != 0 || raw_map->empty()) {
      RCLCPP_FATAL(get_logger(), "Failed to load 3D map PCD: %s", map_pcd_path_.c_str());
      return;
    }

    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(static_cast<float>(map_voxel_size_), static_cast<float>(map_voxel_size_),
                   static_cast<float>(map_voxel_size_));
    vg.setInputCloud(raw_map);
    vg.filter(*map_cloud_);

    map_kdtree_->setInputCloud(map_cloud_);

    ndt_fine_.setTransformationEpsilon(ndt_epsilon_);
    ndt_fine_.setStepSize(ndt_step_size_);
    ndt_fine_.setResolution(static_cast<float>(ndt_resolution_));
    ndt_fine_.setMaximumIterations(ndt_max_iters_);
    ndt_fine_.setInputTarget(map_cloud_);

    ndt_coarse_.setTransformationEpsilon(0.02);
    ndt_coarse_.setStepSize(0.15);
    ndt_coarse_.setResolution(0.85f);
    ndt_coarse_.setMaximumIterations(25);
    ndt_coarse_.setInputTarget(map_cloud_);

    sc_loaded_ = sc_mgr_.loadDatabase(sc_db_path_);
    RCLCPP_INFO(get_logger(), "Loaded 3D map (%zu voxels) and ScanContext DB (%s, %zu KFs)",
                map_cloud_->size(), sc_loaded_ ? "OK" : "MISSING", sc_mgr_.entries().size());
  }

  void initialPoseCallback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    Eigen::Isometry3d T_map_base = Eigen::Isometry3d::Identity();
    T_map_base.translation() =
        Eigen::Vector3d(msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z + 0.30);
    Eigen::Quaterniond q(msg->pose.pose.orientation.w, msg->pose.pose.orientation.x,
                         msg->pose.pose.orientation.y, msg->pose.pose.orientation.z);
    if (q.norm() > 0.5) {
      q.normalize();
      T_map_base.linear() = q.toRotationMatrix();
    }
    if (has_odom_) {
      T_map_odom_ = T_map_base * latest_odom_.inverse();
    } else {
      T_map_odom_ = T_map_base;
    }
    initialized_ = true;
    RCLCPP_INFO(get_logger(), "Manual initialpose received: [%.2f, %.2f, %.2f]",
                T_map_base.translation().x(), T_map_base.translation().y(), T_map_base.translation().z());
  }

  void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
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

    const Eigen::Isometry3d T_map_base = T_map_odom_ * latest_odom_;
    publishPoseAndTf(msg->header.stamp, T_map_base, msg->twist.twist, false);
  }

  bool tryGlobalRelocalization(const pcl::PointCloud<PointT>::Ptr& query_base) {
    std::vector<Eigen::Matrix4f> candidates;
    if (sc_loaded_ && !sc_mgr_.entries().empty()) {
      const Eigen::MatrixXf q_desc = sc_mgr_.makeDescriptor(*query_base);
      const auto matches = sc_mgr_.queryTopK(q_desc, 0, 12, sc_relocalize_top_k_);
      for (const auto& m : matches) {
        // SC match gives yaw_diff_rad relative to candidate keyframe; test +-180 deg for corridor symmetry
        for (double extra_yaw : {0.0, M_PI}) {
          Eigen::Matrix4f T_cand = m.pose;
          const Eigen::Matrix3f R_yaw =
              Eigen::AngleAxisf(static_cast<float>(-m.yaw_diff_rad + extra_yaw), Eigen::Vector3f::UnitZ())
                  .toRotationMatrix();
          T_cand.block<3, 3>(0, 0) = T_cand.block<3, 3>(0, 0) * R_yaw;
          candidates.push_back(T_cand);
        }
      }
    } else {
      // Fallback: coarse yaw sweep around map origin
      for (int k = 0; k < 8; ++k) {
        Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
        T.block<3, 3>(0, 0) =
            Eigen::AngleAxisf(static_cast<float>(k * M_PI / 4.0), Eigen::Vector3f::UnitZ()).toRotationMatrix();
        T(2, 3) = 0.31f;
        candidates.push_back(T);
      }
    }

    double best_prob = -1.0;
    double best_fit = 1e9;
    Eigen::Matrix4f best_T = Eigen::Matrix4f::Identity();
    pcl::PointCloud<PointT> tmp;

    for (const auto& init_T : candidates) {
      ndt_coarse_.setInputSource(query_base);
      ndt_coarse_.align(tmp, init_T);
      if (!ndt_coarse_.hasConverged()) {
        continue;
      }
      ndt_fine_.setInputSource(query_base);
      ndt_fine_.align(tmp, ndt_coarse_.getFinalTransformation());
      if (!ndt_fine_.hasConverged()) {
        continue;
      }
      const double prob = ndt_fine_.getTransformationProbability();
      const double fit = ndt_fine_.getFitnessScore();
      if (prob > best_prob || (std::abs(prob - best_prob) < 1e-3 && fit < best_fit)) {
        best_prob = prob;
        best_fit = fit;
        best_T = ndt_fine_.getFinalTransformation();
      }
    }

    if (best_prob <= 0.0 || best_fit > max_corr_fitness_ * 2.0) {
      return false;
    }

    Eigen::Isometry3d T_map_base = Eigen::Isometry3d::Identity();
    const Eigen::Matrix4d M = best_T.cast<double>();
    T_map_base.linear() = M.block<3, 3>(0, 0);
    T_map_base.translation() = M.block<3, 1>(0, 3);
    T_map_odom_ = T_map_base * latest_odom_.inverse();
    initialized_ = true;

    RCLCPP_INFO(get_logger(),
                "Global relocalization succeeded! pose=[%.2f, %.2f, %.2f], NDT_prob=%.3f, fit=%.4f",
                T_map_base.translation().x(), T_map_base.translation().y(),
                T_map_base.translation().z(), best_prob, best_fit);
    return true;
  }

  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (map_cloud_->empty() || !has_odom_) {
      return;
    }

    const auto t_start = std::chrono::steady_clock::now();

    pcl::PointCloud<PointT>::Ptr scan(new pcl::PointCloud<PointT>());
    pcl::fromROSMsg(*msg, *scan);
    if (scan->size() < 20) {
      return;
    }

    scan_buffer_.push_back({latest_odom_, scan});
    const int max_buf = std::max(scan_accum_count_, relocalize_accum_scans_);
    while (static_cast<int>(scan_buffer_.size()) > max_buf) {
      scan_buffer_.pop_front();
    }

    auto assemble_recent = [&](int count) {
      pcl::PointCloud<PointT>::Ptr merged(new pcl::PointCloud<PointT>());
      const Eigen::Isometry3d T_cur_inv = latest_odom_.inverse();
      const int n = static_cast<int>(scan_buffer_.size());
      const int start_i = std::max(0, n - count);
      for (int i = start_i; i < n; ++i) {
        const Eigen::Isometry3f T_rel = (T_cur_inv * scan_buffer_[i].first).cast<float>();
        for (const auto& pt : scan_buffer_[i].second->points) {
          Eigen::Vector3f p = T_rel * Eigen::Vector3f(pt.x, pt.y, pt.z);
          merged->push_back(PointT(p.x(), p.y(), p.z()));
        }
      }
      pcl::PointCloud<PointT>::Ptr ds(new pcl::PointCloud<PointT>());
      pcl::VoxelGrid<PointT> vg;
      vg.setLeafSize(static_cast<float>(scan_voxel_size_), static_cast<float>(scan_voxel_size_),
                     static_cast<float>(scan_voxel_size_));
      vg.setInputCloud(merged);
      vg.filter(*ds);
      return ds;
    };

    if (!initialized_) {
      if (!auto_relocalize_) {
        initialized_ = true;
      } else if (static_cast<int>(scan_buffer_.size()) >= relocalize_accum_scans_) {
        const auto query_ds = assemble_recent(relocalize_accum_scans_);
        if (!tryGlobalRelocalization(query_ds)) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                               "Global relocalization retrying (waiting for clear scan match)...");
          return;
        }
      } else {
        return;
      }
    }

    const auto scan_ds = assemble_recent(scan_accum_count_);
    const Eigen::Isometry3d T_pred = T_map_odom_ * latest_odom_;

    // Split static inliers vs dynamic obstacles (walking humans) using static map KD-tree
    pcl::PointCloud<PointT>::Ptr static_scan(new pcl::PointCloud<PointT>());
    pcl::PointCloud<PointT>::Ptr dynamic_world(new pcl::PointCloud<PointT>());
    static_scan->reserve(scan_ds->size());

    std::vector<int> nn_idx(1);
    std::vector<float> nn_dist_sq(1);
    const float thresh_sq = static_cast<float>(dynamic_reject_dist_ * dynamic_reject_dist_);
    const Eigen::Isometry3f T_pred_f = T_pred.cast<float>();

    for (const auto& pt : scan_ds->points) {
      const Eigen::Vector3f pw = T_pred_f * Eigen::Vector3f(pt.x, pt.y, pt.z);
      PointT q(pw.x(), pw.y(), pw.z());
      if (map_kdtree_->nearestKSearch(q, 1, nn_idx, nn_dist_sq) > 0 && nn_dist_sq[0] <= thresh_sq) {
        static_scan->push_back(pt);
      } else {
        dynamic_world->push_back(q);
      }
    }

    if (!dynamic_world->empty()) {
      sensor_msgs::msg::PointCloud2 dyn_msg;
      pcl::toROSMsg(*dynamic_world, dyn_msg);
      dyn_msg.header.stamp = msg->header.stamp;
      dyn_msg.header.frame_id = map_frame_;
      pub_dynamic_->publish(dyn_msg);
    }

    const double inlier_ratio =
        scan_ds->empty() ? 0.0 : static_cast<double>(static_scan->size()) / static_cast<double>(scan_ds->size());
    const pcl::PointCloud<PointT>::Ptr reg_source =
        (inlier_ratio >= min_static_inlier_ratio_ && static_scan->size() >= 30) ? static_scan : scan_ds;

    pcl::PointCloud<PointT> aligned;
    ndt_fine_.setInputSource(reg_source);
    ndt_fine_.align(aligned, T_pred.matrix().cast<float>());

    Eigen::Matrix4f T_reg = T_pred.matrix().cast<float>();
    double fitness = 1e9;
    bool accepted = false;

    if (ndt_fine_.hasConverged()) {
      T_reg = ndt_fine_.getFinalTransformation();
      fitness = ndt_fine_.getFitnessScore();

      if (use_icp_refine_ && fitness < max_corr_fitness_ * 1.5) {
        pcl::IterativeClosestPoint<PointT, PointT> icp;
        icp.setMaxCorrespondenceDistance(icp_refine_max_corr_);
        icp.setMaximumIterations(icp_refine_max_iters_);
        icp.setTransformationEpsilon(1e-4);
        icp.setInputSource(reg_source);
        icp.setInputTarget(map_cloud_);
        icp.align(aligned, T_reg);
        if (icp.hasConverged() && icp.getFitnessScore() <= fitness * 1.15) {
          T_reg = icp.getFinalTransformation();
          fitness = icp.getFitnessScore();
        }
      }

      Eigen::Isometry3d T_cand = Eigen::Isometry3d::Identity();
      T_cand.linear() = T_reg.block<3, 3>(0, 0).cast<double>();
      T_cand.translation() = T_reg.block<3, 1>(0, 3).cast<double>();

      const Eigen::Isometry3d delta = T_pred.inverse() * T_cand;
      const double jump_m = delta.translation().norm();
      const double jump_rad = Eigen::AngleAxisd(delta.linear()).angle();

      if (fitness <= max_corr_fitness_ && jump_m <= max_pose_jump_m_ && jump_rad <= max_yaw_jump_rad_) {
        T_map_odom_ = T_cand * latest_odom_.inverse();
        accepted = true;
      }
    }

    const Eigen::Isometry3d T_map_base = T_map_odom_ * latest_odom_;
    geometry_msgs::msg::Twist zero_twist;
    publishPoseAndTf(msg->header.stamp, T_map_base, zero_twist, true);

    if (!aligned.empty() && accepted) {
      sensor_msgs::msg::PointCloud2 al_msg;
      pcl::toROSMsg(aligned, al_msg);
      al_msg.header.stamp = msg->header.stamp;
      al_msg.header.frame_id = map_frame_;
      pub_aligned_->publish(al_msg);
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double latency_ms =
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count() * 1e-3;
    std_msgs::msg::Float64 lat_msg;
    lat_msg.data = latency_ms;
    pub_latency_->publish(lat_msg);
  }

  void publishPoseAndTf(const rclcpp::Time& stamp,
                        const Eigen::Isometry3d& T_map_base,
                        const geometry_msgs::msg::Twist& twist,
                        bool update_path) {
    if (publish_tf_) {
      geometry_msgs::msg::TransformStamped ts;
      ts.header.stamp = stamp;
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

    Eigen::Quaterniond q(T_map_base.linear());
    q.normalize();

    geometry_msgs::msg::PoseWithCovarianceStamped pwc;
    pwc.header.stamp = stamp;
    pwc.header.frame_id = map_frame_;
    pwc.pose.pose.position.x = T_map_base.translation().x();
    pwc.pose.pose.position.y = T_map_base.translation().y();
    pwc.pose.pose.position.z = T_map_base.translation().z();
    pwc.pose.pose.orientation.x = q.x();
    pwc.pose.pose.orientation.y = q.y();
    pwc.pose.pose.orientation.z = q.z();
    pwc.pose.pose.orientation.w = q.w();
    pwc.pose.covariance[0] = 0.02;
    pwc.pose.covariance[7] = 0.02;
    pwc.pose.covariance[14] = 0.04;
    pwc.pose.covariance[35] = 0.02;
    pub_pose_->publish(pwc);

    nav_msgs::msg::Odometry odom;
    odom.header = pwc.header;
    odom.child_frame_id = base_frame_;
    odom.pose = pwc.pose;
    odom.twist.twist = twist;
    pub_odom_->publish(odom);

    if (update_path) {
      geometry_msgs::msg::PoseStamped ps;
      ps.header = pwc.header;
      ps.pose = pwc.pose.pose;
      path_msg_.header = pwc.header;
      path_msg_.poses.push_back(ps);
      pub_path_->publish(path_msg_);
    }
  }

  std::string cloud_topic_, odom_topic_, initialpose_topic_;
  std::string map_frame_, odom_frame_, base_frame_;
  std::string map_pcd_path_, sc_db_path_;
  bool publish_tf_ = true;
  bool auto_relocalize_ = true;
  int relocalize_accum_scans_ = 5;
  int sc_relocalize_top_k_ = 4;

  int scan_accum_count_ = 2;
  double scan_voxel_size_ = 0.08;
  double map_voxel_size_ = 0.10;
  double ndt_resolution_ = 0.55;
  double ndt_step_size_ = 0.10;
  double ndt_epsilon_ = 0.01;
  int ndt_max_iters_ = 28;
  bool use_icp_refine_ = true;
  double icp_refine_max_corr_ = 0.35;
  int icp_refine_max_iters_ = 8;

  double dynamic_reject_dist_ = 0.38;
  double min_static_inlier_ratio_ = 0.30;
  double max_corr_fitness_ = 0.35;
  double max_pose_jump_m_ = 1.2;
  double max_yaw_jump_rad_ = 0.65;

  std::mutex mtx_;
  bool has_odom_ = false;
  bool initialized_ = false;
  bool sc_loaded_ = false;

  Eigen::Isometry3d latest_odom_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();
  std::deque<std::pair<Eigen::Isometry3d, pcl::PointCloud<PointT>::Ptr>> scan_buffer_;

  pcl::PointCloud<PointT>::Ptr map_cloud_;
  pcl::KdTreeFLANN<PointT>::Ptr map_kdtree_;
  pcl::NormalDistributionsTransform<PointT, PointT> ndt_fine_;
  pcl::NormalDistributionsTransform<PointT, PointT> ndt_coarse_;
  ScanContextManager sc_mgr_;
  nav_msgs::msg::Path path_msg_;

  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_map_cloud_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pub_pose_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_odom_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_path_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_aligned_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_dynamic_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr pub_latency_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr sub_initpose_;
};

}  // namespace go2_slam

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_slam::NdtLocalizationNode>());
  rclcpp::shutdown();
  return 0;
}
