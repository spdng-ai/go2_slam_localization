#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace go2_slam {

using PointT = pcl::PointXYZI;

inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

inline Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  if (theta < 1e-8) {
    return Eigen::Matrix3d::Identity() + skew(w);
  }
  const Eigen::Vector3d k = w / theta;
  const Eigen::Matrix3d K = skew(k);
  return Eigen::Matrix3d::Identity() + std::sin(theta) * K + (1.0 - std::cos(theta)) * (K * K);
}

inline Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
  const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  if (theta < 1e-7) {
    return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  }
  const double scale = theta / (2.0 * std::sin(theta));
  return scale * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
}

struct IekfState {
  double stamp = 0.0;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
  Eigen::Vector3d v = Eigen::Vector3d::Zero();
  Eigen::Vector3d bg = Eigen::Vector3d::Zero();
  Eigen::Vector3d ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d g = Eigen::Vector3d(0.0, 0.0, -9.81);
};

/**
 * @brief 18-DOF Error-State Iterated Extended Kalman Filter (iEKF) fusing:
 *        - Calibrated IMU propagation (250 Hz)
 *        - Slip-gated kinematic odometry velocity update (150 Hz)
 *        - Point-to-plane LiDAR scan-to-local-map iEKF update (14 Hz) with
 *          corridor/window Hessian-eigenvalue degeneracy guard.
 */
class LioIekfNode : public rclcpp::Node {
public:
  LioIekfNode() : Node("lio_iekf_node") {
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/go2/cloud_deskewed_base");
    imu_topic_ = declare_parameter<std::string>("imu_topic", "/go2/imu/data");
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/go2/odom_kinematic");

    out_odom_topic_ = declare_parameter<std::string>("out_odom_topic", "/lio/odom");
    out_path_topic_ = declare_parameter<std::string>("out_path_topic", "/lio/path");
    out_cloud_topic_ = declare_parameter<std::string>("out_cloud_topic", "/lio/cloud_registered");

    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    publish_tf_ = declare_parameter<bool>("publish_tf", true);

    max_iekf_iters_ = declare_parameter<int>("max_iekf_iters", 4);
    local_map_voxel_size_ = declare_parameter<double>("local_map_voxel_size", 0.10);
    local_map_window_scans_ = declare_parameter<int>("local_map_window_scans", 25);
    scan_downsample_voxel_ = declare_parameter<double>("scan_downsample_voxel", 0.08);
    plane_min_points_ = declare_parameter<int>("plane_min_points", 5);
    plane_max_dist_ = declare_parameter<double>("plane_max_dist", 0.75);
    plane_fit_residual_thresh_ = declare_parameter<double>("plane_fit_residual_thresh", 0.10);

    gyr_noise_std_ = declare_parameter<double>("gyr_noise_std", 0.015);
    acc_noise_std_ = declare_parameter<double>("acc_noise_std", 0.15);
    gyr_bias_rw_std_ = declare_parameter<double>("gyr_bias_rw_std", 0.0005);
    acc_bias_rw_std_ = declare_parameter<double>("acc_bias_rw_std", 0.002);

    lidar_point_std_ = declare_parameter<double>("lidar_point_std", 0.04);
    degeneracy_eigen_thresh_ = declare_parameter<double>("degeneracy_eigen_thresh", 22.0);
    degeneracy_damping_ = declare_parameter<double>("degeneracy_damping", 0.05);

    use_kinematic_odom_ = declare_parameter<bool>("use_kinematic_odom", true);
    kinematic_vel_std_ = declare_parameter<double>("kinematic_vel_std", 0.08);
    kinematic_max_vel_jump_ = declare_parameter<double>("kinematic_max_vel_jump", 1.5);

    local_map_.reset(new pcl::PointCloud<PointT>());
    kdtree_.reset(new pcl::KdTreeFLANN<PointT>());
    resetCovariance();

    tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    pub_odom_ = create_publisher<nav_msgs::msg::Odometry>(out_odom_topic_, 50);
    pub_path_ = create_publisher<nav_msgs::msg::Path>(out_path_topic_, 10);
    pub_cloud_ = create_publisher<sensor_msgs::msg::PointCloud2>(out_cloud_topic_, 10);

    auto qos = rclcpp::QoS(100).reliable();
    sub_imu_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic_, qos, std::bind(&LioIekfNode::imuCallback, this, std::placeholders::_1));
    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, qos, std::bind(&LioIekfNode::odomCallback, this, std::placeholders::_1));
    sub_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, rclcpp::QoS(20).reliable(),
        std::bind(&LioIekfNode::cloudCallback, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(), "LioIekfNode initialized (max_iters=%d, kin_fusion=%s)",
                max_iekf_iters_, use_kinematic_odom_ ? "ON" : "OFF");
  }

private:
  void resetCovariance() {
    P_.setZero();
    P_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-3;
    P_.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-3;
    P_.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * 1e-2;
    P_.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * 1e-4;
    P_.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * 1e-3;
    P_.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * 1e-4;
  }

  void propagateImu(double t, const Eigen::Vector3d& gyro, const Eigen::Vector3d& acc) {
    if (last_imu_t_ < 0.0) {
      last_imu_t_ = t;
      state_.stamp = t;
      return;
    }
    const double dt = t - last_imu_t_;
    if (dt <= 0.0 || dt > 0.2) {
      last_imu_t_ = t;
      return;
    }
    last_imu_t_ = t;

    const Eigen::Vector3d w = gyro - state_.bg;
    const Eigen::Vector3d a = acc - state_.ba;
    const Eigen::Matrix3d dR = expSO3(w * dt);
    const Eigen::Vector3d a_world = state_.R * a + state_.g;

    // Linearized 18x18 error-state transition F_x
    Eigen::Matrix<double, 18, 18> Fx = Eigen::Matrix<double, 18, 18>::Identity();
    Fx.block<3, 3>(0, 0) = dR.transpose();
    Fx.block<3, 3>(0, 9) = -Eigen::Matrix3d::Identity() * dt;
    Fx.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;
    Fx.block<3, 3>(6, 0) = -state_.R * skew(a) * dt;
    Fx.block<3, 3>(6, 12) = -state_.R * dt;
    Fx.block<3, 3>(6, 15) = Eigen::Matrix3d::Identity() * dt;

    // Process noise Q
    Eigen::Matrix<double, 18, 18> Q = Eigen::Matrix<double, 18, 18>::Zero();
    Q.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (gyr_noise_std_ * gyr_noise_std_ * dt * dt);
    Q.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (acc_noise_std_ * acc_noise_std_ * dt * dt);
    Q.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * (gyr_bias_rw_std_ * gyr_bias_rw_std_ * dt);
    Q.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * (acc_bias_rw_std_ * acc_bias_rw_std_ * dt);

    // State nominal update (midpoint)
    state_.p += state_.v * dt + 0.5 * a_world * dt * dt;
    state_.v += a_world * dt;
    state_.R = state_.R * dR;
    state_.stamp = t;

    P_ = Fx * P_ * Fx.transpose() + Q;
  }

  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    const double t = rclcpp::Time(msg->header.stamp).seconds();
    const Eigen::Vector3d gyro(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);
    const Eigen::Vector3d acc(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);

    if (!imu_initialized_) {
      init_acc_sum_ += acc;
      ++init_count_;
      if (init_count_ >= 40) {
        const Eigen::Vector3d mean_acc = init_acc_sum_ / static_cast<double>(init_count_);
        const Eigen::Vector3d z_b = mean_acc.normalized();
        const Eigen::Vector3d z_w(0.0, 0.0, 1.0);
        Eigen::Quaterniond q_align = Eigen::Quaterniond::FromTwoVectors(z_b, z_w);
        state_ = IekfState();
        state_.R = q_align.toRotationMatrix();
        state_.g = Eigen::Vector3d(0.0, 0.0, -9.81);
        state_.stamp = t;
        last_imu_t_ = t;
        resetCovariance();
        imu_initialized_ = true;
        RCLCPP_INFO(get_logger(), "iEKF gravity aligned (|acc|=%.3f)", mean_acc.norm());
      }
      return;
    }

    // Handle loop reset
    if (t + 2.0 < last_imu_t_) {
      imu_initialized_ = false;
      init_count_ = 0;
      init_acc_sum_.setZero();
      local_map_->clear();
      scan_history_.clear();
      path_msg_.poses.clear();
      last_imu_t_ = -1.0;
      return;
    }

    propagateImu(t, gyro, acc);
    latest_gyro_ = gyro - state_.bg;
    publishState(msg->header.stamp, false);
  }

  void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!use_kinematic_odom_ || !imu_initialized_) {
      return;
    }
    const Eigen::Vector3d v_meas(msg->twist.twist.linear.x, msg->twist.twist.linear.y,
                                 msg->twist.twist.linear.z);
    const Eigen::Vector3d v_pred = state_.R.transpose() * state_.v;
    const Eigen::Vector3d res = v_meas - v_pred;
    if (res.norm() > kinematic_max_vel_jump_) {
      return;
    }

    // Measurement model: h(x) = R^T * v -> H_theta = [R^T * v]_x, H_v = R^T
    Eigen::Matrix<double, 3, 18> H = Eigen::Matrix<double, 3, 18>::Zero();
    H.block<3, 3>(0, 0) = skew(v_pred);
    H.block<3, 3>(0, 6) = state_.R.transpose();

    const double cov_x = std::max(msg->twist.covariance[0], kinematic_vel_std_ * kinematic_vel_std_);
    const double cov_y = std::max(msg->twist.covariance[7], kinematic_vel_std_ * kinematic_vel_std_);
    const double cov_z = std::max(msg->twist.covariance[14], 4.0 * kinematic_vel_std_ * kinematic_vel_std_);
    Eigen::Matrix3d R_meas = Eigen::Vector3d(cov_x, cov_y, cov_z).asDiagonal();

    const Eigen::Matrix3d S = H * P_ * H.transpose() + R_meas;
    const Eigen::Matrix<double, 18, 3> K = P_ * H.transpose() * S.inverse();
    const Eigen::Matrix<double, 18, 1> dx = K * res;

    applyErrorState(dx);
    const Eigen::Matrix<double, 18, 18> I_KH = Eigen::Matrix<double, 18, 18>::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R_meas * K.transpose();
  }

  void applyErrorState(const Eigen::Matrix<double, 18, 1>& dx) {
    state_.R = state_.R * expSO3(dx.segment<3>(0));
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(state_.R, Eigen::ComputeFullU | Eigen::ComputeFullV);
    state_.R = svd.matrixU() * svd.matrixV().transpose();
    state_.p += dx.segment<3>(3);
    state_.v += dx.segment<3>(6);
    state_.bg += dx.segment<3>(9);
    state_.ba += dx.segment<3>(12);
    state_.g += dx.segment<3>(15);
  }

  Eigen::Matrix<double, 18, 1> boxMinus(const IekfState& a, const IekfState& b) const {
    Eigen::Matrix<double, 18, 1> diff;
    diff.segment<3>(0) = logSO3(b.R.transpose() * a.R);
    diff.segment<3>(3) = a.p - b.p;
    diff.segment<3>(6) = a.v - b.v;
    diff.segment<3>(9) = a.bg - b.bg;
    diff.segment<3>(12) = a.ba - b.ba;
    diff.segment<3>(15) = a.g - b.g;
    return diff;
  }

  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!imu_initialized_) {
      return;
    }

    pcl::PointCloud<PointT>::Ptr raw_scan(new pcl::PointCloud<PointT>());
    pcl::fromROSMsg(*msg, *raw_scan);
    if (raw_scan->size() < 30) {
      return;
    }

    pcl::PointCloud<PointT>::Ptr scan_ds(new pcl::PointCloud<PointT>());
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(static_cast<float>(scan_downsample_voxel_),
                   static_cast<float>(scan_downsample_voxel_),
                   static_cast<float>(scan_downsample_voxel_));
    vg.setInputCloud(raw_scan);
    vg.filter(*scan_ds);

    if (local_map_->size() < 150) {
      addScanToLocalMap(scan_ds);
      publishRegisteredCloud(msg->header.stamp, scan_ds);
      publishState(msg->header.stamp, true);
      return;
    }

    kdtree_->setInputCloud(local_map_);
    const IekfState x_prop = state_;
    const Eigen::Matrix<double, 18, 18> P_prop = P_;

    const double r_inv = 1.0 / (lidar_point_std_ * lidar_point_std_);
    Eigen::Matrix<double, 18, 18> P_upd_final = P_prop;

    std::vector<int> nn_idx(plane_min_points_);
    std::vector<float> nn_dist(plane_min_points_);

    for (int iter = 0; iter < max_iekf_iters_; ++iter) {
      Eigen::Matrix<double, 18, 18> HTH = Eigen::Matrix<double, 18, 18>::Zero();
      Eigen::Matrix<double, 18, 1> HTr = Eigen::Matrix<double, 18, 1>::Zero();
      Eigen::Matrix3d App = Eigen::Matrix3d::Zero();
      int valid_pts = 0;

      for (const auto& pt_b : scan_ds->points) {
        const Eigen::Vector3d pb(pt_b.x, pt_b.y, pt_b.z);
        const Eigen::Vector3d qw = state_.R * pb + state_.p;

        PointT q_pcl;
        q_pcl.x = static_cast<float>(qw.x());
        q_pcl.y = static_cast<float>(qw.y());
        q_pcl.z = static_cast<float>(qw.z());
        q_pcl.intensity = pt_b.intensity;

        if (kdtree_->nearestKSearch(q_pcl, plane_min_points_, nn_idx, nn_dist) < plane_min_points_) {
          continue;
        }
        if (nn_dist.back() > static_cast<float>(plane_max_dist_ * plane_max_dist_)) {
          continue;
        }

        // Fit plane via PCA of K neighbors
        Eigen::Matrix<double, Eigen::Dynamic, 3> pts_nn(plane_min_points_, 3);
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        for (int k = 0; k < plane_min_points_; ++k) {
          const auto& mp = local_map_->points[nn_idx[k]];
          pts_nn.row(k) = Eigen::Vector3d(mp.x, mp.y, mp.z);
          centroid += pts_nn.row(k).transpose();
        }
        centroid /= static_cast<double>(plane_min_points_);
        Eigen::Matrix<double, Eigen::Dynamic, 3> centered = pts_nn.rowwise() - centroid.transpose();
        Eigen::Matrix3d cov = centered.transpose() * centered;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
        const Eigen::Vector3d normal = eig.eigenvectors().col(0);

        bool plane_ok = true;
        for (int k = 0; k < plane_min_points_; ++k) {
          if (std::abs(normal.dot(centered.row(k).transpose())) > plane_fit_residual_thresh_) {
            plane_ok = false;
            break;
          }
        }
        if (!plane_ok) {
          continue;
        }

        const double res = -normal.dot(qw - centroid);
        if (std::abs(res) > 0.6) {
          continue;
        }

        // Point-to-plane Jacobian wrt [dtheta(3), dp(3)]
        Eigen::Matrix<double, 1, 6> h6;
        h6.block<1, 3>(0, 0) = (pb.cross(state_.R.transpose() * normal)).transpose();
        h6.block<1, 3>(0, 3) = normal.transpose();

        HTH.block<6, 6>(0, 0) += r_inv * (h6.transpose() * h6);
        HTr.segment<6>(0) += r_inv * h6.transpose() * res;
        App += normal * normal.transpose();
        ++valid_pts;
      }

      if (valid_pts < 15) {
        break;
      }

      // Corridor / glass-window degeneracy guard on translational Fisher information App
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> app_eig(App);
      const Eigen::Vector3d evals = app_eig.eigenvalues();
      const Eigen::Matrix3d evecs = app_eig.eigenvectors();
      bool degenerate = false;
      Eigen::Matrix3d P_proj = Eigen::Matrix3d::Identity();
      for (int axis = 0; axis < 3; ++axis) {
        if (evals(axis) < degeneracy_eigen_thresh_) {
          degenerate = true;
          const Eigen::Vector3d u = evecs.col(axis);
          P_proj -= (1.0 - degeneracy_damping_) * (u * u.transpose());
        }
      }
      if (degenerate) {
        HTH.block<3, 3>(3, 3) = P_proj * HTH.block<3, 3>(3, 3) * P_proj;
        HTr.segment<3>(3) = P_proj * HTr.segment<3>(3);
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Scan degeneracy detected (min eig=%.1f < %.1f); damping degenerate axis.",
                             evals.minCoeff(), degeneracy_eigen_thresh_);
      }

      const Eigen::Matrix<double, 18, 18> P_inv = (P_prop + Eigen::Matrix<double, 18, 18>::Identity() * 1e-9).inverse();
      const Eigen::Matrix<double, 18, 18> info = HTH + P_inv;
      const Eigen::Matrix<double, 18, 18> info_inv = info.inverse();
      const Eigen::Matrix<double, 18, 1> dx_prop = boxMinus(state_, x_prop);
      const Eigen::Matrix<double, 18, 1> dx = info_inv * (HTr - P_inv * dx_prop);

      applyErrorState(dx);
      P_upd_final = info_inv;

      if (dx.segment<3>(0).norm() < 1e-3 && dx.segment<3>(3).norm() < 1e-3) {
        break;
      }
    }

    P_ = 0.5 * (P_upd_final + P_upd_final.transpose());
    addScanToLocalMap(scan_ds);
    publishRegisteredCloud(msg->header.stamp, scan_ds);
    publishState(msg->header.stamp, true);
  }

  void addScanToLocalMap(const pcl::PointCloud<PointT>::Ptr& scan_base) {
    pcl::PointCloud<PointT>::Ptr scan_world(new pcl::PointCloud<PointT>());
    scan_world->reserve(scan_base->size());
    for (const auto& pt : scan_base->points) {
      const Eigen::Vector3d pw = state_.R * Eigen::Vector3d(pt.x, pt.y, pt.z) + state_.p;
      PointT wp;
      wp.x = static_cast<float>(pw.x());
      wp.y = static_cast<float>(pw.y());
      wp.z = static_cast<float>(pw.z());
      wp.intensity = pt.intensity;
      scan_world->push_back(wp);
    }
    scan_history_.push_back(scan_world);
    while (static_cast<int>(scan_history_.size()) > local_map_window_scans_) {
      scan_history_.pop_front();
    }

    pcl::PointCloud<PointT>::Ptr merged(new pcl::PointCloud<PointT>());
    for (const auto& s : scan_history_) {
      *merged += *s;
    }
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(static_cast<float>(local_map_voxel_size_),
                   static_cast<float>(local_map_voxel_size_),
                   static_cast<float>(local_map_voxel_size_));
    vg.setInputCloud(merged);
    vg.filter(*local_map_);
  }

  void publishRegisteredCloud(const rclcpp::Time& stamp, const pcl::PointCloud<PointT>::Ptr& scan_base) {
    pcl::PointCloud<PointT> cloud_odom;
    cloud_odom.reserve(scan_base->size());
    for (const auto& pt : scan_base->points) {
      const Eigen::Vector3d pw = state_.R * Eigen::Vector3d(pt.x, pt.y, pt.z) + state_.p;
      PointT wp;
      wp.x = static_cast<float>(pw.x());
      wp.y = static_cast<float>(pw.y());
      wp.z = static_cast<float>(pw.z());
      wp.intensity = pt.intensity;
      cloud_odom.push_back(wp);
    }
    sensor_msgs::msg::PointCloud2 out;
    pcl::toROSMsg(cloud_odom, out);
    out.header.stamp = stamp;
    out.header.frame_id = odom_frame_;
    pub_cloud_->publish(out);
  }

  void publishState(const rclcpp::Time& stamp, bool update_path) {
    const Eigen::Quaterniond q(state_.R);

    if (publish_tf_) {
      geometry_msgs::msg::TransformStamped ts;
      ts.header.stamp = stamp;
      ts.header.frame_id = odom_frame_;
      ts.child_frame_id = base_frame_;
      ts.transform.translation.x = state_.p.x();
      ts.transform.translation.y = state_.p.y();
      ts.transform.translation.z = state_.p.z();
      ts.transform.rotation.x = q.x();
      ts.transform.rotation.y = q.y();
      ts.transform.rotation.z = q.z();
      ts.transform.rotation.w = q.w();
      tf_broadcaster_->sendTransform(ts);
    }

    nav_msgs::msg::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = odom_frame_;
    odom.child_frame_id = base_frame_;
    odom.pose.pose.position.x = state_.p.x();
    odom.pose.pose.position.y = state_.p.y();
    odom.pose.pose.position.z = state_.p.z();
    odom.pose.pose.orientation.x = q.x();
    odom.pose.pose.orientation.y = q.y();
    odom.pose.pose.orientation.z = q.z();
    odom.pose.pose.orientation.w = q.w();

    const Eigen::Vector3d v_body = state_.R.transpose() * state_.v;
    odom.twist.twist.linear.x = v_body.x();
    odom.twist.twist.linear.y = v_body.y();
    odom.twist.twist.linear.z = v_body.z();
    odom.twist.twist.angular.x = latest_gyro_.x();
    odom.twist.twist.angular.y = latest_gyro_.y();
    odom.twist.twist.angular.z = latest_gyro_.z();
    pub_odom_->publish(odom);

    if (update_path) {
      geometry_msgs::msg::PoseStamped ps;
      ps.header = odom.header;
      ps.pose = odom.pose.pose;
      path_msg_.header = odom.header;
      path_msg_.poses.push_back(ps);
      pub_path_->publish(path_msg_);
    }
  }

  std::string cloud_topic_, imu_topic_, odom_topic_;
  std::string out_odom_topic_, out_path_topic_, out_cloud_topic_;
  std::string odom_frame_, base_frame_;
  bool publish_tf_ = true;

  int max_iekf_iters_ = 4;
  double local_map_voxel_size_ = 0.10;
  int local_map_window_scans_ = 25;
  double scan_downsample_voxel_ = 0.08;
  int plane_min_points_ = 5;
  double plane_max_dist_ = 0.75;
  double plane_fit_residual_thresh_ = 0.10;

  double gyr_noise_std_ = 0.015;
  double acc_noise_std_ = 0.15;
  double gyr_bias_rw_std_ = 0.0005;
  double acc_bias_rw_std_ = 0.002;
  double lidar_point_std_ = 0.04;
  double degeneracy_eigen_thresh_ = 22.0;
  double degeneracy_damping_ = 0.05;
  bool use_kinematic_odom_ = true;
  double kinematic_vel_std_ = 0.08;
  double kinematic_max_vel_jump_ = 1.5;

  std::mutex mtx_;
  bool imu_initialized_ = false;
  int init_count_ = 0;
  Eigen::Vector3d init_acc_sum_ = Eigen::Vector3d::Zero();
  double last_imu_t_ = -1.0;

  IekfState state_;
  Eigen::Matrix<double, 18, 18> P_;
  Eigen::Vector3d latest_gyro_ = Eigen::Vector3d::Zero();

  pcl::PointCloud<PointT>::Ptr local_map_;
  pcl::KdTreeFLANN<PointT>::Ptr kdtree_;
  std::deque<pcl::PointCloud<PointT>::Ptr> scan_history_;
  nav_msgs::msg::Path path_msg_;

  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_odom_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_path_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_;

  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
};

}  // namespace go2_slam

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_slam::LioIekfNode>());
  rclcpp::shutdown();
  return 0;
}
