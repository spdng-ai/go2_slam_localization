#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <unitree_go/msg/low_state.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace go2_slam {

struct ImuSample {
  double stamp = 0.0;
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();
};

struct OdomSample {
  double stamp = 0.0;
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  Eigen::Vector3d lin_vel_body = Eigen::Vector3d::Zero();
  Eigen::Vector3d ang_vel_body = Eigen::Vector3d::Zero();
};

struct RawPointXYZIRT {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float intensity = 0.0f;
  uint16_t ring = 0;
  float time = 0.0f;
};

class SyncCalibNode : public rclcpp::Node {
public:
  SyncCalibNode() : Node("sync_calib_node") {
    raw_cloud_topic_ = declare_parameter<std::string>("raw_cloud_topic", "/utlidar/cloud");
    imu_topic_ = declare_parameter<std::string>("imu_topic", "/utlidar/imu");
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/utlidar/robot_odom");
    lowstate_topic_ = declare_parameter<std::string>("lowstate_topic", "/lowstate");

    out_cloud_deskewed_topic_ =
        declare_parameter<std::string>("out_cloud_deskewed_topic", "/go2/cloud_deskewed_base");
    out_cloud_window_topic_ =
        declare_parameter<std::string>("out_cloud_window_topic", "/go2/cloud_window_base");
    out_imu_topic_ = declare_parameter<std::string>("out_imu_topic", "/go2/imu/data");
    out_odom_topic_ = declare_parameter<std::string>("out_odom_topic", "/go2/odom_kinematic");

    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    lidar_frame_ = declare_parameter<std::string>("lidar_frame", "utlidar_lidar");
    lidar_imu_frame_ = declare_parameter<std::string>("lidar_imu_frame", "utlidar_imu");
    body_imu_frame_ = declare_parameter<std::string>("body_imu_frame", "imu_link");
    laser_frame_ = declare_parameter<std::string>("laser_frame", "laser_frame");

    auto t_vec = declare_parameter<std::vector<double>>("lidar_extrinsic_t", {0.28216, 0.0, -0.02467});
    auto rpy_vec =
        declare_parameter<std::vector<double>>("lidar_extrinsic_rpy", {3.141593, 0.261593, -3.141593});
    auto r_imu_vec = declare_parameter<std::vector<double>>(
        "imu_extrinsic_R", {0.511560, -0.820394, 0.255460,
                            -0.848566, -0.529090, 0.000117,
                            0.135065, -0.216835, -0.966820});

    calib_duration_sec_ = declare_parameter<double>("calib_duration_sec", 0.85);
    calib_motion_vel_thresh_ = declare_parameter<double>("calib_motion_vel_thresh", 0.06);
    calib_motion_gyro_thresh_ = declare_parameter<double>("calib_motion_gyro_thresh", 0.12);
    gravity_norm_ = declare_parameter<double>("gravity_norm", 9.81);

    min_range_ = declare_parameter<double>("min_range", 0.22);
    max_range_ = declare_parameter<double>("max_range", 25.0);
    self_filter_x_ = declare_parameter<double>("self_filter_x", 0.45);
    self_filter_y_ = declare_parameter<double>("self_filter_y", 0.28);
    self_filter_z_min_ = declare_parameter<double>("self_filter_z_min", -0.40);
    self_filter_z_max_ = declare_parameter<double>("self_filter_z_max", 0.16);

    window_scan_count_ = declare_parameter<int>("window_scan_count", 4);
    slip_foot_force_min_ = declare_parameter<double>("slip_foot_force_min", 15.0);
    slip_imu_gyro_diff_thresh_ = declare_parameter<double>("slip_imu_gyro_diff_thresh", 0.45);

    // Construct exact T_base_lidar
    tf2::Quaternion q_bl;
    q_bl.setRPY(rpy_vec[0], rpy_vec[1], rpy_vec[2]);
    q_bl.normalize();
    Eigen::Quaterniond eq_bl(q_bl.w(), q_bl.x(), q_bl.y(), q_bl.z());
    T_base_lidar_.setIdentity();
    T_base_lidar_.linear() = eq_bl.toRotationMatrix();
    T_base_lidar_.translation() = Eigen::Vector3d(t_vec[0], t_vec[1], t_vec[2]);

    // Orthonormalize R_base_utlidar_imu
    Eigen::Matrix3d R_raw;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        R_raw(r, c) = r_imu_vec[r * 3 + c];
      }
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(R_raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
    R_base_imu_ = svd.matrixU() * svd.matrixV().transpose();
    if (R_base_imu_.determinant() < 0.0) {
      Eigen::Matrix3d U = svd.matrixU();
      U.col(2) *= -1.0;
      R_base_imu_ = U * svd.matrixV().transpose();
    }

    static_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
    publishStaticTransforms();

    auto reliable_qos = rclcpp::QoS(50).reliable();
    pub_cloud_deskewed_ = create_publisher<sensor_msgs::msg::PointCloud2>(out_cloud_deskewed_topic_, 10);
    pub_cloud_window_ = create_publisher<sensor_msgs::msg::PointCloud2>(out_cloud_window_topic_, 10);
    pub_imu_ = create_publisher<sensor_msgs::msg::Imu>(out_imu_topic_, 100);
    pub_odom_ = create_publisher<nav_msgs::msg::Odometry>(out_odom_topic_, 50);

    sub_imu_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic_, reliable_qos, std::bind(&SyncCalibNode::imuCallback, this, std::placeholders::_1));
    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, reliable_qos, std::bind(&SyncCalibNode::odomCallback, this, std::placeholders::_1));
    sub_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        raw_cloud_topic_, reliable_qos, std::bind(&SyncCalibNode::cloudCallback, this, std::placeholders::_1));
    sub_lowstate_ = create_subscription<unitree_go::msg::LowState>(
        lowstate_topic_, reliable_qos,
        std::bind(&SyncCalibNode::lowstateCallback, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(),
                "SyncCalibNode ready: T_base_lidar t=[%.3f, %.3f, %.3f], calib_window=%.2fs",
                t_vec[0], t_vec[1], t_vec[2], calib_duration_sec_);
  }

private:
  void publishStaticTransforms() {
    std::vector<geometry_msgs::msg::TransformStamped> tfs;
    const rclcpp::Time stamp(0, 0, get_clock()->get_clock_type());

    auto make_tf = [&](const std::string& parent, const std::string& child,
                       const Eigen::Vector3d& t, const Eigen::Matrix3d& R) {
      geometry_msgs::msg::TransformStamped ts;
      ts.header.stamp = stamp;
      ts.header.frame_id = parent;
      ts.child_frame_id = child;
      ts.transform.translation.x = t.x();
      ts.transform.translation.y = t.y();
      ts.transform.translation.z = t.z();
      Eigen::Quaterniond q(R);
      q.normalize();
      ts.transform.rotation.x = q.x();
      ts.transform.rotation.y = q.y();
      ts.transform.rotation.z = q.z();
      ts.transform.rotation.w = q.w();
      return ts;
    };

    tfs.push_back(make_tf(base_frame_, lidar_frame_, T_base_lidar_.translation(), T_base_lidar_.linear()));
    tfs.push_back(make_tf(base_frame_, lidar_imu_frame_, T_base_lidar_.translation(), R_base_imu_));
    tfs.push_back(make_tf(base_frame_, body_imu_frame_, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity()));
    tfs.push_back(make_tf(base_frame_, laser_frame_, Eigen::Vector3d(0.0, 0.0, 0.05), Eigen::Matrix3d::Identity()));
    static_broadcaster_->sendTransform(tfs);
  }

  /**
   * @brief Synchronize bag message header timestamps to ROS /clock while preserving
   *        exact relative inter-sensor delta timestamps (handles the +80.82s offset in Go2 bags).
   */
  bool syncTimestamp(const builtin_interfaces::msg::Time& raw_stamp,
                     bool allow_init_offset,
                     rclcpp::Time& synced_stamp) {
    const int64_t raw_ns = rclcpp::Time(raw_stamp).nanoseconds();
    const int64_t now_ns = this->now().nanoseconds();
    if (now_ns <= 0) {
      return false;
    }

    // Handle ros2 bag play --loop restart cleanly
    if (offset_initialized_ && raw_ns + 5000000000LL < last_raw_stamp_ns_) {
      offset_initialized_ = false;
      imu_buffer_.clear();
      odom_buffer_.clear();
      scan_window_.clear();
      RCLCPP_INFO(get_logger(), "Detected rosbag loop restart; resetting clock offset & buffers.");
    }
    if (raw_ns > last_raw_stamp_ns_) {
      last_raw_stamp_ns_ = raw_ns;
    }

    if (!offset_initialized_) {
      if (!allow_init_offset) {
        return false;
      }
      clock_offset_ns_ = now_ns - raw_ns;
      offset_initialized_ = true;
      RCLCPP_INFO(get_logger(), "Locked bag clock offset: %.4f s",
                  static_cast<double>(clock_offset_ns_) * 1e-9);
    }

    const int64_t synced_ns = raw_ns + clock_offset_ns_;
    synced_stamp = rclcpp::Time(synced_ns, get_clock()->get_clock_type());
    return true;
  }

  void lowstateCallback(const unitree_go::msg::LowState::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    int contact_feet = 0;
    for (int i = 0; i < 4; ++i) {
      if (static_cast<double>(msg->foot_force[i]) >= slip_foot_force_min_) {
        ++contact_feet;
      }
    }
    last_contact_feet_ = contact_feet;
    has_lowstate_ = true;
  }

  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    rclcpp::Time synced_time;
    if (!syncTimestamp(msg->header.stamp, true, synced_time)) {
      return;
    }
    const double t = synced_time.seconds();

    // Rotate raw utlidar_imu measurements into base_link using calibrated R_base_imu_
    Eigen::Vector3d gyro_raw(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);
    Eigen::Vector3d acc_raw(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);
    if (!gyro_raw.allFinite() || !acc_raw.allFinite() || acc_raw.norm() > 120.0) {
      return;
    }

    Eigen::Vector3d gyro_base = R_base_imu_ * gyro_raw;
    Eigen::Vector3d acc_base = R_base_imu_ * acc_raw;

    // Stationary bias estimation on initial window
    if (!calib_done_) {
      if (calib_start_t_ < 0.0) {
        calib_start_t_ = t;
      }
      const bool moving =
          (last_odom_speed_ > calib_motion_vel_thresh_) || (gyro_base.norm() > calib_motion_gyro_thresh_);
      if (!moving && (t - calib_start_t_) <= calib_duration_sec_) {
        calib_gyro_sum_ += gyro_base;
        calib_acc_sum_ += acc_base;
        ++calib_count_;
      } else if (calib_count_ >= 20) {
        finalizeCalibration();
      }
    }

    const Eigen::Vector3d gyro_corr = gyro_base - gyro_bias_;
    const Eigen::Vector3d acc_corr = acc_base * acc_scale_;

    imu_buffer_.push_back({t, gyro_corr, acc_corr});
    while (imu_buffer_.size() > 2000) {
      imu_buffer_.pop_front();
    }
    latest_imu_gyro_z_ = gyro_corr.z();

    sensor_msgs::msg::Imu out;
    out.header.stamp = synced_time;
    out.header.frame_id = base_frame_;
    // Align orientation to base_link by rotating sensor quaternion if finite
    Eigen::Quaterniond q_raw(msg->orientation.w, msg->orientation.x, msg->orientation.y, msg->orientation.z);
    if (q_raw.coeffs().allFinite() && q_raw.norm() > 0.5) {
      q_raw.normalize();
      Eigen::Matrix3d R_wb = q_raw.toRotationMatrix() * R_base_imu_.transpose();
      Eigen::Quaterniond q_base(R_wb);
      q_base.normalize();
      out.orientation.x = q_base.x();
      out.orientation.y = q_base.y();
      out.orientation.z = q_base.z();
      out.orientation.w = q_base.w();
    } else {
      out.orientation.w = 1.0;
    }
    out.angular_velocity.x = gyro_corr.x();
    out.angular_velocity.y = gyro_corr.y();
    out.angular_velocity.z = gyro_corr.z();
    out.linear_acceleration.x = acc_corr.x();
    out.linear_acceleration.y = acc_corr.y();
    out.linear_acceleration.z = acc_corr.z();

    out.angular_velocity_covariance = {1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4};
    out.linear_acceleration_covariance = {1e-2, 0, 0, 0, 1e-2, 0, 0, 0, 1e-2};
    pub_imu_->publish(out);
  }

  void finalizeCalibration() {
    if (calib_done_ || calib_count_ == 0) {
      return;
    }
    gyro_bias_ = calib_gyro_sum_ / static_cast<double>(calib_count_);
    const Eigen::Vector3d mean_acc = calib_acc_sum_ / static_cast<double>(calib_count_);
    const double anorm = mean_acc.norm();
    if (anorm > 5.0 && anorm < 15.0) {
      acc_scale_ = gravity_norm_ / anorm;
    }
    calib_done_ = true;
    RCLCPP_INFO(get_logger(),
                "Stationary IMU calibration done (%d samples): gyro_bias=[%.5f, %.5f, %.5f], acc_scale=%.5f",
                calib_count_, gyro_bias_.x(), gyro_bias_.y(), gyro_bias_.z(), acc_scale_);
  }

  void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    rclcpp::Time synced_time;
    if (!syncTimestamp(msg->header.stamp, true, synced_time)) {
      return;
    }
    const double t = synced_time.seconds();

    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() =
        Eigen::Vector3d(msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z);
    Eigen::Quaterniond q(msg->pose.pose.orientation.w, msg->pose.pose.orientation.x,
                         msg->pose.pose.orientation.y, msg->pose.pose.orientation.z);
    if (q.norm() > 0.5) {
      q.normalize();
      pose.linear() = q.toRotationMatrix();
    }

    Eigen::Vector3d lin(msg->twist.twist.linear.x, msg->twist.twist.linear.y, msg->twist.twist.linear.z);
    Eigen::Vector3d ang(msg->twist.twist.angular.x, msg->twist.twist.angular.y, msg->twist.twist.angular.z);
    last_odom_speed_ = lin.norm();

    odom_buffer_.push_back({t, pose, lin, ang});
    while (odom_buffer_.size() > 1500) {
      odom_buffer_.pop_front();
    }

    // Detect foot slip using foot contact forces + gyro yaw-rate residual
    const bool foot_slip = has_lowstate_ && (last_contact_feet_ < 2) && (last_odom_speed_ > 0.15);
    const bool yaw_slip =
        (imu_buffer_.size() > 5) && (std::abs(ang.z() - latest_imu_gyro_z_) > slip_imu_gyro_diff_thresh_);
    const double vel_var = (foot_slip || yaw_slip) ? 0.50 : 0.0064;

    nav_msgs::msg::Odometry out = *msg;
    out.header.stamp = synced_time;
    out.header.frame_id = odom_frame_;
    out.child_frame_id = base_frame_;
    out.twist.covariance[0] = vel_var;
    out.twist.covariance[7] = vel_var;
    out.twist.covariance[14] = vel_var;
    out.twist.covariance[35] = yaw_slip ? 0.25 : 0.01;
    pub_odom_->publish(out);
  }

  Eigen::Vector3d interpolateGyro(double t) const {
    if (imu_buffer_.empty()) {
      return Eigen::Vector3d::Zero();
    }
    if (t <= imu_buffer_.front().stamp) {
      return imu_buffer_.front().gyro;
    }
    if (t >= imu_buffer_.back().stamp) {
      return imu_buffer_.back().gyro;
    }
    auto it = std::lower_bound(imu_buffer_.begin(), imu_buffer_.end(), t,
                               [](const ImuSample& s, double val) { return s.stamp < val; });
    auto prev = std::prev(it);
    const double dt = it->stamp - prev->stamp;
    if (dt <= 1e-9) {
      return it->gyro;
    }
    const double alpha = (t - prev->stamp) / dt;
    return (1.0 - alpha) * prev->gyro + alpha * it->gyro;
  }

  Eigen::Vector3d interpolateVel(double t) const {
    if (odom_buffer_.empty()) {
      return Eigen::Vector3d::Zero();
    }
    if (t <= odom_buffer_.front().stamp) {
      return odom_buffer_.front().lin_vel_body;
    }
    if (t >= odom_buffer_.back().stamp) {
      return odom_buffer_.back().lin_vel_body;
    }
    auto it = std::lower_bound(odom_buffer_.begin(), odom_buffer_.end(), t,
                               [](const OdomSample& s, double val) { return s.stamp < val; });
    auto prev = std::prev(it);
    const double dt = it->stamp - prev->stamp;
    if (dt <= 1e-9) {
      return it->lin_vel_body;
    }
    const double alpha = (t - prev->stamp) / dt;
    return (1.0 - alpha) * prev->lin_vel_body + alpha * it->lin_vel_body;
  }

  Eigen::Isometry3d interpolateOdomPose(double t, bool& ok) const {
    ok = false;
    if (odom_buffer_.empty()) {
      return Eigen::Isometry3d::Identity();
    }
    ok = true;
    if (t <= odom_buffer_.front().stamp) {
      return odom_buffer_.front().pose;
    }
    if (t >= odom_buffer_.back().stamp) {
      return odom_buffer_.back().pose;
    }
    auto it = std::lower_bound(odom_buffer_.begin(), odom_buffer_.end(), t,
                               [](const OdomSample& s, double val) { return s.stamp < val; });
    auto prev = std::prev(it);
    const double dt = it->stamp - prev->stamp;
    if (dt <= 1e-9) {
      return it->pose;
    }
    const double alpha = (t - prev->stamp) / dt;
    Eigen::Isometry3d res = Eigen::Isometry3d::Identity();
    res.translation() = (1.0 - alpha) * prev->pose.translation() + alpha * it->pose.translation();
    Eigen::Quaterniond q0(prev->pose.linear());
    Eigen::Quaterniond q1(it->pose.linear());
    res.linear() = q0.slerp(alpha, q1).toRotationMatrix();
    return res;
  }

  static sensor_msgs::msg::PointCloud2 buildBaseCloudMsg(const rclcpp::Time& stamp,
                                                         const std::string& frame_id,
                                                         const std::vector<Eigen::Vector4f>& pts) {
    sensor_msgs::msg::PointCloud2 msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = frame_id;
    msg.height = 1;
    msg.width = static_cast<uint32_t>(pts.size());
    msg.is_dense = true;
    msg.is_bigendian = false;

    auto add_field = [&](const std::string& name, uint32_t offset) {
      sensor_msgs::msg::PointField f;
      f.name = name;
      f.offset = offset;
      f.datatype = sensor_msgs::msg::PointField::FLOAT32;
      f.count = 1;
      msg.fields.push_back(f);
    };
    add_field("x", 0);
    add_field("y", 4);
    add_field("z", 8);
    add_field("intensity", 12);

    msg.point_step = 16;
    msg.row_step = msg.point_step * msg.width;
    msg.data.resize(msg.row_step);
    for (size_t i = 0; i < pts.size(); ++i) {
      std::memcpy(msg.data.data() + i * 16, pts[i].data(), 16);
    }
    return msg;
  }

  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    rclcpp::Time synced_start;
    if (!syncTimestamp(msg->header.stamp, false, synced_start)) {
      return;
    }

    int off_x = -1, off_y = -1, off_z = -1, off_i = -1, off_ring = -1, off_time = -1;
    for (const auto& f : msg->fields) {
      if (f.name == "x") off_x = static_cast<int>(f.offset);
      else if (f.name == "y") off_y = static_cast<int>(f.offset);
      else if (f.name == "z") off_z = static_cast<int>(f.offset);
      else if (f.name == "intensity") off_i = static_cast<int>(f.offset);
      else if (f.name == "ring") off_ring = static_cast<int>(f.offset);
      else if (f.name == "time") off_time = static_cast<int>(f.offset);
    }
    if (off_x < 0 || off_y < 0 || off_z < 0) {
      return;
    }

    const size_t n_raw = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
    if (n_raw == 0 || msg->data.size() < n_raw * msg->point_step) {
      return;
    }

    std::vector<RawPointXYZIRT> raw_pts;
    raw_pts.reserve(n_raw);
    float max_rel_time = 0.0f;

    for (size_t i = 0; i < n_raw; ++i) {
      const uint8_t* ptr = msg->data.data() + i * msg->point_step;
      RawPointXYZIRT p;
      std::memcpy(&p.x, ptr + off_x, sizeof(float));
      std::memcpy(&p.y, ptr + off_y, sizeof(float));
      std::memcpy(&p.z, ptr + off_z, sizeof(float));
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        continue;
      }
      if (off_i >= 0) std::memcpy(&p.intensity, ptr + off_i, sizeof(float));
      if (off_ring >= 0) std::memcpy(&p.ring, ptr + off_ring, sizeof(uint16_t));
      if (off_time >= 0) std::memcpy(&p.time, ptr + off_time, sizeof(float));
      if (!std::isfinite(p.time) || p.time < 0.0f || p.time > 0.25f) {
        p.time = 0.0f;
      }
      if (p.time > max_rel_time) {
        max_rel_time = p.time;
      }
      raw_pts.push_back(p);
    }

    const double t_start = synced_start.seconds();
    const double t_end = t_start + static_cast<double>(max_rel_time);
    const rclcpp::Time end_stamp(synced_start.nanoseconds() + static_cast<int64_t>(max_rel_time * 1e9),
                                 get_clock()->get_clock_type());

    // Pre-integrate trajectory at K=12 uniform segments across the 75ms scan for fast O(1) deskew lookup
    constexpr int K_SEG = 12;
    std::vector<Eigen::Matrix3d> R_seg_to_end(K_SEG + 1, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> p_seg_to_end(K_SEG + 1, Eigen::Vector3d::Zero());

    if (max_rel_time > 1e-4f && !imu_buffer_.empty()) {
      const double dt_seg = static_cast<double>(max_rel_time) / static_cast<double>(K_SEG);
      // Forward integrate from t_start to t_end in base_link(t_start)
      std::vector<Eigen::Matrix3d> R_start_to_k(K_SEG + 1, Eigen::Matrix3d::Identity());
      std::vector<Eigen::Vector3d> p_start_to_k(K_SEG + 1, Eigen::Vector3d::Zero());
      for (int k = 0; k < K_SEG; ++k) {
        const double tk = t_start + (static_cast<double>(k) + 0.5) * dt_seg;
        const Eigen::Vector3d w = interpolateGyro(tk);
        const Eigen::Vector3d v = interpolateVel(tk);
        const double theta = w.norm() * dt_seg;
        Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
        if (theta > 1e-9) {
          dR = Eigen::AngleAxisd(theta, w.normalized()).toRotationMatrix();
        }
        R_start_to_k[k + 1] = R_start_to_k[k] * dR;
        p_start_to_k[k + 1] = p_start_to_k[k] + R_start_to_k[k] * (v * dt_seg);
      }
      const Eigen::Matrix3d R_end = R_start_to_k[K_SEG];
      const Eigen::Vector3d p_end = p_start_to_k[K_SEG];
      for (int k = 0; k <= K_SEG; ++k) {
        R_seg_to_end[k] = R_end.transpose() * R_start_to_k[k];
        p_seg_to_end[k] = R_end.transpose() * (p_start_to_k[k] - p_end);
      }
    }

    std::vector<Eigen::Vector4f> deskewed_pts;
    deskewed_pts.reserve(raw_pts.size());

    for (const auto& p : raw_pts) {
      const double rng = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
      if (rng < min_range_ || rng > max_range_) {
        continue;
      }
      // Transform lidar -> base_link
      const Eigen::Vector3d p_base = T_base_lidar_ * Eigen::Vector3d(p.x, p.y, p.z);

      // Remove robot body/legs/chin reflections
      if (std::abs(p_base.x()) < self_filter_x_ && std::abs(p_base.y()) < self_filter_y_ &&
          p_base.z() > self_filter_z_min_ && p_base.z() < self_filter_z_max_) {
        continue;
      }

      Eigen::Vector3d p_deskewed = p_base;
      if (max_rel_time > 1e-4f && !imu_buffer_.empty()) {
        const double u = std::clamp(static_cast<double>(p.time) / static_cast<double>(max_rel_time),
                                    0.0, 1.0) *
                         static_cast<double>(K_SEG);
        const int idx = std::min(static_cast<int>(std::floor(u)), K_SEG - 1);
        const double alpha = u - static_cast<double>(idx);
        Eigen::Quaterniond q0(R_seg_to_end[idx]);
        Eigen::Quaterniond q1(R_seg_to_end[idx + 1]);
        const Eigen::Matrix3d R_corr = q0.slerp(alpha, q1).toRotationMatrix();
        const Eigen::Vector3d t_corr =
            (1.0 - alpha) * p_seg_to_end[idx] + alpha * p_seg_to_end[idx + 1];
        p_deskewed = R_corr * p_base + t_corr;
      }

      deskewed_pts.emplace_back(static_cast<float>(p_deskewed.x()),
                                static_cast<float>(p_deskewed.y()),
                                static_cast<float>(p_deskewed.z()), p.intensity);
    }

    pub_cloud_deskewed_->publish(buildBaseCloudMsg(end_stamp, base_frame_, deskewed_pts));

    // Maintain N-scan sliding window in latest base_link for dense 2D projection
    bool odom_ok = false;
    const Eigen::Isometry3d T_odom_cur = interpolateOdomPose(t_end, odom_ok);
    if (odom_ok && window_scan_count_ > 1) {
      scan_window_.push_back({T_odom_cur, deskewed_pts});
      while (static_cast<int>(scan_window_.size()) > window_scan_count_) {
        scan_window_.pop_front();
      }
      std::vector<Eigen::Vector4f> window_pts;
      size_t total = 0;
      for (const auto& s : scan_window_) total += s.pts.size();
      window_pts.reserve(total);
      const Eigen::Isometry3d T_cur_inv = T_odom_cur.inverse();
      for (const auto& s : scan_window_) {
        const Eigen::Isometry3f T_rel = (T_cur_inv * s.T_odom_base).cast<float>();
        for (const auto& pt : s.pts) {
          Eigen::Vector3f p_tf = T_rel * pt.head<3>();
          window_pts.emplace_back(p_tf.x(), p_tf.y(), p_tf.z(), pt.w());
        }
      }
      pub_cloud_window_->publish(buildBaseCloudMsg(end_stamp, base_frame_, window_pts));
    } else {
      pub_cloud_window_->publish(buildBaseCloudMsg(end_stamp, base_frame_, deskewed_pts));
    }
  }

  struct WindowScan {
    Eigen::Isometry3d T_odom_base;
    std::vector<Eigen::Vector4f> pts;
  };

  // Parameters
  std::string raw_cloud_topic_, imu_topic_, odom_topic_, lowstate_topic_;
  std::string out_cloud_deskewed_topic_, out_cloud_window_topic_, out_imu_topic_, out_odom_topic_;
  std::string odom_frame_, base_frame_, lidar_frame_, lidar_imu_frame_, body_imu_frame_, laser_frame_;

  Eigen::Isometry3d T_base_lidar_ = Eigen::Isometry3d::Identity();
  Eigen::Matrix3d R_base_imu_ = Eigen::Matrix3d::Identity();

  double calib_duration_sec_ = 0.85;
  double calib_motion_vel_thresh_ = 0.06;
  double calib_motion_gyro_thresh_ = 0.12;
  double gravity_norm_ = 9.81;

  double min_range_ = 0.22;
  double max_range_ = 25.0;
  double self_filter_x_ = 0.45;
  double self_filter_y_ = 0.28;
  double self_filter_z_min_ = -0.40;
  double self_filter_z_max_ = 0.16;

  int window_scan_count_ = 4;
  double slip_foot_force_min_ = 15.0;
  double slip_imu_gyro_diff_thresh_ = 0.45;

  // State
  std::mutex mtx_;
  bool offset_initialized_ = false;
  int64_t clock_offset_ns_ = 0;
  int64_t last_raw_stamp_ns_ = 0;

  bool calib_done_ = false;
  double calib_start_t_ = -1.0;
  int calib_count_ = 0;
  Eigen::Vector3d calib_gyro_sum_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d calib_acc_sum_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyro_bias_ = Eigen::Vector3d::Zero();
  double acc_scale_ = 1.0;

  double last_odom_speed_ = 0.0;
  double latest_imu_gyro_z_ = 0.0;
  int last_contact_feet_ = 4;
  bool has_lowstate_ = false;

  std::deque<ImuSample> imu_buffer_;
  std::deque<OdomSample> odom_buffer_;
  std::deque<WindowScan> scan_window_;

  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_broadcaster_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_deskewed_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_window_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr pub_imu_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_odom_;

  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
  rclcpp::Subscription<unitree_go::msg::LowState>::SharedPtr sub_lowstate_;
};

}  // namespace go2_slam

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_slam::SyncCalibNode>());
  rclcpp::shutdown();
  return 0;
}
