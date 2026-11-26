#pragma once

#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace go2_slam {

struct ScanContextEntry {
  int id = -1;
  double timestamp = 0.0;
  Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
  Eigen::MatrixXf descriptor;  // num_rings x num_sectors
  Eigen::VectorXf ring_key;    // num_rings
};

/**
 * @brief Rotation-invariant Scan Context descriptor and loop/relocalization matcher.
 *
 * Adapted for Unitree Go2 4D L1 LiDAR (non-repetitive sparse scans): uses
 * short accumulated deskewed submaps in gravity-aligned local frame.
 */
class ScanContextManager {
public:
  ScanContextManager(int num_rings = 20, int num_sectors = 60,
                     double min_radius = 0.4, double max_radius = 15.0,
                     double lidar_height_offset = 0.5)
      : nr_(num_rings),
        ns_(num_sectors),
        min_r_(min_radius),
        max_r_(max_radius),
        z_offset_(lidar_height_offset) {}

  int numRings() const { return nr_; }
  int numSectors() const { return ns_; }

  template <typename PointT>
  Eigen::MatrixXf makeDescriptor(const pcl::PointCloud<PointT>& cloud) const {
    Eigen::MatrixXf sc = Eigen::MatrixXf::Zero(nr_, ns_);
    if (cloud.empty()) {
      return sc;
    }

    const double radial_step = (max_r_ - min_r_) / static_cast<double>(nr_);
    const double sector_step = 2.0 * M_PI / static_cast<double>(ns_);

    for (const auto& pt : cloud.points) {
      if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
        continue;
      }
      if (pt.z < -0.35 || pt.z > 2.5) {
        continue;
      }
      const double r = std::hypot(static_cast<double>(pt.x), static_cast<double>(pt.y));
      if (r < min_r_ || r >= max_r_) {
        continue;
      }
      double angle = std::atan2(static_cast<double>(pt.y), static_cast<double>(pt.x));
      if (angle < 0.0) {
        angle += 2.0 * M_PI;
      }

      int ring_idx = static_cast<int>(std::floor((r - min_r_) / radial_step));
      int sect_idx = static_cast<int>(std::floor(angle / sector_step));
      ring_idx = std::clamp(ring_idx, 0, nr_ - 1);
      sect_idx = std::clamp(sect_idx, 0, ns_ - 1);

      const float h = static_cast<float>(pt.z + z_offset_);
      if (h > sc(ring_idx, sect_idx)) {
        sc(ring_idx, sect_idx) = h;
      }
    }
    return sc;
  }

  Eigen::VectorXf makeRingKey(const Eigen::MatrixXf& sc) const {
    Eigen::VectorXf rk = Eigen::VectorXf::Zero(nr_);
    for (int r = 0; r < nr_; ++r) {
      int nonzero = 0;
      float sum = 0.0f;
      for (int s = 0; s < ns_; ++s) {
        if (sc(r, s) > 0.0f) {
          sum += sc(r, s);
          ++nonzero;
        }
      }
      rk(r) = (nonzero > 0) ? (sum / static_cast<float>(ns_)) : 0.0f;
    }
    return rk;
  }

  void addKeyframe(int id, double timestamp, const Eigen::Matrix4f& pose,
                   const Eigen::MatrixXf& desc) {
    ScanContextEntry e;
    e.id = id;
    e.timestamp = timestamp;
    e.pose = pose;
    e.descriptor = desc;
    e.ring_key = makeRingKey(desc);
    entries_.push_back(std::move(e));
  }

  const std::vector<ScanContextEntry>& entries() const { return entries_; }

  /**
   * @brief Compute minimal cosine distance across all circular sector shifts.
   * @return {distance in [0, 1], best yaw offset in radians (query relative to candidate)}
   */
  std::pair<double, double> distanceWithShift(const Eigen::MatrixXf& q,
                                              const Eigen::MatrixXf& c) const {
    double best_sim = -1.0;
    int best_shift = 0;

    for (int shift = 0; shift < ns_; ++shift) {
      double sim_sum = 0.0;
      int valid_cols = 0;
      for (int s = 0; s < ns_; ++s) {
        const int cs = (s + shift) % ns_;
        const auto q_col = q.col(s);
        const auto c_col = c.col(cs);
        const float nq = q_col.norm();
        const float nc = c_col.norm();
        if (nq > 1e-5f && nc > 1e-5f) {
          sim_sum += static_cast<double>(q_col.dot(c_col) / (nq * nc));
          ++valid_cols;
        }
      }
      if (valid_cols > 0) {
        const double mean_sim = sim_sum / static_cast<double>(valid_cols);
        if (mean_sim > best_sim) {
          best_sim = mean_sim;
          best_shift = shift;
        }
      }
    }

    if (best_sim < 0.0) {
      return {1.0, 0.0};
    }
    const double yaw_rad = static_cast<double>(best_shift) * (2.0 * M_PI / static_cast<double>(ns_));
    return {1.0 - best_sim, yaw_rad};
  }

  struct MatchResult {
    int index = -1;
    int keyframe_id = -1;
    double distance = 1.0;
    double yaw_diff_rad = 0.0;
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
  };

  /**
   * @brief Detect top loop-closure or global relocalization matches.
   * @param exclude_recent_n Ignore the latest N entries (set 0 for localization DB lookup).
   */
  std::vector<MatchResult> queryTopK(const Eigen::MatrixXf& query_desc,
                                     int exclude_recent_n,
                                     int rk_candidates = 10,
                                     int top_k_out = 3) const {
    std::vector<MatchResult> out;
    if (static_cast<int>(entries_.size()) <= exclude_recent_n) {
      return out;
    }

    const int search_end = static_cast<int>(entries_.size()) - exclude_recent_n;
    const Eigen::VectorXf q_rk = makeRingKey(query_desc);

    std::vector<std::pair<float, int>> rk_dists;
    rk_dists.reserve(search_end);
    for (int i = 0; i < search_end; ++i) {
      rk_dists.emplace_back((q_rk - entries_[i].ring_key).squaredNorm(), i);
    }
    const int n_cand = std::min(rk_candidates, static_cast<int>(rk_dists.size()));
    std::partial_sort(rk_dists.begin(), rk_dists.begin() + n_cand, rk_dists.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

    for (int k = 0; k < n_cand; ++k) {
      const int idx = rk_dists[k].second;
      const auto [dist, yaw] = distanceWithShift(query_desc, entries_[idx].descriptor);
      MatchResult mr;
      mr.index = idx;
      mr.keyframe_id = entries_[idx].id;
      mr.distance = dist;
      mr.yaw_diff_rad = yaw;
      mr.pose = entries_[idx].pose;
      out.push_back(mr);
    }

    std::sort(out.begin(), out.end(),
              [](const MatchResult& a, const MatchResult& b) { return a.distance < b.distance; });
    if (static_cast<int>(out.size()) > top_k_out) {
      out.resize(top_k_out);
    }
    return out;
  }

  bool saveDatabase(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
      return false;
    }
    ofs << nr_ << " " << ns_ << " " << min_r_ << " " << max_r_ << " " << z_offset_
        << " " << entries_.size() << "\n";
    for (const auto& e : entries_) {
      ofs << e.id << " " << e.timestamp;
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          ofs << " " << e.pose(r, c);
        }
      }
      for (int r = 0; r < nr_; ++r) {
        for (int s = 0; s < ns_; ++s) {
          ofs << " " << e.descriptor(r, s);
        }
      }
      ofs << "\n";
    }
    return true;
  }

  bool loadDatabase(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
      return false;
    }
    size_t count = 0;
    if (!(ifs >> nr_ >> ns_ >> min_r_ >> max_r_ >> z_offset_ >> count)) {
      return false;
    }
    entries_.clear();
    entries_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      ScanContextEntry e;
      if (!(ifs >> e.id >> e.timestamp)) {
        return false;
      }
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          ifs >> e.pose(r, c);
        }
      }
      e.descriptor = Eigen::MatrixXf::Zero(nr_, ns_);
      for (int r = 0; r < nr_; ++r) {
        for (int s = 0; s < ns_; ++s) {
          ifs >> e.descriptor(r, s);
        }
      }
      e.ring_key = makeRingKey(e.descriptor);
      entries_.push_back(std::move(e));
    }
    return true;
  }

private:
  int nr_;
  int ns_;
  double min_r_;
  double max_r_;
  double z_offset_;
  std::vector<ScanContextEntry> entries_;
};

}  // namespace go2_slam
