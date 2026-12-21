#include "ring_plane_export.h"

#include <cmath>
#include <stdexcept>

RingPlaneExport::RingPlaneExport(const YAML::Node &settings, const YAML::Node &lidar_config)
    : rows_(lidar_config["scan_lines"].as<int>()),
      columns_(lidar_config["horizon_scan"].as<int>())
{
    if (lidar_config["lidar_type"].as<std::string>() != "hesai" ||
        lidar_config["esti_il"].as<bool>() || rows_ < 2 || rows_ > 256 ||
        columns_ < 1 || columns_ > 8192)
        throw std::invalid_argument("Ring-plane export requires a Hesai projection and fixed extrinsics");

    const auto rotation = lidar_config["r_il"].as<std::vector<double>>();
    const auto translation = lidar_config["t_il"].as<std::vector<double>>();
    if (rotation.size() != 9 || translation.size() != 3)
        throw std::invalid_argument("Expected nine values in r_il and three in t_il");
    imu_from_lidar_rotation_ = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(rotation.data());
    imu_from_lidar_translation_ = Eigen::Map<const V3D>(translation.data());
    if (!imu_from_lidar_rotation_.allFinite() || !imu_from_lidar_translation_.allFinite() ||
        !imu_from_lidar_rotation_.transpose().isApprox(imu_from_lidar_rotation_.inverse(), 1e-6) ||
        std::abs(imu_from_lidar_rotation_.determinant() - 1.0) > 1e-6)
        throw std::invalid_argument("Invalid lidar-to-IMU extrinsics");

    config_.scan_start_index = settings["scan_start_index"].as<int>(config_.scan_start_index);
    config_.scan_end_index = settings["scan_end_index"].as<int>(config_.scan_end_index);
    config_.angle_threshold_deg = settings["angle_threshold_deg"].as<double>(config_.angle_threshold_deg);
    config_.plane_distance = settings["plane_distance"].as<double>(config_.plane_distance);
    config_.max_step_height = settings["max_step_height"].as<double>(config_.max_step_height);
    config_.plane_max_angle_deg = settings["plane_max_angle_deg"].as<double>(config_.plane_max_angle_deg);
    config_.plane_min_points = settings["plane_min_points"].as<int>(config_.plane_min_points);
    config_.max_ground_range_m = settings["max_ground_range_m"].as<double>(config_.max_ground_range_m);
    config_.max_seed_horizontal_gap_m =
        settings["max_seed_horizontal_gap_m"].as<double>(config_.max_seed_horizontal_gap_m);
    config_.wall_column_range_tol_m =
        settings["wall_column_range_tol_m"].as<double>(config_.wall_column_range_tol_m);
    config_.wall_column_min_z_span_m =
        settings["wall_column_min_z_span_m"].as<double>(config_.wall_column_min_z_span_m);
}

Eigen::Isometry3d RingPlaneExport::imuFromLidar() const
{
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = imu_from_lidar_rotation_;
    transform.translation() = imu_from_lidar_translation_;
    return transform;
}

void RingPlaneExport::appendGround(const KeyPoseWithCloud &keyframe, CloudType &ground_map) const
{
    CloudType lidar_cloud;
    const M3D lidar_from_imu = imu_from_lidar_rotation_.transpose();
    const V3D lidar_translation = -lidar_from_imu * imu_from_lidar_translation_;
    pcl::transformPointCloud(*keyframe.body_cloud, lidar_cloud, lidar_translation,
                             Eigen::Quaterniond(lidar_from_imu));
    const auto ground = pgo::segmentProjectedGround(
        config_, lidar_cloud, keyframe.projection_cells, rows_, columns_);
    const M3D map_from_lidar = keyframe.r_global * imu_from_lidar_rotation_;
    const V3D map_translation = keyframe.r_global * imu_from_lidar_translation_ + keyframe.t_global;
    CloudType transformed;
    pcl::transformPointCloud(ground, transformed, map_translation,
                             Eigen::Quaterniond(map_from_lidar));
    ground_map += transformed;
}
