// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <vector>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace pgo
{

struct GroundSegmentationConfig
{
    int scan_start_index{0};
    int scan_end_index{-1};
    double angle_threshold_deg{10.0};
    double plane_distance{0.12};
    double max_step_height{0.0};
    double plane_max_angle_deg{35.0};
    int plane_min_points{80};
    double max_ground_range_m{12.0};
    double max_seed_horizontal_gap_m{2.5};
    double wall_column_range_tol_m{0.25};
    double wall_column_min_z_span_m{0.20};
};

pcl::PointCloud<pcl::PointXYZI> segmentProjectedGround(
    const GroundSegmentationConfig &config,
    const pcl::PointCloud<pcl::PointXYZI> &projected,
    const std::vector<std::uint32_t> &projection_indices,
    int rows, int columns);

}  // namespace pgo
