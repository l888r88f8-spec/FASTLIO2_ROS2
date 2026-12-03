#pragma once

#include <cstdint>
#include <vector>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include "map_builder/commons.h"

struct LidarScan
{
    double start_time;
    double end_time;
    CloudType::Ptr cloud;
    std::vector<std::uint32_t> projection_cells;
};

LidarScan readHesaiScan(const sensor_msgs::msg::PointCloud2 &message,
                       const Config &config, int rows, int columns);

sensor_msgs::msg::PointCloud2 encodeProjectedCloud(
    const CloudType &cloud, const std::vector<std::uint32_t> &projection_cells);
