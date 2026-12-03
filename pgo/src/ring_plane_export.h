#pragma once

#include <yaml-cpp/yaml.h>
#include "lio_sam/current_ground_segmenter.h"
#include "pgos/simple_pgo.h"

class RingPlaneExport
{
public:
    RingPlaneExport(const YAML::Node &settings, const YAML::Node &lidar_config);
    void appendGround(const KeyPoseWithCloud &keyframe, CloudType &ground_map) const;
    Eigen::Isometry3d imuFromLidar() const;

private:
    GroundSegmentationConfig config_;
    int rows_;
    int columns_;
    M3D imu_from_lidar_rotation_;
    V3D imu_from_lidar_translation_;
};
