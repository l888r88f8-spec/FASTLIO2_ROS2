#pragma once
#include "commons.h"
#include <cstdint>
#include <filesystem>
#include <limits>
#include <vector>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
#include <pcl/filters/voxel_grid.h>

struct ICPConfig
{
    double refine_scan_resolution = 0.1;
    double refine_map_resolution = 0.1;
    double refine_score_thresh = 0.1;
    int refine_max_iteration = 10;

    double rough_scan_resolution = 0.25;
    double rough_map_resolution = 0.25;
    double rough_score_thresh = 0.2;
    int rough_max_iteration = 5;
};

struct ICPObservability
{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool aligned = false;
    bool valid_info = false;
    double fitness_m2 = std::numeric_limits<double>::infinity();
    std::size_t source_points = 0;
    std::size_t inlier_count = 0;
    std::size_t normal_inlier_count = 0;
    double inlier_ratio = 0.0;
    double mean_abs_p2pl_residual_m = 0.0;
    double info_weight_scale = 1000.0;
    M3D H_trans = M3D::Zero();
    M3D H_rot = M3D::Zero();
    double lambda_min_trans = 0.0;
    double lambda_mid_trans = 0.0;
    double lambda_max_trans = 0.0;
    double lambda_min_xy = 0.0;
    double lambda_max_xy = 0.0;
    double lambda_min_rot = 0.0;
    V3D min_eigvec_trans = V3D(1.0, 0.0, 0.0);
    Eigen::Vector2d min_eigvec_xy = Eigen::Vector2d(1.0, 0.0);
};

class ICPLocalizer
{
public:
    ICPLocalizer(const ICPConfig &config);

    bool loadMap(const std::string &path);

    void setInput(const CloudType::Ptr &cloud);

    bool align(M4F &guess, double *fitness = nullptr, ICPObservability *obs = nullptr);
    ICPConfig &config() { return m_config; }
    CloudType::Ptr roughMap() { return m_rough_tgt; }
    CloudType::Ptr refineMap() { return m_refine_tgt; }


private:
    void computeTargetNormals();
    void computeObservability(
        const CloudType &aligned_cloud, const M4F &transform,
        double fitness, bool aligned, ICPObservability &obs) const;

    ICPConfig m_config;
    pcl::VoxelGrid<PointType> m_voxel_filter;
    pcl::IterativeClosestPoint<PointType, PointType> m_refine_icp;
    pcl::IterativeClosestPoint<PointType, PointType> m_rough_icp;
    CloudType::Ptr m_refine_inp;
    CloudType::Ptr m_rough_inp;
    CloudType::Ptr m_refine_tgt;
    CloudType::Ptr m_rough_tgt;
    pcl::KdTreeFLANN<PointType> m_refine_kdtree;
    std::vector<V3F> m_refine_tgt_normals;
    std::vector<std::uint8_t> m_refine_tgt_normal_valid;
    std::string m_pcd_path;
};
