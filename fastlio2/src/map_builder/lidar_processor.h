#pragma once
#include "commons.h"
#include "ieskf.h"
#include "ikd_Tree.h"
#include <cstdint>
#include <pcl/filters/voxel_grid.h>
#include <pcl/common/transforms.h>

struct LocalMap
{
    bool initialed = false;
    BoxPointType local_map_corner;
    Vec<BoxPointType> cub_to_rm;
};

struct ScanObservability
{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool valid = false;
    std::size_t scan_points = 0;
    std::size_t effective_points = 0;
    double effective_ratio = 0.0;
    double mean_abs_residual_m = 0.0;
    double lidar_cov_inv = 1000.0;
    M3D H_trans = M3D::Zero();
    M3D H_rot = M3D::Zero();
    double lambda_min_trans = 0.0;
    double lambda_mid_trans = 0.0;
    double lambda_max_trans = 0.0;
    double lambda_min_xy = 0.0;
    double lambda_max_xy = 0.0;
    double lambda_min_rot = 0.0;
    V3D min_eigvec_trans = V3D(1.0, 0.0, 0.0);
    V2D min_eigvec_xy = V2D(1.0, 0.0);
};

class LidarProcessor
{
public:
    LidarProcessor(Config &config, std::shared_ptr<IESKF> kf);

    void trimCloudMap();

    void incrCloudMap();

    void initCloudMap(PointVec &point_vec);

    void process(SyncPackage &package);

    void updateLossFunc(State &state, SharedState &share_data);

    static CloudType::Ptr transformCloud(CloudType::Ptr inp, const M3D &r, const V3D &t);
    M3D r_wl() { return m_kf->x().r_wi * m_kf->x().r_il; }
    V3D t_wl() { return m_kf->x().t_wi + m_kf->x().r_wi * m_kf->x().t_il; }
    bool hasObservability() const { return m_has_obs; }
    const ScanObservability &lastObservability() const { return m_last_obs; }

private:
    Config m_config;
    LocalMap m_local_map;
    std::shared_ptr<IESKF> m_kf;
    std::shared_ptr<KD_TREE<PointType>> m_ikdtree;
    CloudType::Ptr m_cloud_lidar;
    CloudType::Ptr m_cloud_down_lidar;
    CloudType::Ptr m_cloud_down_world;
    std::vector<std::uint8_t> m_point_selected_flag;
    CloudType::Ptr m_norm_vec;
    CloudType::Ptr m_effect_cloud_lidar;
    CloudType::Ptr m_effect_norm_vec;
    std::vector<PointVec> m_nearest_points;
    pcl::VoxelGrid<PointType> m_scan_filter;
    bool m_has_obs = false;
    bool m_map_healthy_seen = false;
    ScanObservability m_last_obs;
};
