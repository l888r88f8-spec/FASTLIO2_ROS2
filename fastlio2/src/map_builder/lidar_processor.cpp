#include "lidar_processor.h"

LidarProcessor::LidarProcessor(Config &config, std::shared_ptr<IESKF> kf) : m_config(config), m_kf(kf)
{
    m_ikdtree = std::make_shared<KD_TREE<PointType>>();
    m_ikdtree->set_downsample_param(m_config.map_resolution);
    m_cloud_down_lidar.reset(new CloudType);
    m_cloud_down_world.reset(new CloudType);
    m_norm_vec.reset(new CloudType);
    m_effect_cloud_lidar.reset(new CloudType);
    m_effect_norm_vec.reset(new CloudType);

    if (m_config.scan_resolution > 0.0)
    {
        m_scan_filter.setLeafSize(m_config.scan_resolution, m_config.scan_resolution, m_config.scan_resolution);
    }

    m_kf->setLossFunction([&](State &s, SharedState &d)
                          { updateLossFunc(s, d); });
    m_kf->setStopFunction([&](const V21D &delta) -> bool
                          { V3D rot_delta = delta.block<3, 1>(0, 0);
                            V3D t_delta = delta.block<3, 1>(3, 0);
                            return (rot_delta.norm() * 57.3 < 0.01) && (t_delta.norm() * 100 < 0.015); });
}

void LidarProcessor::trimCloudMap()
{
    m_local_map.cub_to_rm.clear();
    const State &state = m_kf->x();
    Eigen::Vector3d pos_lidar = state.t_wi + state.r_wi * state.t_il;

    if (!m_local_map.initialed)
    {
        for (int i = 0; i < 3; i++)
        {
            m_local_map.local_map_corner.vertex_min[i] = pos_lidar[i] - m_config.cube_len / 2.0;
            m_local_map.local_map_corner.vertex_max[i] = pos_lidar[i] + m_config.cube_len / 2.0;
        }
        m_local_map.initialed = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    double det_thresh = m_config.move_thresh * m_config.det_range;
    for (int i = 0; i < 3; i++)
    {
        dist_to_map_edge[i][0] = fabs(pos_lidar(i) - m_local_map.local_map_corner.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_lidar(i) - m_local_map.local_map_corner.vertex_max[i]);

        if (dist_to_map_edge[i][0] <= det_thresh || dist_to_map_edge[i][1] <= det_thresh)
            need_move = true;
    }
    if (!need_move)
        return;
    BoxPointType new_corner, temp_corner;
    new_corner = m_local_map.local_map_corner;
    float mov_dist = std::max((m_config.cube_len - 2.0 * m_config.move_thresh * m_config.det_range) * 0.5 * 0.9, double(m_config.det_range * (m_config.move_thresh - 1)));

    for (int i = 0; i < 3; i++)
    {
        temp_corner = m_local_map.local_map_corner;
        if (dist_to_map_edge[i][0] <= det_thresh)
        {
            new_corner.vertex_max[i] -= mov_dist;
            new_corner.vertex_min[i] -= mov_dist;
            temp_corner.vertex_min[i] = m_local_map.local_map_corner.vertex_max[i] - mov_dist;
            m_local_map.cub_to_rm.push_back(temp_corner);
        }
        else if (dist_to_map_edge[i][1] <= det_thresh)
        {
            new_corner.vertex_max[i] += mov_dist;
            new_corner.vertex_min[i] += mov_dist;
            temp_corner.vertex_max[i] = m_local_map.local_map_corner.vertex_min[i] + mov_dist;
            m_local_map.cub_to_rm.push_back(temp_corner);
        }
    }
    m_local_map.local_map_corner = new_corner;

    PointVec points_history;
    m_ikdtree->acquire_removed_points(points_history);

    // 删除局部地图之外的点云
    if (m_local_map.cub_to_rm.size() > 0)
        m_ikdtree->Delete_Point_Boxes(m_local_map.cub_to_rm);
    return;
}

void LidarProcessor::incrCloudMap()
{
    if (m_cloud_down_lidar->empty())
        return;
    const State &state = m_kf->x();
    int size = m_cloud_down_lidar->size();
    PointVec point_to_add;
    PointVec point_no_need_downsample;
    for (int i = 0; i < size; i++)
    {
        const PointType &p = m_cloud_down_lidar->points[i];
        Eigen::Vector3d point(p.x, p.y, p.z);
        point = state.r_wi * (state.r_il * point + state.t_il) + state.t_wi;
        m_cloud_down_world->points[i].x = point(0);
        m_cloud_down_world->points[i].y = point(1);
        m_cloud_down_world->points[i].z = point(2);
        m_cloud_down_world->points[i].intensity = m_cloud_down_lidar->points[i].intensity;
        // 如果该点附近没有近邻点则需要添加到地图中
        if (m_nearest_points[i].empty())
        {
            point_to_add.push_back(m_cloud_down_world->points[i]);
            continue;
        }

        const PointVec &points_near = m_nearest_points[i];
        bool need_add = true;
        PointType downsample_result, mid_point;
        mid_point.x = std::floor(m_cloud_down_world->points[i].x / m_config.map_resolution) * m_config.map_resolution + 0.5 * m_config.map_resolution;
        mid_point.y = std::floor(m_cloud_down_world->points[i].y / m_config.map_resolution) * m_config.map_resolution + 0.5 * m_config.map_resolution;
        mid_point.z = std::floor(m_cloud_down_world->points[i].z / m_config.map_resolution) * m_config.map_resolution + 0.5 * m_config.map_resolution;

        // 如果该点所在的voxel没有点，则直接加入地图，且不需要降采样
        if (fabs(points_near[0].x - mid_point.x) > 0.5 * m_config.map_resolution && fabs(points_near[0].y - mid_point.y) > 0.5 * m_config.map_resolution && fabs(points_near[0].z - mid_point.z) > 0.5 * m_config.map_resolution)
        {
            point_no_need_downsample.push_back(m_cloud_down_world->points[i]);
            continue;
        }
        float dist = sq_dist(m_cloud_down_world->points[i], mid_point);

        for (int readd_i = 0; readd_i < m_config.near_search_num; readd_i++)
        {
            // 如果该点的近邻点较少，则需要加入到地图中
            if (points_near.size() < static_cast<size_t>(m_config.near_search_num))
                break;
            // 如果该点的近邻点距离voxel中心点的距离比该点距离voxel中心点更近，则不需要加入该点
            if (sq_dist(points_near[readd_i], mid_point) < dist)
            {
                need_add = false;
                break;
            }
        }
        if (need_add)
            point_to_add.push_back(m_cloud_down_world->points[i]);
    }
    m_ikdtree->Add_Points(point_to_add, true);
    m_ikdtree->Add_Points(point_no_need_downsample, false);
}

void LidarProcessor::initCloudMap(PointVec &point_vec)
{
    m_map_healthy_seen = false;
    if (m_config.map_resolution > 0.0 && !point_vec.empty())
    {
        CloudType::Ptr init_in(new CloudType);
        init_in->points = point_vec;
        init_in->width = static_cast<std::uint32_t>(init_in->points.size());
        init_in->height = 1;
        init_in->is_dense = true;

        CloudType init_down;
        pcl::VoxelGrid<PointType> init_filter;
        init_filter.setLeafSize(m_config.map_resolution, m_config.map_resolution, m_config.map_resolution);
        init_filter.setInputCloud(init_in);
        init_filter.filter(init_down);
        m_ikdtree->Build(init_down.points);
        return;
    }
    m_ikdtree->Build(point_vec);
}

void LidarProcessor::process(SyncPackage &package)
{
    // m_kf->setLossFunction([&](State &s, SharedState &d)
    //                       { updateLossFunc(s, d); });
    // m_kf->setStopFunction([&](const V21D &delta) -> bool
    //                       { V3D rot_delta = delta.block<3, 1>(0, 0);
    //                         V3D t_delta = delta.block<3, 1>(3, 0);
    //                         return (rot_delta.norm() * 57.3 < 0.01) && (t_delta.norm() * 100 < 0.015); });
    if (m_config.scan_resolution > 0.0)
    {
        m_scan_filter.setInputCloud(package.cloud);
        m_scan_filter.filter(*m_cloud_down_lidar);
    }
    else
    {
        pcl::copyPointCloud(*package.cloud, *m_cloud_down_lidar);
    }

    const auto point_count = m_cloud_down_lidar->size();
    if (point_count > m_cloud_down_world->size())
    {
        m_norm_vec->resize(point_count);
        m_effect_cloud_lidar->resize(point_count);
        m_effect_norm_vec->resize(point_count);
        m_nearest_points.resize(point_count);
        m_point_selected_flag.resize(point_count);
        m_cloud_down_world->resize(point_count);
    }

    trimCloudMap();
    m_kf->update();
    if (m_has_obs && m_last_obs.valid &&
        m_last_obs.effective_points >= 500 &&
        m_last_obs.effective_ratio >= 0.30 &&
        m_last_obs.mean_abs_residual_m <= 0.015)
    {
        m_map_healthy_seen = true;
    }
    const bool scan_noisy = m_map_healthy_seen && m_has_obs &&
        (!m_last_obs.valid ||
         m_last_obs.mean_abs_residual_m > 0.085 ||
         (m_last_obs.effective_ratio < 0.08 && m_last_obs.mean_abs_residual_m > 0.045));
    if (!scan_noisy)
    {
        incrCloudMap();
    }
}

void LidarProcessor::updateLossFunc(State &state, SharedState &share_data)
{
    static constexpr float kMaxNearSearchDist = 2.2361f;
    static constexpr double kPlaneFitThresh = 0.04;
    static constexpr double kMinScanNormalSqNorm = 0.64;  // |n_scan| >= 0.80 after voxel averaging
    static constexpr double kMinNormalCos = 0.85;         // <= ~31.8 deg between scan normal and map plane normal
    int size = m_cloud_down_lidar->size();
    bool has_scan_normals = false;
    for (int i = 0; i < size; i++)
    {
        const PointType &pt = m_cloud_down_lidar->points[i];
        const double nsq = static_cast<double>(pt.normal_x) * pt.normal_x +
                           static_cast<double>(pt.normal_y) * pt.normal_y +
                           static_cast<double>(pt.normal_z) * pt.normal_z;
        if (nsq > 0.25)
        {
            has_scan_normals = true;
            break;
        }
    }
    const M3D r_wl = state.r_wi * state.r_il;
#ifdef MP_EN
    omp_set_num_threads(MP_PROC_NUM);
#pragma omp parallel
    {
        std::vector<float> point_sq_dist;
        point_sq_dist.reserve(m_config.near_search_num);
#pragma omp for schedule(guided)
#else
    {
        std::vector<float> point_sq_dist;
        point_sq_dist.reserve(m_config.near_search_num);
#endif
        for (int i = 0; i < size; i++)
        {
            PointType &point_body = m_cloud_down_lidar->points[i];
            PointType &point_world = m_cloud_down_world->points[i];
            Eigen::Vector3d point_body_vec(point_body.x, point_body.y, point_body.z);
            Eigen::Vector3d point_world_vec = state.r_wi * (state.r_il * point_body_vec + state.t_il) + state.t_wi;
            point_world.x = point_world_vec(0);
            point_world.y = point_world_vec(1);
            point_world.z = point_world_vec(2);
            point_world.intensity = point_body.intensity;
            auto &points_near = m_nearest_points[i];
            m_ikdtree->Nearest_Search(point_world, m_config.near_search_num, points_near, point_sq_dist, kMaxNearSearchDist);
            if (points_near.size() >= static_cast<size_t>(m_config.near_search_num) && point_sq_dist[m_config.near_search_num - 1] <= 5)
                m_point_selected_flag[i] = true;
            else
                m_point_selected_flag[i] = false;
            if (!m_point_selected_flag[i])
                continue;

            Eigen::Vector3d scan_normal_w = Eigen::Vector3d::Zero();
            if (has_scan_normals)
            {
                const Eigen::Vector3d scan_normal_b(point_body.normal_x, point_body.normal_y, point_body.normal_z);
                const double nsq = scan_normal_b.squaredNorm();
                if (nsq < kMinScanNormalSqNorm)
                {
                    m_point_selected_flag[i] = false;
                    continue;
                }
                scan_normal_w = r_wl * (scan_normal_b / std::sqrt(nsq));
            }

            Eigen::Vector4d pabcd;
            m_point_selected_flag[i] = false;
            if (esti_plane(points_near, kPlaneFitThresh, pabcd))
            {
                if (has_scan_normals &&
                    std::fabs(scan_normal_w.dot(pabcd.head<3>())) < kMinNormalCos)
                {
                    continue;
                }
                double pd2 = pabcd(0) * point_world_vec(0) + pabcd(1) * point_world_vec(1) + pabcd(2) * point_world_vec(2) + pabcd(3);
                double s = 1 - 0.9 * std::fabs(pd2) / std::sqrt(point_body_vec.norm());
                if (s > 0.9)
                {
                    m_point_selected_flag[i] = true;
                    m_norm_vec->points[i].x = pabcd(0);
                    m_norm_vec->points[i].y = pabcd(1);
                    m_norm_vec->points[i].z = pabcd(2);
                    m_norm_vec->points[i].intensity = pd2;
                }
            }
        }
    }

    int effect_feat_num = 0;
    for (int i = 0; i < size; i++)
    {
        if (!m_point_selected_flag[i])
            continue;
        m_effect_cloud_lidar->points[effect_feat_num] = m_cloud_down_lidar->points[i];
        m_effect_norm_vec->points[effect_feat_num] = m_norm_vec->points[i];
        effect_feat_num++;
    }
    ScanObservability obs;
    obs.scan_points = static_cast<std::size_t>(std::max(0, size));
    obs.effective_points = static_cast<std::size_t>(std::max(0, effect_feat_num));
    obs.effective_ratio = (size > 0) ? (static_cast<double>(effect_feat_num) / static_cast<double>(size)) : 0.0;
    obs.lidar_cov_inv = m_config.lidar_cov_inv;

    if (effect_feat_num < 1)
    {
        share_data.valid = false;
        m_last_obs = obs;
        m_has_obs = true;
        std::cerr << "NO Effective Points!" << std::endl;
        return;
    }
    share_data.valid = true;
    share_data.H.setZero();
    share_data.b.setZero();
    static constexpr double kCauchyScale = 0.025;
    static constexpr double kInvCauchyScaleSq = 1.0 / (kCauchyScale * kCauchyScale);
    double sum_abs_pd2 = 0.0;
    if (!m_config.esti_il)
    {
        Eigen::Matrix<double, 6, 6> H6 = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> b6 = Eigen::Matrix<double, 6, 1>::Zero();
        Eigen::Matrix<double, 1, 6> J6;
        for (int i = 0; i < effect_feat_num; i++)
        {
            const PointType &laser_p = m_effect_cloud_lidar->points[i];
            const PointType &norm_p = m_effect_norm_vec->points[i];
            Eigen::Vector3d laser_p_vec(laser_p.x, laser_p.y, laser_p.z);
            Eigen::Vector3d norm_vec(norm_p.x, norm_p.y, norm_p.z);
            const double pd2 = static_cast<double>(norm_p.intensity);
            sum_abs_pd2 += std::fabs(pd2);
            const double weight = m_config.lidar_cov_inv / (1.0 + pd2 * pd2 * kInvCauchyScaleSq);
            J6.block<1, 3>(0, 0) = -norm_vec.transpose() * state.r_wi * Sophus::SO3d::hat(state.r_il * laser_p_vec + state.t_il);
            J6.block<1, 3>(0, 3) = norm_vec.transpose();
            H6.noalias() += J6.transpose() * (weight * J6);
            b6.noalias() += J6.transpose() * (weight * pd2);
        }
        share_data.H.block<6, 6>(0, 0) = H6;
        share_data.b.block<6, 1>(0, 0) = b6;
    }
    else
    {
        Eigen::Matrix<double, 1, 12> J;
        for (int i = 0; i < effect_feat_num; i++)
        {
            const PointType &laser_p = m_effect_cloud_lidar->points[i];
            const PointType &norm_p = m_effect_norm_vec->points[i];
            Eigen::Vector3d laser_p_vec(laser_p.x, laser_p.y, laser_p.z);
            Eigen::Vector3d norm_vec(norm_p.x, norm_p.y, norm_p.z);
            const double pd2 = static_cast<double>(norm_p.intensity);
            sum_abs_pd2 += std::fabs(pd2);
            const double weight = m_config.lidar_cov_inv / (1.0 + pd2 * pd2 * kInvCauchyScaleSq);
            J.block<1, 3>(0, 0) = -norm_vec.transpose() * state.r_wi * Sophus::SO3d::hat(state.r_il * laser_p_vec + state.t_il);
            J.block<1, 3>(0, 3) = norm_vec.transpose();
            J.block<1, 3>(0, 6) = -norm_vec.transpose() * state.r_wi * state.r_il * Sophus::SO3d::hat(laser_p_vec);
            J.block<1, 3>(0, 9) = norm_vec.transpose() * state.r_wi;
            share_data.H.noalias() += J.transpose() * (weight * J);
            share_data.b.noalias() += J.transpose() * (weight * pd2);
        }
    }

    obs.valid = true;
    obs.mean_abs_residual_m = sum_abs_pd2 / static_cast<double>(effect_feat_num);
    obs.H_rot = 0.5 * (share_data.H.block<3, 3>(0, 0) + share_data.H.block<3, 3>(0, 0).transpose());
    obs.H_trans = 0.5 * (share_data.H.block<3, 3>(3, 3) + share_data.H.block<3, 3>(3, 3).transpose());

    Eigen::SelfAdjointEigenSolver<M3D> eig_t(obs.H_trans);
    if (eig_t.info() == Eigen::Success)
    {
        const V3D evals = eig_t.eigenvalues();
        obs.lambda_min_trans = std::max(0.0, evals(0));
        obs.lambda_mid_trans = std::max(0.0, evals(1));
        obs.lambda_max_trans = std::max(0.0, evals(2));
        obs.min_eigvec_trans = eig_t.eigenvectors().col(0).normalized();
    }
    Eigen::SelfAdjointEigenSolver<M2D> eig_xy(obs.H_trans.block<2, 2>(0, 0));
    if (eig_xy.info() == Eigen::Success)
    {
        const V2D evals_xy = eig_xy.eigenvalues();
        obs.lambda_min_xy = std::max(0.0, evals_xy(0));
        obs.lambda_max_xy = std::max(0.0, evals_xy(1));
        obs.min_eigvec_xy = eig_xy.eigenvectors().col(0).normalized();
    }
    Eigen::SelfAdjointEigenSolver<M3D> eig_r(obs.H_rot);
    if (eig_r.info() == Eigen::Success)
    {
        obs.lambda_min_rot = std::max(0.0, eig_r.eigenvalues()(0));
    }
    m_last_obs = obs;
    m_has_obs = true;
}

CloudType::Ptr LidarProcessor::transformCloud(CloudType::Ptr inp, const M3D &r, const V3D &t)
{
    Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
    transform.block<3, 3>(0, 0) = r.cast<float>();
    transform.block<3, 1>(0, 3) = t.cast<float>();
    CloudType::Ptr ret(new CloudType);
    pcl::transformPointCloud(*inp, *ret, transform);
    return ret;
}
