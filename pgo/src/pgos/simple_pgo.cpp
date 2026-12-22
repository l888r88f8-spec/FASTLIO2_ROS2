#include "simple_pgo.h"

SimplePGO::SimplePGO(const Config &config) : m_config(config)
{
    gtsam::ISAM2Params isam2_params;
    isam2_params.relinearizeThreshold = 0.01;
    isam2_params.relinearizeSkip = 1;
    m_isam2 = std::make_shared<gtsam::ISAM2>(isam2_params);
    m_initial_values.clear();
    m_graph.resize(0);
    m_r_offset.setIdentity();
    m_t_offset.setZero();

    m_icp.setMaximumIterations(30);
    m_icp.setMaxCorrespondenceDistance(1.0);
    m_icp.setTransformationEpsilon(1e-6);
    m_icp.setEuclideanFitnessEpsilon(1e-6);
    m_icp.setRANSACIterations(0);
}

bool SimplePGO::isKeyPose(const PoseWithTime &pose)
{
    if (m_key_poses.size() == 0)
        return true;
    const KeyPoseWithCloud &last_item = m_key_poses.back();
    double delta_trans = (pose.t - last_item.t_local).norm();
    double delta_deg = Eigen::Quaterniond(pose.r).angularDistance(Eigen::Quaterniond(last_item.r_local)) * 57.324;
    if (delta_trans > m_config.key_pose_delta_trans || delta_deg > m_config.key_pose_delta_deg)
        return true;
    return false;
}
bool SimplePGO::addKeyPose(const CloudWithPose &cloud_with_pose)
{
    bool is_key_pose = isKeyPose(cloud_with_pose.pose);
    if (!is_key_pose)
        return false;
    size_t idx = m_key_poses.size();
    M3D init_r = m_r_offset * cloud_with_pose.pose.r;
    V3D init_t = m_r_offset * cloud_with_pose.pose.t + m_t_offset;
    // 添加初始值
    m_initial_values.insert(idx, gtsam::Pose3(gtsam::Rot3(init_r), gtsam::Point3(init_t)));
    if (idx == 0)
    {
        // 添加先验约束
        gtsam::noiseModel::Diagonal::shared_ptr noise = gtsam::noiseModel::Diagonal::Variances(gtsam::Vector6::Ones() * 1e-12);
        m_graph.add(gtsam::PriorFactor<gtsam::Pose3>(idx, gtsam::Pose3(gtsam::Rot3(init_r), gtsam::Point3(init_t)), noise));
    }
    else
    {
        // 添加里程计约束（per-keyframe 物理标准差：俯仰/横滚 0.002 rad，航向 0.004 rad，XY 0.015 m，Z 0.004 m）
        const KeyPoseWithCloud &last_item = m_key_poses.back();
        M3D r_between = last_item.r_local.transpose() * cloud_with_pose.pose.r;
        V3D t_between = last_item.r_local.transpose() * (cloud_with_pose.pose.t - last_item.t_local);
        gtsam::Vector6 odom_sigmas;
        odom_sigmas << 0.002, 0.002, 0.004, 0.015, 0.015, 0.004;
        gtsam::noiseModel::Diagonal::shared_ptr noise = gtsam::noiseModel::Diagonal::Sigmas(odom_sigmas);
        m_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(idx - 1, idx, gtsam::Pose3(gtsam::Rot3(r_between), gtsam::Point3(t_between)), noise));
    }
    KeyPoseWithCloud item;
    item.time = cloud_with_pose.pose.second;
    item.r_local = cloud_with_pose.pose.r;
    item.t_local = cloud_with_pose.pose.t;
    item.body_cloud = cloud_with_pose.cloud;
    item.projection_cells = cloud_with_pose.projection_cells;
    item.r_global = init_r;
    item.t_global = init_t;
    m_key_poses.push_back(item);
    return true;
}

CloudType::Ptr SimplePGO::getSubMap(int idx, int half_range, double resolution)
{
    assert(idx >= 0 && idx < static_cast<int>(m_key_poses.size()));
    int min_idx = std::max(0, idx - half_range);
    int max_idx = std::min(static_cast<int>(m_key_poses.size()) - 1, idx + half_range);

    CloudType::Ptr ret(new CloudType);
    for (int i = min_idx; i <= max_idx; i++)
    {

        CloudType::Ptr body_cloud = m_key_poses[i].body_cloud;
        CloudType::Ptr global_cloud(new CloudType);
        pcl::transformPointCloud(*body_cloud, *global_cloud, m_key_poses[i].t_global, Eigen::Quaterniond(m_key_poses[i].r_global));
        *ret += *global_cloud;
    }
    if (resolution > 0)
    {
        pcl::VoxelGrid<PointType> voxel_grid;
        voxel_grid.setLeafSize(resolution, resolution, resolution);
        voxel_grid.setInputCloud(ret);
        voxel_grid.filter(*ret);
    }
    return ret;
}

void SimplePGO::searchForLoopPairs()
{
    if (m_key_poses.size() < 10)
        return;
    if (m_config.min_loop_detect_duration > 0.0)
    {
        const double current_time = m_key_poses.back().time;
        if (m_last_loop_attempt_time >= 0.0 &&
            current_time - m_last_loop_attempt_time < m_config.min_loop_detect_duration)
            return;
        if (m_history_pairs.size() > 0)
        {
            double last_time = m_key_poses[m_history_pairs.back().second].time;
            if (current_time - last_time < m_config.min_loop_detect_duration)
                return;
        }
    }

    size_t cur_idx = m_key_poses.size() - 1;
    const KeyPoseWithCloud &last_item = m_key_poses.back();
    pcl::PointXYZ last_pose_pt;
    last_pose_pt.x = last_item.t_global(0);
    last_pose_pt.y = last_item.t_global(1);
    last_pose_pt.z = last_item.t_global(2);

    pcl::PointCloud<pcl::PointXYZ>::Ptr key_poses_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    for (size_t i = 0; i < m_key_poses.size() - 1; i++)
    {
        pcl::PointXYZ pt;
        pt.x = m_key_poses[i].t_global(0);
        pt.y = m_key_poses[i].t_global(1);
        pt.z = m_key_poses[i].t_global(2);
        key_poses_cloud->push_back(pt);
    }
    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
    kdtree.setInputCloud(key_poses_cloud);
    std::vector<int> ids;
    std::vector<float> sqdists;
    int neighbors = kdtree.radiusSearch(last_pose_pt, m_config.loop_search_radius, ids, sqdists);
    if (neighbors == 0)
        return;

    int loop_idx = -1;
    for (size_t i = 0; i < ids.size(); i++)
    {
        int idx = ids[i];
        if (std::abs(last_item.time - m_key_poses[idx].time) > m_config.loop_time_tresh &&
            std::abs(last_item.t_global(2) - m_key_poses[idx].t_global(2)) <= 0.30)
        {
            loop_idx = idx;
            break;
        }
    }

    if (loop_idx == -1)
        return;

    m_last_loop_attempt_time = last_item.time;

    CloudType::Ptr target_cloud = getSubMap(loop_idx, m_config.loop_submap_half_range, m_config.submap_resolution);
    const int source_half_range = std::min(2, m_config.loop_submap_half_range);
    CloudType::Ptr source_cloud = getSubMap(static_cast<int>(cur_idx), source_half_range, m_config.submap_resolution);
    if (source_cloud->empty() || target_cloud->empty())
        return;

    // Coarse-to-fine ICP (1.0 m -> 0.40 m) on local submaps to reject cross-wall and cross-level false loops.
    CloudType::Ptr align_coarse(new CloudType);
    m_icp.setInputSource(source_cloud);
    m_icp.setInputTarget(target_cloud);
    m_icp.align(*align_coarse);
    if (!m_icp.hasConverged() || align_coarse->empty())
        return;
    const M4F t_coarse = m_icp.getFinalTransformation();

    pcl::IterativeClosestPoint<PointType, PointType> icp_fine;
    icp_fine.setMaximumIterations(40);
    icp_fine.setMaxCorrespondenceDistance(0.40);
    icp_fine.setTransformationEpsilon(1e-6);
    icp_fine.setEuclideanFitnessEpsilon(1e-6);
    icp_fine.setRANSACIterations(0);
    icp_fine.setInputSource(align_coarse);
    icp_fine.setInputTarget(target_cloud);
    CloudType::Ptr align_cloud(new CloudType);
    icp_fine.align(*align_cloud);

    if (!icp_fine.hasConverged() || align_cloud->empty())
        return;

    const double fitness = icp_fine.getFitnessScore(0.40);
    const double max_fitness = std::min(m_config.loop_score_tresh, 0.04);
    if (fitness > max_fitness)
        return;

    // Require tight geometric overlap (inlier ratio within 0.20 m >= 65%) to reject partial/cross-wall false loops.
    pcl::KdTreeFLANN<PointType> target_kdtree;
    target_kdtree.setInputCloud(target_cloud);
    std::vector<int> nn_idx(1);
    std::vector<float> nn_sqdist(1);
    size_t inlier_count = 0;
    constexpr float kLoopInlierSqDist = 0.20f * 0.20f;
    for (const auto &pt : align_cloud->points)
    {
        if (target_kdtree.nearestKSearch(pt, 1, nn_idx, nn_sqdist) > 0 && nn_sqdist[0] <= kLoopInlierSqDist)
            ++inlier_count;
    }
    const double inlier_ratio = static_cast<double>(inlier_count) / static_cast<double>(align_cloud->size());
    if (inlier_ratio < 0.65)
        return;

    const M4F loop_transform = icp_fine.getFinalTransformation() * t_coarse;
    const M3D r_corr = loop_transform.block<3, 3>(0, 0).cast<double>();
    const V3D t_corr = loop_transform.block<3, 1>(0, 3).cast<double>();
    const M3D r_refined = r_corr * m_key_poses[cur_idx].r_global;
    const V3D t_refined = r_corr * m_key_poses[cur_idx].t_global + t_corr;
    const V3D pos_delta = t_refined - m_key_poses[cur_idx].t_global;
    const double corr_xy = std::hypot(pos_delta(0), pos_delta(1));
    const double corr_z = std::abs(pos_delta(2));
    const double corr_rot_deg = std::abs(Eigen::AngleAxisd(r_corr).angle()) * 180.0 / M_PI;
    const double cos_tilt = std::clamp(m_key_poses[cur_idx].r_global.col(2).dot(r_refined.col(2)), -1.0, 1.0);
    const double corr_tilt_deg = std::acos(cos_tilt) * 180.0 / M_PI;
    if (corr_xy > 1.2 || corr_z > 0.25 || corr_rot_deg > 12.0 || corr_tilt_deg > 3.0)
        return;

    LoopPair one_pair;
    one_pair.source_id = cur_idx;
    one_pair.target_id = loop_idx;
    one_pair.score = fitness;
    const M3D r_rel = m_key_poses[loop_idx].r_global.transpose() * r_refined;
    one_pair.r_offset = Eigen::Quaterniond(r_rel).normalized().toRotationMatrix();
    one_pair.t_offset = m_key_poses[loop_idx].r_global.transpose() * (t_refined - m_key_poses[loop_idx].t_global);
    m_cache_pairs.push_back(one_pair);
    m_history_pairs.emplace_back(one_pair.target_id, one_pair.source_id);
}

void SimplePGO::smoothAndUpdate()
{
    bool has_loop = !m_cache_pairs.empty();
    // 添加回环因子（带 Huber 鲁棒核，与里程计噪声量级匹配）
    if (has_loop)
    {
        for (LoopPair &pair : m_cache_pairs)
        {
            const double rms = std::sqrt(std::max(1e-4, pair.score));
            const double sigma_t = std::clamp(rms * 0.25, 0.015, 0.05);
            const double sigma_r = std::clamp(rms * 0.10, 0.005, 0.02);
            gtsam::Vector6 loop_sigmas;
            loop_sigmas << sigma_r, sigma_r, sigma_r, sigma_t, sigma_t, sigma_t;
            auto robust_noise = gtsam::noiseModel::Robust::Create(
                gtsam::noiseModel::mEstimator::Huber::Create(1.345),
                gtsam::noiseModel::Diagonal::Sigmas(loop_sigmas));
            m_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(pair.target_id, pair.source_id,
                                                           gtsam::Pose3(gtsam::Rot3(pair.r_offset),
                                                                        gtsam::Point3(pair.t_offset)),
                                                           robust_noise));
        }
        std::vector<LoopPair>().swap(m_cache_pairs);
    }
    // smooth and mapping
    m_isam2->update(m_graph, m_initial_values);
    m_isam2->update();
    if (has_loop)
    {
        m_isam2->update();
        m_isam2->update();
        m_isam2->update();
        m_isam2->update();
    }
    m_graph.resize(0);
    m_initial_values.clear();

    // update key poses
    gtsam::Values estimate_values = m_isam2->calculateBestEstimate();
    for (size_t i = 0; i < m_key_poses.size(); i++)
    {
        gtsam::Pose3 pose = estimate_values.at<gtsam::Pose3>(i);
        m_key_poses[i].r_global = pose.rotation().matrix().cast<double>();
        m_key_poses[i].t_global = pose.translation().matrix().cast<double>();
    }
    // update offset
    const KeyPoseWithCloud &last_item = m_key_poses.back();
    m_r_offset = last_item.r_global * last_item.r_local.transpose();
    m_t_offset = last_item.t_global - m_r_offset * last_item.t_local;
}
