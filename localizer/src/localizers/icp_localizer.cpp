#include "icp_localizer.h"
#include <algorithm>
#include <cmath>

ICPLocalizer::ICPLocalizer(const ICPConfig &config) : m_config(config)
{
    m_refine_inp.reset(new CloudType);
    m_refine_tgt.reset(new CloudType);
    m_rough_inp.reset(new CloudType);
    m_rough_tgt.reset(new CloudType);
}
void ICPLocalizer::computeTargetNormals()
{
    const std::size_t n = m_refine_tgt->size();
    m_refine_tgt_normals.assign(n, V3F::Zero());
    m_refine_tgt_normal_valid.assign(n, 0U);
    if (n < 6)
        return;
    m_refine_kdtree.setInputCloud(m_refine_tgt);
    static constexpr int kNeighbors = 10;
    static constexpr float kMaxNeighborDistSq = 1.0f;  // 1.0 m radius
    std::vector<int> indices(kNeighbors);
    std::vector<float> sq_dists(kNeighbors);
    for (std::size_t i = 0; i < n; ++i)
    {
        const int found = m_refine_kdtree.nearestKSearch(m_refine_tgt->points[i], kNeighbors, indices, sq_dists);
        if (found < 5)
            continue;
        V3F mean = V3F::Zero();
        int valid_k = 0;
        for (int k = 0; k < found; ++k)
        {
            if (sq_dists[k] > kMaxNeighborDistSq)
                continue;
            const auto &pt = m_refine_tgt->points[indices[k]];
            mean += V3F(pt.x, pt.y, pt.z);
            ++valid_k;
        }
        if (valid_k < 5)
            continue;
        mean /= static_cast<float>(valid_k);
        M3F cov = M3F::Zero();
        for (int k = 0; k < found; ++k)
        {
            if (sq_dists[k] > kMaxNeighborDistSq)
                continue;
            const auto &pt = m_refine_tgt->points[indices[k]];
            const V3F d = V3F(pt.x, pt.y, pt.z) - mean;
            cov.noalias() += d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<M3F> solver(cov);
        if (solver.info() != Eigen::Success)
            continue;
        const V3F evals = solver.eigenvalues();
        const float sum = evals(0) + evals(1) + evals(2);
        if (sum <= 1e-6f || evals(1) <= 1e-5f)
            continue;
        // Require planar neighborhood (reject 1D collinear edges / diffuse noise blobs)
        if ((evals(0) / sum) > 0.12f)
            continue;
        const V3F normal = solver.eigenvectors().col(0).normalized();
        if (normal.allFinite())
        {
            m_refine_tgt_normals[i] = normal;
            m_refine_tgt_normal_valid[i] = 1U;
        }
    }
}

void ICPLocalizer::computeObservability(
    const CloudType &aligned_cloud, const M4F &transform,
    double fitness, bool aligned, ICPObservability &obs) const
{
    obs = ICPObservability{};
    obs.aligned = aligned;
    obs.fitness_m2 = fitness;
    obs.source_points = aligned_cloud.size();
    if (aligned_cloud.empty() || m_refine_tgt->empty() || m_refine_tgt_normals.size() != m_refine_tgt->size())
        return;

    static constexpr float kInlierMaxDistSq = 0.25f;  // 0.50 m
    static constexpr double kCauchyScale = 0.05;
    static constexpr double kInvCauchyScaleSq = 1.0 / (kCauchyScale * kCauchyScale);
    const double info_scale = obs.info_weight_scale;
    const V3D center(transform(0, 3), transform(1, 3), transform(2, 3));

    std::vector<int> idx(1);
    std::vector<float> sq_d(1);
    M3D H_t = M3D::Zero();
    M3D H_r = M3D::Zero();
    std::size_t inliers = 0;
    std::size_t normal_inliers = 0;
    double sum_abs_p2pl = 0.0;

    for (const auto &pt : aligned_cloud.points)
    {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;
        if (m_refine_kdtree.nearestKSearch(pt, 1, idx, sq_d) < 1)
            continue;
        if (sq_d[0] > kInlierMaxDistSq)
            continue;
        ++inliers;
        const std::size_t ti = static_cast<std::size_t>(idx[0]);
        if (!m_refine_tgt_normal_valid[ti])
            continue;
        const auto &q = m_refine_tgt->points[ti];
        const V3D n = m_refine_tgt_normals[ti].cast<double>();
        const V3D p(pt.x, pt.y, pt.z);
        const V3D diff(pt.x - q.x, pt.y - q.y, pt.z - q.z);
        const double p2pl = n.dot(diff);
        sum_abs_p2pl += std::fabs(p2pl);
        const double w = info_scale / (1.0 + p2pl * p2pl * kInvCauchyScaleSq);
        H_t.noalias() += w * (n * n.transpose());
        const V3D lever = (p - center).cross(n);
        H_r.noalias() += w * (lever * lever.transpose());
        ++normal_inliers;
    }

    obs.inlier_count = inliers;
    obs.normal_inlier_count = normal_inliers;
    obs.inlier_ratio = static_cast<double>(inliers) / static_cast<double>(std::max<std::size_t>(1, obs.source_points));
    if (normal_inliers < 3)
        return;

    obs.valid_info = true;
    obs.mean_abs_p2pl_residual_m = sum_abs_p2pl / static_cast<double>(normal_inliers);
    obs.H_trans = 0.5 * (H_t + H_t.transpose());
    obs.H_rot = 0.5 * (H_r + H_r.transpose());

    Eigen::SelfAdjointEigenSolver<M3D> eig_t(obs.H_trans);
    if (eig_t.info() == Eigen::Success)
    {
        const V3D ev = eig_t.eigenvalues();
        obs.lambda_min_trans = std::max(0.0, ev(0));
        obs.lambda_mid_trans = std::max(0.0, ev(1));
        obs.lambda_max_trans = std::max(0.0, ev(2));
        obs.min_eigvec_trans = eig_t.eigenvectors().col(0).normalized();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_xy(obs.H_trans.block<2, 2>(0, 0));
    if (eig_xy.info() == Eigen::Success)
    {
        const Eigen::Vector2d ev_xy = eig_xy.eigenvalues();
        obs.lambda_min_xy = std::max(0.0, ev_xy(0));
        obs.lambda_max_xy = std::max(0.0, ev_xy(1));
        obs.min_eigvec_xy = eig_xy.eigenvectors().col(0).normalized();
    }
    Eigen::SelfAdjointEigenSolver<M3D> eig_r(obs.H_rot);
    if (eig_r.info() == Eigen::Success)
    {
        obs.lambda_min_rot = std::max(0.0, eig_r.eigenvalues()(0));
    }
}

bool ICPLocalizer::loadMap(const std::string &path)
{
    if (!std::filesystem::exists(path))
    {
        std::cerr << "Map file not found: " << path << std::endl;
        return false;
    }
    pcl::PCDReader reader;
    CloudType::Ptr cloud(new CloudType);
    if (reader.read(path, *cloud) < 0 || cloud->empty())
        return false;
    if (m_config.refine_map_resolution > 0)
    {
        m_voxel_filter.setLeafSize(m_config.refine_map_resolution, m_config.refine_map_resolution, m_config.refine_map_resolution);
        m_voxel_filter.setInputCloud(cloud);
        m_voxel_filter.filter(*m_refine_tgt);
    }
    else
    {
        pcl::copyPointCloud(*cloud, *m_refine_tgt);
    }

    if (m_config.rough_map_resolution > 0)
    {
        m_voxel_filter.setLeafSize(m_config.rough_map_resolution, m_config.rough_map_resolution, m_config.rough_map_resolution);
        m_voxel_filter.setInputCloud(cloud);
        m_voxel_filter.filter(*m_rough_tgt);
    }
    else
    {
        pcl::copyPointCloud(*cloud, *m_rough_tgt);
    }
    if (m_rough_tgt->empty() || m_refine_tgt->empty())
        return false;
    m_rough_icp.setInputTarget(m_rough_tgt);
    m_refine_icp.setInputTarget(m_refine_tgt);
    computeTargetNormals();
    return true;
}
void ICPLocalizer::setInput(const CloudType::Ptr &cloud)
{
    if (m_config.refine_scan_resolution > 0)
    {
        m_voxel_filter.setLeafSize(m_config.refine_scan_resolution, m_config.refine_scan_resolution, m_config.refine_scan_resolution);
        m_voxel_filter.setInputCloud(cloud);
        m_voxel_filter.filter(*m_refine_inp);
    }
    else
    {
        pcl::copyPointCloud(*cloud, *m_refine_inp);
    }

    if (m_config.rough_scan_resolution > 0)
    {
        m_voxel_filter.setLeafSize(m_config.rough_scan_resolution, m_config.rough_scan_resolution, m_config.rough_scan_resolution);
        m_voxel_filter.setInputCloud(cloud);
        m_voxel_filter.filter(*m_rough_inp);
    }
    else
    {
        pcl::copyPointCloud(*cloud, *m_rough_inp);
    }
}

bool ICPLocalizer::align(M4F &guess, double *fitness, ICPObservability *obs)
{
    if (obs)
        *obs = ICPObservability{};
    CloudType::Ptr aligned_cloud(new CloudType);
    if (m_refine_tgt->size() < 3 || m_rough_tgt->size() < 3 ||
        m_refine_inp->size() < 3 || m_rough_inp->size() < 3)
        return false;
    m_rough_icp.setMaximumIterations(m_config.rough_max_iteration);
    m_rough_icp.setInputSource(m_rough_inp);
    m_rough_icp.align(*aligned_cloud, guess);
    const double rough_score = m_rough_icp.getFitnessScore();
    if (!m_rough_icp.hasConverged() || !std::isfinite(rough_score) || rough_score > m_config.rough_score_thresh)
    {
        if (obs)
        {
            obs->aligned = false;
            obs->fitness_m2 = rough_score;
            obs->source_points = m_rough_inp->size();
        }
        return false;
    }
    m_refine_icp.setMaximumIterations(m_config.refine_max_iteration);
    m_refine_icp.setInputSource(m_refine_inp);
    m_refine_icp.align(*aligned_cloud, m_rough_icp.getFinalTransformation());
    const double refine_score = m_refine_icp.getFitnessScore();
    const M4F final_tf = m_refine_icp.getFinalTransformation();
    const bool ok = m_refine_icp.hasConverged() && std::isfinite(refine_score) &&
                    refine_score <= m_config.refine_score_thresh && final_tf.allFinite();
    if (obs && final_tf.allFinite())
        computeObservability(*aligned_cloud, final_tf, refine_score, ok, *obs);
    if (!ok)
        return false;
    if (fitness)
        *fitness = refine_score;
    guess = final_tf;
    return true;
}
