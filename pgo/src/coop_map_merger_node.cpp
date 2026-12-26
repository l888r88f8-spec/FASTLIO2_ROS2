#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include "interface/msg/local_submap.hpp"
#include "interface/srv/save_map_options.hpp"
#include "map_export.h"
#include "pgos/commons.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std::chrono_literals;

namespace
{
Eigen::Isometry3d poseMsgToIsometry(const geometry_msgs::msg::Pose &msg)
{
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() = Eigen::Vector3d(msg.position.x, msg.position.y, msg.position.z);
    Eigen::Quaterniond q(msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z);
    if (q.norm() > 1e-9)
        q.normalize();
    else
        q = Eigen::Quaterniond::Identity();
    T.linear() = q.toRotationMatrix();
    return T;
}

Eigen::Isometry3d xyzrpyToIsometry(const std::vector<double> &v)
{
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    if (v.size() >= 3)
        T.translation() = Eigen::Vector3d(v[0], v[1], v[2]);
    if (v.size() >= 6)
    {
        const Eigen::AngleAxisd rz(v[5], Eigen::Vector3d::UnitZ());
        const Eigen::AngleAxisd ry(v[4], Eigen::Vector3d::UnitY());
        const Eigen::AngleAxisd rx(v[3], Eigen::Vector3d::UnitX());
        T.linear() = (rz * ry * rx).toRotationMatrix();
    }
    return T;
}

gtsam::Pose3 isometryToGtsam(const Eigen::Isometry3d &T)
{
    return gtsam::Pose3(gtsam::Rot3(T.linear()), gtsam::Point3(T.translation()));
}

Eigen::Isometry3d gtsamToIsometry(const gtsam::Pose3 &p)
{
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = p.rotation().matrix();
    T.translation() = p.translation();
    return T;
}

void voxelDownsample(CloudType &cloud, float leaf_size)
{
    if (leaf_size <= 0.0f || cloud.empty())
        return;
    pcl::VoxelGrid<PointType> vg;
    vg.setLeafSize(leaf_size, leaf_size, leaf_size);
    CloudType::Ptr input(new CloudType(std::move(cloud)));
    vg.setInputCloud(input);
    vg.filter(cloud);
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> transformedAabb(
    const Eigen::Vector3f &bmin,
    const Eigen::Vector3f &bmax,
    const Eigen::Isometry3d &T)
{
    Eigen::Vector3d wmin(std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::max());
    Eigen::Vector3d wmax(std::numeric_limits<double>::lowest(),
                         std::numeric_limits<double>::lowest(),
                         std::numeric_limits<double>::lowest());
    for (int ix = 0; ix < 2; ++ix)
        for (int iy = 0; iy < 2; ++iy)
            for (int iz = 0; iz < 2; ++iz)
            {
                Eigen::Vector3d c(ix ? bmax.x() : bmin.x(),
                                  iy ? bmax.y() : bmin.y(),
                                  iz ? bmax.z() : bmin.z());
                Eigen::Vector3d wc = T * c;
                wmin = wmin.cwiseMin(wc);
                wmax = wmax.cwiseMax(wc);
            }
    return {wmin, wmax};
}

double aabbOverlapAreaXY(
    const Eigen::Vector3d &min_a, const Eigen::Vector3d &max_a,
    const Eigen::Vector3d &min_b, const Eigen::Vector3d &max_b)
{
    const double ox = std::min(max_a.x(), max_b.x()) - std::max(min_a.x(), min_b.x());
    const double oy = std::min(max_a.y(), max_b.y()) - std::max(min_a.y(), min_b.y());
    if (ox <= 0.0 || oy <= 0.0)
        return 0.0;
    return ox * oy;
}

double computeInlierRatio(const CloudType &aligned_src, const CloudType::ConstPtr &target, double dist_thresh)
{
    if (aligned_src.empty() || !target || target->empty())
        return 0.0;
    pcl::KdTreeFLANN<PointType> kdtree;
    kdtree.setInputCloud(target);
    const float sq_thresh = static_cast<float>(dist_thresh * dist_thresh);
    std::vector<int> idx(1);
    std::vector<float> sq_dist(1);
    std::size_t inliers = 0;
    for (const auto &pt : aligned_src.points)
    {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;
        if (kdtree.nearestKSearch(pt, 1, idx, sq_dist) > 0 && sq_dist[0] <= sq_thresh)
            ++inliers;
    }
    return static_cast<double>(inliers) / static_cast<double>(aligned_src.size());
}

std::string jsonEscape(const std::string &s)
{
    std::ostringstream oss;
    for (char c : s)
    {
        if (c == '"' || c == '\\')
            oss << '\\';
        oss << c;
    }
    return oss.str();
}
}  // namespace

struct StoredSubmap
{
    std::string robot_id;
    unsigned char symbol_char = 'r';
    std::uint32_t submap_id = 0;
    builtin_interfaces::msg::Time stamp;
    double start_stamp_sec = 0.0;
    double end_stamp_sec = 0.0;
    Eigen::Isometry3d local_pose = Eigen::Isometry3d::Identity();   // T_{map_local <- submap}
    Eigen::Isometry3d odom_delta = Eigen::Isometry3d::Identity();   // T_{prev_submap <- this_submap}
    Eigen::Isometry3d global_pose = Eigen::Isometry3d::Identity();  // T_{map <- submap} (GTSAM optimized)
    Eigen::Vector3f bbox_min_local = Eigen::Vector3f::Zero();
    Eigen::Vector3f bbox_max_local = Eigen::Vector3f::Zero();
    CloudType::Ptr cloud;
    CloudType::Ptr ground_cloud;
};

struct LocalOdomSample
{
    double stamp_sec = 0.0;
    Eigen::Vector3d pos_local = Eigen::Vector3d::Zero();
};

struct PeerMaskCylinder
{
    float cx = 0.0f;
    float cy = 0.0f;
    float z_min = 0.0f;
    float z_max = 0.0f;
};

struct SubmapFillAnchor
{
    std::string robot_id;
    Eigen::Isometry3d global_pose = Eigen::Isometry3d::Identity();
};

struct CellKey2D
{
    std::int32_t ix = 0;
    std::int32_t iy = 0;
    bool operator==(const CellKey2D &o) const { return ix == o.ix && iy == o.iy; }
};

struct CellKey2DHash
{
    std::size_t operator()(const CellKey2D &k) const noexcept
    {
        const std::uint64_t a = static_cast<std::uint32_t>(k.ix);
        const std::uint64_t b = static_cast<std::uint32_t>(k.iy);
        return std::hash<std::uint64_t>{}((a << 32) ^ b);
    }
};

struct CellKey3D
{
    std::int32_t ix = 0;
    std::int32_t iy = 0;
    std::int32_t iz = 0;
    bool operator==(const CellKey3D &o) const { return ix == o.ix && iy == o.iy && iz == o.iz; }
};

struct CellKey3DHash
{
    std::size_t operator()(const CellKey3D &k) const noexcept
    {
        std::size_t h = static_cast<std::uint32_t>(k.ix);
        h = h * 0x9e3779b97f4a7c15ULL + static_cast<std::uint32_t>(k.iy);
        h = h * 0x9e3779b97f4a7c15ULL + static_cast<std::uint32_t>(k.iz);
        return h ^ (h >> 30);
    }
};

struct GroundLayerStats
{
    float gz_med = 0.0f;
    float gz_p85 = 0.0f;
};

using GroundHashGrid = std::unordered_map<CellKey2D, std::vector<GroundLayerStats>, CellKey2DHash>;

struct LayerConsistencyStat
{
    float gz = 0.0f;
    int obs_submaps = 0;
    int ground_only_submaps = 0;
};

struct TransformedSubmapClouds
{
    CloudType global_cloud;
    CloudType ground_cloud;
};

struct LoopEdgeRecord
{
    std::string robot_a;
    std::uint32_t submap_a = 0;
    std::string robot_b;
    std::uint32_t submap_b = 0;
    bool is_inter_robot = false;
    double fitness_m2 = 0.0;
    double inlier_ratio = 0.0;
    Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
    double sigma_r = 0.03;
    double sigma_t = 0.08;
    double sigma_z = 0.06;
};

class CoopMapMergerNode : public rclcpp::Node
{
public:
    CoopMapMergerNode() : Node("coop_map_merger")
    {
        m_global_frame = declare_parameter<std::string>("global_frame", "map");
        m_robots = declare_parameter<std::vector<std::string>>(
            "robots", std::vector<std::string>{"diff_drive", "ackermann"});
        m_anchor_robot = declare_parameter<std::string>("anchor_robot", "diff_drive");
        m_dynamic_anchor_enabled = declare_parameter<bool>("dynamic_anchor_enabled", true);
        m_effective_anchor = m_anchor_robot;
        m_map_voxel_size = static_cast<float>(std::max(0.03, declare_parameter<double>("map_voxel_size", 0.12)));
        m_ground_voxel_size = static_cast<float>(std::max(0.03, declare_parameter<double>("ground_voxel_size", 0.10)));
        m_obstacle_ground_clearance = declare_parameter<double>("obstacle_ground_clearance_m", 0.16);
        m_min_overlap_area = declare_parameter<double>("min_overlap_area_m2", 6.0);
        m_max_loop_center_dist = declare_parameter<double>("max_loop_center_dist_m", 12.0);
        m_coarse_icp_dist = declare_parameter<double>("coarse_icp_max_corr_dist_m", 1.5);
        m_fine_icp_dist = declare_parameter<double>("fine_icp_max_corr_dist_m", 0.45);
        m_max_icp_fitness = declare_parameter<double>("max_icp_fitness_m2", 0.08);
        m_inlier_dist_thresh = declare_parameter<double>("inlier_dist_thresh_m", 0.25);
        m_min_inlier_ratio = declare_parameter<double>("min_inlier_ratio", 0.50);
        m_max_corr_trans = declare_parameter<double>("max_correction_trans_m", 2.5);
        m_max_corr_rot_deg = declare_parameter<double>("max_correction_rot_deg", 25.0);
        m_inter_loop_submap_gap = static_cast<std::uint32_t>(
            std::max<std::int64_t>(1, declare_parameter<std::int64_t>("inter_loop_submap_gap", 2)));
        m_rebuild_period_sec = std::max(0.2, declare_parameter<double>("rebuild_period_sec", 1.0));
        m_soft_prior_xy = declare_parameter<double>("non_anchor_prior_sigma_xy_m", 0.35);
        m_soft_prior_z = declare_parameter<double>("non_anchor_prior_sigma_z_m", 0.35);
        m_soft_prior_rot = declare_parameter<double>("non_anchor_prior_sigma_rot_rad", 0.08);
        m_peer_mask_enabled = declare_parameter<bool>("peer_body_mask_enabled", true);
        m_peer_mask_radius = static_cast<float>(std::max(0.2, declare_parameter<double>("peer_body_mask_radius_m", 0.78)));
        m_peer_mask_z_min = static_cast<float>(declare_parameter<double>("peer_body_mask_z_min_m", 0.06));
        m_peer_mask_z_max = static_cast<float>(declare_parameter<double>("peer_body_mask_z_max_m", 1.20));
        m_peer_mask_time_pad = std::max(0.1, declare_parameter<double>("peer_body_mask_time_pad_sec", 0.8));

        m_dynamic_consistency_enabled = declare_parameter<bool>("dynamic_consistency_enabled", true);
        m_dynamic_consistency_cell = static_cast<float>(std::max(0.10, declare_parameter<double>("dynamic_consistency_cell_m", 0.25)));
        m_dynamic_consistency_max_h = static_cast<float>(std::max(0.30, declare_parameter<double>("dynamic_consistency_max_height_m", 1.05)));
        m_obstacle_p85_clearance = static_cast<float>(std::max(0.05, declare_parameter<double>("obstacle_ground_p85_clearance_m", 0.12)));
        m_obstacle_outlier_radius = static_cast<float>(std::max(0.0, declare_parameter<double>("obstacle_outlier_radius_m", 0.35)));
        m_obstacle_outlier_min_neighbors = static_cast<int>(std::max<std::int64_t>(0, declare_parameter<std::int64_t>("obstacle_outlier_min_neighbors", 3)));

        m_blind_spot_fill_enabled = declare_parameter<bool>("blind_spot_fill_enabled", true);
        m_blind_spot_fill_step = static_cast<float>(std::max(0.10, declare_parameter<double>("blind_spot_fill_step_m", 0.18)));
        m_blind_spot_chassis_radius = static_cast<float>(std::max(0.20, declare_parameter<double>("blind_spot_chassis_radius_m", 0.45)));
        m_blind_spot_obstacle_margin = static_cast<float>(std::max(0.10, declare_parameter<double>("blind_spot_obstacle_margin_m", 0.45)));
        m_blind_spot_obs_min_h = static_cast<float>(std::max(0.05, declare_parameter<double>("blind_spot_obstacle_min_height_m", 0.12)));
        m_blind_spot_obs_max_h = static_cast<float>(std::max(0.30, declare_parameter<double>("blind_spot_obstacle_max_height_m", 1.20)));
        m_blind_spot_drop_depth = static_cast<float>(std::max(0.10, declare_parameter<double>("blind_spot_drop_depth_m", 0.22)));
        m_blind_spot_existing_ground_skip = static_cast<float>(std::max(0.0, declare_parameter<double>("blind_spot_existing_ground_skip_m", 0.22)));

        // Assign unique GTSAM symbol prefixes and load initial poses in map frame
        std::set<unsigned char> used_chars;
        for (std::size_t i = 0; i < m_robots.size(); ++i)
        {
            const auto &r = m_robots[i];
            unsigned char ch = (!r.empty() && !used_chars.count(static_cast<unsigned char>(r[0])))
                                   ? static_cast<unsigned char>(r[0])
                                   : static_cast<unsigned char>('a' + i);
            while (used_chars.count(ch))
                ++ch;
            used_chars.insert(ch);
            m_robot_chars[r] = ch;

            std::vector<double> def_pose = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            if (r == "ackermann" && m_anchor_robot == "diff_drive")
                def_pose = {-2.30, 2.80, 0.31, 0.0, 0.0, 0.0};
            const auto init_vec = declare_parameter<std::vector<double>>("initial_poses." + r, def_pose);
            const double def_contact_h = (r == "ackermann") ? 0.296 : 0.1525;
            m_base_contact_height[r] = declare_parameter<double>("base_contact_heights." + r, def_contact_h);
            const double def_imu_contact_h = (r == "ackermann") ? 0.580 : 0.270;
            m_imu_contact_height[r] = declare_parameter<double>("imu_contact_heights." + r, def_imu_contact_h);
            const double def_fill_r = (r == "ackermann") ? 2.65 : 1.95;
            m_blind_spot_fill_radius[r] = std::max(0.0, declare_parameter<double>("blind_spot_fill_radii." + r, def_fill_r));
            const Eigen::Isometry3d T_init = xyzrpyToIsometry(init_vec);
            m_initial_poses[r] = T_init;
            m_map_from_local_tf[r] = T_init;
            m_seen_odom.try_emplace(r, false);
            m_has_submaps.try_emplace(r, false);
            m_session_id_offset[r] = 0;
            m_has_session_submap0[r] = false;
            m_last_known_global_pose[r] = T_init;
            m_last_inter_loop_submap[r] = -1000;
            RCLCPP_INFO(get_logger(),
                        "Registered robot '%s' (sym='%c', anchor=%s): init_map_from_local=(%.3f, %.3f, %.3f)",
                        r.c_str(), ch, (r == m_anchor_robot ? "yes" : "no"),
                        T_init.translation().x(), T_init.translation().y(), T_init.translation().z());
        }

        gtsam::ISAM2Params isam_params;
        isam_params.relinearizeThreshold = 0.01;
        isam_params.relinearizeSkip = 1;
        m_isam2 = std::make_shared<gtsam::ISAM2>(isam_params);

        m_tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(*this);

        const auto latched_qos = rclcpp::QoS(1).reliable().transient_local();
        m_global_cloud_pub = create_publisher<sensor_msgs::msg::PointCloud2>("/coop_map/global_cloud", latched_qos);
        m_ground_cloud_pub = create_publisher<sensor_msgs::msg::PointCloud2>("/coop_map/ground_cloud", latched_qos);
        m_obstacle_cloud_pub = create_publisher<sensor_msgs::msg::PointCloud2>("/coop_map/obstacle_cloud", latched_qos);
        m_loop_markers_pub = create_publisher<visualization_msgs::msg::MarkerArray>("/coop_map/loop_markers", latched_qos);
        m_status_pub = create_publisher<std_msgs::msg::String>("/coop_map/status", latched_qos);

        m_save_srv = create_service<interface::srv::SaveMapOptions>(
            "/coop_map/save_maps",
            std::bind(&CoopMapMergerNode::onSaveMaps, this, std::placeholders::_1, std::placeholders::_2));

        for (const auto &r : m_robots)
        {
            const std::string topic = "/" + r + "/pgo/submap";
            m_submap_subs.push_back(create_subscription<interface::msg::LocalSubmap>(
                topic, rclcpp::QoS(20).reliable(),
                [this](const interface::msg::LocalSubmap::ConstSharedPtr msg) {
                    {
                        std::lock_guard<std::mutex> lock(m_queue_mutex);
                        m_pending_submaps.push_back(msg);
                    }
                    m_queue_cv.notify_one();
                }));
            RCLCPP_INFO(get_logger(), "Subscribed to %s", topic.c_str());

            const std::string odom_topic = "/" + r + "/pgo/base_odom";
            m_odom_subs.push_back(create_subscription<nav_msgs::msg::Odometry>(
                odom_topic, rclcpp::QoS(20).reliable(),
                [this, r](const nav_msgs::msg::Odometry::ConstSharedPtr msg) {
                    const double t = rclcpp::Time(msg->header.stamp).seconds();
                    const Eigen::Vector3d p(
                        msg->pose.pose.position.x,
                        msg->pose.pose.position.y,
                        msg->pose.pose.position.z);
                    if (!p.allFinite())
                        return;
                    m_seen_odom.at(r).store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(m_odom_mutex);
                    auto &hist = m_odom_history[r];
                    if (hist.empty() ||
                        (p - hist.back().pos_local).norm() >= 0.15 ||
                        std::fabs(t - hist.back().stamp_sec) >= 0.30)
                    {
                        hist.push_back(LocalOdomSample{t, p});
                        if (hist.size() > 4000)
                            hist.pop_front();
                    }
                }));
        }

        m_tf_timer = create_wall_timer(100ms, std::bind(&CoopMapMergerNode::publishMapToLocalTFs, this));
        m_worker = std::thread(&CoopMapMergerNode::workerLoop, this);
        RCLCPP_INFO(get_logger(), "coop_map_merger started (%zu robots, global_frame=%s)",
                    m_robots.size(), m_global_frame.c_str());
    }

    ~CoopMapMergerNode() override
    {
        stopWorker();
    }

    void stopWorker()
    {
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            m_stop = true;
        }
        m_queue_cv.notify_all();
        if (m_worker.joinable())
            m_worker.join();
    }

private:
    bool isRobotPresentOutsideGraph(const std::string &robot) const
    {
        auto seen_it = m_seen_odom.find(robot);
        if (seen_it != m_seen_odom.end() && seen_it->second.load(std::memory_order_relaxed))
            return true;
        return count_publishers("/" + robot + "/pgo/submap") > 0 ||
               count_publishers("/" + robot + "/pgo/base_odom") > 0;
    }

    std::pair<std::string, Eigen::Isometry3d> resolveAnchorAndShift(
        const std::set<std::string> &present_robots,
        const std::string &preferred_if_anchor_absent) const
    {
        if (!m_dynamic_anchor_enabled ||
            present_robots.empty() ||
            present_robots.count(m_anchor_robot) > 0)
        {
            return {m_anchor_robot, Eigen::Isometry3d::Identity()};
        }
        std::string chosen = preferred_if_anchor_absent;
        if (chosen.empty() || m_initial_poses.find(chosen) == m_initial_poses.end())
        {
            chosen.clear();
            for (const auto &r : m_robots)
            {
                if (present_robots.count(r) > 0 && m_initial_poses.count(r) > 0)
                {
                    chosen = r;
                    break;
                }
            }
        }
        if (chosen.empty())
            return {m_anchor_robot, Eigen::Isometry3d::Identity()};
        return {chosen, m_initial_poses.at(chosen).inverse()};
    }

    void publishMapToLocalTFs()
    {
        Eigen::Isometry3d pre_lock_shift = Eigen::Isometry3d::Identity();
        if (!m_anchor_locked.load(std::memory_order_acquire) && m_dynamic_anchor_enabled)
        {
            std::set<std::string> present;
            for (const auto &r : m_robots)
            {
                if (isRobotPresentOutsideGraph(r))
                    present.insert(r);
            }
            pre_lock_shift = resolveAnchorAndShift(present, "").second;
        }

        std::vector<geometry_msgs::msg::TransformStamped> tfs;
        const auto stamp = now();
        {
            std::lock_guard<std::mutex> lock(m_tf_mutex);
            const bool locked = m_anchor_locked.load(std::memory_order_acquire);
            tfs.reserve(m_map_from_local_tf.size());
            for (const auto &[robot, T] : m_map_from_local_tf)
            {
                const Eigen::Isometry3d T_out = locked ? T : (pre_lock_shift * T);
                auto msg = tf2::eigenToTransform(T_out);
                msg.header.stamp = stamp;
                msg.header.frame_id = m_global_frame;
                msg.child_frame_id = robot + "/map_local";
                tfs.push_back(std::move(msg));
            }
        }
        if (!tfs.empty())
            m_tf_broadcaster->sendTransform(tfs);
    }

    void workerLoop()
    {
        auto last_rebuild = std::chrono::steady_clock::now() - 10s;
        while (true)
        {
            interface::msg::LocalSubmap::ConstSharedPtr msg;
            {
                std::unique_lock<std::mutex> lock(m_queue_mutex);
                m_queue_cv.wait_for(lock, 200ms, [&]() { return m_stop || !m_pending_submaps.empty(); });
                if (m_stop)
                    return;
                if (!m_pending_submaps.empty())
                {
                    msg = m_pending_submaps.front();
                    m_pending_submaps.pop_front();
                }
            }

            if (msg)
            {
                processSubmap(*msg);
                m_map_dirty = true;
            }

            const auto t_now = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(t_now - last_rebuild).count();
            if (m_map_dirty && dt >= m_rebuild_period_sec)
            {
                rebuildAndPublishMaps();
                last_rebuild = std::chrono::steady_clock::now();
                m_map_dirty = false;
            }
        }
    }

    void resetRobotSubmapsLocked(const std::string &robot)
    {
        RCLCPP_WARN(
            get_logger(),
            "Detected PGO restart for robot '%s' (received submap #0 with %zu existing submaps); "
            "clearing stale trajectory and rebuilding pose graph.",
            robot.c_str(), m_submaps[robot].size());

        m_submaps[robot].clear();
        m_has_submaps.at(robot).store(false, std::memory_order_relaxed);
        m_last_inter_loop_submap[robot] = -1000;
        m_loop_edges.erase(
            std::remove_if(
                m_loop_edges.begin(), m_loop_edges.end(),
                [&robot](const LoopEdgeRecord &e) {
                    return e.robot_a == robot || e.robot_b == robot;
                }),
            m_loop_edges.end());

        std::string surviving_robot;
        for (const auto &r : m_robots)
        {
            if (r != robot && !m_submaps[r].empty())
            {
                surviving_robot = r;
                break;
            }
        }

        gtsam::ISAM2Params isam_params;
        isam_params.relinearizeThreshold = 0.01;
        isam_params.relinearizeSkip = 1;
        m_isam2 = std::make_shared<gtsam::ISAM2>(isam_params);
        m_intra_loop_count = 0;
        m_inter_loop_count = 0;

        if (surviving_robot.empty())
        {
            // No other robot has submaps: full clean reset & unlock anchor for fresh re-anchoring.
            m_inter_icp_attempts = 0;
            m_last_icp_fitness = 0.0;
            m_last_icp_inlier_ratio = 0.0;
            m_effective_anchor = m_anchor_robot;
            m_origin_shift = Eigen::Isometry3d::Identity();
            m_session_id_offset[robot] = 0;
            m_has_session_submap0[robot] = false;
            {
                std::lock_guard<std::mutex> tf_lock(m_tf_mutex);
                for (const auto &r : m_robots)
                    m_map_from_local_tf[r] = m_initial_poses[r];
                m_anchor_locked.store(false, std::memory_order_release);
            }
            return;
        }

        // Preserve surviving robot(s) in the current global frame. If the restarted robot
        // was the effective anchor, transfer anchor authority to a surviving robot so the
        // rebuilt pose graph remains fully constrained.
        if (m_effective_anchor == robot)
        {
            m_effective_anchor = surviving_robot;
            RCLCPP_INFO(
                get_logger(),
                "Transferred effective anchor from restarted '%s' to surviving '%s'",
                robot.c_str(), m_effective_anchor.c_str());
        }

        gtsam::NonlinearFactorGraph rebuild_graph;
        gtsam::Values rebuild_values;
        for (const auto &[r, rmap] : m_submaps)
        {
            if (rmap.empty())
                continue;
            const unsigned char ch = m_robot_chars.at(r);
            bool first = true;
            std::uint32_t prev_id = 0;
            for (const auto &[sid, sm] : rmap)
            {
                const gtsam::Symbol key(ch, sid);
                rebuild_values.insert(key, isometryToGtsam(sm.global_pose));
                if (first)
                {
                    gtsam::Vector6 sigmas;
                    if (r == m_effective_anchor)
                        sigmas << 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4;
                    else
                        sigmas << m_soft_prior_rot, m_soft_prior_rot, m_soft_prior_rot,
                            m_soft_prior_xy, m_soft_prior_xy, m_soft_prior_z;
                    rebuild_graph.add(gtsam::PriorFactor<gtsam::Pose3>(
                        key, isometryToGtsam(sm.global_pose),
                        gtsam::noiseModel::Diagonal::Sigmas(sigmas)));
                    first = false;
                }
                else
                {
                    gtsam::Vector6 odom_sigmas;
                    odom_sigmas << 0.015, 0.015, 0.015, 0.05, 0.05, 0.03;
                    rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                        gtsam::Symbol(ch, prev_id), key, isometryToGtsam(sm.odom_delta),
                        gtsam::noiseModel::Diagonal::Sigmas(odom_sigmas)));
                }
                prev_id = sid;
            }
        }
        for (const auto &e : m_loop_edges)
        {
            if (!m_submaps[e.robot_a].count(e.submap_a) || !m_submaps[e.robot_b].count(e.submap_b))
                continue;
            gtsam::Vector6 loop_sigmas;
            loop_sigmas << e.sigma_r, e.sigma_r, e.sigma_r, e.sigma_t, e.sigma_t, e.sigma_z;
            auto robust_noise = gtsam::noiseModel::Robust::Create(
                gtsam::noiseModel::mEstimator::Huber::Create(1.345),
                gtsam::noiseModel::Diagonal::Sigmas(loop_sigmas));
            rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol(m_robot_chars.at(e.robot_a), e.submap_a),
                gtsam::Symbol(m_robot_chars.at(e.robot_b), e.submap_b),
                isometryToGtsam(e.delta),
                robust_noise));
            if (e.is_inter_robot)
                ++m_inter_loop_count;
            else
                ++m_intra_loop_count;
        }
        if (!rebuild_values.empty())
        {
            m_isam2->update(rebuild_graph, rebuild_values);
            m_isam2->update();
            refreshEstimatesLocked();
        }
        {
            std::lock_guard<std::mutex> tf_lock(m_tf_mutex);
            m_map_from_local_tf[robot] = m_origin_shift * m_initial_poses[robot];
        }
    }

    void processSubmap(const interface::msg::LocalSubmap &msg)
    {
        std::set<std::string> present_snapshot;
        if (!m_anchor_locked.load(std::memory_order_acquire) || msg.submap_id == 0)
        {
            for (const auto &r : m_robots)
            {
                if (isRobotPresentOutsideGraph(r))
                    present_snapshot.insert(r);
            }
            present_snapshot.insert(msg.robot_id);
        }

        bool clear_robot_odom_after = false;
        {
            std::lock_guard<std::mutex> lock(m_graph_mutex);
            const std::string &robot = msg.robot_id;
            auto sym_it = m_robot_chars.find(robot);
            if (sym_it == m_robot_chars.end())
            {
                RCLCPP_WARN(get_logger(), "Ignoring submap from unregistered robot '%s'", robot.c_str());
                return;
            }
            auto &r_submaps = m_submaps[robot];
            bool is_restarted_dual_session = false;

            if (msg.submap_id == 0 && !r_submaps.empty())
            {
                // Distinguish genuine PGO restart (new stamp) from duplicate delivery of submap #0.
                const double msg_stamp_sec = rclcpp::Time(msg.header.stamp).seconds();
                const double prev_s0_sec = m_has_session_submap0[robot]
                                               ? rclcpp::Time(m_session_submap0_stamp[robot]).seconds()
                                               : -1e9;
                const bool same_stamp =
                    m_has_session_submap0[robot] &&
                    ((msg.header.stamp.sec == m_session_submap0_stamp[robot].sec &&
                      msg.header.stamp.nanosec == m_session_submap0_stamp[robot].nanosec) ||
                     std::fabs(msg_stamp_sec - prev_s0_sec) <= 0.1);
                if (same_stamp)
                {
                    RCLCPP_WARN(get_logger(), "Duplicate submap %s#0 (same stamp) ignored", robot.c_str());
                    return;
                }

                bool has_surviving_peer = false;
                for (const auto &r : m_robots)
                {
                    if (r != robot && !m_submaps[r].empty())
                    {
                        has_surviving_peer = true;
                        break;
                    }
                }
                clear_robot_odom_after = true;
                if (!has_surviving_peer)
                {
                    // Single-robot PGO restart: perform clean full graph reset and re-anchor.
                    resetRobotSubmapsLocked(robot);
                }
                else
                {
                    // Dual-robot mid-session restart of one robot: preserve existing submaps & map
                    // coverage by advancing submap ID offset and starting a new session anchored
                    // weakly at the robot's last known global pose (so in-place restarts stay
                    // aligned and immediately qualify for cross-robot ICP loop closure).
                    const std::uint32_t next_offset = r_submaps.rbegin()->first + 1U;
                    m_session_id_offset[robot] = next_offset;
                    m_last_inter_loop_submap[robot] = -1000;
                    is_restarted_dual_session = true;
                    RCLCPP_WARN(
                        get_logger(),
                        "Detected dual-robot PGO restart for '%s' (new #0 stamp=%.2f vs prev=%.2f): "
                        "preserving %zu existing submaps with id_offset=%u, seeding at last known pose=(%.2f, %.2f, %.2f)",
                        robot.c_str(), msg_stamp_sec, prev_s0_sec, r_submaps.size(), next_offset,
                        m_last_known_global_pose[robot].translation().x(),
                        m_last_known_global_pose[robot].translation().y(),
                        m_last_known_global_pose[robot].translation().z());
                }
            }

            if (!m_anchor_locked.load(std::memory_order_acquire))
            {
                for (const auto &[r, rmap] : m_submaps)
                {
                    if (!rmap.empty())
                        present_snapshot.insert(r);
                }
                const auto [eff_anchor, shift] = resolveAnchorAndShift(present_snapshot, robot);
                m_effective_anchor = eff_anchor;
                m_origin_shift = shift;
                {
                    std::lock_guard<std::mutex> tf_lock(m_tf_mutex);
                    for (const auto &r : m_robots)
                        m_map_from_local_tf[r] = m_origin_shift * m_initial_poses[r];
                    m_anchor_locked.store(true, std::memory_order_release);
                }
                RCLCPP_INFO(
                    get_logger(),
                    "Locked effective anchor robot '%s' (configured='%s', origin_shift=(%.3f, %.3f, %.3f))",
                    m_effective_anchor.c_str(), m_anchor_robot.c_str(),
                    m_origin_shift.translation().x(),
                    m_origin_shift.translation().y(),
                    m_origin_shift.translation().z());
            }

            const unsigned char sym_ch = sym_it->second;
            const std::uint32_t session_offset = m_session_id_offset[robot];
            const std::uint32_t global_sid = session_offset + msg.submap_id;
            if (r_submaps.count(global_sid))
            {
                RCLCPP_WARN(get_logger(), "Duplicate submap %s#%u (global#%u) ignored",
                            robot.c_str(), msg.submap_id, global_sid);
                return;
            }
            if (msg.submap_id == 0)
            {
                m_session_submap0_stamp[robot] = msg.header.stamp;
                m_has_session_submap0[robot] = true;
            }

            StoredSubmap sm;
            sm.robot_id = robot;
            sm.symbol_char = sym_ch;
            sm.submap_id = global_sid;
            sm.stamp = msg.header.stamp;
            sm.end_stamp_sec = rclcpp::Time(msg.header.stamp).seconds();
            sm.start_stamp_sec = (r_submaps.empty() || is_restarted_dual_session)
                                     ? (sm.end_stamp_sec - 4.0)
                                     : std::prev(r_submaps.end())->second.end_stamp_sec;
            sm.local_pose = poseMsgToIsometry(msg.local_pose);
            sm.odom_delta = poseMsgToIsometry(msg.odom_delta);
            sm.bbox_min_local = Eigen::Vector3f(msg.bbox_min_local[0], msg.bbox_min_local[1], msg.bbox_min_local[2]);
            sm.bbox_max_local = Eigen::Vector3f(msg.bbox_max_local[0], msg.bbox_max_local[1], msg.bbox_max_local[2]);
            sm.cloud = CloudType::Ptr(new CloudType);
            sm.ground_cloud = CloudType::Ptr(new CloudType);
            pcl::fromROSMsg(msg.cloud, *sm.cloud);
            pcl::fromROSMsg(msg.ground_cloud, *sm.ground_cloud);

            const gtsam::Symbol key(sym_ch, global_sid);
            gtsam::NonlinearFactorGraph new_factors;
            gtsam::Values new_values;

            Eigen::Isometry3d init_global = Eigen::Isometry3d::Identity();
            if (r_submaps.empty())
            {
                const Eigen::Isometry3d effective_init = m_origin_shift * m_initial_poses[robot];
                init_global = effective_init * sm.local_pose;
                gtsam::Vector6 sigmas;
                if (robot == m_effective_anchor)
                    sigmas << 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4;
                else
                    sigmas << m_soft_prior_rot, m_soft_prior_rot, m_soft_prior_rot,
                        m_soft_prior_xy, m_soft_prior_xy, m_soft_prior_z;
                auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
                new_factors.add(gtsam::PriorFactor<gtsam::Pose3>(key, isometryToGtsam(init_global), prior_noise));
            }
            else if (is_restarted_dual_session)
            {
                // Seed restarted session at the robot's last known global pose with a relaxed
                // prior so cross-robot ICP can cleanly pull the new session into alignment.
                init_global = m_last_known_global_pose[robot] * sm.local_pose;
                gtsam::Vector6 sigmas;
                sigmas << std::max(0.35, m_soft_prior_rot),
                    std::max(0.35, m_soft_prior_rot),
                    std::max(0.35, m_soft_prior_rot),
                    std::max(2.0, m_soft_prior_xy),
                    std::max(2.0, m_soft_prior_xy),
                    std::max(0.5, m_soft_prior_z);
                auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
                new_factors.add(gtsam::PriorFactor<gtsam::Pose3>(key, isometryToGtsam(init_global), prior_noise));
            }
            else
            {
                // Chain from the immediately preceding submap in the current session
                const auto prev_it = std::prev(r_submaps.end());
                const auto &prev_sm = prev_it->second;
                const Eigen::Isometry3d odom_delta = poseMsgToIsometry(msg.odom_delta);
                init_global = prev_sm.global_pose * odom_delta;

                gtsam::Vector6 odom_sigmas;
                odom_sigmas << 0.015, 0.015, 0.015, 0.05, 0.05, 0.03;
                auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(odom_sigmas);
                new_factors.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol(sym_ch, prev_sm.submap_id), key, isometryToGtsam(odom_delta), odom_noise));
            }

            // Optional intra-robot loop closure forwarded from local PGO (scoped to current session)
            const std::uint32_t intra_target_global_sid = session_offset + msg.intra_loop_target_submap;
            if (msg.has_intra_loop && r_submaps.count(intra_target_global_sid))
            {
                const Eigen::Isometry3d loop_delta = poseMsgToIsometry(msg.intra_loop_delta);
                gtsam::Vector6 loop_sigmas;
                loop_sigmas << 0.03, 0.03, 0.03, 0.08, 0.08, 0.06;
                auto robust_noise = gtsam::noiseModel::Robust::Create(
                    gtsam::noiseModel::mEstimator::Huber::Create(1.345),
                    gtsam::noiseModel::Diagonal::Sigmas(loop_sigmas));
                new_factors.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol(sym_ch, intra_target_global_sid), key, isometryToGtsam(loop_delta), robust_noise));
                m_loop_edges.push_back(
                    {robot, intra_target_global_sid, robot, global_sid, false, 0.0, 1.0,
                     loop_delta, 0.03, 0.08, 0.06});
                ++m_intra_loop_count;
            }

            sm.global_pose = init_global;
            new_values.insert(key, isometryToGtsam(init_global));

            // Update graph with new submap node first
            m_isam2->update(new_factors, new_values);
            m_isam2->update();
            r_submaps.emplace(global_sid, std::move(sm));
            m_has_submaps.at(robot).store(true, std::memory_order_relaxed);
            refreshEstimatesLocked();

            // Check cross-robot AABB overlap & attempt coarse-to-fine ICP loop closure
            tryCrossRobotLoopLocked(robot, global_sid);
        }
        if (clear_robot_odom_after)
        {
            std::lock_guard<std::mutex> odom_lock(m_odom_mutex);
            m_odom_history[msg.robot_id].clear();
        }
    }

    CloudType::Ptr buildLocalTargetCloudLocked(
        const std::string &other_robot, std::uint32_t center_id, float voxel_size) const
    {
        const auto &other_map = m_submaps.at(other_robot);
        const auto &center_sm = other_map.at(center_id);
        const Eigen::Isometry3d T_center_inv = center_sm.global_pose.inverse();

        CloudType::Ptr merged(new CloudType);
        for (int delta = -1; delta <= 1; ++delta)
        {
            const std::int64_t nid = static_cast<std::int64_t>(center_id) + delta;
            if (nid < 0)
                continue;
            auto it = other_map.find(static_cast<std::uint32_t>(nid));
            if (it == other_map.end() || !it->second.cloud || it->second.cloud->empty())
                continue;
            if (delta == 0)
            {
                *merged += *(it->second.cloud);
            }
            else
            {
                const Eigen::Isometry3d T_rel = T_center_inv * it->second.global_pose;
                CloudType transformed;
                pcl::transformPointCloud(*(it->second.cloud), transformed, T_rel.matrix().cast<float>().eval());
                *merged += transformed;
            }
        }
        voxelDownsample(*merged, voxel_size);
        return merged;
    }

    void tryCrossRobotLoopLocked(const std::string &robot, std::uint32_t submap_id)
    {
        if (static_cast<std::int64_t>(submap_id) - m_last_inter_loop_submap[robot] <
            static_cast<std::int64_t>(m_inter_loop_submap_gap))
            return;

        const auto &cur_sm = m_submaps.at(robot).at(submap_id);
        if (!cur_sm.cloud || cur_sm.cloud->size() < 80)
            return;

        const auto [cur_min, cur_max] =
            transformedAabb(cur_sm.bbox_min_local, cur_sm.bbox_max_local, cur_sm.global_pose);

        // Find best overlapping submap from any other robot
        std::string best_other;
        std::uint32_t best_other_id = 0;
        double best_overlap = 0.0;
        for (const auto &[other_robot, other_map] : m_submaps)
        {
            if (other_robot == robot)
                continue;
            for (const auto &[oid, osm] : other_map)
            {
                if (!osm.cloud || osm.cloud->size() < 80)
                    continue;
                const double center_dist =
                    (cur_sm.global_pose.translation() - osm.global_pose.translation()).norm();
                if (center_dist > m_max_loop_center_dist)
                    continue;
                const auto [o_min, o_max] =
                    transformedAabb(osm.bbox_min_local, osm.bbox_max_local, osm.global_pose);
                const double overlap = aabbOverlapAreaXY(cur_min, cur_max, o_min, o_max);
                if (overlap >= m_min_overlap_area && overlap > best_overlap)
                {
                    best_overlap = overlap;
                    best_other = other_robot;
                    best_other_id = oid;
                }
            }
        }

        if (best_other.empty())
            return;

        const auto &tgt_sm = m_submaps.at(best_other).at(best_other_id);
        const Eigen::Isometry3d T_init = tgt_sm.global_pose.inverse() * cur_sm.global_pose;

        // Prepare source cloud in candidate submap frame (via current pose guess)
        CloudType::Ptr src_coarse(new CloudType);
        pcl::transformPointCloud(*cur_sm.cloud, *src_coarse, T_init.matrix().cast<float>().eval());
        voxelDownsample(*src_coarse, 0.20f);
        CloudType::Ptr tgt_coarse = buildLocalTargetCloudLocked(best_other, best_other_id, 0.20f);
        if (src_coarse->size() < 50 || tgt_coarse->size() < 50)
            return;

        // Stage 1: Coarse ICP
        pcl::IterativeClosestPoint<PointType, PointType> icp_coarse;
        icp_coarse.setMaximumIterations(25);
        icp_coarse.setMaxCorrespondenceDistance(m_coarse_icp_dist);
        icp_coarse.setTransformationEpsilon(1e-5);
        icp_coarse.setEuclideanFitnessEpsilon(1e-5);
        icp_coarse.setInputSource(src_coarse);
        icp_coarse.setInputTarget(tgt_coarse);
        CloudType aligned_coarse;
        icp_coarse.align(aligned_coarse);
        if (!icp_coarse.hasConverged())
            return;
        const Eigen::Matrix4d T_coarse = icp_coarse.getFinalTransformation().cast<double>();

        // Stage 2: Fine ICP
        CloudType::Ptr src_fine(new CloudType);
        const Eigen::Matrix4f T_fine_init = (T_coarse * T_init.matrix()).cast<float>();
        pcl::transformPointCloud(*cur_sm.cloud, *src_fine, T_fine_init);
        voxelDownsample(*src_fine, 0.10f);
        CloudType::Ptr tgt_fine = buildLocalTargetCloudLocked(best_other, best_other_id, 0.10f);

        pcl::IterativeClosestPoint<PointType, PointType> icp_fine;
        icp_fine.setMaximumIterations(40);
        icp_fine.setMaxCorrespondenceDistance(m_fine_icp_dist);
        icp_fine.setTransformationEpsilon(1e-6);
        icp_fine.setEuclideanFitnessEpsilon(1e-6);
        icp_fine.setInputSource(src_fine);
        icp_fine.setInputTarget(tgt_fine);
        CloudType aligned_fine;
        icp_fine.align(aligned_fine);

        ++m_inter_icp_attempts;
        if (!icp_fine.hasConverged())
            return;

        const double fitness = icp_fine.getFitnessScore(m_fine_icp_dist);
        const double inlier_ratio = computeInlierRatio(aligned_fine, tgt_fine, m_inlier_dist_thresh);
        const Eigen::Matrix4d T_corr = icp_fine.getFinalTransformation().cast<double>() * T_coarse;
        const double corr_trans = T_corr.block<3, 1>(0, 3).norm();
        const Eigen::AngleAxisd corr_aa(T_corr.block<3, 3>(0, 0));
        const double corr_rot_deg = std::abs(corr_aa.angle()) * 180.0 / M_PI;

        if (fitness > m_max_icp_fitness || inlier_ratio < m_min_inlier_ratio ||
            corr_trans > m_max_corr_trans || corr_rot_deg > m_max_corr_rot_deg)
        {
            RCLCPP_INFO(get_logger(),
                        "Rejected cross-robot ICP %s#%u <-> %s#%u (overlap=%.1fm2, fit=%.4f, inlier=%.2f, dt=%.2fm, dr=%.1fdeg)",
                        best_other.c_str(), best_other_id, robot.c_str(), submap_id,
                        best_overlap, fitness, inlier_ratio, corr_trans, corr_rot_deg);
            return;
        }

        // Accepted cross-robot loop closure!
        Eigen::Isometry3d T_between = Eigen::Isometry3d::Identity();
        T_between.matrix() = T_corr * T_init.matrix();
        // Re-orthonormalize rotation
        Eigen::Quaterniond q_orth(T_between.linear());
        q_orth.normalize();
        T_between.linear() = q_orth.toRotationMatrix();

        const double sigma_t = std::clamp(std::sqrt(std::max(1e-4, fitness)), 0.03, 0.25);
        const double sigma_r = std::clamp(sigma_t * 0.4, 0.015, 0.12);
        gtsam::Vector6 sigmas;
        sigmas << sigma_r, sigma_r, sigma_r, sigma_t, sigma_t, sigma_t;
        auto robust_noise = gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(1.345),
            gtsam::noiseModel::Diagonal::Sigmas(sigmas));

        gtsam::NonlinearFactorGraph loop_graph;
        loop_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
            gtsam::Symbol(m_robot_chars[best_other], best_other_id),
            gtsam::Symbol(m_robot_chars[robot], submap_id),
            isometryToGtsam(T_between),
            robust_noise));

        m_isam2->update(loop_graph, gtsam::Values{});
        for (int k = 0; k < 3; ++k)
            m_isam2->update();

        refreshEstimatesLocked();
        m_last_inter_loop_submap[robot] = static_cast<std::int64_t>(submap_id);
        ++m_inter_loop_count;
        m_last_icp_fitness = fitness;
        m_last_icp_inlier_ratio = inlier_ratio;
        m_loop_edges.push_back(
            {best_other, best_other_id, robot, submap_id, true, fitness, inlier_ratio,
             T_between, sigma_r, sigma_t, sigma_t});

        RCLCPP_INFO(get_logger(),
                    "Accepted cross-robot loop #%zu: %s#%u <-> %s#%u (overlap=%.1fm2, fit=%.4f, inlier=%.2f, dt=%.2fm, dr=%.1fdeg)",
                    m_inter_loop_count, best_other.c_str(), best_other_id, robot.c_str(), submap_id,
                    best_overlap, fitness, inlier_ratio, corr_trans, corr_rot_deg);
    }

    void refreshEstimatesLocked()
    {
        const gtsam::Values est = m_isam2->calculateBestEstimate();
        std::unordered_map<std::string, Eigen::Isometry3d> updated_tfs;
        for (auto &[robot, rmap] : m_submaps)
        {
            const unsigned char ch = m_robot_chars[robot];
            for (auto &[sid, sm] : rmap)
            {
                const gtsam::Symbol key(ch, sid);
                if (est.exists(key))
                    sm.global_pose = gtsamToIsometry(est.at<gtsam::Pose3>(key));
            }
            if (!rmap.empty())
            {
                const auto &latest = rmap.rbegin()->second;
                m_last_known_global_pose[robot] = latest.global_pose;
                // T_{map <- map_local} = T_{map <- latest_submap} * (T_{map_local <- latest_submap})^{-1}
                updated_tfs[robot] = latest.global_pose * latest.local_pose.inverse();
            }
        }
        if (!updated_tfs.empty())
        {
            std::lock_guard<std::mutex> tf_lock(m_tf_mutex);
            for (const auto &[robot, T] : updated_tfs)
                m_map_from_local_tf[robot] = T;
        }
    }

    void rebuildAndPublishMaps()
    {
        const auto t0 = std::chrono::steady_clock::now();

        CloudType merged_global;
        CloudType merged_ground;
        visualization_msgs::msg::MarkerArray loop_markers;
        std::string status_json;
        const auto stamp = now();

        std::unordered_map<std::string, Eigen::Isometry3d> latest_tfs;
        {
            std::lock_guard<std::mutex> tf_lock(m_tf_mutex);
            latest_tfs = m_map_from_local_tf;
        }
        std::unordered_map<std::string, std::deque<LocalOdomSample>> odom_snapshot;
        std::unordered_map<std::string, bool> peer_present_snapshot;
        if (m_peer_mask_enabled)
        {
            for (const auto &r : m_robots)
                peer_present_snapshot[r] = isRobotPresentOutsideGraph(r);
            std::lock_guard<std::mutex> odom_lock(m_odom_mutex);
            odom_snapshot = m_odom_history;
        }

        auto collectPeerMasksLocked = [&](const std::string &src_robot,
                                          double t_start,
                                          double t_end,
                                          std::uint32_t submap_id) -> std::vector<PeerMaskCylinder> {
            std::vector<PeerMaskCylinder> masks;
            if (!m_peer_mask_enabled)
                return masks;
            const double win_lo = t_start - m_peer_mask_time_pad;
            const double win_hi = t_end + m_peer_mask_time_pad;
            for (const auto &peer : m_robots)
            {
                if (peer == src_robot)
                    continue;
                auto tf_it = latest_tfs.find(peer);
                if (tf_it == latest_tfs.end())
                    continue;
                const auto peer_rmap_it = m_submaps.find(peer);
                const bool peer_has_submaps =
                    (peer_rmap_it != m_submaps.end() && !peer_rmap_it->second.empty());
                auto odom_it = odom_snapshot.find(peer);
                const bool peer_has_odom =
                    (odom_it != odom_snapshot.end() && !odom_it->second.empty());
                const bool peer_present =
                    peer_has_submaps || peer_has_odom ||
                    (peer_present_snapshot.count(peer) > 0 && peer_present_snapshot.at(peer));
                if (!peer_present)
                    continue;
                const float contact_h = static_cast<float>(
                    m_base_contact_height.count(peer) ? m_base_contact_height.at(peer) : 0.20);

                // Resolve T_{map <- map_local} using the peer submap closest in time to `stamp_sec`,
                // so loop closures do not shift historical peer mask cylinders off the actual chassis.
                auto resolvePeerMapFromLocal = [&](double stamp_sec) -> Eigen::Isometry3d {
                    if (peer_rmap_it != m_submaps.end() && !peer_rmap_it->second.empty())
                    {
                        const StoredSubmap *best_sm = nullptr;
                        double best_dt = std::numeric_limits<double>::max();
                        for (const auto &[psid, psm] : peer_rmap_it->second)
                        {
                            (void)psid;
                            double dt = 0.0;
                            if (stamp_sec < psm.start_stamp_sec)
                                dt = psm.start_stamp_sec - stamp_sec;
                            else if (stamp_sec > psm.end_stamp_sec)
                                dt = stamp_sec - psm.end_stamp_sec;
                            if (dt < best_dt)
                            {
                                best_dt = dt;
                                best_sm = &psm;
                                if (dt == 0.0)
                                    break;
                            }
                        }
                        if (best_sm)
                            return best_sm->global_pose * best_sm->local_pose.inverse();
                    }
                    return tf_it->second;
                };

                auto addPose = [&](const Eigen::Vector3d &p_local, double stamp_sec) {
                    const Eigen::Isometry3d T_map_local = resolvePeerMapFromLocal(stamp_sec);
                    const Eigen::Vector3d p_map = T_map_local * p_local;
                    const float ground_z = static_cast<float>(p_map.z()) - contact_h;
                    for (const auto &existing : masks)
                    {
                        const float dx = static_cast<float>(p_map.x()) - existing.cx;
                        const float dy = static_cast<float>(p_map.y()) - existing.cy;
                        if (dx * dx + dy * dy < 0.20f * 0.20f)
                            return;
                    }
                    masks.push_back(PeerMaskCylinder{
                        static_cast<float>(p_map.x()),
                        static_cast<float>(p_map.y()),
                        ground_z + m_peer_mask_z_min,
                        ground_z + m_peer_mask_z_max});
                };

                bool added_any = false;
                if (peer_has_odom)
                {
                    const auto &hist = odom_it->second;
                    const LocalOdomSample *nearest = nullptr;
                    double nearest_dt = std::numeric_limits<double>::max();
                    for (const auto &s : hist)
                    {
                        if (s.stamp_sec >= win_lo && s.stamp_sec <= win_hi)
                        {
                            addPose(s.pos_local, s.stamp_sec);
                            added_any = true;
                        }
                        const double dt = std::fabs(s.stamp_sec - t_end);
                        if (dt < nearest_dt)
                        {
                            nearest_dt = dt;
                            nearest = &s;
                        }
                    }
                    if (!added_any && nearest && nearest_dt <= 10.0)
                    {
                        addPose(nearest->pos_local, nearest->stamp_sec);
                        added_any = true;
                    }
                }
                // Fallback at startup (submap #0): peer is still at its spawn origin in map_local
                if (!added_any && submap_id == 0)
                {
                    // Initial base_link z in map_local is approximately -(imu_height - base_contact_height)
                    const double init_z_local = (peer == "ackermann") ? -0.284 : -0.1175;
                    addPose(Eigen::Vector3d(0.0, 0.0, init_z_local), t_end);
                }
            }
            return masks;
        };

        const float mask_r2 = m_peer_mask_radius * m_peer_mask_radius;
        std::size_t masked_peer_pts = 0;
        std::vector<SubmapFillAnchor> fill_anchors;
        std::vector<TransformedSubmapClouds> submap_clouds;

        {
            std::lock_guard<std::mutex> lock(m_graph_mutex);
            // Submap-level rigid-body reconstruction: freshly project every immutable submap
            // by its latest optimized global pose (zero incremental voxel retraction ghosting),
            // masking out dynamic peer-robot bodies from other robots' scans.
            for (const auto &[robot, rmap] : m_submaps)
            {
                for (const auto &[sid, sm] : rmap)
                {
                    if (m_blind_spot_fill_enabled)
                        fill_anchors.push_back(SubmapFillAnchor{robot, sm.global_pose});
                    const Eigen::Matrix4f M = sm.global_pose.matrix().cast<float>();
                    TransformedSubmapClouds sm_tf;
                    if (sm.cloud && !sm.cloud->empty())
                    {
                        CloudType tf_c;
                        pcl::transformPointCloud(*sm.cloud, tf_c, M);
                        const auto masks = collectPeerMasksLocked(robot, sm.start_stamp_sec, sm.end_stamp_sec, sid);
                        if (masks.empty())
                        {
                            merged_global += tf_c;
                            if (m_dynamic_consistency_enabled)
                                sm_tf.global_cloud = std::move(tf_c);
                        }
                        else
                        {
                            CloudType filtered_c;
                            filtered_c.points.reserve(tf_c.points.size());
                            for (const auto &pt : tf_c.points)
                            {
                                bool masked = false;
                                for (const auto &cyl : masks)
                                {
                                    if (pt.z >= cyl.z_min && pt.z <= cyl.z_max)
                                    {
                                        const float dx = pt.x - cyl.cx;
                                        const float dy = pt.y - cyl.cy;
                                        if (dx * dx + dy * dy <= mask_r2)
                                        {
                                            masked = true;
                                            ++masked_peer_pts;
                                            break;
                                        }
                                    }
                                }
                                if (!masked)
                                    filtered_c.points.push_back(pt);
                            }
                            filtered_c.width = static_cast<std::uint32_t>(filtered_c.points.size());
                            filtered_c.height = 1;
                            filtered_c.is_dense = true;
                            merged_global += filtered_c;
                            if (m_dynamic_consistency_enabled)
                                sm_tf.global_cloud = std::move(filtered_c);
                        }
                    }
                    if (sm.ground_cloud && !sm.ground_cloud->empty())
                    {
                        CloudType tf_g;
                        pcl::transformPointCloud(*sm.ground_cloud, tf_g, M);
                        merged_ground += tf_g;
                        if (m_dynamic_consistency_enabled)
                            sm_tf.ground_cloud = std::move(tf_g);
                    }
                    if (m_dynamic_consistency_enabled &&
                        (!sm_tf.global_cloud.empty() || !sm_tf.ground_cloud.empty()))
                    {
                        submap_clouds.push_back(std::move(sm_tf));
                    }
                }
            }

            loop_markers = buildLoopMarkersLocked(stamp);
            status_json = buildStatusJsonLocked();
        }
        if (masked_peer_pts > 0)
        {
            RCLCPP_DEBUG(get_logger(), "Peer body mask filtered %zu dynamic peer points during rebuild", masked_peer_pts);
        }

        voxelDownsample(merged_global, m_map_voxel_size);
        voxelDownsample(merged_ground, m_ground_voxel_size);

        // Precompute O(1) neighborhood same-layer ground elevation (median + p85) per 0.25m cell.
        // Keep measured-only ground before blind-spot fill for multi-submap free-space consistency
        // so synthetic ground points never act as free-space counter-evidence against real obstacles.
        GroundHashGrid ground_grid;
        if (!merged_ground.empty())
        {
            ground_grid = buildGroundHashGrid(merged_ground, m_dynamic_consistency_cell);
        }

        std::unordered_map<CellKey2D, std::vector<LayerConsistencyStat>, CellKey2DHash> cell_consistency;
        if (m_dynamic_consistency_enabled && submap_clouds.size() >= 2 && !ground_grid.empty())
        {
            cell_consistency = buildSubmapConsistencyStats(submap_clouds, ground_grid);
        }

        if (m_blind_spot_fill_enabled && !fill_anchors.empty() && !merged_ground.empty())
        {
            const std::size_t filled_pts = appendBlindSpotFillGround(fill_anchors, merged_global, merged_ground);
            if (filled_pts > 0)
            {
                voxelDownsample(merged_ground, m_ground_voxel_size);
                ground_grid = buildGroundHashGrid(merged_ground, m_dynamic_consistency_cell);
                RCLCPP_DEBUG(get_logger(), "Blind-spot fill added %zu synthetic ground points across %zu submap anchors",
                             filled_pts, fill_anchors.size());
            }
        }

        // Derive non-ground obstacle cloud using neighborhood same-layer gz (median + p85)
        // plus multi-submap free-space consistency and isolated low-outlier filtering.
        CloudType merged_obstacles = extractFilteredObstacles(
            merged_global, ground_grid, cell_consistency);

        const double rebuild_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        m_last_rebuild_ms = rebuild_ms;

        {
            std::lock_guard<std::mutex> lock(m_cached_map_mutex);
            m_cached_global = merged_global;
            m_cached_ground = merged_ground;
        }

        publishCloud(merged_global, *m_global_cloud_pub, stamp);
        publishCloud(merged_ground, *m_ground_cloud_pub, stamp);
        publishCloud(merged_obstacles, *m_obstacle_cloud_pub, stamp);
        m_loop_markers_pub->publish(loop_markers);

        std_msgs::msg::String st;
        st.data = status_json;
        m_status_pub->publish(st);
    }

    static GroundHashGrid buildGroundHashGrid(
        const CloudType &ground_cloud,
        float cell_size)
    {
        GroundHashGrid grid;
        if (ground_cloud.empty() || cell_size <= 1e-4f)
            return grid;

        const float inv_cell = 1.0f / cell_size;
        std::unordered_map<CellKey2D, std::vector<float>, CellKey2DHash> raw_buckets;
        raw_buckets.reserve(ground_cloud.size() / 4 + 64);
        for (const auto &pt : ground_cloud.points)
        {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                continue;
            const CellKey2D key{
                static_cast<std::int32_t>(std::floor(pt.x * inv_cell)),
                static_cast<std::int32_t>(std::floor(pt.y * inv_cell))};
            raw_buckets[key].push_back(pt.z);
        }

        grid.reserve(raw_buckets.size());
        std::vector<float> zs;
        zs.reserve(64);

        for (const auto &[cell, own_zs] : raw_buckets)
        {
            (void)own_zs;
            zs.clear();
            for (int dx = -1; dx <= 1; ++dx)
            {
                for (int dy = -1; dy <= 1; ++dy)
                {
                    auto it = raw_buckets.find(CellKey2D{cell.ix + dx, cell.iy + dy});
                    if (it != raw_buckets.end())
                        zs.insert(zs.end(), it->second.begin(), it->second.end());
                }
            }
            if (zs.empty())
                continue;

            std::sort(zs.begin(), zs.end());
            auto &layers = grid[cell];
            std::size_t start = 0;
            while (start < zs.size())
            {
                std::size_t end = start + 1;
                while (end < zs.size() && (zs[end] - zs[end - 1]) <= 0.55f)
                    ++end;
                const std::size_t len = end - start;
                const float gz_med = zs[start + len / 2];
                const float gz_p85 = zs[start + std::min(len - 1, (len * 85) / 100)];
                layers.push_back(GroundLayerStats{gz_med, gz_p85});
                start = end;
            }
        }
        return grid;
    }

    static bool queryGroundHashGrid(
        const GroundHashGrid &grid,
        float inv_cell,
        const PointType &pt,
        float &gz_med,
        float &gz_p85)
    {
        const CellKey2D cell{
            static_cast<std::int32_t>(std::floor(pt.x * inv_cell)),
            static_cast<std::int32_t>(std::floor(pt.y * inv_cell))};

        float best_score = std::numeric_limits<float>::max();
        bool found = false;

        auto evalLayers = [&](const std::vector<GroundLayerStats> &layers, float xy_pen) {
            for (const auto &st : layers)
            {
                const float dz = pt.z - st.gz_med;
                if (dz < -0.50f || dz > 3.50f)
                    continue;
                const float score = std::fabs(dz) + xy_pen;
                if (score < best_score)
                {
                    best_score = score;
                    gz_med = st.gz_med;
                    gz_p85 = st.gz_p85;
                    found = true;
                }
            }
        };

        auto center_it = grid.find(cell);
        if (center_it != grid.end())
        {
            evalLayers(center_it->second, 0.0f);
            if (found)
                return true;
        }

        // Fringe fallback: obstacle point up to ~1 cell outside measured ground boundary
        for (int dx = -1; dx <= 1; ++dx)
        {
            for (int dy = -1; dy <= 1; ++dy)
            {
                if (dx == 0 && dy == 0)
                    continue;
                auto it = grid.find(CellKey2D{cell.ix + dx, cell.iy + dy});
                if (it != grid.end())
                    evalLayers(it->second, 0.15f);
            }
        }
        return found;
    }

    CellKey2D toConsistencyCell(float x, float y) const
    {
        return CellKey2D{
            static_cast<std::int32_t>(std::floor(x / m_dynamic_consistency_cell)),
            static_cast<std::int32_t>(std::floor(y / m_dynamic_consistency_cell))};
    }

    static LayerConsistencyStat &findOrCreateLayerStat(
        std::vector<LayerConsistencyStat> &layers, float gz)
    {
        for (auto &st : layers)
        {
            if (std::fabs(st.gz - gz) <= 0.65f)
                return st;
        }
        layers.push_back(LayerConsistencyStat{gz, 0, 0});
        return layers.back();
    }

    std::unordered_map<CellKey2D, std::vector<LayerConsistencyStat>, CellKey2DHash>
    buildSubmapConsistencyStats(
        const std::vector<TransformedSubmapClouds> &submap_clouds,
        const GroundHashGrid &measured_ground_grid) const
    {
        std::unordered_map<CellKey2D, std::vector<LayerConsistencyStat>, CellKey2DHash> stats;
        if (measured_ground_grid.empty())
            return stats;

        const float inv_cell = 1.0f / m_dynamic_consistency_cell;
        const float clearance = static_cast<float>(m_obstacle_ground_clearance);
        const float p85_clearance = m_obstacle_p85_clearance;
        const float max_h = m_dynamic_consistency_max_h;

        stats.reserve(measured_ground_grid.size());

        for (const auto &sm : submap_clouds)
        {
            std::unordered_map<CellKey2D, std::vector<float>, CellKey2DHash> sm_ground_layers;
            sm_ground_layers.reserve(sm.ground_cloud.size() / 4 + 16);
            for (const auto &pt : sm.ground_cloud.points)
            {
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                    continue;
                const CellKey2D cell{
                    static_cast<std::int32_t>(std::floor(pt.x * inv_cell)),
                    static_cast<std::int32_t>(std::floor(pt.y * inv_cell))};
                auto &vec = sm_ground_layers[cell];
                bool found = false;
                for (float z0 : vec)
                {
                    if (std::fabs(z0 - pt.z) <= 0.65f)
                    {
                        found = true;
                        break;
                    }
                }
                if (!found)
                    vec.push_back(pt.z);
            }

            std::unordered_map<CellKey2D, std::vector<float>, CellKey2DHash> sm_obs_layers;
            sm_obs_layers.reserve(sm.global_cloud.size() / 8 + 16);
            for (const auto &pt : sm.global_cloud.points)
            {
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                    continue;
                float gz_med = 0.0f, gz_p85 = 0.0f;
                if (!queryGroundHashGrid(measured_ground_grid, inv_cell, pt, gz_med, gz_p85))
                    continue;
                const float h_med = pt.z - gz_med;
                const float h_p85 = pt.z - gz_p85;
                if (h_med > clearance && h_p85 > p85_clearance && h_med <= max_h)
                {
                    const CellKey2D cell{
                        static_cast<std::int32_t>(std::floor(pt.x * inv_cell)),
                        static_cast<std::int32_t>(std::floor(pt.y * inv_cell))};
                    auto &vec = sm_obs_layers[cell];
                    bool found = false;
                    for (float z0 : vec)
                    {
                        if (std::fabs(z0 - gz_med) <= 0.65f)
                        {
                            found = true;
                            break;
                        }
                    }
                    if (!found)
                        vec.push_back(gz_med);
                }
            }

            for (const auto &[cell, z_list] : sm_obs_layers)
            {
                auto &layers = stats[cell];
                for (float gz : z_list)
                    ++findOrCreateLayerStat(layers, gz).obs_submaps;
            }
            for (const auto &[cell, z_list] : sm_ground_layers)
            {
                auto &layers = stats[cell];
                for (float gz : z_list)
                {
                    // Only count as open free-space ground if no same-layer obstacle exists
                    // in this cell or its 3x3 boundary neighborhood (prevents wall/curb boundary
                    // points shifted a few mm across a cell edge from generating false counter-evidence).
                    bool has_obs_nearby = false;
                    for (int dx = -1; dx <= 1 && !has_obs_nearby; ++dx)
                    {
                        for (int dy = -1; dy <= 1 && !has_obs_nearby; ++dy)
                        {
                            auto obs_it = sm_obs_layers.find(CellKey2D{cell.ix + dx, cell.iy + dy});
                            if (obs_it == sm_obs_layers.end())
                                continue;
                            for (float oz : obs_it->second)
                            {
                                if (std::fabs(oz - gz) <= 0.65f)
                                {
                                    has_obs_nearby = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!has_obs_nearby)
                        ++findOrCreateLayerStat(layers, gz).ground_only_submaps;
                }
            }
        }
        return stats;
    }

    CloudType extractFilteredObstacles(
        const CloudType &merged_global,
        const GroundHashGrid &ground_grid,
        const std::unordered_map<CellKey2D, std::vector<LayerConsistencyStat>, CellKey2DHash> &cell_consistency) const
    {
        CloudType raw_obstacles;
        std::vector<uint8_t> is_low_obstacle;
        if (merged_global.empty())
            return raw_obstacles;

        const float inv_cell = 1.0f / m_dynamic_consistency_cell;
        const float clearance = static_cast<float>(m_obstacle_ground_clearance);
        const float p85_clearance = m_obstacle_p85_clearance;
        const float max_h = m_dynamic_consistency_max_h;

        if (!ground_grid.empty())
        {
            raw_obstacles.reserve(merged_global.size() / 2);
            is_low_obstacle.reserve(merged_global.size() / 2);

            std::size_t dynamic_removed = 0;
            for (const auto &pt : merged_global.points)
            {
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                    continue;
                float gz_med = 0.0f, gz_p85 = 0.0f;
                if (queryGroundHashGrid(ground_grid, inv_cell, pt, gz_med, gz_p85))
                {
                    const float h_med = pt.z - gz_med;
                    const float h_p85 = pt.z - gz_p85;
                    if (h_med <= clearance || h_p85 <= p85_clearance)
                        continue;

                    const bool low = (h_med <= max_h);
                    if (low && m_dynamic_consistency_enabled && !cell_consistency.empty())
                    {
                        const CellKey2D cell{
                            static_cast<std::int32_t>(std::floor(pt.x * inv_cell)),
                            static_cast<std::int32_t>(std::floor(pt.y * inv_cell))};
                        auto it = cell_consistency.find(cell);
                        if (it != cell_consistency.end())
                        {
                            for (const auto &st : it->second)
                            {
                                if (std::fabs(st.gz - gz_med) <= 0.65f)
                                {
                                    if (st.obs_submaps <= 1 && st.ground_only_submaps >= 1)
                                    {
                                        ++dynamic_removed;
                                        goto skip_point;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    raw_obstacles.push_back(pt);
                    is_low_obstacle.push_back(low ? 1u : 0u);
                }
                else if (pt.z > clearance)
                {
                    raw_obstacles.push_back(pt);
                    is_low_obstacle.push_back(0u);
                }
            skip_point:;
            }
            if (dynamic_removed > 0)
            {
                RCLCPP_DEBUG(get_logger(), "Multi-submap free-space consistency removed %zu transient low obstacle points",
                             dynamic_removed);
            }
        }
        else
        {
            for (const auto &pt : merged_global.points)
            {
                if (std::isfinite(pt.z) && pt.z > clearance)
                {
                    raw_obstacles.push_back(pt);
                    is_low_obstacle.push_back(0u);
                }
            }
        }

        // Remove isolated low-height outlier points (< min_neighbors within outlier_radius)
        // via O(1) 3D spatial hash grid, preserving all tall structures and dense low curbs.
        if (m_obstacle_outlier_radius <= 0.01f || m_obstacle_outlier_min_neighbors <= 1 ||
            raw_obstacles.empty())
        {
            return raw_obstacles;
        }

        const float r = m_obstacle_outlier_radius;
        const float r2 = r * r;
        const float inv_r = 1.0f / r;
        std::unordered_map<CellKey3D, std::vector<std::size_t>, CellKey3DHash> obs_grid;
        obs_grid.reserve(raw_obstacles.size() / 2 + 64);
        for (std::size_t i = 0; i < raw_obstacles.size(); ++i)
        {
            const auto &pt = raw_obstacles.points[i];
            obs_grid[CellKey3D{
                static_cast<std::int32_t>(std::floor(pt.x * inv_r)),
                static_cast<std::int32_t>(std::floor(pt.y * inv_r)),
                static_cast<std::int32_t>(std::floor(pt.z * inv_r))}].push_back(i);
        }

        CloudType filtered;
        filtered.reserve(raw_obstacles.size());
        for (std::size_t i = 0; i < raw_obstacles.size(); ++i)
        {
            if (!is_low_obstacle[i])
            {
                filtered.push_back(raw_obstacles.points[i]);
                continue;
            }
            const auto &pt = raw_obstacles.points[i];
            const std::int32_t cx = static_cast<std::int32_t>(std::floor(pt.x * inv_r));
            const std::int32_t cy = static_cast<std::int32_t>(std::floor(pt.y * inv_r));
            const std::int32_t cz = static_cast<std::int32_t>(std::floor(pt.z * inv_r));
            int cnt = 0;
            for (int dx = -1; dx <= 1 && cnt < m_obstacle_outlier_min_neighbors; ++dx)
            {
                for (int dy = -1; dy <= 1 && cnt < m_obstacle_outlier_min_neighbors; ++dy)
                {
                    for (int dz = -1; dz <= 1 && cnt < m_obstacle_outlier_min_neighbors; ++dz)
                    {
                        auto it = obs_grid.find(CellKey3D{cx + dx, cy + dy, cz + dz});
                        if (it == obs_grid.end())
                            continue;
                        for (std::size_t j : it->second)
                        {
                            const auto &q = raw_obstacles.points[j];
                            const float ddx = q.x - pt.x;
                            const float ddy = q.y - pt.y;
                            const float ddz = q.z - pt.z;
                            if (ddx * ddx + ddy * ddy + ddz * ddz <= r2)
                            {
                                ++cnt;
                                if (cnt >= m_obstacle_outlier_min_neighbors)
                                    break;
                            }
                        }
                    }
                }
            }
            if (cnt >= m_obstacle_outlier_min_neighbors)
                filtered.push_back(pt);
        }
        return filtered;
    }

    std::size_t appendBlindSpotFillGround(
        const std::vector<SubmapFillAnchor> &anchors,
        const CloudType &merged_global,
        CloudType &merged_ground) const
    {
        constexpr int kNumSectors = 180;
        constexpr float kTwoPi = 6.28318530717958647692f;
        const float sector_scale = static_cast<float>(kNumSectors) / kTwoPi;
        const float step = m_blind_spot_fill_step;
        const float chassis_r = m_blind_spot_chassis_radius;
        const float obs_margin = m_blind_spot_obstacle_margin;
        const float skip_r = m_blind_spot_existing_ground_skip;
        const float skip_r2 = skip_r * skip_r;

        // Spatial 2D hash grids replace FLANN KD-trees for O(1) neighbor queries across many submaps.
        constexpr float kGlobalCellM = 1.0f;
        std::unordered_map<CellKey2D, std::vector<std::size_t>, CellKey2DHash> global_grid;
        const bool has_global = !merged_global.empty();
        if (has_global)
        {
            global_grid.reserve(merged_global.size() / 16 + 64);
            for (std::size_t i = 0; i < merged_global.size(); ++i)
            {
                const auto &pt = merged_global.points[i];
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                    continue;
                global_grid[CellKey2D{
                    static_cast<std::int32_t>(std::floor(pt.x / kGlobalCellM)),
                    static_cast<std::int32_t>(std::floor(pt.y / kGlobalCellM))}].push_back(i);
            }
        }

        std::unordered_map<CellKey2D, std::vector<std::size_t>, CellKey2DHash> gnd_skip_grid;
        const bool check_existing = (skip_r > 0.01f && !merged_ground.empty());
        const float inv_skip = check_existing ? (1.0f / skip_r) : 1.0f;
        if (check_existing)
        {
            gnd_skip_grid.reserve(merged_ground.size() / 4 + 64);
            for (std::size_t i = 0; i < merged_ground.size(); ++i)
            {
                const auto &pt = merged_ground.points[i];
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                    continue;
                gnd_skip_grid[CellKey2D{
                    static_cast<std::int32_t>(std::floor(pt.x * inv_skip)),
                    static_cast<std::int32_t>(std::floor(pt.y * inv_skip))}].push_back(i);
            }
        }

        CloudType fill_cloud;

        for (const auto &anchor : anchors)
        {
            auto r_it = m_blind_spot_fill_radius.find(anchor.robot_id);
            const float fill_r = static_cast<float>(
                (r_it != m_blind_spot_fill_radius.end()) ? r_it->second : 0.0);
            const float max_r = std::max(fill_r, chassis_r);
            if (fill_r <= 0.05f)
                continue;

            auto h_it = m_imu_contact_height.find(anchor.robot_id);
            const double imu_h = (h_it != m_imu_contact_height.end()) ? h_it->second : 0.270;

            const Eigen::Vector3d body_ex = anchor.global_pose.linear().col(0);
            const Eigen::Vector3d body_ey = anchor.global_pose.linear().col(1);
            const Eigen::Vector3d body_up = anchor.global_pose.linear().col(2);
            if (!body_up.allFinite() || body_up.z() < 0.5)
                continue;

            const Eigen::Vector3d contact_origin =
                anchor.global_pose.translation() - body_up * imu_h;
            if (!contact_origin.allFinite())
                continue;

            const float sx = static_cast<float>(contact_origin.x());
            const float sy = static_cast<float>(contact_origin.y());

            std::array<float, kNumSectors> sector_nearest_block;
            sector_nearest_block.fill(max_r + obs_margin + 1.0f);

            if (has_global)
            {
                const float search_r = max_r + obs_margin + 0.10f;
                const float search_r2 = search_r * search_r;
                const int cr = static_cast<int>(std::ceil(search_r / kGlobalCellM));
                const std::int32_t cx0 = static_cast<std::int32_t>(std::floor(sx / kGlobalCellM));
                const std::int32_t cy0 = static_cast<std::int32_t>(std::floor(sy / kGlobalCellM));
                for (int dx = -cr; dx <= cr; ++dx)
                {
                    for (int dy = -cr; dy <= cr; ++dy)
                    {
                        auto it = global_grid.find(CellKey2D{cx0 + dx, cy0 + dy});
                        if (it == global_grid.end())
                            continue;
                        for (std::size_t idx_g : it->second)
                        {
                            const auto &pt = merged_global.points[idx_g];
                            const float ddx = pt.x - sx;
                            const float ddy = pt.y - sy;
                            const float d2 = ddx * ddx + ddy * ddy;
                            if (d2 > search_r2 || d2 < 0.25f * 0.25f)
                                continue;
                            const float r_xy = std::sqrt(d2);
                            const Eigen::Vector3d dp(
                                static_cast<double>(pt.x) - contact_origin.x(),
                                static_cast<double>(pt.y) - contact_origin.y(),
                                static_cast<double>(pt.z) - contact_origin.z());
                            const float h = static_cast<float>(dp.dot(body_up));
                            const bool is_obstacle = (h >= m_blind_spot_obs_min_h && h <= m_blind_spot_obs_max_h);
                            const bool is_drop_off = (h <= -m_blind_spot_drop_depth && h >= -1.5f);
                            if (!is_obstacle && !is_drop_off)
                                continue;
                            float ang = std::atan2(ddy, ddx);
                            if (ang < 0.0f)
                                ang += kTwoPi;
                            const int s = std::clamp(
                                static_cast<int>(std::floor(ang * sector_scale)), 0, kNumSectors - 1);
                            sector_nearest_block[static_cast<std::size_t>(s)] =
                                std::min(sector_nearest_block[static_cast<std::size_t>(s)], r_xy);
                        }
                    }
                }
            }

            const int n_steps = static_cast<int>(std::ceil(max_r / step));
            for (int ix = -n_steps; ix <= n_steps; ++ix)
            {
                for (int iy = -n_steps; iy <= n_steps; ++iy)
                {
                    const float lx = static_cast<float>(ix) * step;
                    const float ly = static_cast<float>(iy) * step;
                    const float r_base = std::hypot(lx, ly);
                    if (r_base > max_r)
                        continue;

                    const Eigen::Vector3d pt_map =
                        contact_origin + body_ex * static_cast<double>(lx) + body_ey * static_cast<double>(ly);
                    const float px = static_cast<float>(pt_map.x());
                    const float py = static_cast<float>(pt_map.y());
                    const float pz = static_cast<float>(pt_map.z());

                    if (r_base > chassis_r)
                    {
                        if (r_base > fill_r)
                            continue;
                        const float dx = px - sx;
                        const float dy = py - sy;
                        const float r_xy = std::hypot(dx, dy);
                        float ang = std::atan2(dy, dx);
                        if (ang < 0.0f)
                            ang += kTwoPi;
                        const int s = std::clamp(
                            static_cast<int>(std::floor(ang * sector_scale)), 0, kNumSectors - 1);
                        bool blocked = false;
                        // 5-sector (10 deg) cone prevents leaking between guardrail posts or narrow gaps.
                        for (int ds = -2; ds <= 2; ++ds)
                        {
                            const int ns = (s + ds + kNumSectors) % kNumSectors;
                            if (r_xy >= sector_nearest_block[static_cast<std::size_t>(ns)] - obs_margin)
                            {
                                blocked = true;
                                break;
                            }
                        }
                        if (blocked)
                            continue;
                    }

                    if (check_existing)
                    {
                        const std::int32_t gx = static_cast<std::int32_t>(std::floor(px * inv_skip));
                        const std::int32_t gy = static_cast<std::int32_t>(std::floor(py * inv_skip));
                        bool has_same_layer_measured = false;
                        for (int dx = -1; dx <= 1 && !has_same_layer_measured; ++dx)
                        {
                            for (int dy = -1; dy <= 1 && !has_same_layer_measured; ++dy)
                            {
                                auto it = gnd_skip_grid.find(CellKey2D{gx + dx, gy + dy});
                                if (it == gnd_skip_grid.end())
                                    continue;
                                for (std::size_t gi : it->second)
                                {
                                    const auto &gp = merged_ground.points[gi];
                                    const float ddx = gp.x - px;
                                    const float ddy = gp.y - py;
                                    if (ddx * ddx + ddy * ddy <= skip_r2 &&
                                        std::fabs(gp.z - pz) <= 0.45f)
                                    {
                                        has_same_layer_measured = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (has_same_layer_measured)
                            continue;
                    }

                    PointType pt{};
                    pt.x = px;
                    pt.y = py;
                    pt.z = pz;
                    pt.intensity = 0.0f;
                    fill_cloud.push_back(pt);
                }
            }
        }

        if (fill_cloud.empty())
            return 0;
        merged_ground += fill_cloud;
        return fill_cloud.size();
    }

    void publishCloud(
        const CloudType &cloud,
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2> &pub,
        const rclcpp::Time &stamp) const
    {
        sensor_msgs::msg::PointCloud2 msg;
        pcl::toROSMsg(cloud, msg);
        msg.header.frame_id = m_global_frame;
        msg.header.stamp = stamp;
        pub.publish(msg);
    }

    visualization_msgs::msg::MarkerArray buildLoopMarkersLocked(const rclcpp::Time &stamp) const
    {
        visualization_msgs::msg::MarkerArray arr;
        visualization_msgs::msg::Marker clear;
        clear.action = visualization_msgs::msg::Marker::DELETEALL;
        arr.markers.push_back(clear);

        int id = 1;
        for (std::size_t ri = 0; ri < m_robots.size(); ++ri)
        {
            const auto &r = m_robots[ri];
            auto it = m_submaps.find(r);
            if (it == m_submaps.end() || it->second.empty())
                continue;
            visualization_msgs::msg::Marker nodes;
            nodes.header.frame_id = m_global_frame;
            nodes.header.stamp = stamp;
            nodes.ns = "submaps_" + r;
            nodes.id = id++;
            nodes.type = visualization_msgs::msg::Marker::SPHERE_LIST;
            nodes.action = visualization_msgs::msg::Marker::ADD;
            nodes.scale.x = nodes.scale.y = nodes.scale.z = 0.28;
            nodes.color.r = (ri == 0) ? 0.15f : 0.95f;
            nodes.color.g = (ri == 0) ? 0.65f : 0.45f;
            nodes.color.b = (ri == 0) ? 0.95f : 0.15f;
            nodes.color.a = 1.0f;

            visualization_msgs::msg::Marker traj;
            traj.header = nodes.header;
            traj.ns = "odom_" + r;
            traj.id = id++;
            traj.type = visualization_msgs::msg::Marker::LINE_STRIP;
            traj.action = visualization_msgs::msg::Marker::ADD;
            traj.scale.x = 0.08;
            traj.color = nodes.color;

            for (const auto &[sid, sm] : it->second)
            {
                geometry_msgs::msg::Point p;
                p.x = sm.global_pose.translation().x();
                p.y = sm.global_pose.translation().y();
                p.z = sm.global_pose.translation().z();
                nodes.points.push_back(p);
                traj.points.push_back(p);
            }
            arr.markers.push_back(std::move(nodes));
            arr.markers.push_back(std::move(traj));
        }

        if (!m_loop_edges.empty())
        {
            visualization_msgs::msg::Marker inter_lines;
            inter_lines.header.frame_id = m_global_frame;
            inter_lines.header.stamp = stamp;
            inter_lines.ns = "inter_robot_loops";
            inter_lines.id = id++;
            inter_lines.type = visualization_msgs::msg::Marker::LINE_LIST;
            inter_lines.action = visualization_msgs::msg::Marker::ADD;
            inter_lines.scale.x = 0.12;
            inter_lines.color.r = 0.1f;
            inter_lines.color.g = 0.95f;
            inter_lines.color.b = 0.25f;
            inter_lines.color.a = 1.0f;

            for (const auto &e : m_loop_edges)
            {
                if (!e.is_inter_robot)
                    continue;
                const auto &pa = m_submaps.at(e.robot_a).at(e.submap_a).global_pose.translation();
                const auto &pb = m_submaps.at(e.robot_b).at(e.submap_b).global_pose.translation();
                geometry_msgs::msg::Point p1, p2;
                p1.x = pa.x(); p1.y = pa.y(); p1.z = pa.z();
                p2.x = pb.x(); p2.y = pb.y(); p2.z = pb.z();
                inter_lines.points.push_back(p1);
                inter_lines.points.push_back(p2);
            }
            if (!inter_lines.points.empty())
                arr.markers.push_back(std::move(inter_lines));
        }
        return arr;
    }

    std::string buildStatusJsonLocked() const
    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4);
        oss << "{\"global_frame\":\"" << jsonEscape(m_global_frame) << "\""
            << ",\"anchor_robot\":\"" << jsonEscape(m_effective_anchor) << "\""
            << ",\"intra_loops\":" << m_intra_loop_count
            << ",\"inter_loops\":" << m_inter_loop_count
            << ",\"inter_icp_attempts\":" << m_inter_icp_attempts
            << ",\"last_icp_fitness_m2\":" << m_last_icp_fitness
            << ",\"last_icp_inlier_ratio\":" << m_last_icp_inlier_ratio
            << ",\"last_rebuild_ms\":" << m_last_rebuild_ms
            << ",\"submaps\":{";
        bool first = true;
        for (const auto &r : m_robots)
        {
            if (!first)
                oss << ",";
            first = false;
            auto it = m_submaps.find(r);
            oss << "\"" << jsonEscape(r) << "\":" << (it == m_submaps.end() ? 0 : it->second.size());
        }
        oss << "}}";
        return oss.str();
    }

    void onSaveMaps(
        const std::shared_ptr<interface::srv::SaveMapOptions::Request> req,
        std::shared_ptr<interface::srv::SaveMapOptions::Response> res)
    {
        namespace fs = std::filesystem;
        try
        {
            // Force a fresh rigid rebuild before saving so exported PCD matches latest optimized poses
            rebuildAndPublishMaps();

            CloudType global_copy;
            CloudType ground_copy;
            {
                std::lock_guard<std::mutex> lock(m_cached_map_mutex);
                global_copy = m_cached_global;
                ground_copy = m_cached_ground;
            }
            if (global_copy.empty())
                throw std::runtime_error("No merged submap points available to save");

            const fs::path target = fs::path(req->destination).lexically_normal();
            if (!target.is_absolute() || target == target.root_path() || !fs::is_directory(target.parent_path()))
                throw std::invalid_argument("Destination must be an absolute path under an existing parent directory");

            if (req->resolution > 0.0)
                voxelDownsample(global_copy, static_cast<float>(req->resolution));
            if (req->ground_resolution > 0.0)
                voxelDownsample(ground_copy, static_cast<float>(req->ground_resolution));

            fs::create_directories(target);
            writeHesaiMaps(target, global_copy, ground_copy);

            // Write M02/M03 provenance manifest
            std::ofstream mf(target / "coop_map_manifest.yaml");
            {
                std::lock_guard<std::mutex> lock(m_graph_mutex);
                mf << "global_frame: " << m_global_frame << "\n";
                mf << "anchor_robot: " << m_effective_anchor << "\n";
                mf << "configured_anchor_robot: " << m_anchor_robot << "\n";
                mf << "intra_loops: " << m_intra_loop_count << "\n";
                mf << "inter_loops: " << m_inter_loop_count << "\n";
                mf << "global_points: " << global_copy.size() << "\n";
                mf << "ground_points: " << ground_copy.size() << "\n";
                mf << "submaps:\n";
                for (const auto &r : m_robots)
                {
                    auto it = m_submaps.find(r);
                    mf << "  " << r << ": " << (it == m_submaps.end() ? 0 : it->second.size()) << "\n";
                }
            }
            mf.close();

            res->success = true;
            res->message = fs::canonical(target).string();
            RCLCPP_INFO(get_logger(), "Saved merged coop map to %s (global=%zu, ground=%zu)",
                        res->message.c_str(), global_copy.size(), ground_copy.size());
        }
        catch (const std::exception &e)
        {
            res->success = false;
            res->message = e.what();
            RCLCPP_ERROR(get_logger(), "Failed to save merged coop map: %s", e.what());
        }
    }

    // Parameters
    std::string m_global_frame;
    std::vector<std::string> m_robots;
    std::string m_anchor_robot;
    bool m_dynamic_anchor_enabled = true;
    std::atomic<bool> m_anchor_locked{false};
    std::string m_effective_anchor;
    Eigen::Isometry3d m_origin_shift = Eigen::Isometry3d::Identity();
    float m_map_voxel_size = 0.12f;
    float m_ground_voxel_size = 0.10f;
    double m_obstacle_ground_clearance = 0.16;
    double m_min_overlap_area = 6.0;
    double m_max_loop_center_dist = 12.0;
    double m_coarse_icp_dist = 1.5;
    double m_fine_icp_dist = 0.45;
    double m_max_icp_fitness = 0.08;
    double m_inlier_dist_thresh = 0.25;
    double m_min_inlier_ratio = 0.50;
    double m_max_corr_trans = 2.5;
    double m_max_corr_rot_deg = 25.0;
    std::uint32_t m_inter_loop_submap_gap = 2;
    double m_rebuild_period_sec = 1.0;
    double m_soft_prior_xy = 0.35;
    double m_soft_prior_z = 0.35;
    double m_soft_prior_rot = 0.08;
    bool m_peer_mask_enabled = true;
    float m_peer_mask_radius = 0.78f;
    float m_peer_mask_z_min = 0.06f;
    float m_peer_mask_z_max = 1.20f;
    double m_peer_mask_time_pad = 0.8;
    std::unordered_map<std::string, double> m_base_contact_height;

    bool m_dynamic_consistency_enabled = true;
    float m_dynamic_consistency_cell = 0.25f;
    float m_dynamic_consistency_max_h = 1.05f;
    float m_obstacle_p85_clearance = 0.12f;
    float m_obstacle_outlier_radius = 0.35f;
    int m_obstacle_outlier_min_neighbors = 3;

    bool m_blind_spot_fill_enabled = true;
    float m_blind_spot_fill_step = 0.18f;
    float m_blind_spot_chassis_radius = 0.45f;
    float m_blind_spot_obstacle_margin = 0.45f;
    float m_blind_spot_obs_min_h = 0.12f;
    float m_blind_spot_obs_max_h = 1.20f;
    float m_blind_spot_drop_depth = 0.22f;
    float m_blind_spot_existing_ground_skip = 0.22f;
    std::unordered_map<std::string, double> m_imu_contact_height;
    std::unordered_map<std::string, double> m_blind_spot_fill_radius;

    // Peer base_odom trajectory history (guarded by m_odom_mutex)
    std::map<std::string, std::atomic<bool>> m_seen_odom;
    std::map<std::string, std::atomic<bool>> m_has_submaps;
    std::mutex m_odom_mutex;
    std::unordered_map<std::string, std::deque<LocalOdomSample>> m_odom_history;

    // Graph state (guarded by m_graph_mutex)
    std::mutex m_graph_mutex;
    std::unordered_map<std::string, unsigned char> m_robot_chars;
    std::unordered_map<std::string, Eigen::Isometry3d> m_initial_poses;
    std::unordered_map<std::string, Eigen::Isometry3d> m_last_known_global_pose;
    std::unordered_map<std::string, std::uint32_t> m_session_id_offset;
    std::unordered_map<std::string, builtin_interfaces::msg::Time> m_session_submap0_stamp;
    std::unordered_map<std::string, bool> m_has_session_submap0;
    std::unordered_map<std::string, std::map<std::uint32_t, StoredSubmap>> m_submaps;
    std::unordered_map<std::string, std::int64_t> m_last_inter_loop_submap;
    std::vector<LoopEdgeRecord> m_loop_edges;
    std::shared_ptr<gtsam::ISAM2> m_isam2;
    std::size_t m_intra_loop_count = 0;
    std::size_t m_inter_loop_count = 0;
    std::size_t m_inter_icp_attempts = 0;
    double m_last_icp_fitness = 0.0;
    double m_last_icp_inlier_ratio = 0.0;
    double m_last_rebuild_ms = 0.0;

    // TF state (guarded by m_tf_mutex)
    std::mutex m_tf_mutex;
    std::unordered_map<std::string, Eigen::Isometry3d> m_map_from_local_tf;

    // Cached merged map for save service (guarded by m_cached_map_mutex)
    std::mutex m_cached_map_mutex;
    CloudType m_cached_global;
    CloudType m_cached_ground;

    // Worker queue
    std::mutex m_queue_mutex;
    std::condition_variable m_queue_cv;
    std::deque<interface::msg::LocalSubmap::ConstSharedPtr> m_pending_submaps;
    bool m_stop = false;
    bool m_map_dirty = false;
    std::thread m_worker;

    // ROS interfaces
    std::shared_ptr<tf2_ros::TransformBroadcaster> m_tf_broadcaster;
    rclcpp::TimerBase::SharedPtr m_tf_timer;
    std::vector<rclcpp::Subscription<interface::msg::LocalSubmap>::SharedPtr> m_submap_subs;
    std::vector<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr> m_odom_subs;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_global_cloud_pub;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_ground_cloud_pub;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_obstacle_cloud_pub;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr m_loop_markers_pub;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr m_status_pub;
    rclcpp::Service<interface::srv::SaveMapOptions>::SharedPtr m_save_srv;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<CoopMapMergerNode>();
    rclcpp::spin(node);
    node->stopWorker();
    node.reset();
    rclcpp::shutdown();
    return 0;
}
