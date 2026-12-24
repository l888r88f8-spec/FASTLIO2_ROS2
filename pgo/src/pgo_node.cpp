#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <std_msgs/msg/bool.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <limits>
#include <optional>
#include <thread>
#include <unordered_map>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/sync_policies/exact_time.h>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <visualization_msgs/msg/marker_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <queue>
#include <cstdlib>
#include <filesystem>
#include "pgos/commons.h"
#include "pgos/simple_pgo.h"
#include "ring_plane_export.h"
#include "map_export.h"
#include "interface/msg/local_submap.hpp"
#include "interface/srv/save_map_options.hpp"
#include "interface/srv/save_maps.hpp"
#include <pcl/io/io.h>
#include <fstream>
#include <yaml-cpp/yaml.h>

using namespace std::chrono_literals;
using SaveMapOptions = interface::srv::SaveMapOptions;
using ApproximatePolicy = message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::PointCloud2, nav_msgs::msg::Odometry>;
using ExactPolicy = message_filters::sync_policies::ExactTime<sensor_msgs::msg::PointCloud2, nav_msgs::msg::Odometry>;

namespace {
std::vector<std::uint32_t> projectionCells(const sensor_msgs::msg::PointCloud2 &cloud)
{
    const auto field = std::find_if(cloud.fields.begin(), cloud.fields.end(), [](const auto &entry) {
        return entry.name == "projection_cell";
    });
    if (cloud.is_bigendian || cloud.height != 1 || cloud.width == 0 ||
        field == cloud.fields.end() || field->datatype != sensor_msgs::msg::PointField::UINT32 ||
        field->count != 1 || field->offset + sizeof(std::uint32_t) > cloud.point_step ||
        cloud.data.size() < static_cast<std::size_t>(cloud.width) * cloud.point_step)
        throw std::invalid_argument("Invalid Hesai keyframe projection field");
    sensor_msgs::PointCloud2ConstIterator<std::uint32_t> cell(cloud, "projection_cell");
    std::vector<std::uint32_t> indices;
    indices.reserve(cloud.width);
    for (std::size_t i = 0; i < cloud.width; ++i, ++cell)
        indices.push_back(*cell);
    return indices;
}

void downsample(CloudType &cloud, double resolution)
{
    if (cloud.empty() || resolution == 0.0)
        return;
    pcl::VoxelGrid<PointType> filter;
    filter.setLeafSize(resolution, resolution, resolution);
    filter.setInputCloud(CloudType::ConstPtr(new CloudType(std::move(cloud))));
    filter.filter(cloud);
}
}  // namespace

struct NodeConfig
{
    std::string cloud_topic = "lio/body_cloud";
    std::string odom_topic = "lio/odom";
    std::string map_frame = "map";
    std::string local_frame = "lidar";
};

struct NodeState
{
    std::mutex message_mutex;
    std::queue<CloudWithPose> cloud_buffer;
    double last_message_time = -1.0;
};

class PGONode : public rclcpp::Node
{
public:
    PGONode() : Node("pgo_node")
    {
        RCLCPP_INFO(this->get_logger(), "PGO node started");
        loadParameters();
        m_pgo = std::make_shared<SimplePGO>(m_pgo_config);
        rclcpp::QoS qos = rclcpp::QoS(30);
        m_cloud_sub.subscribe(this, m_node_config.cloud_topic, qos.get_rmw_qos_profile());
        m_odom_sub.subscribe(this, m_node_config.odom_topic, qos.get_rmw_qos_profile());
        m_loop_marker_pub = this->create_publisher<visualization_msgs::msg::MarkerArray>("loop_markers", 10000);
        m_tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(*this);
        const rcl_jump_threshold_t rewind{false, {0}, {-1}};
        m_clock_jump = get_clock()->create_jump_callback(
            nullptr, [this](const rcl_time_jump_t &) {m_clock_rewound = true;}, rewind);
        configureSynchronizer();
        m_timer = this->create_wall_timer(50ms, std::bind(&PGONode::timerCB, this));
        m_submap_pub = this->create_publisher<interface::msg::LocalSubmap>(
            "submap", rclcpp::QoS(20).reliable());
        m_robot_id = declare_parameter<std::string>("robot_id", "");
        if (m_robot_id.empty())
        {
            std::string ns = this->get_namespace();
            while (!ns.empty() && ns.front() == '/')
                ns.erase(ns.begin());
            const auto slash = ns.find('/');
            m_robot_id = (slash == std::string::npos) ? ns : ns.substr(0, slash);
            if (m_robot_id.empty())
                m_robot_id = "robot";
        }
        const std::string pause_topic = declare_parameter<std::string>(
            "mapping_write_pause_topic", "/" + m_robot_id + "/coop/mapping_write_pause");
        m_write_pause_sub = this->create_subscription<std_msgs::msg::Bool>(
            pause_topic, rclcpp::QoS(1).reliable().transient_local(),
            [this](const std_msgs::msg::Bool::ConstSharedPtr &msg) {
                const bool prev = m_mapping_write_paused.exchange(msg->data);
                if (prev != msg->data)
                {
                    RCLCPP_INFO(
                        this->get_logger(),
                        "E03 online mapping write-pause %s (robot=%s)",
                        msg->data ? "ENABLED (skipping degraded keyframes)" : "RELEASED (resuming keyframe writes)",
                        m_robot_id.c_str());
                }
            });
        m_submap_max_keyframes = static_cast<std::size_t>(
            std::max<std::int64_t>(2, declare_parameter<std::int64_t>("submap_max_keyframes", 8)));
        m_submap_max_distance = std::max(0.5, declare_parameter<double>("submap_max_distance", 3.0));
        m_submap_voxel_size = static_cast<float>(std::max(0.02, declare_parameter<double>("submap_voxel_size", 0.10)));
        m_save_map_srv = this->create_service<interface::srv::SaveMaps>("save_maps", std::bind(&PGONode::saveMapsCB, this, std::placeholders::_1, std::placeholders::_2));
        if (m_ring_plane)
        {
            m_global_preview_pub = create_publisher<sensor_msgs::msg::PointCloud2>("global_map", 1);
            m_ground_preview_pub = create_publisher<sensor_msgs::msg::PointCloud2>("ground_map", 1);
            m_map_path_pub = create_publisher<nav_msgs::msg::Path>("map_path", 1);
            m_map_odom_pub = create_publisher<nav_msgs::msg::Odometry>("map_odom", 10);
            m_registered_scan_pub = create_publisher<sensor_msgs::msg::PointCloud2>("current_lidar", 5);
            m_base_odom_pub = create_publisher<nav_msgs::msg::Odometry>("base_odom", 10);
            m_base_frame = declare_parameter<std::string>("base_frame", "");
            m_lidar_frame = declare_parameter<std::string>("lidar_frame", "");
            if (!m_base_frame.empty() && !m_lidar_frame.empty())
            {
                m_tf_buffer = std::make_unique<tf2_ros::Buffer>(get_clock());
                m_tf_listener = std::make_unique<tf2_ros::TransformListener>(*m_tf_buffer);
            }
            m_save_options = create_service<SaveMapOptions>(
                "save_map_options", std::bind(&PGONode::saveWebMap, this, std::placeholders::_1, std::placeholders::_2));
        }
        m_opt_thread = std::thread(&PGONode::optWorkerLoop, this);
    }

    ~PGONode() override
    {
        stopOptWorker();
    }

    void stopOptWorker()
    {
        {
            std::lock_guard<std::mutex> lock(m_opt_mutex);
            m_stop_opt = true;
        }
        m_opt_cv.notify_all();
        if (m_opt_thread.joinable())
            m_opt_thread.join();
    }

    void configureSynchronizer()
    {
        m_exact_sync.reset();
        m_sync.reset();
        const auto callback = std::bind(&PGONode::syncCB, this, std::placeholders::_1, std::placeholders::_2);
        if (m_ring_plane)
        {
            m_exact_sync = std::make_shared<message_filters::Synchronizer<ExactPolicy>>(
                ExactPolicy(30), m_cloud_sub, m_odom_sub);
            m_exact_sync->registerCallback(callback);
        }
        else
        {
            m_sync = std::make_shared<message_filters::Synchronizer<ApproximatePolicy>>(
                ApproximatePolicy(30), m_cloud_sub, m_odom_sub);
            m_sync->setAgePenalty(0.1);
            m_sync->registerCallback(callback);
        }
    }

    void loadParameters()
    {
        this->declare_parameter("config_path", "");
        std::string config_path;
        this->get_parameter<std::string>("config_path", config_path);
        YAML::Node config = YAML::LoadFile(config_path);
        if (!config)
        {
            RCLCPP_WARN(this->get_logger(), "FAIL TO LOAD YAML FILE!");
            return;
        }
        RCLCPP_INFO(this->get_logger(), "LOAD FROM YAML CONFIG PATH: %s", config_path.c_str());
        m_node_config.cloud_topic = config["cloud_topic"].as<std::string>();
        m_node_config.odom_topic = config["odom_topic"].as<std::string>();
        m_node_config.map_frame = config["map_frame"].as<std::string>();
        m_node_config.local_frame = config["local_frame"].as<std::string>();
        const auto ring_plane = config["ring_plane"];
        if (ring_plane && ring_plane["mode"].as<std::string>("off") == "export")
        {
            const auto lio_config_path = this->declare_parameter<std::string>("lio_config_path", "");
            const auto lio_config = YAML::LoadFile(lio_config_path);
            m_ring_plane = std::make_unique<RingPlaneExport>(ring_plane, lio_config);
            m_node_config.local_frame = lio_config["world_frame"].as<std::string>();
        }

        const auto cloud_topic_override = this->declare_parameter<std::string>("cloud_topic", "");
        if (!cloud_topic_override.empty())
            m_node_config.cloud_topic = cloud_topic_override;
        const auto odom_topic_override = this->declare_parameter<std::string>("odom_topic", "");
        if (!odom_topic_override.empty())
            m_node_config.odom_topic = odom_topic_override;
        const auto map_frame_override = this->declare_parameter<std::string>("map_frame", "");
        if (!map_frame_override.empty())
            m_node_config.map_frame = map_frame_override;
        const auto local_frame_override = this->declare_parameter<std::string>("local_frame", "");
        if (!local_frame_override.empty())
            m_node_config.local_frame = local_frame_override;

        m_pgo_config.key_pose_delta_deg = config["key_pose_delta_deg"].as<double>();
        m_pgo_config.key_pose_delta_trans = config["key_pose_delta_trans"].as<double>();
        m_pgo_config.loop_search_radius = config["loop_search_radius"].as<double>();
        m_pgo_config.loop_time_tresh = config["loop_time_tresh"].as<double>();
        m_pgo_config.loop_score_tresh = config["loop_score_tresh"].as<double>();
        m_pgo_config.loop_submap_half_range = config["loop_submap_half_range"].as<int>();
        m_pgo_config.submap_resolution = config["submap_resolution"].as<double>();
        m_pgo_config.min_loop_detect_duration = config["min_loop_detect_duration"].as<double>();
    }
    void syncCB(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_msg, const nav_msgs::msg::Odometry::ConstSharedPtr &odom_msg)
    {
        if (m_clock_rewound)
            return;
        std::lock_guard<std::mutex> lock(m_state.message_mutex);
        CloudWithPose cp;
        if (m_ring_plane)
        {
            if (cloud_msg->header.frame_id != odom_msg->child_frame_id ||
                odom_msg->header.frame_id != m_node_config.local_frame)
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Hesai cloud and odometry frames do not match");
                return;
            }
            try
            {
                cp.projection_cells = projectionCells(*cloud_msg);
            }
            catch (const std::invalid_argument &error)
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "%s", error.what());
                return;
            }
            m_body_frame = odom_msg->child_frame_id;
        }
        cp.pose.setTime(cloud_msg->header.stamp.sec, cloud_msg->header.stamp.nanosec);
        if (cp.pose.second < m_state.last_message_time)
        {
            RCLCPP_WARN(this->get_logger(), "Received out of order message");
            return;
        }
        m_state.last_message_time = cp.pose.second;

        cp.pose.r = Eigen::Quaterniond(odom_msg->pose.pose.orientation.w,
                                       odom_msg->pose.pose.orientation.x,
                                       odom_msg->pose.pose.orientation.y,
                                       odom_msg->pose.pose.orientation.z)
                        .toRotationMatrix();
        cp.pose.t = V3D(odom_msg->pose.pose.position.x, odom_msg->pose.pose.position.y, odom_msg->pose.pose.position.z);
        cp.cloud = CloudType::Ptr(new CloudType);
        pcl::fromROSMsg(*cloud_msg, *cp.cloud);
        if (!cp.cloud->empty())
            m_state.cloud_buffer.push(std::move(cp));
    }

    std::pair<M3D, V3D> cachedOffset() const
    {
        std::lock_guard<std::mutex> lock(m_offset_mutex);
        return {m_cached_offset_r, m_cached_offset_t};
    }

    builtin_interfaces::msg::Time latestStamp() const
    {
        std::lock_guard<std::mutex> lock(m_offset_mutex);
        return m_latest_stamp;
    }

    void sendBroadCastTF(const builtin_interfaces::msg::Time &time)
    {
        const auto [offset_r, offset_t] = cachedOffset();
        geometry_msgs::msg::TransformStamped transformStamped;
        transformStamped.header.frame_id = m_node_config.map_frame;
        transformStamped.child_frame_id = m_node_config.local_frame;
        transformStamped.header.stamp = time;
        Eigen::Quaterniond q(offset_r);
        transformStamped.transform.translation.x = offset_t.x();
        transformStamped.transform.translation.y = offset_t.y();
        transformStamped.transform.translation.z = offset_t.z();
        transformStamped.transform.rotation.x = q.x();
        transformStamped.transform.rotation.y = q.y();
        transformStamped.transform.rotation.z = q.z();
        transformStamped.transform.rotation.w = q.w();
        m_tf_broadcaster->sendTransform(transformStamped);
    }

    void publishLoopMarkers(builtin_interfaces::msg::Time &time)
    {
        if (m_loop_marker_pub->get_subscription_count() == 0)
            return;
        if (m_pgo->historyPairs().size() == 0)
            return;

        visualization_msgs::msg::MarkerArray marker_array;
        visualization_msgs::msg::Marker nodes_marker;
        visualization_msgs::msg::Marker edges_marker;
        nodes_marker.header.frame_id = m_node_config.map_frame;
        nodes_marker.header.stamp = time;
        nodes_marker.ns = "pgo_nodes";
        nodes_marker.id = 0;
        nodes_marker.type = visualization_msgs::msg::Marker::SPHERE_LIST;
        nodes_marker.action = visualization_msgs::msg::Marker::ADD;
        nodes_marker.pose.orientation.w = 1.0;
        nodes_marker.scale.x = 0.3;
        nodes_marker.scale.y = 0.3;
        nodes_marker.scale.z = 0.3;
        nodes_marker.color.r = 1.0;
        nodes_marker.color.g = 0.8;
        nodes_marker.color.b = 0.0;
        nodes_marker.color.a = 1.0;

        edges_marker.header.frame_id = m_node_config.map_frame;
        edges_marker.header.stamp = time;
        edges_marker.ns = "pgo_edges";
        edges_marker.id = 1;
        edges_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
        edges_marker.action = visualization_msgs::msg::Marker::ADD;
        edges_marker.pose.orientation.w = 1.0;
        edges_marker.scale.x = 0.1;
        edges_marker.color.r = 0.0;
        edges_marker.color.g = 0.8;
        edges_marker.color.b = 0.0;
        edges_marker.color.a = 1.0;

        std::vector<KeyPoseWithCloud> &poses = m_pgo->keyPoses();
        std::vector<std::pair<size_t, size_t>> &pairs = m_pgo->historyPairs();
        for (size_t i = 0; i < pairs.size(); i++)
        {
            size_t i1 = pairs[i].first;
            size_t i2 = pairs[i].second;
            geometry_msgs::msg::Point p1, p2;
            p1.x = poses[i1].t_global.x();
            p1.y = poses[i1].t_global.y();
            p1.z = poses[i1].t_global.z();

            p2.x = poses[i2].t_global.x();
            p2.y = poses[i2].t_global.y();
            p2.z = poses[i2].t_global.z();

            nodes_marker.points.push_back(p1);
            nodes_marker.points.push_back(p2);
            edges_marker.points.push_back(p1);
            edges_marker.points.push_back(p2);
        }

        marker_array.markers.push_back(nodes_marker);
        marker_array.markers.push_back(edges_marker);
        m_loop_marker_pub->publish(marker_array);
    }

    void timerCB()
    {
        resetAfterClockRewind();
        CloudWithPose cp;
        {
            std::lock_guard<std::mutex> lock(m_state.message_mutex);
            if (m_state.cloud_buffer.empty())
                return;
            cp = std::move(m_state.cloud_buffer.back());
            while (!m_state.cloud_buffer.empty())
            {
                m_state.cloud_buffer.pop();
            }
        }
        builtin_interfaces::msg::Time cur_time;
        cur_time.sec = cp.pose.sec;
        cur_time.nanosec = cp.pose.nsec;
        {
            std::lock_guard<std::mutex> lock(m_offset_mutex);
            m_latest_stamp = cur_time;
        }

        // Main thread only publishes fresh TF and registered scan using the cached
        // loop-closure offset; heavy keyframe ICP and GTSAM updates run on m_opt_thread.
        sendBroadCastTF(cur_time);
        publishCorrectedScan(cp, cur_time);

        {
            std::lock_guard<std::mutex> lock(m_opt_mutex);
            constexpr std::size_t max_opt_queue = 64;
            while (m_opt_queue.size() >= max_opt_queue)
                m_opt_queue.pop_front();
            m_opt_queue.push_back(std::move(cp));
        }
        m_opt_cv.notify_one();
    }

    void optWorkerLoop()
    {
        auto last_preview = std::chrono::steady_clock::now();
        while (true)
        {
            CloudWithPose cp;
            bool has_work = false;
            bool do_reset = false;
            std::uint64_t target_epoch = m_applied_reset_epoch;
            {
                std::unique_lock<std::mutex> lock(m_opt_mutex);
                m_opt_cv.wait_for(lock, 200ms, [&]() {
                    return m_stop_opt || m_reset_epoch != m_applied_reset_epoch || !m_opt_queue.empty();
                });
                if (m_stop_opt)
                    return;
                if (m_reset_epoch != m_applied_reset_epoch)
                {
                    do_reset = true;
                    target_epoch = m_reset_epoch;
                    m_opt_queue.clear();
                }
                else if (!m_opt_queue.empty())
                {
                    cp = std::move(m_opt_queue.front());
                    m_opt_queue.pop_front();
                    has_work = true;
                }
            }

            if (do_reset)
            {
                std::lock_guard<std::mutex> pgo_lock(m_pgo_mutex);
                m_pgo = std::make_shared<SimplePGO>(m_pgo_config);
                {
                    std::lock_guard<std::mutex> off_lock(m_offset_mutex);
                    m_cached_offset_r.setIdentity();
                    m_cached_offset_t.setZero();
                    m_latest_stamp = builtin_interfaces::msg::Time{};
                }
                m_saved_ground.clear();
                m_has_saved_ground = false;
                m_next_submap_id = 0;
                m_submap_start_kf = 0;
                m_emitted_loop_count = 0;
                m_kf_to_submap.clear();
                m_submap_anchor_kfs.clear();
                m_has_prev_submap = false;
                visualization_msgs::msg::MarkerArray markers;
                visualization_msgs::msg::Marker clear;
                clear.action = visualization_msgs::msg::Marker::DELETEALL;
                markers.markers.push_back(clear);
                m_loop_marker_pub->publish(markers);
                if (m_global_preview_pub)
                {
                    const auto stamp = latestStamp();
                    publishPreviewCloud(CloudType{}, *m_global_preview_pub, stamp);
                    publishPreviewCloud(CloudType{}, *m_ground_preview_pub, stamp);
                    nav_msgs::msg::Path path;
                    path.header.frame_id = m_node_config.map_frame;
                    m_map_path_pub->publish(path);
                }
                m_applied_reset_epoch = target_epoch;
                last_preview = std::chrono::steady_clock::now();
                RCLCPP_INFO(get_logger(), "Simulation clock reset. Starting a new pose graph.");
                continue;
            }

            if (has_work)
            {
                if (m_mapping_write_paused.load())
                {
                    RCLCPP_INFO_THROTTLE(
                        this->get_logger(), *this->get_clock(), 3000,
                        "Skipping PGO keyframe write while mapping_write_pause is active");
                }
                else
                {
                    std::lock_guard<std::mutex> pgo_lock(m_pgo_mutex);
                    if (m_pgo->addKeyPose(cp))
                    {
                        m_pgo->searchForLoopPairs();
                        m_pgo->smoothAndUpdate();
                        builtin_interfaces::msg::Time cur_time;
                        cur_time.sec = cp.pose.sec;
                        cur_time.nanosec = cp.pose.nsec;
                        // Publish updated /pgo/map_path BEFORE switching m_cached_offset_r/t
                        // so downstream submap mappers never fuse post-loop-closure scans
                        // into pre-loop-closure submap anchors.
                        if (m_ring_plane)
                            publishMapPathLocked(cur_time);
                        {
                            std::lock_guard<std::mutex> off_lock(m_offset_mutex);
                            m_cached_offset_r = m_pgo->offsetR();
                            m_cached_offset_t = m_pgo->offsetT();
                        }
                        publishLoopMarkers(cur_time);
                        maybePublishSubmapLocked(cur_time);
                    }
                }
            }

            const auto now = std::chrono::steady_clock::now();
            if (m_ring_plane && now - last_preview >= 2s)
            {
                last_preview = now;
                std::lock_guard<std::mutex> pgo_lock(m_pgo_mutex);
                publishPreviewLocked();
            }
        }
    }

    void resetAfterClockRewind()
    {
        if (!m_clock_rewound.exchange(false))
            return;
        configureSynchronizer();
        {
            std::lock_guard<std::mutex> lock(m_state.message_mutex);
            m_state.cloud_buffer = {};
            m_state.last_message_time = -1.0;
        }
        {
            std::lock_guard<std::mutex> off_lock(m_offset_mutex);
            m_cached_offset_r.setIdentity();
            m_cached_offset_t.setZero();
            m_latest_stamp = builtin_interfaces::msg::Time{};
        }
        m_body_frame.clear();
        {
            std::lock_guard<std::mutex> opt_lock(m_opt_mutex);
            m_opt_queue.clear();
            ++m_reset_epoch;
        }
        m_opt_cv.notify_all();
    }

    void publishCorrectedScan(const CloudWithPose &scan, const builtin_interfaces::msg::Time &stamp)
    {
        if (!m_map_odom_pub)
            return;
        const auto [offset_r, offset_t] = cachedOffset();
        const auto &pose = scan.pose;
        Eigen::Isometry3d local_from_body = Eigen::Isometry3d::Identity();
        local_from_body.linear() = pose.r;
        local_from_body.translation() = pose.t;
        Eigen::Isometry3d map_from_body = Eigen::Isometry3d::Identity();
        map_from_body.linear() = offset_r * pose.r;
        map_from_body.translation() = offset_r * pose.t + offset_t;
        nav_msgs::msg::Odometry message;
        message.header.frame_id = m_node_config.map_frame;
        message.header.stamp = stamp;
        message.child_frame_id = m_body_frame;
        message.pose.pose = tf2::toMsg(map_from_body);
        publishMappingBase(message, map_from_body, local_from_body);
        m_map_odom_pub->publish(message);

        if (m_registered_scan_pub->get_subscription_count() > 0)
        {
            CloudType registered;
            pcl::transformPointCloud(*scan.cloud, registered, map_from_body.matrix().cast<float>().eval());
            publishPreviewCloud(registered, *m_registered_scan_pub, stamp);
        }
    }

    void publishMappingBase(const nav_msgs::msg::Odometry &body,
                            const Eigen::Isometry3d &map_from_body,
                            const Eigen::Isometry3d &local_from_body)
    {
        if (!m_tf_buffer)
            return;
        if (!m_base_from_lidar)
        {
            try
            {
                m_base_from_lidar = tf2::transformToEigen(
                    m_tf_buffer->lookupTransform(m_base_frame, m_lidar_frame, tf2::TimePointZero));
            }
            catch (const tf2::TransformException &error)
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                                     "Waiting for base-to-lidar TF for mapping: %s", error.what());
                return;
            }
        }

        const Eigen::Isometry3d body_to_base = m_ring_plane->imuFromLidar() * m_base_from_lidar->inverse();
        const Eigen::Isometry3d map_from_base = map_from_body * body_to_base;
        const Eigen::Isometry3d local_from_base = local_from_body * body_to_base;

        // Single-parent TF chain:
        //   {robot}/map_local -> {robot}/odom (local_frame) -> {robot}/base_link
        // base_link -> lidar_link is owned exclusively by /tf_static.
        auto local_base = tf2::eigenToTransform(local_from_base);
        local_base.header.stamp = body.header.stamp;
        local_base.header.frame_id = m_node_config.local_frame;
        local_base.child_frame_id = m_base_frame;
        m_tf_broadcaster->sendTransform(local_base);

        auto base = body;
        base.child_frame_id = m_base_frame;
        base.pose.pose = tf2::toMsg(map_from_base);
        m_base_odom_pub->publish(base);
    }

    void maybePublishSubmapLocked(const builtin_interfaces::msg::Time &stamp)
    {
        if (!m_submap_pub)
            return;
        const auto &keyframes = m_pgo->keyPoses();
        if (keyframes.size() <= m_submap_start_kf)
            return;

        const std::size_t count = keyframes.size() - m_submap_start_kf;
        const std::size_t end_kf = keyframes.size() - 1;
        double travel_dist = 0.0;
        for (std::size_t i = m_submap_start_kf + 1; i <= end_kf; ++i)
            travel_dist += (keyframes[i].t_local - keyframes[i - 1].t_local).norm();

        // Emit first submap immediately at 1 keyframe so coop_map_merger & online exploration
        // initialize from standstill without requiring manual teleop first.
        const bool is_first_ready = (m_next_submap_id == 0 && count >= 1);
        const bool is_full = (count >= m_submap_max_keyframes) || (count >= 2 && travel_dist >= m_submap_max_distance);
        if (!is_first_ready && !is_full)
            return;

        const std::size_t anchor_kf = m_submap_start_kf;
        const auto &anchor = keyframes[anchor_kf];

        Eigen::Isometry3d anchor_global = Eigen::Isometry3d::Identity();
        anchor_global.linear() = anchor.r_global;
        anchor_global.translation() = anchor.t_global;
        const Eigen::Isometry3d anchor_global_inv = anchor_global.inverse();

        Eigen::Isometry3d anchor_local = Eigen::Isometry3d::Identity();
        anchor_local.linear() = anchor.r_local;
        anchor_local.translation() = anchor.t_local;

        CloudType submap_cloud;
        CloudType submap_ground;
        for (std::size_t i = anchor_kf; i <= end_kf; ++i)
        {
            const auto &kf = keyframes[i];
            Eigen::Isometry3d kf_global = Eigen::Isometry3d::Identity();
            kf_global.linear() = kf.r_global;
            kf_global.translation() = kf.t_global;
            const Eigen::Isometry3d rel_in_submap = anchor_global_inv * kf_global;

            CloudType tf_cloud;
            pcl::transformPointCloud(*kf.body_cloud, tf_cloud, rel_in_submap.matrix().cast<float>().eval());
            submap_cloud += tf_cloud;

            if (m_ring_plane)
            {
                CloudType kf_ground_map;
                m_ring_plane->appendGround(kf, kf_ground_map);
                if (!kf_ground_map.empty())
                {
                    CloudType kf_ground_submap;
                    pcl::transformPointCloud(kf_ground_map, kf_ground_submap, anchor_global_inv.matrix().cast<float>().eval());
                    submap_ground += kf_ground_submap;
                }
            }
        }

        downsample(submap_cloud, m_submap_voxel_size);
        downsample(submap_ground, m_submap_voxel_size);

        Eigen::Vector3f bmin(std::numeric_limits<float>::max(),
                             std::numeric_limits<float>::max(),
                             std::numeric_limits<float>::max());
        Eigen::Vector3f bmax(std::numeric_limits<float>::lowest(),
                             std::numeric_limits<float>::lowest(),
                             std::numeric_limits<float>::lowest());
        for (const auto &pt : submap_cloud.points)
        {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                continue;
            bmin.x() = std::min(bmin.x(), pt.x);
            bmin.y() = std::min(bmin.y(), pt.y);
            bmin.z() = std::min(bmin.z(), pt.z);
            bmax.x() = std::max(bmax.x(), pt.x);
            bmax.y() = std::max(bmax.y(), pt.y);
            bmax.z() = std::max(bmax.z(), pt.z);
        }
        if (submap_cloud.empty())
        {
            bmin.setZero();
            bmax.setZero();
        }

        interface::msg::LocalSubmap msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = m_node_config.map_frame;
        msg.robot_id = m_robot_id;
        msg.submap_id = m_next_submap_id;
        msg.start_keyframe_idx = static_cast<std::uint32_t>(anchor_kf);
        msg.end_keyframe_idx = static_cast<std::uint32_t>(end_kf);
        msg.local_pose = tf2::toMsg(anchor_global);

        Eigen::Isometry3d odom_delta = Eigen::Isometry3d::Identity();
        if (m_has_prev_submap)
            odom_delta = m_prev_submap_local.inverse() * anchor_local;
        msg.odom_delta = tf2::toMsg(odom_delta);

        // Check if local PGO recorded a new intra-robot loop closure targeting an earlier submap
        msg.has_intra_loop = false;
        msg.intra_loop_target_submap = 0;
        msg.intra_loop_delta = tf2::toMsg(Eigen::Isometry3d::Identity());
        const auto &loops = m_pgo->historyPairs();
        if (loops.size() > m_emitted_loop_count)
        {
            for (std::size_t li = m_emitted_loop_count; li < loops.size(); ++li)
            {
                const std::size_t target_kf = loops[li].first;
                auto it = m_kf_to_submap.find(target_kf);
                if (it != m_kf_to_submap.end() && it->second < m_next_submap_id)
                {
                    const std::uint32_t target_submap = it->second;
                    const std::size_t target_anchor_kf = m_submap_anchor_kfs[target_submap];
                    Eigen::Isometry3d target_global = Eigen::Isometry3d::Identity();
                    target_global.linear() = keyframes[target_anchor_kf].r_global;
                    target_global.translation() = keyframes[target_anchor_kf].t_global;
                    msg.has_intra_loop = true;
                    msg.intra_loop_target_submap = target_submap;
                    msg.intra_loop_delta = tf2::toMsg(target_global.inverse() * anchor_global);
                }
            }
            m_emitted_loop_count = loops.size();
        }

        msg.bbox_min_local = {bmin.x(), bmin.y(), bmin.z()};
        msg.bbox_max_local = {bmax.x(), bmax.y(), bmax.z()};

        pcl::toROSMsg(submap_cloud, msg.cloud);
        msg.cloud.header.stamp = stamp;
        msg.cloud.header.frame_id = m_robot_id + "/submap_" + std::to_string(m_next_submap_id);
        pcl::toROSMsg(submap_ground, msg.ground_cloud);
        msg.ground_cloud.header.stamp = stamp;
        msg.ground_cloud.header.frame_id = msg.cloud.header.frame_id;

        m_submap_pub->publish(msg);

        for (std::size_t i = anchor_kf; i <= end_kf; ++i)
            m_kf_to_submap[i] = m_next_submap_id;
        m_submap_anchor_kfs.push_back(anchor_kf);
        m_prev_submap_local = anchor_local;
        m_has_prev_submap = true;
        ++m_next_submap_id;
        m_submap_start_kf = end_kf + 1;
    }

    void publishMapPathLocked(const builtin_interfaces::msg::Time &stamp)
    {
        if (!m_map_path_pub || m_map_path_pub->get_subscription_count() == 0)
            return;
        const auto &keyframes = m_pgo->keyPoses();
        if (keyframes.empty())
            return;
        nav_msgs::msg::Path path;
        path.header.frame_id = m_node_config.map_frame;
        path.header.stamp = stamp;
        path.poses.reserve(keyframes.size());
        for (const auto &keyframe : keyframes)
        {
            geometry_msgs::msg::PoseStamped pose;
            pose.header.frame_id = path.header.frame_id;
            pose.header.stamp = rclcpp::Time(static_cast<std::int64_t>(keyframe.time * 1e9));
            pose.pose.position.x = keyframe.t_global.x();
            pose.pose.position.y = keyframe.t_global.y();
            pose.pose.position.z = keyframe.t_global.z();
            const Eigen::Quaterniond orientation(keyframe.r_global);
            pose.pose.orientation.x = orientation.x();
            pose.pose.orientation.y = orientation.y();
            pose.pose.orientation.z = orientation.z();
            pose.pose.orientation.w = orientation.w();
            path.poses.push_back(std::move(pose));
        }
        m_map_path_pub->publish(path);
    }

    void publishPreviewLocked()
    {
        const auto &keyframes = m_pgo->keyPoses();
        if (keyframes.empty())
            return;
        const auto stamp = latestStamp();
        publishMapPathLocked(stamp);
        if (m_global_preview_pub->get_subscription_count())
        {
            std::size_t total = 0;
            for (const auto &keyframe : keyframes)
                total += keyframe.body_cloud->size();
            constexpr std::size_t max_points = 40000;
            const auto stride = std::max<std::size_t>(1, (total + max_points - 1) / max_points);
            CloudType preview;
            preview.reserve(std::min(total, max_points));
            std::size_t offset = 0;
            for (const auto &keyframe : keyframes)
            {
                for (std::size_t i = (stride - offset % stride) % stride; i < keyframe.body_cloud->size(); i += stride)
                {
                    PointType point = (*keyframe.body_cloud)[i];
                    const V3D global = keyframe.r_global * point.getVector3fMap().cast<double>() + keyframe.t_global;
                    point.getVector3fMap() = global.cast<float>();
                    preview.push_back(point);
                }
                offset += keyframe.body_cloud->size();
            }
            publishPreviewCloud(preview, *m_global_preview_pub, stamp);
        }
        if (m_ground_preview_pub->get_subscription_count() && m_has_saved_ground)
            publishPreviewCloud(m_saved_ground, *m_ground_preview_pub, stamp);
    }

    void publishPreviewCloud(const CloudType &cloud, rclcpp::Publisher<sensor_msgs::msg::PointCloud2> &publisher,
                             const builtin_interfaces::msg::Time &stamp)
    {
        sensor_msgs::msg::PointCloud2 message;
        pcl::toROSMsg(cloud, message);
        message.header.frame_id = m_node_config.map_frame;
        message.header.stamp = stamp;
        publisher.publish(message);
    }

    std::pair<CloudType, CloudType> buildMaps(bool include_ground)
    {
        std::pair<CloudType, CloudType> maps;
        for (const auto &keyframe : m_pgo->keyPoses())
        {
            CloudType transformed;
            pcl::transformPointCloud(*keyframe.body_cloud, transformed, keyframe.t_global,
                                     Eigen::Quaterniond(keyframe.r_global));
            maps.first += transformed;
            if (include_ground)
                m_ring_plane->appendGround(keyframe, maps.second);
        }
        return maps;
    }

    void saveWebMap(const std::shared_ptr<SaveMapOptions::Request> request,
                    std::shared_ptr<SaveMapOptions::Response> response)
    {
        namespace fs = std::filesystem;
        try
        {
            resetAfterClockRewind();
            std::lock_guard<std::mutex> pgo_lock(m_pgo_mutex);
            if (request->save_tiled_map)
                throw std::invalid_argument("FAST-LIO2 saves ordinary PCD maps; clear the tiled-map option");
            if (m_pgo->keyPoses().empty())
                throw std::runtime_error("No keyframes to save");
            const fs::path target = fs::path(request->destination).lexically_normal();
            const char *home = std::getenv("HOME");
            if (!target.is_absolute() || target == target.root_path() ||
                (home && fs::weakly_canonical(target) == fs::weakly_canonical(home)) ||
                fs::is_symlink(fs::symlink_status(target)) || !fs::is_directory(target.parent_path()))
                throw std::invalid_argument("Map destination must name a directory under an existing parent");
            auto [global, ground] = buildMaps(true);
            if (!std::isfinite(request->resolution) || !std::isfinite(request->ground_resolution))
                throw std::invalid_argument("Map resolutions must be finite");
            downsample(global, request->resolution < 0.0 ? 0.2 : request->resolution);
            downsample(ground, request->ground_resolution < 0.0 ? 0.05 : request->ground_resolution);
            fs::create_directory(target);
            writeHesaiMaps(target, global, ground);
            updateSavedGround(std::move(ground));
            response->success = true;
            response->message = fs::canonical(target).string();
        }
        catch (const std::exception &error)
        {
            response->success = false;
            response->message = error.what();
        }
    }

    void updateSavedGround(CloudType ground)
    {
        const auto step = std::max<std::size_t>(1, (ground.size() + 79999) / 80000);
        for (std::size_t i = 0; i * step < ground.size(); ++i)
            ground[i] = ground[i * step];
        ground.resize((ground.size() + step - 1) / step);
        m_saved_ground = std::move(ground);
        m_has_saved_ground = true;
    }

    void saveMapsCB(const std::shared_ptr<interface::srv::SaveMaps::Request> request, std::shared_ptr<interface::srv::SaveMaps::Response> response)
    {
        resetAfterClockRewind();
        std::lock_guard<std::mutex> pgo_lock(m_pgo_mutex);
        if (!std::filesystem::is_directory(request->file_path))
        {
            response->success = false;
            response->message = request->file_path + " IS NOT EXISTS!";
            return;
        }

        if (m_pgo->keyPoses().size() == 0)
        {
            response->success = false;
            response->message = "NO POSES!";
            return;
        }

        std::filesystem::path p_dir(request->file_path);
        std::filesystem::path patches_dir = p_dir / "patches";
        std::filesystem::path poses_txt_path = p_dir / "poses.txt";
        std::filesystem::path map_path = p_dir / (m_ring_plane ? "GlobalMap.pcd" : "map.pcd");
        try
        {
            auto [global, ground] = buildMaps(static_cast<bool>(m_ring_plane));
            if (m_ring_plane)
            {
                writeHesaiMaps(p_dir, global, ground);
                updateSavedGround(std::move(ground));
            }
            else
                writePcd(map_path, global);
        }
        catch (const std::exception &error)
        {
            response->success = false;
            response->message = error.what();
            return;
        }

        if (request->save_patches)
        {
            if (std::filesystem::exists(patches_dir))
            {
                std::filesystem::remove_all(patches_dir);
            }

            std::filesystem::create_directories(patches_dir);

            if (std::filesystem::exists(poses_txt_path))
            {
                std::filesystem::remove(poses_txt_path);
            }
            RCLCPP_INFO(this->get_logger(), "Patches Path: %s", patches_dir.string().c_str());
        }
        RCLCPP_INFO(this->get_logger(), "SAVE MAP TO %s", map_path.string().c_str());

        if (request->save_patches)
        {
            std::ofstream txt_file(poses_txt_path);
            if (!txt_file)
            {
                response->success = false;
                response->message = "Could not save keyframe poses";
                return;
            }
            for (size_t i = 0; i < m_pgo->keyPoses().size(); i++)
            {
                const auto &keyframe = m_pgo->keyPoses()[i];
                std::string patch_name = std::to_string(i) + ".pcd";
                std::filesystem::path patch_path = patches_dir / patch_name;
                if (pcl::io::savePCDFileBinary(patch_path.string(), *keyframe.body_cloud) != 0)
                {
                    response->success = false;
                    response->message = "Could not save keyframe " + patch_name;
                    return;
                }
                Eigen::Quaterniond q(keyframe.r_global);
                V3D t = keyframe.t_global;
                txt_file << patch_name << " " << t.x() << " " << t.y() << " " << t.z() << " " << q.w() << " " << q.x() << " " << q.y() << " " << q.z() << std::endl;
            }
        }
        response->success = true;
        response->message = "SAVE SUCCESS!";
    }

private:
    NodeConfig m_node_config;
    Config m_pgo_config;
    std::unique_ptr<RingPlaneExport> m_ring_plane;
    NodeState m_state;
    std::mutex m_pgo_mutex;
    std::shared_ptr<SimplePGO> m_pgo;
    mutable std::mutex m_offset_mutex;
    M3D m_cached_offset_r = M3D::Identity();
    V3D m_cached_offset_t = V3D::Zero();
    builtin_interfaces::msg::Time m_latest_stamp;
    std::mutex m_opt_mutex;
    std::condition_variable m_opt_cv;
    std::deque<CloudWithPose> m_opt_queue;
    bool m_stop_opt = false;
    std::uint64_t m_reset_epoch = 0;
    std::uint64_t m_applied_reset_epoch = 0;
    std::thread m_opt_thread;
    rclcpp::TimerBase::SharedPtr m_timer;
    std::string m_body_frame;
    CloudType m_saved_ground;
    bool m_has_saved_ground = false;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_global_preview_pub;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_ground_preview_pub;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr m_map_path_pub;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr m_map_odom_pub;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr m_base_odom_pub;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_registered_scan_pub;
    std::string m_base_frame, m_lidar_frame;
    std::optional<Eigen::Isometry3d> m_base_from_lidar;
    std::unique_ptr<tf2_ros::Buffer> m_tf_buffer;
    std::unique_ptr<tf2_ros::TransformListener> m_tf_listener;
    std::atomic_bool m_clock_rewound{false};
    std::atomic_bool m_mapping_write_paused{false};
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr m_write_pause_sub;
    rclcpp::JumpHandler::SharedPtr m_clock_jump;
    rclcpp::Service<SaveMapOptions>::SharedPtr m_save_options;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr m_loop_marker_pub;
    rclcpp::Publisher<interface::msg::LocalSubmap>::SharedPtr m_submap_pub;
    std::string m_robot_id;
    std::size_t m_submap_max_keyframes = 8;
    double m_submap_max_distance = 3.0;
    float m_submap_voxel_size = 0.10f;
    std::uint32_t m_next_submap_id = 0;
    std::size_t m_submap_start_kf = 0;
    std::size_t m_emitted_loop_count = 0;
    std::unordered_map<std::size_t, std::uint32_t> m_kf_to_submap;
    std::vector<std::size_t> m_submap_anchor_kfs;
    Eigen::Isometry3d m_prev_submap_local = Eigen::Isometry3d::Identity();
    bool m_has_prev_submap = false;
    rclcpp::Service<interface::srv::SaveMaps>::SharedPtr m_save_map_srv;
    message_filters::Subscriber<sensor_msgs::msg::PointCloud2> m_cloud_sub;
    message_filters::Subscriber<nav_msgs::msg::Odometry> m_odom_sub;
    std::shared_ptr<tf2_ros::TransformBroadcaster> m_tf_broadcaster;
    std::shared_ptr<message_filters::Synchronizer<ApproximatePolicy>> m_sync;
    std::shared_ptr<message_filters::Synchronizer<ExactPolicy>> m_exact_sync;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<PGONode>();
    rclcpp::spin(node);
    node->stopOptWorker();
    node.reset();
    rclcpp::shutdown();
    return 0;
}
