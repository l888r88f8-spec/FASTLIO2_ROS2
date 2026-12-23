#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>
#include <queue>
#include <memory>
#include <iostream>
#include <chrono>
#include <stdexcept>
#include <thread>
// #include <filesystem>
#include <rclcpp/rclcpp.hpp>
#include <atomic>
#include <sensor_msgs/msg/imu.hpp>

#include "utils.h"
#include "hesai_scan.h"
#include "map_builder/commons.h"
#include "map_builder/map_builder.h"

#include <pcl_conversions/pcl_conversions.h>
#include "tf2_ros/transform_broadcaster.h"
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <nav_msgs/msg/path.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <yaml-cpp/yaml.h>

using namespace std::chrono_literals;
struct NodeConfig
{
    std::string imu_topic;
    std::string lidar_topic;
    std::string body_frame;
    std::string world_frame;
    int scan_lines = 16;
    int horizon_scan = 1800;
    bool print_time_cost = false;
};
struct StateData
{
    std::mutex mutex;
    double last_lidar_time = -1.0;
    double last_imu_time = -1.0;
    std::deque<IMUData> imu_buffer;
    std::deque<LidarScan> lidar_buffer;
    nav_msgs::msg::Path path;
};

class LIONode : public rclcpp::Node
{
public:
    LIONode() : Node("lio_node")
    {
        RCLCPP_INFO(this->get_logger(), "LIO Node Started");
        loadParameters();
        m_publish_tf = declare_parameter<bool>("publish_tf", true);
        m_lidar_gap_reset_sec = declare_parameter<double>("lidar_gap_reset_sec", 1.0);
        if (!std::isfinite(m_lidar_gap_reset_sec))
            m_lidar_gap_reset_sec = 1.0;

        m_imu_sub = this->create_subscription<sensor_msgs::msg::Imu>(m_node_config.imu_topic, rclcpp::SensorDataQoS().keep_last(200), std::bind(&LIONode::imuCB, this, std::placeholders::_1));
        m_hesai_sub = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            m_node_config.lidar_topic, rclcpp::SensorDataQoS(),
            std::bind(&LIONode::hesaiCB, this, std::placeholders::_1));

        m_body_cloud_pub = this->create_publisher<sensor_msgs::msg::PointCloud2>("body_cloud", 10);
        m_world_cloud_pub = this->create_publisher<sensor_msgs::msg::PointCloud2>("world_cloud", 10);
        m_path_pub = this->create_publisher<nav_msgs::msg::Path>("lio_path", 10);
        m_odom_pub = this->create_publisher<nav_msgs::msg::Odometry>("lio_odom", 10);
        m_obs_pub = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            "lio_observability", rclcpp::SensorDataQoS().keep_last(5));
        m_tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(*this);

        m_state_data.path.poses.clear();
        m_state_data.path.header.frame_id = m_node_config.world_frame;

        initBuilder();
        const rcl_jump_threshold_t rewind{false, {0}, {-1}};
        m_clock_jump = get_clock()->create_jump_callback(
            nullptr, [this](const rcl_time_jump_t &) {onClockRewind();}, rewind);
        m_worker_thread = std::thread(&LIONode::workerLoop, this);
    }

    ~LIONode() override
    {
        stopWorker();
    }

    void stopWorker()
    {
        {
            std::lock_guard<std::mutex> lock(m_state_data.mutex);
            m_stop_worker = true;
        }
        m_state_cv.notify_all();
        if (m_worker_thread.joinable())
            m_worker_thread.join();
    }

    void loadParameters()
    {
        this->declare_parameter("config_path", "");
        std::string config_path;
        this->get_parameter<std::string>("config_path", config_path);

        YAML::Node config = YAML::LoadFile(config_path);
        if (!config.IsMap())
            throw std::invalid_argument("FAST-LIO2 configuration must contain a YAML map");

        RCLCPP_INFO(this->get_logger(), "LOAD FROM YAML CONFIG PATH: %s", config_path.c_str());

        m_node_config.imu_topic = config["imu_topic"].as<std::string>();
        m_node_config.lidar_topic = config["lidar_topic"].as<std::string>();
        m_node_config.body_frame = config["body_frame"].as<std::string>();
        m_node_config.world_frame = config["world_frame"].as<std::string>();
        const auto world_frame_override = this->declare_parameter<std::string>("world_frame", "");
        if (!world_frame_override.empty())
            m_node_config.world_frame = world_frame_override;
        const auto body_frame_override = this->declare_parameter<std::string>("body_frame", "");
        if (!body_frame_override.empty())
            m_node_config.body_frame = body_frame_override;
        m_node_config.print_time_cost = config["print_time_cost"].as<bool>();
        if (config["lidar_type"].as<std::string>("hesai") != "hesai")
            throw std::invalid_argument("FAST-LIO2 requires lidar_type: hesai");
        m_node_config.scan_lines = config["scan_lines"].as<int>(16);
        m_node_config.horizon_scan = config["horizon_scan"].as<int>(1800);
        if (m_node_config.scan_lines < 2 || m_node_config.scan_lines > 256 ||
            m_node_config.horizon_scan < 1 || m_node_config.horizon_scan > 8192)
            throw std::invalid_argument("Invalid Hesai scan_lines or horizon_scan");

        m_builder_config.lidar_filter_num = config["lidar_filter_num"].as<int>();
        m_builder_config.lidar_min_range = config["lidar_min_range"].as<double>();
        m_builder_config.lidar_max_range = config["lidar_max_range"].as<double>();
        m_builder_config.scan_resolution = config["scan_resolution"].as<double>();
        m_builder_config.map_resolution = config["map_resolution"].as<double>();
        m_builder_config.cube_len = config["cube_len"].as<double>();
        m_builder_config.det_range = config["det_range"].as<double>();
        m_builder_config.move_thresh = config["move_thresh"].as<double>();
        m_builder_config.na = config["na"].as<double>();
        m_builder_config.ng = config["ng"].as<double>();
        m_builder_config.nba = config["nba"].as<double>();
        m_builder_config.nbg = config["nbg"].as<double>();

        m_builder_config.imu_init_num = config["imu_init_num"].as<int>();
        m_builder_config.near_search_num = config["near_search_num"].as<int>();
        m_builder_config.ieskf_max_iter = config["ieskf_max_iter"].as<int>();
        if (m_builder_config.ieskf_max_iter < 1)
            throw std::invalid_argument("ieskf_max_iter must be positive");
        m_builder_config.gravity_align = config["gravity_align"].as<bool>();
        m_builder_config.esti_il = config["esti_il"].as<bool>();
        std::vector<double> t_il_vec = config["t_il"].as<std::vector<double>>();
        std::vector<double> r_il_vec = config["r_il"].as<std::vector<double>>();
        m_builder_config.t_il << t_il_vec[0], t_il_vec[1], t_il_vec[2];
        m_builder_config.r_il << r_il_vec[0], r_il_vec[1], r_il_vec[2], r_il_vec[3], r_il_vec[4], r_il_vec[5], r_il_vec[6], r_il_vec[7], r_il_vec[8];
        m_builder_config.lidar_cov_inv = config["lidar_cov_inv"].as<double>();
    }

    void imuCB(const sensor_msgs::msg::Imu::SharedPtr msg)
    {
        double timestamp = Utils::getSec(msg->header);
        const V3D acc(msg->linear_acceleration.x,
                      msg->linear_acceleration.y,
                      msg->linear_acceleration.z);
        const V3D gyro(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);
        bool out_of_order = false;
        bool ready = false;
        {
            std::lock_guard<std::mutex> lock(m_state_data.mutex);
            if (timestamp < m_state_data.last_imu_time)
            {
                out_of_order = true;
                std::deque<IMUData>().swap(m_state_data.imu_buffer);
            }
            constexpr std::size_t kMaxImuBufferSize = 2000;
            while (m_state_data.imu_buffer.size() >= kMaxImuBufferSize)
                m_state_data.imu_buffer.pop_front();
            m_state_data.imu_buffer.emplace_back(acc, gyro, timestamp);
            m_state_data.last_imu_time = timestamp;
            ready = hasReadyScanLocked();
        }
        if (out_of_order)
            RCLCPP_WARN(this->get_logger(), "IMU Message is out of order");
        if (ready)
            m_state_cv.notify_one();
    }
    void hesaiCB(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        try
        {
            auto scan = readHesaiScan(*msg, m_builder_config, m_node_config.scan_lines, m_node_config.horizon_scan);
            if (!scan.cloud->empty())
                enqueueScan(std::move(scan));
        }
        catch (const std::invalid_argument &error)
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "%s", error.what());
        }
    }

    void enqueueScan(LidarScan scan)
    {
        bool out_of_order = false;
        bool ready = false;
        {
            std::lock_guard<std::mutex> lock(m_state_data.mutex);
            if (scan.start_time < m_state_data.last_lidar_time)
            {
                out_of_order = true;
            }
            else
            {
                if (m_state_data.lidar_buffer.size() >= 2)
                    m_state_data.lidar_buffer.pop_front();
                m_state_data.last_lidar_time = scan.start_time;
                m_state_data.lidar_buffer.push_back(std::move(scan));
                ready = hasReadyScanLocked();
            }
        }
        if (out_of_order)
        {
            RCLCPP_WARN(this->get_logger(), "Lidar Message is out of order");
            return;
        }
        if (ready)
            m_state_cv.notify_one();
    }

    bool hasReadyScanLocked() const
    {
        return !m_state_data.imu_buffer.empty() &&
               !m_state_data.lidar_buffer.empty() &&
               m_state_data.last_imu_time >= m_state_data.lidar_buffer.front().end_time;
    }

    void publishCloud(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub, CloudType::Ptr cloud, std::string frame_id, const double &time)
    {
        if (pub->get_subscription_count() <= 0)
            return;
        sensor_msgs::msg::PointCloud2 cloud_msg;
        pcl::toROSMsg(*cloud, cloud_msg);
        cloud_msg.header.frame_id = frame_id;
        cloud_msg.header.stamp = Utils::getTime(time);
        pub->publish(cloud_msg);
    }

    void publishOdometry(rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub, std::string frame_id, std::string child_frame, const double &time)
    {
        if (odom_pub->get_subscription_count() <= 0)
            return;
        nav_msgs::msg::Odometry odom;
        odom.header.frame_id = frame_id;
        odom.header.stamp = Utils::getTime(time);
        odom.child_frame_id = child_frame;
        odom.pose.pose.position.x = m_kf->x().t_wi.x();
        odom.pose.pose.position.y = m_kf->x().t_wi.y();
        odom.pose.pose.position.z = m_kf->x().t_wi.z();
        Eigen::Quaterniond q(m_kf->x().r_wi);
        odom.pose.pose.orientation.x = q.x();
        odom.pose.pose.orientation.y = q.y();
        odom.pose.pose.orientation.z = q.z();
        odom.pose.pose.orientation.w = q.w();

        V3D vel = m_kf->x().r_wi.transpose() * m_kf->x().v;
        odom.twist.twist.linear.x = vel.x();
        odom.twist.twist.linear.y = vel.y();
        odom.twist.twist.linear.z = vel.z();

        // Populate 6x6 pose covariance [x, y, z, rx, ry, rz] from IESKF P ([rot(0..2), trans(3..5)]).
        const M21D &P = m_kf->P();
        static constexpr int kMap[6] = {3, 4, 5, 0, 1, 2};
        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                const double val = P(kMap[r], kMap[c]);
                odom.pose.covariance[static_cast<std::size_t>(r * 6 + c)] = std::isfinite(val) ? val : 0.0;
            }
        }
        odom_pub->publish(odom);
    }

    void publishObservability(const double &time)
    {
        if (!m_obs_pub || m_obs_pub->get_subscription_count() <= 0)
            return;
        const auto lp = m_builder->lidar_processor();
        if (!lp || !lp->hasObservability())
            return;
        const auto &obs = lp->lastObservability();
        const auto &state = m_kf->x();
        const M21D &P = m_kf->P();

        const double speed_xy = std::hypot(state.v.x(), state.v.y());
        V3D drive_dir(1.0, 0.0, 0.0);
        if (speed_xy > 0.05)
        {
            drive_dir = V3D(state.v.x() / speed_xy, state.v.y() / speed_xy, 0.0);
        }
        else
        {
            const V3D fwd = state.r_wi.col(0);
            const double fwd_xy = std::hypot(fwd.x(), fwd.y());
            if (fwd_xy > 1e-6)
                drive_dir = V3D(fwd.x() / fwd_xy, fwd.y() / fwd_xy, 0.0);
        }
        const double dir_obs = std::max(0.0, drive_dir.dot(obs.H_trans * drive_dir));
        const double scale = std::max(obs.lidar_cov_inv, 1e-9);
        const double dir_obs_norm = dir_obs / scale;
        const double lambda_min_xy_norm = obs.lambda_min_xy / scale;
        const double lambda_min_trans_norm = obs.lambda_min_trans / scale;
        const double cond_xy = obs.lambda_max_xy / std::max(obs.lambda_min_xy, 1e-9);

        diagnostic_msgs::msg::DiagnosticStatus status;
        status.name = "fastlio2_observability";
        status.hardware_id = m_node_config.body_frame;
        status.level = obs.valid ? diagnostic_msgs::msg::DiagnosticStatus::OK
                                 : diagnostic_msgs::msg::DiagnosticStatus::WARN;
        status.message = obs.valid ? "ok" : "no_effective_points";

        auto add_kv = [&status](const char *key, double val) {
            diagnostic_msgs::msg::KeyValue kv;
            kv.key = key;
            kv.value = std::isfinite(val) ? std::to_string(val) : "0";
            status.values.emplace_back(std::move(kv));
        };
        auto add_u64 = [&status](const char *key, std::size_t val) {
            diagnostic_msgs::msg::KeyValue kv;
            kv.key = key;
            kv.value = std::to_string(val);
            status.values.emplace_back(std::move(kv));
        };

        add_u64("valid", obs.valid ? 1U : 0U);
        add_u64("scan_points", obs.scan_points);
        add_u64("effective_points", obs.effective_points);
        add_kv("effective_ratio", obs.effective_ratio);
        add_kv("mean_abs_residual_m", obs.mean_abs_residual_m);
        add_kv("lidar_cov_inv", obs.lidar_cov_inv);
        add_kv("lambda_min_trans", obs.lambda_min_trans);
        add_kv("lambda_mid_trans", obs.lambda_mid_trans);
        add_kv("lambda_max_trans", obs.lambda_max_trans);
        add_kv("lambda_min_trans_norm", lambda_min_trans_norm);
        add_kv("lambda_min_xy", obs.lambda_min_xy);
        add_kv("lambda_max_xy", obs.lambda_max_xy);
        add_kv("lambda_min_xy_norm", lambda_min_xy_norm);
        add_kv("lambda_min_rot", obs.lambda_min_rot);
        add_kv("cond_xy", cond_xy);
        add_kv("dir_observability", dir_obs);
        add_kv("dir_observability_norm", dir_obs_norm);
        add_kv("speed_xy_mps", speed_xy);
        add_kv("drive_dir_x", drive_dir.x());
        add_kv("drive_dir_y", drive_dir.y());
        add_kv("h_t_xx", obs.H_trans(0, 0));
        add_kv("h_t_xy", obs.H_trans(0, 1));
        add_kv("h_t_yy", obs.H_trans(1, 1));
        add_kv("h_t_zz", obs.H_trans(2, 2));
        add_kv("min_eigvec_x", obs.min_eigvec_xy.x());
        add_kv("min_eigvec_y", obs.min_eigvec_xy.y());
        add_kv("min_eigvec_z", 0.0);
        add_kv("ieskf_pos_std_x", std::sqrt(std::max(0.0, P(3, 3))));
        add_kv("ieskf_pos_std_y", std::sqrt(std::max(0.0, P(4, 4))));
        add_kv("ieskf_pos_std_z", std::sqrt(std::max(0.0, P(5, 5))));
        add_kv("ieskf_yaw_std_rad", std::sqrt(std::max(0.0, P(2, 2))));

        diagnostic_msgs::msg::DiagnosticArray msg;
        msg.header.stamp = Utils::getTime(time);
        msg.header.frame_id = m_node_config.world_frame;
        msg.status.emplace_back(std::move(status));
        m_obs_pub->publish(msg);
    }

    void publishPath(rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub, std::string frame_id, const double &time)
    {
        if (path_pub->get_subscription_count() <= 0)
            return;
        geometry_msgs::msg::PoseStamped pose;
        pose.header.frame_id = frame_id;
        pose.header.stamp = Utils::getTime(time);
        pose.pose.position.x = m_kf->x().t_wi.x();
        pose.pose.position.y = m_kf->x().t_wi.y();
        pose.pose.position.z = m_kf->x().t_wi.z();
        Eigen::Quaterniond q(m_kf->x().r_wi);
        pose.pose.orientation.x = q.x();
        pose.pose.orientation.y = q.y();
        pose.pose.orientation.z = q.z();
        pose.pose.orientation.w = q.w();
        m_state_data.path.poses.push_back(pose);
        path_pub->publish(m_state_data.path);
    }

    void broadCastTF(std::shared_ptr<tf2_ros::TransformBroadcaster> broad_caster, std::string frame_id, std::string child_frame, const double &time)
    {
        geometry_msgs::msg::TransformStamped transformStamped;
        transformStamped.header.frame_id = frame_id;
        transformStamped.child_frame_id = child_frame;
        transformStamped.header.stamp = Utils::getTime(time);
        Eigen::Quaterniond q(m_kf->x().r_wi);
        V3D t = m_kf->x().t_wi;
        transformStamped.transform.translation.x = t.x();
        transformStamped.transform.translation.y = t.y();
        transformStamped.transform.translation.z = t.z();
        transformStamped.transform.rotation.x = q.x();
        transformStamped.transform.rotation.y = q.y();
        transformStamped.transform.rotation.z = q.z();
        transformStamped.transform.rotation.w = q.w();
        broad_caster->sendTransform(transformStamped);
    }

    void initBuilder()
    {
        m_builder.reset();
        m_kf = std::make_shared<IESKF>();
        m_kf->setMaxIter(static_cast<size_t>(m_builder_config.ieskf_max_iter));
        m_builder = std::make_shared<MapBuilder>(m_builder_config, m_kf);
    }

    void onClockRewind()
    {
        {
            std::lock_guard<std::mutex> lock(m_state_data.mutex);
            m_state_data.imu_buffer.clear();
            m_state_data.lidar_buffer.clear();
            m_state_data.last_imu_time = -1.0;
            m_state_data.last_lidar_time = -1.0;
            ++m_reset_epoch;
        }
        m_state_cv.notify_all();
    }

    void workerLoop()
    {
        while (true)
        {
            std::uint64_t work_epoch = m_applied_reset_epoch;
            {
                std::unique_lock<std::mutex> lock(m_state_data.mutex);
                m_state_cv.wait_for(lock, 500ms, [&]() {
                    return m_stop_worker || m_reset_epoch != m_applied_reset_epoch || hasReadyScanLocked();
                });
                if (m_stop_worker)
                    return;
                if (m_reset_epoch != m_applied_reset_epoch)
                {
                    const std::uint64_t target_epoch = m_reset_epoch;
                    lock.unlock();
                    m_package = {};
                    m_projection_cells.clear();
                    m_state_data.path.poses.clear();
                    m_last_processed_lidar_time = -1.0;
                    initBuilder();
                    m_applied_reset_epoch = target_epoch;
                    RCLCPP_INFO(get_logger(), "Simulation clock reset. Starting a new lidar odometry session.");
                    continue;
                }
                if (!hasReadyScanLocked())
                {
                    if (!m_state_data.lidar_buffer.empty())
                    {
                        const std::size_t lidar_buf = m_state_data.lidar_buffer.size();
                        const std::size_t imu_buf = m_state_data.imu_buffer.size();
                        const double last_imu_time = m_state_data.last_imu_time;
                        const double cloud_end_time = m_state_data.lidar_buffer.front().end_time;
                        lock.unlock();
                        RCLCPP_WARN_THROTTLE(
                            get_logger(), *get_clock(), 5000,
                            "LIO sync waiting for IMU: lidar_buf=%zu imu_buf=%zu last_imu_time=%.3f cloud_end_time=%.3f",
                            lidar_buf, imu_buf, last_imu_time, cloud_end_time);
                    }
                    continue;
                }
                const auto &scan = m_state_data.lidar_buffer.front();
                m_package.cloud = scan.cloud;
                m_package.cloud_start_time = scan.start_time;
                m_package.cloud_end_time = scan.end_time;
                const double lidar_gap = (m_last_processed_lidar_time > 0.0)
                                             ? (scan.start_time - m_last_processed_lidar_time)
                                             : 0.0;
                const bool gap_reset = (m_lidar_gap_reset_sec > 0.0) &&
                                       (lidar_gap > m_lidar_gap_reset_sec);
                if (gap_reset)
                {
                    const double imu_keep_from = scan.start_time - 0.5;
                    while (!m_state_data.imu_buffer.empty() &&
                           m_state_data.imu_buffer.front().time < imu_keep_from)
                    {
                        m_state_data.imu_buffer.pop_front();
                    }
                }
                m_package.imus.clear();
                while (!m_state_data.imu_buffer.empty() && m_state_data.imu_buffer.front().time < m_package.cloud_end_time)
                {
                    m_package.imus.emplace_back(m_state_data.imu_buffer.front());
                    m_state_data.imu_buffer.pop_front();
                }
                m_projection_cells = std::move(m_state_data.lidar_buffer.front().projection_cells);
                m_state_data.lidar_buffer.pop_front();
                work_epoch = m_applied_reset_epoch;
                lock.unlock();

                if (gap_reset)
                {
                    m_state_data.path.poses.clear();
                    initBuilder();
                    RCLCPP_WARN(
                        this->get_logger(),
                        "LiDAR stream resumed after %.2f s gap (> %.2f s); reset FAST-LIO2 builder to prevent IMU divergence",
                        lidar_gap, m_lidar_gap_reset_sec);
                }
                m_last_processed_lidar_time = m_package.cloud_end_time;
            }

            auto t1 = std::chrono::high_resolution_clock::now();
            m_builder->process(m_package);
            auto t2 = std::chrono::high_resolution_clock::now();

            if (m_builder->status() == BuilderStatus::MAPPING)
            {
                const auto &state = m_kf->x();
                if (!state.t_wi.allFinite() || !state.v.allFinite() ||
                    !state.r_wi.allFinite() || state.v.norm() > 15.0)
                {
                    RCLCPP_WARN(
                        this->get_logger(),
                        "FAST-LIO2 state diverged (|v|=%.2f m/s); resetting builder",
                        state.v.allFinite() ? state.v.norm() : -1.0);
                    m_state_data.path.poses.clear();
                    initBuilder();
                    continue;
                }
            }

            if (m_node_config.print_time_cost)
            {
                auto time_used = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1).count() * 1000;
                RCLCPP_WARN(this->get_logger(), "Time cost: %.2f ms", time_used);
            }

            if (m_builder->status() != BuilderStatus::MAPPING)
                continue;

            {
                std::lock_guard<std::mutex> lock(m_state_data.mutex);
                if (m_stop_worker || m_reset_epoch != work_epoch)
                    continue;
            }

            if (m_publish_tf)
                broadCastTF(m_tf_broadcaster, m_node_config.world_frame, m_node_config.body_frame, m_package.cloud_end_time);

            publishOdometry(m_odom_pub, m_node_config.world_frame, m_node_config.body_frame, m_package.cloud_end_time);
            publishObservability(m_package.cloud_end_time);

            if (m_body_cloud_pub->get_subscription_count() > 0)
            {
                CloudType::Ptr body_cloud = m_builder->lidar_processor()->transformCloud(m_package.cloud, m_kf->x().r_il, m_kf->x().t_il);
                if (!m_projection_cells.empty())
                {
                    auto message = encodeProjectedCloud(*body_cloud, m_projection_cells);
                    message.header.frame_id = m_node_config.body_frame;
                    message.header.stamp = Utils::getTime(m_package.cloud_end_time);
                    m_body_cloud_pub->publish(message);
                }
                else
                    publishCloud(m_body_cloud_pub, body_cloud, m_node_config.body_frame, m_package.cloud_end_time);
            }

            if (m_world_cloud_pub->get_subscription_count() > 0)
            {
                CloudType::Ptr world_cloud = m_builder->lidar_processor()->transformCloud(m_package.cloud, m_builder->lidar_processor()->r_wl(), m_builder->lidar_processor()->t_wl());
                publishCloud(m_world_cloud_pub, world_cloud, m_node_config.world_frame, m_package.cloud_end_time);
            }

            publishPath(m_path_pub, m_node_config.world_frame, m_package.cloud_end_time);
        }
    }

private:
    std::condition_variable m_state_cv;
    bool m_stop_worker = false;
    std::uint64_t m_reset_epoch = 0;
    std::uint64_t m_applied_reset_epoch = 0;
    std::thread m_worker_thread;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr m_hesai_sub;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr m_imu_sub;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_body_cloud_pub;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr m_world_cloud_pub;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr m_path_pub;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr m_odom_pub;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr m_obs_pub;

    bool m_publish_tf = true;
    double m_lidar_gap_reset_sec = 1.0;
    double m_last_processed_lidar_time = -1.0;
    rclcpp::JumpHandler::SharedPtr m_clock_jump;
    StateData m_state_data;
    SyncPackage m_package;
    std::vector<std::uint32_t> m_projection_cells;
    NodeConfig m_node_config;
    Config m_builder_config;
    std::shared_ptr<IESKF> m_kf;
    std::shared_ptr<MapBuilder> m_builder;
    std::shared_ptr<tf2_ros::TransformBroadcaster> m_tf_broadcaster;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    std::shared_ptr<LIONode> node;
    try
    {
        node = std::make_shared<LIONode>();
    }
    catch (const std::exception &error)
    {
        RCLCPP_ERROR(rclcpp::get_logger("lio_node"), "%s", error.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::spin(node);
    node->stopWorker();
    node.reset();
    rclcpp::shutdown();
    return 0;
}
