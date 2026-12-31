#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/time_synchronizer.h>
#include <nav_msgs/msg/odometry.hpp>
#include <pcl/common/transforms.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/bool.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <yaml-cpp/yaml.h>

#include "localizers/icp_localizer.h"

namespace
{
using Cloud = sensor_msgs::msg::PointCloud2;
using Odometry = nav_msgs::msg::Odometry;
using InitialPose = geometry_msgs::msg::PoseWithCovarianceStamped;
using Clock = std::chrono::steady_clock;

std::optional<Eigen::Isometry3d> poseTransform(const geometry_msgs::msg::Pose &pose)
{
    const Eigen::Quaterniond rotation(pose.orientation.w, pose.orientation.x,
                                     pose.orientation.y, pose.orientation.z);
    const Eigen::Vector3d translation(pose.position.x, pose.position.y, pose.position.z);
    if (!translation.allFinite() || !rotation.coeffs().allFinite() || rotation.norm() < 1e-6)
        return std::nullopt;
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = rotation.normalized().toRotationMatrix();
    transform.translation() = translation;
    return transform;
}

Eigen::Isometry3d readLidarExtrinsics(const std::string &config_path)
{
    const auto yaml = YAML::LoadFile(config_path);
    const auto rotation = yaml["r_il"].as<std::vector<double>>();
    const auto translation = yaml["t_il"].as<std::vector<double>>();
    if (rotation.size() != 9 || translation.size() != 3 || yaml["esti_il"].as<bool>())
        throw std::invalid_argument("Relocalization needs fixed FAST-LIO2 lidar extrinsics");
    Eigen::Isometry3d body_from_lidar = Eigen::Isometry3d::Identity();
    body_from_lidar.linear() = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(rotation.data());
    body_from_lidar.translation() = Eigen::Map<const Eigen::Vector3d>(translation.data());
    if (!body_from_lidar.matrix().allFinite() ||
        !(body_from_lidar.linear().transpose() * body_from_lidar.linear()).isApprox(Eigen::Matrix3d::Identity(), 1e-3) ||
        std::abs(body_from_lidar.linear().determinant() - 1.0) > 1e-3)
        throw std::invalid_argument("Invalid FAST-LIO2 lidar extrinsics");
    return body_from_lidar;
}
}  // namespace

class HesaiLocalizerNode : public rclcpp::Node
{
public:
    HesaiLocalizerNode() : Node("hesai_localizer_node")
    {
        map_frame_ = declare_parameter<std::string>("map_frame", "map");
        base_frame_ = declare_parameter<std::string>("base_frame", "diff_drive/base_link");
        lidar_frame_ = declare_parameter<std::string>("lidar_frame", "diff_drive/lidar_link");
        odom_frame_ = declare_parameter<std::string>("odom_frame", "");
        body_from_lidar_ = readLidarExtrinsics(declare_parameter<std::string>("lio_config_path", ""));
        const auto map_path = declare_parameter<std::string>("map_path", "");
        const auto frequency = declare_parameter<double>("registration_hz", 1.0);
        scan_timeout_ = std::chrono::duration<double>(declare_parameter<double>("scan_timeout_s", 1.5));
        failure_limit_ = declare_parameter<int>("tracking_failure_limit", 3);
        auto_relocalize_on_loss_ = declare_parameter<bool>("auto_relocalize_on_loss", true);
        use_coop_fused_tf_ = declare_parameter<bool>("use_coop_fused_tf", true);
        coop_fused_max_age_s_ = declare_parameter<double>("coop_fused_max_age_s", 0.6);
        lio_jump_translation_m_ = declare_parameter<double>("lio_jump_translation_m", 1.5);
        lio_jump_yaw_rad_ = declare_parameter<double>("lio_jump_yaw_rad", 0.7854);
        if (!std::isfinite(frequency) || frequency <= 0 || !std::isfinite(scan_timeout_.count()) ||
            scan_timeout_.count() <= 0 || failure_limit_ < 1 ||
            !std::isfinite(lio_jump_translation_m_) || lio_jump_translation_m_ <= 0 ||
            !std::isfinite(lio_jump_yaw_rad_) || lio_jump_yaw_rad_ <= 0 ||
            map_frame_.empty() ||
            base_frame_.empty() || lidar_frame_.empty() || map_frame_ == base_frame_ ||
            map_frame_ == odom_frame_ || base_frame_ == odom_frame_)
            throw std::invalid_argument("Invalid localization timing or TF parameters");
        registration_period_ = std::chrono::duration<double>(1.0 / frequency);

        localizer_ = std::make_unique<ICPLocalizer>(loadRegistrationConfig());
        if (!std::filesystem::is_regular_file(map_path) || !localizer_->loadMap(map_path))
            throw std::runtime_error("Could not load localization PCD: " + map_path);

        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        global_map_pub_ = create_publisher<Cloud>("global_map", rclcpp::QoS(1).transient_local());
        current_scan_pub_ = create_publisher<Cloud>("current_lidar", 5);
        odometry_pub_ = create_publisher<Odometry>("odometry", 5);
        diagnostics_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 5);
        icp_obs_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            "icp_observability", rclcpp::SensorDataQoS().keep_last(5));
        initial_pose_sub_ = create_subscription<InitialPose>(
            declare_parameter<std::string>("initial_pose_topic", "/initialpose"), 5,
            [this](const InitialPose &message) {onInitialPose(message);});

        std::string robot_prefix;
        const auto slash_pos = base_frame_.find('/');
        if (slash_pos != std::string::npos && slash_pos > 0)
            robot_prefix = "/" + base_frame_.substr(0, slash_pos);
        const auto coop_fused_topic = declare_parameter<std::string>(
            "coop_fused_odom_topic", robot_prefix + "/coop/fused_odom");
        const auto coop_active_topic = declare_parameter<std::string>(
            "coop_fusion_active_topic", robot_prefix + "/coop/fusion_active");
        if (use_coop_fused_tf_ && !coop_fused_topic.empty() && !coop_active_topic.empty())
        {
            coop_fused_sub_ = create_subscription<Odometry>(
                coop_fused_topic, rclcpp::SensorDataQoS().keep_last(5),
                [this](const Odometry::ConstSharedPtr &msg) {
                    const auto tf_opt = poseTransform(msg->pose.pose);
                    if (!tf_opt)
                        return;
                    const double var_x = msg->pose.covariance[0];
                    const double var_y = msg->pose.covariance[7];
                    if (std::isfinite(var_x) && std::isfinite(var_y) && std::max(var_x, var_y) > 4.0)
                        return;
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    coop_fused_pose_ = *tf_opt;
                    coop_fused_stamp_ = msg->header.stamp;
                    coop_fused_rx_ = Clock::now();
                });
            coop_active_sub_ = create_subscription<std_msgs::msg::Bool>(
                coop_active_topic, rclcpp::QoS(1).reliable().transient_local(),
                [this](const std_msgs::msg::Bool::ConstSharedPtr &msg) {
                    coop_fusion_active_.store(msg->data);
                });
            coop_tf_timer_ = create_wall_timer(
                std::chrono::milliseconds(100),
                [this] {publishCoopFusedTfFallback();});
        }

        const auto qos = rclcpp::QoS(10).get_rmw_qos_profile();
        cloud_sub_.subscribe(this, "body_cloud", qos);
        odom_sub_.subscribe(this, "lio_odom", qos);
        configureSynchronizer();
        const rcl_jump_threshold_t rewind{false, {0}, {-1}};
        clock_jump_ = get_clock()->create_jump_callback(
            nullptr, [this](const rcl_time_jump_t &) {clock_rewound_ = true;}, rewind);

        Cloud map;
        pcl::toROSMsg(*localizer_->refineMap(), map);
        map.header.frame_id = map_frame_;
        map.header.stamp = now();
        global_map_pub_->publish(map);
        diagnostics_timer_ = create_wall_timer(std::chrono::seconds(1), [this] {
            resetAfterClockRewind();
            publishStatus();
        });
        registration_thread_ = std::thread(&HesaiLocalizerNode::registrationWorker, this);
        RCLCPP_INFO(get_logger(), "Loaded localization map %s; waiting for an initial pose on %s",
                    map_path.c_str(), initial_pose_sub_->get_topic_name());
    }

    ~HesaiLocalizerNode() override
    {
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            stop_worker_ = true;
            pending_job_.reset();
        }
        worker_cv_.notify_all();
        if (registration_thread_.joinable())
            registration_thread_.join();
    }

private:
    struct RegistrationJob
    {
        CloudType::Ptr cloud;
        Eigen::Isometry3d local_from_body;
        Eigen::Isometry3d seed;
        std::optional<Eigen::Isometry3d> recovery_alt_seed;
        Eigen::Vector3d drive_dir_map;
        builtin_interfaces::msg::Time stamp;
        bool is_initial;
        bool is_recovery;
        std::uint64_t generation;
    };

    void configureSynchronizer()
    {
        synchronizer_.reset();
        synchronizer_ = std::make_unique<message_filters::TimeSynchronizer<Cloud, Odometry>>(
            cloud_sub_, odom_sub_, 10);
        const auto callback = std::bind(&HesaiLocalizerNode::onScan, this,
                                        std::placeholders::_1, std::placeholders::_2);
        synchronizer_->registerCallback(callback);
    }

    void resetRegistrationState()
    {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            initial_base_pose_.reset();
            auto_relocalize_pose_.reset();
            last_valid_map_from_base_.reset();
            last_valid_map_from_local_.reset();
            map_from_local_.reset();
            coop_fused_pose_.reset();
            coop_fused_rx_ = Clock::time_point{};
            last_registration_ = Clock::time_point{};
            tracking_failures_ = 0;
            auto_relocalize_attempts_ = 0;
            last_fitness_.reset();
            last_obs_.reset();
            ++registration_generation_;
        }
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            pending_job_.reset();
        }
    }

    void resetAfterClockRewind()
    {
        if (!clock_rewound_.exchange(false))
            return;
        configureSynchronizer();
        last_scan_stamp_.reset();
        last_local_from_body_.reset();
        last_scan_receipt_ = Clock::time_point{};
        resetRegistrationState();
        RCLCPP_INFO(get_logger(), "Simulation clock reset. Set a new initial pose.");
    }

    ICPConfig loadRegistrationConfig()
    {
        ICPConfig config;
        config.rough_scan_resolution = declare_parameter<double>("rough_scan_resolution", 0.25);
        config.rough_map_resolution = declare_parameter<double>("rough_map_resolution", 0.35);
        config.rough_max_iteration = declare_parameter<int>("rough_max_iteration", 15);
        config.rough_score_thresh = declare_parameter<double>("rough_score_thresh", 0.30);
        config.refine_scan_resolution = declare_parameter<double>("refine_scan_resolution", 0.15);
        config.refine_map_resolution = declare_parameter<double>("refine_map_resolution", 0.20);
        config.refine_max_iteration = declare_parameter<int>("refine_max_iteration", 25);
        config.refine_score_thresh = declare_parameter<double>("refine_score_thresh", 0.15);
        const double nonnegative_settings[] = {
            config.rough_scan_resolution, config.rough_map_resolution, config.rough_score_thresh,
            config.refine_scan_resolution, config.refine_map_resolution, config.refine_score_thresh,
        };
        for (const auto value : nonnegative_settings)
            if (!std::isfinite(value) || value < 0)
                throw std::invalid_argument("ICP resolutions and score thresholds must be finite and nonnegative");
        if (config.rough_max_iteration < 1 || config.refine_max_iteration < 1)
            throw std::invalid_argument("ICP iteration limits must be positive");
        return config;
    }

    void onInitialPose(const InitialPose &message)
    {
        resetAfterClockRewind();
        const auto pose = poseTransform(message.pose.pose);
        if (message.header.frame_id != map_frame_ || !pose)
        {
            RCLCPP_WARN(get_logger(), "Initial pose must be finite and in frame %s", map_frame_.c_str());
            return;
        }
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            initial_base_pose_ = pose;
            auto_relocalize_pose_.reset();
            last_valid_map_from_local_.reset();
            map_from_local_.reset();
            tracking_failures_ = 0;
            auto_relocalize_attempts_ = 0;
            last_registration_ = Clock::time_point{};
            last_fitness_.reset();
            last_obs_.reset();
            ++registration_generation_;
        }
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            pending_job_.reset();
        }
        RCLCPP_INFO(get_logger(), "Received initial pose in %s", map_frame_.c_str());
    }

    bool updateBaseExtrinsics()
    {
        if (base_from_body_)
            return true;
        try
        {
            const auto base_from_lidar = tf_buffer_->lookupTransform(base_frame_, lidar_frame_, tf2::TimePointZero);
            base_from_body_ = tf2::transformToEigen(base_from_lidar) * body_from_lidar_.inverse();
            return true;
        }
        catch (const tf2::TransformException &error)
        {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Waiting for TF %s -> %s: %s",
                                 base_frame_.c_str(), lidar_frame_.c_str(), error.what());
            return false;
        }
    }

    void onScan(const Cloud::ConstSharedPtr &scan_message, const Odometry::ConstSharedPtr &odom_message)
    {
        if (clock_rewound_)
            return;
        const auto &scan = *scan_message;
        const auto &odom = *odom_message;
        const auto local_from_body = poseTransform(odom.pose.pose);
        if (!local_from_body || scan.header.frame_id != odom.child_frame_id || scan.width == 0)
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "Dropping FAST-LIO2 scan: valid_pose=%d frame_match=%d width=%u",
                local_from_body.has_value(), scan.header.frame_id == odom.child_frame_id, scan.width);
            return;
        }
        const rclcpp::Time stamp(scan.header.stamp, get_clock()->get_clock_type());
        if (last_scan_stamp_ && stamp == *last_scan_stamp_)
            return;
        if (last_scan_stamp_ && (stamp < *last_scan_stamp_ || odom.header.frame_id != local_frame_))
        {
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                map_from_local_.reset();
                last_registration_ = Clock::time_point{};
                tracking_failures_ = 0;
                last_fitness_.reset();
                last_obs_.reset();
                ++registration_generation_;
            }
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                pending_job_.reset();
            }
            RCLCPP_WARN(get_logger(), "FAST-LIO2 time or frame changed; a new localization estimate is required");
        }
        const auto received = Clock::now();
        const bool scan_timed_out = (last_scan_receipt_ != Clock::time_point{}) &&
                                    ((received - last_scan_receipt_) > scan_timeout_);
        bool lio_jumped = false;
        if (last_local_from_body_)
        {
            const Eigen::Isometry3d delta = last_local_from_body_->inverse() * (*local_from_body);
            const double trans_jump = delta.translation().norm();
            const double rot_jump = Eigen::AngleAxisd(delta.linear()).angle();
            lio_jumped = (trans_jump > lio_jump_translation_m_) || (rot_jump > lio_jump_yaw_rad_);
        }
        last_scan_stamp_ = stamp;
        local_frame_ = odom.header.frame_id;
        last_scan_receipt_ = received;
        last_local_from_body_ = *local_from_body;

        std::optional<Eigen::Isometry3d> initial_base_pose;
        std::optional<Eigen::Isometry3d> auto_relocalize_pose;
        std::optional<Eigen::Isometry3d> last_valid_map_from_local;
        std::optional<Eigen::Isometry3d> map_from_local;
        Clock::time_point last_registration{};
        int auto_relocalize_attempts = 0;
        int current_tracking_failures = 0;
        std::uint64_t generation = 0;
        bool triggered_recovery = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (auto_relocalize_on_loss_ && map_from_local_ && (scan_timed_out || lio_jumped))
            {
                if (last_valid_map_from_base_)
                {
                    auto_relocalize_pose_ = last_valid_map_from_base_;
                    auto_relocalize_attempts_ = 0;
                }
                map_from_local_.reset();
                tracking_failures_ = 0;
                last_registration_ = Clock::time_point{};
                last_fitness_.reset();
                ++registration_generation_;
                triggered_recovery = true;
            }
            initial_base_pose = initial_base_pose_;
            auto_relocalize_pose = auto_relocalize_pose_;
            last_valid_map_from_local = last_valid_map_from_local_;
            map_from_local = map_from_local_;
            last_registration = last_registration_;
            auto_relocalize_attempts = auto_relocalize_attempts_;
            current_tracking_failures = tracking_failures_;
            generation = registration_generation_;
        }
        if (triggered_recovery)
        {
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                pending_job_.reset();
            }
            RCLCPP_WARN(
                get_logger(),
                "Detected scan interruption or LIO reset (timeout=%d, jump=%d); auto-relocalizing from last known pose",
                scan_timed_out ? 1 : 0, lio_jumped ? 1 : 0);
        }
        if (!updateBaseExtrinsics())
            return;

        const auto effective_period = (auto_relocalize_pose && auto_relocalize_attempts >= 5)
                                          ? std::max(registration_period_, std::chrono::duration<double>(2.0))
                                          : registration_period_;
        CloudType::Ptr cloud;
        if ((initial_base_pose || auto_relocalize_pose || map_from_local) &&
            received - last_registration >= effective_period)
        {
            bool can_enqueue = false;
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                can_enqueue = !registration_busy_ && !pending_job_.has_value();
            }
            if (can_enqueue)
            {
                cloud = std::make_shared<CloudType>();
                pcl::fromROSMsg(scan, *cloud);
                const bool is_initial = initial_base_pose.has_value();
                const bool is_recovery = !is_initial && auto_relocalize_pose.has_value();
                const Eigen::Isometry3d seed = is_initial
                                                   ? (*initial_base_pose * *base_from_body_)
                                                   : (is_recovery ? (*auto_relocalize_pose * *base_from_body_)
                                                                  : (*map_from_local * *local_from_body));
                std::optional<Eigen::Isometry3d> recovery_alt_seed;
                if (is_recovery && last_valid_map_from_local)
                    recovery_alt_seed = (*last_valid_map_from_local) * (*local_from_body);
                Eigen::Vector3d drive_dir_map(1.0, 0.0, 0.0);
                {
                    const Eigen::Isometry3d seed_base = seed * base_from_body_->inverse();
                    const Eigen::Vector3d fwd = seed_base.linear().col(0);
                    const double fwd_xy = std::hypot(fwd.x(), fwd.y());
                    if (fwd_xy > 1e-6)
                        drive_dir_map = Eigen::Vector3d(fwd.x() / fwd_xy, fwd.y() / fwd_xy, 0.0);
                    if (map_from_local)
                    {
                        const Eigen::Vector3d v_body(odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z);
                        const Eigen::Vector3d v_map = seed.linear() * v_body;
                        const double speed_xy = std::hypot(v_map.x(), v_map.y());
                        if (speed_xy > 0.05)
                            drive_dir_map = Eigen::Vector3d(v_map.x() / speed_xy, v_map.y() / speed_xy, 0.0);
                    }
                }
                bool enqueued = false;
                {
                    std::lock_guard<std::mutex> lock(worker_mutex_);
                    if (!registration_busy_ && !pending_job_.has_value())
                    {
                        pending_job_ = RegistrationJob{
                            cloud, *local_from_body, seed, recovery_alt_seed, drive_dir_map, scan.header.stamp,
                            is_initial, is_recovery, generation};
                        registration_busy_ = true;
                        enqueued = true;
                    }
                }
                if (enqueued)
                {
                    worker_cv_.notify_one();
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    if (generation == registration_generation_)
                        last_registration_ = received;
                }
            }
        }
        // Keep the raw measurement independent of the cooperative filter that consumes it.
        std::optional<Eigen::Isometry3d> raw_base;
        if (map_from_local)
            raw_base = *map_from_local * *local_from_body * base_from_body_->inverse();

        const auto nav_base = resolveTfPose(raw_base);
        if (!nav_base || !publishTf(scan.header.stamp, *nav_base))
            return;

        if (raw_base)
        {
            publishRawOdometry(scan.header.stamp, *raw_base);
            if (current_tracking_failures == 0)
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                if (generation == registration_generation_ && map_from_local_)
                {
                    last_valid_map_from_base_ = raw_base;
                    last_valid_map_from_local_ = map_from_local_;
                }
            }
        }
        if (current_scan_pub_->get_subscription_count() > 0)
        {
            if (!cloud)
            {
                cloud = std::make_shared<CloudType>();
                pcl::fromROSMsg(scan, *cloud);
            }
            publishScan(*cloud, scan.header.stamp, *nav_base * *base_from_body_);
        }
    }

    void registrationWorker()
    {
        while (true)
        {
            std::optional<RegistrationJob> job;
            {
                std::unique_lock<std::mutex> lock(worker_mutex_);
                worker_cv_.wait(lock, [this] {return stop_worker_ || pending_job_.has_value();});
                if (stop_worker_)
                    return;
                job = std::move(pending_job_);
                pending_job_.reset();
            }

            M4F estimate = job->seed.matrix().cast<float>();
            double fitness = 0.0;
            ICPObservability obs;
            localizer_->setInput(job->cloud);
            bool aligned = localizer_->align(estimate, &fitness, &obs);
            if (!aligned && job->is_recovery && job->recovery_alt_seed)
            {
                M4F try_est = job->recovery_alt_seed->matrix().cast<float>();
                double try_fit = 0.0;
                ICPObservability try_obs;
                if (localizer_->align(try_est, &try_fit, &try_obs))
                {
                    estimate = try_est;
                    fitness = try_fit;
                    obs = try_obs;
                    aligned = true;
                }
            }
            if (!aligned && job->is_recovery)
            {
                static constexpr double kYawOffsets[] = {0.35, -0.35, 0.7854, -0.7854};
                for (const double dyaw : kYawOffsets)
                {
                    Eigen::Isometry3d candidate = job->seed;
                    candidate.linear() = Eigen::AngleAxisd(dyaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
                                         candidate.linear();
                    M4F try_est = candidate.matrix().cast<float>();
                    double try_fit = 0.0;
                    ICPObservability try_obs;
                    if (localizer_->align(try_est, &try_fit, &try_obs))
                    {
                        estimate = try_est;
                        fitness = try_fit;
                        obs = try_obs;
                        aligned = true;
                        break;
                    }
                }
                if (!aligned)
                {
                    static constexpr double kXyOffsets[][2] = {
                        {1.5, 0.0}, {-1.5, 0.0}, {0.0, 1.5}, {0.0, -1.5},
                        {2.5, 0.0}, {-2.5, 0.0}, {1.5, 1.5}, {-1.5, -1.5},
                    };
                    for (const auto &dxy : kXyOffsets)
                    {
                        Eigen::Isometry3d candidate = job->seed;
                        candidate.translation().x() += dxy[0];
                        candidate.translation().y() += dxy[1];
                        M4F try_est = candidate.matrix().cast<float>();
                        double try_fit = 0.0;
                        ICPObservability try_obs;
                        if (localizer_->align(try_est, &try_fit, &try_obs))
                        {
                            estimate = try_est;
                            fitness = try_fit;
                            obs = try_obs;
                            aligned = true;
                            break;
                        }
                    }
                }
            }
            const auto finished = Clock::now();
            int current_failures = 0;
            bool should_publish_obs = false;
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                if (job->generation == registration_generation_)
                {
                    last_registration_ = finished;
                    last_obs_ = obs;
                    last_drive_dir_map_ = job->drive_dir_map;
                    should_publish_obs = true;
                    if (!aligned)
                    {
                        if (job->is_recovery)
                        {
                            ++auto_relocalize_attempts_;
                            RCLCPP_WARN_THROTTLE(
                                get_logger(), *get_clock(), 5000,
                                "Auto-relocalization attempt %d failed; will keep retrying from last known pose",
                                auto_relocalize_attempts_);
                        }
                        else if (map_from_local_ && ++tracking_failures_ >= failure_limit_)
                        {
                            map_from_local_.reset();
                            last_fitness_.reset();
                            if (auto_relocalize_on_loss_ && last_valid_map_from_base_)
                            {
                                auto_relocalize_pose_ = last_valid_map_from_base_;
                                auto_relocalize_attempts_ = 0;
                                RCLCPP_WARN(get_logger(), "Map tracking lost; auto-relocalizing from last known pose");
                            }
                            else
                            {
                                RCLCPP_WARN(get_logger(), "Map tracking lost; set a new initial pose");
                            }
                        }
                    }
                    else
                    {
                        if (job->is_initial)
                            RCLCPP_INFO(get_logger(), "Initial pose registered against the map (fitness %.5f m^2)", fitness);
                        else if (job->is_recovery)
                            RCLCPP_INFO(get_logger(), "Auto-relocalized against the map (fitness %.5f m^2)", fitness);
                        const Eigen::Isometry3d map_from_body(estimate.cast<double>());
                        map_from_local_ = map_from_body * job->local_from_body.inverse();
                        initial_base_pose_.reset();
                        auto_relocalize_pose_.reset();
                        auto_relocalize_attempts_ = 0;
                        last_fitness_ = fitness;
                        tracking_failures_ = 0;
                    }
                    current_failures = tracking_failures_;
                }
            }
            if (should_publish_obs)
                publishIcpObservability(job->stamp, obs, job->drive_dir_map, current_failures);
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                registration_busy_ = false;
            }
        }
    }

    std::optional<Eigen::Isometry3d> resolveTfPose(
        const std::optional<Eigen::Isometry3d> &raw_base)
    {
        if (!use_coop_fused_tf_ || !coop_fusion_active_.load())
            return raw_base;
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!coop_fused_pose_ ||
            std::chrono::duration<double>(Clock::now() - coop_fused_rx_).count() > coop_fused_max_age_s_)
            return raw_base;

        // Fusion supplies planar pose. Keep the terrain attitude and height across ICP recovery.
        const auto &fused = coop_fused_pose_;
        Eigen::Isometry3d out = raw_base ? *raw_base : last_valid_map_from_base_.value_or(*fused);
        out.translation().x() = fused->translation().x();
        out.translation().y() = fused->translation().y();
        const double fused_yaw = std::atan2(fused->linear()(1, 0), fused->linear()(0, 0));
        const double raw_yaw = std::atan2(out.linear()(1, 0), out.linear()(0, 0));
        const double dyaw = std::atan2(std::sin(fused_yaw - raw_yaw), std::cos(fused_yaw - raw_yaw));
        out.linear() = Eigen::AngleAxisd(dyaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * out.linear();
        return out;
    }

    void publishCoopFusedTfFallback()
    {
        if (!use_coop_fused_tf_ || !coop_fusion_active_.load())
            return;
        const auto now_mono = Clock::now();
        // Only take over TF broadcasting during hard LiDAR dropout (> 0.25s without scan)
        if (last_scan_receipt_ != Clock::time_point{} &&
            std::chrono::duration<double>(now_mono - last_scan_receipt_).count() < 0.25)
        {
            return;
        }
        std::optional<Eigen::Isometry3d> fused;
        std::optional<Eigen::Isometry3d> ref_base;
        builtin_interfaces::msg::Time fused_stamp{};
        Clock::time_point rx{};
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            fused = coop_fused_pose_;
            fused_stamp = coop_fused_stamp_;
            rx = coop_fused_rx_;
            ref_base = last_valid_map_from_base_;
        }
        if (!fused || rx == Clock::time_point{})
            return;
        if (std::chrono::duration<double>(now_mono - rx).count() > coop_fused_max_age_s_)
            return;
        Eigen::Isometry3d tf_pose = *fused;
        if (ref_base)
            tf_pose.translation().z() = ref_base->translation().z();
        Eigen::Isometry3d map_from_parent = tf_pose;
        if (!odom_frame_.empty())
        {
            try
            {
                const auto odom_from_base = tf_buffer_->lookupTransform(
                    odom_frame_, base_frame_, tf2::TimePointZero);
                map_from_parent = tf_pose * tf2::transformToEigen(odom_from_base).inverse();
            }
            catch (const tf2::TransformException &)
            {
                return;
            }
        }
        auto transform = tf2::eigenToTransform(map_from_parent);
        transform.header.stamp = (fused_stamp.sec > 0 || fused_stamp.nanosec > 0)
            ? fused_stamp
            : builtin_interfaces::msg::Time(now());
        transform.header.frame_id = map_frame_;
        transform.child_frame_id = odom_frame_.empty() ? base_frame_ : odom_frame_;
        tf_broadcaster_->sendTransform(transform);
    }

    bool publishTf(const builtin_interfaces::msg::Time &stamp, const Eigen::Isometry3d &tf_map_from_base)
    {
        Eigen::Isometry3d map_from_parent = tf_map_from_base;
        if (!odom_frame_.empty())
        {
            try
            {
                const auto odom_from_base = tf_buffer_->lookupTransform(
                    odom_frame_, base_frame_, rclcpp::Time(stamp, get_clock()->get_clock_type()));
                map_from_parent = tf_map_from_base * tf2::transformToEigen(odom_from_base).inverse();
            }
            catch (const tf2::TransformException &error)
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Odometry TF unavailable: %s", error.what());
                return false;
            }
        }
        auto transform = tf2::eigenToTransform(map_from_parent);
        transform.header.stamp = stamp;
        transform.header.frame_id = map_frame_;
        transform.child_frame_id = odom_frame_.empty() ? base_frame_ : odom_frame_;
        tf_broadcaster_->sendTransform(transform);

        return true;
    }

    void publishRawOdometry(const builtin_interfaces::msg::Time &stamp, const Eigen::Isometry3d &map_from_base)
    {
        Odometry odometry;
        odometry.header.frame_id = map_frame_;
        odometry.header.stamp = stamp;
        odometry.child_frame_id = base_frame_;
        odometry.pose.pose = tf2::toMsg(map_from_base);
        {
            std::optional<ICPObservability> obs;
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                obs = last_obs_;
            }
            double var_xy = 0.04;
            double var_z = 0.04;
            double var_yaw = 0.01;
            if (obs && obs->valid_info && obs->aligned)
            {
                const double floor_xy = std::max(0.0025, 0.5 * std::max(0.0, obs->fitness_m2));
                const Eigen::Matrix2d H_xy = obs->H_trans.block<2, 2>(0, 0) + Eigen::Matrix2d::Identity() * 1.0;
                const Eigen::Matrix2d cov_xy = H_xy.inverse();
                odometry.pose.covariance[0] = std::clamp(cov_xy(0, 0) + floor_xy, floor_xy, 4.0);
                odometry.pose.covariance[1] = std::clamp(cov_xy(0, 1), -2.0, 2.0);
                odometry.pose.covariance[6] = std::clamp(cov_xy(1, 0), -2.0, 2.0);
                odometry.pose.covariance[7] = std::clamp(cov_xy(1, 1) + floor_xy, floor_xy, 4.0);
                var_z = std::clamp(1.0 / std::max(obs->H_trans(2, 2), 1.0) + floor_xy, floor_xy, 4.0);
                var_yaw = std::clamp(1.0 / std::max(obs->H_rot(2, 2), 1.0) + 0.0025, 0.0025, 1.0);
                odometry.pose.covariance[14] = var_z;
                odometry.pose.covariance[21] = 0.005;
                odometry.pose.covariance[28] = 0.005;
                odometry.pose.covariance[35] = var_yaw;
            }
            else
            {
                odometry.pose.covariance[0] = var_xy;
                odometry.pose.covariance[7] = var_xy;
                odometry.pose.covariance[14] = var_z;
                odometry.pose.covariance[21] = 0.01;
                odometry.pose.covariance[28] = 0.01;
                odometry.pose.covariance[35] = var_yaw;
            }
        }
        odometry_pub_->publish(odometry);
    }

    void publishIcpObservability(
        const builtin_interfaces::msg::Time &stamp,
        const ICPObservability &obs,
        const Eigen::Vector3d &drive_dir_map,
        int tracking_failures)
    {
        if (!icp_obs_pub_ || icp_obs_pub_->get_subscription_count() <= 0)
            return;
        const double scale = std::max(obs.info_weight_scale, 1e-9);
        const double dir_obs = obs.valid_info ? std::max(0.0, drive_dir_map.dot(obs.H_trans * drive_dir_map)) : 0.0;
        const double dir_obs_norm = dir_obs / scale;
        const double lambda_min_xy_norm = obs.lambda_min_xy / scale;
        const double lambda_min_trans_norm = obs.lambda_min_trans / scale;
        const double cond_xy = obs.lambda_max_xy / std::max(obs.lambda_min_xy, 1e-9);

        diagnostic_msgs::msg::DiagnosticStatus status;
        status.name = "hesai_icp_observability";
        status.hardware_id = base_frame_;
        status.level = (obs.aligned && obs.valid_info)
                           ? diagnostic_msgs::msg::DiagnosticStatus::OK
                           : diagnostic_msgs::msg::DiagnosticStatus::WARN;
        status.message = obs.aligned ? "aligned" : "registration_failed";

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

        add_u64("aligned", obs.aligned ? 1U : 0U);
        add_u64("valid_info", obs.valid_info ? 1U : 0U);
        add_kv("registration_fitness_m2", obs.fitness_m2);
        add_u64("source_points", obs.source_points);
        add_u64("inlier_count", obs.inlier_count);
        add_u64("normal_inlier_count", obs.normal_inlier_count);
        add_kv("inlier_ratio", obs.inlier_ratio);
        add_kv("mean_abs_p2pl_residual_m", obs.mean_abs_p2pl_residual_m);
        add_kv("info_weight_scale", obs.info_weight_scale);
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
        add_kv("h_t_xx", obs.H_trans(0, 0));
        add_kv("h_t_xy", obs.H_trans(0, 1));
        add_kv("h_t_yy", obs.H_trans(1, 1));
        add_kv("h_t_zz", obs.H_trans(2, 2));
        add_kv("min_eigvec_x", obs.min_eigvec_xy.x());
        add_kv("min_eigvec_y", obs.min_eigvec_xy.y());
        add_kv("min_eigvec_z", 0.0);
        add_kv("tracking_failures", static_cast<double>(tracking_failures));

        diagnostic_msgs::msg::DiagnosticArray msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = map_frame_;
        msg.status.emplace_back(std::move(status));
        icp_obs_pub_->publish(msg);
    }

    void publishScan(const CloudType &cloud, const builtin_interfaces::msg::Time &stamp,
                     const Eigen::Isometry3d &map_from_body)
    {
        CloudType aligned;
        pcl::transformPointCloud(cloud, aligned, map_from_body.matrix().cast<float>().eval());
        Cloud message;
        pcl::toROSMsg(aligned, message);
        message.header.frame_id = map_frame_;
        message.header.stamp = stamp;
        current_scan_pub_->publish(message);
    }

    void publishStatus()
    {
        bool has_initial = false;
        bool has_auto_relocalize = false;
        bool has_map_from_local = false;
        int tracking_failures = 0;
        std::optional<double> last_fitness;
        std::optional<ICPObservability> last_obs;
        Eigen::Vector3d last_drive_dir_map(1.0, 0.0, 0.0);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            has_initial = initial_base_pose_.has_value();
            has_auto_relocalize = auto_relocalize_pose_.has_value();
            has_map_from_local = map_from_local_.has_value();
            tracking_failures = tracking_failures_;
            last_fitness = last_fitness_;
            last_obs = last_obs_;
            last_drive_dir_map = last_drive_dir_map_;
        }

        diagnostic_msgs::msg::DiagnosticStatus status;
        status.name = "FAST-LIO2 map localization";
        status.hardware_id = base_frame_;
        status.level = diagnostic_msgs::msg::DiagnosticStatus::WARN;
        if (!last_scan_stamp_ || Clock::now() - last_scan_receipt_ > scan_timeout_)
        {
            status.message = "Waiting for synchronized lidar odometry and scan";
            if (has_map_from_local)
            {
                const double stale_sec = last_scan_stamp_ ?
                    std::chrono::duration<double>(Clock::now() - last_scan_receipt_).count() : -1.0;
                RCLCPP_WARN_THROTTLE(
                    get_logger(), *get_clock(), 5000,
                    "FAST-LIO2 synchronized scan stream timed out (%.2f s since last scan)",
                    stale_sec);
            }
        }
        else if (has_initial && !base_from_body_)
            status.message = "Waiting for base-to-lidar TF";
        else if (has_initial)
            status.message = "Registering the manual initial pose";
        else if (has_auto_relocalize)
            status.message = "Auto-relocalizing from last known pose";
        else if (!has_map_from_local)
            status.message = "Set an initial pose in the map";
        else if (tracking_failures > 0)
            status.message = "Map registration failed; propagating with lidar odometry";
        else
        {
            status.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
            status.message = "Tracking";
        }
        if (last_fitness)
        {
            diagnostic_msgs::msg::KeyValue value;
            value.key = "registration_fitness_m2";
            value.value = std::to_string(*last_fitness);
            status.values.emplace_back(std::move(value));
        }
        if (last_obs && last_obs->valid_info)
        {
            const double scale = std::max(last_obs->info_weight_scale, 1e-9);
            const double dir_obs_norm = std::max(0.0, last_drive_dir_map.dot(last_obs->H_trans * last_drive_dir_map)) / scale;
            auto append_kv = [&status](const char *key, double v) {
                diagnostic_msgs::msg::KeyValue kv;
                kv.key = key;
                kv.value = std::isfinite(v) ? std::to_string(v) : "0";
                status.values.emplace_back(std::move(kv));
            };
            append_kv("icp_lambda_min_xy_norm", last_obs->lambda_min_xy / scale);
            append_kv("icp_dir_observability_norm", dir_obs_norm);
            append_kv("icp_inlier_ratio", last_obs->inlier_ratio);
            append_kv("tracking_failures", static_cast<double>(tracking_failures));
        }
        diagnostic_msgs::msg::DiagnosticArray message;
        message.header.stamp = now();
        message.status.emplace_back(std::move(status));
        diagnostics_pub_->publish(message);
    }

    std::string map_frame_, base_frame_, lidar_frame_, odom_frame_, local_frame_;
    Eigen::Isometry3d body_from_lidar_;
    std::mutex state_mutex_;
    std::optional<Eigen::Isometry3d> base_from_body_, initial_base_pose_, auto_relocalize_pose_,
        last_valid_map_from_base_, last_valid_map_from_local_, map_from_local_, last_local_from_body_;
    std::optional<rclcpp::Time> last_scan_stamp_;
    std::optional<double> last_fitness_;
    std::optional<ICPObservability> last_obs_;
    Eigen::Vector3d last_drive_dir_map_{1.0, 0.0, 0.0};
    Clock::time_point last_registration_{}, last_scan_receipt_{};
    std::chrono::duration<double> registration_period_, scan_timeout_;
    bool auto_relocalize_on_loss_ = true;
    bool use_coop_fused_tf_ = true;
    double coop_fused_max_age_s_ = 0.6;
    std::atomic_bool coop_fusion_active_{false};
    std::optional<Eigen::Isometry3d> coop_fused_pose_;
    builtin_interfaces::msg::Time coop_fused_stamp_{};
    Clock::time_point coop_fused_rx_{};
    double lio_jump_translation_m_ = 1.5;
    double lio_jump_yaw_rad_ = 0.7854;
    int failure_limit_, tracking_failures_ = 0;
    int auto_relocalize_attempts_ = 0;
    std::uint64_t registration_generation_ = 0;
    std::mutex worker_mutex_;
    std::condition_variable worker_cv_;
    bool stop_worker_ = false;
    bool registration_busy_ = false;
    std::optional<RegistrationJob> pending_job_;
    std::thread registration_thread_;
    std::unique_ptr<ICPLocalizer> localizer_;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    message_filters::Subscriber<Cloud> cloud_sub_;
    message_filters::Subscriber<Odometry> odom_sub_;
    std::unique_ptr<message_filters::TimeSynchronizer<Cloud, Odometry>> synchronizer_;
    rclcpp::Subscription<InitialPose>::SharedPtr initial_pose_sub_;
    rclcpp::Subscription<Odometry>::SharedPtr coop_fused_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr coop_active_sub_;
    rclcpp::TimerBase::SharedPtr coop_tf_timer_;
    rclcpp::Publisher<Cloud>::SharedPtr global_map_pub_, current_scan_pub_;
    rclcpp::Publisher<Odometry>::SharedPtr odometry_pub_;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_pub_, icp_obs_pub_;
    rclcpp::TimerBase::SharedPtr diagnostics_timer_;
    std::atomic_bool clock_rewound_{false};
    rclcpp::JumpHandler::SharedPtr clock_jump_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    try
    {
        rclcpp::spin(std::make_shared<HesaiLocalizerNode>());
    }
    catch (const std::exception &error)
    {
        RCLCPP_FATAL(rclcpp::get_logger("hesai_localizer_node"), "%s", error.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
