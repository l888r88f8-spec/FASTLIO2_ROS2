// SPDX-License-Identifier: BSD-3-Clause
// Ground segmentation attribution and redistribution terms are in LICENSE.ground_segmentation.
#include "ground_segmentation.h"

#include <opencv2/core.hpp>
#include <pcl/common/point_tests.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <limits>
#include <memory>
#include <stdexcept>

namespace pgo {
namespace {

struct GroundRingRange
{
    int start;
    int end;
};

GroundRingRange normalizeGroundScanRange(
    int configuredStart, int configuredEnd, int scanCount)
{
    if (scanCount <= 0)
        return {0, -1};

    if (configuredEnd < 0)
        configuredEnd = scanCount - 1;

    int start = std::clamp(configuredStart, 0, scanCount - 1);
    int end = std::clamp(configuredEnd, 0, scanCount - 1);
    if (start > end)
        std::swap(start, end);

    return {start, end};
}

bool isGroundOutputRing(int ring, const GroundRingRange &range)
{
    return ring >= range.start && ring <= range.end;
}

using PointType = pcl::PointXYZI;
constexpr float kDegToRad = 3.14159265358979323846F / 180.0F;
constexpr float kMinPlaneNorm = 1e-6F;
float pointToPlaneDistance(const PointType &point,
                           const pcl::ModelCoefficients &coefficients)
{
    if (coefficients.values.size() < 4)
        return std::numeric_limits<float>::max();

    const float a = coefficients.values[0];
    const float b = coefficients.values[1];
    const float c = coefficients.values[2];
    const float d = coefficients.values[3];
    const float norm = std::sqrt(a * a + b * b + c * c);
    if (norm < kMinPlaneNorm)
        return std::numeric_limits<float>::max();

    return std::fabs(a * point.x + b * point.y + c * point.z + d) / norm;
}

// 判断平面法向量相对竖直方向的倾角是否在允许范围内。
bool isPlaneNormalWithinAngle(const pcl::ModelCoefficients &coefficients,
                              const float max_angle_rad)
{
    if (coefficients.values.size() < 3)
        return false;

    const float a = coefficients.values[0];
    const float b = coefficients.values[1];
    const float c = coefficients.values[2];
    const float norm = std::sqrt(a * a + b * b + c * c);
    if (norm < kMinPlaneNorm)
        return false;

    const float cos_angle = std::fabs(c) / norm;
    const float clamped = std::clamp(cos_angle, 0.0f, 1.0f);
    return std::acos(clamped) <= max_angle_rad;
}


std::size_t CellCount(int rows, int columns) {
  if (rows <= 0 || columns <= 0 ||
      static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() /
          static_cast<std::size_t>(columns))
    throw std::invalid_argument("invalid ground projection dimensions");
  const auto count=static_cast<std::size_t>(rows)*static_cast<std::size_t>(columns);
  if (count > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("ground projection exceeds uint32 index range");
  return count;
}
class CurrentGroundEngine {
 public:
  CurrentGroundEngine(const GroundSegmentationConfig& config,
      const pcl::PointCloud<PointType>& organized,
      const std::vector<std::uint8_t>& valid,int rows,int columns)
      : config_(config),rows_(rows),columns_(columns),fullCloud(&organized),
        rangeMat(rows,columns,CV_32F,cv::Scalar(FLT_MAX)) {
    for(std::size_t index=0;index<valid.size();++index)
      if(valid[index]) rangeMat.at<float>(index/columns,index%columns)=0.0F;
    resetGroundMatrix();
    buildSortedColumnsAndWallMask();
  }
  pcl::PointCloud<PointType> run() {
    auto ground = std::make_shared<pcl::PointCloud<PointType>>();
    extractLocalGroundFromScan(ground);
    return std::move(*ground);
  }
 private:
  struct ColumnEntry
  {
    int row;
    float r;
    float z;
    bool is_wall;
  };

  const GroundSegmentationConfig& config_;
  int rows_,columns_;
  const pcl::PointCloud<PointType>* fullCloud;
  cv::Mat rangeMat,groundMat;
  std::vector<std::vector<ColumnEntry>> sortedColumns_;

    // 清空或重建当前帧的地面分类矩阵。
    void resetGroundMatrix()
    {
        if (groundMat.rows != rows_ || groundMat.cols != columns_)
        {
            groundMat = cv::Mat(rows_, columns_, CV_8S, cv::Scalar::all(0));
            return;
        }
        groundMat.setTo(cv::Scalar::all(0));
    }

    // 按方位角列将有效点依水平距离从近到远排序，并标记竖直墙柱点，
    // 消除对雷达 ring 编号升/降序方向的依赖，并防止斜坡拟合平面远距外推切入竖直墙面。
    void buildSortedColumnsAndWallMask()
    {
        sortedColumns_.clear();
        sortedColumns_.resize(static_cast<std::size_t>(columns_));
        const bool has_range_limit = (config_.max_ground_range_m > 0.0);
        const float keep_max_r = has_range_limit
            ? static_cast<float>(config_.max_ground_range_m + std::max(0.5, config_.wall_column_range_tol_m))
            : std::numeric_limits<float>::infinity();
        const bool detect_walls =
            (config_.wall_column_min_z_span_m > 0.0 && config_.wall_column_range_tol_m > 0.0);
        const float wall_r_tol = static_cast<float>(config_.wall_column_range_tol_m);
        const float wall_min_dz = static_cast<float>(config_.wall_column_min_z_span_m);
        constexpr float kWallMaxDz = 1.20f;
        // tan(50 deg) ~= 1.1918: well above 30 deg drivable ramps (tan=0.577) and below
        // vertical walls even when viewed from a 30 deg pitched vehicle (tan(60 deg)=1.732).
        constexpr float kWallMinSlope = 1.1918f;
        const float strict_above_r_tol = std::min(0.08f, wall_r_tol);

        for (int j = 0; j < columns_; ++j)
        {
            auto &col = sortedColumns_[static_cast<std::size_t>(j)];
            col.reserve(static_cast<std::size_t>(rows_));
            for (int i = 0; i < rows_; ++i)
            {
                if (!hasValidGroundCell(i, j))
                    continue;
                const PointType &pt = fullCloud->points[j + i * columns_];
                const float r = std::hypot(pt.x, pt.y);
                if (!std::isfinite(r) || r > keep_max_r)
                    continue;
                col.push_back(ColumnEntry{i, r, pt.z, false});
            }
            if (col.size() < 2u)
                continue;
            std::sort(col.begin(), col.end(), [](const ColumnEntry &a, const ColumnEntry &b) {
                if (a.r != b.r)
                    return a.r < b.r;
                return a.z < b.z;
            });
            if (!detect_walls)
                continue;

            const std::size_t n = col.size();
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t m = k + 1; m < n; ++m)
                {
                    const float dr = col[m].r - col[k].r;
                    if (dr > wall_r_tol)
                        break;
                    const float dz = col[m].z - col[k].z;
                    const float abs_dz = std::fabs(dz);
                    if (abs_dz < wall_min_dz || abs_dz > kWallMaxDz)
                        continue;
                    if (abs_dz > std::max(0.01f, dr) * kWallMinSlope)
                    {
                        // Always mark the upper point of a steep vertical pair as wall;
                        // also mark the lower point when it sits directly under the upper
                        // point on the same vertical wall face (|dr| <= 0.08m), preserving
                        // flat floor points slightly in front of the wall foot.
                        if (dz > 0.0f)
                        {
                            col[m].is_wall = true;
                            if (dr <= strict_above_r_tol)
                                col[k].is_wall = true;
                        }
                        else
                        {
                            col[k].is_wall = true;
                            if (dr <= strict_above_r_tol)
                                col[m].is_wall = true;
                        }
                    }
                }
            }
        }
    }

    bool withinGroundRange(float r) const
    {
        return config_.max_ground_range_m <= 0.0 ||
               static_cast<double>(r) <= config_.max_ground_range_m;
    }

    // 利用近处非墙面相邻点构造初始地面种子点云（按水平距离由近到远，限制最大跨距）。
    void buildGroundSeedCloud(pcl::PointCloud<PointType>::Ptr seedCloud)
    {
        seedCloud->clear();

        const auto [groundScanStart, groundScanEnd] = getGroundScanRange();
        if (groundScanEnd <= groundScanStart)
            return;

        const float groundAngleThresholdRad = config_.angle_threshold_deg * kDegToRad;
        const bool has_gap_limit = (config_.max_seed_horizontal_gap_m > 0.0);
        const float max_seed_gap = static_cast<float>(config_.max_seed_horizontal_gap_m);

        for (int j = 0; j < columns_; ++j)
        {
            const auto &col = sortedColumns_[static_cast<std::size_t>(j)];
            std::size_t prev_idx = col.size();
            for (std::size_t k = 0; k < col.size(); ++k)
            {
                const auto &cur = col[k];
                if (!withinGroundRange(cur.r))
                    break;
                if (prev_idx < col.size() && (cur.z - col[prev_idx].z) > 1.20f)
                {
                    // Overhead structure (bridge underside / ceiling): skip without
                    // breaking ground seed pairing underneath.
                    continue;
                }
                if (cur.is_wall)
                    break;
                if (!shouldOutputGroundPoint(cur.row))
                    continue;

                if (prev_idx < col.size())
                {
                    const auto &nearEntry = col[prev_idx];
                    const int lowerInd = j + nearEntry.row * columns_;
                    const int upperInd = j + cur.row * columns_;
                    const PointType &lowerPoint = fullCloud->points[lowerInd];
                    const PointType &upperPoint = fullCloud->points[upperInd];

                    const float dX = upperPoint.x - lowerPoint.x;
                    const float dY = upperPoint.y - lowerPoint.y;
                    const float dZ = upperPoint.z - lowerPoint.z;
                    const float horizontalDistance = std::sqrt(dX * dX + dY * dY);
                    if (horizontalDistance >= kMinPlaneNorm &&
                        (!has_gap_limit || horizontalDistance <= max_seed_gap))
                    {
                        const float verticalAngle = std::atan2(dZ, horizontalDistance);
                        if (std::fabs(verticalAngle) <= groundAngleThresholdRad)
                        {
                            groundMat.at<signed char>(nearEntry.row, j) = 1;
                            groundMat.at<signed char>(cur.row, j) = 1;
                            seedCloud->push_back(lowerPoint);
                            seedCloud->push_back(upperPoint);
                        }
                    }
                }
                prev_idx = k;
            }
        }
    }

    // 对地面种子点云拟合局部平面，并检查法向方向是否合理。
    bool fitGroundPlane(const pcl::PointCloud<PointType>::Ptr &seedCloud,
                        pcl::ModelCoefficients::Ptr coefficients,
                        pcl::PointIndices::Ptr inliers)
    {
        if (seedCloud->size() < static_cast<size_t>(config_.plane_min_points))
            return false;

        pcl::SACSegmentation<PointType> segmentation;
        segmentation.setOptimizeCoefficients(true);
        segmentation.setModelType(pcl::SACMODEL_PLANE);
        segmentation.setMethodType(pcl::SAC_RANSAC);
        segmentation.setMaxIterations(200);
        segmentation.setDistanceThreshold(config_.plane_distance);
        segmentation.setInputCloud(seedCloud);
        segmentation.segment(*inliers, *coefficients);

        if (inliers->indices.size() < static_cast<size_t>(config_.plane_min_points))
            return false;

        return isPlaneNormalWithinAngle(*coefficients, config_.plane_max_angle_deg * kDegToRad);
    }

    // 判断距离图中的指定单元是否包含有效点。
    bool hasValidGroundCell(int row, int column) const
    {
        return row >= 0 && row < rows_ &&
               column >= 0 && column < columns_ &&
               rangeMat.at<float>(row, column) != FLT_MAX;
    }

    // 返回用于地面种子的 ring 行号范围 [start, end]。
    std::pair<int, int> getGroundScanRange() const
    {
        const auto range = normalizeGroundScanRange(
            config_.scan_start_index, config_.scan_end_index, rows_);
        return {range.start, range.end};
    }

    // 地面建图输出仍只使用配置的 ring 范围。
    bool shouldOutputGroundPoint(int row) const
    {
        const auto [groundScanStart, groundScanEnd] = getGroundScanRange();
        const GroundRingRange outputRange{
            groundScanStart, groundScanEnd};
        return isGroundOutputRing(row, outputRange);
    }

    void markGroundCellForNonGroundFiltering(
        int row, int column, const PointType &point,
        pcl::PointCloud<PointType>::Ptr groundOutput)
    {
        groundMat.at<signed char>(row, column) = 1;
        if (shouldOutputGroundPoint(row))
            groundOutput->push_back(point);
    }

    // 判断两个相邻候选点是否在局部几何上连续，可视为同一片地面。
    bool isGroundConnected(int fromRow, int fromColumn, int toRow, int toColumn) const
    {
        if (!hasValidGroundCell(fromRow, fromColumn) ||
            !hasValidGroundCell(toRow, toColumn))
        {
            return false;
        }

        const PointType &fromPoint =
            fullCloud->points[fromColumn + fromRow * columns_];
        const PointType &toPoint =
            fullCloud->points[toColumn + toRow * columns_];

        const float dX = toPoint.x - fromPoint.x;
        const float dY = toPoint.y - fromPoint.y;
        const float dZ = toPoint.z - fromPoint.z;
        const float horizontalDistance = std::sqrt(dX * dX + dY * dY);
        if (horizontalDistance < kMinPlaneNorm)
            return std::fabs(dZ) <= config_.plane_distance;

        const float localAngle = std::atan2(std::fabs(dZ), horizontalDistance);
        const float maxLinkAngle = std::max(config_.plane_max_angle_deg * kDegToRad,
                                            config_.angle_threshold_deg * 2.0f * kDegToRad);
        return localAngle <= maxLinkAngle;
    }

    bool crossesUpwardStep(int fromRow, int toRow, int column,
                           const pcl::ModelCoefficients &plane) const
    {
        if (config_.max_step_height <= 0.0 || std::fabs(plane.values[2]) < kMinPlaneNorm)
            return false;

        const PointType &from = fullCloud->points[column + fromRow * columns_];
        const PointType &to = fullCloud->points[column + toRow * columns_];
        const float expectedRise = -(plane.values[0] * (to.x - from.x) +
                                     plane.values[1] * (to.y - from.y)) / plane.values[2];
        return to.z - from.z - expectedRise > config_.max_step_height;
    }

    static float signedHeightAbovePlane(const PointType &point,
                                        const pcl::ModelCoefficients &plane)
    {
        if (plane.values.size() < 4 || std::fabs(plane.values[2]) < kMinPlaneNorm)
            return 0.0f;
        const float expected_z =
            -(plane.values[0] * point.x + plane.values[1] * point.y + plane.values[3]) /
            plane.values[2];
        return point.z - expected_z;
    }

    // 从 groundMat 中收集真实量测到的地面种子点（拟合失败回退路径，仍执行距离、墙柱与台阶约束）。
    void collectMeasuredGroundSeeds(pcl::PointCloud<PointType>::Ptr groundOutput)
    {
        groundOutput->clear();
        constexpr float kOverheadClearanceM = 1.20f;
        const float max_slope = std::tan(config_.angle_threshold_deg * kDegToRad);
        const float max_gap = (config_.max_seed_horizontal_gap_m > 0.0)
            ? std::max(4.5f, static_cast<float>(config_.max_seed_horizontal_gap_m * 1.8))
            : std::numeric_limits<float>::infinity();

        for (int j = 0; j < columns_; ++j)
        {
            const auto &col = sortedColumns_[static_cast<std::size_t>(j)];
            bool has_prev = false;
            bool has_slope = false;
            float prev_r = 0.0f;
            float prev_z = 0.0f;
            float prev_slope = 0.0f;

            for (const auto &entry : col)
            {
                if (!withinGroundRange(entry.r))
                    break;
                if (has_prev && (entry.z - prev_z) > kOverheadClearanceM)
                    continue;
                if (entry.is_wall)
                    break;
                if (has_prev)
                {
                    const float dr = entry.r - prev_r;
                    const float dz = entry.z - prev_z;
                    const float expected_rise = has_slope ? (prev_slope * dr) : 0.0f;
                    if (config_.max_step_height > 0.0 &&
                        (dz - expected_rise) > static_cast<float>(config_.max_step_height))
                    {
                        break;
                    }
                    if (dr > max_gap)
                        break;
                }
                if (!shouldOutputGroundPoint(entry.row) ||
                    groundMat.at<signed char>(entry.row, j) != 1)
                {
                    // Even an unpaired closer floor point establishes the lower baseline so
                    // an upward step onto a flat raised platform cannot start a new seed run.
                    if (!has_prev)
                    {
                        prev_r = entry.r;
                        prev_z = entry.z;
                        has_prev = true;
                    }
                    continue;
                }

                if (has_prev)
                {
                    const float dr = entry.r - prev_r;
                    const float dz = entry.z - prev_z;
                    if (dr >= kMinPlaneNorm)
                    {
                        const float local_slope = dz / dr;
                        if (std::fabs(local_slope) > max_slope)
                            break;
                        prev_slope = std::clamp(local_slope, -max_slope, max_slope);
                        has_slope = true;
                    }
                }
                groundOutput->push_back(fullCloud->points[j + entry.row * columns_]);
                prev_r = entry.r;
                prev_z = entry.z;
                has_prev = true;
            }
        }
    }

    // 根据拟合平面按水平距离由近到远连续提取地面，遇竖直墙柱或台阶截断，跳过头顶高架桥底。
    void extractGroundPointsFromPlane(const pcl::ModelCoefficients::Ptr &coefficients,
                                      const cv::Mat &seedMat,
                                      pcl::PointCloud<PointType>::Ptr groundOutput)
    {
        groundOutput->clear();
        constexpr float kOverheadClearanceM = 1.20f;
        const float max_propagate_gap = (config_.max_seed_horizontal_gap_m > 0.0)
            ? std::max(4.5f, static_cast<float>(config_.max_seed_horizontal_gap_m * 1.8))
            : std::numeric_limits<float>::infinity();

        for (int j = 0; j < columns_; ++j)
        {
            const auto &col = sortedColumns_[static_cast<std::size_t>(j)];
            if (col.empty())
                continue;

            std::size_t minConfirmedIdx = col.size();
            std::size_t maxConfirmedIdx = col.size();
            std::size_t blockedIdx = col.size();

            for (std::size_t k = 0; k < col.size(); ++k)
            {
                const auto &entry = col[k];
                if (!withinGroundRange(entry.r))
                {
                    blockedIdx = k;
                    break;
                }
                const PointType &point = fullCloud->points[j + entry.row * columns_];
                const float height_above = signedHeightAbovePlane(point, *coefficients);
                if (height_above > kOverheadClearanceM)
                {
                    // Overhead ceiling / upper-deck underside: skip without blocking ground below.
                    continue;
                }
                if (entry.is_wall)
                {
                    blockedIdx = k;
                    break;
                }
                const bool nearPlane =
                    pointToPlaneDistance(point, *coefficients) <= config_.plane_distance;
                if (maxConfirmedIdx < col.size())
                {
                    if (crossesUpwardStep(col[maxConfirmedIdx].row, entry.row, j, *coefficients))
                    {
                        blockedIdx = k;
                        break;
                    }
                    if (!nearPlane && config_.max_step_height > 0.0 &&
                        height_above > static_cast<float>(config_.max_step_height))
                    {
                        blockedIdx = k;
                        break;
                    }
                }
                if (seedMat.at<signed char>(entry.row, j) != 1 || !nearPlane)
                    continue;
                if (maxConfirmedIdx < col.size() &&
                    (entry.r - col[maxConfirmedIdx].r) > max_propagate_gap)
                {
                    blockedIdx = k;
                    break;
                }

                markGroundCellForNonGroundFiltering(entry.row, j, point, groundOutput);
                if (minConfirmedIdx == col.size())
                    minConfirmedIdx = k;
                maxConfirmedIdx = k;
            }

            if (maxConfirmedIdx == col.size())
                continue;

            // Propagate outward (increasing range) from the farthest confirmed seed.
            std::size_t prevIdx = maxConfirmedIdx;
            for (std::size_t k = maxConfirmedIdx + 1u; k < blockedIdx; ++k)
            {
                const auto &entry = col[k];
                if (!withinGroundRange(entry.r))
                    break;
                const PointType &point = fullCloud->points[j + entry.row * columns_];
                const float height_above = signedHeightAbovePlane(point, *coefficients);
                if (height_above > kOverheadClearanceM)
                    continue;
                if (entry.is_wall)
                    break;
                if ((entry.r - col[prevIdx].r) > max_propagate_gap)
                    break;
                const bool nearPlane =
                    pointToPlaneDistance(point, *coefficients) <= config_.plane_distance;
                if (!nearPlane || !isGroundConnected(col[prevIdx].row, j, entry.row, j) ||
                    crossesUpwardStep(col[prevIdx].row, entry.row, j, *coefficients))
                {
                    break;
                }
                markGroundCellForNonGroundFiltering(entry.row, j, point, groundOutput);
                prevIdx = k;
            }

            // Propagate inward (decreasing range) from the nearest confirmed seed.
            prevIdx = minConfirmedIdx;
            for (std::size_t k = minConfirmedIdx; k > 0u; --k)
            {
                const std::size_t idx = k - 1u;
                const auto &entry = col[idx];
                const PointType &point = fullCloud->points[j + entry.row * columns_];
                const float height_above = signedHeightAbovePlane(point, *coefficients);
                if (height_above > kOverheadClearanceM)
                    continue;
                if (entry.is_wall)
                    break;
                if ((col[prevIdx].r - entry.r) > max_propagate_gap)
                    break;
                const bool nearPlane =
                    pointToPlaneDistance(point, *coefficients) <= config_.plane_distance;
                if (!nearPlane || !isGroundConnected(entry.row, j, col[prevIdx].row, j) ||
                    crossesUpwardStep(entry.row, col[prevIdx].row, j, *coefficients))
                {
                    break;
                }
                markGroundCellForNonGroundFiltering(entry.row, j, point, groundOutput);
                prevIdx = idx;
            }
        }
    }

    // 通过种子构造与平面拟合，从当前扫描中提取局部地面。
    bool extractLocalGroundFromScan(pcl::PointCloud<PointType>::Ptr groundOutput)
    {
        pcl::PointCloud<PointType>::Ptr seedCloud(new pcl::PointCloud<PointType>());
        buildGroundSeedCloud(seedCloud);
        if (seedCloud->empty())
            return false;

        pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients());
        pcl::PointIndices::Ptr inliers(new pcl::PointIndices());
        if (!fitGroundPlane(seedCloud, coefficients, inliers))
        {
            collectMeasuredGroundSeeds(groundOutput);
            return !groundOutput->empty();
        }

        const cv::Mat seedMat = groundMat;
        if (config_.max_step_height > 0.0)
        {
            // Only confirmed points should reach the final classification mask.
            groundMat = seedMat.clone();
            groundMat.setTo(0, seedMat == 1);
        }
        extractGroundPointsFromPlane(coefficients, seedMat, groundOutput);
        if (groundOutput->empty())
        {
            groundMat = seedMat;
            collectMeasuredGroundSeeds(groundOutput);
        }
        return !groundOutput->empty();
    }

};
}  // namespace

pcl::PointCloud<pcl::PointXYZI> segmentProjectedGround(
    const GroundSegmentationConfig &config,
    const pcl::PointCloud<pcl::PointXYZI> &projected,
    const std::vector<std::uint32_t> &projection_indices,
    int rows, int columns)
{
    const auto count = CellCount(rows, columns);
    if (projected.size() != projection_indices.size())
        throw std::invalid_argument("ground projection index count does not match scan");

    pcl::PointCloud<pcl::PointXYZI> organized;
    organized.resize(count);
    std::vector<std::uint8_t> valid(count, 0);
    for (std::size_t index = 0; index < projection_indices.size(); ++index)
    {
        const auto cell = projection_indices[index];
        if (cell >= count || valid[cell])
            throw std::invalid_argument("ground projection index is duplicate or out of range");
        if (!pcl::isFinite(projected[index]))
            throw std::invalid_argument("ground projection contains a nonfinite point");
        organized[cell] = projected[index];
        valid[cell] = 1;
    }
    return CurrentGroundEngine(config, organized, valid, rows, columns).run();
}

}  // namespace pgo
