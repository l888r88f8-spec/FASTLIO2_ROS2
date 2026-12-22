#include "hesai_scan.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <sensor_msgs/point_cloud2_iterator.hpp>

namespace {
using Field = sensor_msgs::msg::PointField;

const Field &field(const sensor_msgs::msg::PointCloud2 &message, const std::string &name)
{
    const auto found = std::find_if(message.fields.begin(), message.fields.end(),
                                   [&](const Field &entry) { return entry.name == name; });
    if (found == message.fields.end() || found->count != 1)
        throw std::invalid_argument("Invalid or missing PointCloud2 field: " + name);
    return *found;
}

template<class T>
T read(const std::uint8_t *point, const Field &entry)
{
    T value;
    std::memcpy(&value, point + entry.offset, sizeof(value));
    return value;
}

void requireField(const Field &entry, std::uint8_t type, std::size_t length, std::size_t step)
{
    if (entry.datatype != type || entry.offset > step || length > step - entry.offset)
        throw std::invalid_argument("Unexpected PointCloud2 layout for " + entry.name);
}

struct Return
{
    PointType point;
    double timestamp;
    float range_squared = std::numeric_limits<float>::infinity();
    std::uint32_t cell;
};
}  // namespace

LidarScan readHesaiScan(const sensor_msgs::msg::PointCloud2 &message,
                       const Config &config, int rows, int columns)
{
    const auto captured_time = static_cast<double>(message.header.stamp.sec) +
                               message.header.stamp.nanosec * 1e-9;
    LidarScan scan{captured_time, captured_time, CloudType::Ptr(new CloudType), {}};
    if (message.is_bigendian || message.height == 0 || message.point_step == 0 ||
        static_cast<std::size_t>(message.width) * message.point_step > message.row_step ||
        message.height > message.data.size() / std::max(1U, message.row_step))
        throw std::invalid_argument("Invalid Hesai PointCloud2 storage");

    const auto &x = field(message, "x");
    const auto &y = field(message, "y");
    const auto &z = field(message, "z");
    const auto &intensity = field(message, "intensity");
    const auto &ring = field(message, "ring");
    const bool absolute = std::any_of(message.fields.begin(), message.fields.end(),
                                     [](const Field &entry) { return entry.name == "timestamp"; });
    const auto &time = field(message, absolute ? "timestamp" : "time");
    for (const auto *entry : {&x, &y, &z, &intensity})
        requireField(*entry, Field::FLOAT32, sizeof(float), message.point_step);
    const bool ring_u8 = ring.datatype == Field::UINT8;
    requireField(ring, ring_u8 ? Field::UINT8 : Field::UINT16,
                 ring_u8 ? sizeof(std::uint8_t) : sizeof(std::uint16_t), message.point_step);
    const bool time_f64 = time.datatype == Field::FLOAT64;
    requireField(time, time_f64 ? Field::FLOAT64 : Field::FLOAT32,
                 time_f64 ? sizeof(double) : sizeof(float), message.point_step);

    std::vector<Return> returns(static_cast<std::size_t>(rows) * columns);
    const float min_range = config.lidar_min_range * config.lidar_min_range;
    const float max_range = config.lidar_max_range * config.lidar_max_range;
    const double azimuth_scale = columns / (2.0 * std::acos(-1.0));
    double start = std::numeric_limits<double>::infinity();
    double end = -start;
    for (std::uint32_t row = 0; row < message.height; ++row)
    {
        for (std::uint32_t column = 0; column < message.width; ++column)
        {
            const auto *data = message.data.data() + static_cast<std::size_t>(row) * message.row_step +
                               static_cast<std::size_t>(column) * message.point_step;
            const auto channel = ring_u8 ? read<std::uint8_t>(data, ring) : read<std::uint16_t>(data, ring);
            const double value = time_f64 ? read<double>(data, time) : read<float>(data, time);
            if (channel >= rows || !std::isfinite(value))
                continue;
            const double stamp = absolute ? value : captured_time + value;
            PointType point{};
            point.x = read<float>(data, x);
            point.y = read<float>(data, y);
            point.z = read<float>(data, z);
            point.intensity = read<float>(data, intensity);
            const float distance = point.x * point.x + point.y * point.y + point.z * point.z;
            if (!std::isfinite(distance) || !std::isfinite(point.intensity) ||
                distance < min_range || distance > max_range)
                continue;
            start = std::min(start, stamp);
            end = std::max(end, stamp);
            const auto azimuth = static_cast<int>(std::lround(std::atan2(point.y, point.x) * azimuth_scale));
            const auto cell = static_cast<std::uint32_t>(channel * columns + (azimuth + columns) % columns);
            if (distance < returns[cell].range_squared)
                returns[cell] = {point, stamp, distance, cell};
        }
    }
    if (!std::isfinite(start))
        return scan;
    if (end - start > 1.0)
        throw std::invalid_argument("Hesai point timestamps must be in seconds within one scan");

    // Compute front-face-only per-point surface normals on the ordered (rows x columns) range image.
    // A single scan only observes one side of thin walls, so comparing this scan normal against the
    // ikd-Tree fitted plane normal rejects fake horizontal planes bridging front/back faces of thin walls
    // as well as 90-degree wall-floor corner fillets.
    auto cellValid = [&](int r, int c) -> bool {
        return std::isfinite(returns[static_cast<std::size_t>(r) * columns + c].range_squared);
    };
    auto cellPos = [&](int r, int c) -> V3D {
        const PointType &pt = returns[static_cast<std::size_t>(r) * columns + c].point;
        return V3D(pt.x, pt.y, pt.z);
    };
    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < columns; ++c)
        {
            const std::size_t idx = static_cast<std::size_t>(r) * columns + c;
            if (!std::isfinite(returns[idx].range_squared))
                continue;
            const V3D p = cellPos(r, c);
            const double rng = std::sqrt(static_cast<double>(returns[idx].range_squared));

            bool has_h = false;
            V3D vh = V3D::Zero();
            const double max_hd = std::max(0.15, 0.30 * rng);
            for (int step : {3, 2, 1})
            {
                double best_d = max_hd;
                for (int sign : {-1, 1})
                {
                    const int cc = (c + sign * step + columns) % columns;
                    if (!cellValid(r, cc))
                        continue;
                    const V3D diff = cellPos(r, cc) - p;
                    const double d = diff.norm();
                    if (d > 0.01 && d < best_d)
                    {
                        best_d = d;
                        vh = diff;
                        has_h = true;
                    }
                }
                if (has_h)
                    break;
            }

            bool has_v = false;
            V3D vv = V3D::Zero();
            double best_vd = std::numeric_limits<double>::infinity();
            for (int dr : {-1, 1})
            {
                const int rr = r + dr;
                if (rr < 0 || rr >= rows)
                    continue;
                for (int dc : {0, -1, 1, -2, 2})
                {
                    const int cc = (c + dc + columns) % columns;
                    if (!cellValid(rr, cc))
                        continue;
                    const V3D diff = cellPos(rr, cc) - p;
                    const double d = diff.norm();
                    if (d > 0.02 && d < best_vd)
                    {
                        best_vd = d;
                        vv = diff;
                        has_v = true;
                    }
                    break;
                }
            }

            if (has_h && has_v)
            {
                V3D nrm = vh.cross(vv);
                const double nrm_len = nrm.norm();
                if (nrm_len > 1e-6)
                {
                    nrm /= nrm_len;
                    if (nrm.dot(-p) < 0.0)
                        nrm = -nrm;
                    returns[idx].point.normal_x = static_cast<float>(nrm(0));
                    returns[idx].point.normal_y = static_cast<float>(nrm(1));
                    returns[idx].point.normal_z = static_cast<float>(nrm(2));
                }
            }
        }
    }

    returns.erase(std::remove_if(returns.begin(), returns.end(),
                  [](const Return &point) { return !std::isfinite(point.range_squared); }), returns.end());
    std::sort(returns.begin(), returns.end(), [](const Return &a, const Return &b) {
        return a.timestamp < b.timestamp;
    });
    scan.start_time = start;
    scan.end_time = end;
    scan.cloud->reserve(returns.size());
    scan.projection_cells.reserve(returns.size());
    for (auto &entry : returns)
    {
        entry.point.curvature = static_cast<float>((entry.timestamp - start) * 1000.0);
        scan.cloud->push_back(entry.point);
        scan.projection_cells.push_back(entry.cell);
    }
    return scan;
}

sensor_msgs::msg::PointCloud2 encodeProjectedCloud(
    const CloudType &cloud, const std::vector<std::uint32_t> &projection_cells)
{
    if (cloud.size() != projection_cells.size())
        throw std::invalid_argument("Hesai projection does not match the deskewed scan");
    sensor_msgs::msg::PointCloud2 message;
    message.height = 1;
    message.is_dense = true;
    sensor_msgs::PointCloud2Modifier modifier(message);
    modifier.setPointCloud2Fields(5, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32,
                                  "z", 1, Field::FLOAT32, "intensity", 1, Field::FLOAT32,
                                  "projection_cell", 1, Field::UINT32);
    modifier.resize(cloud.size());
    sensor_msgs::PointCloud2Iterator<float> x(message, "x"), y(message, "y"), z(message, "z"), intensity(message, "intensity");
    sensor_msgs::PointCloud2Iterator<std::uint32_t> cell(message, "projection_cell");
    for (std::size_t i = 0; i < cloud.size(); ++i, ++x, ++y, ++z, ++intensity, ++cell)
    {
        *x = cloud[i].x;
        *y = cloud[i].y;
        *z = cloud[i].z;
        *intensity = cloud[i].intensity;
        *cell = projection_cells[i];
    }
    return message;
}
