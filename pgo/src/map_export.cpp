#include "map_export.h"

#include <array>
#include <chrono>
#include <stdexcept>
#include <string_view>
#include <pcl/io/pcd_io.h>

namespace fs = std::filesystem;

void writePcd(const fs::path &path, const CloudType &cloud)
{
    if (cloud.empty() || pcl::io::savePCDFileBinary(path.string(), cloud) != 0)
        throw std::runtime_error("Could not save " + path.string());
}

void writeHesaiMaps(const fs::path &directory, const CloudType &global, const CloudType &ground)
{
    struct Artifact
    {
        const char *name;
        const CloudType *cloud;
        bool backed_up = false;
        bool replaced = false;
    };
    // Indexes for an older map must not be used with the new map geometry.
    std::array<Artifact, 4> artifacts{{
        {"GlobalMap.pcd", &global}, {"GroundMap.pcd", &ground}, {"tiled", nullptr}, {"sc_db.bin", nullptr}
    }};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto staging = directory / (".pgo-save-" + std::to_string(stamp));
    if (!fs::create_directory(staging))
        throw std::runtime_error("Could not create a staging directory in " + directory.string());
    try
    {
        for (const auto &artifact : artifacts)
        {
            if (artifact.cloud)
                writePcd(staging / artifact.name, *artifact.cloud);
        }
        for (auto &artifact : artifacts)
        {
            const auto destination = directory / artifact.name;
            const auto status = fs::symlink_status(destination);
            if (fs::is_directory(status) && std::string_view(artifact.name) != "tiled")
                throw std::runtime_error("Map artifact is a directory: " + destination.string());
            if (fs::exists(status))
            {
                fs::rename(destination, staging / (std::string("old-") + artifact.name));
                artifact.backed_up = true;
            }
            if (artifact.cloud)
            {
                fs::rename(staging / artifact.name, destination);
                artifact.replaced = true;
            }
        }
    }
    catch (...)
    {
        bool restored = true;
        for (auto it = artifacts.rbegin(); it != artifacts.rend(); ++it)
        {
            std::error_code error;
            const auto destination = directory / it->name;
            if (it->replaced)
                fs::remove(destination, error);
            if (it->backed_up && !error)
                fs::rename(staging / (std::string("old-") + it->name), destination, error);
            restored = restored && !error;
        }
        if (!restored)
            throw std::runtime_error("Map replacement failed. Previous artifacts remain in " + staging.string());
        std::error_code cleanup;
        fs::remove_all(staging, cleanup);
        throw;
    }
    std::error_code cleanup;
    fs::remove_all(staging, cleanup);
}
