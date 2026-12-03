#pragma once

#include <filesystem>
#include "pgos/commons.h"

void writePcd(const std::filesystem::path &path, const CloudType &cloud);
void writeHesaiMaps(const std::filesystem::path &directory, const CloudType &global,
                    const CloudType &ground);
