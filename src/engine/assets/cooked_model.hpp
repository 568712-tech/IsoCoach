#pragma once

#include "engine/assets/resources.hpp"

#include <filesystem>
#include <string>

namespace diver {

// Optional node paths follow the order of the returned model's parts.
ModelResource loadCookedModel(Resources& resources, const std::filesystem::path& path,
                              std::vector<std::string>* nodePaths = nullptr);

}
