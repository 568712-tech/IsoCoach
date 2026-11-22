#include "engine/assets/model_archive.hpp"

#include <algorithm>

namespace diver {
namespace {

TextureData readTexture(archive::Reader& input, std::size_t& remainingRgba) {
    TextureData texture;
    texture.width = input.value<uint32_t>();
    texture.height = input.value<uint32_t>();
    const auto colorSpace = input.value<uint32_t>();
    const auto sampler = input.value<uint32_t>();
    const auto levels = input.value<uint32_t>();
    const auto wrapU = (sampler >> 4) & 3;
    const auto wrapV = (sampler >> 6) & 3;
    if (colorSpace > 1 || sampler > 255 || wrapU > 2 || wrapV > 2 || !levels || levels > 13 ||
        !texture.width || !texture.height || texture.width > 4096 || texture.height > 4096) {
        throw std::runtime_error("Invalid cooked texture header");
    }
    texture.colorSpace = static_cast<ColorSpace>(colorSpace);
    texture.sampler = {static_cast<TextureFilter>(sampler & 1),
                       static_cast<TextureFilter>((sampler >> 1) & 1),
                       static_cast<TextureFilter>((sampler >> 2) & 1), (sampler & 8) != 0,
                       static_cast<TextureWrap>(wrapU), static_cast<TextureWrap>(wrapV)};
    for (uint32_t level = 0; level < levels; ++level) {
        const auto width = std::max(1u, texture.width >> level);
        const auto height = std::max(1u, texture.height >> level);
        auto rgba = input.vector<uint8_t>(
            static_cast<uint32_t>(std::min<std::size_t>(width * height * 4, remainingRgba)));
        auto bc1 = input.vector<uint8_t>(((width + 3) / 4) * ((height + 3) / 4) * 8);
        remainingRgba -= rgba.size();
        texture.mips.push_back({std::move(rgba), std::move(bc1)});
    }
    return texture;
}

}

ModelResource loadCookedModel(Resources& resources, const std::filesystem::path& path,
                              std::vector<std::string>* nodePaths) {
    try {
        archive::Reader input(path);
        if (input.value<uint32_t>() != archive::magic || input.value<uint32_t>() != archive::version) {
            throw std::runtime_error("Invalid cooked model format or version");
        }
        const auto source = input.vector<char>(65536);
        const std::string sourceName(source.begin(), source.end());
        const auto textureCount = input.value<uint32_t>();
        const auto materialCount = input.value<uint32_t>();
        const auto partCount = input.value<uint32_t>();
        if (textureCount > 1024 || !materialCount || materialCount > 1024 ||
            !partCount || partCount > 65536) {
            throw std::runtime_error("Invalid cooked model counts");
        }

        std::vector<TextureResource> textures;
        std::size_t remainingRgba = archive::textureBudget;
        for (uint32_t i = 0; i < textureCount; ++i) {
            textures.push_back(resources.add(readTexture(input, remainingRgba)));
        }
        const auto texture = [&](uint32_t index) -> std::optional<TextureResource> {
            return index == archive::noTexture ? std::nullopt : std::optional{textures.at(index)};
        };
        std::vector<MaterialResource> materials;
        for (uint32_t i = 0; i < materialCount; ++i) {
            const auto data = input.value<archive::Material>();
            if (data.shading != static_cast<uint32_t>(Shading::MetallicRoughness) &&
                data.shading != static_cast<uint32_t>(Shading::Unlit)) {
                throw std::runtime_error("Invalid cooked shading mode");
            }
            const auto& t = data.textures;
            materials.push_back(resources.add(MaterialData{
                static_cast<Shading>(data.shading), data.color, texture(t[0]), texture(t[1]),
                texture(t[2]), texture(t[3]), texture(t[4]), data.metallic, data.roughness,
                data.normalScale, data.occlusionStrength, data.emissive}));
        }
        ModelData model;
        std::vector<std::string> paths;
        if (nodePaths) paths.reserve(partCount);
        for (uint32_t i = 0; i < partCount; ++i) {
            const auto name = input.vector<char>(65536);
            try {
                const auto material = materials.at(input.value<uint32_t>());
                auto vertices = input.vector<Vertex>(10'000'000);
                auto indices = input.vector<uint32_t>(30'000'000);
                model.parts.push_back({resources.add(MeshData{std::move(vertices), std::move(indices)}),
                                       material});
                if (nodePaths) paths.emplace_back(name.begin(), name.end());
            } catch (const std::exception& error) {
                throw std::runtime_error(sourceName + " / " + std::string(name.begin(), name.end()) +
                                         ": " + error.what());
            }
        }
        if (input.remaining != 0) {
            throw std::runtime_error("Unexpected data at end of cooked model");
        }
        const auto result = resources.add(std::move(model));
        if (nodePaths) *nodePaths = std::move(paths);
        return result;
    } catch (const std::exception& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

}
