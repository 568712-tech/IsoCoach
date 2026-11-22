#include "engine/assets/resources.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace diver {
namespace {

std::atomic<uint64_t> nextStoreId{1};

}

Resources::Resources() : id_(nextStoreId.fetch_add(1, std::memory_order_relaxed)) {}

void validateMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
    const auto elementCount = indices.empty() ? vertices.size() : indices.size();
    constexpr auto maxCount = std::numeric_limits<uint32_t>::max();
    if (vertices.empty() || vertices.size() > maxCount || elementCount > maxCount ||
        elementCount % 3 != 0) {
        throw std::invalid_argument("A mesh must contain one or more complete triangles");
    }
    if (std::ranges::any_of(indices, [vertices](uint32_t index) { return index >= vertices.size(); })) {
        throw std::invalid_argument("Mesh index exceeds the vertex count");
    }
}

MeshResource Resources::add(MeshData mesh) {
    validateMesh(mesh.vertices, mesh.indices);
    meshes_.push_back(std::move(mesh));
    return {id_, meshes_.size() - 1};
}

TextureResource Resources::add(TextureData texture) {
    std::size_t width = texture.width;
    std::size_t height = texture.height;
    if (!width || !height || width > 4096 || height > 4096) {
        throw std::invalid_argument("Texture dimensions must be in [1, 4096]");
    }
    if (texture.mips.empty()) {
        if (texture.rgba8.size() != width * height * 4) {
            throw std::invalid_argument("Texture dimensions and RGBA8 byte count disagree");
        }
    } else {
        const bool compressed = !texture.mips.front().bc1.empty();
        for (std::size_t i = 0; i < texture.mips.size(); ++i) {
            const auto& level = texture.mips[i];
            const auto blockBytes = ((width + 3) / 4) * ((height + 3) / 4) * 8;
            if (level.rgba8.size() != width * height * 4 ||
                level.bc1.size() != (compressed ? blockBytes : 0) ||
                (width == 1 && height == 1 && i + 1 != texture.mips.size())) {
                throw std::invalid_argument("Invalid texture mip chain");
            }
            width = std::max<std::size_t>(1, width / 2);
            height = std::max<std::size_t>(1, height / 2);
        }
    }
    textures_.push_back(std::move(texture));
    return {id_, textures_.size() - 1};
}

MaterialResource Resources::add(MaterialData material) {
    const auto unit = [](float value) { return value >= 0 && value <= 1; };
    if (!std::ranges::all_of(material.baseColor, unit) ||
        !std::ranges::all_of(material.emissive, unit) || !unit(material.metallic) ||
        !unit(material.roughness) || !unit(material.occlusionStrength) ||
        !std::isfinite(material.normalScale) || !std::isfinite(material.emissiveStrength) ||
        material.emissiveStrength < 0.0f) {
        throw std::invalid_argument("Invalid material factors");
    }
    for (const auto& texture : {material.baseColorTexture, material.emissiveTexture}) {
        if (texture && get(*texture).colorSpace != ColorSpace::Srgb) {
            throw std::invalid_argument("Base-color and emissive textures must use sRGB encoding");
        }
    }
    for (const auto& texture : {material.normalTexture, material.metallicRoughnessTexture,
                                material.occlusionTexture}) {
        if (texture && get(*texture).colorSpace != ColorSpace::Linear) {
            throw std::invalid_argument("Normal, metallic-roughness and occlusion textures must use linear encoding");
        }
    }
    materials_.push_back(std::move(material));
    return {id_, materials_.size() - 1};
}

ModelResource Resources::add(ModelData model) {
    if (model.parts.empty()) {
        throw std::invalid_argument("A model must have at least one mesh and material pair");
    }
    for (const auto& part : model.parts) {
        get(part.mesh);
        get(part.material);
    }
    models_.push_back(std::move(model));
    return {id_, models_.size() - 1};
}

template<class T>
const T& Resources::lookup(ResourceHandle<T> handle, const std::deque<T>& entries) const {
    if (handle.owner_ != id_ || handle.index_ >= entries.size()) {
        throw std::invalid_argument("Resource handle does not belong to this store");
    }
    return entries[handle.index_];
}

const MeshData& Resources::get(MeshResource mesh) const { return lookup(mesh, meshes_); }
const TextureData& Resources::get(TextureResource texture) const { return lookup(texture, textures_); }
const MaterialData& Resources::get(MaterialResource material) const { return lookup(material, materials_); }
const ModelData& Resources::get(ModelResource model) const { return lookup(model, models_); }

}
