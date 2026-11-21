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
    constexpr std::size_t channels = 4;
    const std::size_t width = texture.width;
    const std::size_t height = texture.height;
    if (width == 0 || height == 0 || width > std::numeric_limits<std::size_t>::max() / channels / height ||
        texture.rgba8.size() != width * height * channels) {
        throw std::invalid_argument("Texture dimensions and RGBA8 byte count disagree");
    }
    textures_.push_back(std::move(texture));
    return {id_, textures_.size() - 1};
}

MaterialResource Resources::add(MaterialData material) {
    if (std::ranges::any_of(material.baseColor, [](float value) {
            return !std::isfinite(value) || value < 0.0f || value > 1.0f;
        })) {
        throw std::invalid_argument("Material base color must contain linear RGB factors in [0, 1]");
    }
    if (material.baseColorTexture && get(*material.baseColorTexture).colorSpace != ColorSpace::Srgb) {
        throw std::invalid_argument("A base-color texture must use sRGB encoding");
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
