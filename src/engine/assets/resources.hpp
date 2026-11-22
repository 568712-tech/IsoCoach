#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <vector>

namespace diver {

class Engine;
class Resources;

template<class Resource>
class ResourceHandle {
    friend class Engine;
    friend class Resources;

    ResourceHandle(uint64_t owner, std::size_t index) : owner_(owner), index_(index) {}
    uint64_t owner_;
    std::size_t index_;

public:
    bool operator==(const ResourceHandle&) const = default;
};

struct Vertex {
    float position[3]{};
    float color[3]{1, 1, 1};
    float normal[3]{};
    float uv[2]{};
    float tangent[4]{};
};

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};
using MeshResource = ResourceHandle<MeshData>;

enum class ColorSpace { Linear, Srgb };
enum class TextureFilter { Nearest, Linear };
enum class TextureWrap { Repeat, Clamp, Mirror };

struct SamplerData {
    TextureFilter mag = TextureFilter::Linear;
    TextureFilter min = TextureFilter::Linear;
    TextureFilter mip = TextureFilter::Linear;
    bool useMips = true;
    TextureWrap u = TextureWrap::Repeat;
    TextureWrap v = TextureWrap::Repeat;
    bool operator==(const SamplerData&) const = default;
};

struct TextureMip {
    std::vector<uint8_t> rgba8;
    std::vector<uint8_t> bc1;
};

struct TextureData {
    uint32_t width{};
    uint32_t height{};
    ColorSpace colorSpace = ColorSpace::Linear;
    std::vector<uint8_t> rgba8;
    std::vector<TextureMip> mips; // When present, includes level zero in both formats.
    SamplerData sampler{};
};
using TextureResource = ResourceHandle<TextureData>;

enum class Shading { Directional, Unlit, MetallicRoughness };

struct MaterialData {
    Shading shading = Shading::Directional;
    std::array<float, 3> baseColor{1, 1, 1};
    std::optional<TextureResource> baseColorTexture{};
    std::optional<TextureResource> normalTexture{};
    std::optional<TextureResource> metallicRoughnessTexture{};
    std::optional<TextureResource> occlusionTexture{};
    std::optional<TextureResource> emissiveTexture{};
    float metallic = 0;
    float roughness = 1;
    float normalScale = 1;
    float occlusionStrength = 1;
    std::array<float, 3> emissive{};
    float emissiveStrength = 1; // Scales emissive radiance, including the base color of unlit materials.
};
using MaterialResource = ResourceHandle<MaterialData>;

struct ModelPart {
    MeshResource mesh;
    MaterialResource material;
};

struct ModelData {
    std::vector<ModelPart> parts;
};
using ModelResource = ResourceHandle<ModelData>;

// Resources are immutable and remain valid until their owning store is destroyed.
class Resources {
public:
    Resources();
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;

    MeshResource add(MeshData mesh);
    TextureResource add(TextureData texture);
    MaterialResource add(MaterialData material);
    ModelResource add(ModelData model);

    const MeshData& get(MeshResource mesh) const;
    const TextureData& get(TextureResource texture) const;
    const MaterialData& get(MaterialResource material) const;
    const ModelData& get(ModelResource model) const;

private:
    template<class T>
    const T& lookup(ResourceHandle<T> handle, const std::deque<T>& entries) const;

    const uint64_t id_;
    std::deque<MeshData> meshes_;
    std::deque<TextureData> textures_;
    std::deque<MaterialData> materials_;
    std::deque<ModelData> models_;
};

void validateMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices);

}
