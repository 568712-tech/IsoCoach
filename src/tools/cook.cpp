#include "engine/assets/model_archive.hpp"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_DXT_IMPLEMENTATION
#include <stb_dxt.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string_view>
#include <tuple>

namespace {

using namespace diver;
using Vec3 = std::array<float, 3>;

Vec3 add(Vec3 a, Vec3 b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec3 scale(Vec3 a, float s) { return {a[0]*s, a[1]*s, a[2]*s}; }
Vec3 sub(Vec3 a, Vec3 b) { return add(a, scale(b, -1)); }
float dot(Vec3 a, Vec3 b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
Vec3 unit(Vec3 a, Vec3 fallback) {
    const float length = std::sqrt(dot(a, a));
    return length > 1e-12f && std::isfinite(length) ? scale(a, 1/length) : fallback;
}

template<class T>
Vec3 xyz(const T& value) { return {value[0], value[1], value[2]}; }

std::vector<uint8_t> readFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || file.tellg() > 512ll * 1024 * 1024) {
        throw std::runtime_error("Cannot read input file: " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
        throw std::runtime_error("Cannot read input bytes: " + path.string());
    }
    return bytes;
}

std::filesystem::path utf8Path(std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

std::filesystem::path resolveUri(const std::filesystem::path& source, const char* encodedUri) {
    std::string uri(encodedUri);
    uri.resize(cgltf_decode_uri(uri.data()));
    const auto path = utf8Path(uri);
    if (path.empty() || path.is_absolute() || path.has_root_name() || path.has_root_directory() ||
        uri.find(':') != uri.npos || uri.find('\0') != uri.npos) {
        throw std::runtime_error("URI must be a local relative path: " + uri);
    }
    return source.parent_path() / path;
}

const char* resultName(cgltf_result result) {
    switch (result) {
    case cgltf_result_file_not_found: return "file not found";
    case cgltf_result_unknown_format: return "unknown format";
    case cgltf_result_invalid_json: return "invalid JSON";
    case cgltf_result_invalid_gltf: return "invalid glTF structure or buffer range";
    case cgltf_result_legacy_gltf: return "glTF 2.0 is required";
    case cgltf_result_data_too_short: return "truncated input";
    case cgltf_result_io_error: return "I/O error";
    case cgltf_result_out_of_memory: return "out of memory";
    default: return "invalid input";
    }
}

void check(cgltf_result result, const char* operation) {
    if (result != cgltf_result_success) {
        throw std::runtime_error(std::string(operation) + ": " + resultName(result));
    }
}

float linear(uint8_t byte, bool srgb) {
    const float x = byte / 255.0f;
    if (!srgb) return x;
    return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f);
}

uint8_t encoded(float x, bool srgb) {
    if (srgb) x = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1/2.4f) - 0.055f;
    return static_cast<uint8_t>(std::lround(std::clamp(x, 0.0f, 1.0f) * 255));
}

std::vector<uint8_t> downsample(const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height,
                                bool srgb, bool normal) {
    const auto w = std::max(1u, width/2), h = std::max(1u, height/2);
    std::vector<uint8_t> result(w*h*4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            std::array<float, 4> sum{};
            unsigned count = 0;
            for (uint32_t j = y*height/h; j < (y+1)*height/h; ++j) {
                for (uint32_t i = x*width/w; i < (x+1)*width/w; ++i) {
                    for (unsigned c = 0; c < 4; ++c) {
                        sum[c] += linear(rgba[4*(j*width+i)+c], srgb && c < 3);
                    }
                    ++count;
                }
            }
            for (auto& value : sum) value /= static_cast<float>(count);
            if (normal) {
                const auto n = unit(sub(scale(xyz(sum), 2), {1,1,1}), {0,0,1});
                for (unsigned c = 0; c < 3; ++c) sum[c] = n[c] * 0.5f + 0.5f;
            }
            for (unsigned c = 0; c < 4; ++c) {
                result[4*(y*w+x)+c] = encoded(sum[c], srgb && c < 3);
            }
        }
    }
    return result;
}

std::vector<uint8_t> compress(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
    std::vector<uint8_t> blocks(((w+3)/4) * ((h+3)/4) * 8);
    std::size_t offset = 0;
    for (uint32_t y = 0; y < h; y += 4) {
        for (uint32_t x = 0; x < w; x += 4) {
            uint8_t block[64];
            for (uint32_t j = 0; j < 4; ++j) {
                for (uint32_t i = 0; i < 4; ++i) {
                    const auto pixel = 4 * (std::min(y+j,h-1)*w + std::min(x+i,w-1));
                    std::copy_n(rgba.data()+pixel, 4, block+4*(j*4+i));
                    block[4*(j*4+i)+3] = 255;
                }
            }
            stb_compress_dxt_block(blocks.data()+offset, block, 0, STB_DXT_HIGHQUAL);
            offset += 8;
        }
    }
    return blocks;
}

TextureWrap wrap(cgltf_wrap_mode mode) {
    switch (mode) {
    case cgltf_wrap_mode_clamp_to_edge: return TextureWrap::Clamp;
    case cgltf_wrap_mode_mirrored_repeat: return TextureWrap::Mirror;
    case cgltf_wrap_mode_repeat: return TextureWrap::Repeat;
    default: throw std::runtime_error("Unsupported texture wrap mode");
    }
}

SamplerData sampler(const cgltf_sampler* source) {
    if (!source) return {};
    SamplerData data;
    data.u = wrap(source->wrap_s);
    data.v = wrap(source->wrap_t);
    switch (source->mag_filter) {
    case cgltf_filter_type_nearest: data.mag = TextureFilter::Nearest; break;
    case cgltf_filter_type_linear:
    case cgltf_filter_type_undefined: break;
    default: throw std::runtime_error("Unsupported texture magnification filter");
    }
    switch (source->min_filter) {
    case cgltf_filter_type_nearest: data.min = TextureFilter::Nearest; [[fallthrough]];
    case cgltf_filter_type_linear: data.useMips = false; break;
    case cgltf_filter_type_nearest_mipmap_nearest:
    case cgltf_filter_type_nearest_mipmap_linear: data.min = TextureFilter::Nearest; break;
    case cgltf_filter_type_linear_mipmap_nearest:
    case cgltf_filter_type_linear_mipmap_linear:
    case cgltf_filter_type_undefined: break;
    default: throw std::runtime_error("Unsupported texture minification filter");
    }
    if (source->min_filter == cgltf_filter_type_nearest_mipmap_nearest ||
        source->min_filter == cgltf_filter_type_linear_mipmap_nearest) {
        data.mip = TextureFilter::Nearest;
    }
    return data;
}

struct Settings {
    uint32_t maxDimension = 4096;
    bool generateMips = true;
    bool compression = true;
};

enum class Map { Color, Data, Normal };

struct Part {
    std::string node;
    uint32_t material;
    MeshData mesh;
};

struct Cook {
    std::filesystem::path source;
    Settings settings;
    uint64_t hash = 14695981039346656037ull;
    std::size_t rgbaBytes{}, gpuBytes{};
    std::size_t budget = archive::textureBudget;
    std::vector<TextureData> textures;
    std::vector<std::tuple<const cgltf_image*, SamplerData, Map>> textureKeys;
    std::vector<archive::Material> materials;
    std::vector<const cgltf_material*> materialKeys;
    std::vector<Part> parts;
    std::vector<std::filesystem::path> externalInputs;

    void hashBytes(std::span<const uint8_t> bytes) {
        for (const auto byte : bytes) {
            hash ^= byte;
            hash *= 1099511628211ull;
        }
    }

    TextureData decode(const cgltf_texture& texture, Map map) {
        if (!texture.image || texture.has_basisu || texture.has_webp) {
            throw std::runtime_error("Texture requires a core PNG or JPEG image");
        }
        const auto& image = *texture.image;
        std::vector<uint8_t> owned;
        std::span<const uint8_t> bytes;
        const char* imageName = image.uri ? image.uri : (image.name ? image.name : "embedded image");
        if (image.buffer_view) {
            bytes = {cgltf_buffer_view_data(image.buffer_view), image.buffer_view->size};
        } else if (image.uri && std::strncmp(image.uri, "data:", 5) == 0) {
            const std::string_view uri(image.uri);
            const auto comma = uri.find(',');
            if (comma == uri.npos || !uri.substr(0, comma).ends_with(";base64")) {
                throw std::runtime_error("Unsupported image data URI");
            }
            const auto data = uri.substr(comma+1);
            if (data.empty() || data.size() % 4) throw std::runtime_error("Invalid image base64 length");
            const auto size = data.size()/4*3 - data.ends_with('=') - data.ends_with("==");
            void* raw = nullptr;
            const cgltf_options options{};
            check(cgltf_load_buffer_base64(&options, size, data.data(), &raw), "Decode image URI");
            const std::unique_ptr<void, decltype(&std::free)> decoded(raw, std::free);
            const auto* first = static_cast<const uint8_t*>(raw);
            owned.assign(first, first + size);
            bytes = owned;
        } else if (image.uri) {
            const auto path = resolveUri(source, image.uri);
            owned = readFile(path);
            externalInputs.push_back(path);
            bytes = owned;
        } else {
            throw std::runtime_error("Missing texture image data");
        }
        int w{}, h{}, channels{};
        if (bytes.empty() || bytes.size() > INT_MAX ||
            !stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels)) {
            throw std::runtime_error(std::string("Invalid PNG/JPEG image: ") + imageName);
        }
        if (w <= 0 || h <= 0 || w > static_cast<int>(settings.maxDimension) ||
            h > static_cast<int>(settings.maxDimension)) {
            throw std::runtime_error(std::string("Image exceeds configured dimension limit: ") + imageName);
        }

        hashBytes(bytes);
        const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels, 4),
            stbi_image_free);
        if (!pixels) throw std::runtime_error(std::string("Cannot decode image: ") + imageName);

        TextureData result;
        result.width = static_cast<uint32_t>(w);
        result.height = static_cast<uint32_t>(h);
        result.colorSpace = map == Map::Color ? ColorSpace::Srgb : ColorSpace::Linear;
        result.sampler = sampler(texture.sampler);
        const bool mips = settings.generateMips && result.sampler.useMips;
        result.sampler.useMips = mips;
        auto width = result.width, height = result.height;
        std::vector<uint8_t> rgba(pixels.get(), pixels.get() + width*height*4);
        for (;;) {
            TextureMip level;
            if (settings.compression && map != Map::Normal) level.bc1 = compress(rgba, width, height);
            rgbaBytes += rgba.size();
            gpuBytes += level.bc1.empty() ? rgba.size() : level.bc1.size();
            if (rgbaBytes > budget) {
                throw std::runtime_error("Texture budget exceeded including RGBA8 fallback mip levels");
            }
            const bool done = !mips || (width == 1 && height == 1);
            if (!done) {
                level.rgba8 = downsample(rgba, width, height, map == Map::Color, map == Map::Normal);
            }
            level.rgba8.swap(rgba);
            result.mips.push_back(std::move(level));
            if (done) break;
            width = std::max(1u, width / 2);
            height = std::max(1u, height / 2);
        }
        return result;
    }

    uint32_t texture(const cgltf_texture_view& view, Map map) {
        if (!view.texture) return archive::noTexture;
        if (!view.texture->image || view.texture->has_basisu || view.texture->has_webp) {
            throw std::runtime_error("Texture requires a core PNG or JPEG image");
        }
        const auto key = std::tuple{static_cast<const cgltf_image*>(view.texture->image),
                                    sampler(view.texture->sampler), map};
        if (view.texcoord != 0 || view.has_transform) {
            throw std::runtime_error("Texture requires TEXCOORD_0 without KHR_texture_transform");
        }
        const auto found = std::ranges::find(textureKeys, key);
        if (found != textureKeys.end()) return static_cast<uint32_t>(found - textureKeys.begin());
        if (textureKeys.size() == 1024) throw std::runtime_error("Too many textures");
        auto decoded = decode(*view.texture, map);
        const auto index = static_cast<uint32_t>(textures.size());
        textures.push_back(std::move(decoded));
        textureKeys.push_back(key);
        return index;
    }

    uint32_t material(const cgltf_material* sourceMaterial) {
        const auto found = std::ranges::find(materialKeys, sourceMaterial);
        if (found != materialKeys.end()) return static_cast<uint32_t>(found - materialKeys.begin());
        if (materials.size() == 1024) throw std::runtime_error("Too many materials");
        archive::Material record;
        record.shading = static_cast<uint32_t>(Shading::MetallicRoughness);
        record.color = {1,1,1};
        record.metallic = record.roughness = record.normalScale = record.occlusionStrength = 1;
        record.textures.fill(archive::noTexture);
        if (const auto* m = sourceMaterial) {
            if (m->alpha_mode != cgltf_alpha_mode_opaque || m->double_sided || m->has_pbr_specular_glossiness) {
                throw std::runtime_error("Only opaque, single-sided metallic-roughness materials are supported");
            }
            const auto& pbr = m->pbr_metallic_roughness;
            record.shading = static_cast<uint32_t>(m->unlit ? Shading::Unlit : Shading::MetallicRoughness);
            record.color = xyz(pbr.base_color_factor);
            record.metallic = pbr.metallic_factor;
            record.roughness = pbr.roughness_factor;
            record.normalScale = m->normal_texture.texture ? m->normal_texture.scale : 1;
            record.occlusionStrength = m->occlusion_texture.texture ? m->occlusion_texture.scale : 1;
            record.emissive = xyz(m->emissive_factor);
            record.textures = {texture(pbr.base_color_texture, Map::Color),
                               texture(m->normal_texture, Map::Normal),
                               texture(pbr.metallic_roughness_texture, Map::Data),
                               texture(m->occlusion_texture, Map::Data),
                               texture(m->emissive_texture, Map::Color)};
        }
        const auto index = static_cast<uint32_t>(materials.size());
        materials.push_back(record);
        materialKeys.push_back(sourceMaterial);
        return index;
    }
};

const cgltf_accessor* attribute(const cgltf_primitive& primitive, cgltf_attribute_type type) {
    return cgltf_find_accessor(&primitive, type, 0);
}

std::vector<float> unpack(const cgltf_accessor* accessor, std::size_t count, cgltf_type type) {
    if (!accessor) return {};
    if (accessor->count != count || accessor->type != type) {
        throw std::runtime_error("Vertex attribute has an unexpected shape or count");
    }
    std::vector<float> values(count * cgltf_num_components(type));
    if (cgltf_accessor_unpack_floats(accessor, values.data(), values.size()) != values.size() ||
        !std::ranges::all_of(values, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Cannot decode vertex attribute");
    }
    return values;
}

void generateNormals(MeshData& mesh) {
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        auto& a = mesh.vertices[mesh.indices[i]];
        auto& b = mesh.vertices[mesh.indices[i+1]];
        auto& c = mesh.vertices[mesh.indices[i+2]];
        const auto n = cross(sub(xyz(b.position), xyz(a.position)), sub(xyz(c.position), xyz(a.position)));
        for (auto* vertex : {&a, &b, &c}) {
            for (unsigned axis = 0; axis < 3; ++axis) vertex->normal[axis] += n[axis];
        }
    }
}

void generateTangents(MeshData& mesh) {
    // Split vertices shared by triangles of opposite UV handedness.
    std::vector<std::array<uint32_t, 2>> bySign(mesh.vertices.size(), {UINT32_MAX, UINT32_MAX});
    std::vector<Vec3> accumulated(mesh.vertices.size());
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const auto a = mesh.vertices[mesh.indices[i]];
        const auto b = mesh.vertices[mesh.indices[i+1]];
        const auto c = mesh.vertices[mesh.indices[i+2]];
        const float bu = b.uv[0]-a.uv[0], bv = b.uv[1]-a.uv[1];
        const float cu = c.uv[0]-a.uv[0], cv = c.uv[1]-a.uv[1];
        const float det = bu*cv-cu*bv;
        if (std::abs(det) < 1e-12f) continue;
        const auto e1 = sub(xyz(b.position), xyz(a.position)), e2 = sub(xyz(c.position), xyz(a.position));
        const auto tangent = scale(sub(scale(e1, cv), scale(e2, bv)), 1 / det);
        const auto bitangent = scale(sub(scale(e2, bu), scale(e1, cu)), 1 / det);
        for (std::size_t j = i; j < i+3; ++j) {
            const auto original = mesh.indices[j];
            auto& pair = bySign[original];
            const auto normal = xyz(mesh.vertices[original].normal);
            const unsigned sign = dot(cross(normal,tangent),bitangent) < 0 ? 1 : 0;
            if (pair[sign] == UINT32_MAX) {
                if (pair[1-sign] == UINT32_MAX) {
                    pair[sign] = original;
                } else {
                    pair[sign] = static_cast<uint32_t>(mesh.vertices.size());
                    const auto copy = mesh.vertices[original];
                    mesh.vertices.push_back(copy);
                    accumulated.emplace_back();
                }
            }
            mesh.indices[j] = pair[sign];
            mesh.vertices[pair[sign]].tangent[3] = sign ? -1.0f : 1.0f;
            accumulated[pair[sign]] = add(accumulated[pair[sign]], tangent);
        }
    }
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        auto& v = mesh.vertices[i];
        const auto n = xyz(v.normal);
        const auto t = unit(sub(accumulated[i], scale(n, dot(n, accumulated[i]))), {0,0,0});
        std::copy(t.begin(), t.end(), v.tangent);
    }
}

MeshData geometry(const cgltf_primitive& primitive, const float* world, bool mapped, bool normalMapped) {
    if (primitive.type != cgltf_primitive_type_triangles || primitive.has_draco_mesh_compression ||
        primitive.targets_count) {
        throw std::runtime_error("Only static triangle primitives are supported");
    }
    const auto positions = attribute(primitive, cgltf_attribute_type_position);
    if (!positions || !positions->count || positions->count > 5'000'000) {
        throw std::runtime_error("Missing POSITION or unsupported vertex count");
    }
    const auto count = positions->count;
    const auto p = unpack(positions, count, cgltf_type_vec3);
    const auto n = unpack(attribute(primitive, cgltf_attribute_type_normal), count, cgltf_type_vec3);
    const auto t = unpack(attribute(primitive, cgltf_attribute_type_tangent), count, cgltf_type_vec4);
    const auto uv = unpack(attribute(primitive, cgltf_attribute_type_texcoord), count, cgltf_type_vec2);
    const auto colors = attribute(primitive, cgltf_attribute_type_color);
    const bool colorAlpha = colors && colors->type == cgltf_type_vec4;
    const auto c = unpack(colors, count, colorAlpha ? cgltf_type_vec4 : cgltf_type_vec3);
    if (mapped && uv.empty()) throw std::runtime_error("Textured primitive is missing TEXCOORD_0");

    const Vec3 x = xyz(world), y = xyz(world+4), z = xyz(world+8);
    const auto nx = cross(y, z), ny = cross(z, x), nz = cross(x, y);
    const float determinant = dot(x, nx);
    if (!std::isfinite(determinant) || std::abs(determinant) < 1e-15f) {
        throw std::runtime_error("Node transform is singular or non-finite");
    }
    const float sign = determinant < 0 ? -1.0f : 1.0f;
    const auto transform = [](const float* v, Vec3 a, Vec3 b, Vec3 c) {
        return add(add(scale(a,v[0]), scale(b,v[1])), scale(c,v[2]));
    };
    MeshData result;
    result.vertices.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto& v = result.vertices[i];
        const auto position = add(transform(p.data()+3*i, x, y, z), xyz(world+12));
        if (!std::ranges::all_of(position, [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("Non-finite transformed POSITION");
        }
        std::copy(position.begin(), position.end(), v.position);
        if (!n.empty()) {
            const auto normal = unit(scale(transform(n.data()+3*i, nx, ny, nz), sign), {0,1,0});
            std::copy(normal.begin(), normal.end(), v.normal);
        }
        if (!t.empty()) {
            const auto tangent = transform(t.data()+4*i, x, y, z);
            std::copy(tangent.begin(), tangent.end(), v.tangent);
            v.tangent[3] = t[4*i+3] < 0 ? -sign : sign;
        }
        if (!uv.empty()) std::copy_n(uv.data()+2*i, 2, v.uv);
        if (!c.empty()) std::copy_n(c.data()+(colorAlpha ? 4 : 3)*i, 3, v.color);
    }
    const auto indexCount = primitive.indices ? primitive.indices->count : count;
    if (!indexCount || indexCount % 3 || indexCount > 30'000'000) {
        throw std::runtime_error("Triangle primitive has an invalid index count");
    }
    result.indices.resize(indexCount);
    if (primitive.indices) {
        if (cgltf_accessor_unpack_indices(primitive.indices, result.indices.data(),
                                         sizeof(uint32_t), indexCount) != indexCount) {
            throw std::runtime_error("Cannot decode indices (sparse indices are unsupported)");
        }
    } else {
        for (uint32_t i = 0; i < indexCount; ++i) result.indices[i] = i;
    }
    validateMesh(result.vertices, result.indices);
    if (sign < 0) {
        for (std::size_t i = 0; i < indexCount; i += 3) std::swap(result.indices[i+1], result.indices[i+2]);
    }
    if (n.empty()) generateNormals(result);
    for (auto& vertex : result.vertices) {
        const auto normal = unit(xyz(vertex.normal), {0,1,0});
        const auto tangent = xyz(vertex.tangent);
        const auto orthogonal = unit(sub(tangent, scale(normal, dot(normal, tangent))), {0,0,0});
        std::copy(normal.begin(), normal.end(), vertex.normal);
        std::copy(orthogonal.begin(), orthogonal.end(), vertex.tangent);
    }
    if (normalMapped && t.empty()) generateTangents(result);
    if (result.vertices.size() > 10'000'000) throw std::runtime_error("Too many split vertices");
    return result;
}

void visit(Cook& cook, const cgltf_node& node, const std::string& parent, unsigned depth) {
    if (depth > 128) throw std::runtime_error("Node hierarchy exceeds depth limit");
    const auto name = parent + "/" + (node.name ? node.name : "(unnamed node)");
    if (node.skin || node.has_mesh_gpu_instancing) throw std::runtime_error(name + ": unsupported node feature");
    if (node.mesh) {
        float world[16];
        cgltf_node_transform_world(&node, world);
        for (std::size_t i = 0; i < node.mesh->primitives_count; ++i) {
            try {
                if (cook.parts.size() == 65536) throw std::runtime_error("Too many model parts");
                const auto& primitive = node.mesh->primitives[i];
                const auto material = cook.material(primitive.material);
                const auto& maps = cook.materials[material].textures;
                const bool mapped = std::ranges::any_of(maps, [](auto index) { return index != archive::noTexture; });
                cook.parts.push_back({name, material,
                    geometry(primitive, world, mapped, maps[1] != archive::noTexture)});
            } catch (const std::exception& error) {
                throw std::runtime_error(name + " primitive " + std::to_string(i) + ": " + error.what());
            }
        }
    }
    for (std::size_t i = 0; i < node.children_count; ++i) visit(cook, *node.children[i], name, depth+1);
}

void import(Cook& cook) {
    const auto source = readFile(cook.source);
    cook.hashBytes(source);
    const cgltf_options options{};
    cgltf_data* parsed{};
    check(cgltf_parse(&options, source.data(), source.size(), &parsed), "Parse glTF");
    const std::unique_ptr<cgltf_data, decltype(&cgltf_free)> data(parsed, cgltf_free);
    for (std::size_t i = 0; i < data->extensions_required_count; ++i) {
        const std::string_view extension = data->extensions_required[i];
        if (extension != "KHR_materials_unlit") {
            throw std::runtime_error("Unsupported required extension: " + std::string(extension));
        }
    }
    if (data->animations_count || data->skins_count) throw std::runtime_error("Only static glTF scenes are supported");
    for (std::size_t i = 0; i < data->buffers_count; ++i) {
        const auto& buffer = data->buffers[i];
        if (buffer.size > 512ull * 1024 * 1024) throw std::runtime_error("glTF buffer exceeds size limit");
        if (buffer.uri && !std::string_view(buffer.uri).starts_with("data:")) {
            // Read relative buffers through std::filesystem so Windows Unicode paths work.
            const auto path = resolveUri(cook.source, buffer.uri);
            const auto bytes = readFile(path);
            if (bytes.size() < buffer.size) throw std::runtime_error("Truncated external buffer: " + path.string());
            auto* memory = std::malloc(bytes.size());
            if (!memory) throw std::bad_alloc();
            std::memcpy(memory, bytes.data(), bytes.size());
            data->buffers[i].data = memory;
            data->buffers[i].data_free_method = cgltf_data_free_method_memory_free;
            cook.hashBytes(bytes);
            cook.externalInputs.push_back(path);
        }
    }
    check(cgltf_load_buffers(&options, data.get(), nullptr), "Load glTF buffers");
    check(cgltf_validate(data.get()), "Validate glTF");
    for (std::size_t i = 0; i < data->buffer_views_count; ++i) {
        if (data->buffer_views[i].has_meshopt_compression) {
            throw std::runtime_error("Unsupported compressed buffer view");
        }
    }
    if (!data->scenes_count) throw std::runtime_error("glTF does not contain a scene");
    const auto& scene = data->scene ? *data->scene : data->scenes[0];
    for (std::size_t i = 0; i < scene.nodes_count; ++i) visit(cook, *scene.nodes[i], "", 0);
    if (cook.parts.empty()) throw std::runtime_error("The selected glTF scene contains no meshes");
}

void write(const Cook& cook, const std::filesystem::path& output) {
    archive::Writer file(output);
    file.value(archive::magic);
    file.value(archive::version);
    file.sequence(cook.source.filename().string());
    file.value(static_cast<uint32_t>(cook.textures.size()));
    file.value(static_cast<uint32_t>(cook.materials.size()));
    file.value(static_cast<uint32_t>(cook.parts.size()));
    for (const auto& texture : cook.textures) {
        file.value(texture.width);
        file.value(texture.height);
        file.value(static_cast<uint32_t>(texture.colorSpace));
        const auto& s = texture.sampler;
        file.value(static_cast<uint32_t>(s.mag) | (static_cast<uint32_t>(s.min) << 1) |
                   (static_cast<uint32_t>(s.mip) << 2) | (s.useMips ? 8u : 0u) |
                   (static_cast<uint32_t>(s.u) << 4) | (static_cast<uint32_t>(s.v) << 6));
        file.value(static_cast<uint32_t>(texture.mips.size()));
        for (const auto& mip : texture.mips) {
            file.sequence(mip.rgba8);
            file.sequence(mip.bc1);
        }
    }
    for (const auto& material : cook.materials) file.value(material);
    for (const auto& part : cook.parts) {
        file.sequence(part.node);
        file.value(part.material);
        file.sequence(part.mesh.vertices);
        file.sequence(part.mesh.indices);
    }
    file.stream.close();
}

void manifest(const Cook& cook, const std::filesystem::path& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "format=" << archive::version << "\nsource=" << cook.source.filename().string()
        << "\ninput_fnv1a64=" << std::hex << cook.hash << std::dec
        << "\nmax_dimension=" << cook.settings.maxDimension << "\nmips=" << cook.settings.generateMips
        << "\ncompression=" << (cook.settings.compression ? "bc1_high_quality" : "rgba8")
        << "\nalpha=opaque\ntexture_budget=" << cook.budget
        << "\npreferred_texture_bytes=" << cook.gpuBytes << "\nfallback_texture_bytes=" << cook.rgbaBytes
        << "\ntextures=" << cook.textures.size() << "\nmaterials=" << cook.materials.size()
        << "\nparts=" << cook.parts.size() << '\n';
    for (std::size_t i = 0; i < cook.textures.size(); ++i) {
        const auto& t = cook.textures[i];
        out << "texture " << i << ' ' << t.width << 'x' << t.height << ' ' << t.mips.size()
            << " levels " << (t.mips.front().bc1.empty() ? "RGBA8 " : "BC1 ")
            << (t.colorSpace == ColorSpace::Srgb ? "sRGB" : "linear") << '\n';
    }
    for (const auto& part : cook.parts) out << "node " << part.node << " material " << part.material << '\n';
    out.close();
}

uint32_t number(std::string_view text, uint32_t max) {
    if (text.empty() || text.find_first_not_of("0123456789") != text.npos) {
        throw std::runtime_error("Expected a positive integer option");
    }
    const auto value = std::stoul(std::string(text));
    if (!value || value > max) throw std::runtime_error("Option value is outside its supported range");
    return static_cast<uint32_t>(value);
}

class StagedOutput {
public:
    explicit StagedOutput(const std::filesystem::path& output) {
        std::random_device random;
        for (unsigned attempt = 0; attempt < 10; ++attempt) {
            auto candidate = output;
            candidate += ".tmp-" + std::to_string(random());
            if (std::filesystem::create_directory(candidate)) {
                directory_ = std::move(candidate);
                archive = directory_ / "model.diver";
                report = directory_ / "model.diver.manifest";
                return;
            }
        }
        throw std::runtime_error("Cannot reserve a staging directory");
    }

    StagedOutput(const StagedOutput&) = delete;
    StagedOutput& operator=(const StagedOutput&) = delete;
    ~StagedOutput() {
        std::error_code ignored;
        std::filesystem::remove(archive, ignored);
        std::filesystem::remove(report, ignored);
        std::filesystem::remove(directory_, ignored);
    }

    std::filesystem::path archive, report;

private:
    std::filesystem::path directory_;
};

bool samePath(const std::filesystem::path& input, const std::filesystem::path& output) {
    std::error_code error;
    return std::filesystem::absolute(input).lexically_normal() ==
           std::filesystem::absolute(output).lexically_normal() ||
           std::filesystem::equivalent(input, output, error);
}

}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: DiverCook source.gltf output.diver [--max-dimension=N] "
                     "[--budget-mib=N] [--no-mips] [--no-compression]\n";
        return 1;
    }
    try {
        Cook cook;
        cook.source = utf8Path(argv[1]);
        for (int i = 3; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--no-mips") cook.settings.generateMips = false;
            else if (option == "--no-compression") cook.settings.compression = false;
            else if (option.starts_with("--max-dimension=")) cook.settings.maxDimension = number(option.substr(16), 4096);
            else if (option.starts_with("--budget-mib=")) cook.budget = number(option.substr(13), 512) * 1024ull * 1024;
            else throw std::runtime_error("Unknown option: " + std::string(option));
        }
        auto output = utf8Path(argv[2]);
        if (output.extension() != ".diver") throw std::runtime_error("Output must have the .diver extension");
        auto report = output;
        report += ".manifest";
        if (samePath(cook.source, output) || samePath(cook.source, report)) {
            throw std::runtime_error("Output must differ from the source");
        }
        import(cook);
        for (const auto& input : cook.externalInputs) {
            if (samePath(input, output) || samePath(input, report)) {
                throw std::runtime_error("Output must differ from external glTF inputs");
            }
        }
        StagedOutput staged(output);
        write(cook, staged.archive);
        // Verify the written archive through the runtime loader before publishing the manifest.
        Resources validation;
        loadCookedModel(validation, staged.archive);
        manifest(cook, staged.report);
        std::filesystem::rename(staged.archive, output);
        std::filesystem::rename(staged.report, report);
        std::cout << cook.parts.size() << " parts, " << cook.textures.size() << " textures, "
                  << cook.gpuBytes << " preferred texture bytes, " << cook.rgbaBytes
                  << " fallback texture bytes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "DiverCook: " << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
