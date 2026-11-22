#pragma once

#include "engine/assets/cooked_model.hpp"

#include <bit>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace diver::archive {

// Versioned little-endian archive. Fixed-size payloads use IEEE float and tightly packed types.
inline constexpr uint32_t version = 1;
inline constexpr uint32_t magic = 0x52564944; // DIVR
inline constexpr uint32_t noTexture = UINT32_MAX;
inline constexpr std::size_t textureBudget = 512ull * 1024 * 1024;
static_assert(std::endian::native == std::endian::little && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(Vertex) == 15 * sizeof(float));

struct Material {
    uint32_t shading{};
    std::array<float, 3> color{};
    float metallic{}, roughness{}, normalScale{}, occlusionStrength{};
    std::array<float, 3> emissive{};
    std::array<uint32_t, 5> textures{};
};
static_assert(sizeof(Material) == 16 * sizeof(uint32_t));

class Reader {
public:
    explicit Reader(const std::filesystem::path& path) : stream(path, std::ios::binary) {
        if (!stream) {
            throw std::runtime_error("Cannot open cooked model");
        }
        remaining = std::filesystem::file_size(path);
    }

    template<class T>
    void read(T* target, std::size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (!count) return;
        if (count > remaining / sizeof(T) ||
            !stream.read(reinterpret_cast<char*>(target), count * sizeof(T))) {
            throw std::runtime_error("Truncated cooked model");
        }
        remaining -= count * sizeof(T);
    }

    template<class T>
    T value() {
        T result{};
        read(&result, 1);
        return result;
    }

    template<class T>
    std::vector<T> vector(uint32_t limit) {
        const auto count = value<uint32_t>();
        if (count > limit || count > remaining / sizeof(T)) {
            throw std::runtime_error("Invalid cooked model record length");
        }
        std::vector<T> result(count);
        read(result.data(), result.size());
        return result;
    }

    std::ifstream stream;
    uintmax_t remaining{};
};

class Writer {
public:
    explicit Writer(const std::filesystem::path& path)
        : stream(path, std::ios::binary | std::ios::trunc) {
        stream.exceptions(std::ios::badbit | std::ios::failbit);
    }

    template<class T>
    void write(const T* source, std::size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (count) {
            stream.write(reinterpret_cast<const char*>(source), count * sizeof(T));
        }
    }

    template<class T>
    void value(const T& value) { write(&value, 1); }

    template<class T>
    void sequence(const T& sequence) {
        if (sequence.size() > UINT32_MAX) {
            throw std::runtime_error("Cooked record exceeds format size limit");
        }
        value(static_cast<uint32_t>(sequence.size()));
        write(sequence.data(), sequence.size());
    }

    std::ofstream stream;
};

}
