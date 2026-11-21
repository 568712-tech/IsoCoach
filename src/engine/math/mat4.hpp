#pragma once

#include <cstddef>
#include <cmath>

namespace diver {

// Column-major storage matches GLSL mat4. Matrices multiply column vectors.
struct Mat4 {
    float columns[4][4]{};

    static constexpr Mat4 identity() {
        return {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    }

    static constexpr Mat4 translation(float x, float y, float z) {
        return {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {x, y, z, 1}}};
    }

    static Mat4 rotationX(float angle) {
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        return {{{1, 0, 0, 0}, {0, c, s, 0}, {0, -s, c, 0}, {0, 0, 0, 1}}};
    }

    static Mat4 rotationY(float angle) {
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        return {{{c, 0, -s, 0}, {0, 1, 0, 0}, {s, 0, c, 0}, {0, 0, 0, 1}}};
    }

    static Mat4 rotationZ(float angle) {
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        return {{{c, s, 0, 0}, {-s, c, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    }

    static constexpr Mat4 scaling(float x, float y, float z) {
        return {{{x, 0, 0, 0}, {0, y, 0, 0}, {0, 0, z, 0}, {0, 0, 0, 1}}};
    }

    // Right-handed view space with Vulkan's [0, 1] depth range and downward viewport Y.
    static Mat4 perspective(float verticalFov, float aspect, float nearPlane, float farPlane) {
        const float scale = 1.0f / std::tan(verticalFov * 0.5f);
        const float depth = farPlane / (nearPlane - farPlane);
        return {{{scale / aspect, 0, 0, 0}, {0, -scale, 0, 0},
                 {0, 0, depth, -1}, {0, 0, nearPlane * depth, 0}}};
    }
};

static_assert(sizeof(Mat4) == 16 * sizeof(float));

inline constexpr Mat4 operator*(const Mat4& left, const Mat4& right) {
    Mat4 result{};
    for (std::size_t column = 0; column < 4; ++column) {
        for (std::size_t row = 0; row < 4; ++row) {
            for (std::size_t component = 0; component < 4; ++component) {
                result.columns[column][row] +=
                    left.columns[component][row] * right.columns[column][component];
            }
        }
    }
    return result;
}

}
