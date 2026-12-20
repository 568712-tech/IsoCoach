#include "engine/scene/scene.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace diver {

Mat4 Transform::matrix() const {
    const auto finite = [](float value) { return std::isfinite(value); };
    if (!std::ranges::all_of(position, finite) || !std::ranges::all_of(rotation, finite) ||
        !std::ranges::all_of(scale, [finite](float value) { return finite(value) && value > 0.0f; })) {
        throw std::invalid_argument("A transform requires finite values and positive scale");
    }
    auto result = rotation[1] == 0.0f ? Mat4::identity() : Mat4::rotationY(rotation[1]);
    if (rotation[0] != 0.0f) result = result * Mat4::rotationX(rotation[0]);
    if (rotation[2] != 0.0f) result = result * Mat4::rotationZ(rotation[2]);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t row = 0; row < 3; ++row) result.columns[axis][row] *= scale[axis];
        result.columns[3][axis] = position[axis];
    }
    return result;
}

}
