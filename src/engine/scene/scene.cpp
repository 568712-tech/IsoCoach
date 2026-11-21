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
    return Mat4::translation(position[0], position[1], position[2]) *
           Mat4::rotationY(rotation[1]) * Mat4::rotationX(rotation[0]) *
           Mat4::rotationZ(rotation[2]) * Mat4::scaling(scale[0], scale[1], scale[2]);
}

}
