#pragma once

#include "engine/render/vulkan/context.hpp"
#include "engine/math/mat4.hpp"

namespace diver::vulkan {

struct DrawConstants {
    Mat4 model;
    alignas(16) float normalColumns[3][4];
};

static_assert(offsetof(DrawConstants, normalColumns) == 64);
static_assert(sizeof(DrawConstants) == 112);

class ColorPipeline {
public:
    ColorPipeline(const Context& context, VkFormat colorFormat, VkFormat depthFormat,
                  VkDescriptorSetLayout sceneLayout, VkDescriptorSetLayout materialLayout);
    ~ColorPipeline();

    ColorPipeline(const ColorPipeline&) = delete;
    ColorPipeline& operator=(const ColorPipeline&) = delete;

    VkPipeline handle{};
    VkPipelineLayout layout() const { return layout_; }

private:
    explicit ColorPipeline(const Context& context) : context_(context) {}
    const Context& context_;
    VkPipelineLayout layout_{};
};

}
