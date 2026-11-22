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

class ScenePipeline {
public:
    // VK_FORMAT_UNDEFINED selects the depth-only shadow pass.
    ScenePipeline(const Context& context, VkFormat colorFormat, VkFormat depthFormat,
                  VkDescriptorSetLayout sceneLayout, VkDescriptorSetLayout materialLayout);
    ~ScenePipeline();

    ScenePipeline(const ScenePipeline&) = delete;
    ScenePipeline& operator=(const ScenePipeline&) = delete;

    VkPipeline handle{};
    VkPipelineLayout layout() const { return layout_; }

private:
    explicit ScenePipeline(const Context& context) : context_(context) {}
    const Context& context_;
    VkPipelineLayout layout_{};
};

}
