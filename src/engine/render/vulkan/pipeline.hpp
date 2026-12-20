#pragma once

#include "engine/render/vulkan/context.hpp"
#include "engine/math/mat4.hpp"

namespace diver::vulkan {

struct DrawConstants {
    Mat4 model;
    alignas(16) float normalColumns[3][4];
    uint32_t lightMask{};
};

static_assert(offsetof(DrawConstants, normalColumns) == 64);
static_assert(offsetof(DrawConstants, lightMask) == 112);
static_assert(sizeof(DrawConstants) == 128);

class ScenePipeline {
public:
    // VK_FORMAT_UNDEFINED selects a depth-only pass.
    ScenePipeline(const Context& context, VkFormat colorFormat, VkFormat depthFormat,
                  VkDescriptorSetLayout sceneLayout, VkDescriptorSetLayout materialLayout,
                  VkSampleCountFlagBits sampleCount = VK_SAMPLE_COUNT_1_BIT, bool cameraDepth = false,
                  bool shadePerSample = false);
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

enum class ScreenPass { Bloom, Composite, Volume, Exposure };

class ScreenPipeline {
public:
    ScreenPipeline(const Context& context, ScreenPass pass, VkFormat format,
                   VkDescriptorSetLayout descriptors, uint32_t constantBytes,
                   VkDescriptorSetLayout sceneLayout = VK_NULL_HANDLE);
    ~ScreenPipeline();

    ScreenPipeline(const ScreenPipeline&) = delete;
    ScreenPipeline& operator=(const ScreenPipeline&) = delete;

    VkPipeline handle{};
    VkPipelineLayout layout() const { return layout_; }

private:
    explicit ScreenPipeline(const Context& context) : context_(context) {}
    const Context& context_;
    VkPipelineLayout layout_{};
};

}
