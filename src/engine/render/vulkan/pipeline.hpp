#pragma once

#include "engine/render/vulkan/context.hpp"

namespace diver::vulkan {

class ColorPipeline {
public:
    ColorPipeline(const Context& context, VkFormat colorFormat, VkFormat depthFormat);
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
