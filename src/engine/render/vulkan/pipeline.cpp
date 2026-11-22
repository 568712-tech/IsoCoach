#include "engine/render/vulkan/pipeline.hpp"

#include "engine/render/renderer.hpp"

#include <iterator>
#include <optional>
#include <span>

namespace diver::vulkan {
namespace {

constexpr uint32_t vertexCode[] = {
#include "vertex_color.vert.spv.inc"
};
constexpr uint32_t fragmentCode[] = {
#include "vertex_color.frag.spv.inc"
};
constexpr uint32_t shadowCode[] = {
#include "shadow.vert.spv.inc"
};

class ShaderModule {
public:
    ShaderModule(const Context& context, std::span<const uint32_t> code, const char* source)
        : context_(context) {
        auto createInfo = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        createInfo.codeSize = code.size_bytes();
        createInfo.pCode = code.data();
        const std::string operation = std::string("Create embedded shader module from ") + source;
        check(context_.vk.vkCreateShaderModule(context_.device, &createInfo, nullptr, &handle_),
              operation.c_str());
        context.name(VK_OBJECT_TYPE_SHADER_MODULE, handle_, source);
    }

    ~ShaderModule() {
        context_.vk.vkDestroyShaderModule(context_.device, handle_, nullptr);
    }

    ShaderModule(const ShaderModule&) = delete;
    ShaderModule& operator=(const ShaderModule&) = delete;

    VkPipelineShaderStageCreateInfo stage(VkShaderStageFlagBits shaderStage) const {
        auto stageInfo = info<VkPipelineShaderStageCreateInfo>(
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        stageInfo.stage = shaderStage;
        stageInfo.module = handle_;
        stageInfo.pName = "main";
        return stageInfo;
    }

private:
    const Context& context_;
    VkShaderModule handle_{};
};

}

ScenePipeline::ScenePipeline(const Context& context, VkFormat colorFormat, VkFormat depthFormat,
                             VkDescriptorSetLayout sceneLayout, VkDescriptorSetLayout materialLayout)
    : ScenePipeline(context) {
    const bool shadow = colorFormat == VK_FORMAT_UNDEFINED;
    const char* label = shadow ? "Spotlight shadow pipeline" : "Opaque forward pipeline";
    const ShaderModule vertex(context, shadow ? std::span<const uint32_t>(shadowCode) : vertexCode,
        shadow ? "src/shaders/shadow.vert" : "src/shaders/vertex_color.vert");
    VkPipelineShaderStageCreateInfo stages[2]{vertex.stage(VK_SHADER_STAGE_VERTEX_BIT)};
    std::optional<ShaderModule> fragment;
    if (!shadow) {
        fragment.emplace(context, fragmentCode, "src/shaders/vertex_color.frag");
        stages[1] = fragment->stage(VK_SHADER_STAGE_FRAGMENT_BIT);
    }

    const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)},
        {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
        {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
        {4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, tangent)},
    };
    auto vertexInput = info<VkPipelineVertexInputStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = shadow ? 1 : static_cast<uint32_t>(std::size(attributes));
    vertexInput.pVertexAttributeDescriptions = attributes;

    auto assembly = info<VkPipelineInputAssemblyStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO);
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    auto viewport = info<VkPipelineViewportStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO);
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    auto raster = info<VkPipelineRasterizationStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO);
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_BACK_BIT;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    raster.depthBiasEnable = shadow;
    raster.depthBiasConstantFactor = 1.25f;
    raster.depthBiasSlopeFactor = 1.5f;

    auto samples = info<VkPipelineMultisampleStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO);
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    auto depth = info<VkPipelineDepthStencilStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO);
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    auto blend = info<VkPipelineColorBlendStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;

    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    auto dynamic = info<VkPipelineDynamicStateCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO);
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;

    auto layoutInfo = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    const VkDescriptorSetLayout layouts[]{sceneLayout, materialLayout};
    layoutInfo.setLayoutCount = shadow ? 1 : 2;
    layoutInfo.pSetLayouts = layouts;
    check(context.vk.vkCreatePipelineLayout(context.device, &layoutInfo, nullptr, &layout_),
          "Create graphics pipeline layout");
    context.name(VK_OBJECT_TYPE_PIPELINE_LAYOUT, layout_, label);

    auto rendering = info<VkPipelineRenderingCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
    rendering.colorAttachmentCount = shadow ? 0 : 1;
    rendering.pColorAttachmentFormats = shadow ? nullptr : &colorFormat;
    rendering.depthAttachmentFormat = depthFormat;

    auto createInfo = info<VkGraphicsPipelineCreateInfo>(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO);
    createInfo.pNext = &rendering;
    createInfo.stageCount = shadow ? 1 : 2;
    createInfo.pStages = stages;
    createInfo.pVertexInputState = &vertexInput;
    createInfo.pInputAssemblyState = &assembly;
    createInfo.pViewportState = &viewport;
    createInfo.pRasterizationState = &raster;
    createInfo.pMultisampleState = &samples;
    createInfo.pDepthStencilState = &depth;
    createInfo.pColorBlendState = shadow ? nullptr : &blend;
    createInfo.pDynamicState = &dynamic;
    createInfo.layout = layout_;
    check(context.vk.vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &createInfo,
                                               nullptr, &handle), label);
    context.name(VK_OBJECT_TYPE_PIPELINE, handle, label);
}

ScenePipeline::~ScenePipeline() {
    context_.vk.vkDestroyPipeline(context_.device, handle, nullptr);
    context_.vk.vkDestroyPipelineLayout(context_.device, layout_, nullptr);
}

}
