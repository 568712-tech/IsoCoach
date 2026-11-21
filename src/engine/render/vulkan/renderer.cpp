#include "engine/render/renderer.hpp"

#include "engine/platform/window.hpp"
#include "engine/render/vulkan/context.hpp"
#include "engine/render/vulkan/pipeline.hpp"
#include "engine/render/vulkan/swapchain.hpp"

#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_vulkan.h>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <utility>

namespace diver {
namespace {

using namespace vulkan;

constexpr std::size_t framesInFlight = 2;
constexpr uint64_t acquireTimeoutNs = 100'000'000;
std::atomic<uint64_t> nextRendererId{1};

DrawConstants makeDrawConstants(const MeshDraw& draw) {
    const auto& model = draw.model;
    DrawConstants constants{model, {}};
    for (std::size_t column = 0; column < 3; ++column) {
        // Store RGB in the spare W components to stay within 128 bytes of push constants.
        constants.normalColumns[column][3] = draw.baseColor[column];
    }
    if (draw.shading == Shading::Unlit) {
        return constants;
    }
    // The cofactor matrix is the inverse transpose times the determinant.
    // Normalization in the shader removes the magnitude of that factor.
    for (std::size_t column = 0; column < 3; ++column) {
        const auto& a = model.columns[(column + 1) % 3];
        const auto& b = model.columns[(column + 2) % 3];
        constants.normalColumns[column][0] = a[1] * b[2] - a[2] * b[1];
        constants.normalColumns[column][1] = a[2] * b[0] - a[0] * b[2];
        constants.normalColumns[column][2] = a[0] * b[1] - a[1] * b[0];
    }
    const auto& first = constants.normalColumns[0];
    const float determinant = model.columns[0][0] * first[0] +
                              model.columns[0][1] * first[1] +
                              model.columns[0][2] * first[2];
    if (determinant < 0.0f) {
        for (auto& column : constants.normalColumns) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                column[axis] = -column[axis];
            }
        }
    }
    return constants;
}

struct alignas(16) GpuLocalLight {
    float positionAndRange[4];
    float colorAndOuterCone[4];
    float directionAndInnerCone[4];
};

// Matches the std140 scene block in both stages.
struct alignas(16) SceneUniforms {
    Mat4 viewProjection;
    float directionAndAmbient[4];
    float eyeAndFogDensity[4];
    float fogColorAndLightCount[4];
    float directionalColor[4];
    GpuLocalLight localLights[maxLocalLights];
};

static_assert(maxLocalLights == 5);
static_assert(sizeof(GpuLocalLight) == 48);
static_assert(offsetof(SceneUniforms, localLights) == 128);
static_assert(sizeof(SceneUniforms) == 368);

SceneUniforms makeSceneUniforms(const Camera& camera, float aspect, const DirectionalLight& light,
                                const std::array<LocalLight, maxLocalLights>& localLights,
                                const Atmosphere& atmosphere) {
    SceneUniforms uniforms{};
    uniforms.viewProjection = Mat4::perspective(camera.verticalFov, aspect,
                                                 camera.nearPlane, camera.farPlane) * camera.view;
    const auto& direction = light.towardLight;
    const float length = std::hypot(direction[0], direction[1], direction[2]);
    uniforms.directionAndAmbient[3] = std::max(light.ambient, 0.0f);
    std::copy(light.color.begin(), light.color.end(), uniforms.directionalColor);
    if (length > 0.0f && std::isfinite(length)) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            uniforms.directionAndAmbient[axis] =
                (direction[axis] / length) * std::max(light.intensity, 0.0f);
        }
    }
    // World-space eye is -R^T * t for a rigid view matrix.
    const auto& view = camera.view.columns;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        uniforms.eyeAndFogDensity[axis] = -(view[axis][0] * view[3][0] +
                                             view[axis][1] * view[3][1] +
                                             view[axis][2] * view[3][2]);
        uniforms.fogColorAndLightCount[axis] = atmosphere.color[axis];
    }
    uniforms.eyeAndFogDensity[3] = std::max(atmosphere.density, 0.0f);

    std::size_t count = 0;
    for (const auto& local : localLights) {
        if (!(local.intensity > 0.0f && local.range > 0.0f)) {
            continue;
        }
        const float directionLength = std::hypot(local.direction[0], local.direction[1],
                                                 local.direction[2]);
        const bool spotlight = local.outerConeCos > -1.0f;
        if (spotlight && !(directionLength > 0.0f && std::isfinite(directionLength))) {
            continue;
        }
        auto& gpu = uniforms.localLights[count++];
        std::copy(local.position.begin(), local.position.end(), gpu.positionAndRange);
        gpu.positionAndRange[3] = local.range;
        gpu.colorAndOuterCone[3] = spotlight ? std::min(local.outerConeCos, 0.999f) : -1.0f;
        gpu.directionAndInnerCone[3] = std::clamp(local.innerConeCos,
                                                  gpu.colorAndOuterCone[3] + 0.001f, 1.0f);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            gpu.colorAndOuterCone[axis] = local.color[axis] * local.intensity;
            if (spotlight) {
                gpu.directionAndInnerCone[axis] = local.direction[axis] / directionLength;
            }
        }
    }
    uniforms.fogColorAndLightCount[3] = static_cast<float>(count);
    return uniforms;
}

class Buffer {
public:
    Buffer(const Context& context, const char* label, VkDeviceSize size, VkBufferUsageFlags usage,
           VmaMemoryUsage memory, VmaAllocationCreateFlags flags = 0)
        : allocator_(context.allocator) {
        auto bufferInfo = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bufferInfo.size = size;
        bufferInfo.usage = usage;

        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = memory;
        allocationInfo.flags = flags;
        check(vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &handle, &allocation,
                              nullptr), label);
        context.name(VK_OBJECT_TYPE_BUFFER, handle, label);
    }

    ~Buffer() {
        if (handle) {
            vmaDestroyBuffer(allocator_, handle, allocation);
        }
    }

    Buffer(Buffer&& other) noexcept
        : handle(std::exchange(other.handle, VK_NULL_HANDLE)),
          allocation(std::exchange(other.allocation, nullptr)),
          allocator_(other.allocator_) {}

    Buffer& operator=(Buffer&&) = delete;

    VkBuffer handle{};
    VmaAllocation allocation{};

private:
    VmaAllocator allocator_;
};

struct Frame {
    VkCommandBuffer commands{};
    VkSemaphore imageAvailable{};
    VkFence complete{};
    std::unique_ptr<Buffer> sceneUniforms;
    VkDescriptorSet sceneSet{};
};

struct Mesh {
    Buffer geometry;
    VkDeviceSize indexOffset;
    uint32_t vertexCount;
    uint32_t indexCount;
};

constexpr VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
constexpr VkImageLayout depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

class DepthTarget {
public:
    DepthTarget(const Context& context, VkExtent2D extent, std::size_t frame) : DepthTarget(context) {
        auto imageInfo = info<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.format = context.depthFormat;
        imageInfo.extent = {extent.width, extent.height, 1};
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        check(vmaCreateImage(context.allocator, &imageInfo, &allocationInfo,
                             &image, &allocation_, nullptr), "Allocate depth image");

        auto viewInfo = info<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = context.depthFormat;
        viewInfo.subresourceRange = depthRange;
        check(context.vk.vkCreateImageView(context.device, &viewInfo, nullptr, &view),
              "Create depth image view");
        const std::string label = "Frame " + std::to_string(frame) + " depth";
        context.name(VK_OBJECT_TYPE_IMAGE, image, label.c_str());
        context.name(VK_OBJECT_TYPE_IMAGE_VIEW, view, (label + " view").c_str());
    }

    ~DepthTarget() {
        context_.vk.vkDestroyImageView(context_.device, view, nullptr);
        if (image) {
            vmaDestroyImage(context_.allocator, image, allocation_);
        }
    }

    DepthTarget(const DepthTarget&) = delete;
    DepthTarget& operator=(const DepthTarget&) = delete;

    VkImage image{};
    VkImageView view{};

private:
    explicit DepthTarget(const Context& context) : context_(context) {}
    const Context& context_;
    VmaAllocation allocation_{};
};

void beginCommands(const Context& context, VkCommandBuffer commands) {
    check(context.vk.vkResetCommandBuffer(commands, 0), "Reset command buffer");
    auto beginInfo = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(context.vk.vkBeginCommandBuffer(commands, &beginInfo), "Begin command buffer");
}

}

struct Renderer::Impl {
    explicit Impl(const Window& targetWindow)
        : window(targetWindow), context(window) {}

    ~Impl() {
        // Finish submitted graphics and presentation before releasing any referenced resources.
        context.vk.vkDeviceWaitIdle(context.device);
        if (overlayContext) {
            ImGui::SetCurrentContext(overlayContext);
            if (ImGui::GetIO().BackendRendererUserData) {
                ImGui_ImplVulkan_Shutdown();
            }
            if (ImGui::GetIO().BackendPlatformUserData) {
                ImGui_ImplSDL3_Shutdown();
            }
            ImGui::DestroyContext(overlayContext);
        }
        for (const auto& frame : frames) {
            context.vk.vkDestroyFence(context.device, frame.complete, nullptr);
            context.vk.vkDestroySemaphore(context.device, frame.imageAvailable, nullptr);
        }
        context.vk.vkDestroyFence(context.device, uploadComplete, nullptr);
        context.vk.vkDestroyCommandPool(context.device, commandPool, nullptr);
        pipeline.reset();
        context.vk.vkDestroyDescriptorPool(context.device, scenePool, nullptr);
        context.vk.vkDestroyDescriptorSetLayout(context.device, sceneLayout, nullptr);
    }

    void enableOverlay() {
        if (overlayContext) {
            return;
        }
        overlayContext = ImGui::CreateContext();
        ImGui::SetCurrentContext(overlayContext);
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        ImFontConfig font;
        font.SizePixels = 17.0f;
        io.Fonts->AddFontDefault(&font);
        if (!ImGui_ImplSDL3_InitForVulkan(window.native())) {
            throw std::runtime_error("Initialize SDL overlay backend");
        }
        if (!ImGui_ImplVulkan_LoadFunctions(apiVersion, [](const char* name, void* data) {
                const auto& vkContext = *static_cast<const Context*>(data);
                return vkGetInstanceProcAddr(vkContext.instance, name);
            }, &context)) {
            throw std::runtime_error("Load Vulkan overlay functions");
        }
    }

    void configureOverlay(VkFormat format) {
        ImGui::SetCurrentContext(overlayContext);
        ImGui_ImplVulkan_PipelineInfo pipelineInfo{};
        auto& rendering = pipelineInfo.PipelineRenderingCreateInfo;
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &format;
        rendering.depthAttachmentFormat = context.depthFormat;

        if (ImGui::GetIO().BackendRendererUserData) {
            ImGui_ImplVulkan_CreateMainPipeline(&pipelineInfo);
            return;
        }
        ImGui_ImplVulkan_InitInfo init{};
        init.ApiVersion = apiVersion;
        init.Instance = context.instance;
        init.PhysicalDevice = context.physicalDevice;
        init.Device = context.device;
        init.QueueFamily = context.families.graphics;
        init.Queue = context.graphicsQueue;
        init.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
        // The backend cycles its vertex buffers in the same order as our fenced frame slots.
        init.MinImageCount = framesInFlight;
        init.ImageCount = framesInFlight;
        init.PipelineInfoMain = pipelineInfo;
        init.UseDynamicRendering = true;
        init.CheckVkResultFn = [](VkResult result) { check(result, "Vulkan overlay"); };
        if (!ImGui_ImplVulkan_Init(&init)) {
            throw std::runtime_error("Initialize Vulkan overlay backend");
        }
    }

    bool beginOverlayFrame() {
        if (swapchainDirty && !rebuildSwapchain()) {
            return false;
        }
        ImGui::SetCurrentContext(overlayContext);
        if (!ImGui::GetIO().BackendRendererUserData) {
            configureOverlay(swapchain->format);
        }
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
        return true;
    }

    void initializeSceneUniforms() {
        const auto& vk = context.vk;
        const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        auto layoutInfo = info<VkDescriptorSetLayoutCreateInfo>(
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        layoutInfo.bindingCount = 1;
        layoutInfo.pBindings = &binding;
        check(vk.vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr, &sceneLayout),
              "Create scene descriptor layout");

        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, framesInFlight};
        auto poolInfo = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        poolInfo.maxSets = framesInFlight;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &size;
        check(vk.vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &scenePool),
              "Create scene descriptor pool");

        std::array<VkDescriptorSetLayout, framesInFlight> layouts;
        layouts.fill(sceneLayout);
        std::array<VkDescriptorSet, framesInFlight> sets;
        auto allocation = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        allocation.descriptorPool = scenePool;
        allocation.descriptorSetCount = framesInFlight;
        allocation.pSetLayouts = layouts.data();
        check(vk.vkAllocateDescriptorSets(context.device, &allocation, sets.data()),
              "Allocate frame scene descriptors");

        for (std::size_t index = 0; index < frames.size(); ++index) {
            auto& frame = frames[index];
            const std::string label = "Frame " + std::to_string(index) + " scene uniforms";
            frame.sceneUniforms = std::make_unique<Buffer>(context, label.c_str(),
                sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                VMA_ALLOCATION_CREATE_MAPPED_BIT);
            frame.sceneSet = sets[index];
            const VkDescriptorBufferInfo buffer{frame.sceneUniforms->handle, 0, sizeof(SceneUniforms)};
            auto write = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            write.dstSet = frame.sceneSet;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            write.pBufferInfo = &buffer;
            vk.vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
        }
    }

    void initialize() {
        initializeSceneUniforms();
        auto poolInfo = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = context.families.graphics;
        check(context.vk.vkCreateCommandPool(context.device, &poolInfo, nullptr, &commandPool),
              "Create graphics command pool");
        context.name(VK_OBJECT_TYPE_COMMAND_POOL, commandPool, "Graphics command pool");

        std::array<VkCommandBuffer, framesInFlight + 1> commands{};
        auto allocateInfo = info<VkCommandBufferAllocateInfo>(
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        allocateInfo.commandPool = commandPool;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = static_cast<uint32_t>(commands.size());
        check(context.vk.vkAllocateCommandBuffers(context.device, &allocateInfo, commands.data()),
              "Allocate graphics command buffers");

        const auto semaphoreInfo = info<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
        auto fenceInfo = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        uploadCommands = commands.back();
        check(context.vk.vkCreateFence(context.device, &fenceInfo, nullptr, &uploadComplete),
              "Create upload fence");
        context.name(VK_OBJECT_TYPE_COMMAND_BUFFER, uploadCommands, "Mesh upload commands");
        context.name(VK_OBJECT_TYPE_FENCE, uploadComplete, "Mesh upload complete");

        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        for (std::size_t index = 0; index < frames.size(); ++index) {
            auto& frame = frames[index];
            frame.commands = commands[index];
            check(context.vk.vkCreateFence(context.device, &fenceInfo, nullptr, &frame.complete),
                  "Create frame fence");
            check(context.vk.vkCreateSemaphore(context.device, &semaphoreInfo, nullptr,
                                               &frame.imageAvailable), "Create acquire semaphore");
            const std::string label = "Frame " + std::to_string(index);
            context.name(VK_OBJECT_TYPE_COMMAND_BUFFER, frame.commands, (label + " commands").c_str());
            context.name(VK_OBJECT_TYPE_FENCE, frame.complete, (label + " complete").c_str());
            context.name(VK_OBJECT_TYPE_SEMAPHORE, frame.imageAvailable, (label + " acquired image").c_str());
        }
    }

    void upload(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
        const auto& vk = context.vk;
        // Packed vertices must leave the index region aligned to four bytes.
        static_assert(sizeof(Vertex) % sizeof(uint32_t) == 0);
        const VkDeviceSize indexOffset = vertices.size_bytes();
        const VkDeviceSize byteSize = indexOffset + indices.size_bytes();
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        if (!indices.empty()) {
            usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
        }
        Buffer staging(context, "Mesh staging buffer", byteSize,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO,
                       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        const std::string label = "Mesh " + std::to_string(meshes.size()) + " geometry";
        Buffer gpu(context, label.c_str(), byteSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        check(vmaCopyMemoryToAllocation(context.allocator, vertices.data(), staging.allocation,
                                        0, indexOffset), "Stage mesh vertices");
        if (!indices.empty()) {
            check(vmaCopyMemoryToAllocation(context.allocator, indices.data(), staging.allocation,
                                            indexOffset, indices.size_bytes()), "Stage mesh indices");
        }

        beginCommands(context, uploadCommands);
        context.beginLabel(uploadCommands, "Upload mesh");
        const VkBufferCopy region{0, 0, byteSize};
        vk.vkCmdCopyBuffer(uploadCommands, staging.handle, gpu.handle, 1, &region);

        auto barrier = info<VkBufferMemoryBarrier2>(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2);
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
        if (!indices.empty()) {
            barrier.dstStageMask |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
            barrier.dstAccessMask |= VK_ACCESS_2_INDEX_READ_BIT;
        }
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = gpu.handle;
        barrier.size = byteSize;
        auto dependency = info<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dependency.bufferMemoryBarrierCount = 1;
        dependency.pBufferMemoryBarriers = &barrier;
        vk.vkCmdPipelineBarrier2(uploadCommands, &dependency);
        context.endLabel(uploadCommands);
        check(vk.vkEndCommandBuffer(uploadCommands), "End upload command buffer");

        auto commandInfo = info<VkCommandBufferSubmitInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO);
        commandInfo.commandBuffer = uploadCommands;
        auto submission = info<VkSubmitInfo2>(VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
        submission.commandBufferInfoCount = 1;
        submission.pCommandBufferInfos = &commandInfo;
        check(vk.vkResetFences(context.device, 1, &uploadComplete), "Reset upload fence");
        check(vk.vkQueueSubmit2(context.graphicsQueue, 1, &submission, uploadComplete),
              "Submit mesh upload");
        check(vk.vkWaitForFences(context.device, 1, &uploadComplete, VK_TRUE, UINT64_MAX),
              "Wait for mesh upload");

        meshes.push_back(Mesh{std::move(gpu), indexOffset, static_cast<uint32_t>(vertices.size()),
                              static_cast<uint32_t>(indices.size())});
    }

    bool rebuildSwapchain() {
        const VkSwapchainKHR previous = swapchain ? swapchain->handle : VK_NULL_HANDLE;
        if (previous) {
            check(context.vk.vkDeviceWaitIdle(context.device), "Wait before replacing swapchain");
        }
        auto replacement = std::make_unique<Swapchain>(context, window, previous);
        if (!replacement->handle) {
            // vkCreateSwapchainKHR can retire the old handle even when creation fails.
            swapchain.reset();
            return false;
        }
        decltype(depthTargets) replacementDepth;
        for (std::size_t index = 0; index < replacementDepth.size(); ++index) {
            replacementDepth[index] = std::make_unique<DepthTarget>(context, replacement->extent, index);
        }
        if (!swapchain || swapchain->format != replacement->format) {
            pipeline = std::make_unique<ColorPipeline>(context, replacement->format,
                                                       context.depthFormat, sceneLayout);
            if (overlayContext) {
                configureOverlay(replacement->format);
            }
        }
        swapchain = std::move(replacement);
        depthTargets = std::move(replacementDepth);
        swapchainDirty = false;
        return true;
    }

    void record(const Frame& frame, const SwapchainImage& image, const DepthTarget& depthTarget,
                std::span<const MeshDraw> draws, const Atmosphere& atmosphere,
                ImDrawData* overlay) const {
        const auto& vk = context.vk;
        const auto commands = frame.commands;
        beginCommands(context, commands);
        context.beginLabel(commands, "Vertex color forward pass");

        auto barrier = info<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        // The acquire wait covers this transition. The clear discards previous contents.
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        // Each frame slot owns its depth image. Its fence has completed before reuse.
        auto depthBarrier = info<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        depthBarrier.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        depthBarrier.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        depthBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depthBarrier.newLayout = depthLayout;
        depthBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        depthBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        depthBarrier.image = depthTarget.image;
        depthBarrier.subresourceRange = depthRange;

        const VkImageMemoryBarrier2 attachments[] = {barrier, depthBarrier};
        auto dependency = info<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dependency.imageMemoryBarrierCount = 2;
        dependency.pImageMemoryBarriers = attachments;
        vk.vkCmdPipelineBarrier2(commands, &dependency);

        auto color = info<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        color.imageView = image.view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color = {{atmosphere.color[0], atmosphere.color[1],
                                   atmosphere.color[2], 1.0f}};

        auto depth = info<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        depth.imageView = depthTarget.view;
        depth.imageLayout = depthLayout;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.clearValue.depthStencil = {1.0f, 0};

        auto rendering = info<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        rendering.renderArea = {{0, 0}, swapchain->extent};
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        rendering.pDepthAttachment = &depth;
        vk.vkCmdBeginRendering(commands, &rendering);
        vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->handle);

        const VkViewport viewport{0.0f, 0.0f, static_cast<float>(swapchain->extent.width),
                                  static_cast<float>(swapchain->extent.height), 0.0f, 1.0f};
        vk.vkCmdSetViewport(commands, 0, 1, &viewport);
        vk.vkCmdSetScissor(commands, 0, 1, &rendering.renderArea);

        vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->layout(),
                                    0, 1, &frame.sceneSet, 0, nullptr);
        for (const auto& draw : draws) {
            const auto& mesh = meshes[draw.mesh.index_];
            const auto transform = makeDrawConstants(draw);
            vk.vkCmdPushConstants(commands, pipeline->layout(), VK_SHADER_STAGE_VERTEX_BIT,
                                  0, sizeof(transform), &transform);
            constexpr VkDeviceSize offset = 0;
            vk.vkCmdBindVertexBuffers(commands, 0, 1, &mesh.geometry.handle, &offset);
            if (mesh.indexCount > 0) {
                vk.vkCmdBindIndexBuffer(commands, mesh.geometry.handle, mesh.indexOffset, VK_INDEX_TYPE_UINT32);
                vk.vkCmdDrawIndexed(commands, mesh.indexCount, 1, 0, 0, 0);
            } else {
                vk.vkCmdDraw(commands, mesh.vertexCount, 1, 0, 0);
            }
        }
        if (overlay) {
            ImGui::SetCurrentContext(overlayContext);
            ImGui_ImplVulkan_RenderDrawData(overlay, commands);
        }
        vk.vkCmdEndRendering(commands);

        barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.dstAccessMask = VK_ACCESS_2_NONE;
        barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vk.vkCmdPipelineBarrier2(commands, &dependency);
        context.endLabel(commands);
        check(vk.vkEndCommandBuffer(commands), "End frame command buffer");
    }

    bool draw(const Camera& camera, std::span<const MeshDraw> draws, const DirectionalLight& light,
              const std::array<LocalLight, maxLocalLights>& localLights, const Atmosphere& atmosphere,
              ImDrawData* overlay) {
        if (swapchainDirty && !rebuildSwapchain()) {
            return false;
        }

        const auto& vk = context.vk;
        auto& frame = frames[frameIndex];
        check(vk.vkWaitForFences(context.device, 1, &frame.complete, VK_TRUE, UINT64_MAX),
              "Wait for frame fence");

        const auto extent = swapchain->extent;
        const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
        const auto uniforms = makeSceneUniforms(camera, aspect, light, localLights, atmosphere);
        check(vmaCopyMemoryToAllocation(context.allocator, &uniforms, frame.sceneUniforms->allocation,
                                        0, sizeof(uniforms)), "Update frame scene uniforms");

        uint32_t imageIndex = 0;
        const VkResult acquire = vk.vkAcquireNextImageKHR(context.device, swapchain->handle,
            acquireTimeoutNs, frame.imageAvailable, VK_NULL_HANDLE, &imageIndex);
        if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
            swapchainDirty = true;
            return false;
        }
        if (acquire == VK_TIMEOUT || acquire == VK_NOT_READY) {
            return false;
        }
        if (acquire != VK_SUBOPTIMAL_KHR) {
            check(acquire, "Acquire swapchain image");
        }

        const auto& image = swapchain->images.at(imageIndex);
        record(frame, image, *depthTargets[frameIndex], draws, atmosphere, overlay);
        auto wait = info<VkSemaphoreSubmitInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO);
        wait.semaphore = frame.imageAvailable;
        wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        auto signal = info<VkSemaphoreSubmitInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO);
        signal.semaphore = image.readyToPresent;
        signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        auto commandInfo = info<VkCommandBufferSubmitInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO);
        commandInfo.commandBuffer = frame.commands;
        auto submission = info<VkSubmitInfo2>(VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
        submission.waitSemaphoreInfoCount = 1;
        submission.pWaitSemaphoreInfos = &wait;
        submission.commandBufferInfoCount = 1;
        submission.pCommandBufferInfos = &commandInfo;
        submission.signalSemaphoreInfoCount = 1;
        submission.pSignalSemaphoreInfos = &signal;
        check(vk.vkResetFences(context.device, 1, &frame.complete), "Reset frame fence");
        check(vk.vkQueueSubmit2(context.graphicsQueue, 1, &submission, frame.complete), "Submit frame");

        auto present = info<VkPresentInfoKHR>(VK_STRUCTURE_TYPE_PRESENT_INFO_KHR);
        present.waitSemaphoreCount = 1;
        present.pWaitSemaphores = &image.readyToPresent;
        present.swapchainCount = 1;
        present.pSwapchains = &swapchain->handle;
        present.pImageIndices = &imageIndex;
        const VkResult result = vk.vkQueuePresentKHR(context.presentQueue, &present);
        if (result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR) {
            check(result, "Present frame");
        }
        swapchainDirty = acquire == VK_SUBOPTIMAL_KHR || result != VK_SUCCESS;
        frameIndex = (frameIndex + 1) % frames.size();
        return result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
    }

    const Window& window;
    const uint64_t id = nextRendererId.fetch_add(1, std::memory_order_relaxed);
    Context context;
    ImGuiContext* overlayContext{};
    std::unique_ptr<Swapchain> swapchain;
    std::array<std::unique_ptr<DepthTarget>, framesInFlight> depthTargets;
    std::unique_ptr<ColorPipeline> pipeline;
    std::vector<Mesh> meshes;
    VkCommandPool commandPool{};
    VkCommandBuffer uploadCommands{};
    VkFence uploadComplete{};
    VkDescriptorSetLayout sceneLayout{};
    VkDescriptorPool scenePool{};
    std::array<Frame, framesInFlight> frames{};
    std::size_t frameIndex{};
    bool swapchainDirty{true};
};

Renderer::Renderer(const Window& window) : impl_(std::make_unique<Impl>(window)) {
    impl_->initialize();
}

Renderer::~Renderer() = default;

MeshHandle Renderer::createMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
    validateMesh(vertices, indices);
    const MeshHandle handle(impl_->id, impl_->meshes.size());
    impl_->upload(vertices, indices);
    return handle;
}

bool Renderer::draw(const Camera& camera, std::span<const MeshDraw> draws,
                    const DirectionalLight& light,
                    const std::array<LocalLight, maxLocalLights>& localLights,
                    const Atmosphere& atmosphere, ImDrawData* overlay) {
    for (const auto& draw : draws) {
        if (draw.mesh.owner_ != impl_->id) {
            throw std::invalid_argument("Mesh belongs to a different renderer");
        }
        if (draw.mesh.index_ >= impl_->meshes.size()) {
            throw std::invalid_argument("Mesh handle is out of range");
        }
    }
    return impl_->draw(camera, draws, light, localLights, atmosphere, overlay);
}

void Renderer::enableOverlay() {
    impl_->enableOverlay();
}

void Renderer::processOverlayEvent(const SDL_Event& event) {
    ImGui::SetCurrentContext(impl_->overlayContext);
    ImGui_ImplSDL3_ProcessEvent(&event);
}

bool Renderer::beginOverlayFrame() {
    return impl_->beginOverlayFrame();
}

void Renderer::resize() {
    impl_->swapchainDirty = true;
}

}
