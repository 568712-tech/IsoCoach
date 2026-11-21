#include "engine/render/renderer.hpp"

#include "engine/render/vulkan/context.hpp"
#include "engine/render/vulkan/pipeline.hpp"
#include "engine/render/vulkan/swapchain.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace diver {
namespace {

using namespace vulkan;

constexpr std::size_t framesInFlight = 2;
constexpr uint64_t acquireTimeoutNs = 100'000'000;

struct Frame {
    VkCommandBuffer commands{};
    VkSemaphore imageAvailable{};
    VkFence complete{};
};

class Buffer {
public:
    Buffer(const Context& context, VkDeviceSize size, VkBufferUsageFlags usage,
           VmaMemoryUsage memory, VmaAllocationCreateFlags flags = 0)
        : allocator_(context.allocator) {
        auto bufferInfo = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bufferInfo.size = size;
        bufferInfo.usage = usage;

        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = memory;
        allocationInfo.flags = flags;
        check(vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &handle, &allocation,
                              nullptr), "Allocate mesh buffer");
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

struct Mesh {
    Buffer geometry;
    VkDeviceSize indexOffset;
    uint32_t vertexCount;
    uint32_t indexCount;
};

VkFormat chooseDepthFormat(VkPhysicalDevice device) {
    for (const VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(device, format, &properties);
        if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            return format;
        }
    }
    throw std::runtime_error("No supported Vulkan depth attachment format");
}

constexpr VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
constexpr VkImageLayout depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

class DepthTarget {
public:
    DepthTarget(const Context& context, VkExtent2D extent, VkFormat format) : DepthTarget(context) {
        auto imageInfo = info<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.format = format;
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
        viewInfo.format = format;
        viewInfo.subresourceRange = depthRange;
        check(context.vk.vkCreateImageView(context.device, &viewInfo, nullptr, &view),
              "Create depth image view");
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
        : window(targetWindow), context(window), depthFormat(chooseDepthFormat(context.physicalDevice)) {}

    ~Impl() {
        context.vk.vkDeviceWaitIdle(context.device);
        for (const auto& frame : frames) {
            context.vk.vkDestroyFence(context.device, frame.complete, nullptr);
            context.vk.vkDestroySemaphore(context.device, frame.imageAvailable, nullptr);
        }
        context.vk.vkDestroyFence(context.device, uploadComplete, nullptr);
        context.vk.vkDestroyCommandPool(context.device, commandPool, nullptr);
    }

    void initialize() {
        auto poolInfo = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = context.families.graphics;
        check(context.vk.vkCreateCommandPool(context.device, &poolInfo, nullptr, &commandPool),
              "Create graphics command pool");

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

        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        for (std::size_t index = 0; index < frames.size(); ++index) {
            auto& frame = frames[index];
            frame.commands = commands[index];
            check(context.vk.vkCreateFence(context.device, &fenceInfo, nullptr, &frame.complete),
                  "Create frame fence");
            check(context.vk.vkCreateSemaphore(context.device, &semaphoreInfo, nullptr,
                                               &frame.imageAvailable), "Create acquire semaphore");
        }
    }

    void upload(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
        const auto& vk = context.vk;
        // Vertex contains six 32-bit floats, so the index region starts on a 4-byte boundary.
        static_assert(sizeof(Vertex) % sizeof(uint32_t) == 0);
        const VkDeviceSize indexOffset = vertices.size_bytes();
        const VkDeviceSize byteSize = indexOffset + indices.size_bytes();
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        if (!indices.empty()) {
            usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
        }
        Buffer staging(context, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO,
                       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        Buffer gpu(context, byteSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        check(vmaCopyMemoryToAllocation(context.allocator, vertices.data(), staging.allocation,
                                        0, indexOffset), "Stage mesh vertices");
        if (!indices.empty()) {
            check(vmaCopyMemoryToAllocation(context.allocator, indices.data(), staging.allocation,
                                            indexOffset, indices.size_bytes()), "Stage mesh indices");
        }

        beginCommands(context, uploadCommands);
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
            return false;
        }
        decltype(depthTargets) replacementDepth;
        for (auto& depth : replacementDepth) {
            depth = std::make_unique<DepthTarget>(context, replacement->extent, depthFormat);
        }
        if (!pipeline || swapchain->format != replacement->format) {
            pipeline = std::make_unique<ColorPipeline>(context, replacement->format, depthFormat);
        }
        swapchain = std::move(replacement);
        depthTargets = std::move(replacementDepth);
        swapchainDirty = false;
        return true;
    }

    void record(VkCommandBuffer commands, const SwapchainImage& image, const DepthTarget& depthTarget,
                const Camera& camera, std::span<const MeshDraw> draws) const {
        const auto& vk = context.vk;
        beginCommands(context, commands);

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
        color.clearValue.color = {{0.012f, 0.018f, 0.032f, 1.0f}};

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

        const Mat4 viewProjection = Mat4::perspective(camera.verticalFov, viewport.width / viewport.height,
                                                       camera.nearPlane, camera.farPlane) * camera.view;
        for (const auto& draw : draws) {
            const auto& mesh = meshes.at(draw.mesh.index_);
            const Mat4 transform = viewProjection * draw.model;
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
        vk.vkCmdEndRendering(commands);

        barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.dstAccessMask = VK_ACCESS_2_NONE;
        barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vk.vkCmdPipelineBarrier2(commands, &dependency);
        check(vk.vkEndCommandBuffer(commands), "End frame command buffer");
    }

    void draw(const Camera& camera, std::span<const MeshDraw> draws) {
        if (swapchainDirty && !rebuildSwapchain()) {
            return;
        }

        const auto& vk = context.vk;
        auto& frame = frames[frameIndex];
        check(vk.vkWaitForFences(context.device, 1, &frame.complete, VK_TRUE, UINT64_MAX),
              "Wait for frame fence");

        uint32_t imageIndex = 0;
        const VkResult acquire = vk.vkAcquireNextImageKHR(context.device, swapchain->handle,
            acquireTimeoutNs, frame.imageAvailable, VK_NULL_HANDLE, &imageIndex);
        if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
            swapchainDirty = true;
            return;
        }
        if (acquire == VK_TIMEOUT || acquire == VK_NOT_READY) {
            return;
        }
        if (acquire != VK_SUBOPTIMAL_KHR) {
            check(acquire, "Acquire swapchain image");
        }

        const auto& image = swapchain->images.at(imageIndex);
        record(frame.commands, image, *depthTargets[frameIndex], camera, draws);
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
    }

    const Window& window;
    Context context;
    const VkFormat depthFormat;
    std::unique_ptr<Swapchain> swapchain;
    std::array<std::unique_ptr<DepthTarget>, framesInFlight> depthTargets;
    std::unique_ptr<ColorPipeline> pipeline;
    std::vector<Mesh> meshes;
    VkCommandPool commandPool{};
    VkCommandBuffer uploadCommands{};
    VkFence uploadComplete{};
    std::array<Frame, framesInFlight> frames{};
    std::size_t frameIndex{};
    bool swapchainDirty{true};
};

Renderer::Renderer(const Window& window) : impl_(std::make_unique<Impl>(window)) {
    impl_->initialize();
}

Renderer::~Renderer() = default;

MeshHandle Renderer::createMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
    const auto elementCount = indices.empty() ? vertices.size() : indices.size();
    constexpr auto maxCount = std::numeric_limits<uint32_t>::max();
    if (vertices.empty() || vertices.size() > maxCount || elementCount > maxCount ||
        elementCount % 3 != 0) {
        throw std::invalid_argument("A mesh must contain one or more complete triangles");
    }
    if (std::ranges::any_of(indices, [vertices](uint32_t index) { return index >= vertices.size(); })) {
        throw std::invalid_argument("Mesh index exceeds the vertex count");
    }
    const MeshHandle handle(this, impl_->meshes.size());
    impl_->upload(vertices, indices);
    return handle;
}

void Renderer::draw(const Camera& camera, std::span<const MeshDraw> draws) {
    for (const auto& draw : draws) {
        if (draw.mesh.owner_ != this) {
            throw std::invalid_argument("Mesh belongs to a different renderer");
        }
    }
    impl_->draw(camera, draws);
}

void Renderer::resize() {
    impl_->swapchainDirty = true;
}

}
