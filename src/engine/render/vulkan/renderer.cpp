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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <tuple>
#include <utility>

namespace diver {
namespace {

using namespace vulkan;

constexpr std::size_t framesInFlight = 2;
constexpr uint32_t queriesPerFrame = 3;
constexpr VkExtent2D shadowExtent{2048, 2048};
constexpr VkFormat hdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr uint64_t acquireTimeoutNs = 100'000'000;
using Clock = std::chrono::steady_clock;
std::atomic<uint64_t> nextRendererId{1};

double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

DrawConstants makeDrawConstants(const MeshDraw& draw) {
    const auto& model = draw.model;
    DrawConstants constants{model, {}};
    for (std::size_t column = 0; column < 3; ++column) {
        // Pack the RGB multiplier into the unused components of the normal matrix columns.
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
    float positionAndRangeSquared[4];
    float colorAndOuterCone[4];
    float directionAndInnerCone[4];
    float axisAndHalfLength[4];
    float probe[4];
};

// Matches the std140 scene block in both stages.
struct alignas(16) SceneUniforms {
    Mat4 viewProjection;
    float directionAndAmbient[4];
    float eyeAndFogDensity[4];
    float fogColor[4];
    float directionalColor[4];
    GpuLocalLight localLights[maxLocalLights];
    Mat4 shadowViewProjection;
    int32_t renderOptions[4];
    uint32_t probeBounceMask;
    uint32_t probeReflectionMask;
    uint32_t localLightCount;
    uint32_t lightPadding;
    float probeMinimum[4];
    float probeMaximum[4];
    float probeFloor[4];
    float probeWalls[4];
    float probeCeiling[4];
};

static_assert(maxLocalLights == 7);
static_assert(sizeof(GpuLocalLight) == 80);
static_assert(offsetof(SceneUniforms, localLights) == 128);
static_assert(offsetof(SceneUniforms, shadowViewProjection) == 688);
static_assert(offsetof(SceneUniforms, probeBounceMask) == 768);
static_assert(sizeof(SceneUniforms) == 864);

struct CompositeConstants {
    float projection[4];
    float effects[4];
    float shadowTint[4];
    float highlightTint[4];
    int32_t options[4];
};

struct BloomConstants {
    float blurAxis[2];
    float exposure;
    int32_t prefilter;
};

static_assert(sizeof(CompositeConstants) == 80 && sizeof(BloomConstants) == 16);

SceneUniforms makeSceneUniforms(const Camera& camera, const Mat4& projection, const DirectionalLight& light,
                                const std::array<LocalLight, maxLocalLights>& localLights,
                                const Atmosphere& atmosphere) {
    SceneUniforms uniforms{};
    uniforms.renderOptions[0] = -1;
    uniforms.renderOptions[1] = static_cast<int32_t>(atmosphere.view);
    uniforms.renderOptions[2] = atmosphere.post.filmic || atmosphere.post.bloom > 0.0f ||
                                atmosphere.post.exposureEV != 0.0f;
    const auto& probe = atmosphere.interior;
    uniforms.renderOptions[3] = probe.enabled;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (!(probe.maximum[axis] - probe.minimum[axis] > 0.002f)) uniforms.renderOptions[3] = 0;
    }
    std::ranges::copy(probe.minimum, uniforms.probeMinimum);
    std::ranges::copy(probe.maximum, uniforms.probeMaximum);
    std::ranges::copy(probe.floor, uniforms.probeFloor);
    std::ranges::copy(probe.walls, uniforms.probeWalls);
    std::ranges::copy(probe.ceiling, uniforms.probeCeiling);
    uniforms.viewProjection = projection * camera.view;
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
        uniforms.fogColor[axis] = atmosphere.color[axis];
    }
    uniforms.eyeAndFogDensity[3] = std::max(atmosphere.density, 0.0f);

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
        const uint32_t index = uniforms.localLightCount++;
        const uint32_t bit = 1u << index;
        auto& gpu = uniforms.localLights[index];
        std::copy(local.position.begin(), local.position.end(), gpu.positionAndRangeSquared);
        const float halfLength = std::hypot(local.halfExtent[0], local.halfExtent[1], local.halfExtent[2]);
        gpu.axisAndHalfLength[3] = halfLength;
        gpu.probe[0] = 0.13f * std::max(local.bounce, 0.0f);
        gpu.probe[1] = std::min(halfLength / 0.001f, 1.0f);
        if (local.bounce > 0.0f) uniforms.probeBounceMask |= bit;
        if (halfLength > 0.0f) uniforms.probeReflectionMask |= bit;
        gpu.positionAndRangeSquared[3] = local.range * local.range;
        gpu.colorAndOuterCone[3] = spotlight ? std::min(local.outerConeCos, 0.999f) : -1.0f;
        gpu.directionAndInnerCone[3] = std::clamp(local.innerConeCos,
                                                  gpu.colorAndOuterCone[3] + 0.001f, 1.0f);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            gpu.colorAndOuterCone[axis] = local.color[axis] * local.intensity;
            if (halfLength > 0.0f) gpu.axisAndHalfLength[axis] = local.halfExtent[axis] / halfLength;
            if (spotlight) {
                gpu.directionAndInnerCone[axis] = local.direction[axis] / directionLength;
            }
        }
        constexpr float shadowNear = 0.08f;
        const float cone = gpu.colorAndOuterCone[3];
        if (uniforms.renderOptions[0] == -1 && local.castsShadow && cone > 0.0f &&
            local.range > shadowNear && std::isfinite(local.range)) {
            const auto& d = gpu.directionAndInnerCone;
            const float yaw = std::atan2(d[0], -d[2]);
            const float pitch = std::atan2(-d[1], std::hypot(d[0], d[2]));
            const auto& p = local.position;
            uniforms.shadowViewProjection = Mat4::perspective(2.0f * std::acos(cone), 1.0f,
                shadowNear, local.range) * Mat4::rotationX(pitch) * Mat4::rotationY(yaw) *
                Mat4::translation(-p[0], -p[1], -p[2]);
            uniforms.renderOptions[0] = static_cast<int32_t>(index);
        }
    }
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

constexpr uint32_t materialMapCount = 5;

struct GpuTexture {
    explicit GpuTexture(const Context& owner) : context(owner) {}
    GpuTexture(const GpuTexture&) = delete;
    GpuTexture& operator=(const GpuTexture&) = delete;
    ~GpuTexture() {
        context.vk.vkDestroyImageView(context.device, view, nullptr);
        if (image) vmaDestroyImage(context.allocator, image, allocation);
    }
    const Context& context;
    VkImage image{};
    VmaAllocation allocation{};
    VkImageView view{};
    VkSampler sampler{};
    VkDeviceSize bytes{};
};

struct GpuMaterial {
    std::unique_ptr<Buffer> parameters;
    VkDescriptorSet set;
    std::size_t pool;
};

struct alignas(16) MaterialUniforms {
    float factors[4];
    float emissive[4];
    uint32_t flags[4];
};
static_assert(sizeof(MaterialUniforms) == 48);

struct Frame {
    VkCommandBuffer commands{};
    VkSemaphore imageAvailable{};
    VkFence complete{};
    std::unique_ptr<Buffer> sceneUniforms;
    std::unique_ptr<Buffer> objectBuffer;
    VkDeviceSize objectCapacity{};
    VkDescriptorSet sceneSet{};
    bool hasTimestamps{};
    bool hadShadowPass{};
    bool shadowInitialized{};
};

struct Bounds {
    std::array<float, 3> minimum, maximum;
};

uint32_t directLightMask(const Bounds& bounds, const Mat4& model, const SceneUniforms& uniforms) {
    if (uniforms.localLightCount == 0) return 0;

    // Transform the local box into a conservative world-space box, including nonuniform scales.
    std::array<float, 3> center{model.columns[3][0], model.columns[3][1], model.columns[3][2]};
    std::array<float, 3> extent{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const float halfSize = (bounds.maximum[axis] - bounds.minimum[axis]) * 0.5f;
        const float midpoint = bounds.minimum[axis] + halfSize;
        for (std::size_t row = 0; row < 3; ++row) {
            center[row] += model.columns[axis][row] * midpoint;
            extent[row] += std::abs(model.columns[axis][row]) * halfSize;
        }
    }
    for (std::size_t row = 0; row < 3; ++row) {
        // Leave room for differences between CPU transforms and interpolated GPU positions.
        extent[row] += 0.0001f * std::max(1.0f, std::abs(center[row]) + extent[row]);
    }
    const float radius = std::sqrt(extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2]);

    uint32_t mask = 0;
    for (uint32_t i = 0; i < uniforms.localLightCount; ++i) {
        const auto& light = uniforms.localLights[i];
        float nearestSquared = 0.0f, centerSquared = 0.0f, axial = 0.0f;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float delta = center[axis] - light.positionAndRangeSquared[axis];
            const float nearest = std::max(std::abs(delta) - extent[axis], 0.0f);
            nearestSquared += nearest * nearest;
            centerSquared += delta * delta;
            axial += delta * light.directionAndInnerCone[axis];
        }
        if (nearestSquared > light.positionAndRangeSquared[3]) continue;

        const float outer = light.colorAndOuterCone[3];
        if (outer > 0.0f) {
            // Cull only if a plane tangent to the cone also separates the enclosing sphere.
            const float radial = std::sqrt(std::max(0.0f, centerSquared - axial * axial));
            const float sinOuter = std::sqrt(1.0f - outer * outer);
            const float tolerance = 0.0001f * (radial + std::abs(axial));
            if (radial * outer - axial * sinOuter > radius + tolerance) continue;
        }
        mask |= 1u << i;
    }
    return mask;
}

Bounds meshBounds(std::span<const Vertex> vertices) {
    const auto& p = vertices.front().position;
    Bounds bounds{{p[0], p[1], p[2]}, {p[0], p[1], p[2]}};
    for (const auto& vertex : vertices) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            bounds.minimum[axis] = std::min(bounds.minimum[axis], vertex.position[axis]);
            bounds.maximum[axis] = std::max(bounds.maximum[axis], vertex.position[axis]);
        }
    }
    return bounds;
}

bool intersectsFrustum(const Mat4& clip, const Bounds& bounds) {
    // Each Vulkan clip plane is linear in the local box, so its extreme point is a corner.
    const auto outside = [&](unsigned component, float sign, bool addW) {
        float distance = 0;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float coefficient = sign * clip.columns[axis][component] +
                                      (addW ? clip.columns[axis][3] : 0.0f);
            distance += coefficient * (coefficient < 0 ? bounds.minimum[axis] : bounds.maximum[axis]);
        }
        distance += sign * clip.columns[3][component] + (addW ? clip.columns[3][3] : 0.0f);
        return distance < -0.0001f;
    };
    return !(outside(0, 1, true) || outside(0, -1, true) || outside(1, 1, true) ||
             outside(1, -1, true) || outside(2, 1, false) || outside(2, -1, true));
}

struct Mesh {
    Buffer geometry;
    VkDeviceSize indexOffset;
    uint32_t vertexCount;
    uint32_t indexCount;
    Bounds bounds;
};

struct Batch {
    std::size_t mesh, material;
    uint32_t firstInstance, instances;
};

constexpr VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
constexpr VkImageSubresourceRange colorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
constexpr VkImageLayout depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

VkSampleCountFlagBits framebufferSamples(const Context& context, VkFormat color) {
    const auto supported = [&](VkFormat format, VkImageUsageFlags usage) {
        VkImageFormatProperties properties{};
        const auto result = vkGetPhysicalDeviceImageFormatProperties(context.physicalDevice, format,
            VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0, &properties);
        return result == VK_SUCCESS ? properties.sampleCounts : VkSampleCountFlags{0};
    };
    const auto counts = supported(color, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &
                        supported(context.depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    if (counts & VK_SAMPLE_COUNT_4_BIT) return VK_SAMPLE_COUNT_4_BIT;
    if (counts & VK_SAMPLE_COUNT_2_BIT) return VK_SAMPLE_COUNT_2_BIT;
    return VK_SAMPLE_COUNT_1_BIT;
}

class RenderTarget {
public:
    RenderTarget(const Context& context, VkExtent2D extent, const std::string& label,
                 VkFormat format, VkImageUsageFlags usage, VkImageSubresourceRange range,
                 VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT)
        : RenderTarget(context) {
        auto imageInfo = info<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.format = format;
        imageInfo.extent = {extent.width, extent.height, 1};
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.samples = samples;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.usage = usage;
        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        check(vmaCreateImage(context.allocator, &imageInfo, &allocationInfo,
                             &image, &allocation_, nullptr), "Allocate render target image");

        auto viewInfo = info<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange = range;
        check(context.vk.vkCreateImageView(context.device, &viewInfo, nullptr, &view),
              "Create render target image view");
        context.name(VK_OBJECT_TYPE_IMAGE, image, label.c_str());
        context.name(VK_OBJECT_TYPE_IMAGE_VIEW, view, (label + " view").c_str());
    }

    ~RenderTarget() {
        context_.vk.vkDestroyImageView(context_.device, view, nullptr);
        if (image) {
            vmaDestroyImage(context_.allocator, image, allocation_);
        }
    }

    RenderTarget(const RenderTarget&) = delete;
    RenderTarget& operator=(const RenderTarget&) = delete;

    VkImage image{};
    VkImageView view{};

private:
    explicit RenderTarget(const Context& context) : context_(context) {}
    const Context& context_;
    VmaAllocation allocation_{};
};

struct FrameTargets {
    std::unique_ptr<RenderTarget> color, depth, msaaColor, msaaDepth;
    std::array<std::unique_ptr<RenderTarget>, 2> bloom;
};

struct ScreenDescriptors {
    std::array<VkDescriptorSet, 3> bloomSources{}; // Scene, first bloom image, second bloom image.
    VkDescriptorSet composite{};
};

constexpr VkPipelineStageFlags2 colorStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
constexpr VkAccessFlags2 colorWrite = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
constexpr VkAccessFlags2 depthWrite = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
constexpr VkImageLayout colorLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout sampledLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

VkImageMemoryBarrier2 attachmentBarrier(VkImage image, VkImageSubresourceRange range,
                                        bool forSampling, bool depthResolve = false) {
    const bool depth = range.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT;
    const auto stages = depth ? depthStages | (depthResolve ? colorStage : 0) : colorStage;
    const auto writes = depth ? depthWrite | (depthResolve ? colorWrite : 0) : colorWrite;
    const auto layout = depth ? depthLayout : colorLayout;
    auto barrier = info<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = range;
    if (forSampling) {
        barrier.srcStageMask = stages;
        barrier.srcAccessMask = writes;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = layout;
        barrier.newLayout = sampledLayout;
    } else {
        barrier.dstStageMask = stages;
        barrier.dstAccessMask = writes | (depth ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT :
                                                   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = layout;
    }
    return barrier;
}

void imageBarriers(const Context& context, VkCommandBuffer commands,
                   std::span<const VkImageMemoryBarrier2> barriers) {
    auto dependency = info<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dependency.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
    dependency.pImageMemoryBarriers = barriers.data();
    context.vk.vkCmdPipelineBarrier2(commands, &dependency);
}

void setViewport(const Context& context, VkCommandBuffer commands, VkRect2D area) {
    const VkViewport viewport{0, 0, static_cast<float>(area.extent.width),
                              static_cast<float>(area.extent.height), 0, 1};
    context.vk.vkCmdSetViewport(commands, 0, 1, &viewport);
    context.vk.vkCmdSetScissor(commands, 0, 1, &area);
}

VkExtent2D bloomExtent(VkExtent2D extent) {
    return {(extent.width + 3) / 4, (extent.height + 3) / 4};
}

void beginCommands(const Context& context, VkCommandBuffer commands) {
    check(context.vk.vkResetCommandBuffer(commands, 0), "Reset command buffer");
    auto beginInfo = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(context.vk.vkBeginCommandBuffer(commands, &beginInfo), "Begin command buffer");
}

}

struct Renderer::Impl {
    Impl(const Window& targetWindow, bool syncToDisplay)
        : window(targetWindow), vsync(syncToDisplay), context(window) {}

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
        context.vk.vkDestroyQueryPool(context.device, timestampPool, nullptr);
        pipeline.reset();
        shadowPipeline.reset();
        bloomPipeline.reset();
        compositePipeline.reset();
        context.vk.vkDestroyDescriptorPool(context.device, screenPool, nullptr);
        context.vk.vkDestroyDescriptorSetLayout(context.device, bloomLayout, nullptr);
        context.vk.vkDestroyDescriptorSetLayout(context.device, compositeLayout, nullptr);
        context.vk.vkDestroySampler(context.device, screenSampler, nullptr);
        for (const auto& pool : materialPools) {
            context.vk.vkDestroyDescriptorPool(context.device, pool.handle, nullptr);
        }
        context.vk.vkDestroyDescriptorSetLayout(context.device, materialLayout, nullptr);
        for (const auto& entry : samplers) {
            context.vk.vkDestroySampler(context.device, entry.second, nullptr);
        }
        context.vk.vkDestroyDescriptorPool(context.device, scenePool, nullptr);
        context.vk.vkDestroySampler(context.device, shadowSampler, nullptr);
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
        pipelineInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        auto& rendering = pipelineInfo.PipelineRenderingCreateInfo;
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &format;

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

    void initializeScreenPasses() {
        const auto& vk = context.vk;
        auto sampler = info<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
        sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vk.vkCreateSampler(context.device, &sampler, nullptr, &screenSampler), "Create HDR sampler");

        const VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
        auto layout = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        layout.pBindings = bindings;
        layout.bindingCount = 1;
        check(vk.vkCreateDescriptorSetLayout(context.device, &layout, nullptr, &bloomLayout),
              "Create bloom descriptor layout");
        layout.bindingCount = static_cast<uint32_t>(std::size(bindings));
        check(vk.vkCreateDescriptorSetLayout(context.device, &layout, nullptr, &compositeLayout),
              "Create composite descriptor layout");

        const VkDescriptorPoolSize sizes{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 * framesInFlight};
        auto pool = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pool.maxSets = 4 * framesInFlight;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &sizes;
        check(vk.vkCreateDescriptorPool(context.device, &pool, nullptr, &screenPool), "Create screen descriptor pool");
        for (auto& frame : screenDescriptors) {
            const VkDescriptorSetLayout layouts[]{bloomLayout, bloomLayout, bloomLayout, compositeLayout};
            VkDescriptorSet sets[std::size(layouts)]{};
            auto allocate = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
            allocate.descriptorPool = screenPool;
            allocate.descriptorSetCount = static_cast<uint32_t>(std::size(layouts));
            allocate.pSetLayouts = layouts;
            check(vk.vkAllocateDescriptorSets(context.device, &allocate, sets), "Allocate fullscreen descriptor sets");
            std::copy_n(sets, frame.bloomSources.size(), frame.bloomSources.begin());
            frame.composite = sets[3];
        }
        bloomPipeline = std::make_unique<ScreenPipeline>(context, ScreenPass::Bloom, hdrFormat,
                                                         bloomLayout, static_cast<uint32_t>(sizeof(BloomConstants)));
    }

    void updateScreenDescriptors(std::size_t index, const FrameTargets& targets) const {
        const auto& sets = screenDescriptors[index];
        const VkDescriptorImageInfo color{screenSampler, targets.color->view, sampledLayout};
        const VkDescriptorImageInfo depth{shadowSampler, targets.depth->view, sampledLayout};
        const VkDescriptorImageInfo bloom0{screenSampler, targets.bloom[0]->view, sampledLayout};
        const VkDescriptorImageInfo bloom1{screenSampler, targets.bloom[1]->view, sampledLayout};
        const auto write = [](VkDescriptorSet set, uint32_t binding, const VkDescriptorImageInfo& image) {
            auto descriptor = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            descriptor.dstSet = set;
            descriptor.dstBinding = binding;
            descriptor.descriptorCount = 1;
            descriptor.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            descriptor.pImageInfo = &image;
            return descriptor;
        };
        const VkWriteDescriptorSet writes[]{
            write(sets.bloomSources[0], 0, color), write(sets.bloomSources[1], 0, bloom0),
            write(sets.bloomSources[2], 0, bloom1), write(sets.composite, 0, color),
            write(sets.composite, 1, depth), write(sets.composite, 2, bloom0)};
        context.vk.vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(std::size(writes)), writes, 0, nullptr);
    }

    void initializeSceneUniforms() {
        const auto& vk = context.vk;
        auto sampler = info<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vk.vkCreateSampler(context.device, &sampler, nullptr, &shadowSampler),
              "Create spotlight shadow sampler");
        const VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
        auto layoutInfo = info<VkDescriptorSetLayoutCreateInfo>(
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        layoutInfo.bindingCount = static_cast<uint32_t>(std::size(bindings));
        layoutInfo.pBindings = bindings;
        check(vk.vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr, &sceneLayout),
              "Create scene descriptor layout");

        const VkDescriptorPoolSize sizes[]{
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, framesInFlight},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, framesInFlight},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, framesInFlight}};
        auto poolInfo = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        poolInfo.maxSets = framesInFlight;
        poolInfo.poolSizeCount = static_cast<uint32_t>(std::size(sizes));
        poolInfo.pPoolSizes = sizes;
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
            const std::string label = "Frame " + std::to_string(index);
            shadowTargets[index] = std::make_unique<RenderTarget>(context, shadowExtent,
                label + " spotlight shadow map", context.depthFormat,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, depthRange);
            frame.sceneUniforms = std::make_unique<Buffer>(context, (label + " scene uniforms").c_str(),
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
            const VkDescriptorImageInfo shadow{shadowSampler, shadowTargets[index]->view,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            write.dstBinding = 2;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pBufferInfo = nullptr;
            write.pImageInfo = &shadow;
            vk.vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
        }
    }

    void initialize() {
        initializeSceneUniforms();
        initializeScreenPasses();
        shadowPipeline = std::make_unique<ScenePipeline>(context, VK_FORMAT_UNDEFINED,
            context.depthFormat, sceneLayout, VK_NULL_HANDLE);
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.physicalDevice, &properties);
        maxObjectBytes = properties.limits.maxStorageBufferRange;
        timestampPeriod = properties.limits.timestampPeriod;
        uint32_t queueCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(context.physicalDevice, &queueCount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(queueCount);
        vkGetPhysicalDeviceQueueFamilyProperties(context.physicalDevice, &queueCount, queues.data());
        const auto bits = queues.at(context.families.graphics).timestampValidBits;
        if (bits) {
            timestampMask = UINT64_MAX >> (64 - bits);
            auto queries = info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
            queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
            queries.queryCount = queriesPerFrame * framesInFlight;
            check(context.vk.vkCreateQueryPool(context.device, &queries, nullptr, &timestampPool),
                  "Create frame timestamp queries");
            context.name(VK_OBJECT_TYPE_QUERY_POOL, timestampPool, "Frame timing queries");
        }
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
        context.name(VK_OBJECT_TYPE_COMMAND_BUFFER, uploadCommands, "Resource upload commands");
        context.name(VK_OBJECT_TYPE_FENCE, uploadComplete, "Resource upload complete");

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

    void initializeMaterialLayout();
    std::size_t uploadTexture(const TextureData& texture);
    VkSampler samplerFor(const SamplerData& data);
    std::size_t createMaterial(const MaterialData& material,
                               const std::array<std::optional<std::size_t>, materialMapCount>& indices);

    void destroyMaterial(std::size_t index) noexcept {
        const auto& material = *materials[index];
        auto& pool = materialPools[material.pool];
        if (context.vk.vkFreeDescriptorSets(context.device, pool.handle, 1, &material.set) == VK_SUCCESS) {
            --pool.used;
        }
        materials[index].reset();
    }

    void destroyResources(const RetiredResources& retired) noexcept {
        for (const auto index : retired.materials) destroyMaterial(index);
        for (const auto index : retired.meshes) meshes[index].reset();
        for (const auto index : retired.textures) {
            textureBytes -= textures[index]->bytes;
            textures[index].reset();
        }
    }

    struct ResourceBatch {
        std::size_t meshes, textures;
        VkDeviceSize textureBytes;
        UploadStats stats;
        std::vector<Buffer> staging;
    };

    VkBuffer beginUpload(Buffer& staging) {
        const auto source = staging.handle;
        if (!resourceBatch || resourceBatch->staging.empty()) {
            beginCommands(context, uploadCommands);
            context.beginLabel(uploadCommands, "Resource transfers");
        }
        if (resourceBatch) resourceBatch->staging.push_back(std::move(staging));
        return source;
    }

    void upload(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
        const auto start = Clock::now();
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

        const auto source = beginUpload(staging);
        const VkBufferCopy region{0, 0, byteSize};
        vk.vkCmdCopyBuffer(uploadCommands, source, gpu.handle, 1, &region);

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
        if (!resourceBatch) finishUpload();

        meshes.push_back(Mesh{std::move(gpu), indexOffset, static_cast<uint32_t>(vertices.size()),
                              static_cast<uint32_t>(indices.size()), meshBounds(vertices)});
        uploads.bytes += static_cast<std::size_t>(byteSize);
        uploads.transferMs += elapsedMs(start);
    }

    void finishUpload() {
        const auto& vk = context.vk;
        context.endLabel(uploadCommands);
        check(vk.vkEndCommandBuffer(uploadCommands), "End upload command buffer");

        auto commandInfo = info<VkCommandBufferSubmitInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO);
        commandInfo.commandBuffer = uploadCommands;
        auto submission = info<VkSubmitInfo2>(VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
        submission.commandBufferInfoCount = 1;
        submission.pCommandBufferInfos = &commandInfo;
        check(vk.vkResetFences(context.device, 1, &uploadComplete), "Reset upload fence");
        check(vk.vkQueueSubmit2(context.graphicsQueue, 1, &submission, uploadComplete),
              "Submit resource upload");
        check(vk.vkWaitForFences(context.device, 1, &uploadComplete, VK_TRUE, UINT64_MAX),
              "Wait for resource upload");
        ++uploads.submissions;
    }

    bool rebuildSwapchain() {
        const VkSwapchainKHR previous = swapchain ? swapchain->handle : VK_NULL_HANDLE;
        if (previous) {
            check(context.vk.vkDeviceWaitIdle(context.device), "Wait before replacing swapchain");
        }
        auto replacement = std::make_unique<Swapchain>(context, window, previous, vsync);
        if (!replacement->handle) {
            // vkCreateSwapchainKHR can retire the old handle even when creation fails.
            swapchain.reset();
            return false;
        }
        decltype(frameTargets) replacementTargets;
        const auto replacementSamples = framebufferSamples(context, hdrFormat);
        constexpr auto colorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        constexpr auto depthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        for (std::size_t index = 0; index < replacementTargets.size(); ++index) {
            const std::string label = "Frame " + std::to_string(index);
            auto& targets = replacementTargets[index];
            targets.color = std::make_unique<RenderTarget>(context, replacement->extent,
                label + " linear HDR color", hdrFormat, colorUsage, colorRange);
            targets.depth = std::make_unique<RenderTarget>(context, replacement->extent,
                label + " resolved scene depth", context.depthFormat, depthUsage, depthRange);
            if (replacementSamples != VK_SAMPLE_COUNT_1_BIT) {
                targets.msaaColor = std::make_unique<RenderTarget>(context, replacement->extent,
                    label + " multisample HDR color", hdrFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                    colorRange, replacementSamples);
                targets.msaaDepth = std::make_unique<RenderTarget>(context, replacement->extent,
                    label + " multisample scene depth", context.depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                    depthRange, replacementSamples);
            }
            for (std::size_t i = 0; i < targets.bloom.size(); ++i) {
                targets.bloom[i] = std::make_unique<RenderTarget>(context, bloomExtent(replacement->extent),
                    label + " bloom " + std::to_string(i), hdrFormat, colorUsage, colorRange);
            }
        }
        if (!pipeline || sampleCount != replacementSamples) {
            pipeline = std::make_unique<ScenePipeline>(context, hdrFormat,
                context.depthFormat, sceneLayout, materialLayout, replacementSamples);
        }
        if (!swapchain || swapchain->format != replacement->format) {
            compositePipeline = std::make_unique<ScreenPipeline>(context, ScreenPass::Composite,
                replacement->format, compositeLayout, static_cast<uint32_t>(sizeof(CompositeConstants)));
            if (overlayContext) {
                configureOverlay(replacement->format);
            }
        }
        for (std::size_t index = 0; index < replacementTargets.size(); ++index) {
            updateScreenDescriptors(index, replacementTargets[index]);
        }
        swapchain = std::move(replacement);
        frameTargets = std::move(replacementTargets);
        sampleCount = replacementSamples;
        swapchainDirty = false;
        return true;
    }

    void prepareObjects(Frame& frame, std::span<const MeshDraw> draws, const SceneUniforms& uniforms,
                        RenderStats& stats) {
        visible.clear();
        visibleIds.clear();
        objects.clear();
        batches.clear();
        for (const auto& draw : draws) {
            const auto& mesh = *meshes[draw.mesh.index_];
            if (!intersectsFrustum(uniforms.viewProjection * draw.model, mesh.bounds)) continue;
            visible.push_back(&draw);
            visibleIds.push_back(draw.objectIndex);
            stats.triangles += (mesh.indexCount ? mesh.indexCount : mesh.vertexCount) / 3;
        }
        std::ranges::sort(visibleIds);
        stats.visibleObjects = static_cast<std::size_t>(std::ranges::unique(visibleIds).begin() - visibleIds.begin());
        stats.visibleParts = visible.size();
        const auto key = [](const MeshDraw* draw) {
            return std::tuple{draw->material.value_or(0), draw->mesh.index_, draw};
        };
        std::ranges::sort(visible, {}, key);
        std::optional<std::size_t> lastMaterial;
        for (const auto* draw : visible) {
            const auto material = draw->material.value_or(0);
            const auto mesh = draw->mesh.index_;
            if (lastMaterial != material) {
                ++stats.visibleMaterials;
                lastMaterial = material;
            }
            if (batches.empty() || batches.back().material != material || batches.back().mesh != mesh) {
                batches.push_back({mesh, material, static_cast<uint32_t>(objects.size()), 0});
            }
            ++batches.back().instances;
            auto constants = makeDrawConstants(*draw);
            if (draw->shading != Shading::Unlit && uniforms.renderOptions[1] == 0) {
                constants.lightMask = directLightMask(meshes[mesh]->bounds, draw->model, uniforms);
            }
            objects.push_back(constants);
        }
        stats.draws = batches.size();
        shadowBatches.clear();
        if (uniforms.renderOptions[0] >= 0) {
            // Inspect all submitted parts. Offscreen geometry can still occlude the light.
            visible.clear();
            for (const auto& draw : draws) {
                if (intersectsFrustum(uniforms.shadowViewProjection * draw.model,
                                      meshes[draw.mesh.index_]->bounds)) {
                    visible.push_back(&draw);
                }
            }
            std::ranges::sort(visible, {}, [](const MeshDraw* draw) { return draw->mesh.index_; });
            for (const auto* draw : visible) {
                const auto mesh = draw->mesh.index_;
                if (shadowBatches.empty() || shadowBatches.back().mesh != mesh) {
                    shadowBatches.push_back({mesh, 0, static_cast<uint32_t>(objects.size()), 0});
                }
                ++shadowBatches.back().instances;
                objects.push_back(DrawConstants{.model = draw->model, .normalColumns = {}});
            }
        }
        stats.shadowDraws = shadowBatches.size();
        const auto required = std::max<std::size_t>(objects.size(), 1) * sizeof(DrawConstants);
        if (required > maxObjectBytes) throw std::runtime_error("Visible objects exceed device storage buffer limit");
        if (required > frame.objectCapacity) {
            const auto capacity = std::min(maxObjectBytes, std::max<VkDeviceSize>(
                required, std::max<VkDeviceSize>(4096, frame.objectCapacity * 2)));
            frame.objectBuffer = std::make_unique<Buffer>(context, "Frame object transforms", capacity,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
            frame.objectCapacity = capacity;
            const VkDescriptorBufferInfo buffer{frame.objectBuffer->handle, 0, capacity};
            auto write = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            write.dstSet = frame.sceneSet;
            write.dstBinding = 1;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffer;
            context.vk.vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
        }
        if (!objects.empty()) {
            check(vmaCopyMemoryToAllocation(context.allocator, objects.data(), frame.objectBuffer->allocation,
                0, objects.size() * sizeof(DrawConstants)), "Update frame object transforms");
        }
    }

    void drawBatch(VkCommandBuffer commands, const Batch& batch) const {
        const auto& vk = context.vk;
        const auto& mesh = *meshes[batch.mesh];
        constexpr VkDeviceSize offset = 0;
        vk.vkCmdBindVertexBuffers(commands, 0, 1, &mesh.geometry.handle, &offset);
        if (mesh.indexCount > 0) {
            vk.vkCmdBindIndexBuffer(commands, mesh.geometry.handle, mesh.indexOffset, VK_INDEX_TYPE_UINT32);
            vk.vkCmdDrawIndexed(commands, mesh.indexCount, batch.instances, 0, 0, batch.firstInstance);
        } else {
            vk.vkCmdDraw(commands, mesh.vertexCount, batch.instances, 0, batch.firstInstance);
        }
    }

    void recordShadow(const Frame& frame, bool enabled) const {
        if (!enabled && frame.shadowInitialized) return;
        const auto& vk = context.vk;
        const auto commands = frame.commands;
        const auto& target = *shadowTargets[frameIndex];
        auto barrier = info<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = target.image;
        barrier.subresourceRange = depthRange;
        auto dependency = info<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        if (enabled) {
            context.beginLabel(commands, "Spotlight shadows");
            barrier.newLayout = depthLayout;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            vk.vkCmdPipelineBarrier2(commands, &dependency);

            auto depth = info<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
            depth.imageView = target.view;
            depth.imageLayout = depthLayout;
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth.clearValue.depthStencil = {1.0f, 0};
            auto rendering = info<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
            rendering.renderArea = {{0, 0}, shadowExtent};
            rendering.layerCount = 1;
            rendering.pDepthAttachment = &depth;
            vk.vkCmdBeginRendering(commands, &rendering);
            vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline->handle);
            const VkViewport viewport{0, 0, static_cast<float>(shadowExtent.width),
                                      static_cast<float>(shadowExtent.height), 0, 1};
            vk.vkCmdSetViewport(commands, 0, 1, &viewport);
            vk.vkCmdSetScissor(commands, 0, 1, &rendering.renderArea);
            vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS,
                shadowPipeline->layout(), 0, 1, &frame.sceneSet, 0, nullptr);
            for (const auto& batch : shadowBatches) drawBatch(commands, batch);
            vk.vkCmdEndRendering(commands);
            barrier.srcStageMask = barrier.dstStageMask;
            barrier.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            barrier.oldLayout = depthLayout;
        }
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        vk.vkCmdPipelineBarrier2(commands, &dependency);
        if (enabled) context.endLabel(commands);
    }

    void recordOpaque(const Frame& frame, const FrameTargets& targets, const Atmosphere& atmosphere) const {
        const auto& vk = context.vk;
        const auto commands = frame.commands;
        const bool multisampled = targets.msaaColor != nullptr;
        context.beginLabel(commands, "Opaque HDR pass");

        // Each frame slot owns these attachments. Its fence has completed before reuse.
        std::array barriers{
            attachmentBarrier(targets.color->image, colorRange, false),
            attachmentBarrier(targets.depth->image, depthRange, false, multisampled),
            VkImageMemoryBarrier2{}, VkImageMemoryBarrier2{}};
        if (multisampled) {
            barriers[2] = attachmentBarrier(targets.msaaColor->image, colorRange, false);
            barriers[3] = attachmentBarrier(targets.msaaDepth->image, depthRange, false);
        }
        imageBarriers(context, commands, std::span(barriers).first(multisampled ? 4 : 2));

        auto color = info<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        color.imageView = multisampled ? targets.msaaColor->view : targets.color->view;
        color.imageLayout = colorLayout;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = multisampled ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color = {{atmosphere.color[0], atmosphere.color[1], atmosphere.color[2], 0.0f}};

        auto depth = info<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        depth.imageView = multisampled ? targets.msaaDepth->view : targets.depth->view;
        depth.imageLayout = depthLayout;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = multisampled ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil = {1.0f, 0};
        if (multisampled) {
            color.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            color.resolveImageView = targets.color->view;
            color.resolveImageLayout = colorLayout;
            depth.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            depth.resolveImageView = targets.depth->view;
            depth.resolveImageLayout = depthLayout;
        }

        auto rendering = info<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        rendering.renderArea = {{0, 0}, swapchain->extent};
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        rendering.pDepthAttachment = &depth;
        vk.vkCmdBeginRendering(commands, &rendering);
        vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->handle);
        setViewport(context, commands, rendering.renderArea);
        vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->layout(),
                                   0, 1, &frame.sceneSet, 0, nullptr);
        VkDescriptorSet boundMaterial{};
        for (const auto& batch : batches) {
            const auto set = materials[batch.material]->set;
            if (set != boundMaterial) {
                vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->layout(),
                                           1, 1, &set, 0, nullptr);
                boundMaterial = set;
            }
            drawBatch(commands, batch);
        }
        vk.vkCmdEndRendering(commands);

        const VkImageMemoryBarrier2 ready[]{
            attachmentBarrier(targets.color->image, colorRange, true),
            attachmentBarrier(targets.depth->image, depthRange, true, multisampled)};
        imageBarriers(context, commands, ready);
        context.endLabel(commands);
    }

    void beginFullscreen(VkCommandBuffer commands, VkImageView view, VkExtent2D extent,
                         const ScreenPipeline& screen, VkDescriptorSet set) const {
        const auto& vk = context.vk;
        auto color = info<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        color.imageView = view;
        color.imageLayout = colorLayout;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        auto rendering = info<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        rendering.renderArea = {{0, 0}, extent};
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        vk.vkCmdBeginRendering(commands, &rendering);
        setViewport(context, commands, rendering.renderArea);
        vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, screen.handle);
        vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, screen.layout(),
                                   0, 1, &set, 0, nullptr);
    }

    void recordBloom(VkCommandBuffer commands, const FrameTargets& targets,
                     const ScreenDescriptors& sets, const CompositeConstants& settings) const {
        if (settings.effects[2] <= 0.0f || settings.options[2] != 0) {
            // Keep the composite descriptor valid even when its shader skips bloom.
            auto unused = attachmentBarrier(targets.bloom[0]->image, colorRange, true);
            unused.srcStageMask = unused.srcAccessMask = 0;
            unused.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            imageBarriers(context, commands, std::span(&unused, 1));
            return;
        }

        const auto& vk = context.vk;
        const auto extent = bloomExtent(swapchain->extent);
        context.beginLabel(commands, "HDR bloom");
        const BloomConstants passes[]{
            {{0, 0}, settings.effects[0], 1}, {{1, 0}, 1, 0}, {{0, 1}, 1, 0}};
        for (std::size_t i = 0; i < std::size(passes); ++i) {
            const auto& destination = *targets.bloom[i % 2];
            auto writable = attachmentBarrier(destination.image, colorRange, false);
            if (i == 2) {
                writable.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                writable.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                writable.oldLayout = sampledLayout;
            }
            imageBarriers(context, commands, std::span(&writable, 1));
            beginFullscreen(commands, destination.view, extent, *bloomPipeline, sets.bloomSources[i]);
            vk.vkCmdPushConstants(commands, bloomPipeline->layout(), VK_SHADER_STAGE_FRAGMENT_BIT,
                                  0, sizeof(BloomConstants), &passes[i]);
            vk.vkCmdDraw(commands, 3, 1, 0, 0);
            vk.vkCmdEndRendering(commands);
            const auto ready = attachmentBarrier(destination.image, colorRange, true);
            imageBarriers(context, commands, std::span(&ready, 1));
        }
        context.endLabel(commands);
    }

    void record(const Frame& frame, const SwapchainImage& image, const Atmosphere& atmosphere,
                const CompositeConstants& settings, bool shadows, ImDrawData* overlay) const {
        const auto& vk = context.vk;
        const auto commands = frame.commands;
        beginCommands(context, commands);
        const auto query = static_cast<uint32_t>(queriesPerFrame * frameIndex);
        if (timestampPool) {
            vk.vkCmdResetQueryPool(commands, timestampPool, query, queriesPerFrame);
            vk.vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestampPool, query);
        }
        recordShadow(frame, shadows);
        if (timestampPool) {
            vk.vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampPool, query + 1);
        }
        const auto& targets = frameTargets[frameIndex];
        const auto& sets = screenDescriptors[frameIndex];
        recordOpaque(frame, targets, atmosphere);
        recordBloom(commands, targets, sets, settings);

        context.beginLabel(commands, "Scene composite and overlay");
        auto present = attachmentBarrier(image.image, colorRange, false);
        // Match the acquire semaphore wait before touching the swapchain image.
        present.srcStageMask = colorStage;
        imageBarriers(context, commands, std::span(&present, 1));
        beginFullscreen(commands, image.view, swapchain->extent, *compositePipeline, sets.composite);
        vk.vkCmdPushConstants(commands, compositePipeline->layout(), VK_SHADER_STAGE_FRAGMENT_BIT,
                              0, sizeof(CompositeConstants), &settings);
        vk.vkCmdDraw(commands, 3, 1, 0, 0);
        if (overlay) {
            ImGui::SetCurrentContext(overlayContext);
            ImGui_ImplVulkan_RenderDrawData(overlay, commands);
        }
        vk.vkCmdEndRendering(commands);

        present.srcAccessMask = colorWrite;
        present.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        present.dstAccessMask = VK_ACCESS_2_NONE;
        present.oldLayout = colorLayout;
        present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        imageBarriers(context, commands, std::span(&present, 1));
        context.endLabel(commands);
        if (timestampPool) {
            vk.vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampPool, query + 2);
        }
        check(vk.vkEndCommandBuffer(commands), "End frame command buffer");
    }

    bool draw(const Camera& camera, std::span<const MeshDraw> draws, const DirectionalLight& light,
              const std::array<LocalLight, maxLocalLights>& localLights, const Atmosphere& atmosphere,
              ImDrawData* overlay, RenderStats& stats) {
        if (swapchainDirty && !rebuildSwapchain()) {
            return false;
        }

        const auto& vk = context.vk;
        auto& frame = frames[frameIndex];
        check(vk.vkWaitForFences(context.device, 1, &frame.complete, VK_TRUE, UINT64_MAX),
              "Wait for frame fence");

        const auto prepStart = Clock::now();
        for (const auto& retired : retireAfterFrame[frameIndex]) destroyResources(retired);
        retireAfterFrame[frameIndex].clear();
        if (frame.hasTimestamps) {
            uint64_t ticks[queriesPerFrame]{};
            check(vk.vkGetQueryPoolResults(context.device, timestampPool,
                static_cast<uint32_t>(queriesPerFrame * frameIndex), queriesPerFrame,
                sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "Read frame timestamps");
            const auto timeMs = [&](uint64_t end) {
                return double((end - ticks[0]) & timestampMask) * timestampPeriod / 1'000'000;
            };
            stats.gpuMs = timeMs(ticks[2]);
            if (frame.hadShadowPass) stats.shadowGpuMs = timeMs(ticks[1]);
        }
        const auto extent = swapchain->extent;
        stats.drawable = {static_cast<int>(extent.width), static_cast<int>(extent.height)};
        const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
        const bool encodeSrgb = swapchain->format == VK_FORMAT_B8G8R8A8_UNORM ||
                                swapchain->format == VK_FORMAT_R8G8B8A8_UNORM;
        const auto projection = Mat4::perspective(camera.verticalFov, aspect, camera.nearPlane, camera.farPlane);
        const auto uniforms = makeSceneUniforms(camera, projection, light, localLights, atmosphere);
        const auto& post = atmosphere.post;
        CompositeConstants settings{
            {1.0f / projection.columns[0][0], 1.0f / projection.columns[1][1],
             projection.columns[2][2], projection.columns[3][2]},
            {std::exp2(post.exposureEV), std::clamp(post.ambientOcclusion, 0.0f, 1.0f),
             std::max(0.0f, post.bloom), post.saturation}, {}, {},
            {post.filmic, encodeSrgb, static_cast<int32_t>(atmosphere.view), 0}};
        std::ranges::copy(post.shadowTint, settings.shadowTint);
        std::ranges::copy(post.highlightTint, settings.highlightTint);
        settings.shadowTint[3] = std::clamp(post.shadowContrast, 0.0f, 1.0f);
        settings.highlightTint[3] = std::clamp(post.highlightCompression, 0.0f, 1.0f);
        check(vmaCopyMemoryToAllocation(context.allocator, &uniforms, frame.sceneUniforms->allocation,
                                        0, sizeof(uniforms)), "Update frame scene uniforms");
        prepareObjects(frame, draws, uniforms, stats);
        stats.textureBytes = textureBytes;
        stats.cpuMs += elapsedMs(prepStart);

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

        const auto submitStart = Clock::now();
        const auto& image = swapchain->images.at(imageIndex);
        const bool shadows = uniforms.renderOptions[0] >= 0;
        record(frame, image, atmosphere, settings, shadows, overlay);
        auto wait = info<VkSemaphoreSubmitInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO);
        wait.semaphore = frame.imageAvailable;
        wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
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
        lastSubmittedSlot = frameIndex;
        frame.hasTimestamps = timestampPool != VK_NULL_HANDLE;
        frame.hadShadowPass = shadows;
        frame.shadowInitialized = true;
        stats.cpuMs += elapsedMs(submitStart);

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
    const bool vsync;
    const uint64_t id = nextRendererId.fetch_add(1, std::memory_order_relaxed);
    Context context;
    ImGuiContext* overlayContext{};
    std::unique_ptr<Swapchain> swapchain;
    VkSampleCountFlagBits sampleCount = VK_SAMPLE_COUNT_1_BIT;
    std::array<FrameTargets, framesInFlight> frameTargets;
    std::array<std::unique_ptr<RenderTarget>, framesInFlight> shadowTargets;
    std::unique_ptr<ScenePipeline> pipeline, shadowPipeline;
    std::unique_ptr<ScreenPipeline> bloomPipeline, compositePipeline;
    std::array<ScreenDescriptors, framesInFlight> screenDescriptors;
    VkDescriptorSetLayout bloomLayout{}, compositeLayout{};
    VkDescriptorPool screenPool{};
    VkSampler screenSampler{};
    VkSampler shadowSampler{};
    std::vector<std::optional<Mesh>> meshes;
    std::vector<std::unique_ptr<GpuTexture>> textures;
    std::vector<std::optional<GpuMaterial>> materials;
    std::vector<std::pair<SamplerData, VkSampler>> samplers;
    struct MaterialPool {
        VkDescriptorPool handle{};
        uint32_t used{};
    };
    std::vector<MaterialPool> materialPools;
    VkDescriptorSetLayout materialLayout{};
    VkDeviceSize textureBytes{};
    UploadStats uploads;
    std::optional<ResourceBatch> resourceBatch;
    VkDeviceSize maxObjectBytes{};
    VkQueryPool timestampPool{};
    uint64_t timestampMask{};
    double timestampPeriod{};
    std::vector<const MeshDraw*> visible;
    std::vector<std::size_t> visibleIds;
    std::vector<DrawConstants> objects;
    std::vector<Batch> batches;
    std::vector<Batch> shadowBatches;
    VkCommandPool commandPool{};
    VkCommandBuffer uploadCommands{};
    VkFence uploadComplete{};
    VkDescriptorSetLayout sceneLayout{};
    VkDescriptorPool scenePool{};
    std::array<Frame, framesInFlight> frames{};
    std::array<std::vector<RetiredResources>, framesInFlight> retireAfterFrame;
    std::optional<std::size_t> lastSubmittedSlot;
    std::size_t frameIndex{};
    bool swapchainDirty{true};
};

VkSampler Renderer::Impl::samplerFor(const SamplerData& data) {
    for (const auto& entry : samplers) {
        if (entry.first == data) return entry.second;
    }
    constexpr VkSamplerAddressMode modes[]{VK_SAMPLER_ADDRESS_MODE_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT};
    auto create = info<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
    create.magFilter = data.mag == TextureFilter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    create.minFilter = data.min == TextureFilter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    create.mipmapMode = data.mip == TextureFilter::Linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR :
                                                           VK_SAMPLER_MIPMAP_MODE_NEAREST;
    create.addressModeU = modes[static_cast<std::size_t>(data.u)];
    create.addressModeV = modes[static_cast<std::size_t>(data.v)];
    create.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    create.maxLod = data.useMips ? VK_LOD_CLAMP_NONE : 0.0f;
    if (data.useMips && data.min == TextureFilter::Linear && data.mag == TextureFilter::Linear &&
        context.textureAnisotropy > 1.0f) {
        create.anisotropyEnable = VK_TRUE;
        create.maxAnisotropy = context.textureAnisotropy;
    }
    samplers.emplace_back(data, VK_NULL_HANDLE);
    auto& handle = samplers.back().second;
    const auto result = context.vk.vkCreateSampler(context.device, &create, nullptr, &handle);
    if (result != VK_SUCCESS) {
        samplers.pop_back();
        check(result, "Create texture sampler");
    }
    return handle;
}

std::size_t Renderer::Impl::uploadTexture(const TextureData& texture) {
    const auto start = Clock::now();
    const auto& vk = context.vk;
    const bool srgb = texture.colorSpace == ColorSpace::Srgb;
    const auto bcFormat = srgb ? VK_FORMAT_BC1_RGB_SRGB_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    const auto rgbaFormat = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    constexpr auto usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const auto levels = static_cast<uint32_t>(std::max<std::size_t>(1, texture.mips.size()));
    const auto supports = [&](VkFormat format) {
        VkFormatProperties properties{};
        VkImageFormatProperties limits{};
        vkGetPhysicalDeviceFormatProperties(context.physicalDevice, format, &properties);
        constexpr auto required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        return (properties.optimalTilingFeatures & required) == required &&
            vkGetPhysicalDeviceImageFormatProperties(context.physicalDevice, format, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL, usage, 0, &limits) == VK_SUCCESS &&
            texture.width <= limits.maxExtent.width && texture.height <= limits.maxExtent.height &&
            levels <= limits.maxMipLevels;
    };
    const bool bc = context.textureCompressionBC && !texture.mips.empty() &&
                    !texture.mips.front().bc1.empty() && supports(bcFormat);
    const auto format = bc ? bcFormat : rgbaFormat;
    if (!bc && !supports(format)) {
        throw std::runtime_error("Device does not support the sampled texture format or dimensions");
    }

    auto gpu = std::make_unique<GpuTexture>(context);
    auto create = info<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
    create.imageType = VK_IMAGE_TYPE_2D;
    create.format = format;
    create.extent = {texture.width, texture.height, 1};
    create.mipLevels = levels;
    create.arrayLayers = 1;
    create.samples = VK_SAMPLE_COUNT_1_BIT;
    create.usage = usage;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VmaAllocationInfo allocated{};
    check(vmaCreateImage(context.allocator, &create, &allocation, &gpu->image,
                         &gpu->allocation, &allocated), "Allocate sampled texture image");
    constexpr VkDeviceSize budget = 512ull * 1024 * 1024;
    if (allocated.size > budget - textureBytes) {
        throw std::runtime_error("Resident GPU texture allocations exceed 512 MiB");
    }

    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
    auto view = info<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
    view.image = gpu->image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = range;
    check(vk.vkCreateImageView(context.device, &view, nullptr, &gpu->view), "Create texture image view");
    const auto label = "Texture " + std::to_string(textures.size());
    context.name(VK_OBJECT_TYPE_IMAGE, gpu->image, label.c_str());
    context.name(VK_OBJECT_TYPE_IMAGE_VIEW, gpu->view, label.c_str());
    gpu->sampler = samplerFor(texture.sampler);

    std::vector<VkBufferImageCopy> copies;
    std::vector<std::span<const uint8_t>> pixels;
    VkDeviceSize bytes = 0;
    for (uint32_t level = 0; level < levels; ++level) {
        const auto& data = texture.mips.empty() ? texture.rgba8 :
                           (bc ? texture.mips[level].bc1 : texture.mips[level].rgba8);
        const auto width = std::max(1u, texture.width >> level);
        const auto height = std::max(1u, texture.height >> level);
        pixels.emplace_back(data);
        copies.push_back({bytes, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1},
                          {0, 0, 0}, {width, height, 1}});
        bytes += data.size();
    }
    Buffer staging(context, "Texture staging", bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    for (uint32_t level = 0; level < levels; ++level) {
        check(vmaCopyMemoryToAllocation(context.allocator, pixels[level].data(), staging.allocation,
                                        copies[level].bufferOffset, pixels[level].size()), "Stage texture mip");
    }
    const auto source = beginUpload(staging);
    auto barrier = info<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = gpu->image;
    barrier.subresourceRange = range;
    auto dependency = info<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vk.vkCmdPipelineBarrier2(uploadCommands, &dependency);
    vk.vkCmdCopyBufferToImage(uploadCommands, source, gpu->image, barrier.newLayout,
                              levels, copies.data());
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    barrier.oldLayout = barrier.newLayout;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vk.vkCmdPipelineBarrier2(uploadCommands, &dependency);
    if (!resourceBatch) finishUpload();

    const auto index = textures.size();
    gpu->bytes = allocated.size;
    textures.push_back(std::move(gpu));
    textureBytes += allocated.size;
    uploads.bytes += static_cast<std::size_t>(bytes);
    uploads.transferMs += elapsedMs(start);
    if (index != 0) {
        std::fprintf(stderr, "%s: %ux%u, %u mip(s), %s %s, %llu allocation bytes\n",
                     label.c_str(), texture.width, texture.height, levels, bc ? "BC1" : "RGBA8",
                     srgb ? "sRGB" : "linear", static_cast<unsigned long long>(allocated.size));
    }
    return index;
}

void Renderer::Impl::initializeMaterialLayout() {
    std::array<VkDescriptorSetLayoutBinding, materialMapCount + 1> bindings{};
    for (uint32_t i = 0; i < materialMapCount; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                       VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    }
    bindings.back() = {materialMapCount, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                       VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    auto create = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    create.bindingCount = static_cast<uint32_t>(bindings.size());
    create.pBindings = bindings.data();
    check(context.vk.vkCreateDescriptorSetLayout(context.device, &create, nullptr, &materialLayout),
          "Create material descriptor layout");
    context.name(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, materialLayout, "Material descriptor layout");
    uploadTexture(TextureData{1, 1, ColorSpace::Linear, {255,255,255,255}, {}, {}});
    createMaterial({}, {});
}

std::size_t Renderer::Impl::createMaterial(const MaterialData& material,
                           const std::array<std::optional<std::size_t>, materialMapCount>& indices) {
    const auto& vk = context.vk;
    const auto index = materials.size();
    auto parameters = std::make_unique<Buffer>(context, "Material factors", sizeof(MaterialUniforms),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    const MaterialUniforms uniforms{
        {material.metallic, material.roughness, material.normalScale, material.occlusionStrength},
        {material.emissive[0], material.emissive[1], material.emissive[2], material.emissiveStrength},
        {static_cast<uint32_t>(material.shading), indices[0].has_value(), indices[1].has_value(),
         (indices[2] ? 1u : 0u) | (indices[3] ? 2u : 0u) | (indices[4] ? 4u : 0u) |
         (indices[2] && indices[2] == indices[3] ? 8u : 0u)} // Shared occlusion and metallic-roughness texture.
    };
    check(vmaCopyMemoryToAllocation(context.allocator, &uniforms, parameters->allocation, 0,
                                    sizeof(uniforms)), "Write material factors");
    std::array<VkDescriptorImageInfo, materialMapCount> images{};
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto& texture = textures.at(indices[i].value_or(0));
        if (!texture) throw std::invalid_argument("Material texture has been released");
        images[i] = {texture->sampler, texture->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }

    constexpr uint32_t chunk = 32;
    if (index == materials.capacity()) materials.reserve(index + chunk);
    const auto available = std::ranges::find_if(materialPools, [](const MaterialPool& pool) {
        return pool.used < chunk;
    });
    const auto poolIndex = static_cast<std::size_t>(available - materialPools.begin());
    if (available == materialPools.end()) {
        const VkDescriptorPoolSize sizes[]{
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, materialMapCount * chunk},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, chunk}};
        auto pool = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pool.maxSets = chunk;
        pool.poolSizeCount = 2;
        pool.pPoolSizes = sizes;
        materialPools.emplace_back();
        const auto result = vk.vkCreateDescriptorPool(context.device, &pool, nullptr, &materialPools.back().handle);
        if (result != VK_SUCCESS) {
            materialPools.pop_back();
            check(result, "Create material descriptor pool");
        }
    }
    auto allocate = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    auto& pool = materialPools[poolIndex];
    allocate.descriptorPool = pool.handle;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &materialLayout;
    VkDescriptorSet set{};
    check(vk.vkAllocateDescriptorSets(context.device, &allocate, &set), "Allocate material descriptors");
    const VkDescriptorBufferInfo factors{parameters->handle, 0, sizeof(uniforms)};
    std::array<VkWriteDescriptorSet, materialMapCount + 1> writes{};
    for (uint32_t i = 0; i < materialMapCount; ++i) {
        auto& write = writes[i];
        write = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        write.dstSet = set;
        write.dstBinding = i;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &images[i];
    }
    auto& write = writes.back();
    write = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
    write.dstSet = set;
    write.dstBinding = materialMapCount;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &factors;
    vk.vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    materials.emplace_back(GpuMaterial{std::move(parameters), set, poolIndex});
    ++pool.used;
    return index;
}

Renderer::Renderer(const Window& window, bool vsync) : impl_(std::make_unique<Impl>(window, vsync)) {
    impl_->initialize();
    impl_->initializeMaterialLayout();
}

Renderer::~Renderer() = default;

UploadStats Renderer::uploadStats() const { return impl_->uploads; }

std::string Renderer::deviceName() const {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(impl_->context.physicalDevice, &properties);
    return properties.deviceName;
}

void Renderer::beginResourceUpload() {
    impl_->resourceBatch.emplace(Impl::ResourceBatch{impl_->meshes.size(), impl_->textures.size(),
                                                   impl_->textureBytes, impl_->uploads, {}});
}

void Renderer::finishResourceUpload() {
    const auto start = Clock::now();
    if (!impl_->resourceBatch->staging.empty()) {
        impl_->finishUpload();
        impl_->uploads.transferMs += elapsedMs(start);
    }
    impl_->resourceBatch.reset();
}

void Renderer::cancelResourceUpload() noexcept {
    const auto& batch = *impl_->resourceBatch;
    impl_->context.vk.vkResetCommandBuffer(impl_->uploadCommands, 0);
    while (impl_->meshes.size() > batch.meshes) impl_->meshes.pop_back();
    while (impl_->textures.size() > batch.textures) impl_->textures.pop_back();
    impl_->textureBytes = batch.textureBytes;
    impl_->uploads = batch.stats;
    impl_->resourceBatch.reset();
}

void Renderer::destroyUnusedMaterial(std::size_t index) noexcept { impl_->destroyMaterial(index); }

void Renderer::retire(RetiredResources resources) {
    if (resources.meshes.empty() && resources.materials.empty() && resources.textures.empty()) return;
    // All resource reads are on the graphics queue. Its newest frame fence also covers earlier frames.
    if (impl_->lastSubmittedSlot) {
        impl_->retireAfterFrame[*impl_->lastSubmittedSlot].push_back(std::move(resources));
    } else {
        impl_->destroyResources(resources);
    }
}

MeshHandle Renderer::createMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
    validateMesh(vertices, indices);
    const MeshHandle handle(impl_->id, impl_->meshes.size());
    impl_->upload(vertices, indices);
    return handle;
}

bool Renderer::draw(const Camera& camera, std::span<const MeshDraw> draws,
                    const DirectionalLight& light,
                    const std::array<LocalLight, maxLocalLights>& localLights,
                    const Atmosphere& atmosphere, ImDrawData* overlay, RenderStats* stats) {
    const auto start = Clock::now();
    for (const auto& draw : draws) {
        if (draw.mesh.owner_ != impl_->id) {
            throw std::invalid_argument("Mesh belongs to a different renderer");
        }
        if (draw.mesh.index_ >= impl_->meshes.size() || !impl_->meshes[draw.mesh.index_]) {
            throw std::invalid_argument("Mesh handle is out of range");
        }
        if (draw.material && (*draw.material >= impl_->materials.size() || !impl_->materials[*draw.material])) {
            throw std::invalid_argument("Material handle is out of range");
        }
    }
    RenderStats frame;
    frame.cpuMs = elapsedMs(start);
    const bool presented = impl_->draw(camera, draws, light, localLights, atmosphere, overlay, frame);
    if (stats) *stats = frame;
    return presented;
}

void Renderer::enableOverlay() {
    impl_->enableOverlay();
}

std::size_t Renderer::createTexture(const TextureData& texture) {
    return impl_->uploadTexture(texture);
}

std::size_t Renderer::createMaterial(const MaterialData& material,
                                     const std::array<std::optional<std::size_t>, 5>& textures) {
    const auto start = Clock::now();
    const auto handle = impl_->createMaterial(material, textures);
    impl_->uploads.materialMs += elapsedMs(start);
    return handle;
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
