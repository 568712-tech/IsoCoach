#include "engine/render/vulkan/swapchain.hpp"

#include "engine/platform/window.hpp"

#include <algorithm>
#include <limits>

namespace diver::vulkan {
namespace {

VkSurfaceFormatKHR chooseFormat(const std::vector<VkSurfaceFormatKHR>& formats) {
    if (formats.empty()) {
        throw std::runtime_error("The Vulkan surface has no color formats");
    }
    if (formats.size() == 1 && formats.front().format == VK_FORMAT_UNDEFINED) {
        return {VK_FORMAT_B8G8R8A8_SRGB, formats.front().colorSpace};
    }
    for (const VkFormat preferred : {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB}) {
        const auto format = std::ranges::find_if(formats, [preferred](const auto& candidate) {
            return candidate.format == preferred &&
                   candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        });
        if (format != formats.end()) {
            return *format;
        }
    }
    return formats.front();
}

VkCompositeAlphaFlagBitsKHR chooseAlpha(VkCompositeAlphaFlagsKHR supported) {
    for (const auto mode : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
                            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
                            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR}) {
        if (supported & mode) {
            return mode;
        }
    }
    throw std::runtime_error("The Vulkan surface has no composite alpha mode");
}

}

Swapchain::Swapchain(const Context& context, const Window& window, VkSwapchainKHR previous)
    : Swapchain(context) {
    VkSurfaceCapabilitiesKHR capabilities{};
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(context.physicalDevice, context.surface,
                                                    &capabilities), "Query swapchain capabilities");

    extent = capabilities.currentExtent;
    if (extent.width == std::numeric_limits<uint32_t>::max()) {
        const auto [width, height] = window.pixelSize();
        if (width <= 0 || height <= 0) {
            return;
        }
        extent.width = std::clamp(static_cast<uint32_t>(width),
                                  capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
        extent.height = std::clamp(static_cast<uint32_t>(height),
                                   capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) {
        return;
    }

    const auto formats = enumerate<VkSurfaceFormatKHR>(
        [&context](auto* count, auto* data) {
            return vkGetPhysicalDeviceSurfaceFormatsKHR(context.physicalDevice, context.surface,
                                                         count, data);
        }, "Enumerate surface formats");
    const auto surfaceFormat = chooseFormat(formats);
    format = surfaceFormat.format;

    uint32_t imageCount = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount != 0) {
        imageCount = std::min(imageCount, capabilities.maxImageCount);
    }

    auto createInfo = info<VkSwapchainCreateInfoKHR>(VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);
    createInfo.surface = context.surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = format;
    createInfo.imageColorSpace = surfaceFormat.colorSpace;
    createInfo.imageExtent = extent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    const uint32_t queues[] = {context.families.graphics, context.families.present};
    if (queues[0] != queues[1]) {
        createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        createInfo.queueFamilyIndexCount = 2;
        createInfo.pQueueFamilyIndices = queues;
    }
    createInfo.preTransform = capabilities.currentTransform;
    createInfo.compositeAlpha = chooseAlpha(capabilities.supportedCompositeAlpha);
    createInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = previous;
    check(context.vk.vkCreateSwapchainKHR(context.device, &createInfo, nullptr, &handle),
          "Create swapchain");

    const auto handles = enumerate<VkImage>(
        [this](auto* count, auto* data) {
            return context_.vk.vkGetSwapchainImagesKHR(context_.device, handle, count, data);
        }, "Enumerate swapchain images");
    images.resize(handles.size());
    const auto semaphoreInfo = info<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
    for (std::size_t index = 0; index < handles.size(); ++index) {
        auto& image = images[index];
        image.image = handles[index];

        auto viewInfo = info<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        viewInfo.image = image.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        check(context.vk.vkCreateImageView(context.device, &viewInfo, nullptr, &image.view),
              "Create swapchain image view");
        check(context.vk.vkCreateSemaphore(context.device, &semaphoreInfo, nullptr,
                                            &image.readyToPresent), "Create present semaphore");
    }
}

Swapchain::~Swapchain() {
    for (const auto& image : images) {
        context_.vk.vkDestroySemaphore(context_.device, image.readyToPresent, nullptr);
        context_.vk.vkDestroyImageView(context_.device, image.view, nullptr);
    }
    context_.vk.vkDestroySwapchainKHR(context_.device, handle, nullptr);
}

}
