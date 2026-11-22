#include "engine/render/vulkan/context.hpp"

#include "engine/platform/window.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#if defined(_WIN32)
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif

#include <algorithm>
#include <cstring>

namespace diver::vulkan {
namespace {

#if DIVER_ENABLE_VALIDATION
constexpr const char* validationLayer = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL logValidation(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                            VkDebugUtilsMessageTypeFlagsEXT,
                                            const VkDebugUtilsMessengerCallbackDataEXT* data,
                                            void*) {
    SDL_LogMessage(SDL_LOG_CATEGORY_RENDER,
                   severity == VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT
                       ? SDL_LOG_PRIORITY_ERROR : SDL_LOG_PRIORITY_WARN,
                   "%s", data->pMessage);
    return VK_FALSE;
}
#endif

std::vector<VkExtensionProperties> deviceExtensions(VkPhysicalDevice device) {
    return enumerate<VkExtensionProperties>(
        [device](auto* count, auto* data) {
            return vkEnumerateDeviceExtensionProperties(device, nullptr, count, data);
        }, "Enumerate device extensions");
}

bool hasExtension(const std::vector<VkExtensionProperties>& extensions, const char* name) {
    return std::ranges::any_of(extensions, [name](const auto& extension) {
        return std::strcmp(extension.extensionName, name) == 0;
    });
}

std::optional<QueueFamilies> findQueues(VkPhysicalDevice device, VkSurfaceKHR surface) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> queues(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, queues.data());

    std::optional<uint32_t> graphics;
    std::optional<uint32_t> present;
    for (uint32_t index = 0; index < count; ++index) {
        if (queues[index].queueCount == 0) {
            continue;
        }
        VkBool32 supportsPresent = VK_FALSE;
        check(vkGetPhysicalDeviceSurfaceSupportKHR(device, index, surface, &supportsPresent),
              "Query queue presentation support");
        const bool supportsGraphics = queues[index].queueFlags & VK_QUEUE_GRAPHICS_BIT;
        if (supportsGraphics && supportsPresent) {
            return QueueFamilies{index, index};
        }
        if (supportsGraphics && !graphics) {
            graphics = index;
        }
        if (supportsPresent && !present) {
            present = index;
        }
    }
    if (graphics && present) {
        return QueueFamilies{*graphics, *present};
    }
    return std::nullopt;
}

const char* renderingRequirement(VkPhysicalDevice device, VkSurfaceKHR surface) {
    auto features13 = info<VkPhysicalDeviceVulkan13Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    auto features = info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    features.pNext = &features13;
    vkGetPhysicalDeviceFeatures2(device, &features);
    if (!features13.dynamicRendering) {
        return "missing dynamicRendering";
    }
    if (!features13.synchronization2) {
        return "missing synchronization2";
    }
    if (!hasExtension(deviceExtensions(device), VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
        return "missing VK_KHR_swapchain";
    }

    VkSurfaceCapabilitiesKHR capabilities{};
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &capabilities),
          "Query surface capabilities");
    if (!(capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !chooseSurfaceFormat(device, surface)) {
        return "surface has no SDR RGBA8 or BGRA8 sRGB/UNORM color attachment";
    }
    return nullptr;
}

VkFormat chooseDepthFormat(VkPhysicalDevice device) {
    for (const VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(device, format, &properties);
        constexpr auto required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                  VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((properties.optimalTilingFeatures & required) == required) {
            return format;
        }
    }
    return VK_FORMAT_UNDEFINED;
}

}

std::optional<VkSurfaceFormatKHR> chooseSurfaceFormat(VkPhysicalDevice device, VkSurfaceKHR surface) {
    const auto formats = enumerate<VkSurfaceFormatKHR>(
        [device, surface](auto* count, auto* data) {
            return vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, count, data);
        }, "Enumerate surface formats");
    for (const VkFormat preferred : {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB,
                                     VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM}) {
        const auto match = std::ranges::find_if(formats, [preferred](const auto& candidate) {
            return (candidate.format == preferred || candidate.format == VK_FORMAT_UNDEFINED) &&
                   candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        });
        if (match != formats.end()) {
            VkFormatProperties properties{};
            vkGetPhysicalDeviceFormatProperties(device, preferred, &properties);
            if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) {
                return VkSurfaceFormatKHR{preferred, match->colorSpace};
            }
        }
    }
    return std::nullopt;
}

Context::Context(const Window& window) : Context() {
    auto getProcAddress = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        SDL_Vulkan_GetVkGetInstanceProcAddr());
    if (!getProcAddress) {
        throw std::runtime_error(std::string("SDL Vulkan loader failed: ") + SDL_GetError());
    }
    volkInitializeCustom(getProcAddress);
    if (volkGetInstanceVersion() < apiVersion) {
        throw std::runtime_error("Diver requires a Vulkan 1.3 loader. Update the Vulkan-capable graphics driver.");
    }

    Uint32 extensionCount = 0;
    const char* const* requiredExtensions = SDL_Vulkan_GetInstanceExtensions(&extensionCount);
    if (!requiredExtensions) {
        throw std::runtime_error(std::string("SDL Vulkan extensions failed: ") + SDL_GetError());
    }
    std::vector<const char*> extensions(requiredExtensions, requiredExtensions + extensionCount);
    auto application = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    application.pApplicationName = "Diver";
    application.apiVersion = apiVersion;
    auto instanceInfo = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    instanceInfo.pApplicationInfo = &application;

#if DIVER_ENABLE_VALIDATION || defined(_WIN32)
    const auto availableExtensions = enumerate<VkExtensionProperties>(
        [](auto* count, auto* data) {
            return vkEnumerateInstanceExtensionProperties(nullptr, count, data);
        }, "Enumerate instance extensions");
#endif
#if defined(_WIN32)
    const bool surfaceCapabilities2 = hasExtension(availableExtensions,
        VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
    if (surfaceCapabilities2) extensions.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
#endif

#if DIVER_ENABLE_VALIDATION
    const auto layers = enumerate<VkLayerProperties>(vkEnumerateInstanceLayerProperties,
                                                      "Enumerate instance layers");
    const bool enableValidation = std::ranges::any_of(layers, [](const auto& layer) {
        return std::strcmp(layer.layerName, validationLayer) == 0;
    });
    auto debugInfo = info<VkDebugUtilsMessengerCreateInfoEXT>(
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
    if (!enableValidation) {
        throw std::runtime_error("Debug requires VK_LAYER_KHRONOS_validation. Install the Vulkan SDK validation layers.");
    }
    instanceInfo.enabledLayerCount = 1;
    instanceInfo.ppEnabledLayerNames = &validationLayer;
    if (!hasExtension(availableExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        throw std::runtime_error("Debug requires VK_EXT_debug_utils. Update the Vulkan loader and SDK.");
    }
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    debugInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debugInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debugInfo.pfnUserCallback = logValidation;
    instanceInfo.pNext = &debugInfo;
#endif

    instanceInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    instanceInfo.ppEnabledExtensionNames = extensions.data();
    check(vkCreateInstance(&instanceInfo, nullptr, &instance), "Create Vulkan instance");
    volkLoadInstanceOnly(instance);

#if DIVER_ENABLE_VALIDATION
    check(vkCreateDebugUtilsMessengerEXT(instance, &debugInfo, nullptr, &messenger_),
          "Create Vulkan debug messenger");
    debugUtils_ = true;
#endif
    SDL_Log("Vulkan validation: %s", debugUtils_ ? "enabled" : "disabled");

    if (!SDL_Vulkan_CreateSurface(window.native(), instance, nullptr, &surface)) {
        throw std::runtime_error(std::string("SDL Vulkan surface failed: ") + SDL_GetError());
    }

    const auto devices = enumerate<VkPhysicalDevice>(
        [this](auto* count, auto* data) { return vkEnumeratePhysicalDevices(instance, count, data); },
        "Enumerate physical devices");
    int bestScore = -1;
    VkPhysicalDeviceProperties chosenProperties{};
    for (VkPhysicalDevice candidate : devices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        const char* requirement = properties.apiVersion < apiVersion
            ? "device API below Vulkan 1.3" : renderingRequirement(candidate, surface);
        if (requirement) {
            SDL_Log("Skipping Vulkan device %s: %s", properties.deviceName, requirement);
            continue;
        }
        const auto queues = findQueues(candidate, surface);
        if (!queues) {
            SDL_Log("Skipping Vulkan device %s: no graphics/presentation queues", properties.deviceName);
            continue;
        }
        const auto candidateDepth = chooseDepthFormat(candidate);
        if (candidateDepth == VK_FORMAT_UNDEFINED) {
            SDL_Log("Skipping Vulkan device %s: no sampleable D32_SFLOAT or D16_UNORM depth attachment",
                    properties.deviceName);
            continue;
        }
        const int score = (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 0) +
                          (queues->graphics == queues->present ? 1 : 0);
        if (score > bestScore) {
            bestScore = score;
            physicalDevice = candidate;
            depthFormat = candidateDepth;
            families = *queues;
            chosenProperties = properties;
        }
    }
    if (!physicalDevice) {
        throw std::runtime_error("No compatible Vulkan device; see device rejection reasons above. "
                                 "Check the graphics driver and Vulkan 1.3 support.");
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queues[2]{};
    queues[0] = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    queues[0].queueFamilyIndex = families.graphics;
    queues[0].queueCount = 1;
    queues[0].pQueuePriorities = &priority;
    queues[1] = queues[0];
    queues[1].queueFamilyIndex = families.present;

    auto features = info<VkPhysicalDeviceVulkan13Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    features.dynamicRendering = VK_TRUE;
    features.synchronization2 = VK_TRUE;
    VkPhysicalDeviceFeatures supported{};
    vkGetPhysicalDeviceFeatures(physicalDevice, &supported);
    VkPhysicalDeviceFeatures enabled{};
    enabled.textureCompressionBC = supported.textureCompressionBC;
    enabled.samplerAnisotropy = supported.samplerAnisotropy;
    enabled.sampleRateShading = supported.sampleRateShading;
    textureCompressionBC = enabled.textureCompressionBC == VK_TRUE;
    sampleRateShading = enabled.sampleRateShading == VK_TRUE;
    if (enabled.samplerAnisotropy) {
        textureAnisotropy = std::min(8.0f, chosenProperties.limits.maxSamplerAnisotropy);
    }
    std::vector<const char*> deviceExtensionNames{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
#if defined(_WIN32)
    fullScreenExclusiveControl = surfaceCapabilities2 &&
        hasExtension(deviceExtensions(physicalDevice), VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
    if (fullScreenExclusiveControl) deviceExtensionNames.push_back(VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
#endif
    auto deviceInfo = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    deviceInfo.pNext = &features;
    deviceInfo.pEnabledFeatures = &enabled;
    deviceInfo.queueCreateInfoCount = families.graphics == families.present ? 1 : 2;
    deviceInfo.pQueueCreateInfos = queues;
    deviceInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensionNames.size());
    deviceInfo.ppEnabledExtensionNames = deviceExtensionNames.data();

    check(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device), "Create Vulkan device");
    volkLoadDeviceTable(&vk, device);
    vk.vkGetDeviceQueue(device, families.graphics, 0, &graphicsQueue);
    vk.vkGetDeviceQueue(device, families.present, 0, &presentQueue);
    name(VK_OBJECT_TYPE_QUEUE, graphicsQueue, graphicsQueue == presentQueue
        ? "Graphics and present queue" : "Graphics queue");
    if (graphicsQueue != presentQueue) {
        name(VK_OBJECT_TYPE_QUEUE, presentQueue, "Present queue");
    }

    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.instance = instance;
    allocatorInfo.physicalDevice = physicalDevice;
    allocatorInfo.device = device;
    allocatorInfo.vulkanApiVersion = apiVersion;
    VmaVulkanFunctions functions{};
    check(vmaImportVulkanFunctionsFromVolk(&allocatorInfo, &functions), "Import VMA functions");
    allocatorInfo.pVulkanFunctions = &functions;
    check(vmaCreateAllocator(&allocatorInfo, &allocator), "Create Vulkan allocator");

    auto driver = info<VkPhysicalDeviceDriverProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES);
    auto properties = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    properties.pNext = &driver;
    vkGetPhysicalDeviceProperties2(physicalDevice, &properties);
    const uint32_t version = chosenProperties.apiVersion;
    SDL_Log("Vulkan device: %s (vendor 0x%04x, device 0x%04x), API %u.%u.%u",
            chosenProperties.deviceName, chosenProperties.vendorID, chosenProperties.deviceID,
            VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version), VK_API_VERSION_PATCH(version));
    SDL_Log("Vulkan driver: %s (%s), raw version 0x%x",
            driver.driverName, driver.driverInfo, chosenProperties.driverVersion);
    SDL_Log("Vulkan enabled: dynamicRendering, synchronization2, VK_KHR_swapchain, BC textures %s; "
            "queue families graphics=%u present=%u", textureCompressionBC ? "on" : "off",
            families.graphics, families.present);
    const auto& limits = chosenProperties.limits;
    SDL_Log("Vulkan limits: maxPushConstantsSize=%u bytes, maxImageDimension2D=%u, "
            "maxColorAttachments=%u, timestampPeriod=%.3f ns", limits.maxPushConstantsSize,
            limits.maxImageDimension2D, limits.maxColorAttachments, limits.timestampPeriod);
}

void Context::beginLabel(VkCommandBuffer commands, const char* label) const {
    if (debugUtils_) {
        auto region = info<VkDebugUtilsLabelEXT>(VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT);
        region.pLabelName = label;
        vkCmdBeginDebugUtilsLabelEXT(commands, &region);
    }
}

void Context::endLabel(VkCommandBuffer commands) const {
    if (debugUtils_) {
        vkCmdEndDebugUtilsLabelEXT(commands);
    }
}

Context::~Context() {
    if (allocator) {
        vmaDestroyAllocator(allocator);
    }
    if (device) {
        vk.vkDestroyDevice(device, nullptr);
    }
    if (surface) {
        SDL_Vulkan_DestroySurface(instance, surface, nullptr);
    }
    if (messenger_) {
        vkDestroyDebugUtilsMessengerEXT(instance, messenger_, nullptr);
    }
    if (instance) {
        vkDestroyInstance(instance, nullptr);
    }
}

}
