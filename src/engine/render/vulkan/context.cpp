#include "engine/render/vulkan/context.hpp"

#include "engine/platform/window.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cstring>
#include <optional>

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

bool supportsRendering(VkPhysicalDevice device, VkSurfaceKHR surface) {
    auto features13 = info<VkPhysicalDeviceVulkan13Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    auto features = info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    features.pNext = &features13;
    vkGetPhysicalDeviceFeatures2(device, &features);
    if (!features13.dynamicRendering || !features13.synchronization2 ||
        !hasExtension(deviceExtensions(device), VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
        return false;
    }

    VkSurfaceCapabilitiesKHR capabilities{};
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &capabilities),
          "Query surface capabilities");
    uint32_t formatCount = 0;
    check(vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, nullptr),
          "Count surface formats");
    return formatCount > 0 && (capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
}

}

Context::Context(const Window& window) : Context() {
    auto getProcAddress = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        SDL_Vulkan_GetVkGetInstanceProcAddr());
    if (!getProcAddress) {
        throw std::runtime_error(std::string("SDL Vulkan loader failed: ") + SDL_GetError());
    }
    volkInitializeCustom(getProcAddress);
    if (volkGetInstanceVersion() < apiVersion) {
        throw std::runtime_error("Diver requires a Vulkan 1.3 loader");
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

#if DIVER_ENABLE_VALIDATION
    const auto layers = enumerate<VkLayerProperties>(vkEnumerateInstanceLayerProperties,
                                                      "Enumerate instance layers");
    const bool enableValidation = std::ranges::any_of(layers, [](const auto& layer) {
        return std::strcmp(layer.layerName, validationLayer) == 0;
    });
    auto debugInfo = info<VkDebugUtilsMessengerCreateInfoEXT>(
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
    bool enableDebugMessenger = false;
    if (enableValidation) {
        instanceInfo.enabledLayerCount = 1;
        instanceInfo.ppEnabledLayerNames = &validationLayer;
        const auto availableExtensions = enumerate<VkExtensionProperties>(
            [](auto* count, auto* data) {
                return vkEnumerateInstanceExtensionProperties(nullptr, count, data);
            }, "Enumerate instance extensions");
        enableDebugMessenger = hasExtension(availableExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        if (enableDebugMessenger) {
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            debugInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            debugInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            debugInfo.pfnUserCallback = logValidation;
            instanceInfo.pNext = &debugInfo;
        }
    } else {
        SDL_LogWarn(SDL_LOG_CATEGORY_RENDER, "Vulkan validation layer is unavailable");
    }
#endif

    instanceInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    instanceInfo.ppEnabledExtensionNames = extensions.data();
    check(vkCreateInstance(&instanceInfo, nullptr, &instance), "Create Vulkan instance");
    volkLoadInstanceOnly(instance);

#if DIVER_ENABLE_VALIDATION
    if (enableDebugMessenger) {
        check(vkCreateDebugUtilsMessengerEXT(instance, &debugInfo, nullptr, &messenger_),
              "Create Vulkan debug messenger");
    }
#endif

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
        if (properties.apiVersion < apiVersion || !supportsRendering(candidate, surface)) {
            continue;
        }
        const auto queues = findQueues(candidate, surface);
        if (!queues) {
            continue;
        }
        const int score = (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 0) +
                          (queues->graphics == queues->present ? 1 : 0);
        if (score > bestScore) {
            bestScore = score;
            physicalDevice = candidate;
            families = *queues;
            chosenProperties = properties;
        }
    }
    if (!physicalDevice) {
        throw std::runtime_error("No Vulkan 1.3 device supports graphics and presentation for this window");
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
    const char* swapchainExtension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    auto deviceInfo = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    deviceInfo.pNext = &features;
    deviceInfo.queueCreateInfoCount = families.graphics == families.present ? 1 : 2;
    deviceInfo.pQueueCreateInfos = queues;
    deviceInfo.enabledExtensionCount = 1;
    deviceInfo.ppEnabledExtensionNames = &swapchainExtension;

    check(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device), "Create Vulkan device");
    volkLoadDeviceTable(&vk, device);
    vk.vkGetDeviceQueue(device, families.graphics, 0, &graphicsQueue);
    vk.vkGetDeviceQueue(device, families.present, 0, &presentQueue);

    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.instance = instance;
    allocatorInfo.physicalDevice = physicalDevice;
    allocatorInfo.device = device;
    allocatorInfo.vulkanApiVersion = apiVersion;
    VmaVulkanFunctions functions{};
    check(vmaImportVulkanFunctionsFromVolk(&allocatorInfo, &functions), "Import VMA functions");
    allocatorInfo.pVulkanFunctions = &functions;
    check(vmaCreateAllocator(&allocatorInfo, &allocator), "Create Vulkan allocator");

    SDL_Log("Vulkan device: %s", chosenProperties.deviceName);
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
