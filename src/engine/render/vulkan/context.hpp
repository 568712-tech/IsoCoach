#pragma once

#include <volk.h>
#include <vk_mem_alloc.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace diver {
class Window;
}

namespace diver::vulkan {

inline constexpr uint32_t apiVersion = VK_API_VERSION_1_3;

inline void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed (VkResult " +
                                 std::to_string(result) + ")");
    }
}

template <class T>
T info(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}

template <class T, class Query>
std::vector<T> enumerate(Query query, const char* operation) {
    for (;;) {
        uint32_t count = 0;
        check(query(&count, static_cast<T*>(nullptr)), operation);
        if (count == 0) {
            return {};
        }
        std::vector<T> values(count);
        const VkResult result = query(&count, values.data());
        if (result != VK_INCOMPLETE) {
            check(result, operation);
            values.resize(count);
            return values;
        }
    }
}

struct QueueFamilies {
    uint32_t graphics;
    uint32_t present;
};

class Context {
public:
    explicit Context(const Window& window);
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    VkInstance instance{};
    VkSurfaceKHR surface{};
    VkPhysicalDevice physicalDevice{};
    VkDevice device{};
    QueueFamilies families{};
    VkQueue graphicsQueue{};
    VkQueue presentQueue{};
    VolkDeviceTable vk{};
    VmaAllocator allocator{};

private:
    Context() = default;
    VkDebugUtilsMessengerEXT messenger_{};
};

}
