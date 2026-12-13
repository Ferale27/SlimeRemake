#pragma once

#include "core/Types.hpp"

#include <vector>

#include <vulkan/vulkan.h>

namespace slime {

class Swapchain {
public:
    Swapchain() = default;
    ~Swapchain() = default;

    Swapchain(const Swapchain&)            = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    [[nodiscard]] bool init(
        VkPhysicalDevice physicalDevice,
        VkDevice         device,
        VkSurfaceKHR     surface,
        u32              graphicsQueueFamily,
        u32              presentQueueFamily,
        u32              requestedWidth,
        u32              requestedHeight
    );

    [[nodiscard]] bool recreate(
        VkPhysicalDevice physicalDevice,
        VkDevice         device,
        VkSurfaceKHR     surface,
        u32              graphicsQueueFamily,
        u32              presentQueueFamily,
        u32              requestedWidth,
        u32              requestedHeight
    );

    void shutdown(VkDevice device);

    [[nodiscard]] VkSwapchainKHR handle() const noexcept { return m_swapchain; }
    [[nodiscard]] VkFormat       format() const noexcept { return m_format; }
    [[nodiscard]] VkExtent2D     extent() const noexcept { return m_extent; }
    [[nodiscard]] u32            imageCount() const noexcept { return static_cast<u32>(m_images.size()); }

    [[nodiscard]] VkImage     image(u32 index) const noexcept { return m_images[index]; }
    [[nodiscard]] VkImageView imageView(u32 index) const noexcept { return m_imageViews[index]; }
    [[nodiscard]] VkSemaphore renderFinishedSemaphore(u32 index) const noexcept { return m_renderFinishedSemaphores[index]; }

private:
    void destroyViewsAndSemaphores(VkDevice device);

    VkSwapchainKHR           m_swapchain = VK_NULL_HANDLE;
    VkFormat                 m_format    = VK_FORMAT_UNDEFINED;
    VkExtent2D               m_extent    = {0, 0};
    std::vector<VkImage>     m_images;
    std::vector<VkImageView> m_imageViews;
    std::vector<VkSemaphore> m_renderFinishedSemaphores;
};

} // namespace slime
