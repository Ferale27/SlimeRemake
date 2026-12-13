#include "rhi/Swapchain.hpp"
#include "core/Log.hpp"

#include <algorithm>
#include <limits>

namespace slime {

namespace {

VkSurfaceFormatKHR chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats) {
    for (const auto& f : formats) {
        if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return f;
        }
    }
    return formats.front();
}

VkPresentModeKHR choosePresentMode(const std::vector<VkPresentModeKHR>& modes) {
    for (const auto mode : modes) {
        if (mode == VK_PRESENT_MODE_MAILBOX_KHR) {
            return mode;
        }
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D chooseExtent(const VkSurfaceCapabilitiesKHR& caps, u32 requestedWidth, u32 requestedHeight) {
    if (caps.currentExtent.width != std::numeric_limits<u32>::max()) {
        return caps.currentExtent;
    }
    VkExtent2D extent{};
    extent.width  = std::clamp(requestedWidth, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent.height = std::clamp(requestedHeight, caps.minImageExtent.height, caps.maxImageExtent.height);
    return extent;
}

} // namespace

bool Swapchain::init(
    VkPhysicalDevice physicalDevice,
    VkDevice         device,
    VkSurfaceKHR     surface,
    u32              graphicsQueueFamily,
    u32              presentQueueFamily,
    u32              requestedWidth,
    u32              requestedHeight
) {
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, &caps) != VK_SUCCESS) {
        log::error("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed");
        return false;
    }

    const VkExtent2D extent = chooseExtent(caps, requestedWidth, requestedHeight);
    if (extent.width == 0 || extent.height == 0) {
        return false;
    }

    u32 formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &formatCount, nullptr);
    if (formatCount == 0) {
        log::error("No Vulkan surface formats available");
        return false;
    }
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &formatCount, formats.data());

    u32 presentModeCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &presentModeCount, nullptr);
    if (presentModeCount == 0) {
        log::error("No Vulkan surface present modes available");
        return false;
    }
    std::vector<VkPresentModeKHR> presentModes(presentModeCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &presentModeCount, presentModes.data());

    const VkSurfaceFormatKHR surfaceFormat = chooseSurfaceFormat(formats);
    const VkPresentModeKHR   presentMode   = choosePresentMode(presentModes);

    u32 imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) {
        imageCount = caps.maxImageCount;
    }

    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if ((caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0) {
        usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    if ((caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0) {
        usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }

    const VkSwapchainKHR oldSwapchain = m_swapchain;

    VkSwapchainCreateInfoKHR createInfo{};
    createInfo.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    createInfo.surface          = surface;
    createInfo.minImageCount    = imageCount;
    createInfo.imageFormat      = surfaceFormat.format;
    createInfo.imageColorSpace  = surfaceFormat.colorSpace;
    createInfo.imageExtent      = extent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage       = usage;

    const u32 queueFamilies[2] = {graphicsQueueFamily, presentQueueFamily};
    if (graphicsQueueFamily != presentQueueFamily) {
        createInfo.imageSharingMode      = VK_SHARING_MODE_CONCURRENT;
        createInfo.queueFamilyIndexCount = 2;
        createInfo.pQueueFamilyIndices   = queueFamilies;
    } else {
        createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    createInfo.preTransform   = caps.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode    = presentMode;
    createInfo.clipped        = VK_TRUE;
    createInfo.oldSwapchain   = oldSwapchain;

    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
    const VkResult res = vkCreateSwapchainKHR(device, &createInfo, nullptr, &newSwapchain);
    if (res != VK_SUCCESS) {
        log::error("vkCreateSwapchainKHR failed (VkResult={})", static_cast<i32>(res));
        return false;
    }

    destroyViewsAndSemaphores(device);
    if (oldSwapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device, oldSwapchain, nullptr);
    }

    m_swapchain = newSwapchain;
    m_format    = surfaceFormat.format;
    m_extent    = extent;

    u32 actualImageCount = 0;
    vkGetSwapchainImagesKHR(device, m_swapchain, &actualImageCount, nullptr);
    m_images.resize(actualImageCount);
    vkGetSwapchainImagesKHR(device, m_swapchain, &actualImageCount, m_images.data());

    m_imageViews.resize(actualImageCount, VK_NULL_HANDLE);
    m_renderFinishedSemaphores.resize(actualImageCount, VK_NULL_HANDLE);

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (u32 i = 0; i < actualImageCount; ++i) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image                           = m_images[i];
        viewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format                          = m_format;
        viewInfo.components.r                    = VK_COMPONENT_SWIZZLE_IDENTITY;
        viewInfo.components.g                    = VK_COMPONENT_SWIZZLE_IDENTITY;
        viewInfo.components.b                    = VK_COMPONENT_SWIZZLE_IDENTITY;
        viewInfo.components.a                    = VK_COMPONENT_SWIZZLE_IDENTITY;
        viewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel   = 0;
        viewInfo.subresourceRange.levelCount     = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount     = 1;

        if (vkCreateImageView(device, &viewInfo, nullptr, &m_imageViews[i]) != VK_SUCCESS) {
            log::error("vkCreateImageView failed for swapchain image {}", i);
            shutdown(device);
            return false;
        }

        if (vkCreateSemaphore(device, &semInfo, nullptr, &m_renderFinishedSemaphores[i]) != VK_SUCCESS) {
            log::error("vkCreateSemaphore failed for swapchain image {}", i);
            shutdown(device);
            return false;
        }
    }

    log::info("Swapchain ready: {}x{}, {} images (presentMode={})",
              m_extent.width, m_extent.height, actualImageCount, static_cast<i32>(presentMode));
    return true;
}

bool Swapchain::recreate(
    VkPhysicalDevice physicalDevice,
    VkDevice         device,
    VkSurfaceKHR     surface,
    u32              graphicsQueueFamily,
    u32              presentQueueFamily,
    u32              requestedWidth,
    u32              requestedHeight
) {
    vkDeviceWaitIdle(device);
    return init(
        physicalDevice,
        device,
        surface,
        graphicsQueueFamily,
        presentQueueFamily,
        requestedWidth,
        requestedHeight
    );
}

void Swapchain::destroyViewsAndSemaphores(VkDevice device) {
    for (VkSemaphore sem : m_renderFinishedSemaphores) {
        if (sem != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, sem, nullptr);
        }
    }
    m_renderFinishedSemaphores.clear();

    for (VkImageView view : m_imageViews) {
        if (view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, view, nullptr);
        }
    }
    m_imageViews.clear();
    m_images.clear();
}

void Swapchain::shutdown(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    destroyViewsAndSemaphores(device);
    if (m_swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device, m_swapchain, nullptr);
        m_swapchain = VK_NULL_HANDLE;
    }
    m_format = VK_FORMAT_UNDEFINED;
    m_extent = {0, 0};
}

} // namespace slime
