#pragma once

#include "core/Types.hpp"
#include "rhi/Swapchain.hpp"

#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <string>

#include <vulkan/vulkan.h>

struct VmaAllocator_T;
struct VmaAllocation_T;
using VmaAllocator  = VmaAllocator_T*;
using VmaAllocation = VmaAllocation_T*;

namespace slime {

class Window;

// Shared Vulkan 1.3 Synchronization2 image barrier builder (eliminates boilerplate across RHI/Scene)
[[nodiscard]] inline VkImageMemoryBarrier2 makeImageBarrier(
    VkImage               image,
    VkImageAspectFlags    aspect,
    VkImageLayout         oldLayout,
    VkImageLayout         newLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2        srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2        dstAccess,
    u32                   baseMip    = 0,
    u32                   levelCount = 1,
    u32                   baseLayer  = 0,
    u32                   layerCount = 1
) noexcept {
    VkImageMemoryBarrier2 b{};
    b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask                    = srcStage;
    b.srcAccessMask                   = srcAccess;
    b.dstStageMask                    = dstStage;
    b.dstAccessMask                   = dstAccess;
    b.oldLayout                       = oldLayout;
    b.newLayout                       = newLayout;
    b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.image                           = image;
    b.subresourceRange.aspectMask     = aspect;
    b.subresourceRange.baseMipLevel   = baseMip;
    b.subresourceRange.levelCount     = levelCount;
    b.subresourceRange.baseArrayLayer = baseLayer;
    b.subresourceRange.layerCount     = layerCount;
    return b;
}

class VulkanContext {
public:
    static constexpr u32      MAX_FRAMES_IN_FLIGHT = 2;
    static constexpr VkFormat DEPTH_FORMAT         = VK_FORMAT_D32_SFLOAT;
    static constexpr u32      GPU_TIMESTAMP_COUNT  = 6;

    struct GpuTimingStats {
        f64 csmMs       = 0.0;
        f64 mainHdrMs   = 0.0;
        f64 gtaoMs      = 0.0;
        f64 bloomMs     = 0.0;
        f64 compositeMs = 0.0;
        f64 totalMs     = 0.0;
        u64 sampleCount = 0;
    };

    using RenderCallback = std::function<void(VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent)>;

    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&)            = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    [[nodiscard]] bool init(Window& window, bool enableValidation);
    void shutdown();

    void waitIdle() const;

    // Processes pending window resize before offscreen targets (e.g. PostProcess) query swapchainExtent().
    [[nodiscard]] bool prepareSwapchain(Window& window);

    [[nodiscard]] bool drawFrame(
        Window&                      window,
        const RenderCallback&        renderCallback,
        const std::filesystem::path* screenshotOutPath = nullptr,
        const RenderCallback&        prePassCallback   = {},
        bool                         useSwapchainDepth = true
    );

    [[nodiscard]] bool immediateSubmit(const std::function<void(VkCommandBuffer)>& recordFn);

    [[nodiscard]] VkPhysicalDevice physicalDevice() const noexcept { return m_physicalDevice; }
    [[nodiscard]] VkDevice         device() const noexcept { return m_device; }
    [[nodiscard]] VmaAllocator     allocator() const noexcept { return m_allocator; }
    [[nodiscard]] VkFormat         swapchainFormat() const noexcept { return m_swapchain.format(); }
    [[nodiscard]] VkExtent2D       swapchainExtent() const noexcept { return m_swapchain.extent(); }
    [[nodiscard]] VkFormat         depthFormat() const noexcept { return DEPTH_FORMAT; }

    [[nodiscard]] u32 validationErrorCount() const noexcept {
        return m_validationErrors.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u32 validationWarningCount() const noexcept {
        return m_validationWarnings.load(std::memory_order_relaxed);
    }
    [[nodiscard]] const std::string& gpuName() const noexcept { return m_gpuName; }
    [[nodiscard]] bool samplerAnisotropyEnabled() const noexcept { return m_samplerAnisotropy; }
    [[nodiscard]] f32  maxSamplerAnisotropy() const noexcept { return m_maxSamplerAnisotropy; }
    [[nodiscard]] const GpuTimingStats& gpuTimingStats() const noexcept { return m_gpuStats; }
    void writeGpuTimestamp(VkCommandBuffer cmd, u32 frameIndex, u32 slot, VkPipelineStageFlagBits2 stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT) const noexcept;

private:
    struct FrameSync {
        VkCommandPool   commandPool             = VK_NULL_HANDLE;
        VkCommandBuffer commandBuffer           = VK_NULL_HANDLE;
        VkSemaphore     imageAvailableSemaphore = VK_NULL_HANDLE;
        VkFence         inFlightFence           = VK_NULL_HANDLE;
        VkQueryPool     timestampPool           = VK_NULL_HANDLE;
        bool            hasTimestamps           = false;
    };

    [[nodiscard]] bool createInstance(const Window& window, bool enableValidation);
    [[nodiscard]] bool pickPhysicalDevice();
    [[nodiscard]] bool createLogicalDevice();
    [[nodiscard]] bool createAllocator();
    [[nodiscard]] bool createFrameSync();
    [[nodiscard]] bool createUploadContext();
    [[nodiscard]] bool createDepthResources();
    void destroyDepthResources();
    [[nodiscard]] bool recreateSwapchainAndDepth(Window& window);

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT      severity,
        VkDebugUtilsMessageTypeFlagsEXT             type,
        const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
        void*                                       userData
    );

    VkInstance               m_instance       = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR             m_surface        = VK_NULL_HANDLE;
    VkPhysicalDevice         m_physicalDevice = VK_NULL_HANDLE;
    VkDevice                 m_device         = VK_NULL_HANDLE;
    VmaAllocator             m_allocator      = nullptr;

    VkQueue m_graphicsQueue       = VK_NULL_HANDLE;
    VkQueue m_presentQueue        = VK_NULL_HANDLE;
    u32     m_graphicsQueueFamily = UINT32_MAX;
    u32     m_presentQueueFamily  = UINT32_MAX;

    Swapchain       m_swapchain;
    VkImage         m_depthImage      = VK_NULL_HANDLE;
    VkImageView     m_depthImageView  = VK_NULL_HANDLE;
    VmaAllocation   m_depthAllocation = nullptr;

    VkCommandPool   m_uploadPool   = VK_NULL_HANDLE;
    VkCommandBuffer m_uploadCmd    = VK_NULL_HANDLE;
    VkFence         m_uploadFence  = VK_NULL_HANDLE;

    std::array<FrameSync, MAX_FRAMES_IN_FLIGHT> m_frames{};
    u32                                         m_currentFrame = 0;

    bool             m_validationEnabled    = false;
    bool             m_samplerAnisotropy    = false;
    f32              m_maxSamplerAnisotropy = 1.0f;
    std::string      m_gpuName;
    f32              m_timestampPeriodNs = 0.0f;
    GpuTimingStats   m_gpuStats{};
    std::atomic<u32> m_validationErrors{0};
    std::atomic<u32> m_validationWarnings{0};
};

} // namespace slime
