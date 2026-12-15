#include "rhi/VulkanContext.hpp"
#include "rhi/Buffer.hpp"
#include "core/Log.hpp"
#include "platform/Window.hpp"

#include <cstring>
#include <limits>
#include <set>
#include <vector>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4127 4189 4324 4996)
#endif
#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 1
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#include <vk_mem_alloc.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace slime {

namespace {

constexpr const char* VALIDATION_LAYER_NAME = "VK_LAYER_KHRONOS_validation";

bool isLayerAvailable(const char* layerName) {
    u32 count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    for (const auto& layer : layers) {
        if (std::strcmp(layer.layerName, layerName) == 0) {
            return true;
        }
    }
    return false;
}

bool deviceSupportsExtension(VkPhysicalDevice device, const char* extName) {
    u32 count = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, exts.data());
    for (const auto& ext : exts) {
        if (std::strcmp(ext.extensionName, extName) == 0) {
            return true;
        }
    }
    return false;
}

struct QueueSelection {
    u32 graphics = UINT32_MAX;
    u32 present  = UINT32_MAX;

    [[nodiscard]] bool valid() const noexcept {
        return graphics != UINT32_MAX && present != UINT32_MAX;
    }
};

QueueSelection findQueues(VkPhysicalDevice device, VkSurfaceKHR surface) {
    u32 count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());

    QueueSelection out{};
    for (u32 i = 0; i < count; ++i) {
        const bool hasGraphics = (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
        VkBool32   hasPresent  = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface, &hasPresent);

        if (hasGraphics && hasPresent == VK_TRUE) {
            out.graphics = i;
            out.present  = i;
            return out;
        }
        if (hasGraphics && out.graphics == UINT32_MAX) {
            out.graphics = i;
        }
        if (hasPresent == VK_TRUE && out.present == UINT32_MAX) {
            out.present = i;
        }
    }
    return out;
}

} // namespace

VulkanContext::~VulkanContext() {
    shutdown();
}

void VulkanContext::waitIdle() const {
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }
}

VKAPI_ATTR VkBool32 VKAPI_CALL VulkanContext::debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT      severity,
    VkDebugUtilsMessageTypeFlagsEXT             type,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void*                                       userData
) {
    auto* self = static_cast<VulkanContext*>(userData);
    const char* msg = (callbackData && callbackData->pMessage) ? callbackData->pMessage : "(null)";
    const char* id  = (callbackData && callbackData->pMessageIdName) ? callbackData->pMessageIdName : "";

    const bool isOsLoaderMessage =
        (type == VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT) &&
        (std::strcmp(id, "Loader Message") == 0);

    if (isOsLoaderMessage) {
        log::vulkan("[LOADER] {}", msg);
        return VK_FALSE;
    }

    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        if (self) {
            self->m_validationErrors.fetch_add(1, std::memory_order_relaxed);
        }
        log::error("[VK VALIDATION ERROR] {}", msg);
    } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
        if (self) {
            self->m_validationWarnings.fetch_add(1, std::memory_order_relaxed);
        }
        log::warn("[VK VALIDATION WARN] {}", msg);
    } else {
        log::vulkan("{}", msg);
    }
    return VK_FALSE;
}

bool VulkanContext::init(Window& window, bool enableValidation) {
    m_validationEnabled = enableValidation;
    m_validationErrors.store(0, std::memory_order_relaxed);
    m_validationWarnings.store(0, std::memory_order_relaxed);

    if (!createInstance(window, enableValidation)) return false;
    if (!window.createVulkanSurface(m_instance, m_surface)) { shutdown(); return false; }
    if (!pickPhysicalDevice()) { shutdown(); return false; }
    if (!createLogicalDevice()) { shutdown(); return false; }
    if (!createAllocator()) { shutdown(); return false; }

    if (!m_swapchain.init(
            m_physicalDevice, m_device, m_surface,
            m_graphicsQueueFamily, m_presentQueueFamily,
            window.pixelWidth(), window.pixelHeight())) {
        shutdown();
        return false;
    }

    if (!createDepthResources()) { shutdown(); return false; }
    if (!createUploadContext()) { shutdown(); return false; }
    if (!createFrameSync()) { shutdown(); return false; }

    log::info("Vulkan 1.3 Context initialized cleanly on '{}'", m_gpuName);
    return true;
}

bool VulkanContext::createInstance(const Window& window, bool enableValidation) {
    if (enableValidation && !isLayerAvailable(VALIDATION_LAYER_NAME)) {
        log::error("Validation requested, but '{}' is not installed.", VALIDATION_LAYER_NAME);
        return false;
    }

    VkApplicationInfo appInfo{};
    appInfo.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName   = "SlimeEngine";
    appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 0, 2, 0);
    appInfo.pEngineName        = "SlimeEngine";
    appInfo.engineVersion      = VK_MAKE_API_VERSION(0, 0, 2, 0);
    appInfo.apiVersion         = VK_API_VERSION_1_3;

    std::vector<const char*> extensions = window.requiredVulkanInstanceExtensions();
    if (extensions.empty()) return false;

    std::vector<const char*> layers;
    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
    debugCreateInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    debugCreateInfo.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debugCreateInfo.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debugCreateInfo.pfnUserCallback = &VulkanContext::debugCallback;
    debugCreateInfo.pUserData       = this;

    if (enableValidation) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        layers.push_back(VALIDATION_LAYER_NAME);
    }

    VkInstanceCreateInfo createInfo{};
    createInfo.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo        = &appInfo;
    createInfo.enabledExtensionCount   = static_cast<u32>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();
    createInfo.enabledLayerCount       = static_cast<u32>(layers.size());
    createInfo.ppEnabledLayerNames     = layers.empty() ? nullptr : layers.data();
    createInfo.pNext                   = enableValidation ? &debugCreateInfo : nullptr;

    const VkResult res = vkCreateInstance(&createInfo, nullptr, &m_instance);
    if (res != VK_SUCCESS) {
        log::error("vkCreateInstance failed (VkResult={})", static_cast<i32>(res));
        return false;
    }

    if (enableValidation) {
        auto createMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(m_instance, "vkCreateDebugUtilsMessengerEXT")
        );
        if (!createMessenger ||
            createMessenger(m_instance, &debugCreateInfo, nullptr, &m_debugMessenger) != VK_SUCCESS) {
            log::error("Failed to create VkDebugUtilsMessengerEXT");
            return false;
        }
        log::info("Vulkan Validation Layers active ({})", VALIDATION_LAYER_NAME);
    }
    return true;
}

bool VulkanContext::pickPhysicalDevice() {
    u32 count = 0;
    vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
    if (count == 0) {
        log::error("No Vulkan physical devices found");
        return false;
    }

    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(m_instance, &count, devices.data());

    VkPhysicalDevice bestDevice = VK_NULL_HANDLE;
    QueueSelection   bestQueues{};
    int              bestScore = -1;
    std::string      bestName;

    for (VkPhysicalDevice dev : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev, &props);

        if (props.apiVersion < VK_API_VERSION_1_3) continue;
        if (!deviceSupportsExtension(dev, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) continue;

        const QueueSelection queues = findQueues(dev, m_surface);
        if (!queues.valid()) continue;

        VkPhysicalDeviceVulkan13Features feat13{};
        feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

        VkPhysicalDeviceVulkan12Features feat12{};
        feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        feat12.pNext = &feat13;

        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &feat12;
        vkGetPhysicalDeviceFeatures2(dev, &feat2);

        const bool hasRequired13 =
            feat13.dynamicRendering == VK_TRUE &&
            feat13.synchronization2 == VK_TRUE &&
            feat13.shaderDemoteToHelperInvocation == VK_TRUE;

        const bool hasRequired12 =
            feat12.bufferDeviceAddress == VK_TRUE &&
            feat12.descriptorIndexing == VK_TRUE &&
            feat12.runtimeDescriptorArray == VK_TRUE &&
            feat12.descriptorBindingPartiallyBound == VK_TRUE &&
            feat12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE;

        const bool hasRequiredCore =
            feat2.features.multiDrawIndirect == VK_TRUE &&
            feat2.features.drawIndirectFirstInstance == VK_TRUE;

        if (!hasRequired13 || !hasRequired12 || !hasRequiredCore) continue;

        int score = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 200;

        if (score > bestScore) {
            bestScore  = score;
            bestDevice = dev;
            bestQueues = queues;
            bestName   = props.deviceName;
        }
    }

    if (bestDevice == VK_NULL_HANDLE) {
        log::error("No GPU meets SlimeEngine Vulkan 1.3 requirements");
        return false;
    }

    m_physicalDevice      = bestDevice;
    m_graphicsQueueFamily = bestQueues.graphics;
    m_presentQueueFamily  = bestQueues.present;
    m_gpuName             = bestName;

    VkPhysicalDeviceProperties selProps{};
    vkGetPhysicalDeviceProperties(m_physicalDevice, &selProps);
    m_timestampPeriodNs = selProps.limits.timestampPeriod;

    VkPhysicalDeviceFeatures selFeats{};
    vkGetPhysicalDeviceFeatures(m_physicalDevice, &selFeats);
    m_samplerAnisotropy    = (selFeats.samplerAnisotropy == VK_TRUE);
    m_maxSamplerAnisotropy = m_samplerAnisotropy ? selProps.limits.maxSamplerAnisotropy : 1.0f;

    log::info("Selected GPU: '{}' (graphicsQueueFamily={}, presentQueueFamily={}, maxAniso={:.0f}x)",
              m_gpuName, m_graphicsQueueFamily, m_presentQueueFamily, m_maxSamplerAnisotropy);
    return true;
}

bool VulkanContext::createLogicalDevice() {
    const std::set<u32> uniqueFamilies = {m_graphicsQueueFamily, m_presentQueueFamily};
    std::vector<VkDeviceQueueCreateInfo> queueInfos;
    queueInfos.reserve(uniqueFamilies.size());

    const f32 queuePriority = 1.0f;
    for (u32 family : uniqueFamilies) {
        VkDeviceQueueCreateInfo qInfo{};
        qInfo.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qInfo.queueFamilyIndex = family;
        qInfo.queueCount       = 1;
        qInfo.pQueuePriorities = &queuePriority;
        queueInfos.push_back(qInfo);
    }

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType                          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.dynamicRendering               = VK_TRUE;
    feat13.synchronization2               = VK_TRUE;
    feat13.shaderDemoteToHelperInvocation = VK_TRUE;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType                                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.pNext                                     = &feat13;
    feat12.bufferDeviceAddress                       = VK_TRUE;
    feat12.descriptorIndexing                        = VK_TRUE;
    feat12.runtimeDescriptorArray                    = VK_TRUE;
    feat12.descriptorBindingPartiallyBound           = VK_TRUE;
    feat12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &feat12;
    feat2.features.multiDrawIndirect         = VK_TRUE;
    feat2.features.drawIndirectFirstInstance = VK_TRUE;
    feat2.features.samplerAnisotropy         = m_samplerAnisotropy ? VK_TRUE : VK_FALSE;

    const char* deviceExtensions[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

    VkDeviceCreateInfo createInfo{};
    createInfo.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    createInfo.pNext                   = &feat2;
    createInfo.queueCreateInfoCount    = static_cast<u32>(queueInfos.size());
    createInfo.pQueueCreateInfos       = queueInfos.data();
    createInfo.enabledExtensionCount   = 1;
    createInfo.ppEnabledExtensionNames = deviceExtensions;
    createInfo.pEnabledFeatures        = nullptr;

    const VkResult res = vkCreateDevice(m_physicalDevice, &createInfo, nullptr, &m_device);
    if (res != VK_SUCCESS) {
        log::error("vkCreateDevice failed (VkResult={})", static_cast<i32>(res));
        return false;
    }

    vkGetDeviceQueue(m_device, m_graphicsQueueFamily, 0, &m_graphicsQueue);
    vkGetDeviceQueue(m_device, m_presentQueueFamily, 0, &m_presentQueue);
    return true;
}

bool VulkanContext::createAllocator() {
    VmaAllocatorCreateInfo allocInfo{};
    allocInfo.flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    allocInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    allocInfo.physicalDevice   = m_physicalDevice;
    allocInfo.device           = m_device;
    allocInfo.instance         = m_instance;

    const VkResult res = vmaCreateAllocator(&allocInfo, &m_allocator);
    if (res != VK_SUCCESS) {
        log::error("vmaCreateAllocator failed (VkResult={})", static_cast<i32>(res));
        return false;
    }
    return true;
}

bool VulkanContext::createDepthResources() {
    destroyDepthResources();
    const VkExtent2D extent = m_swapchain.extent();
    if (extent.width == 0 || extent.height == 0) return false;

    VkImageCreateInfo imgInfo{};
    imgInfo.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgInfo.imageType     = VK_IMAGE_TYPE_2D;
    imgInfo.format        = DEPTH_FORMAT;
    imgInfo.extent        = {extent.width, extent.height, 1};
    imgInfo.mipLevels     = 1;
    imgInfo.arrayLayers   = 1;
    imgInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
    imgInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    imgInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;

    if (vmaCreateImage(m_allocator, &imgInfo, &allocInfo, &m_depthImage, &m_depthAllocation, nullptr) != VK_SUCCESS) {
        log::error("Failed to create D32_SFLOAT depth image");
        return false;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image                           = m_depthImage;
    viewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format                          = DEPTH_FORMAT;
    viewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.baseMipLevel   = 0;
    viewInfo.subresourceRange.levelCount     = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount     = 1;

    if (vkCreateImageView(m_device, &viewInfo, nullptr, &m_depthImageView) != VK_SUCCESS) {
        log::error("Failed to create depth VkImageView");
        destroyDepthResources();
        return false;
    }
    return true;
}

void VulkanContext::destroyDepthResources() {
    if (m_device != VK_NULL_HANDLE && m_depthImageView != VK_NULL_HANDLE) {
        vkDestroyImageView(m_device, m_depthImageView, nullptr);
        m_depthImageView = VK_NULL_HANDLE;
    }
    if (m_allocator && m_depthImage != VK_NULL_HANDLE) {
        vmaDestroyImage(m_allocator, m_depthImage, m_depthAllocation);
        m_depthImage      = VK_NULL_HANDLE;
        m_depthAllocation = nullptr;
    }
}

bool VulkanContext::recreateSwapchainAndDepth(Window& window) {
    if (!m_swapchain.recreate(
            m_physicalDevice, m_device, m_surface,
            m_graphicsQueueFamily, m_presentQueueFamily,
            window.pixelWidth(), window.pixelHeight())) {
        return false;
    }
    return createDepthResources();
}

bool VulkanContext::createUploadContext() {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = m_graphicsQueueFamily;
    poolInfo.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;

    if (vkCreateCommandPool(m_device, &poolInfo, nullptr, &m_uploadPool) != VK_SUCCESS) {
        log::error("vkCreateCommandPool(upload) failed");
        return false;
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool        = m_uploadPool;
    allocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    if (vkAllocateCommandBuffers(m_device, &allocInfo, &m_uploadCmd) != VK_SUCCESS) {
        log::error("vkAllocateCommandBuffers(upload) failed");
        return false;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(m_device, &fenceInfo, nullptr, &m_uploadFence) != VK_SUCCESS) {
        log::error("vkCreateFence(upload) failed");
        return false;
    }
    return true;
}

bool VulkanContext::immediateSubmit(const std::function<void(VkCommandBuffer)>& recordFn) {
    vkResetCommandPool(m_device, m_uploadPool, 0);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(m_uploadCmd, &beginInfo) != VK_SUCCESS) {
        return false;
    }

    recordFn(m_uploadCmd);

    if (vkEndCommandBuffer(m_uploadCmd) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferSubmitInfo cmdInfo{};
    cmdInfo.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmdInfo.commandBuffer = m_uploadCmd;

    VkSubmitInfo2 submitInfo{};
    submitInfo.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos    = &cmdInfo;

    vkResetFences(m_device, 1, &m_uploadFence);
    if (vkQueueSubmit2(m_graphicsQueue, 1, &submitInfo, m_uploadFence) != VK_SUCCESS) {
        log::error("immediateSubmit vkQueueSubmit2 failed");
        return false;
    }
    if (vkWaitForFences(m_device, 1, &m_uploadFence, VK_TRUE, std::numeric_limits<u64>::max()) != VK_SUCCESS) {
        log::error("immediateSubmit vkWaitForFences failed");
        return false;
    }
    return true;
}

bool VulkanContext::createFrameSync() {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = m_graphicsQueueFamily;

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (auto& frame : m_frames) {
        if (vkCreateCommandPool(m_device, &poolInfo, nullptr, &frame.commandPool) != VK_SUCCESS) {
            log::error("vkCreateCommandPool failed");
            return false;
        }
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool        = frame.commandPool;
        allocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(m_device, &allocInfo, &frame.commandBuffer) != VK_SUCCESS) {
            log::error("vkAllocateCommandBuffers failed");
            return false;
        }
        if (vkCreateSemaphore(m_device, &semInfo, nullptr, &frame.imageAvailableSemaphore) != VK_SUCCESS) {
            log::error("vkCreateSemaphore(imageAvailable) failed");
            return false;
        }
        if (vkCreateFence(m_device, &fenceInfo, nullptr, &frame.inFlightFence) != VK_SUCCESS) {
            log::error("vkCreateFence(inFlight) failed");
            return false;
        }
        if (m_timestampPeriodNs > 0.0f) {
            VkQueryPoolCreateInfo qpInfo{};
            qpInfo.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpInfo.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            qpInfo.queryCount = GPU_TIMESTAMP_COUNT;
            if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &frame.timestampPool) != VK_SUCCESS) {
                frame.timestampPool = VK_NULL_HANDLE;
            }
        }
    }
    return true;
}

void VulkanContext::writeGpuTimestamp(
    VkCommandBuffer          cmd,
    u32                      frameIndex,
    u32                      slot,
    VkPipelineStageFlagBits2 stage
) const noexcept {
    if (frameIndex >= MAX_FRAMES_IN_FLIGHT || slot >= GPU_TIMESTAMP_COUNT) return;
    VkQueryPool pool = m_frames[frameIndex].timestampPool;
    if (pool == VK_NULL_HANDLE) return;
    vkCmdWriteTimestamp2(cmd, stage, pool, slot);
}

bool VulkanContext::drawFrame(
    Window&                      window,
    const RenderCallback&        renderCallback,
    const std::filesystem::path* screenshotOutPath,
    const RenderCallback&        prePassCallback
) {
    if (window.isMinimized()) return true;

    if (window.consumeResizedFlag()) {
        if (!recreateSwapchainAndDepth(window)) {
            return true;
        }
    }

    FrameSync& frame = m_frames[m_currentFrame];
    if (vkWaitForFences(m_device, 1, &frame.inFlightFence, VK_TRUE, std::numeric_limits<u64>::max()) != VK_SUCCESS) {
        log::error("vkWaitForFences failed");
        return false;
    }

    if (frame.hasTimestamps && frame.timestampPool != VK_NULL_HANDLE && m_timestampPeriodNs > 0.0f) {
        u64 ts[GPU_TIMESTAMP_COUNT]{};
        if (vkGetQueryPoolResults(
                m_device, frame.timestampPool, 0, GPU_TIMESTAMP_COUNT,
                sizeof(ts), ts, sizeof(u64), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const f64 toMs = static_cast<f64>(m_timestampPeriodNs) * 1e-6;
            if (ts[5] >= ts[0]) {
                m_gpuStats.totalMs     += static_cast<f64>(ts[5] - ts[0]) * toMs;
                if (ts[1] >= ts[0]) m_gpuStats.csmMs       += static_cast<f64>(ts[1] - ts[0]) * toMs;
                if (ts[2] >= ts[1]) m_gpuStats.mainHdrMs   += static_cast<f64>(ts[2] - ts[1]) * toMs;
                if (ts[3] >= ts[2]) m_gpuStats.gtaoMs      += static_cast<f64>(ts[3] - ts[2]) * toMs;
                if (ts[4] >= ts[3]) m_gpuStats.bloomMs     += static_cast<f64>(ts[4] - ts[3]) * toMs;
                if (ts[5] >= ts[4]) m_gpuStats.compositeMs += static_cast<f64>(ts[5] - ts[4]) * toMs;
                ++m_gpuStats.sampleCount;
            }
        }
        frame.hasTimestamps = false;
    }

    u32 imageIndex = 0;
    const VkResult acquireRes = vkAcquireNextImageKHR(
        m_device, m_swapchain.handle(), std::numeric_limits<u64>::max(),
        frame.imageAvailableSemaphore, VK_NULL_HANDLE, &imageIndex
    );

    if (acquireRes == VK_ERROR_OUT_OF_DATE_KHR) {
        (void)recreateSwapchainAndDepth(window);
        return true;
    }
    if (acquireRes != VK_SUCCESS && acquireRes != VK_SUBOPTIMAL_KHR) {
        log::error("vkAcquireNextImageKHR failed (VkResult={})", static_cast<i32>(acquireRes));
        return false;
    }

    vkResetFences(m_device, 1, &frame.inFlightFence);
    vkResetCommandPool(m_device, frame.commandPool, 0);

    const VkImage     swapImage = m_swapchain.image(imageIndex);
    const VkImageView swapView  = m_swapchain.imageView(imageIndex);
    const VkExtent2D  extent    = m_swapchain.extent();

    GpuBuffer readbackBuf{};
    const bool doScreenshot = (screenshotOutPath != nullptr);
    if (doScreenshot) {
        const VkDeviceSize readbackBytes = static_cast<VkDeviceSize>(extent.width) * extent.height * 4u;
        if (!createGpuBuffer(*this, readbackBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, readbackBuf)) {
            log::warn("Failed to allocate screenshot readback buffer");
        }
    }

    VkCommandBuffer cmd = frame.commandBuffer;
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    if (frame.timestampPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, frame.timestampPool, 0, GPU_TIMESTAMP_COUNT);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, frame.timestampPool, 0);
        frame.hasTimestamps = true;
    }

    // Optional pre-pass (e.g., Cascaded Shadow Maps) recorded before main swapchain render pass
    if (prePassCallback) {
        prePassCallback(cmd, m_currentFrame, extent);
    }

    // Transition Color UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL & Depth UNDEFINED -> DEPTH_ATTACHMENT_OPTIMAL
    std::array<VkImageMemoryBarrier2, 2> preBarriers{};
    preBarriers[0].sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    preBarriers[0].srcStageMask                    = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    preBarriers[0].srcAccessMask                   = VK_ACCESS_2_NONE;
    preBarriers[0].dstStageMask                    = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    preBarriers[0].dstAccessMask                   = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    preBarriers[0].oldLayout                       = VK_IMAGE_LAYOUT_UNDEFINED;
    preBarriers[0].newLayout                       = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    preBarriers[0].srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    preBarriers[0].dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    preBarriers[0].image                           = swapImage;
    preBarriers[0].subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    preBarriers[0].subresourceRange.levelCount     = 1;
    preBarriers[0].subresourceRange.layerCount     = 1;

    preBarriers[1].sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    preBarriers[1].srcStageMask                    = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    preBarriers[1].srcAccessMask                   = VK_ACCESS_2_NONE;
    preBarriers[1].dstStageMask                    = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    preBarriers[1].dstAccessMask                   = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    preBarriers[1].oldLayout                       = VK_IMAGE_LAYOUT_UNDEFINED;
    preBarriers[1].newLayout                       = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    preBarriers[1].srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    preBarriers[1].dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    preBarriers[1].image                           = m_depthImage;
    preBarriers[1].subresourceRange.aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT;
    preBarriers[1].subresourceRange.levelCount     = 1;
    preBarriers[1].subresourceRange.layerCount     = 1;

    VkDependencyInfo preDep{};
    preDep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    preDep.imageMemoryBarrierCount = static_cast<u32>(preBarriers.size());
    preDep.pImageMemoryBarriers    = preBarriers.data();
    vkCmdPipelineBarrier2(cmd, &preDep);

    VkRenderingAttachmentInfo colorAtt{};
    colorAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAtt.imageView   = swapView;
    colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
    colorAtt.clearValue  = {{{0.14f, 0.52f, 0.88f, 1.0f}}};

    VkRenderingAttachmentInfo depthAtt{};
    depthAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAtt.imageView   = m_depthImageView;
    depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depthAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAtt.storeOp     = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depthAtt.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo renderInfo{};
    renderInfo.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderInfo.renderArea.offset    = {0, 0};
    renderInfo.renderArea.extent    = extent;
    renderInfo.layerCount           = 1;
    renderInfo.colorAttachmentCount = 1;
    renderInfo.pColorAttachments    = &colorAtt;
    renderInfo.pDepthAttachment     = &depthAtt;

    vkCmdBeginRendering(cmd, &renderInfo);

    VkViewport viewport{};
    viewport.x        = 0.0f;
    viewport.y        = 0.0f;
    viewport.width    = static_cast<f32>(extent.width);
    viewport.height   = static_cast<f32>(extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor{{0, 0}, extent};
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    if (renderCallback) {
        renderCallback(cmd, m_currentFrame, extent);
    }

    vkCmdEndRendering(cmd);

    if (frame.timestampPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, frame.timestampPool, 5);
    }

    if (doScreenshot && readbackBuf.valid()) {
        VkImageMemoryBarrier2 toTransfer{};
        toTransfer.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        toTransfer.srcStageMask                    = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        toTransfer.srcAccessMask                   = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        toTransfer.dstStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        toTransfer.dstAccessMask                   = VK_ACCESS_2_TRANSFER_READ_BIT;
        toTransfer.oldLayout                       = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        toTransfer.newLayout                       = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toTransfer.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.image                           = swapImage;
        toTransfer.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        toTransfer.subresourceRange.levelCount     = 1;
        toTransfer.subresourceRange.layerCount     = 1;

        VkDependencyInfo depT{};
        depT.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        depT.imageMemoryBarrierCount = 1;
        depT.pImageMemoryBarriers    = &toTransfer;
        vkCmdPipelineBarrier2(cmd, &depT);

        VkBufferImageCopy copy{};
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy.imageSubresource.layerCount = 1;
        copy.imageExtent                 = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, swapImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuf.buffer, 1, &copy);

        VkImageMemoryBarrier2 toPresent{};
        toPresent.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        toPresent.srcStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        toPresent.srcAccessMask                   = VK_ACCESS_2_TRANSFER_READ_BIT;
        toPresent.dstStageMask                    = VK_PIPELINE_STAGE_2_NONE;
        toPresent.dstAccessMask                   = VK_ACCESS_2_NONE;
        toPresent.oldLayout                       = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toPresent.newLayout                       = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        toPresent.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toPresent.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toPresent.image                           = swapImage;
        toPresent.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        toPresent.subresourceRange.levelCount     = 1;
        toPresent.subresourceRange.layerCount     = 1;

        depT.pImageMemoryBarriers = &toPresent;
        vkCmdPipelineBarrier2(cmd, &depT);
    } else {
        VkImageMemoryBarrier2 toPresent{};
        toPresent.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        toPresent.srcStageMask                    = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        toPresent.srcAccessMask                   = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        toPresent.dstStageMask                    = VK_PIPELINE_STAGE_2_NONE;
        toPresent.dstAccessMask                   = VK_ACCESS_2_NONE;
        toPresent.oldLayout                       = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        toPresent.newLayout                       = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        toPresent.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toPresent.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toPresent.image                           = swapImage;
        toPresent.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        toPresent.subresourceRange.levelCount     = 1;
        toPresent.subresourceRange.layerCount     = 1;

        VkDependencyInfo depP{};
        depP.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        depP.imageMemoryBarrierCount = 1;
        depP.pImageMemoryBarriers    = &toPresent;
        vkCmdPipelineBarrier2(cmd, &depP);
    }

    vkEndCommandBuffer(cmd);

    VkSemaphoreSubmitInfo waitSem{};
    waitSem.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    waitSem.semaphore = frame.imageAvailableSemaphore;
    waitSem.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkCommandBufferSubmitInfo cmdSubmit{};
    cmdSubmit.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmdSubmit.commandBuffer = cmd;

    const VkSemaphore renderFinished = m_swapchain.renderFinishedSemaphore(imageIndex);
    VkSemaphoreSubmitInfo signalSem{};
    signalSem.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signalSem.semaphore = renderFinished;
    signalSem.stageMask = doScreenshot ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkSubmitInfo2 submitInfo{};
    submitInfo.sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submitInfo.waitSemaphoreInfoCount   = 1;
    submitInfo.pWaitSemaphoreInfos      = &waitSem;
    submitInfo.commandBufferInfoCount   = 1;
    submitInfo.pCommandBufferInfos      = &cmdSubmit;
    submitInfo.signalSemaphoreInfoCount = 1;
    submitInfo.pSignalSemaphoreInfos    = &signalSem;

    if (vkQueueSubmit2(m_graphicsQueue, 1, &submitInfo, frame.inFlightFence) != VK_SUCCESS) {
        log::error("vkQueueSubmit2 failed");
        destroyGpuBuffer(m_allocator, readbackBuf);
        return false;
    }

    const VkSwapchainKHR swapchainHandle = m_swapchain.handle();
    VkPresentInfoKHR presentInfo{};
    presentInfo.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores    = &renderFinished;
    presentInfo.swapchainCount     = 1;
    presentInfo.pSwapchains        = &swapchainHandle;
    presentInfo.pImageIndices      = &imageIndex;

    const VkResult presentRes = vkQueuePresentKHR(m_presentQueue, &presentInfo);

    if (doScreenshot && readbackBuf.valid()) {
        vkWaitForFences(m_device, 1, &frame.inFlightFence, VK_TRUE, std::numeric_limits<u64>::max());
        vmaInvalidateAllocation(m_allocator, readbackBuf.allocation, 0, VK_WHOLE_SIZE);

        const usize pixelCount = static_cast<usize>(extent.width) * extent.height;
        std::vector<u8> rgba(pixelCount * 4u);
        const auto* src = static_cast<const u8*>(readbackBuf.mappedPtr);
        const bool isBgra = (m_swapchain.format() == VK_FORMAT_B8G8R8A8_SRGB ||
                             m_swapchain.format() == VK_FORMAT_B8G8R8A8_UNORM);
        for (usize i = 0; i < pixelCount; ++i) {
            if (isBgra) {
                rgba[i * 4 + 0] = src[i * 4 + 2];
                rgba[i * 4 + 1] = src[i * 4 + 1];
                rgba[i * 4 + 2] = src[i * 4 + 0];
                rgba[i * 4 + 3] = 255;
            } else {
                rgba[i * 4 + 0] = src[i * 4 + 0];
                rgba[i * 4 + 1] = src[i * 4 + 1];
                rgba[i * 4 + 2] = src[i * 4 + 2];
                rgba[i * 4 + 3] = 255;
            }
        }
        std::error_code ec;
        if (screenshotOutPath->has_parent_path()) {
            std::filesystem::create_directories(screenshotOutPath->parent_path(), ec);
        }
        const std::string outStr = screenshotOutPath->string();
        if (stbi_write_png(outStr.c_str(), static_cast<int>(extent.width), static_cast<int>(extent.height),
                           4, rgba.data(), static_cast<int>(extent.width * 4u))) {
            log::info("Screenshot saved to '{}' ({}x{})", outStr, extent.width, extent.height);
        } else {
            log::error("stbi_write_png failed for '{}'", outStr);
        }
        destroyGpuBuffer(m_allocator, readbackBuf);
    }

    if (presentRes == VK_ERROR_OUT_OF_DATE_KHR || presentRes == VK_SUBOPTIMAL_KHR || window.consumeResizedFlag()) {
        (void)recreateSwapchainAndDepth(window);
    } else if (presentRes != VK_SUCCESS) {
        log::error("vkQueuePresentKHR failed (VkResult={})", static_cast<i32>(presentRes));
        return false;
    }

    m_currentFrame = (m_currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
    return true;
}

void VulkanContext::shutdown() {
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);

        for (auto& frame : m_frames) {
            if (frame.timestampPool != VK_NULL_HANDLE) {
                vkDestroyQueryPool(m_device, frame.timestampPool, nullptr);
                frame.timestampPool = VK_NULL_HANDLE;
            }
            if (frame.inFlightFence != VK_NULL_HANDLE) {
                vkDestroyFence(m_device, frame.inFlightFence, nullptr);
                frame.inFlightFence = VK_NULL_HANDLE;
            }
            if (frame.imageAvailableSemaphore != VK_NULL_HANDLE) {
                vkDestroySemaphore(m_device, frame.imageAvailableSemaphore, nullptr);
                frame.imageAvailableSemaphore = VK_NULL_HANDLE;
            }
            if (frame.commandPool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(m_device, frame.commandPool, nullptr);
                frame.commandPool   = VK_NULL_HANDLE;
                frame.commandBuffer = VK_NULL_HANDLE;
            }
        }

        if (m_uploadFence != VK_NULL_HANDLE) {
            vkDestroyFence(m_device, m_uploadFence, nullptr);
            m_uploadFence = VK_NULL_HANDLE;
        }
        if (m_uploadPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(m_device, m_uploadPool, nullptr);
            m_uploadPool = VK_NULL_HANDLE;
            m_uploadCmd  = VK_NULL_HANDLE;
        }

        destroyDepthResources();
        m_swapchain.shutdown(m_device);

        if (m_allocator != nullptr) {
            vmaDestroyAllocator(m_allocator);
            m_allocator = nullptr;
        }

        vkDestroyDevice(m_device, nullptr);
        m_device        = VK_NULL_HANDLE;
        m_graphicsQueue = VK_NULL_HANDLE;
        m_presentQueue  = VK_NULL_HANDLE;
    }

    if (m_instance != VK_NULL_HANDLE) {
        if (m_surface != VK_NULL_HANDLE) {
            vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
            m_surface = VK_NULL_HANDLE;
        }
        if (m_debugMessenger != VK_NULL_HANDLE) {
            auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(m_instance, "vkDestroyDebugUtilsMessengerEXT")
            );
            if (destroyMessenger) {
                destroyMessenger(m_instance, m_debugMessenger, nullptr);
            }
            m_debugMessenger = VK_NULL_HANDLE;
        }
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }

    m_physicalDevice = VK_NULL_HANDLE;
}

} // namespace slime
