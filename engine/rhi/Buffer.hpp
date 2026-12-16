#pragma once

#include "core/Types.hpp"

#include <vulkan/vulkan.h>

struct VmaAllocator_T;
struct VmaAllocation_T;
using VmaAllocator  = VmaAllocator_T*;
using VmaAllocation = VmaAllocation_T*;

namespace slime {

class VulkanContext;

enum class BufferAccess {
    DeviceOnly,
    HostWrite, // Sequential host-to-GPU writes (HOST_COHERENT)
    HostRead,  // Cached GPU-to-host readback (HOST_COHERENT + RANDOM access)
};

struct GpuBuffer {
    VkBuffer        buffer        = VK_NULL_HANDLE;
    VmaAllocation   allocation    = nullptr;
    VkDeviceSize    size          = 0;
    void*           mappedPtr     = nullptr;
    VkDeviceAddress deviceAddress = 0;

    [[nodiscard]] bool valid() const noexcept { return buffer != VK_NULL_HANDLE; }
};

[[nodiscard]] bool createGpuBuffer(
    VulkanContext&     vk,
    VkDeviceSize       size,
    VkBufferUsageFlags usage,
    BufferAccess       access,
    GpuBuffer&         outBuffer
);

[[nodiscard]] inline bool createGpuBuffer(
    VulkanContext&     vk,
    VkDeviceSize       size,
    VkBufferUsageFlags usage,
    bool               hostVisible,
    GpuBuffer&         outBuffer
) {
    return createGpuBuffer(vk, size, usage,
                           hostVisible ? BufferAccess::HostWrite : BufferAccess::DeviceOnly,
                           outBuffer);
}

[[nodiscard]] bool uploadToDeviceBuffer(
    VulkanContext&     vk,
    const void*        srcData,
    VkDeviceSize       size,
    VkBufferUsageFlags usage,
    GpuBuffer&         outBuffer
);

void destroyGpuBuffer(VmaAllocator allocator, GpuBuffer& buffer);

} // namespace slime
