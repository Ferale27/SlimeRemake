#include "rhi/Buffer.hpp"
#include "rhi/VulkanContext.hpp"
#include "core/Log.hpp"

#include <cstring>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4127 4189 4324)
#endif
#include <vk_mem_alloc.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace slime {

bool createGpuBuffer(
    VulkanContext&     vk,
    VkDeviceSize       size,
    VkBufferUsageFlags usage,
    BufferAccess       access,
    GpuBuffer&         outBuffer
) {
    outBuffer = {};
    if (size == 0) {
        log::error("createGpuBuffer: size must be > 0");
        return false;
    }

    VkBufferCreateInfo bufInfo{};
    bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size  = size;
    bufInfo.usage = usage;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    const bool mapped = (access != BufferAccess::DeviceOnly);
    if (access == BufferAccess::HostWrite) {
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                          VMA_ALLOCATION_CREATE_MAPPED_BIT;
        allocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    } else if (access == BufferAccess::HostRead) {
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                          VMA_ALLOCATION_CREATE_MAPPED_BIT;
        allocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }

    VmaAllocationInfo outInfo{};
    const VkResult res = vmaCreateBuffer(
        vk.allocator(), &bufInfo, &allocInfo, &outBuffer.buffer, &outBuffer.allocation, &outInfo);
    if (res != VK_SUCCESS) {
        log::error("vmaCreateBuffer failed (size={}, VkResult={})", size, static_cast<i32>(res));
        return false;
    }

    outBuffer.size      = size;
    outBuffer.mappedPtr = mapped ? outInfo.pMappedData : nullptr;

    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        VkBufferDeviceAddressInfo addrInfo{};
        addrInfo.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        addrInfo.buffer = outBuffer.buffer;
        outBuffer.deviceAddress = vkGetBufferDeviceAddress(vk.device(), &addrInfo);
    }

    return true;
}

bool uploadToDeviceBuffer(
    VulkanContext&     vk,
    const void*        srcData,
    VkDeviceSize       size,
    VkBufferUsageFlags usage,
    GpuBuffer&         outBuffer
) {
    GpuBuffer staging{};
    if (!createGpuBuffer(vk, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, staging)) {
        return false;
    }
    std::memcpy(staging.mappedPtr, srcData, static_cast<usize>(size));

    if (!createGpuBuffer(vk, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, outBuffer)) {
        destroyGpuBuffer(vk.allocator(), staging);
        return false;
    }

    const bool ok = vk.immediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy region{};
        region.size = size;
        vkCmdCopyBuffer(cmd, staging.buffer, outBuffer.buffer, 1, &region);
    });

    destroyGpuBuffer(vk.allocator(), staging);
    if (!ok) {
        destroyGpuBuffer(vk.allocator(), outBuffer);
        return false;
    }
    return true;
}

void destroyGpuBuffer(VmaAllocator allocator, GpuBuffer& buffer) {
    if (allocator && buffer.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator, buffer.buffer, buffer.allocation);
    }
    buffer = {};
}

} // namespace slime
