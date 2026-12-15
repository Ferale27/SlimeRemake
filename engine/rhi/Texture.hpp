#pragma once

#include "core/Types.hpp"

#include <filesystem>

#include <vulkan/vulkan.h>

struct VmaAllocator_T;
struct VmaAllocation_T;
using VmaAllocator  = VmaAllocator_T*;
using VmaAllocation = VmaAllocation_T*;

namespace slime {

class VulkanContext;

struct GpuTexture {
    VkImage       image      = VK_NULL_HANDLE;
    VkImageView   view       = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    u32           width      = 0;
    u32           height     = 0;
    u32           mipLevels  = 1;
    VkFormat      format     = VK_FORMAT_UNDEFINED;

    [[nodiscard]] bool valid() const noexcept { return image != VK_NULL_HANDLE; }
};

[[nodiscard]] bool loadTextureFromFile(
    VulkanContext&               vk,
    const std::filesystem::path& path,
    bool                         generateMipmaps,
    GpuTexture&                  outTexture,
    f32                          alphaCoverageCutoff = 0.0f
);

[[nodiscard]] bool createSolidTexture(
    VulkanContext& vk,
    u8             r,
    u8             g,
    u8             b,
    u8             a,
    GpuTexture&    outTexture
);

void destroyGpuTexture(VkDevice device, VmaAllocator allocator, GpuTexture& tex);

} // namespace slime
