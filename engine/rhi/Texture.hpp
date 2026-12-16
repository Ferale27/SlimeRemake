#pragma once

#include "core/Types.hpp"
#include "rhi/Buffer.hpp"

#include <filesystem>
#include <vector>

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

struct StagedTextureUpload {
    GpuBuffer                 staging;
    VkImage                   image     = VK_NULL_HANDLE;
    u32                       width     = 0;
    u32                       height    = 0;
    u32                       mipLevels = 1;
    std::vector<VkDeviceSize> cpuMipOffsets; // non-empty when CPU alpha-coverage mips are staged
};

[[nodiscard]] bool stageTextureFromFile(
    VulkanContext&               vk,
    const std::filesystem::path& path,
    bool                         generateMipmaps,
    GpuTexture&                  outTexture,
    StagedTextureUpload&         outUpload,
    f32                          alphaCoverageCutoff = 0.0f,
    bool                         preferR8            = false
);

[[nodiscard]] bool flushTextureUploads(
    VulkanContext&                    vk,
    std::vector<StagedTextureUpload>& uploads
);

[[nodiscard]] bool loadTextureFromFile(
    VulkanContext&               vk,
    const std::filesystem::path& path,
    bool                         generateMipmaps,
    GpuTexture&                  outTexture,
    f32                          alphaCoverageCutoff = 0.0f,
    bool                         preferR8            = false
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
