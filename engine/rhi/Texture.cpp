#include "rhi/Texture.hpp"
#include "rhi/Buffer.hpp"
#include "rhi/VulkanContext.hpp"
#include "core/Log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4127 4189 4324 4505)
#endif
#include <vk_mem_alloc.h>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace slime {

namespace {

bool createTextureFromRgba8(
    VulkanContext& vk,
    const u8*      pixels,
    u32            width,
    u32            height,
    bool           generateMipmaps,
    GpuTexture&    outTexture
) {
    outTexture = {};
    const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM; // Unity Gamma space exact sampling
    const u32 maxDim = std::max(width, height);
    const u32 mipLevels = generateMipmaps
        ? (static_cast<u32>(std::floor(std::log2(static_cast<f64>(maxDim)))) + 1u)
        : 1u;

    const VkDeviceSize byteSize = static_cast<VkDeviceSize>(width) * height * 4u;
    GpuBuffer staging{};
    if (!createGpuBuffer(vk, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, staging)) {
        return false;
    }
    std::memcpy(staging.mappedPtr, pixels, static_cast<usize>(byteSize));

    VkImageCreateInfo imgInfo{};
    imgInfo.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgInfo.imageType     = VK_IMAGE_TYPE_2D;
    imgInfo.format        = format;
    imgInfo.extent        = {width, height, 1};
    imgInfo.mipLevels     = mipLevels;
    imgInfo.arrayLayers   = 1;
    imgInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
    imgInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            (mipLevels > 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
    imgInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;

    if (vmaCreateImage(vk.allocator(), &imgInfo, &allocInfo, &outTexture.image, &outTexture.allocation, nullptr) != VK_SUCCESS) {
        log::error("vmaCreateImage failed ({}x{}, mips={})", width, height, mipLevels);
        destroyGpuBuffer(vk.allocator(), staging);
        return false;
    }

    const bool ok = vk.immediateSubmit([&](VkCommandBuffer cmd) {
        // Transition all mips UNDEFINED -> TRANSFER_DST_OPTIMAL
        VkImageMemoryBarrier2 toDst{};
        toDst.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        toDst.srcStageMask                    = VK_PIPELINE_STAGE_2_NONE;
        toDst.srcAccessMask                   = VK_ACCESS_2_NONE;
        toDst.dstStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        toDst.dstAccessMask                   = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        toDst.oldLayout                       = VK_IMAGE_LAYOUT_UNDEFINED;
        toDst.newLayout                       = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toDst.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toDst.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        toDst.image                           = outTexture.image;
        toDst.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        toDst.subresourceRange.baseMipLevel   = 0;
        toDst.subresourceRange.levelCount     = mipLevels;
        toDst.subresourceRange.baseArrayLayer = 0;
        toDst.subresourceRange.layerCount     = 1;

        VkDependencyInfo dep{};
        dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers    = &toDst;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkBufferImageCopy copy{};
        copy.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        copy.imageSubresource.mipLevel       = 0;
        copy.imageSubresource.baseArrayLayer = 0;
        copy.imageSubresource.layerCount     = 1;
        copy.imageExtent                     = {width, height, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, outTexture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

        i32 mipW = static_cast<i32>(width);
        i32 mipH = static_cast<i32>(height);

        for (u32 i = 1; i < mipLevels; ++i) {
            // Transition mip (i-1) TRANSFER_DST -> TRANSFER_SRC
            VkImageMemoryBarrier2 toSrc{};
            toSrc.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            toSrc.srcStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            toSrc.srcAccessMask                   = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toSrc.dstStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            toSrc.dstAccessMask                   = VK_ACCESS_2_TRANSFER_READ_BIT;
            toSrc.oldLayout                       = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toSrc.newLayout                       = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            toSrc.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            toSrc.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            toSrc.image                           = outTexture.image;
            toSrc.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
            toSrc.subresourceRange.baseMipLevel   = i - 1;
            toSrc.subresourceRange.levelCount     = 1;
            toSrc.subresourceRange.baseArrayLayer = 0;
            toSrc.subresourceRange.layerCount     = 1;
            dep.pImageMemoryBarriers = &toSrc;
            vkCmdPipelineBarrier2(cmd, &dep);

            const i32 nextW = std::max(1, mipW / 2);
            const i32 nextH = std::max(1, mipH / 2);

            VkImageBlit blit{};
            blit.srcOffsets[0]                 = {0, 0, 0};
            blit.srcOffsets[1]                 = {mipW, mipH, 1};
            blit.srcSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.srcSubresource.mipLevel       = i - 1;
            blit.srcSubresource.baseArrayLayer = 0;
            blit.srcSubresource.layerCount     = 1;
            blit.dstOffsets[0]                 = {0, 0, 0};
            blit.dstOffsets[1]                 = {nextW, nextH, 1};
            blit.dstSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.dstSubresource.mipLevel       = i;
            blit.dstSubresource.baseArrayLayer = 0;
            blit.dstSubresource.layerCount     = 1;

            vkCmdBlitImage(
                cmd,
                outTexture.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                outTexture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, &blit, VK_FILTER_LINEAR
            );

            // Transition mip (i-1) TRANSFER_SRC -> SHADER_READ_ONLY
            VkImageMemoryBarrier2 toRead{};
            toRead.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            toRead.srcStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            toRead.srcAccessMask                   = VK_ACCESS_2_TRANSFER_READ_BIT;
            toRead.dstStageMask                    = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            toRead.dstAccessMask                   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            toRead.oldLayout                       = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            toRead.newLayout                       = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            toRead.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            toRead.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            toRead.image                           = outTexture.image;
            toRead.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
            toRead.subresourceRange.baseMipLevel   = i - 1;
            toRead.subresourceRange.levelCount     = 1;
            toRead.subresourceRange.baseArrayLayer = 0;
            toRead.subresourceRange.layerCount     = 1;
            dep.pImageMemoryBarriers = &toRead;
            vkCmdPipelineBarrier2(cmd, &dep);

            mipW = nextW;
            mipH = nextH;
        }

        // Transition last mip TRANSFER_DST -> SHADER_READ_ONLY
        VkImageMemoryBarrier2 lastToRead{};
        lastToRead.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        lastToRead.srcStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        lastToRead.srcAccessMask                   = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        lastToRead.dstStageMask                    = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        lastToRead.dstAccessMask                   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        lastToRead.oldLayout                       = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        lastToRead.newLayout                       = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        lastToRead.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        lastToRead.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        lastToRead.image                           = outTexture.image;
        lastToRead.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        lastToRead.subresourceRange.baseMipLevel   = mipLevels - 1;
        lastToRead.subresourceRange.levelCount     = 1;
        lastToRead.subresourceRange.baseArrayLayer = 0;
        lastToRead.subresourceRange.layerCount     = 1;
        dep.pImageMemoryBarriers = &lastToRead;
        vkCmdPipelineBarrier2(cmd, &dep);
    });

    destroyGpuBuffer(vk.allocator(), staging);
    if (!ok) {
        destroyGpuTexture(vk.device(), vk.allocator(), outTexture);
        return false;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image                           = outTexture.image;
    viewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format                          = format;
    viewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel   = 0;
    viewInfo.subresourceRange.levelCount     = mipLevels;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount     = 1;

    if (vkCreateImageView(vk.device(), &viewInfo, nullptr, &outTexture.view) != VK_SUCCESS) {
        log::error("vkCreateImageView failed for texture");
        destroyGpuTexture(vk.device(), vk.allocator(), outTexture);
        return false;
    }

    outTexture.width     = width;
    outTexture.height    = height;
    outTexture.mipLevels = mipLevels;
    outTexture.format    = format;
    return true;
}

} // namespace

bool loadTextureFromFile(
    VulkanContext&               vk,
    const std::filesystem::path& path,
    bool                         generateMipmaps,
    GpuTexture&                  outTexture
) {
    int w = 0;
    int h = 0;
    int comp = 0;
    const std::string pathStr = path.string();
    stbi_uc* pixels = stbi_load(pathStr.c_str(), &w, &h, &comp, STBI_rgb_alpha);
    if (!pixels || w <= 0 || h <= 0) {
        log::error("stbi_load failed for '{}': {}", pathStr, stbi_failure_reason());
        return false;
    }

    const bool ok = createTextureFromRgba8(
        vk, pixels, static_cast<u32>(w), static_cast<u32>(h), generateMipmaps, outTexture);
    stbi_image_free(pixels);
    return ok;
}

bool createSolidTexture(
    VulkanContext& vk,
    u8             r,
    u8             g,
    u8             b,
    u8             a,
    GpuTexture&    outTexture
) {
    const u8 rgba[4] = {r, g, b, a};
    return createTextureFromRgba8(vk, rgba, 1, 1, false, outTexture);
}

void destroyGpuTexture(VkDevice device, VmaAllocator allocator, GpuTexture& tex) {
    if (device != VK_NULL_HANDLE && tex.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, tex.view, nullptr);
    }
    if (allocator && tex.image != VK_NULL_HANDLE) {
        vmaDestroyImage(allocator, tex.image, tex.allocation);
    }
    tex = {};
}

} // namespace slime
