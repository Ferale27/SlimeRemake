#include "rhi/Texture.hpp"
#include "rhi/Buffer.hpp"
#include "rhi/VulkanContext.hpp"
#include "core/Log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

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

// Builds alpha-coverage-preserving mipmaps on CPU for foliage/grass cutout textures.
// 1. Alpha-weighted RGB box filter prevents dark fringe bleeding from transparent pixels.
// 2. Binary-searched alpha scale preserves mip 0 coverage fraction so distant trees/grass never thin out.
std::vector<std::vector<u8>> buildAlphaCoverageMips(
    const u8* pixels,
    u32       width,
    u32       height,
    u32       mipLevels,
    f32       cutoff
) {
    std::vector<std::vector<u8>> mips(mipLevels);
    mips[0].assign(pixels, pixels + static_cast<usize>(width) * height * 4u);

    const f32 cutoff255 = std::clamp(cutoff, 0.05f, 0.95f) * 255.0f;
    u64 passCount0 = 0;
    const usize pxCount0 = static_cast<usize>(width) * height;
    for (usize i = 0; i < pxCount0; ++i) {
        if (static_cast<f32>(pixels[i * 4u + 3u]) >= cutoff255) ++passCount0;
    }
    const f32 targetCoverage = static_cast<f32>(passCount0) / static_cast<f32>(std::max<usize>(1u, pxCount0));

    u32 prevW = width;
    u32 prevH = height;
    for (u32 m = 1; m < mipLevels; ++m) {
        const u32 curW = std::max(1u, prevW / 2u);
        const u32 curH = std::max(1u, prevH / 2u);
        const auto& src = mips[m - 1];
        auto& dst = mips[m];
        dst.resize(static_cast<usize>(curW) * curH * 4u);

        std::vector<f32> rawAlphas(static_cast<usize>(curW) * curH);
        for (u32 y = 0; y < curH; ++y) {
            const u32 sy0 = std::min(prevH - 1u, y * 2u);
            const u32 sy1 = std::min(prevH - 1u, y * 2u + 1u);
            for (u32 x = 0; x < curW; ++x) {
                const u32 sx0 = std::min(prevW - 1u, x * 2u);
                const u32 sx1 = std::min(prevW - 1u, x * 2u + 1u);

                const u32 idx[4] = {
                    (sy0 * prevW + sx0) * 4u,
                    (sy0 * prevW + sx1) * 4u,
                    (sy1 * prevW + sx0) * 4u,
                    (sy1 * prevW + sx1) * 4u,
                };

                f32 sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumW = 0.0f;
                f32 avgR = 0.0f, avgG = 0.0f, avgB = 0.0f, avgA = 0.0f;
                for (u32 k = 0; k < 4u; ++k) {
                    const f32 r = static_cast<f32>(src[idx[k] + 0u]);
                    const f32 g = static_cast<f32>(src[idx[k] + 1u]);
                    const f32 b = static_cast<f32>(src[idx[k] + 2u]);
                    const f32 a = static_cast<f32>(src[idx[k] + 3u]);
                    const f32 w = a + 1e-3f;
                    sumR += r * w;
                    sumG += g * w;
                    sumB += b * w;
                    sumW += w;
                    avgR += r;
                    avgG += g;
                    avgB += b;
                    avgA += a;
                }

                const usize outIdx = (static_cast<usize>(y) * curW + x) * 4u;
                if (sumW > 0.01f) {
                    dst[outIdx + 0u] = static_cast<u8>(std::clamp(sumR / sumW + 0.5f, 0.0f, 255.0f));
                    dst[outIdx + 1u] = static_cast<u8>(std::clamp(sumG / sumW + 0.5f, 0.0f, 255.0f));
                    dst[outIdx + 2u] = static_cast<u8>(std::clamp(sumB / sumW + 0.5f, 0.0f, 255.0f));
                } else {
                    dst[outIdx + 0u] = static_cast<u8>(std::clamp(avgR * 0.25f + 0.5f, 0.0f, 255.0f));
                    dst[outIdx + 1u] = static_cast<u8>(std::clamp(avgG * 0.25f + 0.5f, 0.0f, 255.0f));
                    dst[outIdx + 2u] = static_cast<u8>(std::clamp(avgB * 0.25f + 0.5f, 0.0f, 255.0f));
                }
                rawAlphas[static_cast<usize>(y) * curW + x] = avgA * 0.25f;
            }
        }

        // Binary search alpha scale to preserve mip 0 coverage
        f32 lo = 0.5f;
        f32 hi = 2.5f;
        f32 bestScale = 1.0f;
        if (targetCoverage > 0.01f && targetCoverage < 0.99f) {
            const usize cnt = rawAlphas.size();
            for (int iter = 0; iter < 10; ++iter) {
                const f32 mid = 0.5f * (lo + hi);
                u64 pass = 0;
                for (usize i = 0; i < cnt; ++i) {
                    if (rawAlphas[i] * mid >= cutoff255) ++pass;
                }
                const f32 cov = static_cast<f32>(pass) / static_cast<f32>(std::max<usize>(1u, cnt));
                if (cov < targetCoverage) lo = mid;
                else                      hi = mid;
                bestScale = mid;
            }
        }

        for (usize i = 0; i < rawAlphas.size(); ++i) {
            dst[i * 4u + 3u] = static_cast<u8>(std::clamp(rawAlphas[i] * bestScale + 0.5f, 0.0f, 255.0f));
        }

        prevW = curW;
        prevH = curH;
    }
    return mips;
}

bool createTextureFromRgba8(
    VulkanContext& vk,
    const u8*      pixels,
    u32            width,
    u32            height,
    bool           generateMipmaps,
    GpuTexture&    outTexture,
    f32            alphaCoverageCutoff = 0.0f
) {
    outTexture = {};
    const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM; // Unity Gamma space exact sampling
    const u32 maxDim = std::max(width, height);
    const u32 mipLevels = generateMipmaps
        ? (static_cast<u32>(std::floor(std::log2(static_cast<f64>(maxDim)))) + 1u)
        : 1u;
    const bool useCpuAlphaMips = (mipLevels > 1u && alphaCoverageCutoff > 0.0f);

    std::vector<std::vector<u8>> cpuMips;
    std::vector<VkDeviceSize>    mipOffsets;
    VkDeviceSize byteSize = static_cast<VkDeviceSize>(width) * height * 4u;
    if (useCpuAlphaMips) {
        cpuMips = buildAlphaCoverageMips(pixels, width, height, mipLevels, alphaCoverageCutoff);
        mipOffsets.resize(mipLevels);
        byteSize = 0;
        for (u32 m = 0; m < mipLevels; ++m) {
            mipOffsets[m] = byteSize;
            byteSize += static_cast<VkDeviceSize>(cpuMips[m].size());
        }
    }

    GpuBuffer staging{};
    if (!createGpuBuffer(vk, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, staging)) {
        return false;
    }
    if (useCpuAlphaMips) {
        auto* dstBase = static_cast<u8*>(staging.mappedPtr);
        for (u32 m = 0; m < mipLevels; ++m) {
            std::memcpy(dstBase + mipOffsets[m], cpuMips[m].data(), cpuMips[m].size());
        }
    } else {
        std::memcpy(staging.mappedPtr, pixels, static_cast<usize>(byteSize));
    }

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
                            ((mipLevels > 1 && !useCpuAlphaMips) ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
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

        if (useCpuAlphaMips) {
            std::vector<VkBufferImageCopy> copies(mipLevels);
            u32 mw = width;
            u32 mh = height;
            for (u32 m = 0; m < mipLevels; ++m) {
                copies[m].bufferOffset                    = mipOffsets[m];
                copies[m].imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
                copies[m].imageSubresource.mipLevel       = m;
                copies[m].imageSubresource.baseArrayLayer = 0;
                copies[m].imageSubresource.layerCount     = 1;
                copies[m].imageExtent                     = {mw, mh, 1};
                mw = std::max(1u, mw / 2u);
                mh = std::max(1u, mh / 2u);
            }
            vkCmdCopyBufferToImage(cmd, staging.buffer, outTexture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<u32>(copies.size()), copies.data());

            VkImageMemoryBarrier2 allToRead{};
            allToRead.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            allToRead.srcStageMask                    = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            allToRead.srcAccessMask                   = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            allToRead.dstStageMask                    = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            allToRead.dstAccessMask                   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            allToRead.oldLayout                       = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            allToRead.newLayout                       = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            allToRead.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            allToRead.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            allToRead.image                           = outTexture.image;
            allToRead.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
            allToRead.subresourceRange.baseMipLevel   = 0;
            allToRead.subresourceRange.levelCount     = mipLevels;
            allToRead.subresourceRange.baseArrayLayer = 0;
            allToRead.subresourceRange.layerCount     = 1;
            dep.pImageMemoryBarriers = &allToRead;
            vkCmdPipelineBarrier2(cmd, &dep);
            return;
        }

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
    GpuTexture&                  outTexture,
    f32                          alphaCoverageCutoff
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
        vk, pixels, static_cast<u32>(w), static_cast<u32>(h), generateMipmaps, outTexture, alphaCoverageCutoff);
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
