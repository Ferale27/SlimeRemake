#include "rhi/PostProcess.hpp"
#include "core/Log.hpp"
#include "rhi/Pipeline.hpp"
#include "rhi/VulkanContext.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include <vk_mem_alloc.h>

namespace slime {

namespace {

bool createTargetImage(
    VmaAllocator          alloc,
    VkDevice              device,
    u32                   w,
    u32                   h,
    VkFormat              format,
    VkSampleCountFlagBits samples,
    VkImageUsageFlags     usage,
    VkImageAspectFlags    aspect,
    VkImage&              outImg,
    VmaAllocation&        outAlloc,
    VkImageView&          outView
) {
    VkImageCreateInfo imgInfo{};
    imgInfo.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgInfo.imageType     = VK_IMAGE_TYPE_2D;
    imgInfo.format        = format;
    imgInfo.extent        = {std::max(1u, w), std::max(1u, h), 1u};
    imgInfo.mipLevels     = 1;
    imgInfo.arrayLayers   = 1;
    imgInfo.samples       = samples;
    imgInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage         = usage;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateImage(alloc, &imgInfo, &allocInfo, &outImg, &outAlloc, nullptr) != VK_SUCCESS) {
        return false;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image                           = outImg;
    viewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format                          = format;
    viewInfo.subresourceRange.aspectMask     = aspect;
    viewInfo.subresourceRange.baseMipLevel   = 0;
    viewInfo.subresourceRange.levelCount     = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount     = 1;

    if (vkCreateImageView(device, &viewInfo, nullptr, &outView) != VK_SUCCESS) {
        vmaDestroyImage(alloc, outImg, outAlloc);
        outImg   = VK_NULL_HANDLE;
        outAlloc = nullptr;
        return false;
    }
    return true;
}

void transitionImg(
    VkCommandBuffer       cmd,
    VkImage               image,
    VkImageAspectFlags    aspect,
    VkImageLayout         oldLayout,
    VkImageLayout         newLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2        srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2        dstAccess
) {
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
    b.subresourceRange.baseMipLevel   = 0;
    b.subresourceRange.levelCount     = 1;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount     = 1;

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void setViewportScissor(VkCommandBuffer cmd, VkExtent2D ext) {
    VkViewport vp{0.0f, 0.0f, static_cast<f32>(ext.width), static_cast<f32>(ext.height), 0.0f, 1.0f};
    VkRect2D   sc{{0, 0}, ext};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

} // namespace

bool PostProcess::init(
    VulkanContext&               vk,
    VkExtent2D                   extent,
    const std::filesystem::path& shadersDir
) {
    VkDevice device = vk.device();

    // 1. Linear Clamp Sampler
    VkSamplerCreateInfo sampInfo{};
    sampInfo.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampInfo.magFilter    = VK_FILTER_LINEAR;
    sampInfo.minFilter    = VK_FILTER_LINEAR;
    sampInfo.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(device, &sampInfo, nullptr, &m_linearClamp) != VK_SUCCESS) {
        log::error("PostProcess: vkCreateSampler failed");
        return false;
    }

    // 2. Descriptor Set Layouts (1, 2, and 3 sampled images + 1 sampler)
    auto makeLayout = [&](u32 texCount, VkDescriptorSetLayout& outLayout) -> bool {
        std::vector<VkDescriptorSetLayoutBinding> b(texCount + 1u);
        for (u32 i = 0; i < texCount; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        }
        b[texCount] = {texCount, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = static_cast<u32>(b.size());
        ci.pBindings    = b.data();
        return vkCreateDescriptorSetLayout(device, &ci, nullptr, &outLayout) == VK_SUCCESS;
    };

    if (!makeLayout(1, m_layout1Tex) || !makeLayout(2, m_layout2Tex) || !makeLayout(3, m_layout3Tex)) {
        log::error("PostProcess: descriptor set layout creation failed");
        shutdown(vk);
        return false;
    }

    auto makePipeLayout = [&](VkDescriptorSetLayout setLayout, VkPipelineLayout& outPl) -> bool {
        VkPushConstantRange pr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostPushConstants)};
        VkPipelineLayoutCreateInfo ci{};
        ci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.setLayoutCount         = 1;
        ci.pSetLayouts            = &setLayout;
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges    = &pr;
        return vkCreatePipelineLayout(device, &ci, nullptr, &outPl) == VK_SUCCESS;
    };

    if (!makePipeLayout(m_layout1Tex, m_pipeLayout1Tex) ||
        !makePipeLayout(m_layout2Tex, m_pipeLayout2Tex) ||
        !makePipeLayout(m_layout3Tex, m_pipeLayout3Tex)) {
        log::error("PostProcess: pipeline layout creation failed");
        shutdown(vk);
        return false;
    }

    // 3. Descriptor Pool & Static Sets (gtao + gtaoBlur + prefilter + 3 down + 3 up + composite = 10 sets)
    std::array<VkDescriptorPoolSize, 2> poolSizes{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_SAMPLER,       12};

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets       = 12;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes.size());
    poolInfo.pPoolSizes    = poolSizes.data();
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        shutdown(vk);
        return false;
    }

    auto allocSet = [&](VkDescriptorSetLayout layout, VkDescriptorSet& outSet) -> bool {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = m_descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &layout;
        return vkAllocateDescriptorSets(device, &ai, &outSet) == VK_SUCCESS;
    };

    bool setsOk =
        allocSet(m_layout1Tex, m_gtaoSet) &&
        allocSet(m_layout2Tex, m_gtaoBlurSet) &&
        allocSet(m_layout1Tex, m_bloomPrefilterSet) &&
        allocSet(m_layout3Tex, m_compositeSet);
    for (u32 i = 0; i < BLOOM_MIPS - 1; ++i) {
        setsOk = setsOk && allocSet(m_layout1Tex, m_bloomDownSets[i]) && allocSet(m_layout1Tex, m_bloomUpSets[i]);
    }
    if (!setsOk) {
        shutdown(vk);
        return false;
    }

    // 4. Graphics Pipelines (fullscreen triangle, no vertex buffer, no depth)
    const auto fullVert = shadersDir / "post_fullscreen.vert.hlsl.spv";

    auto makePostPipe = [&](
        const std::filesystem::path& fragPath,
        VkPipelineLayout             layout,
        VkFormat                     colorFmt,
        BlendMode                    blend,
        VkFormat                     depthFmt,
        VkPipeline&                  outPipe
    ) -> bool {
        GraphicsPipelineDesc d{};
        d.vertSpvPath = fullVert;
        d.fragSpvPath = fragPath;
        d.layout      = layout;
        d.colorFormat = colorFmt;
        d.depthFormat = depthFmt;
        d.blendMode   = blend;
        d.vertexInput = VertexInputKind::None;
        d.depthTest   = false;
        d.depthWrite  = false;
        d.cullMode    = VK_CULL_MODE_NONE;
        return createGraphicsPipeline(device, d, outPipe);
    };

    if (!makePostPipe(shadersDir / "post_gtao.frag.hlsl.spv",            m_pipeLayout1Tex, AO_FORMAT,          BlendMode::Opaque,   VK_FORMAT_UNDEFINED, m_gtaoPipeline) ||
        !makePostPipe(shadersDir / "post_gtao_blur.frag.hlsl.spv",       m_pipeLayout2Tex, AO_FORMAT,          BlendMode::Opaque,   VK_FORMAT_UNDEFINED, m_gtaoBlurPipeline) ||
        !makePostPipe(shadersDir / "post_bloom_prefilter.frag.hlsl.spv", m_pipeLayout1Tex, HDR_FORMAT,         BlendMode::Opaque,   VK_FORMAT_UNDEFINED, m_bloomPrefilterPipeline) ||
        !makePostPipe(shadersDir / "post_bloom_down.frag.hlsl.spv",      m_pipeLayout1Tex, HDR_FORMAT,         BlendMode::Opaque,   VK_FORMAT_UNDEFINED, m_bloomDownPipeline) ||
        !makePostPipe(shadersDir / "post_bloom_up.frag.hlsl.spv",        m_pipeLayout1Tex, HDR_FORMAT,         BlendMode::Additive, VK_FORMAT_UNDEFINED, m_bloomUpPipeline) ||
        !makePostPipe(shadersDir / "post_composite.frag.hlsl.spv",       m_pipeLayout3Tex, vk.swapchainFormat(), BlendMode::Opaque, vk.depthFormat(),    m_compositePipeline)) {
        log::error("PostProcess: failed creating post-process pipelines");
        shutdown(vk);
        return false;
    }

    // 5. Render Targets & Descriptor Writes
    if (!createRenderTargets(vk, extent)) {
        shutdown(vk);
        return false;
    }

    log::info("PostProcess ready: HDR RGBA16F + MSAA 4x + Half-Res GTAO + 4-Level Dual-Kawase Bloom ({}x{})",
              m_extent.width, m_extent.height);
    return true;
}

bool PostProcess::createRenderTargets(VulkanContext& vk, VkExtent2D extent) {
    destroyRenderTargets(vk);

    const u32 w = std::max(1u, extent.width);
    const u32 h = std::max(1u, extent.height);
    m_extent = {w, h};

    VmaAllocator alloc  = vk.allocator();
    VkDevice     device = vk.device();

    const u32 hw = std::max(1u, w / 2u);
    const u32 hh = std::max(1u, h / 2u);

    m_msaaColor.extent    = {w, h};
    m_hdrResolve.extent   = {w, h};
    m_msaaDepth.extent    = {w, h};
    m_depthResolve.extent = {w, h};
    m_aoRaw.extent        = {hw, hh};
    m_aoBlur.extent       = {hw, hh};

    bool ok =
        createTargetImage(alloc, device, w, h, HDR_FORMAT, MSAA_SAMPLES,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, m_msaaColor.image, m_msaaColor.alloc, m_msaaColor.view) &&
        createTargetImage(alloc, device, w, h, HDR_FORMAT, VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, m_hdrResolve.image, m_hdrResolve.alloc, m_hdrResolve.view) &&
        createTargetImage(alloc, device, w, h, DEPTH_FORMAT, MSAA_SAMPLES,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT, m_msaaDepth.image, m_msaaDepth.alloc, m_msaaDepth.view) &&
        createTargetImage(alloc, device, w, h, DEPTH_FORMAT, VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT, m_depthResolve.image, m_depthResolve.alloc, m_depthResolve.view) &&
        createTargetImage(alloc, device, hw, hh, AO_FORMAT, VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, m_aoRaw.image, m_aoRaw.alloc, m_aoRaw.view) &&
        createTargetImage(alloc, device, hw, hh, AO_FORMAT, VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, m_aoBlur.image, m_aoBlur.alloc, m_aoBlur.view);

    u32 bw = hw;
    u32 bh = hh;
    for (u32 i = 0; i < BLOOM_MIPS && ok; ++i) {
        m_bloom[i].extent = {bw, bh};
        ok = createTargetImage(alloc, device, bw, bh, HDR_FORMAT, VK_SAMPLE_COUNT_1_BIT,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT, m_bloom[i].image, m_bloom[i].alloc, m_bloom[i].view);
        bw = std::max(1u, bw / 2u);
        bh = std::max(1u, bh / 2u);
    }

    if (!ok) {
        log::error("PostProcess: failed creating offscreen render targets ({}x{})", w, h);
        destroyRenderTargets(vk);
        return false;
    }

    updateDescriptorSets(device);
    return true;
}

void PostProcess::updateDescriptorSets(VkDevice device) {
    VkDescriptorImageInfo sampInfo{};
    sampInfo.sampler = m_linearClamp;

    auto write1 = [&](VkDescriptorSet set, VkImageView v0) {
        VkDescriptorImageInfo i0{VK_NULL_HANDLE, v0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        std::array<VkWriteDescriptorSet, 2> w{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &i0, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &sampInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(device, static_cast<u32>(w.size()), w.data(), 0, nullptr);
    };

    auto write2 = [&](VkDescriptorSet set, VkImageView v0, VkImageView v1) {
        VkDescriptorImageInfo i0{VK_NULL_HANDLE, v0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i1{VK_NULL_HANDLE, v1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        std::array<VkWriteDescriptorSet, 3> w{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &i0, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &i1, nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &sampInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(device, static_cast<u32>(w.size()), w.data(), 0, nullptr);
    };

    auto write3 = [&](VkDescriptorSet set, VkImageView v0, VkImageView v1, VkImageView v2) {
        VkDescriptorImageInfo i0{VK_NULL_HANDLE, v0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i1{VK_NULL_HANDLE, v1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i2{VK_NULL_HANDLE, v2, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        std::array<VkWriteDescriptorSet, 4> w{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &i0, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &i1, nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &i2, nullptr, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &sampInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(device, static_cast<u32>(w.size()), w.data(), 0, nullptr);
    };

    write1(m_gtaoSet, m_depthResolve.view);
    write2(m_gtaoBlurSet, m_aoRaw.view, m_depthResolve.view);
    write1(m_bloomPrefilterSet, m_hdrResolve.view);
    for (u32 i = 0; i < BLOOM_MIPS - 1; ++i) {
        write1(m_bloomDownSets[i], m_bloom[i].view);
        write1(m_bloomUpSets[i], m_bloom[i + 1].view);
    }
    write3(m_compositeSet, m_hdrResolve.view, m_aoBlur.view, m_bloom[0].view);
}

bool PostProcess::ensureSize(VulkanContext& vk, VkExtent2D extent) {
    if (extent.width == 0 || extent.height == 0) return true;
    if (extent.width == m_extent.width && extent.height == m_extent.height) return true;
    vk.waitIdle();
    return createRenderTargets(vk, extent);
}

void PostProcess::beginHdrMsaaPass(VkCommandBuffer cmd) {
    // Batch all 4 offscreen target transitions into a single vkCmdPipelineBarrier2
    std::array<VkImageMemoryBarrier2, 4> barriers{};
    auto fill = [](VkImageMemoryBarrier2& b, VkImage img, VkImageAspectFlags asp,
                   VkImageLayout oldL, VkImageLayout newL,
                   VkPipelineStageFlags2 srcS, VkAccessFlags2 srcA,
                   VkPipelineStageFlags2 dstS, VkAccessFlags2 dstA) {
        b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask                    = srcS;
        b.srcAccessMask                   = srcA;
        b.dstStageMask                    = dstS;
        b.dstAccessMask                   = dstA;
        b.oldLayout                       = oldL;
        b.newLayout                       = newL;
        b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        b.image                           = img;
        b.subresourceRange.aspectMask     = asp;
        b.subresourceRange.baseMipLevel   = 0;
        b.subresourceRange.levelCount     = 1;
        b.subresourceRange.baseArrayLayer = 0;
        b.subresourceRange.layerCount     = 1;
    };

    fill(barriers[0], m_msaaColor.image, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    fill(barriers[1], m_hdrResolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    fill(barriers[2], m_msaaDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_NONE,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

    fill(barriers[3], m_depthResolve.image, VK_IMAGE_ASPECT_DEPTH_BIT,
         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = static_cast<u32>(barriers.size());
    dep.pImageMemoryBarriers    = barriers.data();
    vkCmdPipelineBarrier2(cmd, &dep);

    VkRenderingAttachmentInfo colorAtt{};
    colorAtt.sType              = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAtt.imageView          = m_msaaColor.view;
    colorAtt.imageLayout        = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt.resolveMode        = VK_RESOLVE_MODE_AVERAGE_BIT;
    colorAtt.resolveImageView   = m_hdrResolve.view;
    colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt.loadOp             = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAtt.storeOp            = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colorAtt.clearValue         = {{{0.06f, 0.51f, 0.65f, 1.0f}}};

    VkRenderingAttachmentInfo depthAtt{};
    depthAtt.sType                   = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAtt.imageView               = m_msaaDepth.view;
    depthAtt.imageLayout             = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depthAtt.resolveMode             = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    depthAtt.resolveImageView        = m_depthResolve.view;
    depthAtt.resolveImageLayout      = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depthAtt.loadOp                  = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAtt.storeOp                 = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depthAtt.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo ri{};
    ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea.offset    = {0, 0};
    ri.renderArea.extent    = m_extent;
    ri.layerCount           = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments    = &colorAtt;
    ri.pDepthAttachment     = &depthAtt;

    vkCmdBeginRendering(cmd, &ri);
    setViewportScissor(cmd, m_extent);
}

void PostProcess::endHdrMsaaAndRunPost(
    VkCommandBuffer      cmd,
    f32                  fovYRad,
    f32                  zNear,
    f32                  zFar,
    const VulkanContext* vk,
    u32                  frameIndex
) {
    vkCmdEndRendering(cmd);
    if (vk) vk->writeGpuTimestamp(cmd, frameIndex, 2);

    // Batch resolved HDR Color, resolved Depth, AO Raw, and Bloom Mip 0 transitions into 1 barrier
    std::array<VkImageMemoryBarrier2, 4> postInitBarriers{};
    auto fillB = [](VkImageMemoryBarrier2& b, VkImage img, VkImageAspectFlags asp,
                    VkImageLayout oldL, VkImageLayout newL,
                    VkPipelineStageFlags2 srcS, VkAccessFlags2 srcA,
                    VkPipelineStageFlags2 dstS, VkAccessFlags2 dstA) {
        b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask                    = srcS;
        b.srcAccessMask                   = srcA;
        b.dstStageMask                    = dstS;
        b.dstAccessMask                   = dstA;
        b.oldLayout                       = oldL;
        b.newLayout                       = newL;
        b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        b.image                           = img;
        b.subresourceRange.aspectMask     = asp;
        b.subresourceRange.baseMipLevel   = 0;
        b.subresourceRange.levelCount     = 1;
        b.subresourceRange.baseArrayLayer = 0;
        b.subresourceRange.layerCount     = 1;
    };
    fillB(postInitBarriers[0], m_hdrResolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fillB(postInitBarriers[1], m_depthResolve.image, VK_IMAGE_ASPECT_DEPTH_BIT,
          VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fillB(postInitBarriers[2], m_aoRaw.image, VK_IMAGE_ASPECT_COLOR_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    fillB(postInitBarriers[3], m_bloom[0].image, VK_IMAGE_ASPECT_COLOR_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VkDependencyInfo postInitDep{};
    postInitDep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    postInitDep.imageMemoryBarrierCount = static_cast<u32>(postInitBarriers.size());
    postInitDep.pImageMemoryBarriers    = postInitBarriers.data();
    vkCmdPipelineBarrier2(cmd, &postInitDep);

    auto runFullPass = [&](
        const TargetImage&       dst,
        VkAttachmentLoadOp       loadOp,
        VkPipeline               pipe,
        VkPipelineLayout         layout,
        VkDescriptorSet          set,
        const PostPushConstants& pc
    ) {
        VkRenderingAttachmentInfo att{};
        att.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView   = dst.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp      = loadOp;
        att.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{};
        ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea.offset    = {0, 0};
        ri.renderArea.extent    = dst.extent;
        ri.layerCount           = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments    = &att;

        vkCmdBeginRendering(cmd, &ri);
        setViewportScissor(cmd, dst.extent);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };

    // 1. Half-Res GTAO
    {
        const f32 tanHalfFov = std::tan(fovYRad * 0.5f);
        const f32 aspect     = static_cast<f32>(m_extent.width) / static_cast<f32>(std::max(1u, m_extent.height));
        PostPushConstants pc{{
            tanHalfFov,
            aspect,
            zNear,
            zFar,
            1.0f / static_cast<f32>(m_aoRaw.extent.width),
            1.0f / static_cast<f32>(m_aoRaw.extent.height),
            0.85f, // world-space AO radius (meters)
            1.35f, // AO intensity power
        }};
        runFullPass(m_aoRaw, VK_ATTACHMENT_LOAD_OP_DONT_CARE, m_gtaoPipeline, m_pipeLayout1Tex, m_gtaoSet, pc);

        transitionImg(cmd, m_aoRaw.image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // 2. Half-Res Bilateral Blur for GTAO
    {
        transitionImg(cmd, m_aoBlur.image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        PostPushConstants pc{{
            1.0f / static_cast<f32>(m_aoBlur.extent.width),
            1.0f / static_cast<f32>(m_aoBlur.extent.height),
            zNear,
            zFar,
            0.0f, 0.0f, 0.0f, 0.0f,
        }};
        runFullPass(m_aoBlur, VK_ATTACHMENT_LOAD_OP_DONT_CARE, m_gtaoBlurPipeline, m_pipeLayout2Tex, m_gtaoBlurSet, pc);

        transitionImg(cmd, m_aoBlur.image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    if (vk) vk->writeGpuTimestamp(cmd, frameIndex, 3);

    // 3. Bloom Prefilter (HDR Resolve -> Bloom Mip 0)
    {
        PostPushConstants pc{{
            1.0f / static_cast<f32>(m_extent.width),
            1.0f / static_cast<f32>(m_extent.height),
            1.02f, // threshold (linear HDR — catches porch lamp, sun, bright specular & bright sky glow)
            0.45f, // soft knee
            0.0f, 0.0f, 0.0f, 0.0f,
        }};
        runFullPass(m_bloom[0], VK_ATTACHMENT_LOAD_OP_DONT_CARE, m_bloomPrefilterPipeline, m_pipeLayout1Tex, m_bloomPrefilterSet, pc);

        transitionImg(cmd, m_bloom[0].image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // 4. Dual-Kawase Bloom Downsample (Mip 0 -> 1 -> 2 -> 3)
    for (u32 i = 1; i < BLOOM_MIPS; ++i) {
        transitionImg(cmd, m_bloom[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        PostPushConstants pc{{
            1.0f / static_cast<f32>(m_bloom[i - 1].extent.width),
            1.0f / static_cast<f32>(m_bloom[i - 1].extent.height),
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        }};
        runFullPass(m_bloom[i], VK_ATTACHMENT_LOAD_OP_DONT_CARE, m_bloomDownPipeline, m_pipeLayout1Tex, m_bloomDownSets[i - 1], pc);

        transitionImg(cmd, m_bloom[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // 5. Dual-Kawase Bloom Upsample (Mip 3 -> 2 -> 1 -> 0, Additive accumulate)
    for (i32 i = static_cast<i32>(BLOOM_MIPS) - 2; i >= 0; --i) {
        const u32 idx = static_cast<u32>(i);
        transitionImg(cmd, m_bloom[idx].image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);

        PostPushConstants pc{{
            1.0f / static_cast<f32>(m_bloom[idx].extent.width),
            1.0f / static_cast<f32>(m_bloom[idx].extent.height),
            1.35f, // filter radius
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        }};
        runFullPass(m_bloom[idx], VK_ATTACHMENT_LOAD_OP_LOAD, m_bloomUpPipeline, m_pipeLayout1Tex, m_bloomUpSets[idx], pc);

        transitionImg(cmd, m_bloom[idx].image, VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    if (vk) vk->writeGpuTimestamp(cmd, frameIndex, 4);
}

void PostProcess::renderComposite(VkCommandBuffer cmd) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_compositePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeLayout3Tex, 0, 1, &m_compositeSet, 0, nullptr);
    PostPushConstants pc{{
        0.18f, // bloomStrength
        0.72f, // aoStrength (soft contact darkening without making the game gloomy)
        1.00f, // exposure
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    }};
    vkCmdPushConstants(cmd, m_pipeLayout3Tex, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void PostProcess::destroyRenderTargets(VulkanContext& vk) {
    VkDevice     device = vk.device();
    VmaAllocator alloc  = vk.allocator();

    auto destroyTarget = [&](TargetImage& t) {
        if (device != VK_NULL_HANDLE && t.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, t.view, nullptr);
            t.view = VK_NULL_HANDLE;
        }
        if (alloc != nullptr && t.image != VK_NULL_HANDLE) {
            vmaDestroyImage(alloc, t.image, t.alloc);
            t.image = VK_NULL_HANDLE;
            t.alloc = nullptr;
        }
        t.extent = {0, 0};
    };

    for (auto& b : m_bloom) destroyTarget(b);
    destroyTarget(m_aoBlur);
    destroyTarget(m_aoRaw);
    destroyTarget(m_depthResolve);
    destroyTarget(m_msaaDepth);
    destroyTarget(m_hdrResolve);
    destroyTarget(m_msaaColor);
    m_extent = {0, 0};
}

void PostProcess::shutdown(VulkanContext& vk) {
    destroyRenderTargets(vk);

    VkDevice device = vk.device();
    if (device != VK_NULL_HANDLE) {
        auto destroyPipe = [&](VkPipeline& p) {
            if (p != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        };
        destroyPipe(m_compositePipeline);
        destroyPipe(m_bloomUpPipeline);
        destroyPipe(m_bloomDownPipeline);
        destroyPipe(m_bloomPrefilterPipeline);
        destroyPipe(m_gtaoBlurPipeline);
        destroyPipe(m_gtaoPipeline);

        auto destroyPL = [&](VkPipelineLayout& pl) {
            if (pl != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, pl, nullptr);
                pl = VK_NULL_HANDLE;
            }
        };
        destroyPL(m_pipeLayout3Tex);
        destroyPL(m_pipeLayout2Tex);
        destroyPL(m_pipeLayout1Tex);

        if (m_descPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_descPool, nullptr);
            m_descPool = VK_NULL_HANDLE;
        }

        auto destroyDSL = [&](VkDescriptorSetLayout& dsl) {
            if (dsl != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, dsl, nullptr);
                dsl = VK_NULL_HANDLE;
            }
        };
        destroyDSL(m_layout3Tex);
        destroyDSL(m_layout2Tex);
        destroyDSL(m_layout1Tex);

        if (m_linearClamp != VK_NULL_HANDLE) {
            vkDestroySampler(device, m_linearClamp, nullptr);
            m_linearClamp = VK_NULL_HANDLE;
        }
    }
}

} // namespace slime
