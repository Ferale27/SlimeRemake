#pragma once

#include "core/Types.hpp"

#include <array>
#include <filesystem>

#include <vulkan/vulkan.h>

struct VmaAllocation_T;
using VmaAllocation = VmaAllocation_T*;

namespace slime {

class VulkanContext;

// Self-contained HDR (B10G11R11F / RGBA16F fallback) + MSAA 4x + Half-Res GTAO + 4-Level Dual-Kawase Bloom + Stylized Composite.
class PostProcess {
public:
    static constexpr VkFormat              HDR_FORMAT_PREFERRED = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    static constexpr VkFormat              HDR_FORMAT_FALLBACK  = VK_FORMAT_R16G16B16A16_SFLOAT;
    static constexpr VkFormat              AO_FORMAT            = VK_FORMAT_R8_UNORM;
    static constexpr VkFormat              DEPTH_FORMAT         = VK_FORMAT_D32_SFLOAT;
    static constexpr VkSampleCountFlagBits MSAA_SAMPLES         = VK_SAMPLE_COUNT_4_BIT;
    static constexpr u32                   BLOOM_MIPS           = 4;

    PostProcess() = default;
    ~PostProcess() = default;

    PostProcess(const PostProcess&)            = delete;
    PostProcess& operator=(const PostProcess&) = delete;

    [[nodiscard]] bool init(
        VulkanContext&               vk,
        VkExtent2D                   extent,
        const std::filesystem::path& shadersDir
    );
    void shutdown(VulkanContext& vk);

    // Automatically rebuilds offscreen targets if the swapchain extent changed.
    [[nodiscard]] bool ensureSize(VulkanContext& vk, VkExtent2D extent);

    // 1. Begins the MSAA 4x HDR + Depth render pass (resolves into hdrResolve + depthResolve on end).
    void beginHdrMsaaPass(VkCommandBuffer cmd);

    // 2. Ends MSAA pass, runs half-res GTAO + bilateral blur + Dual-Kawase Bloom pyramid.
    void endHdrMsaaAndRunPost(
        VkCommandBuffer      cmd,
        f32                  fovYRad,
        f32                  zNear,
        f32                  zFar,
        const VulkanContext* vk         = nullptr,
        u32                  frameIndex = 0
    );

    // 3. Draws the final fullscreen composite (HDR * GTAO + Bloom -> Stylized Tone Map) inside the swapchain pass.
    void renderComposite(VkCommandBuffer cmd);

    [[nodiscard]] VkFormat              hdrFormat() const noexcept { return m_hdrFormat; }
    [[nodiscard]] VkFormat              depthFormat() const noexcept { return DEPTH_FORMAT; }
    [[nodiscard]] VkSampleCountFlagBits msaaSamples() const noexcept { return MSAA_SAMPLES; }

private:
    struct TargetImage {
        VkImage       image  = VK_NULL_HANDLE;
        VmaAllocation alloc  = nullptr;
        VkImageView   view   = VK_NULL_HANDLE;
        VkExtent2D    extent = {0, 0};
    };

    struct PostPushConstants {
        f32 p[8]{0.0f};
    };
    static_assert(sizeof(PostPushConstants) == 32);

    [[nodiscard]] bool createRenderTargets(VulkanContext& vk, VkExtent2D extent);
    void destroyRenderTargets(VulkanContext& vk);
    void updateDescriptorSets(VkDevice device);

    VkFormat   m_hdrFormat = HDR_FORMAT_FALLBACK;
    VkExtent2D m_extent{0, 0};

    TargetImage                         m_msaaColor{};
    TargetImage                         m_hdrResolve{};
    TargetImage                         m_msaaDepth{};
    TargetImage                         m_depthResolve{};
    TargetImage                         m_aoRaw{};
    TargetImage                         m_aoBlur{};
    std::array<TargetImage, BLOOM_MIPS> m_bloom{};

    VkSampler             m_linearClamp  = VK_NULL_HANDLE;
    VkSampler             m_nearestClamp = VK_NULL_HANDLE;
    VkDescriptorPool      m_descPool    = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_layout1Tex  = VK_NULL_HANDLE; // binding 0: tex0, binding 1: sampler
    VkDescriptorSetLayout m_layout2Tex  = VK_NULL_HANDLE; // binding 0: tex0, binding 1: tex1, binding 2: sampler
    VkDescriptorSetLayout m_layout3Tex  = VK_NULL_HANDLE; // binding 0: tex0, binding 1: tex1, binding 2: tex2, binding 3: sampler

    VkPipelineLayout m_pipeLayout1Tex = VK_NULL_HANDLE;
    VkPipelineLayout m_pipeLayout2Tex = VK_NULL_HANDLE;
    VkPipelineLayout m_pipeLayout3Tex = VK_NULL_HANDLE;

    VkDescriptorSet                           m_gtaoSet          = VK_NULL_HANDLE;
    VkDescriptorSet                           m_gtaoBlurSet      = VK_NULL_HANDLE;
    VkDescriptorSet                           m_bloomPrefilterSet = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, BLOOM_MIPS - 1> m_bloomDownSets{};
    std::array<VkDescriptorSet, BLOOM_MIPS - 1> m_bloomUpSets{};
    VkDescriptorSet                           m_compositeSet     = VK_NULL_HANDLE;

    VkPipeline m_gtaoPipeline           = VK_NULL_HANDLE;
    VkPipeline m_gtaoBlurPipeline       = VK_NULL_HANDLE;
    VkPipeline m_bloomPrefilterPipeline = VK_NULL_HANDLE;
    VkPipeline m_bloomDownPipeline      = VK_NULL_HANDLE;
    VkPipeline m_bloomUpPipeline        = VK_NULL_HANDLE;
    VkPipeline m_compositePipeline      = VK_NULL_HANDLE;
};

} // namespace slime
