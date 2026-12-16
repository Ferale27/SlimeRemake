#pragma once

#include "core/Types.hpp"
#include "rhi/Texture.hpp"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

namespace slime {

class VulkanContext;

class BindlessHeap {
public:
    static constexpr u32 MAX_TEXTURES   = 1024;
    static constexpr u32 SAMPLER_REPEAT = 0;
    static constexpr u32 SAMPLER_CLAMP  = 1;

    BindlessHeap() = default;
    ~BindlessHeap() = default;

    BindlessHeap(const BindlessHeap&)            = delete;
    BindlessHeap& operator=(const BindlessHeap&) = delete;

    [[nodiscard]] bool init(VulkanContext& vk);
    void shutdown(VulkanContext& vk);

    void beginBatch() noexcept { m_batching = true; }
    [[nodiscard]] bool flushBatch(VulkanContext& vk);

    [[nodiscard]] u32 loadTexture(
        VulkanContext&               vk,
        const std::filesystem::path& path,
        bool                         generateMipmaps      = true,
        f32                          alphaCoverageCutoff  = 0.0f,
        bool                         preferR8             = false
    );
    [[nodiscard]] u32 whiteTextureIndex() const noexcept { return m_whiteTexIndex; }
    [[nodiscard]] u32 blackTextureIndex() const noexcept { return m_blackTexIndex; }

    [[nodiscard]] VkDescriptorSetLayout layout() const noexcept { return m_layout; }
    [[nodiscard]] VkDescriptorSet       descriptorSet() const noexcept { return m_set; }

private:
    u32 registerTexture(VkDevice device, GpuTexture&& tex);

    VkDescriptorSetLayout m_layout        = VK_NULL_HANDLE;
    VkDescriptorPool      m_pool          = VK_NULL_HANDLE;
    VkDescriptorSet       m_set           = VK_NULL_HANDLE;
    VkSampler             m_samplerRepeat = VK_NULL_HANDLE;
    VkSampler             m_samplerClamp  = VK_NULL_HANDLE;

    std::vector<GpuTexture>              m_textures;
    std::vector<StagedTextureUpload>     m_pendingUploads;
    std::unordered_map<std::string, u32> m_pathCache;
    u32                                  m_whiteTexIndex = 0;
    u32                                  m_blackTexIndex = 1;
    bool                                 m_batching      = false;
    u32                                  m_batchR8Count  = 0;
};

} // namespace slime
