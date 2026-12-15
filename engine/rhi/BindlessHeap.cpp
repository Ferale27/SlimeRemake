#include "rhi/BindlessHeap.hpp"
#include "rhi/VulkanContext.hpp"
#include "core/Log.hpp"

#include <algorithm>
#include <array>

namespace slime {

bool BindlessHeap::init(VulkanContext& vk) {
    VkDevice device = vk.device();

    // 1. Create Linear Repeat & Linear Clamp samplers
    VkSamplerCreateInfo sampInfo{};
    sampInfo.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampInfo.magFilter    = VK_FILTER_LINEAR;
    sampInfo.minFilter    = VK_FILTER_LINEAR;
    sampInfo.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampInfo.minLod       = 0.0f;
    sampInfo.maxLod       = VK_LOD_CLAMP_NONE;
    if (vk.samplerAnisotropyEnabled()) {
        sampInfo.anisotropyEnable = VK_TRUE;
        sampInfo.maxAnisotropy    = std::min(16.0f, vk.maxSamplerAnisotropy());
    }

    if (vkCreateSampler(device, &sampInfo, nullptr, &m_samplerRepeat) != VK_SUCCESS) {
        log::error("Failed to create repeat sampler");
        return false;
    }

    sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(device, &sampInfo, nullptr, &m_samplerClamp) != VK_SUCCESS) {
        log::error("Failed to create clamp sampler");
        shutdown(vk);
        return false;
    }

    // 2. Bindless DescriptorSetLayout (binding 0 = 2 samplers, binding 1 = 256 sampled images)
    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    bindings[0].binding         = 0;
    bindings[0].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[0].descriptorCount = 2;
    bindings[0].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;

    bindings[1].binding         = 1;
    bindings[1].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[1].descriptorCount = MAX_TEXTURES;
    bindings[1].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;

    std::array<VkDescriptorBindingFlags, 2> bindingFlags = {
        0u,
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
    };

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
    flagsInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    flagsInfo.bindingCount  = static_cast<u32>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.pNext        = &flagsInfo;
    layoutInfo.bindingCount = static_cast<u32>(bindings.size());
    layoutInfo.pBindings    = bindings.data();

    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_layout) != VK_SUCCESS) {
        log::error("Failed to create Bindless VkDescriptorSetLayout");
        shutdown(vk);
        return false;
    }

    // 3. Descriptor Pool + Set
    std::array<VkDescriptorPoolSize, 2> poolSizes{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_SAMPLER, 2};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MAX_TEXTURES};

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets       = 1;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes.size());
    poolInfo.pPoolSizes    = poolSizes.data();

    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool) != VK_SUCCESS) {
        log::error("Failed to create Bindless VkDescriptorPool");
        shutdown(vk);
        return false;
    }

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool     = m_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts        = &m_layout;

    if (vkAllocateDescriptorSets(device, &allocInfo, &m_set) != VK_SUCCESS) {
        log::error("Failed to allocate Bindless VkDescriptorSet");
        shutdown(vk);
        return false;
    }

    // Write the 2 samplers into binding 0
    std::array<VkDescriptorImageInfo, 2> sampInfos{};
    sampInfos[SAMPLER_REPEAT].sampler = m_samplerRepeat;
    sampInfos[SAMPLER_CLAMP].sampler  = m_samplerClamp;

    VkWriteDescriptorSet write{};
    write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet          = m_set;
    write.dstBinding      = 0;
    write.dstArrayElement = 0;
    write.descriptorCount = 2;
    write.descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo      = sampInfos.data();
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    // 4. Default fallback 1x1 white & black textures
    GpuTexture whiteTex{};
    GpuTexture blackTex{};
    if (!createSolidTexture(vk, 255, 255, 255, 255, whiteTex) ||
        !createSolidTexture(vk, 0, 0, 0, 255, blackTex)) {
        shutdown(vk);
        return false;
    }
    m_whiteTexIndex = registerTexture(device, std::move(whiteTex));
    m_blackTexIndex = registerTexture(device, std::move(blackTex));

    return true;
}

u32 BindlessHeap::registerTexture(VkDevice device, GpuTexture&& tex) {
    const u32 index = static_cast<u32>(m_textures.size());
    m_textures.push_back(tex);

    VkDescriptorImageInfo imgInfo{};
    imgInfo.imageView   = tex.view;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet write{};
    write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet          = m_set;
    write.dstBinding      = 1;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo      = &imgInfo;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    return index;
}

u32 BindlessHeap::loadTexture(
    VulkanContext&               vk,
    const std::filesystem::path& path,
    bool                         generateMipmaps,
    f32                          alphaCoverageCutoff
) {
    const std::string key = path.lexically_normal().string() + (generateMipmaps ? "|mip" : "|nomip")
                            + (alphaCoverageCutoff > 0.0f ? "|acov" : "");
    if (auto it = m_pathCache.find(key); it != m_pathCache.end()) {
        return it->second;
    }
    if (m_textures.size() >= MAX_TEXTURES) {
        log::error("BindlessHeap full (MAX_TEXTURES={})", MAX_TEXTURES);
        return m_whiteTexIndex;
    }

    GpuTexture tex{};
    if (!loadTextureFromFile(vk, path, generateMipmaps, tex, alphaCoverageCutoff)) {
        log::warn("Falling back to white texture for '{}'", path.string());
        return m_whiteTexIndex;
    }

    const u32 idx = registerTexture(vk.device(), std::move(tex));
    m_pathCache.emplace(key, idx);
    log::info("Bindless texture [{}] loaded: '{}' ({}x{}, mips={})", idx, path.filename().string(), tex.width, tex.height, tex.mipLevels);
    return idx;
}

void BindlessHeap::shutdown(VulkanContext& vk) {
    VkDevice device = vk.device();
    for (auto& tex : m_textures) {
        destroyGpuTexture(device, vk.allocator(), tex);
    }
    m_textures.clear();
    m_pathCache.clear();

    if (device != VK_NULL_HANDLE) {
        if (m_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_pool, nullptr);
            m_pool = VK_NULL_HANDLE;
            m_set  = VK_NULL_HANDLE;
        }
        if (m_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_layout, nullptr);
            m_layout = VK_NULL_HANDLE;
        }
        if (m_samplerRepeat != VK_NULL_HANDLE) {
            vkDestroySampler(device, m_samplerRepeat, nullptr);
            m_samplerRepeat = VK_NULL_HANDLE;
        }
        if (m_samplerClamp != VK_NULL_HANDLE) {
            vkDestroySampler(device, m_samplerClamp, nullptr);
            m_samplerClamp = VK_NULL_HANDLE;
        }
    }
}

} // namespace slime
