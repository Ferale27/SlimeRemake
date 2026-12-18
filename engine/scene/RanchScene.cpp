#include "scene/RanchScene.hpp"
#include "core/Log.hpp"
#include "platform/Window.hpp"
#include "rhi/Pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

#include <glm/gtc/matrix_transform.hpp>
#include <vk_mem_alloc.h>

namespace slime {

namespace {

constexpr u32 BODY_MAT_PINK  = 0;
constexpr u32 BODY_MAT_TABBY = 1;

constexpr u32 FACE_MAT_PINK_EYES   = 0;
constexpr u32 FACE_MAT_PINK_MOUTH  = 1;
constexpr u32 FACE_MAT_TABBY_EYES  = 2;
constexpr u32 FACE_MAT_TABBY_MOUTH = 3;

constexpr f32 CSM1_SLIME_MIN_DIST_SQ = 15.0f * 15.0f; // Overlaps C0 blend zone (15.3..18.0m) -> zero shadow seam!
constexpr f32 CSM0_SLIME_DIST_SQ     = 18.5f * 18.5f; // Covers Cascade 0 (0..18.0m + slime radius)
constexpr f32 FACE_LOD_MAX_DIST_SQ   = 32.0f * 32.0f; // 32m face & C1 slime shadow LOD
constexpr f32 SHADOW_NEAR_KEEP_SQ    = 16.0f * 16.0f; // Behind-camera slimes kept for C0 shadows ONLY (not Main pass!)

struct FrustumPlanes {
    std::array<glm::vec4, 6> p{};

    void extract(const glm::mat4& vp) noexcept {
        auto row = [&](int r) -> glm::vec4 {
            return {vp[0][r], vp[1][r], vp[2][r], vp[3][r]};
        };
        const glm::vec4 r0 = row(0);
        const glm::vec4 r1 = row(1);
        const glm::vec4 r2 = row(2);
        const glm::vec4 r3 = row(3);

        p[0] = r3 + r0; // Left
        p[1] = r3 - r0; // Right
        p[2] = r3 + r1; // Bottom
        p[3] = r3 - r1; // Top
        p[4] = r2;      // Near (Vulkan [0, 1])
        p[5] = r3 - r2; // Far

        for (auto& plane : p) {
            const f32 len = glm::length(glm::vec3(plane));
            if (len > 1e-6f) {
                plane /= len;
            }
        }
    }

    [[nodiscard]] bool intersectsSphere(const glm::vec3& center, f32 radius) const noexcept {
        for (const auto& plane : p) {
            if (plane.x * center.x + plane.y * center.y + plane.z * center.z + plane.w < -radius) {
                return false;
            }
        }
        return true;
    }
};

glm::mat4 computeCascadeLightViewProj(
    const glm::mat4& camView,
    f32              fovYRad,
    f32              aspect,
    f32              zNear,
    f32              zFar,
    const glm::vec3& sunDir,
    u32              shadowMapSize
) {
    // Compute 8 world-space corners of this camera frustum slice
    const glm::mat4 sliceProj = glm::perspective(fovYRad, aspect, zNear, zFar);
    const glm::mat4 invSlice  = glm::inverse(sliceProj * camView);

    glm::vec3 corners[8]{};
    glm::vec3 center{0.0f};
    int idx = 0;
    for (int z = 0; z < 2; ++z) {
        const f32 ndcZ = (z == 0) ? 0.0f : 1.0f;
        for (int y = 0; y < 2; ++y) {
            const f32 ndcY = (y == 0) ? -1.0f : 1.0f;
            for (int x = 0; x < 2; ++x) {
                const f32 ndcX = (x == 0) ? -1.0f : 1.0f;
                glm::vec4 pt = invSlice * glm::vec4(ndcX, ndcY, ndcZ, 1.0f);
                pt /= pt.w;
                corners[idx] = glm::vec3(pt);
                center += corners[idx];
                ++idx;
            }
        }
    }
    center *= (1.0f / 8.0f);

    // Rotation-invariant bounding sphere radius prevents shadow edge swimming on camera rotation
    f32 radius = 0.0f;
    for (int i = 0; i < 8; ++i) {
        radius = std::max(radius, glm::length(corners[i] - center));
    }
    radius = std::ceil(radius * 16.0f) / 16.0f;

    const glm::vec3 L  = glm::normalize(sunDir);
    const glm::vec3 up = (std::abs(L.y) > 0.98f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    const f32 backDist = radius + 65.0f;

    glm::mat4 lightView = glm::lookAt(center + L * backDist, center, up);

    // Texel-snap light space origin to eliminate shimmering during camera translation
    const f32 worldUnitsPerTexel = (2.0f * radius) / static_cast<f32>(shadowMapSize);
    glm::vec4 originLS = lightView * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
    const f32 snapX = std::round(originLS.x / worldUnitsPerTexel) * worldUnitsPerTexel - originLS.x;
    const f32 snapY = std::round(originLS.y / worldUnitsPerTexel) * worldUnitsPerTexel - originLS.y;
    lightView[3][0] += snapX;
    lightView[3][1] += snapY;

    glm::mat4 lightOrtho = glm::ortho(-radius, radius, -radius, radius, 1.0f, backDist + radius + 40.0f);
    lightOrtho[1][1] *= -1.0f; // Vulkan Y-down clip space
    return lightOrtho * lightView;
}

void bindMeshBuffers(VkCommandBuffer cmd, const GpuMesh& mesh) {
    const VkBuffer     vb     = mesh.vertexBuffer.buffer;
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
    vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
}

void drawMeshInstanced(VkCommandBuffer cmd, const GpuMesh& mesh, u32 instanceCount) {
    if (instanceCount == 0) return;
    bindMeshBuffers(cmd, mesh);
    vkCmdDrawIndexed(cmd, mesh.indexCount, instanceCount, 0, 0, 0);
}

inline f32 rand01(u32& state) noexcept {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<f32>(state & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

} // namespace

bool RanchScene::init(
    VulkanContext&               vk,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& ranchRoot,
    const std::filesystem::path& uiVacAudioRoot,
    const std::filesystem::path& shadersDir,
    u32                          initialSlimeCount,
    bool                         startMouseLook,
    bool                         enableAudio
) {
    m_mouseLookActive = startMouseLook;

    // 1. Preallocate 64-byte aligned Arenas (16 MB perm + 4 MB scratch per frame -> zero heap allocs in loop!)
    if (!m_permArena.init(16u * 1024u * 1024u) || !m_scratchArena.init(4u * 1024u * 1024u)) {
        log::error("RanchScene: ArenaAllocator init failed");
        return false;
    }
    if (!m_slimes.init(m_permArena)) {
        log::error("RanchScene: SlimeWorldSoA init failed");
        return false;
    }

    // 2. Init BindlessHeap & Real Ranch World (Megabuffer + Multi-Draw Indirect)
    if (!m_bindless.init(vk)) {
        return false;
    }
    if (!m_ranchWorld.init(vk, m_bindless, ranchRoot)) {
        shutdown(vk);
        return false;
    }
    if (!m_heightGrid.load(ranchRoot / "heightgrid.bin")) {
        shutdown(vk);
        return false;
    }
    if (!m_physics.init(ranchRoot / "ranch_colliders.scol", m_ranchWorld.spawnPoint())) {
        shutdown(vk);
        return false;
    }
    m_player.init(m_ranchWorld.spawnPoint());

    // 3. Load Slime body & ears/tail meshes + Phase 1 exact materials & lighting
    if (!loadCookedMesh(vk, phase1Root / "pink_slime/body.smesh", m_slimeBodyMesh) ||
        !loadCookedMesh(vk, phase1Root / "tabby_slime/ears_and_tail.smesh", m_tabbyEarsMesh)) {
        shutdown(vk);
        return false;
    }

    m_slimeBodyMats.resize(2);
    if (!loadSlimeBodyMaterial(vk, m_bindless, phase1Root, phase1Root / "pink_slime/body.smat.json", m_slimeBodyMats[BODY_MAT_PINK]) ||
        !loadSlimeBodyMaterial(vk, m_bindless, phase1Root, phase1Root / "tabby_slime/body.smat.json", m_slimeBodyMats[BODY_MAT_TABBY])) {
        shutdown(vk);
        return false;
    }

    m_slimeFaceMats.resize(4);
    if (!loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "pink_slime/eyes_happy.smat.json", false, m_slimeFaceMats[FACE_MAT_PINK_EYES]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "pink_slime/mouth_happy.smat.json", true,  m_slimeFaceMats[FACE_MAT_PINK_MOUTH]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "tabby_slime/eyes_happy.smat.json", false, m_slimeFaceMats[FACE_MAT_TABBY_EYES]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "tabby_slime/mouth_happy.smat.json", true,  m_slimeFaceMats[FACE_MAT_TABBY_MOUTH])) {
        shutdown(vk);
        return false;
    }
    (void)loadRanchLighting(phase1Root / "ranch_env/ranch_lighting.json", m_lighting);

    // Load real Steam `PerlinFullSoft_alpha.png` cloud noise texture for 1:1 `SR/AMP/Skybox/Clouds1Layer`
    const auto cloudTexPath = uiVacAudioRoot / "textures/PerlinFullSoft_alpha.png";
    if (std::filesystem::exists(cloudTexPath)) {
        m_cloudNoiseTexIdx = m_bindless.loadTexture(vk, cloudTexPath, true);
    }

    // 4. Create CSM Shadow Map, PostProcess, Vacpack Viewmodel, HUD Overlay, Audio, Descriptors, and Pipelines
    if (!createShadowResources(vk) ||
        !m_postProcess.init(vk, vk.swapchainExtent(), shadersDir) ||
        !m_vacpack.init(vk, m_bindless, uiVacAudioRoot, shadersDir,
                        m_postProcess.hdrFormat(), m_postProcess.depthFormat(), m_postProcess.msaaSamples()) ||
        !m_hud.init(vk, m_bindless, uiVacAudioRoot, shadersDir, vk.swapchainFormat()) ||
        !m_audio.init(uiVacAudioRoot / "audio", enableAudio) ||
        !createDescriptorsAndBuffers(vk) ||
        !createPipelines(vk, shadersDir)) {
        shutdown(vk);
        return false;
    }

    // 5. Populate initial slimes across the Ranch courtyard
    spawnSlimeBatch(initialSlimeCount);

    log::info("RanchScene ready! Spawn=({:.2f}, {:.2f}, {:.2f}), InitialSlimes={}, RanchIndirectDraws={}",
              m_ranchWorld.spawnPoint().x, m_ranchWorld.spawnPoint().y, m_ranchWorld.spawnPoint().z,
              m_slimes.count, m_ranchWorld.drawCount());
    return true;
}

void RanchScene::spawnSlimeBatch(u32 targetTotalCount) {
    const u32 clamped = std::min(targetTotalCount, SlimeWorldSoA::MAX_SLIMES);
    u32 rng = 0x51A9E123u ^ (m_slimes.count * 2654435761u);

    while (m_slimes.count < clamped) {
        const f32 angle = rand01(rng) * 6.2831853f;
        const f32 dist  = 2.6f + std::sqrt(rand01(rng)) * 17.5f;
        const f32 x     = std::cos(angle) * dist;
        const f32 z     = std::sin(angle) * dist;
        f32 gy = 0.0f;
        glm::vec3 gn{0.0f, 1.0f, 0.0f};
        m_heightGrid.sample(x, z, gy, gn);
        if (gy > 0.85f) {
            continue;
        }

        const f32 y    = gy + 0.15f + rand01(rng) * 1.1f;
        const f32 vx   = (rand01(rng) - 0.5f) * 2.2f;
        const f32 vz   = (rand01(rng) - 0.5f) * 2.2f;
        const f32 r    = 0.48f + (rand01(rng) - 0.5f) * 0.04f;
        const u8  type = (m_slimes.count % 3u == 0u) ? 1u : 0u; // ~67% Pink, ~33% Tabby
        m_slimes.spawn(x, y, z, vx, 0.0f, vz, r, type);
    }
}

bool RanchScene::createShadowResources(VulkanContext& vk) {
    VkDevice     device = vk.device();
    VmaAllocator alloc  = vk.allocator();

    VkImageCreateInfo imgInfo{};
    imgInfo.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgInfo.imageType     = VK_IMAGE_TYPE_2D;
    imgInfo.format        = SHADOW_FORMAT;
    imgInfo.extent        = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1};
    imgInfo.mipLevels     = 1;
    imgInfo.arrayLayers   = SHADOW_CASCADES;
    imgInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
    imgInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateImage(alloc, &imgInfo, &allocInfo, &m_shadowImage, &m_shadowAlloc, nullptr) != VK_SUCCESS) {
        log::error("RanchScene: failed to create CSM shadow image");
        return false;
    }

    VkImageViewCreateInfo arrayViewInfo{};
    arrayViewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    arrayViewInfo.image                           = m_shadowImage;
    arrayViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    arrayViewInfo.format                          = SHADOW_FORMAT;
    arrayViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT;
    arrayViewInfo.subresourceRange.baseMipLevel   = 0;
    arrayViewInfo.subresourceRange.levelCount     = 1;
    arrayViewInfo.subresourceRange.baseArrayLayer = 0;
    arrayViewInfo.subresourceRange.layerCount     = SHADOW_CASCADES;

    if (vkCreateImageView(device, &arrayViewInfo, nullptr, &m_shadowArrayView) != VK_SUCCESS) {
        log::error("RanchScene: failed to create CSM array image view");
        return false;
    }

    for (u32 c = 0; c < SHADOW_CASCADES; ++c) {
        VkImageViewCreateInfo layerViewInfo{};
        layerViewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        layerViewInfo.image                           = m_shadowImage;
        layerViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
        layerViewInfo.format                          = SHADOW_FORMAT;
        layerViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT;
        layerViewInfo.subresourceRange.baseMipLevel   = 0;
        layerViewInfo.subresourceRange.levelCount     = 1;
        layerViewInfo.subresourceRange.baseArrayLayer = c;
        layerViewInfo.subresourceRange.layerCount     = 1;

        if (vkCreateImageView(device, &layerViewInfo, nullptr, &m_shadowLayerViews[c]) != VK_SUCCESS) {
            log::error("RanchScene: failed to create CSM layer {} image view", c);
            return false;
        }
    }

    VkSamplerCreateInfo sampInfo{};
    sampInfo.sType         = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampInfo.magFilter     = VK_FILTER_LINEAR;
    sampInfo.minFilter     = VK_FILTER_LINEAR;
    sampInfo.mipmapMode    = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampInfo.addressModeU  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampInfo.addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampInfo.addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampInfo.borderColor   = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    sampInfo.compareEnable = VK_TRUE;
    sampInfo.compareOp     = VK_COMPARE_OP_LESS_OR_EQUAL;
    sampInfo.minLod        = 0.0f;
    sampInfo.maxLod        = 0.0f;

    if (vkCreateSampler(device, &sampInfo, nullptr, &m_shadowSampler) != VK_SUCCESS) {
        log::error("RanchScene: failed to create CSM comparison sampler");
        return false;
    }

    log::info("CSM Shadow Map ready: {} cascades x {}x{} D16_UNORM (4-tap HW PCF)",
              SHADOW_CASCADES, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
    return true;
}

void RanchScene::destroyShadowResources(VulkanContext& vk) {
    VkDevice     device = vk.device();
    VmaAllocator alloc  = vk.allocator();

    if (device != VK_NULL_HANDLE) {
        if (m_shadowSampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, m_shadowSampler, nullptr);
            m_shadowSampler = VK_NULL_HANDLE;
        }
        for (auto& lv : m_shadowLayerViews) {
            if (lv != VK_NULL_HANDLE) {
                vkDestroyImageView(device, lv, nullptr);
                lv = VK_NULL_HANDLE;
            }
        }
        if (m_shadowArrayView != VK_NULL_HANDLE) {
            vkDestroyImageView(device, m_shadowArrayView, nullptr);
            m_shadowArrayView = VK_NULL_HANDLE;
        }
    }
    if (alloc != nullptr && m_shadowImage != VK_NULL_HANDLE) {
        vmaDestroyImage(alloc, m_shadowImage, m_shadowAlloc);
        m_shadowImage = VK_NULL_HANDLE;
        m_shadowAlloc = nullptr;
    }
}

bool RanchScene::createDescriptorsAndBuffers(VulkanContext& vk) {
    VkDevice device = vk.device();

    // Set 1 layout matching common.hlsli + ranch_world + slime_instanced + CSM shadow bindings (0..10)
    std::array<VkDescriptorSetLayoutBinding, 11> bindings{};
    bindings[0]  = {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[1]  = {1,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[2]  = {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[3]  = {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[4]  = {4,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[5]  = {5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[6]  = {6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[7]  = {7,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[8]  = {8,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[9]  = {9,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[10] = {10, VK_DESCRIPTOR_TYPE_SAMPLER,        1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<u32>(bindings.size());
    layoutInfo.pBindings    = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_sceneSetLayout) != VK_SUCCESS) {
        log::error("RanchScene: vkCreateDescriptorSetLayout failed");
        return false;
    }

    std::array<VkDescriptorPoolSize, 4> poolSizes{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT * 2u};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT * 7u};
    poolSizes[2] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  VulkanContext::MAX_FRAMES_IN_FLIGHT};
    poolSizes[3] = {VK_DESCRIPTOR_TYPE_SAMPLER,        VulkanContext::MAX_FRAMES_IN_FLIGHT};

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets       = VulkanContext::MAX_FRAMES_IN_FLIGHT;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes.size());
    poolInfo.pPoolSizes    = poolSizes.data();
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_scenePool) != VK_SUCCESS) {
        log::error("RanchScene: vkCreateDescriptorPool failed");
        return false;
    }

    for (auto& fg : m_frameGpu) {
        const VkDeviceSize instBytes = sizeof(SlimeInstanceGpu) * SlimeWorldSoA::MAX_SLIMES;
        if (!createGpuBuffer(vk, sizeof(SceneUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, fg.sceneUbo) ||
            !createGpuBuffer(vk, sizeof(ShadowUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, fg.shadowUbo) ||
            !createGpuBuffer(vk, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.dummyObjSsbo) ||
            !createGpuBuffer(vk, sizeof(SlimeBodyMaterialGpu) * m_slimeBodyMats.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeBodySsbo) ||
            !createGpuBuffer(vk, sizeof(SlimeFaceMaterialGpu) * m_slimeFaceMats.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeFaceSsbo) ||
            !createGpuBuffer(vk, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.dummyEnvSsbo) ||
            !createGpuBuffer(vk, instBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeInstancesSsbo)) {
            return false;
        }

        std::memcpy(fg.slimeBodySsbo.mappedPtr, m_slimeBodyMats.data(), sizeof(SlimeBodyMaterialGpu) * m_slimeBodyMats.size());
        std::memcpy(fg.slimeFaceSsbo.mappedPtr, m_slimeFaceMats.data(), sizeof(SlimeFaceMaterialGpu) * m_slimeFaceMats.size());

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool     = m_scenePool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts        = &m_sceneSetLayout;
        if (vkAllocateDescriptorSets(device, &allocInfo, &fg.set) != VK_SUCCESS) {
            return false;
        }

        std::array<VkDescriptorBufferInfo, 9> bufInfos{};
        bufInfos[0] = {fg.sceneUbo.buffer,               0, fg.sceneUbo.size};
        bufInfos[1] = {fg.dummyObjSsbo.buffer,           0, fg.dummyObjSsbo.size};
        bufInfos[2] = {fg.slimeBodySsbo.buffer,          0, fg.slimeBodySsbo.size};
        bufInfos[3] = {fg.slimeFaceSsbo.buffer,          0, fg.slimeFaceSsbo.size};
        bufInfos[4] = {fg.dummyEnvSsbo.buffer,           0, fg.dummyEnvSsbo.size};
        bufInfos[5] = {m_ranchWorld.instancesBuffer(),   0, m_ranchWorld.instancesSize()};
        bufInfos[6] = {m_ranchWorld.materialsBuffer(),   0, m_ranchWorld.materialsSize()};
        bufInfos[7] = {fg.slimeInstancesSsbo.buffer,     0, fg.slimeInstancesSsbo.size};
        bufInfos[8] = {fg.shadowUbo.buffer,              0, fg.shadowUbo.size};

        VkDescriptorImageInfo shadowImgInfo{};
        shadowImgInfo.imageView   = m_shadowArrayView;
        shadowImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkDescriptorImageInfo shadowSampInfo{};
        shadowSampInfo.sampler = m_shadowSampler;

        std::array<VkWriteDescriptorSet, 11> writes{};
        for (u32 i = 0; i < 9; ++i) {
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = fg.set;
            writes[i].dstBinding      = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = (i == 0 || i == 8) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &bufInfos[i];
        }
        writes[9].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[9].dstSet          = fg.set;
        writes[9].dstBinding      = 9;
        writes[9].descriptorCount = 1;
        writes[9].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[9].pImageInfo      = &shadowImgInfo;

        writes[10].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[10].dstSet          = fg.set;
        writes[10].dstBinding      = 10;
        writes[10].descriptorCount = 1;
        writes[10].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLER;
        writes[10].pImageInfo      = &shadowSampInfo;

        vkUpdateDescriptorSets(device, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);
    }

    return true;
}

bool RanchScene::createPipelines(VulkanContext& vk, const std::filesystem::path& shadersDir) {
    VkDevice device = vk.device();

    std::array<VkDescriptorSetLayout, 2> setLayouts = {
        m_bindless.layout(),
        m_sceneSetLayout,
    };

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset     = 0;
    pushRange.size       = sizeof(DrawPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount         = static_cast<u32>(setLayouts.size());
    layoutInfo.pSetLayouts            = setLayouts.data();
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges    = &pushRange;

    if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        return false;
    }

    const VkFormat              colorFmt = m_postProcess.hdrFormat();
    const VkFormat              depthFmt = m_postProcess.depthFormat();
    const VkSampleCountFlagBits msaa     = m_postProcess.msaaSamples();

    // Depth-only CSM shadow pipelines
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath       = shadersDir / "shadow_ranch.vert.hlsl.spv";
        d.layout            = m_pipelineLayout;
        d.colorFormat       = VK_FORMAT_UNDEFINED;
        d.depthFormat       = SHADOW_FORMAT;
        d.vertexInput       = VertexInputKind::PositionOnly;
        d.depthTest         = true;
        d.depthWrite        = true;
        d.depthCompare      = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode          = VK_CULL_MODE_BACK_BIT;
        d.depthBiasEnable   = true;
        d.depthBiasConstant = 1.5f;
        d.depthBiasSlope    = 2.0f;
        if (!createGraphicsPipeline(device, d, m_shadowRanchPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath       = shadersDir / "shadow_slime.vert.hlsl.spv";
        d.layout            = m_pipelineLayout;
        d.colorFormat       = VK_FORMAT_UNDEFINED;
        d.depthFormat       = SHADOW_FORMAT;
        d.vertexInput       = VertexInputKind::SlimeShadow;
        d.depthTest         = true;
        d.depthWrite        = true;
        d.depthCompare      = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode          = VK_CULL_MODE_BACK_BIT;
        d.depthBiasEnable   = true;
        d.depthBiasConstant = 1.5f;
        d.depthBiasSlope    = 2.0f;
        if (!createGraphicsPipeline(device, d, m_shadowSlimePipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath    = shadersDir / "sky.vert.hlsl.spv";
        d.fragSpvPath    = shadersDir / "sky.frag.hlsl.spv";
        d.layout         = m_pipelineLayout;
        d.colorFormat    = colorFmt;
        d.depthFormat    = depthFmt;
        d.blendMode      = BlendMode::Opaque;
        d.vertexInput    = VertexInputKind::None;
        d.depthTest      = true;
        d.depthWrite     = false;
        d.depthCompare   = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode       = VK_CULL_MODE_NONE;
        d.samples        = msaa;
        if (!createGraphicsPipeline(device, d, m_skyPipeline)) return false;
    }

    // Ranch World Opaque (zero discard, alphaToCoverage=false -> full hardware Early-Z + Hi-Z!)
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath     = shadersDir / "ranch_world.vert.hlsl.spv";
        d.fragSpvPath     = shadersDir / "ranch_world.frag.hlsl.spv";
        d.layout          = m_pipelineLayout;
        d.colorFormat     = colorFmt;
        d.depthFormat     = depthFmt;
        d.blendMode       = BlendMode::Opaque;
        d.vertexInput     = VertexInputKind::RanchWorld;
        d.depthTest       = true;
        d.depthWrite      = true;
        d.depthCompare    = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode        = VK_CULL_MODE_BACK_BIT;
        d.samples         = msaa;
        d.alphaToCoverage = false;
        if (!createGraphicsPipeline(device, d, m_ranchWorldOpaquePipeline)) return false;
    }

    // Ranch World Alpha-Cutout (GrassUV double-sided + clip() before CSM shadow + MSAA A2C)
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath     = shadersDir / "ranch_world.vert.hlsl.spv";
        d.fragSpvPath     = shadersDir / "ranch_world_cutout.frag.hlsl.spv";
        d.layout          = m_pipelineLayout;
        d.colorFormat     = colorFmt;
        d.depthFormat     = depthFmt;
        d.blendMode       = BlendMode::Opaque;
        d.vertexInput     = VertexInputKind::RanchWorld;
        d.depthTest       = true;
        d.depthWrite      = true;
        d.depthCompare    = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode        = VK_CULL_MODE_NONE;
        d.samples         = msaa;
        d.alphaToCoverage = true;
        if (!createGraphicsPipeline(device, d, m_ranchWorldCutoutPipeline)) return false;
    }

    // Ranch World Translucent Glass (glassScreens, Vac Glass, Lab_Fab_Glass — AlphaBlend, depthWrite=false)
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath     = shadersDir / "ranch_world.vert.hlsl.spv";
        d.fragSpvPath     = shadersDir / "ranch_world.frag.hlsl.spv";
        d.layout          = m_pipelineLayout;
        d.colorFormat     = colorFmt;
        d.depthFormat     = depthFmt;
        d.blendMode       = BlendMode::AlphaBlend;
        d.vertexInput     = VertexInputKind::RanchWorld;
        d.depthTest       = true;
        d.depthWrite      = false;
        d.depthCompare    = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode        = VK_CULL_MODE_NONE;
        d.samples         = msaa;
        d.alphaToCoverage = false;
        if (!createGraphicsPipeline(device, d, m_ranchWorldGlassPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_body_inst.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "slime_body_inst.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::Opaque;
        d.vertexInput  = VertexInputKind::SlimeBodyInst;
        d.depthTest    = true;
        d.depthWrite   = true;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        d.samples      = msaa;
        if (!createGraphicsPipeline(device, d, m_slimeBodyInstPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_face_inst.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "slime_mouth.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::PremultipliedAlpha;
        d.vertexInput  = VertexInputKind::SlimeFace;
        d.depthTest    = true;
        d.depthWrite   = false;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        d.samples      = msaa;
        if (!createGraphicsPipeline(device, d, m_slimeMouthInstPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_face_inst.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "slime_eyes.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::PremultipliedAlpha;
        d.vertexInput  = VertexInputKind::SlimeFace;
        d.depthTest    = true;
        d.depthWrite   = false;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        d.samples      = msaa;
        if (!createGraphicsPipeline(device, d, m_slimeEyesInstPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "ambient_particles.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "ambient_particles.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::Additive;
        d.vertexInput  = VertexInputKind::None;
        d.depthTest    = true;
        d.depthWrite   = false;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_NONE;
        d.samples      = msaa;
        if (!createGraphicsPipeline(device, d, m_ambientParticlesPipe)) return false;
    }

    return true;
}

void RanchScene::update(Window& window, const FrameInput& input, f32 dt) {
    m_time += dt;
    // Authentic Slime Rancher TimeDirector pacing: 1 game hour per 60 real seconds (24 min/day)
    const f32 nextTod = m_timeOfDayHours + dt / 60.0f;
    if (nextTod >= 24.0f) {
        ++m_dayNumber;
    }
    m_timeOfDayHours = std::fmod(nextTod, 24.0f);

    if (input.pressedTab) {
        m_mouseLookActive = !m_mouseLookActive;
    }
    window.setRelativeMouseMode(m_mouseLookActive);

    if (input.pressedResetCam) {
        m_physics.resetPlayer(m_ranchWorld.spawnPoint());
        m_player.init(m_ranchWorld.spawnPoint());
    }

    if (input.pressedF1) {
        spawnSlimeBatch(m_slimes.count + 500u);
    }
    if (input.pressedF2) {
        spawnSlimeBatch(5000u);
    }
    if (input.pressedF3) {
        m_slimes.clear();
        spawnSlimeBatch(100u);
    }

    // 1. Update Beatrix 1:1 + Jetpack + Vacpack on Jolt
    m_player.update(input, m_physics, dt, m_mouseLookActive);

    // 2. Step all slimes in O(N) using AVX2 SIMD + Arena Spatial Hashing
    const auto t0 = std::chrono::steady_clock::now();
    m_solver.step(m_slimes, m_scratchArena, m_heightGrid, m_player, dt, glm::vec3(0.0f), &m_physics);
    const auto t1 = std::chrono::steady_clock::now();
    m_lastSolverMs = std::chrono::duration<f32, std::milli>(t1 - t0).count();

    // 2b. Dispatch exact Vacpack events to Animator, HUD & AudioEngine
    if (m_player.consumeSlotChanged()) {
        m_vacpack.onSwitchSlot();
        m_audio.playSlotSelect();
    }
    if (m_player.consumeVacFired()) {
        m_vacpack.onShoot();
        m_hud.notifySlotPulse(m_player.selectedSlot());
        m_audio.playVacShoot();
    }
    if (m_player.consumeVacEmpty()) {
        m_audio.playVacEmpty();
    }
    if (m_player.consumeVacBurst()) {
        m_vacpack.onAirBurst();
        m_audio.playVacBurst();
    }
    if (m_player.consumeVacBurstNoEnergy()) {
        m_audio.playVacBurstNoEnergy();
    }
    u32 acquiredSlot = 0;
    if (m_player.consumeVacAcquired(acquiredSlot)) {
        m_hud.notifySlotPulse(acquiredSlot);
        m_audio.playVacAcquire();
    }
    if (m_player.consumeVacRejected()) {
        m_audio.playVacReject();
    }
    if (m_player.consumeVacHeld()) {
        m_audio.playVacHeld();
    }
    m_vacpack.update(m_player, dt);
    m_hud.update(m_player, dt);
    m_audio.update(m_player, dt, m_solver.consumeSlimeBounced());

    // 3. Telemetry in window title every 0.25s
    m_titleAccumSec += dt;
    ++m_fpsFrames;
    if (m_titleAccumSec >= 0.25f) {
        const f32 fps   = static_cast<f32>(m_fpsFrames) / m_titleAccumSec;
        const f32 frameMs = 1000.0f / std::max(fps, 1.0f);
        const auto& ammo  = m_player.ammoSlots();
        u32 pinkAmmo = 0, tabbyAmmo = 0;
        for (const auto& s : ammo) {
            if (s.typeId == 0) pinkAmmo  += s.count;
            else               tabbyAmmo += s.count;
        }
        const u32 clockH = static_cast<u32>(m_timeOfDayHours) % 24u;
        const u32 clockM = static_cast<u32>((m_timeOfDayHours - std::floor(m_timeOfDayHours)) * 60.0f) % 60u;
        const std::string title = std::format(
            "SlimeEngine Ranch 1:1 | {:02d}:{:02d} | Slimes: {}/{} (Faces:{}) | {:.0f} FPS ({:.2f} ms | AVX2: {:.2f} ms) | Energy: {:.0f}% | Vac[P:{} T:{}]",
            clockH, clockM,
            m_pinkCount + m_tabbyCount, m_slimes.count, m_pinkNearCount + m_tabbyNearCount,
            fps, frameMs, m_lastSolverMs, m_player.energy(), pinkAmmo, tabbyAmmo
        );
        window.setTitle(title);
        m_titleAccumSec = 0.0f;
        m_fpsFrames     = 0;
    }
}

bool RanchScene::ensurePostSize(VulkanContext& vk, VkExtent2D extent) {
    return m_postProcess.ensureSize(vk, extent);
}

void RanchScene::renderShadowPass(const VulkanContext& vk, VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent) {
    PerFrameGpu& fg = m_frameGpu[frameIndex];

    const glm::vec3 eyePos = m_player.eyePosition();
    const glm::vec3 fwd    = m_player.forwardDir();
    const glm::mat4 view   = glm::lookAt(eyePos, eyePos + fwd, glm::vec3(0.0f, 1.0f, 0.0f));

    const f32 fovYRad = glm::radians(65.0f);
    const f32 aspect  = (extent.height > 0)
        ? (static_cast<f32>(extent.width) / static_cast<f32>(extent.height))
        : (16.0f / 9.0f);
    glm::mat4 proj = glm::perspective(fovYRad, aspect, 0.1f, 350.0f);
    proj[1][1] *= -1.0f;

    const glm::mat4 viewProj = proj * view;

    // 1. Update per-frame Scene UBO with SkyboxDyno Day/Night cycle + Atmospheric Fog + Local Point Lights
    //    At m_timeOfDayHours == 11.5 (start), reproduces exact level3 midday lighting 1:1.
    const f32 tod = m_timeOfDayHours;
    // Sun elevation: rises ~06:00, peaks ~12:00, sets ~18:00
    const f32 sunAngleRad = ((tod - 6.0f) / 12.0f) * 3.14159265f;
    const f32 sunSin      = std::sin(sunAngleRad);
    const f32 sunCos      = std::cos(sunAngleRad);
    const f32 dayFactor   = std::clamp((sunSin + 0.12f) / 0.32f, 0.0f, 1.0f);
    const f32 nightFactor = 1.0f - dayFactor;
    const f32 goldenHour  = std::clamp(1.0f - std::abs(sunSin - 0.14f) / 0.34f, 0.0f, 1.0f);

    // Direction to active celestial light (sun by day, moon by night; kept above horizon for clean CSM shadows)
    glm::vec3 celestialDir = (dayFactor > 0.05f)
        ? glm::normalize(glm::vec3(0.42f + 0.45f * sunCos, std::max(0.22f, 0.72f * std::max(sunSin, 0.0f) + 0.08f), -0.55f))
        : glm::normalize(glm::vec3(-0.38f, 0.58f, -0.52f));

    const glm::vec3 middayZenith{0.059f, 0.514f, 0.651f};
    const glm::vec3 middayHorizon{0.431f, 0.882f, 0.694f};
    const glm::vec3 goldenZenith{0.18f, 0.36f, 0.58f};
    const glm::vec3 goldenHorizon{0.96f, 0.58f, 0.40f};
    const glm::vec3 nightZenith{0.035f, 0.065f, 0.18f};
    const glm::vec3 nightHorizon{0.085f, 0.20f, 0.32f};

    glm::vec3 skyZenith  = glm::mix(middayZenith,  goldenZenith,  goldenHour * 0.75f);
    glm::vec3 skyHorizon = glm::mix(middayHorizon, goldenHorizon, goldenHour * 0.85f);
    skyZenith  = glm::mix(skyZenith,  nightZenith,  nightFactor);
    skyHorizon = glm::mix(skyHorizon, nightHorizon, nightFactor);

    const glm::vec3 middaySunCol{0.96f, 0.82f, 0.58f};
    const glm::vec3 goldenSunCol{1.00f, 0.62f, 0.34f};
    const glm::vec3 moonCol{0.45f, 0.62f, 0.88f};
    glm::vec3 sunCol = glm::mix(glm::mix(middaySunCol, goldenSunCol, goldenHour * 0.80f), moonCol, nightFactor);
    const f32 sunIntensity = glm::mix(glm::mix(1.00f, 0.92f, goldenHour), 0.36f, nightFactor);

    const glm::vec3 baseAmbSky = glm::vec3(m_lighting.ambientSky);
    const glm::vec3 nightAmbSky{0.24f, 0.30f, 0.46f};
    const glm::vec3 goldenAmbSky{0.92f, 0.64f, 0.46f};
    glm::vec3 ambSky = glm::mix(glm::mix(baseAmbSky, goldenAmbSky, goldenHour * 0.45f), nightAmbSky, nightFactor);

    const glm::vec3 baseFog = glm::mix(glm::vec3(m_lighting.fogColor), glm::vec3(0.56f, 0.84f, 0.68f), 0.48f);
    glm::vec3 fogCol = glm::mix(glm::mix(baseFog, goldenHorizon * 0.92f, goldenHour * 0.65f), nightHorizon * 0.85f, nightFactor);

    SceneUniformsGpu sceneUbo{};
    sceneUbo.viewProj        = viewProj;
    sceneUbo.invViewProj     = glm::inverse(viewProj);
    sceneUbo.cameraPosTime   = {eyePos.x, eyePos.y, eyePos.z, m_time};
    sceneUbo.ambientSky      = {ambSky, 1.0f};
    sceneUbo.ambientGround   = {glm::mix(glm::vec3(m_lighting.ambientGround), nightAmbSky * 0.75f, nightFactor), 1.0f};
    sceneUbo.sunDirIntensity = {celestialDir.x, celestialDir.y, celestialDir.z, sunIntensity};
    sceneUbo.sunColor        = {sunCol, 1.0f};
    sceneUbo.fogColor        = {fogCol, static_cast<f32>(m_cloudNoiseTexIdx)};
    sceneUbo.skyZenith       = {skyZenith, tod};
    sceneUbo.skyHorizon      = {skyHorizon, nightFactor};
    sceneUbo.fogParams       = {0.0082f, 24.0f, -2.0f, 0.040f};

    // Local Ranch Point Lights (warm porch lamp, wooden arch lantern, market glow, garden lantern)
    const f32 lampBoost = glm::mix(0.45f, 1.45f, std::max(nightFactor, goldenHour * 0.65f));
    sceneUbo.pointLightPosRadius[0] = {  7.5f, 4.4f, -15.5f, 14.0f}; // Ranch House porch lamp
    sceneUbo.pointLightColor[0]     = {  1.00f, 0.78f, 0.42f, 1.05f * lampBoost};
    sceneUbo.pointLightPosRadius[1] = {-13.5f, 5.2f, -13.0f, 12.0f}; // Left wooden arch light strip
    sceneUbo.pointLightColor[1]     = {  0.96f, 0.84f, 0.56f, 0.75f * lampBoost};
    sceneUbo.pointLightPosRadius[2] = { 19.0f, 4.5f,  -8.0f, 14.0f}; // Right ranch / market area lantern
    sceneUbo.pointLightColor[2]     = {  0.72f, 0.92f, 1.00f, 0.65f * lampBoost};
    sceneUbo.pointLightPosRadius[3] = { -2.0f, 3.2f, -10.5f, 10.0f}; // Courtyard porch bounce
    sceneUbo.pointLightColor[3]     = {  1.00f, 0.80f, 0.50f, 0.42f * lampBoost};

    std::memcpy(fg.sceneUbo.mappedPtr, &sceneUbo, sizeof(sceneUbo));

    // 2. Compute stabilized CSM lightViewProj matrices (Cascade 2 cached & refreshed every 4 frames)
    const bool updateC2 = (m_csmFrameCounter % 4u) == 0u;
    ++m_csmFrameCounter;
    const u32 activeCascades = updateC2 ? SHADOW_CASCADES : (SHADOW_CASCADES - 1u);

    ShadowUniformsGpu shadowUbo{};
    const glm::vec3 sunDir = glm::normalize(glm::vec3(sceneUbo.sunDirIntensity));
    constexpr f32 splits[4] = {0.1f, 18.0f, 55.0f, 150.0f};
    constexpr f32 csmMinRadii[SHADOW_CASCADES] = {0.0f, 0.35f, 1.20f};
    for (u32 c = 0; c < activeCascades; ++c) {
        shadowUbo.lightViewProj[c] = computeCascadeLightViewProj(
            view, fovYRad, aspect, splits[c], splits[c + 1], sunDir, SHADOW_MAP_SIZE
        );
        FrustumPlanes csmFrustum{};
        csmFrustum.extract(shadowUbo.lightViewProj[c]);
        (void)m_ranchWorld.cullShadowCascade(frameIndex, c, csmFrustum.p.data(), csmMinRadii[c]);
    }
    if (updateC2) {
        m_cachedCsm2VP = shadowUbo.lightViewProj[2];
    } else {
        shadowUbo.lightViewProj[2] = m_cachedCsm2VP;
    }
    shadowUbo.cascadeSplits = {splits[1], splits[2], splits[3], static_cast<f32>(SHADOW_MAP_SIZE)};
    std::memcpy(fg.shadowUbo.mappedPtr, &shadowUbo, sizeof(shadowUbo));

    // 3. Frustum Culling for RanchWorld (Main) + Slimes (renderPos, overlapping C0/C1, behind-camera shadow-only bucket)
    FrustumPlanes frustum{};
    frustum.extract(viewProj);
    m_ranchWorld.cullMainCamera(frameIndex, frustum.p.data());

    m_pinkC0OnlyCount   = 0;
    m_pinkC0Count       = 0;
    m_pinkNearCount     = 0;
    m_pinkCount         = 0;
    m_tabbyC0OnlyCount  = 0;
    m_tabbyC0Count      = 0;
    m_tabbyNearCount    = 0;
    m_tabbyCount        = 0;
    m_shadowOnlyC0Count = 0;

    // 9 compact u16 index buckets in scratchArena -> 1 strictly linear Write-Combining upload stream to SSBO
    const u32 slimeN = m_slimes.count;
    m_scratchArena.reset();
    u16* bPinkC0Only   = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bPinkOverlap  = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bPinkMid      = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bPinkFar      = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bTabbyC0Only  = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bTabbyOverlap = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bTabbyMid     = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bTabbyFar     = m_scratchArena.alloc<u16>(slimeN, false);
    u16* bShadowOnlyC0 = m_scratchArena.alloc<u16>(slimeN, false);

    u32 nPinkOverlap  = 0, nPinkMid  = 0, nPinkFar  = 0;
    u32 nTabbyOverlap = 0, nTabbyMid = 0, nTabbyFar = 0;

    if (bShadowOnlyC0 && slimeN > 0) {
        for (u32 i = 0; i < slimeN; ++i) {
            const f32 r = m_slimes.radius[i];
            const glm::vec3 pos{m_slimes.renderPosX[i], m_slimes.renderPosY[i] + r, m_slimes.renderPosZ[i]};
            const glm::vec3 d   = pos - eyePos;
            const f32       d2  = glm::dot(d, d);
            const bool      vis = frustum.intersectsSphere(pos, r * 1.6f);
            if (!vis) {
                // Keep nearby behind-camera slimes ONLY for Cascade 0 shadows (never drawn in Main/Faces!)
                if (d2 < SHADOW_NEAR_KEEP_SQ) {
                    bShadowOnlyC0[m_shadowOnlyC0Count++] = static_cast<u16>(i);
                }
                continue;
            }
            const u16 idx16 = static_cast<u16>(i);
            if (m_slimes.typeId[i] == 0u) {
                if (d2 < CSM1_SLIME_MIN_DIST_SQ)     bPinkC0Only[m_pinkC0OnlyCount++] = idx16;
                else if (d2 < CSM0_SLIME_DIST_SQ)    bPinkOverlap[nPinkOverlap++]     = idx16;
                else if (d2 < FACE_LOD_MAX_DIST_SQ)  bPinkMid[nPinkMid++]             = idx16;
                else                                 bPinkFar[nPinkFar++]             = idx16;
            } else {
                if (d2 < CSM1_SLIME_MIN_DIST_SQ)     bTabbyC0Only[m_tabbyC0OnlyCount++] = idx16;
                else if (d2 < CSM0_SLIME_DIST_SQ)    bTabbyOverlap[nTabbyOverlap++]     = idx16;
                else if (d2 < FACE_LOD_MAX_DIST_SQ)  bTabbyMid[nTabbyMid++]             = idx16;
                else                                 bTabbyFar[nTabbyFar++]             = idx16;
            }
        }

        m_pinkC0Count    = m_pinkC0OnlyCount + nPinkOverlap;
        m_pinkNearCount  = m_pinkC0Count + nPinkMid;
        m_pinkCount      = m_pinkNearCount + nPinkFar;
        m_tabbyC0Count   = m_tabbyC0OnlyCount + nTabbyOverlap;
        m_tabbyNearCount = m_tabbyC0Count + nTabbyMid;
        m_tabbyCount     = m_tabbyNearCount + nTabbyFar;

        auto* dst = static_cast<SlimeInstanceGpu*>(fg.slimeInstancesSsbo.mappedPtr);
        u32 writeCursor = 0;
        constexpr f32 invBaseR = 1.0f / 0.5f;
        auto writeBucket = [&](const u16* indices, u32 count) {
            for (u32 k = 0; k < count; ++k) {
                const u32 i = indices[k];
                const f32 r = m_slimes.radius[i];
                dst[writeCursor++] = {
                    {m_slimes.renderPosX[i], m_slimes.renderPosY[i] + r, m_slimes.renderPosZ[i], r * invBaseR * m_slimes.scaleAnim[i]},
                    {m_slimes.renderQuatX[i], m_slimes.renderQuatY[i], m_slimes.renderQuatZ[i], m_slimes.renderQuatW[i]},
                    {m_slimes.rubOffX[i], m_slimes.rubOffY[i], m_slimes.rubOffZ[i], m_slimes.idlePhase[i]},
                };
            }
        };

        writeBucket(bPinkC0Only,   m_pinkC0OnlyCount);
        writeBucket(bPinkOverlap,  nPinkOverlap);
        writeBucket(bPinkMid,      nPinkMid);
        writeBucket(bPinkFar,      nPinkFar);
        writeBucket(bTabbyC0Only,  m_tabbyC0OnlyCount);
        writeBucket(bTabbyOverlap, nTabbyOverlap);
        writeBucket(bTabbyMid,     nTabbyMid);
        writeBucket(bTabbyFar,     nTabbyFar);
        writeBucket(bShadowOnlyC0, m_shadowOnlyC0Count);
    }

    const u32 totalVis = m_pinkCount + m_tabbyCount;

    // 4. Transition CSM shadow image -> DEPTH_ATTACHMENT_OPTIMAL
    VkImageMemoryBarrier2 toDepth = makeImageBarrier(
        m_shadowImage, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
        0, 1, 0, activeCascades
    );

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers    = &toDepth;
    vkCmdPipelineBarrier2(cmd, &dep);

    std::array<VkDescriptorSet, 2> sets = {m_bindless.descriptorSet(), fg.set};
    VkViewport shadowVp{0.0f, 0.0f, static_cast<f32>(SHADOW_MAP_SIZE), static_cast<f32>(SHADOW_MAP_SIZE), 0.0f, 1.0f};
    VkRect2D   shadowScissor{{0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}};

    // 5. Render active CSM depth cascades (C0+C1 every frame, C2 every 4 frames)
    for (u32 c = 0; c < activeCascades; ++c) {
        VkRenderingAttachmentInfo depthAtt{};
        depthAtt.sType                   = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depthAtt.imageView               = m_shadowLayerViews[c];
        depthAtt.imageLayout             = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp                  = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp                 = VK_ATTACHMENT_STORE_OP_STORE;
        depthAtt.clearValue.depthStencil = {1.0f, 0};

        VkRenderingInfo ri{};
        ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea.offset    = {0, 0};
        ri.renderArea.extent    = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE};
        ri.layerCount           = 1;
        ri.colorAttachmentCount = 0;
        ri.pColorAttachments    = nullptr;
        ri.pDepthAttachment     = &depthAtt;

        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &shadowVp);
        vkCmdSetScissor(cmd, 0, 1, &shadowScissor);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout,
                                0, static_cast<u32>(sets.size()), sets.data(), 0, nullptr);

        DrawPushConstants pc{0, 0, c, 0};
        vkCmdPushConstants(cmd, m_pipelineLayout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pc), &pc);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowRanchPipeline);
        m_ranchWorld.drawShadowCascade(cmd, frameIndex, c);

        // Cast real-time bouncing slime shadows in cascades 0 (0..18.5m + behind-cam <16m) & 1 (15..32m overlap)
        auto drawSlimeShadowRange = [&](u32 baseInst, u32 instCount) {
            if (instCount == 0u) return;
            DrawPushConstants spc{baseInst, 0, c, 0};
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(spc), &spc);
            vkCmdDrawIndexed(cmd, m_slimeBodyMesh.indexCount, instCount, 0, 0, 0);
        };

        if (c == 0u && (m_pinkC0Count + m_tabbyC0Count + m_shadowOnlyC0Count) > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowSlimePipeline);
            bindMeshBuffers(cmd, m_slimeBodyMesh);
            drawSlimeShadowRange(0u, m_pinkC0Count);
            drawSlimeShadowRange(m_pinkCount, m_tabbyC0Count);
            drawSlimeShadowRange(totalVis, m_shadowOnlyC0Count);
        } else if (c == 1u) {
            // Cascade 1 covers 15..32m (overlapping C0 across the entire 15.3..18.0m blend zone -> zero shadow pop/gap!)
            const u32 pC1 = m_pinkNearCount - m_pinkC0OnlyCount;
            const u32 tC1 = m_tabbyNearCount - m_tabbyC0OnlyCount;
            if ((pC1 + tC1) > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowSlimePipeline);
                bindMeshBuffers(cmd, m_slimeBodyMesh);
                drawSlimeShadowRange(m_pinkC0OnlyCount, pC1);
                drawSlimeShadowRange(m_pinkCount + m_tabbyC0OnlyCount, tC1);
            }
        }

        vkCmdEndRendering(cmd);
    }

    // 6. Transition CSM shadow image -> SHADER_READ_ONLY_OPTIMAL for main pass
    VkImageMemoryBarrier2 toRead = makeImageBarrier(
        m_shadowImage, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        0, 1, 0, activeCascades
    );

    dep.pImageMemoryBarriers = &toRead;
    vkCmdPipelineBarrier2(cmd, &dep);
    vk.writeGpuTimestamp(cmd, frameIndex, 1);

    // 7. Render main scene into HDR + MSAA 4x offscreen target
    m_postProcess.beginHdrMsaaPass(cmd);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout,
                            0, static_cast<u32>(sets.size()), sets.data(), 0, nullptr);

    auto push = [&](u32 baseInstance, u32 matIdx) {
        DrawPushConstants pc{baseInstance, matIdx, 0, 0};
        vkCmdPushConstants(cmd, m_pipelineLayout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pc), &pc);
    };

    // Pass A: Opaque Slime Bodies FIRST (closest foreground -> Early-Z rejects heavy Ranch terrain underneath!)
    if (totalVis > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeBodyInstPipeline);
        if (m_pinkCount > 0) {
            push(0, BODY_MAT_PINK);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_pinkCount);
        }
        if (m_tabbyCount > 0) {
            push(m_pinkCount, BODY_MAT_TABBY);
            drawMeshInstanced(cmd, m_tabbyEarsMesh, m_tabbyCount);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_tabbyCount);
        }
    }

    // Pass B1: Frustum-culled Real Ranch Opaque (zero discard, A2C=off -> full Early-Z + Hi-Z!)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ranchWorldOpaquePipeline);
    m_ranchWorld.drawMainOpaque(cmd, frameIndex);

    // Pass B2: Frustum-culled Real Ranch Alpha-Cutout (GrassUV double-sided + clip() before CSM + MSAA A2C)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ranchWorldCutoutPipeline);
    m_ranchWorld.drawMainCutout(cmd, frameIndex);

    // Pass C: SkyboxDyno AFTER opaques (depthTest=true at z=1.0 -> Early-Z skips ~70% of pixels!)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    // Pass D: PremultipliedAlpha Slime Faces (Face LOD: only within 32m)
    if (m_pinkNearCount > 0 || m_tabbyNearCount > 0) {
        bindMeshBuffers(cmd, m_slimeBodyMesh);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeMouthInstPipeline);
        if (m_pinkNearCount > 0) {
            push(0, FACE_MAT_PINK_MOUTH);
            vkCmdDrawIndexed(cmd, m_slimeBodyMesh.indexCount, m_pinkNearCount, 0, 0, 0);
        }
        if (m_tabbyNearCount > 0) {
            push(m_pinkCount, FACE_MAT_TABBY_MOUTH);
            vkCmdDrawIndexed(cmd, m_slimeBodyMesh.indexCount, m_tabbyNearCount, 0, 0, 0);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeEyesInstPipeline);
        if (m_pinkNearCount > 0) {
            push(0, FACE_MAT_PINK_EYES);
            vkCmdDrawIndexed(cmd, m_slimeBodyMesh.indexCount, m_pinkNearCount, 0, 0, 0);
        }
        if (m_tabbyNearCount > 0) {
            push(m_pinkCount, FACE_MAT_TABBY_EYES);
            vkCmdDrawIndexed(cmd, m_slimeBodyMesh.indexCount, m_tabbyNearCount, 0, 0, 0);
        }
    }

    // Pass E: Ranch Translucent Glass (AlphaBlend, depthWrite=false, drawn after all opaques & slimes)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ranchWorldGlassPipeline);
    m_ranchWorld.drawMainGlass(cmd, frameIndex);

    // Pass F: Procedural GPU Ambient Particles (320 sunlit pollen motes / night fireflies, additive)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ambientParticlesPipe);
    vkCmdDraw(cmd, 320u * 6u, 1u, 0u, 0u);

    // Pass G: World-space Vacpack suction cone VFX & depth-compressed 3D Vacpack viewmodel
    m_vacpack.renderWorldVfx(cmd, frameIndex, m_bindless.descriptorSet(), viewProj, m_player);
    m_vacpack.renderViewmodel(cmd, frameIndex, m_bindless.descriptorSet(), extent, sunDir, sunIntensity, sunCol, ambSky);

    // 8. Hardware MSAA 4x resolve + Half-Res GTAO + Bilateral Blur + 4-Level Dual-Kawase Bloom
    m_postProcess.endHdrMsaaAndRunPost(cmd, fovYRad, 0.1f, 350.0f, &vk, frameIndex);
}

void RanchScene::render(VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent) {
    // Composite resolved HDR * GTAO + Dual-Kawase Bloom -> Swapchain with stylized roll-off
    m_postProcess.renderComposite(cmd);

    // Overlay crisp 2D Steam-style HUD (reticle, day/clock, Newbucks, Health/Energy, 4 Vac slots)
    m_hud.buildFrame(frameIndex, extent, m_player, m_timeOfDayHours, m_dayNumber, m_newbucks, m_health);
    m_hud.render(cmd, frameIndex, m_bindless.descriptorSet(), extent);
}

void RanchScene::shutdown(VulkanContext& vk) {
    vk.waitIdle();
    VkDevice     device = vk.device();
    VmaAllocator alloc  = vk.allocator();

    auto destroyPipe = [&](VkPipeline& p) {
        if (device != VK_NULL_HANDLE && p != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    destroyPipe(m_ambientParticlesPipe);
    destroyPipe(m_slimeEyesInstPipeline);
    destroyPipe(m_slimeMouthInstPipeline);
    destroyPipe(m_slimeBodyInstPipeline);
    destroyPipe(m_ranchWorldGlassPipeline);
    destroyPipe(m_ranchWorldCutoutPipeline);
    destroyPipe(m_ranchWorldOpaquePipeline);
    destroyPipe(m_skyPipeline);
    destroyPipe(m_shadowSlimePipeline);
    destroyPipe(m_shadowRanchPipeline);

    if (device != VK_NULL_HANDLE) {
        if (m_pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
            m_pipelineLayout = VK_NULL_HANDLE;
        }
        if (m_scenePool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_scenePool, nullptr);
            m_scenePool = VK_NULL_HANDLE;
        }
        if (m_sceneSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_sceneSetLayout, nullptr);
            m_sceneSetLayout = VK_NULL_HANDLE;
        }
    }

    for (auto& fg : m_frameGpu) {
        destroyGpuBuffer(alloc, fg.slimeInstancesSsbo);
        destroyGpuBuffer(alloc, fg.dummyEnvSsbo);
        destroyGpuBuffer(alloc, fg.slimeFaceSsbo);
        destroyGpuBuffer(alloc, fg.slimeBodySsbo);
        destroyGpuBuffer(alloc, fg.dummyObjSsbo);
        destroyGpuBuffer(alloc, fg.shadowUbo);
        destroyGpuBuffer(alloc, fg.sceneUbo);
        fg.set = VK_NULL_HANDLE;
    }

    destroyShadowResources(vk);
    m_audio.shutdown();
    m_hud.shutdown(vk);
    m_vacpack.shutdown(vk);
    m_postProcess.shutdown(vk);

    destroyGpuMesh(alloc, m_tabbyEarsMesh);
    destroyGpuMesh(alloc, m_slimeBodyMesh);

    m_physics.shutdown();
    m_ranchWorld.shutdown(vk);
    m_bindless.shutdown(vk);
    m_scratchArena.shutdown();
    m_permArena.shutdown();
}

} // namespace slime
