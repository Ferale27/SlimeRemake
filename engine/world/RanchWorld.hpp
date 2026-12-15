#pragma once

#include "core/Types.hpp"
#include "rhi/Buffer.hpp"

#include <array>
#include <filesystem>
#include <vector>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <vulkan/vulkan.h>

namespace slime {

class VulkanContext;
class BindlessHeap;

struct alignas(16) RanchInstanceGpu {
    glm::mat4 model{1.0f};
    glm::mat4 normalMat{1.0f};
    u32       matIdx = 0;
    u32       pad0   = 0;
    u32       pad1   = 0;
    u32       pad2   = 0;
};
static_assert(sizeof(RanchInstanceGpu) == 144);

struct alignas(16) RanchMatGpu {
    glm::vec4 baseColor{1.0f};
    glm::vec4 rampUpper{0.6324f, 0.5379f, 0.3348f, 1.0f};
    glm::vec4 rampLower{0.3098f, 0.4078f, 0.3922f, 1.0f};
    glm::vec4 scales0{1.0f, 1.0f, 0.25f, 0.2f};   // primaryX, primaryY, topperMain, topperDetail
    glm::vec4 scales1{0.2f, 0.25f, 0.75f, 0.5f};  // noise, depth, topperCoverage, depthStrength
    glm::vec4 flags{0.0f, 0.0f, 0.0f, 0.0f};      // isTriplanar, isTopperOnly, alphaCutoff, isRecolor
    glm::vec4 extraFlags{0.0f, 0.0f, 0.0f, 0.0f}; // useMeshUVs, hasTopper, aoUV1, overrideUV1
    u32       primaryTexIdx      = 0;             // or _ColorMask when isRecolor
    u32       detailTexIdx       = 0;
    u32       topperMainTexIdx   = 0;
    u32       topperDetailTexIdx = 0;
    u32       noiseTexIdx        = 0;
    u32       depthTexIdx        = 0;
    u32       aoTexIdx           = 0;
    u32       overrideTexIdx     = 0;
    glm::vec4 recolorDark[8]{};
    glm::vec4 recolorLit[8]{};
};
static_assert(sizeof(RanchMatGpu) == 400);

class RanchWorld {
public:
    RanchWorld() = default;
    ~RanchWorld() = default;

    RanchWorld(const RanchWorld&)            = delete;
    RanchWorld& operator=(const RanchWorld&) = delete;

    [[nodiscard]] bool init(
        VulkanContext&               vk,
        BindlessHeap&                heap,
        const std::filesystem::path& ranchCookedRoot
    );
    void shutdown(VulkanContext& vk);

    static constexpr u32 PASS_MAIN = 0;
    static constexpr u32 PASS_CSM0 = 1;
    static constexpr u32 PASS_CSM1 = 2;
    static constexpr u32 PASS_CSM2 = 3;
    static constexpr u32 PASS_COUNT = 4;

    void cullAndUpload(u32 frameIndex, u32 passSlot, const std::array<glm::vec4, 6>& planes) noexcept;
    void drawIndirect(VkCommandBuffer cmd, u32 frameIndex, u32 passSlot) const;

    [[nodiscard]] u32 drawCount() const noexcept { return m_drawCount; }
    [[nodiscard]] u32 visibleCount(u32 frameIndex, u32 passSlot) const noexcept {
        return m_visibleCounts[frameIndex][passSlot];
    }
    [[nodiscard]] const glm::vec3& spawnPoint() const noexcept { return m_spawnPoint; }
    [[nodiscard]] const glm::vec3& boundsMin() const noexcept { return m_boundsMin; }
    [[nodiscard]] const glm::vec3& boundsMax() const noexcept { return m_boundsMax; }

    [[nodiscard]] VkBuffer instancesBuffer() const noexcept { return m_instancesBuffer.buffer; }
    [[nodiscard]] VkDeviceSize instancesSize() const noexcept { return m_instancesBuffer.size; }
    [[nodiscard]] VkBuffer materialsBuffer() const noexcept { return m_materialsBuffer.buffer; }
    [[nodiscard]] VkDeviceSize materialsSize() const noexcept { return m_materialsBuffer.size; }

private:
    GpuBuffer m_megaVertexBuffer;
    GpuBuffer m_megaIndexBuffer;
    GpuBuffer m_instancesBuffer;
    GpuBuffer m_materialsBuffer;

    // Per-frame host-visible indirect buffers (4 pass slots: Main + 3 CSM cascades)
    static constexpr u32 MAX_FRAMES = 2;
    std::array<GpuBuffer, MAX_FRAMES>                   m_indirectBuffers{};
    std::array<std::array<u32, PASS_COUNT>, MAX_FRAMES> m_visibleCounts{};

    std::vector<VkDrawIndexedIndirectCommand> m_allIndirectCmds;
    std::vector<glm::vec4>                    m_worldSpheres; // xyz = world center, w = radius

    u32       m_drawCount  = 0;
    glm::vec3 m_spawnPoint{0.0f, 1.15f, 0.0f};
    glm::vec3 m_boundsMin{-55.0f, -5.0f, -55.0f};
    glm::vec3 m_boundsMax{55.0f, 35.0f, 55.0f};
};

} // namespace slime
