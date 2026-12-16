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
    glm::vec4 rampUpper{0.6324f, 0.5379f, 0.3348f, 1.0f}; // .w = detailScale.x
    glm::vec4 rampLower{0.3098f, 0.4078f, 0.3922f, 1.0f}; // .w = detailScale.y
    glm::vec4 scales0{1.0f, 1.0f, 0.25f, 0.2f};           // primaryX, primaryY, topperMain (or paintScale), topperDetail (or nrmScale)
    glm::vec4 scales1{0.2f, 0.25f, 0.75f, 0.5f};          // noise, depth, topperCoverage (or rimStrength), depthStrength
    glm::vec4 flags{0.0f, 0.0f, 0.0f, 0.0f};              // isTriplanar, isTopperOnly, alphaCutoff, matMode (0=Std/PL,1=Recolor,2=Win,3=Leaves,4=Grass,5=Glass,6=Special)
    glm::vec4 extraFlags{0.0f, 0.0f, 0.0f, 0.0f};         // PL: useMeshUVs, hasTopper, topOrBottom, gloss
                                                          // Recolor: nrmTriplanar, nrmUV1, aoUV1, overrideUV1
                                                          // Window: furnSpread, nrmScale, 0, 0
                                                          // Glass/Special: subtype flag, 0, 0, 0
    u32       primaryTexIdx      = 0;                     // Recolor: _ColorMask | Window: _Interior | Leaves: _PrimaryTex
    u32       detailTexIdx       = 0;                     // Recolor: _Normal | Window: _InteriorShadow | Leaves: _DetailTex | Glass: _Emission/_Normal
    u32       topperMainTexIdx   = 0;                     // Recolor: _PaintStrokes | Window: _MatCap | Leaves: _CoreTex | Glass/Special: matcap
    u32       topperDetailTexIdx = 0;                     // Recolor: _GlowRamp | Window: _IneriorFurniture
    u32       noiseTexIdx        = 0;                     // PL/Leaves: _DetailNoiseMask
    u32       depthTexIdx        = 0;                     // PL/Leaves: _Depth | Window: _InteriorDepth
    u32       aoTexIdx           = 0;                     // Recolor: _AmbientOcclusion | PL: _TopperDepth | Window: _Normal
    u32       overrideTexIdx     = 0;                     // Recolor: _Override
    glm::vec4 recolorDark[8]{};                           // Window: [0]=intST(sx,sy,ox,oy), [1]=furnST(sx,sy,ox,oy) | PL: [0]=topperDepthScale.xy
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

    static constexpr u32 SHADOW_CASCADES = 3;

    u32  cullShadowCascade(u32 frameIndex, u32 cascadeIdx, const glm::vec4 frustumPlanes[6], f32 minRadius = 0.0f) noexcept;
    void drawShadowCascade(VkCommandBuffer cmd, u32 frameIndex, u32 cascadeIdx) const;

    void cullMainCamera(u32 frameIndex, const glm::vec4 frustumPlanes[6]) noexcept;
    void drawMainOpaque(VkCommandBuffer cmd, u32 frameIndex) const;
    void drawMainCutout(VkCommandBuffer cmd, u32 frameIndex) const;
    void drawMainGlass(VkCommandBuffer cmd, u32 frameIndex) const;

    [[nodiscard]] u32 drawCount() const noexcept   { return m_drawCount; }
    [[nodiscard]] u32 opaqueCount() const noexcept { return m_opaqueCount; }
    [[nodiscard]] u32 cutoutCount() const noexcept { return m_cutoutCount; }
    [[nodiscard]] u32 glassCount() const noexcept  { return m_glassCount; }

    [[nodiscard]] const glm::vec3& spawnPoint() const noexcept { return m_spawnPoint; }
    [[nodiscard]] const glm::vec3& boundsMin() const noexcept  { return m_boundsMin; }
    [[nodiscard]] const glm::vec3& boundsMax() const noexcept  { return m_boundsMax; }

    [[nodiscard]] VkBuffer     instancesBuffer() const noexcept { return m_instancesBuffer.buffer; }
    [[nodiscard]] VkDeviceSize instancesSize() const noexcept   { return m_instancesBuffer.size; }
    [[nodiscard]] VkBuffer     materialsBuffer() const noexcept { return m_materialsBuffer.buffer; }
    [[nodiscard]] VkDeviceSize materialsSize() const noexcept   { return m_materialsBuffer.size; }

private:
    void drawBucket(VkCommandBuffer cmd, u32 frameIndex, u32 cmdOffset, u32 count) const;

    GpuBuffer m_megaVertexBuffer;
    GpuBuffer m_megaIndexBuffer;
    GpuBuffer m_instancesBuffer;
    GpuBuffer m_materialsBuffer;

    // Per-frame host-visible indirect buffers:
    //   [0 .. m_opaqueCount)                            : Main Opaque
    //   [m_opaqueCount .. m_opaqueCount+m_cutoutCount)  : Main Cutout
    //   [m_opaqueCount+m_cutoutCount .. m_drawCount)    : Main Glass
    //   [m_drawCount + c * m_opaqueCount .. +m_opaque)  : CSM cascade c (0..2, Opaque only)
    static constexpr u32 MAX_FRAMES = 2;
    std::array<GpuBuffer, MAX_FRAMES>                         m_indirectBuffers{};
    std::array<u32, MAX_FRAMES>                               m_visOpaque{};
    std::array<u32, MAX_FRAMES>                               m_visCutout{};
    std::array<u32, MAX_FRAMES>                               m_visGlass{};
    std::array<std::array<u32, SHADOW_CASCADES>, MAX_FRAMES>  m_visShadow{};

    // Partitioned contiguous layout: [Opaque | Cutout | Glass]
    std::vector<VkDrawIndexedIndirectCommand> m_allIndirectCmds;
    std::vector<glm::vec4>                    m_worldSpheres; // xyz = world center, w = radius

    u32       m_drawCount   = 0;
    u32       m_opaqueCount = 0;
    u32       m_cutoutCount = 0;
    u32       m_glassCount  = 0;
    glm::vec3 m_spawnPoint{0.0f, 1.15f, 0.0f};
    glm::vec3 m_boundsMin{-55.0f, -5.0f, -55.0f};
    glm::vec3 m_boundsMax{55.0f, 35.0f, 55.0f};
};

} // namespace slime
