#pragma once

#include "core/Types.hpp"
#include "rhi/Buffer.hpp"
#include "rhi/VulkanContext.hpp"

#include <array>
#include <filesystem>
#include <string_view>
#include <unordered_map>

#include <glm/vec4.hpp>
#include <vulkan/vulkan.h>

namespace slime {

class BindlessHeap;
class PlayerController;

// Single-draw-call Steam 1:1 HUD overlay built exclusively from extracted Steam sprites
// and the baked Steam OpenSans-Bold bitmap font atlas.
class HudOverlay {
public:
    HudOverlay() = default;
    ~HudOverlay() = default;

    HudOverlay(const HudOverlay&)            = delete;
    HudOverlay& operator=(const HudOverlay&) = delete;

    [[nodiscard]] bool init(
        VulkanContext&               vk,
        BindlessHeap&                bindless,
        const std::filesystem::path& uiVacAudioRoot,
        const std::filesystem::path& shadersDir,
        VkFormat                     swapchainFormat
    );
    void shutdown(VulkanContext& vk);

    void update(const PlayerController& player, f32 dt) noexcept;
    void notifySlotPulse(u32 slotIdx) noexcept;

    void buildFrame(
        u32                     frameIndex,
        VkExtent2D              extent,
        const PlayerController& player,
        f32                     timeOfDayHours,
        u32                     dayNumber,
        u32                     newbucks,
        f32                     health
    );

    void render(
        VkCommandBuffer cmd,
        u32             frameIndex,
        VkDescriptorSet bindlessSet,
        VkExtent2D      extent
    );

private:
    static constexpr u32 MAX_QUADS = 512;

    struct alignas(16) HudQuadGpu {
        glm::vec4 rectPx;   // x, y, w, h in screen pixels (top-left origin)
        glm::vec4 uvRect;   // u0, v0, u1, v1
        glm::vec4 color;    // sRGB tint + alpha
        u32       texIdx = 0;
        u32       flags  = 0; // bit 0: font glyph alpha mask
        u32       pad0   = 0;
        u32       pad1   = 0;
    };
    static_assert(sizeof(HudQuadGpu) == 64);

    struct alignas(16) HudPushConstants {
        f32 invScreenW = 1.0f / 1280.0f;
        f32 invScreenH = 1.0f / 720.0f;
        f32 pad0       = 0.0f;
        f32 pad1       = 0.0f;
    };

    struct GlyphInfo {
        f32 u0      = 0.0f;
        f32 v0      = 0.0f;
        f32 u1      = 0.0f;
        f32 v1      = 0.0f;
        f32 w       = 0.0f;
        f32 h       = 0.0f;
        f32 xoff    = 0.0f;
        f32 yoff    = 0.0f;
        f32 advance = 0.0f;
    };

    struct PerFrameGpu {
        GpuBuffer       quadSsbo;
        VkDescriptorSet set       = VK_NULL_HANDLE;
        u32             quadCount = 0;
    };

    void pushQuad(
        u32              frameIndex,
        f32              x,
        f32              y,
        f32              w,
        f32              h,
        u32              texIdx,
        const glm::vec4& color  = {1.0f, 1.0f, 1.0f, 1.0f},
        const glm::vec4& uvRect = {0.0f, 0.0f, 1.0f, 1.0f},
        u32              flags  = 0u
    ) noexcept;

    [[nodiscard]] f32 measureTextWidth(std::string_view utf8, f32 pxHeight) const noexcept;

    void pushText(
        u32              frameIndex,
        f32              x,
        f32              y,
        f32              pxHeight,
        std::string_view utf8,
        const glm::vec4& color      = {1.0f, 1.0f, 1.0f, 1.0f},
        bool             dropShadow = true,
        bool             centeredX  = false
    ) noexcept;

    // Extracted Steam sprite indices in BindlessHeap
    u32 m_texReticle        = 0;
    u32 m_texNotifDay       = 0;
    u32 m_texNotifMoon      = 0;
    u32 m_texNotifMail      = 0;
    u32 m_texCoin           = 0;
    u32 m_texHeart          = 0;
    u32 m_texBolt           = 0;
    u32 m_texMeterBack      = 0;
    u32 m_texMeterFront     = 0;
    u32 m_texMeterHealth    = 0;
    u32 m_texMeterEnergy    = 0;
    u32 m_texAmmoGlow       = 0;
    u32 m_texAmmoBackEmpty  = 0;
    u32 m_texAmmoFrontEmpty = 0;
    u32 m_texAmmoBackLoad   = 0;
    u32 m_texAmmoFrontLoad  = 0;
    u32 m_texAmmoFill       = 0;
    u32 m_texAmmoKey        = 0;
    u32 m_texIconPink       = 0;
    u32 m_texIconTabby      = 0;
    u32 m_texFontAtlas      = 0;

    std::unordered_map<u32, GlyphInfo> m_glyphs;
    f32                                m_fontPxSize     = 56.0f;
    f32                                m_fontLineHeight = 77.0f;
    f32                                m_fontAscent     = 60.0f;

    VkDescriptorSetLayout                                        m_ssboSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool                                             m_ssboPool      = VK_NULL_HANDLE;
    VkPipelineLayout                                             m_pipeLayout    = VK_NULL_HANDLE;
    VkPipeline                                                   m_pipeline      = VK_NULL_HANDLE;
    std::array<PerFrameGpu, VulkanContext::MAX_FRAMES_IN_FLIGHT> m_frames{};

    // Dynamic `CrosshairUI` & `AmmoSlotAnimator` (0.10s scale ease) runtime state
    f32                     m_hudTime          = 0.0f;
    f32                     m_crosshairScale   = 1.0f;
    f32                     m_crosshairJitter  = 0.0f;
    u32                     m_rngState         = 0x7A1C3E11u;
    std::array<f32, 4>      m_slotScale        = {1.20f, 1.00f, 1.00f, 1.00f};
    std::array<f32, 4>      m_slotGlowAlpha    = {0.96f, 0.00f, 0.00f, 0.00f};
    std::array<f32, 4>      m_slotPop          = {0.0f, 0.0f, 0.0f, 0.0f};
    f32                     m_prevEnergy       = 100.0f;
    f32                     m_energyRegenGlow  = 0.0f;
    bool                    m_ready            = false;
};

} // namespace slime
