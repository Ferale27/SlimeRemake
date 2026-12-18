#include "ui/HudOverlay.hpp"
#include "core/Log.hpp"
#include "gameplay/PlayerController.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/Pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

#include <nlohmann/json.hpp>

namespace slime {

namespace {

// Minimal UTF-8 codepoint decoder supporting ASCII + Spanish HUD accents (e.g. "Día")
[[nodiscard]] u32 nextUtf8Codepoint(std::string_view s, std::size_t& idx) noexcept {
    const u8 c0 = static_cast<u8>(s[idx]);
    if (c0 < 0x80u) {
        ++idx;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && idx + 1 < s.size()) {
        const u8 c1 = static_cast<u8>(s[idx + 1]);
        idx += 2;
        return ((static_cast<u32>(c0 & 0x1Fu) << 6u) | static_cast<u32>(c1 & 0x3Fu));
    }
    if ((c0 & 0xF0u) == 0xE0u && idx + 2 < s.size()) {
        const u8 c1 = static_cast<u8>(s[idx + 1]);
        const u8 c2 = static_cast<u8>(s[idx + 2]);
        idx += 3;
        return ((static_cast<u32>(c0 & 0x0Fu) << 12u) |
                (static_cast<u32>(c1 & 0x3Fu) << 6u) |
                static_cast<u32>(c2 & 0x3Fu));
    }
    ++idx;
    return '?';
}

} // namespace

bool HudOverlay::init(
    VulkanContext&               vk,
    BindlessHeap&                bindless,
    const std::filesystem::path& uiVacAudioRoot,
    const std::filesystem::path& shadersDir,
    VkFormat                     swapchainFormat
) {
    const auto texDir = uiVacAudioRoot / "textures";
    if (!std::filesystem::exists(texDir)) {
        log::warn("HudOverlay: textures directory not found at {} — skipping HUD", texDir.string());
        return true;
    }

    // Batch-upload all authentic Steam HUD sprites & baked OpenSans-Bold atlas
    bindless.beginBatch();
    auto loadUiTex = [&](const char* filename, bool mipmaps = false) -> u32 {
        const auto p = texDir / filename;
        if (!std::filesystem::exists(p)) {
            log::warn("HudOverlay: missing Steam sprite {}", p.string());
            return bindless.whiteTextureIndex();
        }
        return bindless.loadTexture(vk, p, mipmaps);
    };

    m_texReticle        = loadUiTex("reticleCircle.png", true);
    m_texNotifDay       = loadUiTex("notif_day.png", true);
    m_texNotifMoon      = loadUiTex("notif_moon.png", true);
    m_texNotifMail      = loadUiTex("notif_mail.png", true);
    m_texCoin           = loadUiTex("newbucks_coin.png", true);
    m_texHeart          = loadUiTex("health_heart.png", true);
    m_texBolt           = loadUiTex("energy_bolt.png", true);
    m_texMeterBack      = loadUiTex("meter_back.png", true);
    m_texMeterFront     = loadUiTex("meter_front.png", true);
    m_texMeterHealth    = loadUiTex("meter_health_fill.png", true);
    m_texMeterEnergy    = loadUiTex("meter_energy_fill.png", true);
    m_texAmmoGlow       = loadUiTex("ammo_glow.png", true);
    m_texAmmoBackEmpty  = loadUiTex("ammo_frame_back_empty.png", true);
    m_texAmmoFrontEmpty = loadUiTex("ammo_frame_front_empty.png", true);
    m_texAmmoBackLoad   = loadUiTex("ammo_frame_back_loaded.png", true);
    m_texAmmoFrontLoad  = loadUiTex("ammo_frame_front_loaded.png", true);
    m_texAmmoFill       = loadUiTex("ammo_fill.png", true);
    m_texAmmoKey        = loadUiTex("ammo_key.png", true);
    m_texIconPink       = loadUiTex("iconSlimePink.png", true);
    m_texIconTabby      = loadUiTex("iconSlimeTabby.png", true);
    m_texFontAtlas      = loadUiTex("font_opensans_bold.png", false);

    if (!bindless.flushBatch(vk)) {
        log::error("HudOverlay: failed to upload HUD textures");
        return false;
    }

    // Load glyph metrics baked from Steam's OpenSans-Bold.ttf
    const auto fontMetaPath = uiVacAudioRoot / "font_opensans_bold.json";
    if (std::ifstream f(fontMetaPath); f.is_open()) {
        try {
            const auto j = nlohmann::json::parse(f);
            m_fontPxSize     = j.value("px_size", 56.0f);
            m_fontLineHeight = j.value("line_height", 77.0f);
            m_fontAscent     = j.value("ascent", 60.0f);
            if (j.contains("glyphs") && j["glyphs"].is_object()) {
                for (auto it = j["glyphs"].begin(); it != j["glyphs"].end(); ++it) {
                    const std::string key = it.key();
                    std::size_t idx = 0;
                    if (key.empty()) continue;
                    const u32 cp = nextUtf8Codepoint(key, idx);
                    const auto& g = it.value();
                    GlyphInfo gi{};
                    gi.u0      = g.value("u0", 0.0f);
                    gi.v0      = g.value("v0", 0.0f);
                    gi.u1      = g.value("u1", 0.0f);
                    gi.v1      = g.value("v1", 0.0f);
                    gi.w       = g.value("w", 0.0f);
                    gi.h       = g.value("h", 0.0f);
                    gi.xoff    = g.value("xoff", 0.0f);
                    gi.yoff    = g.value("yoff", 0.0f);
                    gi.advance = g.value("advance", 0.0f);
                    m_glyphs[cp] = gi;
                }
            }
        } catch (...) {
            log::warn("HudOverlay: failed to parse font_opensans_bold.json");
        }
    }

    // Descriptor set layout (set = 1, binding 0: StructuredBuffer<HudQuadGpu>)
    VkDescriptorSetLayoutBinding ssboBinding{};
    ssboBinding.binding         = 0;
    ssboBinding.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ssboBinding.descriptorCount = 1;
    ssboBinding.stageFlags      = VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 1;
    dslCi.pBindings    = &ssboBinding;
    if (vkCreateDescriptorSetLayout(vk.device(), &dslCi, nullptr, &m_ssboSetLayout) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT};
    VkDescriptorPoolCreateInfo poolCi{};
    poolCi.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolCi.maxSets       = VulkanContext::MAX_FRAMES_IN_FLIGHT;
    poolCi.poolSizeCount = 1;
    poolCi.pPoolSizes    = &poolSize;
    if (vkCreateDescriptorPool(vk.device(), &poolCi, nullptr, &m_ssboPool) != VK_SUCCESS) {
        return false;
    }

    for (u32 i = 0; i < VulkanContext::MAX_FRAMES_IN_FLIGHT; ++i) {
        auto& frame = m_frames[i];
        if (!createGpuBuffer(vk, sizeof(HudQuadGpu) * MAX_QUADS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, frame.quadSsbo)) {
            return false;
        }
        VkDescriptorSetAllocateInfo allocCi{};
        allocCi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocCi.descriptorPool     = m_ssboPool;
        allocCi.descriptorSetCount = 1;
        allocCi.pSetLayouts        = &m_ssboSetLayout;
        if (vkAllocateDescriptorSets(vk.device(), &allocCi, &frame.set) != VK_SUCCESS) {
            return false;
        }
        VkDescriptorBufferInfo bi{frame.quadSsbo.buffer, 0, sizeof(HudQuadGpu) * MAX_QUADS};
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = frame.set;
        w.dstBinding      = 0;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo     = &bi;
        vkUpdateDescriptorSets(vk.device(), 1, &w, 0, nullptr);
    }

    const std::array<VkDescriptorSetLayout, 2> setLayouts = {bindless.layout(), m_ssboSetLayout};
    VkPushConstantRange pcRange{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(HudPushConstants)};
    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount         = static_cast<u32>(setLayouts.size());
    plCi.pSetLayouts            = setLayouts.data();
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges    = &pcRange;
    if (vkCreatePipelineLayout(vk.device(), &plCi, nullptr, &m_pipeLayout) != VK_SUCCESS) {
        return false;
    }

    GraphicsPipelineDesc desc{};
    desc.vertSpvPath = shadersDir / "hud.vert.hlsl.spv";
    desc.fragSpvPath = shadersDir / "hud.frag.hlsl.spv";
    desc.layout      = m_pipeLayout;
    desc.colorFormat = swapchainFormat;
    desc.depthFormat = VK_FORMAT_UNDEFINED;
    desc.blendMode   = BlendMode::AlphaBlend;
    desc.vertexInput = VertexInputKind::None;
    desc.depthTest   = false;
    desc.depthWrite  = false;
    desc.cullMode    = VK_CULL_MODE_NONE;
    desc.samples     = VK_SAMPLE_COUNT_1_BIT;
    if (!createGraphicsPipeline(vk.device(), desc, m_pipeline)) {
        return false;
    }

    m_ready = true;
    log::info("HudOverlay: initialized with 20 Steam sprites + OpenSans-Bold ({} glyphs)", m_glyphs.size());
    return true;
}

void HudOverlay::shutdown(VulkanContext& vk) {
    VkDevice dev   = vk.device();
    auto     alloc = vk.allocator();

    if (m_pipeline != VK_NULL_HANDLE)      vkDestroyPipeline(dev, m_pipeline, nullptr);
    if (m_pipeLayout != VK_NULL_HANDLE)    vkDestroyPipelineLayout(dev, m_pipeLayout, nullptr);
    if (m_ssboPool != VK_NULL_HANDLE)      vkDestroyDescriptorPool(dev, m_ssboPool, nullptr);
    if (m_ssboSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, m_ssboSetLayout, nullptr);

    m_pipeline      = VK_NULL_HANDLE;
    m_pipeLayout    = VK_NULL_HANDLE;
    m_ssboPool      = VK_NULL_HANDLE;
    m_ssboSetLayout = VK_NULL_HANDLE;

    for (auto& frame : m_frames) {
        destroyGpuBuffer(alloc, frame.quadSsbo);
        frame.quadCount = 0;
    }
    m_ready = false;
}

void HudOverlay::pushQuad(
    u32              frameIndex,
    f32              x,
    f32              y,
    f32              w,
    f32              h,
    u32              texIdx,
    const glm::vec4& color,
    const glm::vec4& uvRect,
    u32              flags
) noexcept {
    auto& frame = m_frames[frameIndex];
    if (frame.quadCount >= MAX_QUADS || !frame.quadSsbo.mappedPtr) return;
    auto* dst = static_cast<HudQuadGpu*>(frame.quadSsbo.mappedPtr);
    dst[frame.quadCount++] = HudQuadGpu{
        {x, y, w, h},
        uvRect,
        color,
        texIdx,
        flags,
        0u,
        0u,
    };
}

f32 HudOverlay::measureTextWidth(std::string_view utf8, f32 pxHeight) const noexcept {
    const f32 scale = pxHeight / std::max(m_fontPxSize, 1.0f);
    f32 width = 0.0f;
    std::size_t idx = 0;
    while (idx < utf8.size()) {
        const u32 cp = nextUtf8Codepoint(utf8, idx);
        if (const auto it = m_glyphs.find(cp); it != m_glyphs.end()) {
            width += it->second.advance * scale;
        }
    }
    return width;
}

void HudOverlay::pushText(
    u32              frameIndex,
    f32              x,
    f32              y,
    f32              pxHeight,
    std::string_view utf8,
    const glm::vec4& color,
    bool             dropShadow,
    bool             centeredX
) noexcept {
    if (m_glyphs.empty() || utf8.empty()) return;
    const f32 scale = pxHeight / std::max(m_fontPxSize, 1.0f);
    f32 penX = centeredX ? (x - measureTextWidth(utf8, pxHeight) * 0.5f) : x;
    const f32 shOff = std::max(1.5f, pxHeight * 0.06f);

    if (dropShadow) {
        f32 sx = penX;
        std::size_t idx = 0;
        while (idx < utf8.size()) {
            const u32 cp = nextUtf8Codepoint(utf8, idx);
            if (const auto it = m_glyphs.find(cp); it != m_glyphs.end()) {
                const auto& g = it->second;
                if (g.w > 0.0f && g.h > 0.0f) {
                    pushQuad(frameIndex,
                             sx + g.xoff * scale + shOff,
                             y + g.yoff * scale + shOff,
                             g.w * scale,
                             g.h * scale,
                             m_texFontAtlas,
                             {0.05f, 0.05f, 0.08f, color.a * 0.65f},
                             {g.u0, g.v0, g.u1, g.v1},
                             1u);
                }
                sx += g.advance * scale;
            }
        }
    }

    std::size_t idx = 0;
    while (idx < utf8.size()) {
        const u32 cp = nextUtf8Codepoint(utf8, idx);
        if (const auto it = m_glyphs.find(cp); it != m_glyphs.end()) {
            const auto& g = it->second;
            if (g.w > 0.0f && g.h > 0.0f) {
                pushQuad(frameIndex,
                         penX + g.xoff * scale,
                         y + g.yoff * scale,
                         g.w * scale,
                         g.h * scale,
                         m_texFontAtlas,
                         color,
                         {g.u0, g.v0, g.u1, g.v1},
                         1u);
            }
            penX += g.advance * scale;
        }
    }
}

void HudOverlay::notifySlotPulse(u32 slotIdx) noexcept {
    if (slotIdx < 4u) {
        m_slotPop[slotIdx] = 1.0f;
    }
}

void HudOverlay::update(const PlayerController& player, f32 dt) noexcept {
    m_hudTime += dt;

    // 1. Exact `CrosshairUI.cs`:
    //    normScale=1.0, highScale=1.0, vibrateAmount=0.2
    //    hudCrosshairScale += (goal - scale) * 0.95f * dt * 4.0f
    const bool inVac = (player.vacMode() == VacMode::Vac);
    constexpr f32 goalScale = 1.0f;
    m_crosshairScale += (goalScale - m_crosshairScale) * 0.95f * std::min(1.0f, dt * 4.0f);
    if (inVac) {
        u32 x = m_rngState;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        m_rngState = x;
        const f32 r01 = static_cast<f32>(x & 0x00FFFFFFu) / static_cast<f32>(0x01000000u);
        m_crosshairJitter = r01 * 0.20f; // Exact level3 `vibrateAmount = 0.2`
    } else {
        m_crosshairJitter = 0.0f;
    }

    // 2. Exact `AmmoSlotAnimator` (sharedassets3.assets):
    //    SelectedScale (1.2) <-> UnselectedScale (1.0) over `dur = 0.10s` (2.0 scale units/sec)
    const u32 selSlot = player.selectedSlot() % 4u;
    for (u32 i = 0; i < 4u; ++i) {
        const bool sel        = (i == selSlot);
        const f32 targetScale = sel ? 1.20f : 1.00f;
        const f32 maxStep     = dt * 2.0f; // 0.20 delta in 0.10s
        if (m_slotScale[i] < targetScale) {
            m_slotScale[i] = std::min(targetScale, m_slotScale[i] + maxStep);
        } else if (m_slotScale[i] > targetScale) {
            m_slotScale[i] = std::max(targetScale, m_slotScale[i] - maxStep);
        }

        const f32 targetGlow = sel ? 0.96f : 0.0f;
        m_slotGlowAlpha[i] += (targetGlow - m_slotGlowAlpha[i]) * std::min(1.0f, dt * 16.0f);
        m_slotPop[i]        = std::max(0.0f, m_slotPop[i] - dt * 6.5f);
    }

    // 3. EnergyMeter recharging pulse feedback
    const f32 curEnergy   = player.energy();
    const bool recharging = (curEnergy > m_prevEnergy + 1e-4f) && (curEnergy < PlayerConstants::ENERGY_MAX - 0.5f);
    const f32 targetRegen = recharging ? 1.0f : 0.0f;
    m_energyRegenGlow    += (targetRegen - m_energyRegenGlow) * std::min(1.0f, dt * 10.0f);
    m_prevEnergy          = curEnergy;
}

void HudOverlay::buildFrame(
    u32                     frameIndex,
    VkExtent2D              extent,
    const PlayerController& player,
    f32                     timeOfDayHours,
    u32                     dayNumber,
    u32                     newbucks,
    f32                     health
) {
    if (!m_ready || extent.width == 0 || extent.height == 0) return;
    m_frames[frameIndex].quadCount = 0;

    const f32 W = static_cast<f32>(extent.width);
    const f32 H = static_cast<f32>(extent.height);
    // Exact Steam `HudUI` CanvasScaler: ScaleWithScreenSize (1920x1080, matchWidthOrHeight = 0.5)
    const f32 S = std::sqrt((W / 1920.0f) * (H / 1080.0f));

    // Exact OpenSans-Bold (baked px_size=56) metrics:
    //   digit/capital ink top = 19..20, ink bottom = 60..61 -> capH = 41/56, capCenter = 40/56
    auto pxForCapH = [](f32 capH) noexcept -> f32 {
        return capH * (56.0f / 41.0f);
    };
    auto textTopForCenterY = [](f32 centerY, f32 pxHeight) noexcept -> f32 {
        return centerY - pxHeight * (40.0f / 56.0f);
    };

    // Exact Unity `Image.Type.Sliced` 9-slice helper (with optional horizontal clipFrac [0..1] for RectMask2D meters)
    // `bL, bR, bT, bB` are Unity Sprite.m_Border texels; `texW, texH` are sprite pixel dimensions;
    // `ppuScale` converts sprite border texels to screen pixels (`(refPPU / spritePPU) * scale * S`, i.e. 0.5 * scale * S).
    auto push9Slice = [&](f32 x, f32 y, f32 w, f32 h, u32 texIdx,
                          f32 texW, f32 texH, f32 bL, f32 bR, f32 bT, f32 bB,
                          f32 ppuScale, f32 clipFrac = 1.0f,
                          const glm::vec4& color = {1.0f, 1.0f, 1.0f, 1.0f}) noexcept {
        if (w <= 0.0f || h <= 0.0f || clipFrac <= 0.0f) return;
        const f32 maxClipX = x + w * std::clamp(clipFrac, 0.0f, 1.0f);

        f32 pxL = bL * ppuScale;
        f32 pxR = bR * ppuScale;
        if (pxL + pxR > w && (pxL + pxR) > 0.0f) {
            const f32 k = w / (pxL + pxR);
            pxL *= k;
            pxR *= k;
        }
        f32 pxT = bT * ppuScale;
        f32 pxB = bB * ppuScale;
        if (pxT + pxB > h && (pxT + pxB) > 0.0f) {
            const f32 k = h / (pxT + pxB);
            pxT *= k;
            pxB *= k;
        }

        const f32 xs[4] = {x, x + pxL, x + w - pxR, x + w};
        const f32 ys[4] = {y, y + pxT, y + h - pxB, y + h};
        const f32 us[4] = {0.0f, bL / texW, 1.0f - bR / texW, 1.0f};
        const f32 vs[4] = {0.0f, bT / texH, 1.0f - bB / texH, 1.0f};

        for (int row = 0; row < 3; ++row) {
            const f32 qy0 = ys[row];
            const f32 qy1 = ys[row + 1];
            if (qy1 - qy0 < 0.05f) continue;
            for (int col = 0; col < 3; ++col) {
                const f32 qx0 = xs[col];
                const f32 qx1 = xs[col + 1];
                if (qx1 - qx0 < 0.05f || qx0 >= maxClipX) continue;
                const f32 cx1 = std::min(qx1, maxClipX);
                const f32 t   = (cx1 - qx0) / (qx1 - qx0);
                const f32 cu1 = us[col] + (us[col + 1] - us[col]) * t;
                pushQuad(frameIndex, qx0, qy0, cx1 - qx0, qy1 - qy0,
                         texIdx, color, {us[col], vs[row], cu1, vs[row + 1]});
            }
        }
    };

    // -------------------------------------------------------------------------
    // 1. Dynamic `CrosshairUI` (RenderDoc chunk=11655: 30.0 x 30.0 base)
    //    Exact level3 colors:
    //      hasTarget = (0.1089, 0.7410, 0.3132, 0.6970)
    //      noTarget  = (0.8196, 0.8196, 0.8196, 0.4902)
    //    Vibrates [1.0..1.2] when vacuuming (`vibrateAmount = 0.2`)
    // -------------------------------------------------------------------------
    {
        const f32 chScale = m_crosshairScale + m_crosshairJitter;
        const f32 retSz   = 30.0f * S * chScale;
        const glm::vec4 retCol = player.isPointedAtVaccable()
            ? glm::vec4{0.1089f, 0.7410f, 0.3132f, 0.6970f}
            : glm::vec4{0.8196f, 0.8196f, 0.8196f, 0.4902f};
        pushQuad(frameIndex, (W - retSz) * 0.5f, (H - retSz) * 0.5f, retSz, retSz,
                 m_texReticle, retCol);
    }

    // -------------------------------------------------------------------------
    // 2. Top-Left Day / Clock / Mail (exact RenderDoc chunks 11636, 11641, 11674 @ 1920x1080)
    //    Día 1:    x=26.6, cy=49.6, capH=28.0
    //    TimeIcon: x=25.4, y=81.4, w=41.3, h=41.3
    //    14:54:    x=77.9, cy=101.9, capH=27.9
    //    MailIcon: x=24.7, y=137.6, w=42.9, h=28.9
    // -------------------------------------------------------------------------
    {
        char dayBuf[32];
        std::snprintf(dayBuf, sizeof(dayBuf), "D\xC3\xAD""a %u", dayNumber);
        const f32 dayPx = pxForCapH(28.0f * S);
        pushText(frameIndex, 26.6f * S, textTopForCenterY(49.6f * S, dayPx), dayPx, dayBuf);

        const u32 hours    = static_cast<u32>(std::floor(timeOfDayHours)) % 24u;
        const u32 minutes  = static_cast<u32>(std::floor((timeOfDayHours - std::floor(timeOfDayHours)) * 60.0f)) % 60u;
        const bool isNight = (timeOfDayHours < 6.0f || timeOfDayHours >= 19.0f);
        pushQuad(frameIndex, 25.35f * S, 81.35f * S, 41.29f * S, 41.29f * S,
                 isNight ? m_texNotifMoon : m_texNotifDay);

        char timeBuf[16];
        std::snprintf(timeBuf, sizeof(timeBuf), "%02u:%02u", hours, minutes);
        const f32 timePx = pxForCapH(27.9f * S);
        pushText(frameIndex, 77.89f * S, textTopForCenterY(101.85f * S, timePx), timePx, timeBuf);

        pushQuad(frameIndex, 24.71f * S, 137.57f * S, 42.92f * S, 28.86f * S,
                 m_texNotifMail, {1.0f, 1.0f, 1.0f, 0.94f});
    }

    // -------------------------------------------------------------------------
    // 3. Bottom-Left Newbucks, Health Meter & Energy Meter
    //    Exact RenderDoc chunks 11624, 11628, 11650, 11660, 11674, 11716, 11720, 11786, 11798:
    //      CurrencyIcon: (24.0,  H-210.44), 52.0 x 51.4;  Text: x=100.76, cy=H-183.91, capH=28.08
    //      HealthIcon:   (24.04, H-144.62), 55.93 x 49.24
    //      Health Meter: Behind/Fill=(97.04, H-145.40, 195.92x48.7), Frame=(95.0, H-145.40, 200x48.7)
    //                    ValueText: cx=195.47, cy=H-120.14, capH=23.4
    //      EnergyIcon:   (29.06, H-81.28),  45.30 x 51.99
    //      Energy Meter: Behind/Fill=(97.04, H-80.70,  195.92x48.7), Frame=(95.0, H-80.70,  200x48.7)
    //                    ValueText: cx=195.47, cy=H-55.44,  capH=23.4
    //    Unity 9-slice borders (ppu=200, refPPU=100 -> 0.5*S):
    //      meter_back / meter_*_fill (194x70): L=40, R=40, T=0, B=0
    //      meter_front               (202x78): L=40, R=40, T=0, B=0
    // -------------------------------------------------------------------------
    {
        const f32 fillX = 97.04f * S;
        const f32 fillW = 195.92f * S;
        const f32 frmX  = 95.0f * S;
        const f32 frmW  = 200.0f * S;
        const f32 barH  = 48.7f * S;
        const f32 valPx = pxForCapH(23.4f * S);

        // Newbucks row
        pushQuad(frameIndex, 24.0f * S, H - 210.44f * S, 52.0f * S, 51.4f * S, m_texCoin);
        char bucksBuf[32];
        std::snprintf(bucksBuf, sizeof(bucksBuf), "%u", newbucks);
        const f32 curPx = pxForCapH(28.08f * S);
        pushText(frameIndex, 100.76f * S, textTopForCenterY(H - 183.91f * S, curPx), curPx, bucksBuf);

        // Health row
        const f32 healthY    = H - 145.40f * S;
        const f32 healthFrac = std::clamp(health / 100.0f, 0.0f, 1.0f);
        pushQuad(frameIndex, 24.04f * S, H - 144.62f * S, 55.93f * S, 49.24f * S, m_texHeart);
        push9Slice(fillX, healthY, fillW, barH, m_texMeterBack, 194.0f, 70.0f, 40.0f, 40.0f, 0.0f, 0.0f, 0.5f * S);
        if (healthFrac > 0.005f) {
            push9Slice(fillX, healthY, fillW, barH, m_texMeterHealth, 194.0f, 70.0f, 40.0f, 40.0f, 0.0f, 0.0f, 0.5f * S, healthFrac);
        }
        push9Slice(frmX, healthY, frmW, barH, m_texMeterFront, 202.0f, 78.0f, 40.0f, 40.0f, 0.0f, 0.0f, 0.5f * S);
        char hpBuf[16];
        std::snprintf(hpBuf, sizeof(hpBuf), "%u", static_cast<u32>(std::round(health)));
        pushText(frameIndex, 195.47f * S, textTopForCenterY(H - 120.14f * S, valPx),
                 valPx, hpBuf, {1.0f, 1.0f, 1.0f, 1.0f}, true, true);

        // Energy row
        const f32 energyY    = H - 80.70f * S;
        const f32 energyVal  = std::clamp(player.energy(), 0.0f, PlayerConstants::ENERGY_MAX);
        const f32 energyFrac = energyVal / PlayerConstants::ENERGY_MAX;
        pushQuad(frameIndex, 29.06f * S, H - 81.28f * S, 45.30f * S, 51.99f * S, m_texBolt);
        push9Slice(fillX, energyY, fillW, barH, m_texMeterBack, 194.0f, 70.0f, 40.0f, 40.0f, 0.0f, 0.0f, 0.5f * S);
        if (energyFrac > 0.005f) {
            const f32 regenBoost = 1.0f + m_energyRegenGlow * (0.12f + 0.08f * std::sin(m_hudTime * 10.0f));
            push9Slice(fillX, energyY, fillW, barH, m_texMeterEnergy, 194.0f, 70.0f, 40.0f, 40.0f, 0.0f, 0.0f,
                       0.5f * S, energyFrac, {std::min(1.25f, regenBoost), std::min(1.25f, regenBoost), std::min(1.25f, regenBoost), 1.0f});
        }
        push9Slice(frmX, energyY, frmW, barH, m_texMeterFront, 202.0f, 78.0f, 40.0f, 40.0f, 0.0f, 0.0f, 0.5f * S);
        char enBuf[16];
        std::snprintf(enBuf, sizeof(enBuf), "%u", static_cast<u32>(std::round(energyVal)));
        pushText(frameIndex, 195.47f * S, textTopForCenterY(H - 55.44f * S, valPx),
                 valPx, enBuf, {1.0f, 1.0f, 1.0f, 1.0f}, true, true);
    }

    // -------------------------------------------------------------------------
    // 4. Bottom-Center 4 Vacpack Ammo Slots (exact RenderDoc + level3 `AmmoSlotUI` + `AmmoSlotAnimator`)
    //    Slot centers: cx = W/2 + (-210, -70, +70, +210) * S, baseCy = H - 120.0 * S (960.0 @ 1080p)
    //    scale = animated 1.00 <-> 1.20 over 0.10s (+ subtle pop on capture/shoot)
    //      ammo_glow (selected): 165.88 x 192.00 * (scale/1.2) centered at (cx, baseCy)
    //      ammo_frame_back_*:    112.03 x 112.03 * scale centered at (cx, baseCy + 10.885 * scale * S)
    //      ammo_fill (Status):   112.03 x 104.42 * scale bottom-aligned inside back, exact `ColorPalette.Ammo`
    //      ammo_frame_front_*:   117.47 x 139.24 * scale centered at (cx, baseCy)
    //      ValueText (count):    capH = 23.4 * scale * S at (cx - 3.0 * scale * S, baseCy + 40.0 * scale * S)
    //      ammo_key (9-slice):   28.00 x 40.86 * scale centered at (cx - 32.5 * scale * S, baseCy + 78.0 * scale * S)
    //      Icon (slime face):    90.00 x 90.00 * scale centered at (cx, baseCy - 90.0 * scale * S) (perched above slot)
    //      Label (slime name):   centered at (cx, baseCy) inside the slot
    // -------------------------------------------------------------------------
    {
        const auto& slots   = player.ammoSlots();

        const f32 slotPitch = 140.0f * S;
        const f32 baseCy    = H - 120.0f * S;
        const f32 firstCx   = W * 0.5f - 1.5f * slotPitch;

        for (u32 i = 0; i < 4u; ++i) {
            const f32 popScale  = 1.0f + 0.08f * std::sin(m_slotPop[i] * 3.14159265f);
            const f32 scale     = m_slotScale[i] * popScale;
            const f32 glowAlpha = m_slotGlowAlpha[i];
            const f32 cx        = firstCx + static_cast<f32>(i) * slotPitch;
            const f32 cy        = baseCy;

            const AmmoSlot& slot   = slots[i];
            const bool      loaded = (slot.count > 0u);

            // Bright white selection aura (`ammo_glow.png`, RenderDoc chunk=11646: 165.88 x 192.00 @ scale=1.2)
            if (glowAlpha > 0.01f) {
                const f32 gScale = scale / 1.20f;
                const f32 glowW  = 165.88f * S * gScale;
                const f32 glowH  = 192.00f * S * gScale;
                pushQuad(frameIndex, cx - glowW * 0.5f, cy - glowH * 0.5f, glowW, glowH,
                         m_texAmmoGlow, {1.0f, 1.0f, 1.0f, glowAlpha});
            }

            // Back frame (`ammo_frame_back_*`, RenderDoc chunks 11632/11706: 112.03 x 112.03 * scale, +10.885 down)
            const f32 backSz = 112.03f * S * scale;
            const f32 backX  = cx - backSz * 0.5f;
            const f32 backCy = cy + 10.885f * S * scale;
            const f32 backY  = backCy - backSz * 0.5f;
            pushQuad(frameIndex, backX, backY, backSz, backSz,
                     loaded ? m_texAmmoBackLoad : m_texAmmoBackEmpty);

            // Vertical fill level (`ammo_fill.png`, 206x192 -> 112.03 x 104.42 * scale, bottom-aligned)
            // Tinted with exact Steam `SlimeAppearance.ColorPalette.Ammo` (full alpha 1.0)
            if (loaded) {
                const f32 fillFrac = std::clamp(
                    static_cast<f32>(slot.count) / static_cast<f32>(PlayerConstants::VAC_SLOT_CAPACITY),
                    0.05f, 1.0f);
                const f32 fillMaxH = backSz * (192.0f / 206.0f);
                const f32 fillH    = fillMaxH * fillFrac;
                const f32 fillY    = (backY + backSz) - fillH;
                const glm::vec4 fillTint = (slot.typeId == 0u)
                    ? glm::vec4{0.7961f, 0.1373f, 0.5176f, 1.00f}  // Exact Steam PinkNormal.ColorPalette.Ammo
                    : glm::vec4{0.3529f, 0.3490f, 0.3216f, 1.00f}; // Exact Steam TabbyNormal.ColorPalette.Ammo
                pushQuad(frameIndex, backX, fillY, backSz, fillH,
                         m_texAmmoFill, fillTint, {0.0f, 1.0f - fillFrac, 1.0f, 1.0f});
            }

            // Front bezel frame (`ammo_frame_front_*`, RenderDoc chunks 11702/11730: 117.47 x 139.24 * scale)
            const f32 frontW = 117.47f * S * scale;
            const f32 frontH = 139.24f * S * scale;
            pushQuad(frameIndex, cx - frontW * 0.5f, cy - frontH * 0.5f, frontW, frontH,
                     loaded ? m_texAmmoFrontLoad : m_texAmmoFrontEmpty);

            // Count badge (`ValueText`, exact level3 pos=(-3.0, -40.0), capH = 23.4 * scale * S)
            if (loaded) {
                char cntBuf[16];
                std::snprintf(cntBuf, sizeof(cntBuf), "%u", slot.count);
                const f32 cntPx = pxForCapH(23.4f * S * scale);
                const f32 cntCx = cx - 3.0f * S * scale;
                const f32 cntCy = cy + 40.0f * S * scale;
                pushText(frameIndex, cntCx, textTopForCenterY(cntCy, cntPx), cntPx,
                         cntBuf, {1.0f, 1.0f, 1.0f, 1.0f}, true, true);
            }

            // 9-sliced Keycap badge (`ammo_key.png`, RenderDoc chunks 11734/11760: 28.00 x 40.86 * scale)
            const f32 keyW  = 28.00f * S * scale;
            const f32 keyH  = 40.86f * S * scale;
            const f32 keyCx = cx - 32.50f * S * scale;
            const f32 keyCy = cy + 78.00f * S * scale;
            push9Slice(keyCx - keyW * 0.5f, keyCy - keyH * 0.5f, keyW, keyH,
                       m_texAmmoKey, 58.0f, 67.0f, 19.0f, 18.0f, 32.0f, 35.0f, 0.5f * S * scale);
            char keyBuf[4];
            std::snprintf(keyBuf, sizeof(keyBuf), "%u", i + 1u);
            const f32 keyPx = pxForCapH(23.1f * S * scale);
            pushText(frameIndex, keyCx, textTopForCenterY(keyCy + 0.9f * S * scale, keyPx),
                     keyPx, keyBuf, {0.22f, 0.24f, 0.28f, 1.0f}, false, true);

            // Slime Icon (`Icon`: exact level3 pos=(0, +90), sz=(90, 90), drawn after Ammo Slot so perched cleanly on top!)
            // + Item Name Label (`Label`: exact level3 pos=(0, 0), sz=(94, 40), centered inside slot)
            if (loaded) {
                const f32 iconS  = 90.0f * S * scale;
                const f32 iconCy = cy - 90.0f * S * scale;
                pushQuad(frameIndex, cx - iconS * 0.5f, iconCy - iconS * 0.5f, iconS, iconS,
                         (slot.typeId == 0u) ? m_texIconPink : m_texIconTabby);

                const char* line1 = "Slime";
                const char* line2 = (slot.typeId == 0u) ? "Rosa" : "Atigrado";
                const f32 maxLblW = 84.0f * S * scale;
                f32 lblPx = pxForCapH(13.0f * S * scale);
                const f32 w2 = measureTextWidth(line2, lblPx);
                if (w2 > maxLblW && w2 > 1.0f) {
                    lblPx *= (maxLblW / w2);
                }
                pushText(frameIndex, cx, textTopForCenterY(cy - 8.5f * S * scale, lblPx), lblPx,
                         line1, {1.0f, 1.0f, 1.0f, 0.96f}, true, true);
                pushText(frameIndex, cx, textTopForCenterY(cy + 9.5f * S * scale, lblPx), lblPx,
                         line2, {1.0f, 1.0f, 1.0f, 0.96f}, true, true);
            }
        }
    }
}

void HudOverlay::render(
    VkCommandBuffer cmd,
    u32             frameIndex,
    VkDescriptorSet bindlessSet,
    VkExtent2D      extent
) {
    if (!m_ready || extent.width == 0 || extent.height == 0) return;
    const auto& frame = m_frames[frameIndex];
    if (frame.quadCount == 0) return;

    const std::array<VkDescriptorSet, 2> sets = {bindlessSet, frame.set};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeLayout, 0, 2, sets.data(), 0, nullptr);

    const HudPushConstants pc{
        1.0f / static_cast<f32>(extent.width),
        1.0f / static_cast<f32>(extent.height),
        0.0f,
        0.0f,
    };
    vkCmdPushConstants(cmd, m_pipeLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(cmd, frame.quadCount * 6u, 1u, 0u, 0u);
}

} // namespace slime
