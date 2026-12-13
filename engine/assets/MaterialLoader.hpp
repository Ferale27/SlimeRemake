#pragma once

#include "core/Types.hpp"

#include <filesystem>

#include <glm/vec4.hpp>

namespace slime {

class VulkanContext;
class BindlessHeap;

struct alignas(16) SlimeBodyMaterialGpu {
    glm::vec4 topColor{1.0f, 0.4275f, 0.6510f, 1.0f};
    glm::vec4 middleColor{1.0f, 0.2353f, 0.3137f, 1.0f};
    glm::vec4 bottomColor{0.4196f, 0.0f, 0.2706f, 1.0f};
    glm::vec4 glossParams{1.2f, 0.452f, 0.0f, 1.0f};     // x=Gloss, y=GlossPower, z=UVHorizAdj, w=UVContrib
    glm::vec4 stripeRemap1{0.0f, 1.0f, 0.0f, 1.0f};      // minIn, maxIn, minOut, maxOut
    glm::vec4 bodyParams{1.0f, 0.0f, 0.0f, 0.0f};        // x=BodyLightingContrib, y=StripeSpeed, z=StripeUV1, w=0
    u32       stripeTexIdx = 0;
    u32       useStripes   = 0;
    u32       pad0         = 0;
    u32       pad1         = 0;
};
static_assert(sizeof(SlimeBodyMaterialGpu) == 112);

struct alignas(16) SlimeFaceMaterialGpu {
    glm::vec4 color0{0.1137f, 0.0392f, 0.0118f, 1.0f};   // Eyes: EyeRed   | Mouth: MouthTop
    glm::vec4 color1{0.3137f, 0.1216f, 0.0275f, 1.0f};   // Eyes: EyeGreen | Mouth: MouthMid
    glm::vec4 color2{0.9528f, 0.8915f, 0.8764f, 1.0f};   // Eyes: EyeBlue  | Mouth: MouthBot
    glm::vec4 animParams0{0.05f, 2.0f, -1.0f, 0.01f};    // ScaleAmp, XScaleSpd, YScaleSpd, WiggleAmp
    glm::vec4 animParams1{0.0f, -2.0f, 0.5f, 0.5f};      // XWiggleSpd, YWiggleSpd, SmoothStepBase, Cutoff
    glm::vec4 extraParams{0.2f, 0.0f, 0.0f, 0.0f};       // EyeGlare, DepthGreen, DepthBlue, pad
    u32       faceAtlasTexIdx = 0;
    u32       dripsTexIdx     = 0;
    u32       pad0            = 0;
    u32       pad1            = 0;
};
static_assert(sizeof(SlimeFaceMaterialGpu) == 112);

struct alignas(16) EnvMaterialGpu {
    glm::vec4 rampUpper{0.6324f, 0.5379f, 0.3348f, 1.0f};
    glm::vec4 rampLower{0.3098f, 0.4078f, 0.3922f, 1.0f};
    glm::vec4 texScales0{0.2f, 0.2f, 0.25f, 0.2f};       // primary, detail, topperMain, topperDetail
    glm::vec4 texScales1{0.3f, 0.25f, 0.5f, 0.5f};       // noise, topperDepth, topperCoverage, topperDepthStrength
    glm::vec4 flags{0.0f, 0.05f, 0.55f, 2.0f};           // isTopperOnly, gloss, glossPower, rampOffset
    u32       primaryTexIdx      = 0;
    u32       detailTexIdx       = 0;
    u32       topperMainTexIdx   = 0;
    u32       topperDetailTexIdx = 0;
    u32       noiseMaskTexIdx    = 0;
    u32       topperDepthTexIdx  = 0;
    u32       pad0               = 0;
    u32       pad1               = 0;
};
static_assert(sizeof(EnvMaterialGpu) == 112);

struct RanchLightingData {
    glm::vec4 ambientSky{0.8392f, 0.6980f, 0.5216f, 1.0f};     // sRGB Gamma (exact RenderDoc 2*cb2[0])
    glm::vec4 ambientEquator{0.8392f, 0.6975f, 0.5233f, 1.0f};
    glm::vec4 ambientGround{0.8392f, 0.6975f, 0.5233f, 1.0f};
    glm::vec4 fogColor{0.4314f, 0.8784f, 0.6902f, 0.0f};
};

[[nodiscard]] bool loadSlimeBodyMaterial(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& smatPath,
    SlimeBodyMaterialGpu&        outMat
);

[[nodiscard]] bool loadSlimeFaceMaterial(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& smatPath,
    bool                         isMouth,
    SlimeFaceMaterialGpu&        outMat
);

[[nodiscard]] bool loadEnvMaterial(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& smatPath,
    EnvMaterialGpu&              outMat
);

[[nodiscard]] bool loadRanchLighting(
    const std::filesystem::path& lightingJsonPath,
    RanchLightingData&           outLighting
);

} // namespace slime
