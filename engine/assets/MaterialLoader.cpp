#include "assets/MaterialLoader.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/VulkanContext.hpp"
#include "core/Log.hpp"

#include <fstream>
#include <string>

#include <nlohmann/json.hpp>

namespace slime {

namespace {

using json = nlohmann::json;

bool readJson(const std::filesystem::path& path, json& outJson) {
    std::ifstream f(path);
    if (!f.is_open()) {
        log::error("Failed to open JSON: '{}'", path.string());
        return false;
    }
    try {
        f >> outJson;
    } catch (const std::exception& e) {
        log::error("JSON parse error in '{}': {}", path.string(), e.what());
        return false;
    }
    return true;
}

glm::vec4 getColorSrgb(const json& j, const char* key, const glm::vec4& fallback) {
    if (!j.contains("colors") || !j["colors"].contains(key)) return fallback;
    const auto& entry = j["colors"][key];
    if (!entry.contains("srgb") || entry["srgb"].size() < 4) return fallback;
    const auto& a = entry["srgb"];
    return {a[0].get<f32>(), a[1].get<f32>(), a[2].get<f32>(), a[3].get<f32>()};
}

f32 getFloat(const json& j, const char* key, f32 fallback) {
    if (!j.contains("floats") || !j["floats"].contains(key)) return fallback;
    return j["floats"][key].get<f32>();
}

u32 loadSlotTex(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& phase1Root,
    const json&                  j,
    const char*                  slotName,
    u32                          fallbackIdx,
    bool                         generateMipmaps,
    f32*                         outScaleX = nullptr
) {
    if (!j.contains("textures") || !j["textures"].contains(slotName)) {
        return fallbackIdx;
    }
    const auto& t = j["textures"][slotName];
    if (outScaleX && t.contains("scale") && t["scale"].size() >= 1) {
        *outScaleX = t["scale"][0].get<f32>();
    }
    if (!t.contains("file")) {
        return fallbackIdx;
    }
    const auto texPath = phase1Root / t["file"].get<std::string>();
    return heap.loadTexture(vk, texPath, generateMipmaps);
}

} // namespace

bool loadSlimeBodyMaterial(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& smatPath,
    SlimeBodyMaterialGpu&        outMat
) {
    json j;
    if (!readJson(smatPath, j)) return false;

    outMat = {};
    outMat.topColor    = getColorSrgb(j, "_TopColor",    outMat.topColor);
    outMat.middleColor = getColorSrgb(j, "_MiddleColor", outMat.middleColor);
    outMat.bottomColor = getColorSrgb(j, "_BottomColor", outMat.bottomColor);

    outMat.glossParams = {
        getFloat(j, "_Gloss", 1.2f),
        getFloat(j, "_GlossPower", 0.452f),
        getFloat(j, "_LightingUVHorizontalAdjust", 0.0f),
        getFloat(j, "_LightingUVContribution", 1.0f),
    };

    outMat.stripeRemap1 = getColorSrgb(j, "_StripeRemap1", {0.0f, 1.0f, 0.0f, 1.0f});
    outMat.bodyParams = {
        getFloat(j, "_BodyLightingContribution", 1.0f),
        getFloat(j, "_StripeSpeed", 0.0f),
        getFloat(j, "_StripeUV1", 0.0f),
        0.0f,
    };

    const std::string shader = j.value("shader", "");
    const bool hasStripeTex = j.contains("textures") && j["textures"].contains("_StripeTexture");
    outMat.useStripes   = (shader.find("Stripe") != std::string::npos || hasStripeTex) ? 1u : 0u;
    outMat.stripeTexIdx = loadSlotTex(vk, heap, phase1Root, j, "_StripeTexture", heap.whiteTextureIndex(), true);
    return true;
}

bool loadSlimeFaceMaterial(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& smatPath,
    bool                         isMouth,
    SlimeFaceMaterialGpu&        outMat
) {
    json j;
    if (!readJson(smatPath, j)) return false;

    outMat = {};
    if (!isMouth) {
        outMat.color0 = getColorSrgb(j, "_EyeRed",   {0.1137f, 0.0392f, 0.0118f, 1.0f});
        outMat.color1 = getColorSrgb(j, "_EyeGreen", {0.3137f, 0.1216f, 0.0275f, 1.0f});
        outMat.color2 = getColorSrgb(j, "_EyeBlue",  {0.9528f, 0.8915f, 0.8764f, 1.0f});
        outMat.animParams1.z = getFloat(j, "_EyeSmoothStepBase", 0.5f);
        outMat.extraParams.x = getFloat(j, "_EyeGlare", 0.2f);
        outMat.extraParams.y = getFloat(j, "_DepthGreen", 0.0f);
        outMat.extraParams.z = getFloat(j, "_DepthBlue", 0.0f);
    } else {
        outMat.color0 = getColorSrgb(j, "_MouthTop", {0.2471f, 0.0f, 0.1373f, 1.0f});
        outMat.color1 = getColorSrgb(j, "_MouthMid", {0.4941f, 0.0157f, 0.0196f, 1.0f});
        outMat.color2 = getColorSrgb(j, "_MouthBot", {0.7529f, 0.1451f, 0.2588f, 1.0f});
        outMat.animParams1.z = getFloat(j, "_MouthSmoothStepBase", 0.55f);
    }

    outMat.animParams0 = {
        getFloat(j, "_ScaleAmplitude", 0.05f),
        getFloat(j, "_XScaleSpeed", 2.0f),
        getFloat(j, "_YScaleSpeed", -1.0f),
        getFloat(j, "_WiggleAmplitude", 0.01f),
    };
    outMat.animParams1.x = getFloat(j, "_XWiggleSpeed", 0.0f);
    outMat.animParams1.y = getFloat(j, "_YWiggleSpeed", -2.0f);
    outMat.animParams1.w = getFloat(j, "_Cutoff", 0.5f);

    // Disable mipmaps on 64x64 SDF FaceAtlas so sharp SDF contours stay pristine at all distances
    outMat.faceAtlasTexIdx = loadSlotTex(vk, heap, phase1Root, j, "_FaceAtlas", heap.blackTextureIndex(), false);
    outMat.dripsTexIdx     = loadSlotTex(vk, heap, phase1Root, j, "_Drips",     heap.blackTextureIndex(), true);
    return true;
}

bool loadEnvMaterial(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& smatPath,
    EnvMaterialGpu&              outMat
) {
    json j;
    if (!readJson(smatPath, j)) return false;

    outMat = {};
    outMat.rampUpper = getColorSrgb(j, "_RampUpper", outMat.rampUpper);
    outMat.rampLower = getColorSrgb(j, "_SeaLevelRampLower", outMat.rampLower);

    f32 sPrimary = 0.2f, sDetail = 0.2f, sTopMain = 0.25f, sTopDetail = 0.2f, sNoise = 0.3f, sTopDepth = 0.25f;
    outMat.primaryTexIdx      = loadSlotTex(vk, heap, phase1Root, j, "_PrimaryTex",      heap.whiteTextureIndex(), true, &sPrimary);
    outMat.detailTexIdx       = loadSlotTex(vk, heap, phase1Root, j, "_DetailTex",       heap.whiteTextureIndex(), true, &sDetail);
    outMat.topperMainTexIdx   = loadSlotTex(vk, heap, phase1Root, j, "_Topper_MainTex",  heap.whiteTextureIndex(), true, &sTopMain);
    outMat.topperDetailTexIdx = loadSlotTex(vk, heap, phase1Root, j, "_TopperDetailTex", heap.whiteTextureIndex(), true, &sTopDetail);
    outMat.noiseMaskTexIdx    = loadSlotTex(vk, heap, phase1Root, j, "_DetailNoiseMask", heap.blackTextureIndex(), true, &sNoise);
    outMat.topperDepthTexIdx  = loadSlotTex(vk, heap, phase1Root, j, "_TopperDepth",     heap.whiteTextureIndex(), true, &sTopDepth);

    outMat.texScales0 = {sPrimary, sDetail, sTopMain, sTopDetail};
    outMat.texScales1 = {
        sNoise,
        sTopDepth,
        getFloat(j, "_TopperCoverage", 0.75f),
        getFloat(j, "_TopperDepthStrength", 0.5f),
    };

    const std::string shader = j.value("shader", "");
    outMat.flags = {
        (shader.find("Topper Only") != std::string::npos) ? 1.0f : 0.0f,
        getFloat(j, "_Gloss", 0.05f),
        getFloat(j, "_GlossPower", 0.5f),
        getFloat(j, "_RampOffset", 2.0f),
    };
    return true;
}

bool loadRanchLighting(
    const std::filesystem::path& lightingJsonPath,
    RanchLightingData&           outLighting
) {
    json j;
    if (!readJson(lightingJsonPath, j)) return false;

    auto readCol = [&](const char* key, const glm::vec4& fallback) -> glm::vec4 {
        if (!j.contains(key) || !j[key].contains("srgb") || j[key]["srgb"].size() < 4) return fallback;
        const auto& a = j[key]["srgb"];
        return {a[0].get<f32>(), a[1].get<f32>(), a[2].get<f32>(), a[3].get<f32>()};
    };

    outLighting.ambientSky     = readCol("ambient_sky",     outLighting.ambientSky);
    outLighting.ambientEquator = readCol("ambient_equator", outLighting.ambientEquator);
    outLighting.ambientGround  = readCol("ambient_ground",  outLighting.ambientGround);
    outLighting.fogColor       = readCol("fog_color",       outLighting.fogColor);
    return true;
}

} // namespace slime
