#pragma once

#include "core/Types.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

namespace slime {

// Shared per-frame Scene UBO layout matching engine/shaders/common.hlsli (binding 0, set 1)
struct alignas(16) SceneUniformsGpu {
    glm::mat4 viewProj{1.0f};
    glm::mat4 invViewProj{1.0f};
    glm::vec4 cameraPosTime{0.0f};
    glm::vec4 ambientSky{0.8392f, 0.6980f, 0.5216f, 1.0f};
    glm::vec4 ambientGround{0.8392f, 0.6975f, 0.5233f, 1.0f};
    glm::vec4 sunDirIntensity{0.42f, 0.78f, -0.46f, 1.05f};
    glm::vec4 sunColor{1.0f, 0.96f, 0.88f, 1.0f};
    glm::vec4 fogColor{0.4314f, 0.8784f, 0.6902f, 0.0f};
    glm::vec4 skyZenith{0.059f, 0.514f, 0.651f, 11.5f};
    glm::vec4 skyHorizon{0.431f, 0.882f, 0.694f, 0.0f};
    glm::vec4 fogParams{0.0042f, 38.0f, -2.0f, 0.045f};
    glm::vec4 pointLightPosRadius[4]{};
    glm::vec4 pointLightColor[4]{};
};
static_assert(sizeof(SceneUniformsGpu) == 400);

// Shared 16-byte draw push constants matching engine/shaders/common.hlsli
struct DrawPushConstants {
    u32 objectIdx = 0; // baseInstance for instanced slime batches
    u32 matIdx    = 0;
    u32 flags     = 0;
    u32 pad       = 0;
};
static_assert(sizeof(DrawPushConstants) == 16);

} // namespace slime
