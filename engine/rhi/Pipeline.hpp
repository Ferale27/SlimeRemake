#pragma once

#include "core/Types.hpp"

#include <filesystem>

#include <vulkan/vulkan.h>

namespace slime {

enum class BlendMode {
    Opaque,
    AlphaBlend,
    PremultipliedAlpha,
    Additive,
};

enum class VertexInputKind {
    None,
    PositionOnly, // pos(0) — depth-only shadow passes
    SlimeShadow,  // pos(0), color(5) — skinned slime depth-only shadow pass
    RanchEnv,     // pos(0), normal(1), uv0(3), color(5)
    RanchWorld,   // pos(0), normal(1), uv0(3), uv1(4), color(5)
    SlimeBody,     // pos(0), normal(1), uv0(3), uv1(4)
    SlimeBodyInst, // pos(0), normal(1), uv0(3), uv1(4), color(5) — 1:1 skinned instanced slimes
    SlimeFace,    // pos(0), normal(1), tangent(2), uv0(3), color(5)
    PosNrmTanUv0, // pos(0), normal(1), tangent(2), uv0(3) — first-person Vacpack viewmodel
};

struct GraphicsPipelineDesc {
    std::filesystem::path vertSpvPath;
    std::filesystem::path fragSpvPath;
    VkPipelineLayout      layout         = VK_NULL_HANDLE;
    VkFormat              colorFormat    = VK_FORMAT_B8G8R8A8_SRGB;
    VkFormat              depthFormat    = VK_FORMAT_D32_SFLOAT;
    BlendMode             blendMode      = BlendMode::Opaque;
    VertexInputKind       vertexInput    = VertexInputKind::RanchEnv;
    bool                  depthTest         = true;
    bool                  depthWrite        = true;
    VkCompareOp           depthCompare      = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkCullModeFlags       cullMode          = VK_CULL_MODE_BACK_BIT;
    VkSampleCountFlagBits samples           = VK_SAMPLE_COUNT_1_BIT;
    bool                  alphaToCoverage   = false;
    bool                  depthBiasEnable   = false;
    f32                   depthBiasConstant = 0.0f;
    f32                   depthBiasSlope    = 0.0f;
};

[[nodiscard]] bool createGraphicsPipeline(
    VkDevice                    device,
    const GraphicsPipelineDesc& desc,
    VkPipeline&                 outPipeline
);

} // namespace slime
