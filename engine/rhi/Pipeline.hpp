#pragma once

#include "core/Types.hpp"

#include <filesystem>

#include <vulkan/vulkan.h>

namespace slime {

enum class BlendMode {
    Opaque,
    PremultipliedAlpha,
};

enum class VertexInputKind {
    None,
    RanchEnv,  // pos(0), normal(1), uv0(3), color(5)
    SlimeBody, // pos(0), normal(1), uv0(3), uv1(4)
    SlimeFace, // pos(0), normal(1), tangent(2), uv0(3), color(5)
};

struct GraphicsPipelineDesc {
    std::filesystem::path vertSpvPath;
    std::filesystem::path fragSpvPath;
    VkPipelineLayout      layout         = VK_NULL_HANDLE;
    VkFormat              colorFormat    = VK_FORMAT_B8G8R8A8_SRGB;
    VkFormat              depthFormat    = VK_FORMAT_D32_SFLOAT;
    BlendMode             blendMode      = BlendMode::Opaque;
    VertexInputKind       vertexInput    = VertexInputKind::RanchEnv;
    bool                  depthTest      = true;
    bool                  depthWrite     = true;
    VkCompareOp           depthCompare   = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkCullModeFlags       cullMode       = VK_CULL_MODE_BACK_BIT;
};

[[nodiscard]] bool createGraphicsPipeline(
    VkDevice                    device,
    const GraphicsPipelineDesc& desc,
    VkPipeline&                 outPipeline
);

} // namespace slime
