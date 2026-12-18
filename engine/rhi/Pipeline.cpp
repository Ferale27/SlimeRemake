#include "rhi/Pipeline.hpp"
#include "assets/MeshLoader.hpp"
#include "core/Log.hpp"

#include <array>
#include <fstream>
#include <vector>

namespace slime {

namespace {

bool readBinaryFile(const std::filesystem::path& path, std::vector<u32>& outWords) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        log::error("Failed to open SPIR-V shader: '{}'", path.string());
        return false;
    }
    const auto byteSize = static_cast<usize>(file.tellg());
    if (byteSize == 0 || (byteSize % 4) != 0) {
        log::error("Invalid SPIR-V size ({} bytes) for '{}'", byteSize, path.string());
        return false;
    }
    outWords.resize(byteSize / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(outWords.data()), static_cast<std::streamsize>(byteSize));
    return file.good();
}

VkShaderModule createShaderModule(VkDevice device, const std::filesystem::path& path) {
    std::vector<u32> words;
    if (!readBinaryFile(path, words)) {
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo info{};
    info.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = words.size() * sizeof(u32);
    info.pCode    = words.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &info, nullptr, &mod) != VK_SUCCESS) {
        log::error("vkCreateShaderModule failed for '{}'", path.string());
        return VK_NULL_HANDLE;
    }
    return mod;
}

} // namespace

bool createGraphicsPipeline(
    VkDevice                    device,
    const GraphicsPipelineDesc& desc,
    VkPipeline&                 outPipeline
) {
    outPipeline = VK_NULL_HANDLE;

    VkShaderModule vertMod = createShaderModule(device, desc.vertSpvPath);
    const bool hasFrag = !desc.fragSpvPath.empty();
    VkShaderModule fragMod = hasFrag ? createShaderModule(device, desc.fragSpvPath) : VK_NULL_HANDLE;
    if (vertMod == VK_NULL_HANDLE || (hasFrag && fragMod == VK_NULL_HANDLE)) {
        if (vertMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, vertMod, nullptr);
        if (fragMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, fragMod, nullptr);
        return false;
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    u32 stageCount = 1;
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod;
    stages[0].pName  = "VSMain";

    if (hasFrag) {
        stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragMod;
        stages[1].pName  = "PSMain";
        stageCount = 2;
    }

    // CookedVertex (72 bytes) vertex input layout
    VkVertexInputBindingDescription binding{};
    binding.binding   = 0;
    binding.stride    = sizeof(CookedVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::vector<VkVertexInputAttributeDescription> attrs;
    switch (desc.vertexInput) {
        case VertexInputKind::PositionOnly:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CookedVertex, pos)},
            };
            break;
        case VertexInputKind::SlimeShadow:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, pos)},
                {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, color)},
            };
            break;
        case VertexInputKind::RanchEnv:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, normal)},
                {3, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(CookedVertex, uv0)},
                {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, color)},
            };
            break;
        case VertexInputKind::RanchWorld:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, normal)},
                {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, tangent)},
                {3, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(CookedVertex, uv0)},
                {4, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(CookedVertex, uv1)},
                {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, color)},
            };
            break;
        case VertexInputKind::SlimeBody:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CookedVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CookedVertex, normal)},
                {3, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(CookedVertex, uv0)},
                {4, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(CookedVertex, uv1)},
            };
            break;
        case VertexInputKind::SlimeBodyInst:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, normal)},
                {3, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(CookedVertex, uv0)},
                {4, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(CookedVertex, uv1)},
                {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, color)},
            };
            break;
        case VertexInputKind::SlimeFace:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, normal)},
                {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, tangent)},
                {3, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(CookedVertex, uv0)},
                {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, color)},
            };
            break;
        case VertexInputKind::PosNrmTanUv0:
            attrs = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CookedVertex, normal)},
                {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CookedVertex, tangent)},
                {3, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(CookedVertex, uv0)},
            };
            break;
        case VertexInputKind::None:
        default:
            break;
    }

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    if (!attrs.empty()) {
        vertexInput.vertexBindingDescriptionCount   = 1;
        vertexInput.pVertexBindingDescriptions      = &binding;
        vertexInput.vertexAttributeDescriptionCount = static_cast<u32>(attrs.size());
        vertexInput.pVertexAttributeDescriptions    = attrs.data();
    }

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount  = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth   = 1.0f;
    rasterizer.cullMode    = desc.cullMode;
    // True Right-Handed lookAtRH + perspectiveRH_ZO + proj[1][1] *= -1.0f maps RH CCW meshes to CCW in Vulkan's Y-down framebuffer.
    rasterizer.frontFace               = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable         = desc.depthBiasEnable ? VK_TRUE : VK_FALSE;
    rasterizer.depthBiasConstantFactor = desc.depthBiasConstant;
    rasterizer.depthBiasSlopeFactor    = desc.depthBiasSlope;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType                 = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples  = desc.samples;
    multisampling.alphaToCoverageEnable = (desc.alphaToCoverage && desc.samples != VK_SAMPLE_COUNT_1_BIT)
        ? VK_TRUE : VK_FALSE;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable  = desc.depthTest ? VK_TRUE : VK_FALSE;
    depthStencil.depthWriteEnable = desc.depthWrite ? VK_TRUE : VK_FALSE;
    depthStencil.depthCompareOp   = desc.depthCompare;

    VkPipelineColorBlendAttachmentState colorBlendAtt{};
    colorBlendAtt.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    if (desc.blendMode == BlendMode::AlphaBlend) {
        colorBlendAtt.blendEnable         = VK_TRUE;
        colorBlendAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        colorBlendAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        colorBlendAtt.colorBlendOp        = VK_BLEND_OP_ADD;
        colorBlendAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        colorBlendAtt.alphaBlendOp        = VK_BLEND_OP_ADD;
    } else if (desc.blendMode == BlendMode::PremultipliedAlpha) {
        colorBlendAtt.blendEnable         = VK_TRUE;
        colorBlendAtt.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        colorBlendAtt.colorBlendOp        = VK_BLEND_OP_ADD;
        colorBlendAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        colorBlendAtt.alphaBlendOp        = VK_BLEND_OP_ADD;
    } else if (desc.blendMode == BlendMode::Additive) {
        colorBlendAtt.blendEnable         = VK_TRUE;
        colorBlendAtt.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAtt.colorBlendOp        = VK_BLEND_OP_ADD;
        colorBlendAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAtt.alphaBlendOp        = VK_BLEND_OP_ADD;
    } else {
        colorBlendAtt.blendEnable = VK_FALSE;
    }

    const bool hasColor = (desc.colorFormat != VK_FORMAT_UNDEFINED);

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = hasColor ? 1u : 0u;
    colorBlending.pAttachments    = hasColor ? &colorBlendAtt : nullptr;

    std::array<VkDynamicState, 2> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = static_cast<u32>(dynamicStates.size());
    dynamicState.pDynamicStates    = dynamicStates.data();

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.colorAttachmentCount    = hasColor ? 1u : 0u;
    renderingInfo.pColorAttachmentFormats = hasColor ? &desc.colorFormat : nullptr;
    renderingInfo.depthAttachmentFormat   = desc.depthFormat;

    VkGraphicsPipelineCreateInfo pipeInfo{};
    pipeInfo.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeInfo.pNext               = &renderingInfo;
    pipeInfo.stageCount          = stageCount;
    pipeInfo.pStages             = stages.data();
    pipeInfo.pVertexInputState   = &vertexInput;
    pipeInfo.pInputAssemblyState = &inputAssembly;
    pipeInfo.pViewportState      = &viewportState;
    pipeInfo.pRasterizationState = &rasterizer;
    pipeInfo.pMultisampleState   = &multisampling;
    pipeInfo.pDepthStencilState  = &depthStencil;
    pipeInfo.pColorBlendState    = &colorBlending;
    pipeInfo.pDynamicState       = &dynamicState;
    pipeInfo.layout              = desc.layout;

    const VkResult res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &outPipeline);

    vkDestroyShaderModule(device, vertMod, nullptr);
    if (fragMod != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device, fragMod, nullptr);
    }

    if (res != VK_SUCCESS) {
        log::error("vkCreateGraphicsPipelines failed (VkResult={})", static_cast<i32>(res));
        return false;
    }
    return true;
}

} // namespace slime
