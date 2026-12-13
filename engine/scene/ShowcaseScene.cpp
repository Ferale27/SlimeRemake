#include "scene/ShowcaseScene.hpp"
#include "core/Log.hpp"
#include "platform/Window.hpp"
#include "rhi/Pipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace slime {

namespace {

constexpr u32 OBJ_GROUND      = 0;
constexpr u32 OBJ_ROCK_RIGHT  = 1;
constexpr u32 OBJ_ROCK_LEFT   = 2;
constexpr u32 OBJ_PINK_SLIME  = 3;
constexpr u32 OBJ_TABBY_SLIME = 4;

constexpr u32 BODY_MAT_PINK  = 0;
constexpr u32 BODY_MAT_TABBY = 1;

constexpr u32 FACE_MAT_PINK_EYES   = 0;
constexpr u32 FACE_MAT_PINK_MOUTH  = 1;
constexpr u32 FACE_MAT_TABBY_EYES  = 2;
constexpr u32 FACE_MAT_TABBY_MOUTH = 3;

constexpr u32 ENV_MAT_GRASS = 0;
constexpr u32 ENV_MAT_ROCK  = 1;

void bindAndDrawMesh(VkCommandBuffer cmd, const GpuMesh& mesh) {
    const VkBuffer     vb     = mesh.vertexBuffer.buffer;
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
    vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
}

} // namespace

void ShowcaseScene::resetCamera() {
    m_target   = {0.0f, 0.86f, 0.0f};
    m_yaw      = 0.0f;
    m_pitch    = 0.24f;
    m_distance = 2.75f;
}

bool ShowcaseScene::init(
    VulkanContext&               vk,
    const std::filesystem::path& assetsRoot,
    const std::filesystem::path& shadersDir
) {
    resetCamera();

    if (!m_bindless.init(vk)) {
        log::error("ShowcaseScene: BindlessHeap init failed");
        return false;
    }

    // 1. Load cooked Phase 1 meshes (.smesh)
    if (!loadCookedMesh(vk, assetsRoot / "pink_slime/body.smesh", m_slimeBodyMesh) ||
        !loadCookedMesh(vk, assetsRoot / "tabby_slime/ears_and_tail.smesh", m_tabbyEarsMesh) ||
        !loadCookedMesh(vk, assetsRoot / "ranch_env/ranch_ground_mound.smesh", m_ranchGroundMesh) ||
        !loadCookedMesh(vk, assetsRoot / "ranch_env/ranch_rock.smesh", m_ranchRockMesh)) {
        log::error("ShowcaseScene: Failed loading cooked Phase 1 meshes from '{}'", assetsRoot.string());
        shutdown(vk);
        return false;
    }

    // 2. Load cooked Phase 1 materials (.smat.json + textures into BindlessHeap)
    m_slimeBodyMats.resize(2);
    if (!loadSlimeBodyMaterial(vk, m_bindless, assetsRoot, assetsRoot / "pink_slime/body.smat.json", m_slimeBodyMats[BODY_MAT_PINK]) ||
        !loadSlimeBodyMaterial(vk, m_bindless, assetsRoot, assetsRoot / "tabby_slime/body.smat.json", m_slimeBodyMats[BODY_MAT_TABBY])) {
        shutdown(vk);
        return false;
    }

    m_slimeFaceMats.resize(4);
    if (!loadSlimeFaceMaterial(vk, m_bindless, assetsRoot, assetsRoot / "pink_slime/eyes_happy.smat.json", false, m_slimeFaceMats[FACE_MAT_PINK_EYES]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, assetsRoot, assetsRoot / "pink_slime/mouth_happy.smat.json", true,  m_slimeFaceMats[FACE_MAT_PINK_MOUTH]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, assetsRoot, assetsRoot / "tabby_slime/eyes_happy.smat.json", false, m_slimeFaceMats[FACE_MAT_TABBY_EYES]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, assetsRoot, assetsRoot / "tabby_slime/mouth_happy.smat.json", true,  m_slimeFaceMats[FACE_MAT_TABBY_MOUTH])) {
        shutdown(vk);
        return false;
    }

    // Preload expression textures (1=Happy, 2=Elated, 3=Blink) with mipmaps disabled for crisp SDF
    m_defaultFaceTex[0] = m_slimeFaceMats[FACE_MAT_PINK_EYES].faceAtlasTexIdx;
    m_defaultFaceTex[1] = m_bindless.loadTexture(vk, assetsRoot / "textures/face_default_elated.png", false);
    m_defaultFaceTex[2] = m_bindless.loadTexture(vk, assetsRoot / "textures/face_default_blink.png", false);

    m_tabbyFaceTex[0]   = m_slimeFaceMats[FACE_MAT_TABBY_MOUTH].faceAtlasTexIdx;
    m_tabbyFaceTex[1]   = m_bindless.loadTexture(vk, assetsRoot / "textures/face_tabby_elated.png", false);
    m_tabbyFaceTex[2]   = m_defaultFaceTex[2]; // Blink uses default blink mouth/eyes cleanly

    m_envMats.resize(2);
    if (!loadEnvMaterial(vk, m_bindless, assetsRoot, assetsRoot / "ranch_env/cliff_reef.smat.json", m_envMats[ENV_MAT_GRASS]) ||
        !loadEnvMaterial(vk, m_bindless, assetsRoot, assetsRoot / "ranch_env/rock_reef.smat.json",  m_envMats[ENV_MAT_ROCK])) {
        shutdown(vk);
        return false;
    }

    (void)loadRanchLighting(assetsRoot / "ranch_env/ranch_lighting.json", m_lighting);

    // 3. Place Phase 2 diorama objects
    m_objects.resize(5);
    auto setObj = [&](u32 idx, const glm::mat4& model) {
        m_objects[idx].model     = model;
        m_objects[idx].normalMat = glm::inverseTranspose(model);
    };

    // Ranch grassy ground mound
    setObj(OBJ_GROUND,
           glm::scale(glm::translate(glm::mat4(1.0f), {0.0f, 0.0f, 0.0f}), {1.65f, 1.0f, 1.65f}));

    // Ranch rocks framing the background
    {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), {1.65f, 0.34f, 0.95f});
        m = glm::rotate(m, 0.55f, {0.0f, 1.0f, 0.0f});
        m = glm::scale(m, {1.35f, 1.55f, 1.35f});
        setObj(OBJ_ROCK_RIGHT, m);
    }
    {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), {-1.75f, 0.28f, 1.05f});
        m = glm::rotate(m, -1.15f, {0.0f, 1.0f, 0.0f});
        m = glm::scale(m, {1.15f, 1.35f, 1.15f});
        setObj(OBJ_ROCK_LEFT, m);
    }

    // Pink Slime (left) and Tabby Slime (right, 3/4 angle so ears + face + striped tail all show)
    {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), {-0.66f, 0.42f, -0.04f});
        m = glm::rotate(m, 0.24f, {0.0f, 1.0f, 0.0f});
        setObj(OBJ_PINK_SLIME, m);
    }
    {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), {0.64f, 0.42f, -0.04f});
        m = glm::rotate(m, -0.46f, {0.0f, 1.0f, 0.0f});
        setObj(OBJ_TABBY_SLIME, m);
    }

    // 4. Create per-frame descriptors, GPU buffers, and pipelines
    if (!createDescriptorsAndBuffers(vk)) {
        shutdown(vk);
        return false;
    }
    if (!createPipelines(vk, shadersDir)) {
        shutdown(vk);
        return false;
    }

    log::info("ShowcaseScene Phase 2 initialized cleanly (Pink Slime + Tabby Slime + Ranch Terrain/Rocks)");
    return true;
}

bool ShowcaseScene::createDescriptorsAndBuffers(VulkanContext& vk) {
    VkDevice device = vk.device();

    // Set 1 layout: binding 0 = SceneUBO, 1 = Objects, 2 = SlimeBodyMats, 3 = SlimeFaceMats, 4 = EnvMats
    std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<u32>(bindings.size());
    layoutInfo.pBindings    = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_sceneSetLayout) != VK_SUCCESS) {
        log::error("Failed creating scene VkDescriptorSetLayout");
        return false;
    }

    std::array<VkDescriptorPoolSize, 2> poolSizes{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT * 4u};

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets       = VulkanContext::MAX_FRAMES_IN_FLIGHT;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes.size());
    poolInfo.pPoolSizes    = poolSizes.data();
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_scenePool) != VK_SUCCESS) {
        log::error("Failed creating scene VkDescriptorPool");
        return false;
    }

    for (auto& fg : m_frameGpu) {
        if (!createGpuBuffer(vk, sizeof(SceneUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, fg.sceneUbo) ||
            !createGpuBuffer(vk, sizeof(ObjectDataGpu) * m_objects.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.objectsSsbo) ||
            !createGpuBuffer(vk, sizeof(SlimeBodyMaterialGpu) * m_slimeBodyMats.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeBodySsbo) ||
            !createGpuBuffer(vk, sizeof(SlimeFaceMaterialGpu) * m_slimeFaceMats.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeFaceSsbo) ||
            !createGpuBuffer(vk, sizeof(EnvMaterialGpu) * m_envMats.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.envMatSsbo)) {
            return false;
        }

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool     = m_scenePool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts        = &m_sceneSetLayout;
        if (vkAllocateDescriptorSets(device, &allocInfo, &fg.set) != VK_SUCCESS) {
            log::error("Failed allocating per-frame scene descriptor set");
            return false;
        }

        std::array<VkDescriptorBufferInfo, 5> bufInfos{};
        bufInfos[0] = {fg.sceneUbo.buffer,      0, fg.sceneUbo.size};
        bufInfos[1] = {fg.objectsSsbo.buffer,   0, fg.objectsSsbo.size};
        bufInfos[2] = {fg.slimeBodySsbo.buffer, 0, fg.slimeBodySsbo.size};
        bufInfos[3] = {fg.slimeFaceSsbo.buffer, 0, fg.slimeFaceSsbo.size};
        bufInfos[4] = {fg.envMatSsbo.buffer,    0, fg.envMatSsbo.size};

        std::array<VkWriteDescriptorSet, 5> writes{};
        for (u32 i = 0; i < 5; ++i) {
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = fg.set;
            writes[i].dstBinding      = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = (i == 0) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &bufInfos[i];
        }
        vkUpdateDescriptorSets(device, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);
    }

    return true;
}

bool ShowcaseScene::createPipelines(VulkanContext& vk, const std::filesystem::path& shadersDir) {
    VkDevice device = vk.device();

    std::array<VkDescriptorSetLayout, 2> setLayouts = {
        m_bindless.layout(),
        m_sceneSetLayout,
    };

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset     = 0;
    pushRange.size       = sizeof(DrawPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount         = static_cast<u32>(setLayouts.size());
    layoutInfo.pSetLayouts            = setLayouts.data();
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges    = &pushRange;

    if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        log::error("vkCreatePipelineLayout failed");
        return false;
    }

    const VkFormat colorFmt = vk.swapchainFormat();
    const VkFormat depthFmt = vk.depthFormat();

    // 1. Sky fullscreen background
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath    = shadersDir / "sky.vert.hlsl.spv";
        d.fragSpvPath    = shadersDir / "sky.frag.hlsl.spv";
        d.layout         = m_pipelineLayout;
        d.colorFormat    = colorFmt;
        d.depthFormat    = depthFmt;
        d.blendMode      = BlendMode::Opaque;
        d.vertexInput    = VertexInputKind::None;
        d.depthTest      = false;
        d.depthWrite     = false;
        d.cullMode       = VK_CULL_MODE_NONE;
        if (!createGraphicsPipeline(device, d, m_skyPipeline)) return false;
    }

    // 2. Ranch environment (Triplanar Topper + Vertex Colors)
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "ranch_env.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "ranch_env.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::Opaque;
        d.vertexInput  = VertexInputKind::RanchEnv;
        d.depthTest    = true;
        d.depthWrite   = true;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        if (!createGraphicsPipeline(device, d, m_ranchEnvPipeline)) return false;
    }

    // 3. Slime Body & Accessories (Opaque)
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_body.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "slime_body.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::Opaque;
        d.vertexInput  = VertexInputKind::SlimeBody;
        d.depthTest    = true;
        d.depthWrite   = true;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        if (!createGraphicsPipeline(device, d, m_slimeBodyPipeline)) return false;
    }

    // 4. Slime Mouth (Premultiplied Alpha, LESS_OR_EQUAL on slime_default — exact RenderDoc match)
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_face.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "slime_mouth.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::PremultipliedAlpha;
        d.vertexInput  = VertexInputKind::SlimeFace;
        d.depthTest    = true;
        d.depthWrite   = true;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        if (!createGraphicsPipeline(device, d, m_slimeMouthPipeline)) return false;
    }

    // 5. Slime Eyes (Premultiplied Alpha, LESS_OR_EQUAL on slime_default — exact RenderDoc match)
    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_face.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "slime_eyes.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::PremultipliedAlpha;
        d.vertexInput  = VertexInputKind::SlimeFace;
        d.depthTest    = true;
        d.depthWrite   = true;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        if (!createGraphicsPipeline(device, d, m_slimeEyesPipeline)) return false;
    }

    return true;
}

void ShowcaseScene::update(const FrameInput& input, f32 dt) {
    if (input.pressedTogglePause) {
        m_paused = !m_paused;
    }
    if (input.pressedResetCam) {
        resetCamera();
    }
    if (input.pressedExpression >= 0 && input.pressedExpression < 3) {
        m_expressionIdx = static_cast<u32>(input.pressedExpression);
        m_slimeFaceMats[FACE_MAT_PINK_EYES].faceAtlasTexIdx   = m_defaultFaceTex[m_expressionIdx];
        m_slimeFaceMats[FACE_MAT_PINK_MOUTH].faceAtlasTexIdx  = m_defaultFaceTex[m_expressionIdx];
        m_slimeFaceMats[FACE_MAT_TABBY_EYES].faceAtlasTexIdx  = m_defaultFaceTex[m_expressionIdx];
        m_slimeFaceMats[FACE_MAT_TABBY_MOUTH].faceAtlasTexIdx = m_tabbyFaceTex[m_expressionIdx];
        log::info("Switched slime expression to mode {}", m_expressionIdx + 1);
    }

    if (!m_paused) {
        m_time += dt;
    }

    if (input.leftMouseDown) {
        m_yaw   -= input.mouseDeltaX * 0.0065f;
        m_pitch += input.mouseDeltaY * 0.0065f;
        m_pitch  = std::clamp(m_pitch, -0.35f, 1.35f);
    }

    if (std::abs(input.wheelDelta) > 0.001f) {
        m_distance = std::clamp(m_distance * std::pow(0.9f, input.wheelDelta), 1.35f, 8.5f);
    }

    const f32 moveSpeed = 1.6f * dt;
    const glm::vec3 forward{std::sin(m_yaw), 0.0f, std::cos(m_yaw)};
    const glm::vec3 right{std::cos(m_yaw), 0.0f, -std::sin(m_yaw)};
    if (input.keyW) m_target += forward * moveSpeed;
    if (input.keyS) m_target -= forward * moveSpeed;
    if (input.keyD) m_target += right * moveSpeed;
    if (input.keyA) m_target -= right * moveSpeed;
    if (input.keyE) m_target.y += moveSpeed;
    if (input.keyQ) m_target.y -= moveSpeed;
}

void ShowcaseScene::render(VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent) {
    PerFrameGpu& fg = m_frameGpu[frameIndex];

    // Compute orbit camera positioned on -Z looking toward +Z (directly at slime front faces)
    const f32 cp = std::cos(m_pitch);
    const f32 sp = std::sin(m_pitch);
    const f32 sy = std::sin(m_yaw);
    const f32 cy = std::cos(m_yaw);

    const glm::vec3 camPos = m_target + glm::vec3(-sy * cp, sp, -cy * cp) * m_distance;
    const glm::mat4 view   = glm::lookAt(camPos, m_target, glm::vec3(0.0f, 1.0f, 0.0f));

    const f32 aspect = (extent.height > 0)
        ? (static_cast<f32>(extent.width) / static_cast<f32>(extent.height))
        : (16.0f / 9.0f);
    glm::mat4 proj = glm::perspective(glm::radians(42.0f), aspect, 0.05f, 100.0f);
    proj[1][1] *= -1.0f; // Vulkan NDC Y-down flip (preserves CCW front-face winding)

    const glm::mat4 viewProj = proj * view;

    SceneUniformsGpu sceneUbo{};
    sceneUbo.viewProj        = viewProj;
    sceneUbo.invViewProj     = glm::inverse(viewProj);
    sceneUbo.cameraPosTime   = {camPos.x, camPos.y, camPos.z, m_time};
    sceneUbo.ambientSky      = m_lighting.ambientSky;
    sceneUbo.ambientGround   = m_lighting.ambientGround;
    sceneUbo.sunDirIntensity = {0.42f, 0.78f, -0.46f, 1.05f};
    sceneUbo.sunColor        = {1.0f, 0.96f, 0.88f, 1.0f};
    sceneUbo.fogColor        = m_lighting.fogColor;

    std::memcpy(fg.sceneUbo.mappedPtr,      &sceneUbo,             sizeof(sceneUbo));
    std::memcpy(fg.objectsSsbo.mappedPtr,   m_objects.data(),      sizeof(ObjectDataGpu) * m_objects.size());
    std::memcpy(fg.slimeBodySsbo.mappedPtr, m_slimeBodyMats.data(),sizeof(SlimeBodyMaterialGpu) * m_slimeBodyMats.size());
    std::memcpy(fg.slimeFaceSsbo.mappedPtr, m_slimeFaceMats.data(),sizeof(SlimeFaceMaterialGpu) * m_slimeFaceMats.size());
    std::memcpy(fg.envMatSsbo.mappedPtr,    m_envMats.data(),      sizeof(EnvMaterialGpu) * m_envMats.size());

    // Bind global Bindless (set 0) + Per-Frame Scene/Material tables (set 1)
    std::array<VkDescriptorSet, 2> sets = {m_bindless.descriptorSet(), fg.set};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout,
                            0, static_cast<u32>(sets.size()), sets.data(), 0, nullptr);

    auto push = [&](u32 objIdx, u32 matIdx) {
        DrawPushConstants pc{objIdx, matIdx, 0, 0};
        vkCmdPushConstants(cmd, m_pipelineLayout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pc), &pc);
    };

    // Pass 1: Sunny Far, Far Range Sky
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    // Pass 2: Ranch Environment (Grass Mound + Background Rocks)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ranchEnvPipeline);
    push(OBJ_GROUND, ENV_MAT_GRASS);
    bindAndDrawMesh(cmd, m_ranchGroundMesh);
    push(OBJ_ROCK_RIGHT, ENV_MAT_ROCK);
    bindAndDrawMesh(cmd, m_ranchRockMesh);
    push(OBJ_ROCK_LEFT, ENV_MAT_ROCK);
    bindAndDrawMesh(cmd, m_ranchRockMesh);

    // Pass 3: Opaque Slime Bodies + Tabby Ears & Tail (exact RenderDoc order)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeBodyPipeline);
    push(OBJ_PINK_SLIME, BODY_MAT_PINK);
    bindAndDrawMesh(cmd, m_slimeBodyMesh);

    push(OBJ_TABBY_SLIME, BODY_MAT_TABBY);
    bindAndDrawMesh(cmd, m_tabbyEarsMesh);
    bindAndDrawMesh(cmd, m_slimeBodyMesh);

    // Pass 4: Slime Mouths (Premultiplied Alpha, LESS_OR_EQUAL on slime_default)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeMouthPipeline);
    push(OBJ_PINK_SLIME, FACE_MAT_PINK_MOUTH);
    bindAndDrawMesh(cmd, m_slimeBodyMesh);
    push(OBJ_TABBY_SLIME, FACE_MAT_TABBY_MOUTH);
    bindAndDrawMesh(cmd, m_slimeBodyMesh);

    // Pass 5: Slime Eyes (Premultiplied Alpha, LESS_OR_EQUAL on slime_default)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeEyesPipeline);
    push(OBJ_PINK_SLIME, FACE_MAT_PINK_EYES);
    bindAndDrawMesh(cmd, m_slimeBodyMesh);
    push(OBJ_TABBY_SLIME, FACE_MAT_TABBY_EYES);
    bindAndDrawMesh(cmd, m_slimeBodyMesh);
}

void ShowcaseScene::shutdown(VulkanContext& vk) {
    vk.waitIdle();
    VkDevice     device = vk.device();
    VmaAllocator alloc  = vk.allocator();

    auto destroyPipe = [&](VkPipeline& p) {
        if (device != VK_NULL_HANDLE && p != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    destroyPipe(m_slimeEyesPipeline);
    destroyPipe(m_slimeMouthPipeline);
    destroyPipe(m_slimeBodyPipeline);
    destroyPipe(m_ranchEnvPipeline);
    destroyPipe(m_skyPipeline);

    if (device != VK_NULL_HANDLE) {
        if (m_pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
            m_pipelineLayout = VK_NULL_HANDLE;
        }
        if (m_scenePool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_scenePool, nullptr);
            m_scenePool = VK_NULL_HANDLE;
        }
        if (m_sceneSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_sceneSetLayout, nullptr);
            m_sceneSetLayout = VK_NULL_HANDLE;
        }
    }

    for (auto& fg : m_frameGpu) {
        destroyGpuBuffer(alloc, fg.envMatSsbo);
        destroyGpuBuffer(alloc, fg.slimeFaceSsbo);
        destroyGpuBuffer(alloc, fg.slimeBodySsbo);
        destroyGpuBuffer(alloc, fg.objectsSsbo);
        destroyGpuBuffer(alloc, fg.sceneUbo);
        fg.set = VK_NULL_HANDLE;
    }

    destroyGpuMesh(alloc, m_ranchRockMesh);
    destroyGpuMesh(alloc, m_ranchGroundMesh);
    destroyGpuMesh(alloc, m_tabbyEarsMesh);
    destroyGpuMesh(alloc, m_slimeBodyMesh);

    m_bindless.shutdown(vk);
}

} // namespace slime
