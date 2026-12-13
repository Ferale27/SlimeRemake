#include "scene/RanchScene.hpp"
#include "core/Log.hpp"
#include "platform/Window.hpp"
#include "rhi/Pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

#include <glm/gtc/matrix_transform.hpp>

namespace slime {

namespace {

constexpr u32 BODY_MAT_PINK  = 0;
constexpr u32 BODY_MAT_TABBY = 1;

constexpr u32 FACE_MAT_PINK_EYES   = 0;
constexpr u32 FACE_MAT_PINK_MOUTH  = 1;
constexpr u32 FACE_MAT_TABBY_EYES  = 2;
constexpr u32 FACE_MAT_TABBY_MOUTH = 3;

void drawMeshInstanced(VkCommandBuffer cmd, const GpuMesh& mesh, u32 instanceCount) {
    if (instanceCount == 0) return;
    const VkBuffer     vb     = mesh.vertexBuffer.buffer;
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
    vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, mesh.indexCount, instanceCount, 0, 0, 0);
}

inline f32 rand01(u32& state) noexcept {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<f32>(state & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

} // namespace

bool RanchScene::init(
    VulkanContext&               vk,
    const std::filesystem::path& phase1Root,
    const std::filesystem::path& ranchRoot,
    const std::filesystem::path& shadersDir,
    u32                          initialSlimeCount
) {
    // 1. Preallocate 64-byte aligned Arenas (16 MB perm + 4 MB scratch per frame -> zero heap allocs in loop!)
    if (!m_permArena.init(16u * 1024u * 1024u) || !m_scratchArena.init(4u * 1024u * 1024u)) {
        log::error("RanchScene: ArenaAllocator init failed");
        return false;
    }
    if (!m_slimes.init(m_permArena)) {
        log::error("RanchScene: SlimeWorldSoA init failed");
        return false;
    }
    m_packedInstances.reserve(SlimeWorldSoA::MAX_SLIMES);

    // 2. Init BindlessHeap & Real Ranch World (Megabuffer + Multi-Draw Indirect)
    if (!m_bindless.init(vk)) {
        return false;
    }
    if (!m_ranchWorld.init(vk, m_bindless, ranchRoot)) {
        shutdown(vk);
        return false;
    }
    if (!m_heightGrid.load(ranchRoot / "heightgrid.bin")) {
        shutdown(vk);
        return false;
    }
    if (!m_physics.init(ranchRoot / "ranch_colliders.scol", m_ranchWorld.spawnPoint())) {
        shutdown(vk);
        return false;
    }
    m_player.init(m_ranchWorld.spawnPoint());

    // 3. Load Slime body & ears/tail meshes + Phase 1 exact materials & lighting
    if (!loadCookedMesh(vk, phase1Root / "pink_slime/body.smesh", m_slimeBodyMesh) ||
        !loadCookedMesh(vk, phase1Root / "tabby_slime/ears_and_tail.smesh", m_tabbyEarsMesh)) {
        shutdown(vk);
        return false;
    }

    m_slimeBodyMats.resize(2);
    if (!loadSlimeBodyMaterial(vk, m_bindless, phase1Root, phase1Root / "pink_slime/body.smat.json", m_slimeBodyMats[BODY_MAT_PINK]) ||
        !loadSlimeBodyMaterial(vk, m_bindless, phase1Root, phase1Root / "tabby_slime/body.smat.json", m_slimeBodyMats[BODY_MAT_TABBY])) {
        shutdown(vk);
        return false;
    }

    m_slimeFaceMats.resize(4);
    if (!loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "pink_slime/eyes_happy.smat.json", false, m_slimeFaceMats[FACE_MAT_PINK_EYES]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "pink_slime/mouth_happy.smat.json", true,  m_slimeFaceMats[FACE_MAT_PINK_MOUTH]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "tabby_slime/eyes_happy.smat.json", false, m_slimeFaceMats[FACE_MAT_TABBY_EYES]) ||
        !loadSlimeFaceMaterial(vk, m_bindless, phase1Root, phase1Root / "tabby_slime/mouth_happy.smat.json", true,  m_slimeFaceMats[FACE_MAT_TABBY_MOUTH])) {
        shutdown(vk);
        return false;
    }
    (void)loadRanchLighting(phase1Root / "ranch_env/ranch_lighting.json", m_lighting);

    // 4. Create Descriptors, GPU Buffers, and Pipelines
    if (!createDescriptorsAndBuffers(vk) || !createPipelines(vk, shadersDir)) {
        shutdown(vk);
        return false;
    }

    // 5. Populate initial slimes across the Ranch courtyard
    spawnSlimeBatch(initialSlimeCount);

    log::info("RanchScene ready! Spawn=({:.2f}, {:.2f}, {:.2f}), InitialSlimes={}, RanchIndirectDraws={}",
              m_ranchWorld.spawnPoint().x, m_ranchWorld.spawnPoint().y, m_ranchWorld.spawnPoint().z,
              m_slimes.count, m_ranchWorld.drawCount());
    return true;
}

void RanchScene::spawnSlimeBatch(u32 targetTotalCount) {
    const u32 clamped = std::min(targetTotalCount, SlimeWorldSoA::MAX_SLIMES);
    u32 rng = 0x51A9E123u ^ (m_slimes.count * 2654435761u);

    while (m_slimes.count < clamped) {
        const f32 angle = rand01(rng) * 6.2831853f;
        const f32 dist  = 2.6f + std::sqrt(rand01(rng)) * 19.5f;
        const f32 x     = std::cos(angle) * dist;
        const f32 z     = std::sin(angle) * dist;
        f32 gy = 0.0f;
        glm::vec3 gn{0.0f, 1.0f, 0.0f};
        m_heightGrid.sample(x, z, gy, gn);

        const f32 y    = gy + 0.35f + rand01(rng) * 2.8f;
        const f32 vx   = (rand01(rng) - 0.5f) * 3.0f;
        const f32 vz   = (rand01(rng) - 0.5f) * 3.0f;
        const f32 r    = 0.45f + (rand01(rng) - 0.5f) * 0.08f;
        const u8  type = (m_slimes.count % 3u == 0u) ? 1u : 0u; // ~67% Pink, ~33% Tabby
        m_slimes.spawn(x, y, z, vx, 0.0f, vz, r, type);
    }
}

bool RanchScene::createDescriptorsAndBuffers(VulkanContext& vk) {
    VkDevice device = vk.device();

    // Set 1 layout matching common.hlsli + ranch_world + slime_instanced bindings (0..7)
    std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<u32>(bindings.size());
    layoutInfo.pBindings    = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_sceneSetLayout) != VK_SUCCESS) {
        log::error("RanchScene: vkCreateDescriptorSetLayout failed");
        return false;
    }

    std::array<VkDescriptorPoolSize, 2> poolSizes{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT * 7u};

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets       = VulkanContext::MAX_FRAMES_IN_FLIGHT;
    poolInfo.poolSizeCount = static_cast<u32>(poolSizes.size());
    poolInfo.pPoolSizes    = poolSizes.data();
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_scenePool) != VK_SUCCESS) {
        log::error("RanchScene: vkCreateDescriptorPool failed");
        return false;
    }

    for (auto& fg : m_frameGpu) {
        const VkDeviceSize instBytes = sizeof(SlimeInstanceGpu) * SlimeWorldSoA::MAX_SLIMES;
        if (!createGpuBuffer(vk, sizeof(SceneUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, fg.sceneUbo) ||
            !createGpuBuffer(vk, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.dummyObjSsbo) ||
            !createGpuBuffer(vk, sizeof(SlimeBodyMaterialGpu) * m_slimeBodyMats.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeBodySsbo) ||
            !createGpuBuffer(vk, sizeof(SlimeFaceMaterialGpu) * m_slimeFaceMats.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeFaceSsbo) ||
            !createGpuBuffer(vk, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.dummyEnvSsbo) ||
            !createGpuBuffer(vk, instBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fg.slimeInstancesSsbo)) {
            return false;
        }

        std::memcpy(fg.slimeBodySsbo.mappedPtr, m_slimeBodyMats.data(), sizeof(SlimeBodyMaterialGpu) * m_slimeBodyMats.size());
        std::memcpy(fg.slimeFaceSsbo.mappedPtr, m_slimeFaceMats.data(), sizeof(SlimeFaceMaterialGpu) * m_slimeFaceMats.size());

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool     = m_scenePool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts        = &m_sceneSetLayout;
        if (vkAllocateDescriptorSets(device, &allocInfo, &fg.set) != VK_SUCCESS) {
            return false;
        }

        std::array<VkDescriptorBufferInfo, 8> bufInfos{};
        bufInfos[0] = {fg.sceneUbo.buffer,               0, fg.sceneUbo.size};
        bufInfos[1] = {fg.dummyObjSsbo.buffer,           0, fg.dummyObjSsbo.size};
        bufInfos[2] = {fg.slimeBodySsbo.buffer,          0, fg.slimeBodySsbo.size};
        bufInfos[3] = {fg.slimeFaceSsbo.buffer,          0, fg.slimeFaceSsbo.size};
        bufInfos[4] = {fg.dummyEnvSsbo.buffer,           0, fg.dummyEnvSsbo.size};
        bufInfos[5] = {m_ranchWorld.instancesBuffer(),   0, m_ranchWorld.instancesSize()};
        bufInfos[6] = {m_ranchWorld.materialsBuffer(),   0, m_ranchWorld.materialsSize()};
        bufInfos[7] = {fg.slimeInstancesSsbo.buffer,     0, fg.slimeInstancesSsbo.size};

        std::array<VkWriteDescriptorSet, 8> writes{};
        for (u32 i = 0; i < 8; ++i) {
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

bool RanchScene::createPipelines(VulkanContext& vk, const std::filesystem::path& shadersDir) {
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
        return false;
    }

    const VkFormat colorFmt = vk.swapchainFormat();
    const VkFormat depthFmt = vk.depthFormat();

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

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "ranch_world.vert.hlsl.spv";
        d.fragSpvPath  = shadersDir / "ranch_world.frag.hlsl.spv";
        d.layout       = m_pipelineLayout;
        d.colorFormat  = colorFmt;
        d.depthFormat  = depthFmt;
        d.blendMode    = BlendMode::Opaque;
        d.vertexInput  = VertexInputKind::RanchEnv;
        d.depthTest    = true;
        d.depthWrite   = true;
        d.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        d.cullMode     = VK_CULL_MODE_BACK_BIT;
        if (!createGraphicsPipeline(device, d, m_ranchWorldPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_body_inst.vert.hlsl.spv";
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
        if (!createGraphicsPipeline(device, d, m_slimeBodyInstPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_face_inst.vert.hlsl.spv";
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
        if (!createGraphicsPipeline(device, d, m_slimeMouthInstPipeline)) return false;
    }

    {
        GraphicsPipelineDesc d{};
        d.vertSpvPath  = shadersDir / "slime_face_inst.vert.hlsl.spv";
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
        if (!createGraphicsPipeline(device, d, m_slimeEyesInstPipeline)) return false;
    }

    return true;
}

void RanchScene::update(Window& window, const FrameInput& input, f32 dt) {
    m_time += dt;

    if (input.pressedTab) {
        m_mouseLookActive = !m_mouseLookActive;
    }
    window.setRelativeMouseMode(m_mouseLookActive);

    if (input.pressedResetCam) {
        m_physics.resetPlayer(m_ranchWorld.spawnPoint());
        m_player.init(m_ranchWorld.spawnPoint());
    }

    if (input.pressedF1) {
        spawnSlimeBatch(m_slimes.count + 500u);
    }
    if (input.pressedF2) {
        spawnSlimeBatch(5000u);
    }
    if (input.pressedF3) {
        m_slimes.clear();
        spawnSlimeBatch(100u);
    }

    // 1. Update Beatrix 1:1 + Jetpack + Vacpack on Jolt
    m_player.update(input, m_physics, dt, m_mouseLookActive);

    // 2. Step all slimes in O(N) using AVX2 SIMD + Arena Spatial Hashing
    const auto t0 = std::chrono::steady_clock::now();
    m_solver.step(m_slimes, m_scratchArena, m_heightGrid, m_player, dt, glm::vec3(0.0f));
    const auto t1 = std::chrono::steady_clock::now();
    m_lastSolverMs = std::chrono::duration<f32, std::milli>(t1 - t0).count();

    // 3. Telemetry in window title every 0.25s
    m_titleAccumSec += dt;
    ++m_fpsFrames;
    if (m_titleAccumSec >= 0.25f) {
        const f32 fps   = static_cast<f32>(m_fpsFrames) / m_titleAccumSec;
        const f32 frameMs = 1000.0f / std::max(fps, 1.0f);
        const auto& ammo  = m_player.ammoSlots();
        u32 pinkAmmo = 0, tabbyAmmo = 0;
        for (const auto& s : ammo) {
            if (s.typeId == 0) pinkAmmo  += s.count;
            else               tabbyAmmo += s.count;
        }
        const std::string title = std::format(
            "SlimeEngine Ranch 1:1 | Slimes: {} | {:.0f} FPS ({:.2f} ms | AVX2 Solver: {:.2f} ms) | Energy: {:.0f}% | Vac[Pink:{} Tabby:{}]",
            m_slimes.count, fps, frameMs, m_lastSolverMs, m_player.energy(), pinkAmmo, tabbyAmmo
        );
        window.setTitle(title);
        m_titleAccumSec = 0.0f;
        m_fpsFrames     = 0;
    }
}

void RanchScene::render(VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent) {
    PerFrameGpu& fg = m_frameGpu[frameIndex];

    const glm::vec3 eyePos = m_player.eyePosition();
    const glm::vec3 fwd    = m_player.forwardDir();
    const glm::mat4 view   = glm::lookAt(eyePos, eyePos + fwd, glm::vec3(0.0f, 1.0f, 0.0f));

    const f32 aspect = (extent.height > 0)
        ? (static_cast<f32>(extent.width) / static_cast<f32>(extent.height))
        : (16.0f / 9.0f);
    glm::mat4 proj = glm::perspective(glm::radians(65.0f), aspect, 0.1f, 350.0f);
    proj[1][1] *= -1.0f;

    const glm::mat4 viewProj = proj * view;

    SceneUniformsGpu sceneUbo{};
    sceneUbo.viewProj        = viewProj;
    sceneUbo.invViewProj     = glm::inverse(viewProj);
    sceneUbo.cameraPosTime   = {eyePos.x, eyePos.y, eyePos.z, m_time};
    sceneUbo.ambientSky      = m_lighting.ambientSky;
    sceneUbo.ambientGround   = m_lighting.ambientGround;
    sceneUbo.sunDirIntensity = {0.42f, 0.78f, -0.46f, 1.05f};
    sceneUbo.sunColor        = {1.0f, 0.96f, 0.88f, 1.0f};
    sceneUbo.fogColor        = m_lighting.fogColor;
    std::memcpy(fg.sceneUbo.mappedPtr, &sceneUbo, sizeof(sceneUbo));

    // Pack SoA slimes into compact Pink [0..pinkCount) + Tabby [pinkCount..total) GPU instances
    m_pinkCount  = 0;
    m_tabbyCount = 0;
    for (u32 i = 0; i < m_slimes.count; ++i) {
        if (m_slimes.typeId[i] == 0) ++m_pinkCount;
        else                         ++m_tabbyCount;
    }
    const u32 totalSlimes = m_pinkCount + m_tabbyCount;
    m_packedInstances.resize(totalSlimes);

    u32 pCursor = 0;
    u32 tCursor = m_pinkCount;
    for (u32 i = 0; i < m_slimes.count; ++i) {
        const f32 scale = m_slimes.radius[i] / 0.4879f;
        const SlimeInstanceGpu inst{
            {m_slimes.posX[i], m_slimes.posY[i], m_slimes.posZ[i], scale},
            {m_slimes.yaw[i], m_slimes.squash[i], static_cast<f32>(m_slimes.typeId[i]), static_cast<f32>(m_slimes.exprId[i])},
        };
        if (m_slimes.typeId[i] == 0) m_packedInstances[pCursor++] = inst;
        else                         m_packedInstances[tCursor++] = inst;
    }

    if (totalSlimes > 0) {
        std::memcpy(fg.slimeInstancesSsbo.mappedPtr, m_packedInstances.data(),
                    sizeof(SlimeInstanceGpu) * totalSlimes);
    }

    std::array<VkDescriptorSet, 2> sets = {m_bindless.descriptorSet(), fg.set};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout,
                            0, static_cast<u32>(sets.size()), sets.data(), 0, nullptr);

    auto push = [&](u32 baseInstance, u32 matIdx) {
        DrawPushConstants pc{baseInstance, matIdx, 0, 0};
        vkCmdPushConstants(cmd, m_pipelineLayout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pc), &pc);
    };

    // Pass 1: Far, Far Range Daytime Sky
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    // Pass 2: Entire Real Ranch in ONE Multi-Draw Indirect call
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ranchWorldPipeline);
    m_ranchWorld.drawIndirect(cmd);

    // Pass 3..5: ALL 5,000 Slimes in just 7 instanced draw calls total!
    if (totalSlimes > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeBodyInstPipeline);
        if (m_pinkCount > 0) {
            push(0, BODY_MAT_PINK);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_pinkCount);
        }
        if (m_tabbyCount > 0) {
            push(m_pinkCount, BODY_MAT_TABBY);
            drawMeshInstanced(cmd, m_tabbyEarsMesh, m_tabbyCount);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_tabbyCount);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeMouthInstPipeline);
        if (m_pinkCount > 0) {
            push(0, FACE_MAT_PINK_MOUTH);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_pinkCount);
        }
        if (m_tabbyCount > 0) {
            push(m_pinkCount, FACE_MAT_TABBY_MOUTH);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_tabbyCount);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_slimeEyesInstPipeline);
        if (m_pinkCount > 0) {
            push(0, FACE_MAT_PINK_EYES);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_pinkCount);
        }
        if (m_tabbyCount > 0) {
            push(m_pinkCount, FACE_MAT_TABBY_EYES);
            drawMeshInstanced(cmd, m_slimeBodyMesh, m_tabbyCount);
        }
    }
}

void RanchScene::shutdown(VulkanContext& vk) {
    vk.waitIdle();
    VkDevice     device = vk.device();
    VmaAllocator alloc  = vk.allocator();

    auto destroyPipe = [&](VkPipeline& p) {
        if (device != VK_NULL_HANDLE && p != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    destroyPipe(m_slimeEyesInstPipeline);
    destroyPipe(m_slimeMouthInstPipeline);
    destroyPipe(m_slimeBodyInstPipeline);
    destroyPipe(m_ranchWorldPipeline);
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
        destroyGpuBuffer(alloc, fg.slimeInstancesSsbo);
        destroyGpuBuffer(alloc, fg.dummyEnvSsbo);
        destroyGpuBuffer(alloc, fg.slimeFaceSsbo);
        destroyGpuBuffer(alloc, fg.slimeBodySsbo);
        destroyGpuBuffer(alloc, fg.dummyObjSsbo);
        destroyGpuBuffer(alloc, fg.sceneUbo);
        fg.set = VK_NULL_HANDLE;
    }

    destroyGpuMesh(alloc, m_tabbyEarsMesh);
    destroyGpuMesh(alloc, m_slimeBodyMesh);

    m_physics.shutdown();
    m_ranchWorld.shutdown(vk);
    m_bindless.shutdown(vk);
    m_scratchArena.shutdown();
    m_permArena.shutdown();
}

} // namespace slime
