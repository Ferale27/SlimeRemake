#include "gameplay/VacpackViewmodel.hpp"
#include "core/Log.hpp"
#include "gameplay/PlayerController.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/Pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json.hpp>

namespace slime {

namespace {

// Literal 1:1 GPU ModelView matrix captured live from Steam Slime Rancher (RenderDoc chunk=11541):
// V_weapon * M_world * diag(1, 1, -1, 1) — column-major glm::mat4 (scale = 100.0, exact idle pose)
[[nodiscard]] glm::mat4 makeBaseVacMv() noexcept {
    glm::mat4 mv(1.0f);
    mv[0] = glm::vec4( 99.002081f,  -0.464249f, -14.084521f, 0.0f);
    mv[1] = glm::vec4( 13.879418f, -14.090014f,  98.024664f, 0.0f);
    mv[2] = glm::vec4( -2.439601f, -99.001297f, -13.884956f, 0.0f);
    mv[3] = glm::vec4(  1.804797f,  -1.621735f,  -1.070225f, 1.0f);
    return mv;
}

[[nodiscard]] glm::mat4 makeDepthCompressedPerspective(f32 fovYRad, f32 aspect, f32 zNear, f32 zFar, f32 depthScale) noexcept {
    glm::mat4 p = glm::perspective(fovYRad, aspect, zNear, zFar);
    p[1][1] *= -1.0f; // Vulkan clip Y-down
    // Compress NDC depth [0, 1] -> [0, depthScale] so viewmodel never clips into Ranch walls
    glm::mat4 compress(1.0f);
    compress[2][2] = depthScale;
    return compress * p;
}

[[nodiscard]] glm::mat4 unityRowMajorToGlm(const std::array<f32, 16>& r) noexcept {
    glm::mat4 m(1.0f);
    for (int col = 0; col < 4; ++col) {
        m[col][0] = r[0 * 4 + col];
        m[col][1] = r[1 * 4 + col];
        m[col][2] = r[2 * 4 + col];
        m[col][3] = r[3 * 4 + col];
    }
    return m;
}

[[nodiscard]] glm::mat4 unityTrs(const glm::vec3& pos, const glm::quat& rot, const glm::vec3& scl) noexcept {
    glm::mat4 m = glm::mat4_cast(glm::normalize(rot));
    m[0] *= scl.x;
    m[1] *= scl.y;
    m[2] *= scl.z;
    m[3] = glm::vec4(pos, 1.0f);
    return m;
}

// Conjugate a Unity LH matrix by S = diag(1, 1, -1, 1) into Vulkan RH .smesh space
[[nodiscard]] glm::mat4 conjugateZ(const glm::mat4& m) noexcept {
    glm::mat4 o = m;
    // Flip row 2 and col 2 (entry (2,2) flips twice -> unchanged)
    o[2][0] = -o[2][0];
    o[2][1] = -o[2][1];
    o[2][3] = -o[2][3];
    o[0][2] = -o[0][2];
    o[1][2] = -o[1][2];
    o[3][2] = -o[3][2];
    return o;
}

[[nodiscard]] glm::quat slerpShortest(const glm::quat& a, const glm::quat& b, f32 t) noexcept {
    glm::quat bAdj = (glm::dot(a, b) < 0.0f) ? -b : b;
    return glm::normalize(glm::slerp(a, bAdj, t));
}

// Smooth centered pseudo-random oscillator matching UFPS `vp_SmoothRandom.GetVector3Centered`
[[nodiscard]] glm::vec3 smoothRandomCentered(f32 t) noexcept {
    return {
        0.55f * std::sin(t * 2.13f) + 0.30f * std::sin(t * 5.07f + 1.1f) + 0.15f * std::cos(t * 9.31f),
        0.55f * std::cos(t * 1.91f + 0.7f) + 0.30f * std::sin(t * 4.43f + 2.3f) + 0.15f * std::sin(t * 8.17f),
        0.55f * std::sin(t * 1.67f + 2.1f) + 0.30f * std::cos(t * 3.89f + 0.4f) + 0.15f * std::sin(t * 7.53f),
    };
}

[[nodiscard]] bool createDialQuadMesh(VulkanContext& vk, GpuMesh& outMesh) {
    // Exact Unity built-in `Quad` [-0.5..+0.5] matching Steam RenderDoc chunk=11570 (`Vac Display`)
    constexpr f32 h = 0.5f;
    const std::array<CookedVertex, 4> verts = {{
        {{-h, -h, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}, {0.0f, 1.0f}, {4, 1, 1, 1}},
        {{ h, -h, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f}, {4, 1, 1, 1}},
        {{ h,  h, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}, {4, 1, 1, 1}},
        {{-h,  h, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {4, 1, 1, 1}},
    }};
    const std::array<u32, 6> indices = {0, 1, 2, 0, 2, 3};

    if (!uploadToDeviceBuffer(vk, verts.data(), sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, outMesh.vertexBuffer) ||
        !uploadToDeviceBuffer(vk, indices.data(), sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, outMesh.indexBuffer)) {
        return false;
    }
    outMesh.vertexCount = 4;
    outMesh.indexCount  = 6;
    outMesh.submeshes   = {{0, 6, 0, 0}};
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Exact UFPS `vp_Spring` 60 Hz 2nd-order damped spring
// -----------------------------------------------------------------------------
void VacpackViewmodel::VpSpring::addForce(const glm::vec3& f) noexcept {
    velocity += f;
    state    += velocity;
}

void VacpackViewmodel::VpSpring::addSoftForce(const glm::vec3& f, i32 frames) noexcept {
    const i32 n = std::clamp(frames, 1, static_cast<i32>(softForce.size()));
    const glm::vec3 step = f / static_cast<f32>(n);
    addForce(step);
    for (i32 i = 0; i < n - 1; ++i) {
        softForce[static_cast<usize>(i)] += step;
    }
}

void VacpackViewmodel::VpSpring::fixedUpdate() noexcept {
    prevState = state;
    if (glm::dot(softForce[0], softForce[0]) > 0.0f) {
        addForce(softForce[0]);
        for (usize i = 0; i + 1 < softForce.size(); ++i) {
            softForce[i] = softForce[i + 1];
        }
        softForce.back() = glm::vec3(0.0f);
    }
    velocity += (restState - state) * stiffness;
    velocity *= damping;
    if (glm::dot(velocity, velocity) > 1e-12f) {
        state += velocity;
    } else {
        velocity = glm::vec3(0.0f);
        state    = restState;
    }
}

bool VacpackViewmodel::loadAnimations(const std::filesystem::path& animsPath) {
    m_hasAnims = false;
    for (auto& m : m_boneDeltas) m = glm::mat4(1.0f);
    m_vacDeltaVk = glm::mat4(1.0f);

    if (!std::filesystem::exists(animsPath)) {
        log::warn("VacpackViewmodel: {} not found — running rigid viewmodel", animsPath.string());
        return false;
    }

    std::ifstream f(animsPath);
    if (!f.is_open()) return false;

    try {
        const auto j = nlohmann::json::parse(f);

        // 1. Bindposes (5 x 16 row-major floats in Unity LH space)
        if (!j.contains("bindposes") || j["bindposes"].size() != NUM_BONES) return false;
        for (u32 b = 0; b < NUM_BONES; ++b) {
            std::array<f32, 16> raw{};
            for (u32 k = 0; k < 16; ++k) raw[k] = j["bindposes"][b][k].get<f32>();
            m_bindPoses[b] = unityRowMajorToGlm(raw);
        }
        m_b4Inv = glm::inverse(m_bindPoses[4]);

        // 2. Rest bones
        if (j.contains("bones") && j["bones"].size() == NUM_BONES) {
            for (u32 b = 0; b < NUM_BONES; ++b) {
                const auto& jb = j["bones"][b];
                m_restBones[b].pos   = {jb["pos"][0].get<f32>(), jb["pos"][1].get<f32>(), jb["pos"][2].get<f32>()};
                // Unity JSON stores [x, y, z, w]; GLM quat ctor is (w, x, y, z)
                m_restBones[b].rot   = glm::normalize(glm::quat(
                    jb["rot"][3].get<f32>(), jb["rot"][0].get<f32>(), jb["rot"][1].get<f32>(), jb["rot"][2].get<f32>()));
                m_restBones[b].scale = {jb["scale"][0].get<f32>(), jb["scale"][1].get<f32>(), jb["scale"][2].get<f32>()};
            }
        }

        // 3. Clips: Idle, Suck, Blow, Reload, Sprint
        const std::array<const char*, 5> clipNames = {"Idle", "Suck", "Blow", "Reload", "Sprint"};
        const auto& jClips = j["clips"];
        for (u32 ci = 0; ci < 5; ++ci) {
            const char* cname = clipNames[ci];
            if (!jClips.contains(cname)) return false;
            const auto& jc = jClips[cname];
            AnimClip& clip = m_clips[ci];
            clip.duration   = jc.value("duration", 1.0f);
            clip.sampleRate = jc.value("sample_rate", 30.0f);
            clip.loop       = (ci == 0 || ci == 1 || ci == 4) ? true : jc.value("loop", false);
            clip.frames.clear();
            for (const auto& jf : jc["frames"]) {
                std::array<BonePose, NUM_BONES> frame{};
                for (u32 b = 0; b < NUM_BONES; ++b) {
                    const auto& jb = jf[b];
                    frame[b].pos   = {jb["p"][0].get<f32>(), jb["p"][1].get<f32>(), jb["p"][2].get<f32>()};
                    frame[b].rot   = glm::normalize(glm::quat(
                        jb["q"][3].get<f32>(), jb["q"][0].get<f32>(), jb["q"][1].get<f32>(), jb["q"][2].get<f32>()));
                    frame[b].scale = {jb["s"][0].get<f32>(), jb["s"][1].get<f32>(), jb["s"][2].get<f32>()};
                }
                clip.frames.push_back(frame);
            }
            if (clip.frames.empty()) return false;
        }

        // Reference `bone_vac` matrix at Idle frame 0 (matches RenderDoc chunk=11541 exact pose)
        const BonePose& idle0Vac = m_clips[0].frames[0][4];
        m_idle0VacInv = glm::inverse(unityTrs(idle0Vac.pos, idle0Vac.rot, idle0Vac.scale));
        m_hasAnims = true;
        log::info("VacpackViewmodel: loaded 5 Steam Vac Animator clips (Idle={}, Suck={}, Blow={}, Reload={}, Sprint={} frames)",
                  m_clips[0].frames.size(), m_clips[1].frames.size(), m_clips[2].frames.size(),
                  m_clips[3].frames.size(), m_clips[4].frames.size());
        return true;
    } catch (...) {
        log::warn("VacpackViewmodel: failed to parse vac_anims.json — running rigid viewmodel");
        return false;
    }
}

bool VacpackViewmodel::init(
    VulkanContext&               vk,
    BindlessHeap&                bindless,
    const std::filesystem::path& uiVacAudioRoot,
    const std::filesystem::path& shadersDir,
    VkFormat                     hdrFormat,
    VkFormat                     depthFormat,
    VkSampleCountFlagBits        msaaSamples
) {
    const auto bodyPath  = uiVacAudioRoot / "vac_body.smesh";
    const auto glassPath = uiVacAudioRoot / "vac_glass.smesh";
    const auto conePath  = uiVacAudioRoot / "vac_cone.smesh";
    const auto metaPath  = uiVacAudioRoot / "vac_meta.json";
    const auto animsPath = uiVacAudioRoot / "vac_anims.json";
    const auto texDir    = uiVacAudioRoot / "textures";

    if (!std::filesystem::exists(bodyPath) || !std::filesystem::exists(glassPath)) {
        log::warn("VacpackViewmodel: cooked meshes not found in {} — skipping viewmodel", uiVacAudioRoot.string());
        return true;
    }

    if (!loadCookedMesh(vk, bodyPath, m_bodyMesh) ||
        !loadCookedMesh(vk, glassPath, m_glassMesh) ||
        !createDialQuadMesh(vk, m_dialQuadMesh)) {
        log::error("VacpackViewmodel: failed to load Vacpack GPU meshes");
        return false;
    }
    if (std::filesystem::exists(conePath)) {
        if (!loadCookedMesh(vk, conePath, m_coneMesh)) {
            log::warn("VacpackViewmodel: failed to load vac_cone.smesh");
        }
    }

    // Load 5-bone Steam Vac Animator clips (`Vac Animator Controller v2`)
    (void)loadAnimations(animsPath);

    // Initialize exact `vp_FPWeapon` springs from level3 serialized Vacuum component:
    //   PositionSpringStiffness = 0.01, PositionSpringDamping = 0.25 -> damping = 0.75
    //   RotationSpringStiffness = 0.01, RotationSpringDamping = 0.25 -> damping = 0.75
    m_posSpring = {};
    m_posSpring.stiffness = 0.01f;
    m_posSpring.damping   = 0.75f;
    m_rotSpring = {};
    m_rotSpring.stiffness = 0.01f;
    m_rotSpring.damping   = 0.75f;

    // Load exact Steam Vac Material Recolor x8 palette from vac_meta.json
    m_recolorDark = {{
        {0.83922f, 0.57647f, 0.19608f, 0.0f},
        {0.16480f, 0.14208f, 0.26471f, 0.0f},
        {0.41176f, 0.24967f, 0.14836f, 0.0f},
        {0.56471f, 0.54118f, 0.50196f, 0.0f},
        {0.76863f, 0.13333f, 0.25098f, 0.0f},
        {0.40392f, 0.42745f, 0.41569f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    }};
    m_recolorLit = {{
        {0.67059f, 0.58824f, 0.22745f, 0.134f},
        {0.31195f, 0.26968f, 0.31618f, 0.616f},
        {0.27451f, 0.23137f, 0.21569f, 0.103f},
        {0.63922f, 0.60392f, 0.49020f, 0.266f},
        {0.96863f, 0.21569f, 0.50980f, 0.000f},
        {0.52941f, 0.52941f, 0.54510f, 1.000f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    }};
    if (std::ifstream f(metaPath); f.is_open()) {
        try {
            const auto j = nlohmann::json::parse(f);
            if (j.contains("material")) {
                const auto& m = j["material"];
                if (m.contains("recolor_dark") && m["recolor_dark"].size() == 8) {
                    for (u32 i = 0; i < 8; ++i) {
                        const auto& c = m["recolor_dark"][i];
                        m_recolorDark[i] = {c[0].get<f32>(), c[1].get<f32>(), c[2].get<f32>(), c[3].get<f32>()};
                    }
                }
                if (m.contains("recolor_lit") && m["recolor_lit"].size() == 8) {
                    for (u32 i = 0; i < 8; ++i) {
                        const auto& c = m["recolor_lit"][i];
                        m_recolorLit[i] = {c[0].get<f32>(), c[1].get<f32>(), c[2].get<f32>(), c[3].get<f32>()};
                    }
                }
            }
        } catch (...) {
            log::warn("VacpackViewmodel: could not parse vac_meta.json, using embedded Steam defaults");
        }
    }

    // Batch-upload all extracted Steam Vacpack textures into BindlessHeap
    bindless.beginBatch();
    auto loadTex = [&](const char* name, bool mipmaps = true) -> u32 {
        const auto p = texDir / name;
        if (!std::filesystem::exists(p)) return bindless.whiteTextureIndex();
        return bindless.loadTexture(vk, p, mipmaps);
    };
    m_maskTexIdx       = loadTex("mask_vac4.png", true);
    m_normalTexIdx     = loadTex("nrm_vac.png", true);
    m_aoTexIdx         = loadTex("ao_vac.png", true);
    m_overrideTexIdx   = loadTex("dtl_metal.png", true);
    m_glowRampTexIdx   = loadTex("rmp_blue.png", false);
    m_glassDetailIdx   = loadTex("dtl_glass.png", true);
    m_glassNormalIdx   = loadTex("nrm_glass.png", true);
    m_glassMatcapIdx   = loadTex("matcap_glass.png", true);
    m_dialFaceTexIdx   = loadTex("dial_face.png", true);
    m_dialArrowTexIdx  = loadTex("dial_arrow.png", true);
    m_dialScanlinesIdx = loadTex("scanlines.png", true);
    m_dialWideLinesIdx = loadTex("scanlines_wide.png", true);
    m_coneTurbTexIdx   = loadTex("vac_turbulance.png", true);
    m_coneRampTexIdx   = loadTex("vac_rampwave.png", false);
    if (!bindless.flushBatch(vk)) {
        log::error("VacpackViewmodel: failed to flush Vacpack textures");
        return false;
    }

    // Descriptor set layout (set = 1: single UBO binding 0)
    VkDescriptorSetLayoutBinding uboBinding{};
    uboBinding.binding         = 0;
    uboBinding.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    uboBinding.descriptorCount = 1;
    uboBinding.stageFlags      = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 1;
    dslCi.pBindings    = &uboBinding;
    if (vkCreateDescriptorSetLayout(vk.device(), &dslCi, nullptr, &m_uboSetLayout) != VK_SUCCESS) {
        return false;
    }

    constexpr u32 SETS_PER_FRAME = 3; // body/glass, dial, world cone
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VulkanContext::MAX_FRAMES_IN_FLIGHT * SETS_PER_FRAME};
    VkDescriptorPoolCreateInfo poolCi{};
    poolCi.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolCi.maxSets       = VulkanContext::MAX_FRAMES_IN_FLIGHT * SETS_PER_FRAME;
    poolCi.poolSizeCount = 1;
    poolCi.pPoolSizes    = &poolSize;
    if (vkCreateDescriptorPool(vk.device(), &poolCi, nullptr, &m_uboPool) != VK_SUCCESS) {
        return false;
    }

    for (u32 i = 0; i < VulkanContext::MAX_FRAMES_IN_FLIGHT; ++i) {
        auto& f = m_frames[i];
        if (!createGpuBuffer(vk, sizeof(VacUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, f.bodyUbo) ||
            !createGpuBuffer(vk, sizeof(VacUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, f.dialUbo) ||
            !createGpuBuffer(vk, sizeof(VacUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, f.coneUbo)) {
            return false;
        }
        std::array<VkDescriptorSetLayout, 3> layouts = {m_uboSetLayout, m_uboSetLayout, m_uboSetLayout};
        std::array<VkDescriptorSet, 3> sets{};
        VkDescriptorSetAllocateInfo allocCi{};
        allocCi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocCi.descriptorPool     = m_uboPool;
        allocCi.descriptorSetCount = 3;
        allocCi.pSetLayouts        = layouts.data();
        if (vkAllocateDescriptorSets(vk.device(), &allocCi, sets.data()) != VK_SUCCESS) {
            return false;
        }
        f.bodySet = sets[0];
        f.dialSet = sets[1];
        f.coneSet = sets[2];

        auto writeUbo = [&](VkDescriptorSet dst, VkBuffer buf) {
            VkDescriptorBufferInfo bi{buf, 0, sizeof(VacUniformsGpu)};
            VkWriteDescriptorSet w{};
            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet          = dst;
            w.dstBinding      = 0;
            w.descriptorCount = 1;
            w.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo     = &bi;
            vkUpdateDescriptorSets(vk.device(), 1, &w, 0, nullptr);
        };
        writeUbo(f.bodySet, f.bodyUbo.buffer);
        writeUbo(f.dialSet, f.dialUbo.buffer);
        writeUbo(f.coneSet, f.coneUbo.buffer);
    }

    const std::array<VkDescriptorSetLayout, 2> setLayouts = {bindless.layout(), m_uboSetLayout};
    VkPushConstantRange pcRange{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(VacPushConstants)};
    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount         = static_cast<u32>(setLayouts.size());
    plCi.pSetLayouts            = setLayouts.data();
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges    = &pcRange;
    if (vkCreatePipelineLayout(vk.device(), &plCi, nullptr, &m_pipeLayout) != VK_SUCCESS) {
        return false;
    }

    // 1. Opaque Vacpack body pipeline (binds pos(0), nrm(1), tan(2), uv0(3), color(5)=boneIndex via SlimeFace layout)
    GraphicsPipelineDesc desc{};
    desc.vertSpvPath = shadersDir / "vacpack.vert.hlsl.spv";
    desc.fragSpvPath = shadersDir / "vacpack.frag.hlsl.spv";
    desc.layout      = m_pipeLayout;
    desc.colorFormat = hdrFormat;
    desc.depthFormat = depthFormat;
    desc.blendMode   = BlendMode::Opaque;
    desc.vertexInput = VertexInputKind::SlimeFace;
    desc.depthTest   = true;
    desc.depthWrite  = true;
    desc.cullMode    = VK_CULL_MODE_BACK_BIT;
    desc.samples     = msaaSamples;
    if (!createGraphicsPipeline(vk.device(), desc, m_bodyPipeline)) {
        return false;
    }

    // 2. Additive CRT Dial Quad pipeline (`SR/Actor, Vac (Display)`: Blend One One, depthWrite=false)
    desc.blendMode  = BlendMode::Additive;
    desc.depthWrite = false;
    desc.cullMode   = VK_CULL_MODE_NONE;
    if (!createGraphicsPipeline(vk.device(), desc, m_dialPipeline)) {
        return false;
    }

    // 3a. Inner Glass Cylinder wall (`SR/Actor, Vac (Glass, Inside)`: AlphaBlend, Cull Front)
    desc.blendMode  = BlendMode::AlphaBlend;
    desc.depthWrite = false;
    desc.cullMode   = VK_CULL_MODE_FRONT_BIT;
    if (!createGraphicsPipeline(vk.device(), desc, m_glassInsidePipeline)) {
        return false;
    }

    // 3b. Outer Glass Cylinder specular/matcap (`SR/Actor, Vac (Glass)`: Blend One One, Cull Back)
    desc.blendMode  = BlendMode::Additive;
    desc.depthWrite = false;
    desc.cullMode   = VK_CULL_MODE_BACK_BIT;
    if (!createGraphicsPipeline(vk.device(), desc, m_glassPipeline)) {
        return false;
    }

    // 4. World-space Vacpack suction cone VFX (`SR/FX/Vac Cone`: AlphaBlend + alpha clip, double-sided)
    desc.vertSpvPath = shadersDir / "vac_vfx.vert.hlsl.spv";
    desc.fragSpvPath = shadersDir / "vac_vfx.frag.hlsl.spv";
    desc.vertexInput = VertexInputKind::SlimeBody; // pos(0), normal(1), uv0(3), uv1(4)
    desc.blendMode   = BlendMode::AlphaBlend;
    desc.depthTest   = true;
    desc.depthWrite  = false;
    desc.cullMode    = VK_CULL_MODE_NONE;
    if (!createGraphicsPipeline(vk.device(), desc, m_conePipeline)) {
        return false;
    }

    m_ready = true;
    log::info("VacpackViewmodel: ready (body={} tris, glass={} tris, cone={} tris, skinned={})",
              m_bodyMesh.indexCount / 3u, m_glassMesh.indexCount / 3u, m_coneMesh.indexCount / 3u, m_hasAnims);
    return true;
}

void VacpackViewmodel::shutdown(VulkanContext& vk) {
    VkDevice dev   = vk.device();
    auto     alloc = vk.allocator();

    if (m_conePipeline != VK_NULL_HANDLE)        vkDestroyPipeline(dev, m_conePipeline, nullptr);
    if (m_glassPipeline != VK_NULL_HANDLE)       vkDestroyPipeline(dev, m_glassPipeline, nullptr);
    if (m_glassInsidePipeline != VK_NULL_HANDLE) vkDestroyPipeline(dev, m_glassInsidePipeline, nullptr);
    if (m_dialPipeline != VK_NULL_HANDLE)        vkDestroyPipeline(dev, m_dialPipeline, nullptr);
    if (m_bodyPipeline != VK_NULL_HANDLE)        vkDestroyPipeline(dev, m_bodyPipeline, nullptr);
    if (m_pipeLayout != VK_NULL_HANDLE)          vkDestroyPipelineLayout(dev, m_pipeLayout, nullptr);
    if (m_uboPool != VK_NULL_HANDLE)             vkDestroyDescriptorPool(dev, m_uboPool, nullptr);
    if (m_uboSetLayout != VK_NULL_HANDLE)        vkDestroyDescriptorSetLayout(dev, m_uboSetLayout, nullptr);

    m_conePipeline        = VK_NULL_HANDLE;
    m_glassPipeline       = VK_NULL_HANDLE;
    m_glassInsidePipeline = VK_NULL_HANDLE;
    m_dialPipeline        = VK_NULL_HANDLE;
    m_bodyPipeline        = VK_NULL_HANDLE;
    m_pipeLayout          = VK_NULL_HANDLE;
    m_uboPool             = VK_NULL_HANDLE;
    m_uboSetLayout        = VK_NULL_HANDLE;

    for (auto& f : m_frames) {
        destroyGpuBuffer(alloc, f.coneUbo);
        destroyGpuBuffer(alloc, f.dialUbo);
        destroyGpuBuffer(alloc, f.bodyUbo);
    }
    destroyGpuMesh(alloc, m_dialQuadMesh);
    destroyGpuMesh(alloc, m_coneMesh);
    destroyGpuMesh(alloc, m_glassMesh);
    destroyGpuMesh(alloc, m_bodyMesh);
    m_ready = false;
}

void VacpackViewmodel::transitionTo(AnimState nextState, f32 durationSec, bool forceRestart) noexcept {
    if (nextState == m_currState && !forceRestart) return;
    m_prevState     = m_currState;
    m_prevStateTime = m_currStateTime;
    m_currState     = nextState;
    m_currStateTime = 0.0f;
    m_blendTimer    = 0.0f;
    m_blendDuration = std::max(durationSec, 0.005f);
    m_isBlending    = true;
}

void VacpackViewmodel::onSwitchSlot() noexcept {
    // Exact `Vac Animator Controller v2`: AnyState -> Switch Slot (Reload), dur=0.001, canTransitionToSelf=True
    transitionTo(AnimState::Reload, 0.012f, true);
}

void VacpackViewmodel::onShoot() noexcept {
    // Exact `Vac Animator Controller v2`: -> Blow (speed=4.0, dur=0.0067) + crisp punchy recoil impulse
    transitionTo(AnimState::Blow, 0.013f, true);
    m_posSpring.addSoftForce({0.0f, -0.003f, -0.022f}, 3);
    m_rotSpring.addSoftForce({-0.9f, 0.15f, 0.0f}, 3);
}

void VacpackViewmodel::onAirBurst() noexcept {
    // Exact `WeaponVacuum.cs`: AirBurst sets active=true, vacMode=false (Blow anim + crimson coil flash)
    m_burstFlashTimer = 0.25f;
    transitionTo(AnimState::Blow, 0.013f, true);
    m_posSpring.addSoftForce({0.0f, -0.006f, -0.045f}, 4);
    m_rotSpring.addSoftForce({-1.8f, 0.25f, 0.0f}, 4);
}

std::array<VacpackViewmodel::BonePose, VacpackViewmodel::NUM_BONES>
VacpackViewmodel::sampleClip(AnimState st, f32 clipTime) const noexcept {
    const AnimClip& clip = m_clips[static_cast<usize>(st)];
    if (clip.frames.empty()) return m_restBones;
    if (clip.frames.size() == 1 || clip.duration <= 1e-5f) return clip.frames[0];

    f32 t = clipTime;
    if (clip.loop) {
        t = std::fmod(t, clip.duration);
        if (t < 0.0f) t += clip.duration;
    } else {
        t = std::clamp(t, 0.0f, clip.duration);
    }

    const f32 norm = t / clip.duration;
    const f32 fIdx = norm * static_cast<f32>(clip.frames.size() - 1);
    const usize i0 = std::min(static_cast<usize>(std::floor(fIdx)), clip.frames.size() - 1);
    const usize i1 = std::min(i0 + 1, clip.frames.size() - 1);
    const f32 frac = std::clamp(fIdx - static_cast<f32>(i0), 0.0f, 1.0f);

    std::array<BonePose, NUM_BONES> out{};
    for (u32 b = 0; b < NUM_BONES; ++b) {
        const BonePose& a = clip.frames[i0][b];
        const BonePose& c = clip.frames[i1][b];
        out[b].pos   = glm::mix(a.pos, c.pos, frac);
        out[b].rot   = slerpShortest(a.rot, c.rot, frac);
        out[b].scale = glm::mix(a.scale, c.scale, frac);
    }
    return out;
}

void VacpackViewmodel::evaluateAnimator(const PlayerController& player, f32 dt) noexcept {
    if (!m_hasAnims) return;

    // Exact `Vac Animator Controller v2` state playback speeds
    constexpr std::array<f32, 5> STATE_SPEEDS = {1.5f, 2.0f, 4.0f, 2.0f, 0.25f};

    const VacMode mode = player.vacMode();
    const bool active  = (mode == VacMode::Vac) || (mode == VacMode::Shoot) || (m_burstFlashTimer > 0.0f);
    const bool vacMode = (mode == VacMode::Vac);
    const bool sprint  = player.isSprinting();

    // Advance state clocks
    const f32 currSpeed = STATE_SPEEDS[static_cast<usize>(m_currState)];
    m_currStateTime += dt * currSpeed;
    if (m_isBlending) {
        // Gentle inertial spin-down when blending out of Suck into Idle
        f32 prevSpeed = STATE_SPEEDS[static_cast<usize>(m_prevState)];
        const f32 w   = std::clamp(m_blendTimer / m_blendDuration, 0.0f, 1.0f);
        if (m_prevState == AnimState::Suck && m_currState == AnimState::Idle) {
            prevSpeed *= (1.0f - 0.65f * w);
        }
        m_prevStateTime += dt * prevSpeed;
        m_blendTimer    += dt;
        if (m_blendTimer >= m_blendDuration) {
            m_isBlending = false;
        }
    }

    const f32 currDur  = std::max(m_clips[static_cast<usize>(m_currState)].duration, 0.01f);
    const f32 normTime = m_currStateTime / currDur;

    // Exact `Vac Animator Controller v2` transitions
    switch (m_currState) {
        case AnimState::Idle:
            if (active && vacMode) {
                transitionTo(AnimState::Suck, 0.056f);
            } else if (active && !vacMode) {
                transitionTo(AnimState::Blow, 0.013f);
            } else if (sprint) {
                transitionTo(AnimState::Sprint, 0.076f);
            }
            break;
        case AnimState::Suck:
            if (!active) {
                // Exact Steam dur=1.0708 normalized (~0.52s smooth coil & barrel wind-down!)
                transitionTo(AnimState::Idle, 0.52f);
            } else if (!vacMode) {
                transitionTo(AnimState::Blow, 0.013f);
            }
            break;
        case AnimState::Blow:
            if (normTime >= 0.741f && active && vacMode) {
                transitionTo(AnimState::Suck, 0.25f);
            } else if (normTime >= 0.956f) {
                if (active && !vacMode) {
                    // Holding LMB continuously cycles Blow cleanly with shootCooldown (0.24s)
                    transitionTo(AnimState::Blow, 0.015f, true);
                } else {
                    transitionTo(AnimState::Idle, 0.044f);
                }
            }
            break;
        case AnimState::Reload:
            if (active && vacMode) {
                transitionTo(AnimState::Suck, 0.056f);
            } else if (active && !vacMode) {
                transitionTo(AnimState::Blow, 0.013f);
            } else if (normTime >= 0.6145f) {
                transitionTo(AnimState::Idle, 0.131f);
            }
            break;
        case AnimState::Sprint:
            if (active && vacMode) {
                transitionTo(AnimState::Suck, 0.097f);
            } else if (active && !vacMode) {
                transitionTo(AnimState::Blow, 0.048f);
            } else if (!sprint) {
                transitionTo(AnimState::Idle, 0.156f);
            }
            break;
    }

    // Sample & crossfade all 5 bones
    auto pose = sampleClip(m_currState, m_currStateTime);
    if (m_isBlending) {
        const auto prevPose = sampleClip(m_prevState, m_prevStateTime);
        const f32 w = std::clamp(m_blendTimer / m_blendDuration, 0.0f, 1.0f);
        // Smoothstep weight prevents abrupt velocity kinks during transitions
        const f32 sw = w * w * (3.0f - 2.0f * w);
        for (u32 b = 0; b < NUM_BONES; ++b) {
            pose[b].pos   = glm::mix(prevPose[b].pos, pose[b].pos, sw);
            pose[b].rot   = slerpShortest(prevPose[b].rot, pose[b].rot, sw);
            pose[b].scale = glm::mix(prevPose[b].scale, pose[b].scale, sw);
        }
    }

    // Compute exact per-bone GPU skinning deltas in Vulkan .smesh space:
    //   D_unity[i] = B4^-1 * L_child_unity[i] * B[i]   (for i = 0..3: barrel, handle, spiral, trigger)
    //   D_unity[4] = Identity                           (bone_vac is applied globally to body + glass + dial!)
    for (u32 b = 0; b < 4u; ++b) {
        const glm::mat4 localChild = unityTrs(pose[b].pos, pose[b].rot, pose[b].scale);
        const glm::mat4 deltaUnity = m_b4Inv * localChild * m_bindPoses[b];
        m_boneDeltas[b] = conjugateZ(deltaUnity);
    }
    m_boneDeltas[4] = glm::mat4(1.0f);

    // Compute global `bone_vac` animation delta relative to Idle frame 0 (RenderDoc chunk=11541)
    const glm::mat4 tVacUnity    = unityTrs(pose[4].pos, pose[4].rot, pose[4].scale);
    const glm::mat4 vacDeltaU    = m_b4Inv * m_idle0VacInv * tVacUnity * m_bindPoses[4];
    m_vacDeltaVk                 = conjugateZ(vacDeltaU);
}

void VacpackViewmodel::stepFpWeaponSprings(const PlayerController& player, f32 dt) noexcept {
    // Accumulate mouse look deltas across sub-60Hz or >60Hz frames
    m_accumMouseDelta += player.lastMouseDelta();

    if (player.justLanded()) {
        // Exact UFPS `PositionKneeling` landing dip on the Vacpack
        m_posSpring.addSoftForce({0.0f, -0.022f, -0.008f}, 4);
        m_rotSpring.addSoftForce({0.85f, 0.0f, 0.0f}, 4);
    }

    constexpr f32 FIXED_DT = 1.0f / 60.0f;
    m_springAccum = std::min(m_springAccum + dt, 0.1f);

    const glm::vec3 worldVel = player.velocity();
    const glm::vec3 fwd      = player.forwardDir();
    const glm::vec3 right    = player.rightDir();
    const bool      grounded = player.isGrounded();
    const bool      sprint   = player.isSprinting();

    while (m_springAccum >= FIXED_DT) {
        // 1. Mouse look sway (`vp_FPWeapon.UpdateInput` + `UpdateSwaying`, RotationMaxInputVelocity = 5.0)
        const f32 lookX = std::clamp(m_accumMouseDelta.x * 0.14f, -5.0f, 5.0f);
        const f32 lookY = std::clamp(-m_accumMouseDelta.y * 0.14f, -5.0f, 5.0f);
        m_accumMouseDelta = glm::vec2(0.0f);
        m_rotSpring.addForce({lookY * 0.025f, lookX * -0.025f, 0.0f});

        // 2. Velocity strafe sway, walk slide & fall sway (exact level3 `vp_FPWeapon` serialized fields)
        glm::vec3 swayVel = worldVel * 0.5f; // PositionInputVelocityScale = 0.5
        swayVel = glm::clamp(swayVel, glm::vec3(-10.0f), glm::vec3(10.0f)); // PositionMaxInputVelocity = 10
        const glm::vec3 localV60{
            glm::dot(swayVel, right) / 60.0f,
            swayVel.y / 60.0f,
            glm::dot(swayVel, fwd) / 60.0f,
        };
        // Fall sway (`RotationFallSway = (2, 0, 0)`, `RotationSlopeSway = 0.75`)
        f32 fallSwayX = 2.0f * (swayVel.y * 0.005f);
        if (grounded) fallSwayX *= 0.75f;
        m_rotSpring.addForce({fallSwayX, 0.0f, 0.0f});
        m_posSpring.addForce({0.0f, 0.0f, -std::abs(swayVel.y * 2.5e-5f)});

        // Walk slide (`PositionWalkSlide = (1, 1, 1)`) & Strafe sway (`RotationStrafeSway = (1, 1, -1)`)
        m_posSpring.addForce({
            localV60.x * 0.0016f,
            -std::abs(localV60.x) * 0.0016f,
            -localV60.z * 0.0016f,
        });
        m_rotSpring.addForce({
            -std::abs(localV60.x) * 0.16f,
            -localV60.x * 0.16f,
            -localV60.x * 0.16f,
        });

        // 3. Velocity-driven figure-8 Bob (`BobRate = (1.4, 0.7, 0.7, 0.7)`, `BobInputVelocityScale = 3.5`)
        //    Sprinting activates `WeaponPistolRunBobOnly` (`BobAmplitude = (1.5, 1.2, 0.6, 0.015)`)
        const f32 velSq = glm::dot(worldVel, worldVel);
        f32 bobSpeed = grounded ? std::min(velSq * 3.5f, 250.0f) : 0.0f;
        if (bobSpeed < 1e-4f) {
            bobSpeed = std::min(m_lastBobSpeed * 0.93f, 250.0f);
        }
        const glm::vec4 bobAmp = sprint
            ? glm::vec4(1.5f, 1.2f, 0.6f, 0.015f)
            : glm::vec4(0.5f, 0.4f, 0.2f, 0.005f);
        const glm::vec4 bobVal{
            std::cos(m_time * 14.0f) * bobSpeed * (bobAmp.x * -0.0001f),
            std::cos(m_time *  7.0f) * bobSpeed * (bobAmp.y *  0.0001f),
            std::cos(m_time *  7.0f) * bobSpeed * (bobAmp.z *  0.0001f),
            std::cos(m_time *  7.0f) * bobSpeed * (bobAmp.w *  0.0001f),
        };
        m_rotSpring.addForce({bobVal.x, bobVal.y, bobVal.z});
        m_posSpring.addForce({0.0f, 0.0f, bobVal.w});
        m_lastBobSpeed = bobSpeed;

        // 4. Footstep soft impulse (`StepPositionForce=(0,0.015,0)`, `StepRotationForce=(1.5,0,0)`, `StepSoftness=5`, `StepForceScale=0.05`)
        if (grounded && velSq >= 2.0f) {
            const bool elevating = (m_lastUpBob < bobVal.x);
            m_lastUpBob = bobVal.x;
            if (elevating && !m_bobWasElevating) {
                m_posSpring.addSoftForce({0.0f, 0.015f * 0.05f, 0.0f}, 5);
                m_rotSpring.addSoftForce({1.5f * 0.05f, 0.0f, 0.0f}, 5);
            }
            m_bobWasElevating = elevating;
        }

        // 5. Subtle organic hand shake (`ShakeSpeed = 0.1`, `ShakeAmplitude = (0.1, 0, 0.3)`)
        const glm::vec3 shake = smoothRandomCentered(m_time * 0.55f) * glm::vec3(0.012f, 0.0f, 0.028f);
        m_rotSpring.addForce(shake);

        // 6. Integrate 2nd-order springs
        m_posSpring.fixedUpdate();
        m_rotSpring.fixedUpdate();

        m_springAccum -= FIXED_DT;
    }
}

void VacpackViewmodel::update(const PlayerController& player, f32 dt) {
    m_time += dt;
    m_burstFlashTimer = std::max(0.0f, m_burstFlashTimer - dt);

    const VacMode mode = player.vacMode();
    const bool    active  = (mode == VacMode::Vac) || (mode == VacMode::Shoot) || (m_burstFlashTimer > 0.0f);
    const bool    inVac   = (mode == VacMode::Vac);

    const f32 targetVac = inVac ? 1.0f : 0.0f;
    m_vacBlend += (targetVac - m_vacBlend) * std::min(1.0f, dt * 14.0f);

    const f32 targetKick = (mode == VacMode::Shoot) ? 1.0f : 0.0f;
    m_shootKick += (targetKick - m_shootKick) * std::min(1.0f, dt * 18.0f);

    // Exact 1:1 Steam `VacColorAnimator.cs`:
    //   colorTarget = (!isActive) ? 0.5f : (inVacMode ? 0.0f : 1.0f)
    //   TRANS_PER_SEC = 2.0f (linear 0.25s from Idle 0.5 -> Suck 0.0 or Blow 1.0)
    const f32 targetSpiral = !active ? 0.50f : (inVac ? 0.0f : 1.0f);
    if (m_spiralColor > targetSpiral) {
        m_spiralColor = std::max(targetSpiral, m_spiralColor - dt * 2.0f);
    } else if (m_spiralColor < targetSpiral) {
        m_spiralColor = std::min(targetSpiral, m_spiralColor + dt * 2.0f);
    }

    // Exact 1:1 `VacColorAnimator.cs` + `SlimeAppearance.ColorPalette.Ammo`:
    //   Empty slot -> Color.black (0, 0, 0)
    //   PinkNormal -> (0.7961, 0.1373, 0.5176)
    //   TabbyNormal-> (0.3529, 0.3490, 0.3216)
    const auto& slots = player.ammoSlots();
    const AmmoSlot& sel = slots[player.selectedSlot() % 4u];
    m_ammoFullness = std::clamp(
        static_cast<f32>(sel.count) / static_cast<f32>(PlayerConstants::VAC_SLOT_CAPACITY),
        0.0f, 1.0f);
    if (sel.count > 0u) {
        m_ammoColor = (sel.typeId == 0u)
            ? glm::vec3{0.7961f, 0.1373f, 0.5176f}   // Exact Steam PinkNormal.ColorPalette.Ammo
            : glm::vec3{0.3529f, 0.3490f, 0.3216f};  // Exact Steam TabbyNormal.ColorPalette.Ammo
    } else {
        m_ammoColor = {0.0f, 0.0f, 0.0f};            // Exact Steam Color.black when empty
    }

    // Step 5-bone Steam Animator (`Vac Animator Controller v2`) + 60 Hz `vp_FPWeapon` springs
    evaluateAnimator(player, dt);
    stepFpWeaponSprings(player, dt);
}

glm::mat4 VacpackViewmodel::computeMotionMatrix() const noexcept {
    constexpr f32 FIXED_DT = 1.0f / 60.0f;
    const f32 alpha = std::clamp(m_springAccum / FIXED_DT, 0.0f, 1.0f);

    const glm::vec3 posU = glm::clamp(
        glm::mix(m_posSpring.prevState, m_posSpring.state, alpha),
        glm::vec3(-0.35f), glm::vec3(0.35f));
    const glm::vec3 rotU = glm::clamp(
        glm::mix(m_rotSpring.prevState, m_rotSpring.state, alpha),
        glm::vec3(-12.0f), glm::vec3(12.0f));

    // Convert Unity view-space spring offsets (+X right, +Y up, +Z fwd) -> Vulkan view space (+X right, +Y up, -Z fwd)
    // Scale spring translation by 1.8x to match Steam's WeaponCamera vac depth (z = -1.67..-5.72)
    const glm::vec3 posVk(posU.x * 1.8f, posU.y * 1.8f, -posU.z * 1.8f);
    const glm::vec3 pivotVk(1.25f, -1.10f, -1.50f);

    glm::mat4 fpMotion = glm::translate(glm::mat4(1.0f), posVk + pivotVk);
    fpMotion = glm::rotate(fpMotion, glm::radians(-rotU.y), glm::vec3(0.0f, 1.0f, 0.0f));
    fpMotion = glm::rotate(fpMotion, glm::radians(-rotU.x), glm::vec3(1.0f, 0.0f, 0.0f));
    fpMotion = glm::rotate(fpMotion, glm::radians(-rotU.z), glm::vec3(0.0f, 0.0f, 1.0f));
    fpMotion = glm::translate(fpMotion, -pivotVk);

    // Combine `vp_FPWeapon` spring motion with `bone_vac` AnimationClip delta so body, glass & dial stay 100% locked
    const glm::mat4 baseMv     = makeBaseVacMv();
    const glm::mat4 animMotion = baseMv * m_vacDeltaVk * glm::inverse(baseMv);
    return fpMotion * animMotion;
}

void VacpackViewmodel::renderWorldVfx(
    VkCommandBuffer         cmd,
    u32                     frameIndex,
    VkDescriptorSet         bindlessSet,
    const glm::mat4&        worldViewProj,
    const PlayerController& player
) {
    // Exact WeaponVacuum.cs: `vacFX.SetActive(held == null)`
    if (!m_ready || !m_coneMesh.valid() || m_vacBlend < 0.02f || player.isHoldingSlime()) return;

    const glm::vec3 nozzle = player.vacNozzlePosition();
    const glm::vec3 fwd    = glm::normalize(player.forwardDir());
    const glm::vec3 upRef  = (std::abs(fwd.y) < 0.98f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 right  = glm::normalize(glm::cross(fwd, upRef));
    const glm::vec3 up     = glm::normalize(glm::cross(right, fwd));

    // vac_cone.smesh extends from local Y=0 (tip at nozzle) to Y=10.0 (wide mouth)
    glm::mat4 coneModel(1.0f);
    coneModel[0] = glm::vec4(right * 0.70f, 0.0f);
    coneModel[1] = glm::vec4(fwd   * 0.85f, 0.0f);
    coneModel[2] = glm::vec4(up    * 0.70f, 0.0f);
    coneModel[3] = glm::vec4(nozzle + fwd * 0.15f, 1.0f);

    VacUniformsGpu ubo{};
    ubo.viewProj         = worldViewProj;
    ubo.model            = coneModel;
    ubo.normalMat        = coneModel;
    ubo.ammoColorGlow    = {m_ammoColor, 1.0f};
    ubo.animParams       = {m_time, m_spiralColor, m_vacBlend, m_shootKick};
    for (u32 b = 0; b < NUM_BONES; ++b) ubo.boneDeltas[b] = glm::mat4(1.0f);
    ubo.coneTurbTexIdx   = m_coneTurbTexIdx;
    ubo.coneRampTexIdx   = m_coneRampTexIdx;

    auto& f = m_frames[frameIndex];
    std::memcpy(f.coneUbo.mappedPtr, &ubo, sizeof(ubo));

    const std::array<VkDescriptorSet, 2> sets = {bindlessSet, f.coneSet};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_conePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeLayout, 0, 2, sets.data(), 0, nullptr);
    const VacPushConstants pc{3u, 0u, 0u, 0u};
    vkCmdPushConstants(cmd, m_pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);

    const VkDeviceSize zeroOff = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &m_coneMesh.vertexBuffer.buffer, &zeroOff);
    vkCmdBindIndexBuffer(cmd, m_coneMesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, m_coneMesh.indexCount, 1, 0, 0, 0);
}

void VacpackViewmodel::renderViewmodel(
    VkCommandBuffer  cmd,
    u32              frameIndex,
    VkDescriptorSet  bindlessSet,
    VkExtent2D       extent,
    const glm::vec3& sunDirWorld,
    f32              sunIntensity,
    const glm::vec3& sunColor,
    const glm::vec3& ambientSky
) {
    if (!m_ready || extent.width == 0 || extent.height == 0) return;

    const f32 aspect = static_cast<f32>(extent.width) / static_cast<f32>(extent.height);
    // Exact Steam `WeaponCamera` projection captured from RenderDoc (FOV_Y = 65.0 deg, zNear = 0.30, zFar = 100.0)
    // with [0..0.045] NDC depth compression so the viewmodel overlays Ranch geometry cleanly
    const glm::mat4 proj   = makeDepthCompressedPerspective(glm::radians(65.0f), aspect, 0.30f, 100.0f, 0.045f);
    const glm::mat4 motion = computeMotionMatrix();
    const glm::mat4 model  = motion * makeBaseVacMv();

    // Exact Steam RenderDoc (chunk=11496) WeaponCamera view-space sun direction & lighting CBs:
    //   _LightColor0             = (0.29296, 0.18888, 0.06089)  (warm amber sunlight on Vac body)
    //   UNITY_LIGHTMODEL_AMBIENT = (0.41961, 0.34902, 0.26078)  (warm sunlit Ranch ambient)
    //   V[:3,:3] * sunDir        = (0.0528,  0.7249,  0.6869)
    const f32 dayFactor      = std::clamp(sunIntensity, 0.18f, 1.25f);
    const f32 ambFactor      = std::clamp(0.35f + 0.65f * dayFactor, 0.30f, 1.15f);
    const glm::vec3 viewSunDir = glm::normalize(glm::vec3(0.0528f, 0.6449f + sunDirWorld.y * 0.12f, 0.6869f));
    const glm::vec3 bodyLight  = glm::vec3(0.29296f, 0.18888f, 0.06089f) * dayFactor;
    const glm::vec3 steamAmb   = glm::vec3(0.41961f, 0.34902f, 0.26078f) * ambFactor;
    (void)sunColor;
    (void)ambientSky;

    VacUniformsGpu bodyUbo{};
    bodyUbo.viewProj         = proj;
    bodyUbo.model            = model;
    bodyUbo.normalMat        = glm::inverseTranspose(model);
    bodyUbo.sunDirIntensity  = {viewSunDir, dayFactor};
    bodyUbo.sunColor         = {bodyLight, m_ammoFullness};
    bodyUbo.ambientSky       = {steamAmb, 0.0f};
    bodyUbo.ammoColorGlow    = {m_ammoColor, 1.0f};
    bodyUbo.animParams       = {m_time, m_spiralColor, m_vacBlend, m_shootKick};
    for (u32 i = 0; i < 8; ++i) {
        bodyUbo.recolorDark[i] = m_recolorDark[i];
        bodyUbo.recolorLit[i]  = m_recolorLit[i];
    }
    for (u32 b = 0; b < NUM_BONES; ++b) {
        bodyUbo.boneDeltas[b] = m_boneDeltas[b];
    }
    bodyUbo.maskTexIdx       = m_maskTexIdx;
    bodyUbo.normalTexIdx     = m_normalTexIdx;
    bodyUbo.aoTexIdx         = m_aoTexIdx;
    bodyUbo.overrideTexIdx   = m_overrideTexIdx;
    bodyUbo.glowRampTexIdx   = m_glowRampTexIdx;
    bodyUbo.glassDetailIdx   = m_glassDetailIdx;
    bodyUbo.glassNormalIdx   = m_glassNormalIdx;
    bodyUbo.glassMatcapIdx   = m_glassMatcapIdx;
    bodyUbo.dialFaceTexIdx   = m_dialFaceTexIdx;
    bodyUbo.dialArrowTexIdx  = m_dialArrowTexIdx;
    bodyUbo.dialScanlinesIdx = m_dialScanlinesIdx;
    bodyUbo.dialWideLinesIdx = m_dialWideLinesIdx;

    auto& f = m_frames[frameIndex];
    std::memcpy(f.bodyUbo.mappedPtr, &bodyUbo, sizeof(bodyUbo));

    // Exact Steam RenderDoc (chunk=11570) `Vac Display` ModelView matrix for unit Quad [-0.5..+0.5],
    // transformed by the exact same `motion` (`vp_FPWeapon` + `bone_vac` AnimationClip) as `model`
    glm::mat4 dialMv(1.0f);
    dialMv[0] = glm::vec4( 0.306548f, -0.046705f,  0.211269f, 0.0f);
    dialMv[1] = glm::vec4( 0.130902f,  0.331749f, -0.116597f, 0.0f);
    dialMv[2] = glm::vec4(-0.172281f,  0.168964f,  0.287330f, 0.0f);
    dialMv[3] = glm::vec4( 1.162099f, -0.947183f, -1.666059f, 1.0f);
    // Tiny +0.02 * normal bias toward camera (+Z) to guarantee zero depth-buffer z-fighting on the gauge dish
    dialMv[3] += dialMv[2] * 0.02f;

    VacUniformsGpu dialUbo = bodyUbo;
    dialUbo.model          = motion * dialMv;
    dialUbo.normalMat      = glm::inverseTranspose(dialUbo.model);
    std::memcpy(f.dialUbo.mappedPtr, &dialUbo, sizeof(dialUbo));

    const VkDeviceSize zeroOff = 0;

    // Exact Steam RenderDoc draw order:
    //   1. chunk=11496: Opaque Vacpack body (`SR/Actor/Recolor x8`, 5-bone GPU skinned!)
    //   2. chunk=11541: Outer Glass (`SR/Actor, Vac (Glass)`, Additive, Cull Back)
    //   3. chunk=11548: Inner Glass (`SR/Actor, Vac (Glass, Inside)`, AlphaBlend, Cull Front)
    //   4. chunk=11570: CRT Pressure Gauge Dial (`SR/Actor, Vac (Display)`, Additive)
    {
        const std::array<VkDescriptorSet, 2> sets = {bindlessSet, f.bodySet};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_bodyPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeLayout, 0, 2, sets.data(), 0, nullptr);
        const VacPushConstants pc{0u, 0u, 0u, 0u};
        vkCmdPushConstants(cmd, m_pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &m_bodyMesh.vertexBuffer.buffer, &zeroOff);
        vkCmdBindIndexBuffer(cmd, m_bodyMesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, m_bodyMesh.indexCount, 1, 0, 0, 0);
    }

    // Pass 2a: Additive Outer Glass Cylinder (`SR/Actor, Vac (Glass)`: Cull Back, Blend One One)
    {
        const std::array<VkDescriptorSet, 2> sets = {bindlessSet, f.bodySet};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_glassPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeLayout, 0, 2, sets.data(), 0, nullptr);
        const VacPushConstants pc{1u, 0u, 0u, 0u};
        vkCmdPushConstants(cmd, m_pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &m_glassMesh.vertexBuffer.buffer, &zeroOff);
        vkCmdBindIndexBuffer(cmd, m_glassMesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, m_glassMesh.indexCount, 1, 0, 0, 0);
    }

    // Pass 2b: Translucent Inner Glass Cylinder (`SR/Actor, Vac (Glass, Inside)`: Cull Front, AlphaBlend)
    {
        const std::array<VkDescriptorSet, 2> sets = {bindlessSet, f.bodySet};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_glassInsidePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeLayout, 0, 2, sets.data(), 0, nullptr);
        const VacPushConstants pc{4u, 0u, 0u, 0u};
        vkCmdPushConstants(cmd, m_pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &m_glassMesh.vertexBuffer.buffer, &zeroOff);
        vkCmdBindIndexBuffer(cmd, m_glassMesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, m_glassMesh.indexCount, 1, 0, 0, 0);
    }

    // Pass 3: Additive CRT Pressure Gauge Dial (`SR/Actor, Vac (Display)` 1:1 DXBC)
    {
        const std::array<VkDescriptorSet, 2> sets = {bindlessSet, f.dialSet};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_dialPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeLayout, 0, 2, sets.data(), 0, nullptr);
        const VacPushConstants pc{2u, 0u, 0u, 0u};
        vkCmdPushConstants(cmd, m_pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &m_dialQuadMesh.vertexBuffer.buffer, &zeroOff);
        vkCmdBindIndexBuffer(cmd, m_dialQuadMesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, m_dialQuadMesh.indexCount, 1, 0, 0, 0);
    }
}

} // namespace slime
