#pragma once

#include "assets/MeshLoader.hpp"
#include "core/Types.hpp"
#include "rhi/Buffer.hpp"
#include "rhi/VulkanContext.hpp"

#include <array>
#include <filesystem>
#include <vector>

#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <vulkan/vulkan.h>

namespace slime {

class BindlessHeap;
class PlayerController;

// Authentic 1:1 first-person Vacpack viewmodel + 5-bone Steam Animator (`Vac Animator Controller v2`:
// bone_barrel, bone_handle, bone_spiral, bone_trigger, bone_vac) + UFPS `vp_FPWeapon` 60 Hz springs +
// `VacColorAnimator` + CRT pressure gauge dial + world suction cone VFX.
class VacpackViewmodel {
public:
    VacpackViewmodel() = default;
    ~VacpackViewmodel() = default;

    VacpackViewmodel(const VacpackViewmodel&)            = delete;
    VacpackViewmodel& operator=(const VacpackViewmodel&) = delete;

    [[nodiscard]] bool init(
        VulkanContext&               vk,
        BindlessHeap&                bindless,
        const std::filesystem::path& uiVacAudioRoot,
        const std::filesystem::path& shadersDir,
        VkFormat                     hdrFormat,
        VkFormat                     depthFormat,
        VkSampleCountFlagBits        msaaSamples
    );
    void shutdown(VulkanContext& vk);

    void update(const PlayerController& player, f32 dt);

    // Animator & color triggers matching WeaponVacuum.cs
    void onSwitchSlot() noexcept;
    void onShoot() noexcept;
    void onAirBurst() noexcept;

    void renderWorldVfx(
        VkCommandBuffer         cmd,
        u32                     frameIndex,
        VkDescriptorSet         bindlessSet,
        const glm::mat4&        worldViewProj,
        const PlayerController& player
    );

    void renderViewmodel(
        VkCommandBuffer  cmd,
        u32              frameIndex,
        VkDescriptorSet  bindlessSet,
        VkExtent2D       extent,
        const glm::vec3& sunDirWorld,
        f32              sunIntensity,
        const glm::vec3& sunColor,
        const glm::vec3& ambientSky
    );

private:
    static constexpr u32 NUM_BONES = 5u;

    enum class AnimState : u8 {
        Idle   = 0,
        Suck   = 1,
        Blow   = 2,
        Reload = 3, // Switch Slot
        Sprint = 4,
    };

    struct BonePose {
        glm::vec3 pos{0.0f};
        glm::quat rot{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 scale{1.0f};
    };

    struct AnimClip {
        f32                                             duration   = 1.0f;
        f32                                             sampleRate = 30.0f;
        bool                                            loop       = false;
        std::vector<std::array<BonePose, NUM_BONES>>    frames;
    };

    // Exact UFPS `vp_Spring` 60 Hz 2nd-order spring
    struct VpSpring {
        glm::vec3                   state{0.0f};
        glm::vec3                   prevState{0.0f};
        glm::vec3                   velocity{0.0f};
        glm::vec3                   restState{0.0f};
        f32                         stiffness = 0.01f;
        f32                         damping   = 0.75f; // 1.0 - PositionSpringDamping (0.25)
        std::array<glm::vec3, 16>   softForce{};

        void addForce(const glm::vec3& f) noexcept;
        void addSoftForce(const glm::vec3& f, i32 frames) noexcept;
        void fixedUpdate() noexcept;
    };

    struct alignas(16) VacUniformsGpu {
        glm::mat4 viewProj{1.0f};
        glm::mat4 model{1.0f};
        glm::mat4 normalMat{1.0f};
        glm::vec4 sunDirIntensity{0.35f, 0.85f, 0.35f, 1.0f};
        glm::vec4 sunColor{1.0f, 0.96f, 0.88f, 0.0f};         // rgb = sunColor, w = ammoFullness [0..1]
        glm::vec4 ambientSky{0.84f, 0.70f, 0.52f, 0.0f};
        glm::vec4 ammoColorGlow{0.0f, 0.0f, 0.0f, 1.0f};      // rgb = selected slot ammo color, w = glowMultiplier
        glm::vec4 animParams{0.0f, 0.50f, 0.0f, 0.0f};        // x=time, y=spiralColor, z=vacAlpha, w=shootKick
        glm::vec4 recolorDark[8]{};
        glm::vec4 recolorLit[8]{};
        glm::mat4 boneDeltas[NUM_BONES]{};
        u32       maskTexIdx       = 0;
        u32       normalTexIdx     = 0;
        u32       aoTexIdx         = 0;
        u32       overrideTexIdx   = 0;
        u32       glowRampTexIdx   = 0;
        u32       glassDetailIdx   = 0;
        u32       glassNormalIdx   = 0;
        u32       glassMatcapIdx   = 0;
        u32       dialFaceTexIdx   = 0;
        u32       dialArrowTexIdx  = 0;
        u32       dialScanlinesIdx = 0;
        u32       dialWideLinesIdx = 0;
        u32       coneTurbTexIdx   = 0;
        u32       coneRampTexIdx   = 0;
        u32       padTex0          = 0;
        u32       padTex1          = 0;
    };

    struct alignas(16) VacPushConstants {
        u32 passKind = 0; // 0 = body, 1 = glass outer, 2 = dial, 3 = world vac cone, 4 = glass inside
        u32 pad0     = 0;
        u32 pad1     = 0;
        u32 pad2     = 0;
    };

    struct PerFrameUbo {
        GpuBuffer       bodyUbo;
        GpuBuffer       dialUbo;
        GpuBuffer       coneUbo;
        VkDescriptorSet bodySet = VK_NULL_HANDLE;
        VkDescriptorSet dialSet = VK_NULL_HANDLE;
        VkDescriptorSet coneSet = VK_NULL_HANDLE;
    };

    [[nodiscard]] bool loadAnimations(const std::filesystem::path& animsPath);
    void transitionTo(AnimState nextState, f32 durationSec, bool forceRestart = false) noexcept;
    [[nodiscard]] std::array<BonePose, NUM_BONES> sampleClip(AnimState st, f32 clipTime) const noexcept;
    void evaluateAnimator(const PlayerController& player, f32 dt) noexcept;
    void stepFpWeaponSprings(const PlayerController& player, f32 dt) noexcept;
    [[nodiscard]] glm::mat4 computeMotionMatrix() const noexcept;

    GpuMesh m_bodyMesh;
    GpuMesh m_glassMesh;
    GpuMesh m_coneMesh;
    GpuMesh m_dialQuadMesh;

    std::array<glm::vec4, 8> m_recolorDark{};
    std::array<glm::vec4, 8> m_recolorLit{};

    // Rig & Animation data from `vac_anims.json`
    std::array<glm::mat4, NUM_BONES> m_bindPoses{};
    std::array<BonePose, NUM_BONES>  m_restBones{};
    glm::mat4                        m_b4Inv{1.0f};
    glm::mat4                        m_idle0VacInv{1.0f};
    std::array<AnimClip, 5>          m_clips{};
    bool                             m_hasAnims = false;

    // Live Animator state (`Vac Animator Controller v2`)
    AnimState                        m_currState     = AnimState::Idle;
    AnimState                        m_prevState     = AnimState::Idle;
    f32                              m_currStateTime = 0.0f;
    f32                              m_prevStateTime = 0.0f;
    f32                              m_blendTimer    = 0.0f;
    f32                              m_blendDuration = 0.0f;
    bool                             m_isBlending    = false;
    std::array<glm::mat4, NUM_BONES> m_boneDeltas{};
    glm::mat4                        m_vacDeltaVk{1.0f};

    // Live UFPS `vp_FPWeapon` 60 Hz springs
    VpSpring  m_posSpring{};
    VpSpring  m_rotSpring{};
    f32       m_springAccum    = 0.0f;
    f32       m_lastBobSpeed   = 0.0f;
    f32       m_lastUpBob      = 0.0f;
    bool      m_bobWasElevating = false;
    glm::vec2 m_accumMouseDelta{0.0f};

    u32 m_maskTexIdx       = 0;
    u32 m_normalTexIdx     = 0;
    u32 m_aoTexIdx         = 0;
    u32 m_overrideTexIdx   = 0;
    u32 m_glowRampTexIdx   = 0;
    u32 m_glassDetailIdx   = 0;
    u32 m_glassNormalIdx   = 0;
    u32 m_glassMatcapIdx   = 0;
    u32 m_dialFaceTexIdx   = 0;
    u32 m_dialArrowTexIdx  = 0;
    u32 m_dialScanlinesIdx = 0;
    u32 m_dialWideLinesIdx = 0;
    u32 m_coneTurbTexIdx   = 0;
    u32 m_coneRampTexIdx   = 0;

    VkDescriptorSetLayout                                        m_uboSetLayout        = VK_NULL_HANDLE;
    VkDescriptorPool                                             m_uboPool             = VK_NULL_HANDLE;
    VkPipelineLayout                                             m_pipeLayout          = VK_NULL_HANDLE;
    VkPipeline                                                   m_bodyPipeline        = VK_NULL_HANDLE;
    VkPipeline                                                   m_glassInsidePipeline = VK_NULL_HANDLE;
    VkPipeline                                                   m_glassPipeline       = VK_NULL_HANDLE;
    VkPipeline                                                   m_dialPipeline        = VK_NULL_HANDLE;
    VkPipeline                                                   m_conePipeline        = VK_NULL_HANDLE;
    std::array<PerFrameUbo, VulkanContext::MAX_FRAMES_IN_FLIGHT> m_frames{};

    f32       m_time            = 0.0f;
    f32       m_vacBlend        = 0.0f;
    f32       m_shootKick       = 0.0f;
    f32       m_burstFlashTimer = 0.0f;
    f32       m_spiralColor     = 0.50f;
    f32       m_ammoFullness    = 0.0f;
    glm::vec3 m_ammoColor{0.0f, 0.0f, 0.0f};
    bool      m_ready           = false;
};

} // namespace slime
