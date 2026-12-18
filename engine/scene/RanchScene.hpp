#pragma once

#include "assets/MaterialLoader.hpp"
#include "assets/MeshLoader.hpp"
#include "audio/AudioEngine.hpp"
#include "core/Arena.hpp"
#include "core/Types.hpp"
#include "gameplay/PlayerController.hpp"
#include "gameplay/VacpackViewmodel.hpp"
#include "physics/PhysicsWorld.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/Buffer.hpp"
#include "rhi/PostProcess.hpp"
#include "rhi/VulkanContext.hpp"
#include "scene/SceneTypes.hpp"
#include "sim/SlimeECS.hpp"
#include "ui/HudOverlay.hpp"
#include "world/RanchWorld.hpp"

#include <array>
#include <filesystem>
#include <vector>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <vulkan/vulkan.h>

namespace slime {

struct FrameInput;
class Window;

class RanchScene {
public:
    RanchScene() = default;
    ~RanchScene() = default;

    RanchScene(const RanchScene&)            = delete;
    RanchScene& operator=(const RanchScene&) = delete;

    [[nodiscard]] bool init(
        VulkanContext&               vk,
        const std::filesystem::path& phase1Root,
        const std::filesystem::path& ranchRoot,
        const std::filesystem::path& uiVacAudioRoot,
        const std::filesystem::path& shadersDir,
        u32                          initialSlimeCount,
        bool                         startMouseLook = true,
        bool                         enableAudio    = true
    );
    void shutdown(VulkanContext& vk);

    void update(Window& window, const FrameInput& input, f32 dt);
    [[nodiscard]] bool ensurePostSize(VulkanContext& vk, VkExtent2D extent);
    void renderShadowPass(const VulkanContext& vk, VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent);
    void render(VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent);

    [[nodiscard]] u32 slimeCount() const noexcept { return m_slimes.count; }
    [[nodiscard]] u32 visibleSlimeCount() const noexcept { return m_pinkCount + m_tabbyCount; }
    [[nodiscard]] u32 visibleFaceCount() const noexcept { return m_pinkNearCount + m_tabbyNearCount; }
    [[nodiscard]] f32 lastSolverMs() const noexcept { return m_lastSolverMs; }

private:
    static constexpr u32      SHADOW_CASCADES = 3;
    static constexpr u32      SHADOW_MAP_SIZE = 2048;
    static constexpr VkFormat SHADOW_FORMAT   = VK_FORMAT_D16_UNORM;

    struct alignas(16) ShadowUniformsGpu {
        glm::mat4 lightViewProj[SHADOW_CASCADES]{glm::mat4(1.0f), glm::mat4(1.0f), glm::mat4(1.0f)};
        glm::vec4 cascadeSplits{18.0f, 55.0f, 150.0f, static_cast<f32>(SHADOW_MAP_SIZE)};
        glm::vec4 shadowParams{1.0f, 0.045f, 0.0005f, 130.0f}; // strength, normalBias, depthBias, fadeStart
    };

    struct PerFrameGpu {
        GpuBuffer       sceneUbo;
        GpuBuffer       shadowUbo;
        GpuBuffer       dummyObjSsbo;
        GpuBuffer       slimeBodySsbo;
        GpuBuffer       slimeFaceSsbo;
        GpuBuffer       dummyEnvSsbo;
        GpuBuffer       slimeInstancesSsbo;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    void spawnSlimeBatch(u32 targetTotalCount);
    [[nodiscard]] bool createShadowResources(VulkanContext& vk);
    void destroyShadowResources(VulkanContext& vk);
    [[nodiscard]] bool createDescriptorsAndBuffers(VulkanContext& vk);
    [[nodiscard]] bool createPipelines(VulkanContext& vk, const std::filesystem::path& shadersDir);

    BindlessHeap     m_bindless;
    PostProcess      m_postProcess;
    RanchWorld       m_ranchWorld;
    PhysicsWorld     m_physics;
    PlayerController m_player;
    VacpackViewmodel m_vacpack;
    HudOverlay       m_hud;
    AudioEngine      m_audio;
    HeightGrid       m_heightGrid;

    ArenaAllocator   m_permArena;
    ArenaAllocator   m_scratchArena;
    SlimeWorldSoA    m_slimes;
    SlimeSolver      m_solver;

    // Slime meshes
    GpuMesh m_slimeBodyMesh;
    GpuMesh m_tabbyEarsMesh;

    // Slime materials
    std::vector<SlimeBodyMaterialGpu> m_slimeBodyMats; // 0 = Pink, 1 = Tabby
    std::vector<SlimeFaceMaterialGpu> m_slimeFaceMats; // 0 = PinkEyes, 1 = PinkMouth, 2 = TabbyEyes, 3 = TabbyMouth
    RanchLightingData                 m_lighting;

    // Frustum-culled Pink(C0Only|Overlap|Mid|Far) + Tabby(C0Only|Overlap|Mid|Far) + BehindCamC0 counts (1 linear WC SSBO upload)
    u32                           m_pinkCount        = 0;
    u32                           m_pinkC0OnlyCount  = 0;
    u32                           m_pinkC0Count      = 0;
    u32                           m_pinkNearCount    = 0;
    u32                           m_tabbyCount       = 0;
    u32                           m_tabbyC0OnlyCount = 0;
    u32                           m_tabbyC0Count     = 0;
    u32                           m_tabbyNearCount   = 0;
    u32                           m_shadowOnlyC0Count = 0;

    // Cascaded Shadow Map resources (3 x 2048x2048 D16_UNORM)
    VkImage                              m_shadowImage     = VK_NULL_HANDLE;
    VmaAllocation                        m_shadowAlloc     = nullptr;
    VkImageView                          m_shadowArrayView = VK_NULL_HANDLE;
    std::array<VkImageView, SHADOW_CASCADES> m_shadowLayerViews{};
    VkSampler                            m_shadowSampler   = VK_NULL_HANDLE;
    glm::mat4                            m_cachedCsm2VP{1.0f};
    u32                                  m_csmFrameCounter = 0;

    VkDescriptorSetLayout                                        m_sceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool                                             m_scenePool      = VK_NULL_HANDLE;
    std::array<PerFrameGpu, VulkanContext::MAX_FRAMES_IN_FLIGHT> m_frameGpu{};
    VkPipelineLayout                                             m_pipelineLayout = VK_NULL_HANDLE;

    VkPipeline m_shadowRanchPipeline      = VK_NULL_HANDLE;
    VkPipeline m_shadowSlimePipeline      = VK_NULL_HANDLE;
    VkPipeline m_skyPipeline              = VK_NULL_HANDLE;
    VkPipeline m_ranchWorldOpaquePipeline = VK_NULL_HANDLE;
    VkPipeline m_ranchWorldCutoutPipeline = VK_NULL_HANDLE;
    VkPipeline m_ranchWorldGlassPipeline  = VK_NULL_HANDLE;
    VkPipeline m_slimeBodyInstPipeline    = VK_NULL_HANDLE;
    VkPipeline m_slimeMouthInstPipeline   = VK_NULL_HANDLE;
    VkPipeline m_slimeEyesInstPipeline    = VK_NULL_HANDLE;
    VkPipeline m_ambientParticlesPipe     = VK_NULL_HANDLE;

    f32  m_time            = 0.0f;
    f32  m_timeOfDayHours  = 11.5f; // Starts at iconic level3 midday (11:30), advances at 1 game hour / 60s
    u32  m_dayNumber       = 1u;
    u32  m_newbucks        = 250u;
    f32  m_health          = 100.0f;
    u32  m_cloudNoiseTexIdx = 0u;
    f32  m_lastSolverMs    = 0.0f;
    f32  m_titleAccumSec   = 0.0f;
    u32  m_fpsFrames       = 0;
    bool m_mouseLookActive = false;
};

} // namespace slime
