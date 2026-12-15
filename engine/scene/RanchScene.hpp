#pragma once

#include "assets/MaterialLoader.hpp"
#include "assets/MeshLoader.hpp"
#include "core/Arena.hpp"
#include "core/Types.hpp"
#include "gameplay/PlayerController.hpp"
#include "physics/PhysicsWorld.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/Buffer.hpp"
#include "rhi/PostProcess.hpp"
#include "rhi/VulkanContext.hpp"
#include "sim/SlimeECS.hpp"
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
        const std::filesystem::path& shadersDir,
        u32                          initialSlimeCount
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

    struct DrawPushConstants {
        u32 objectIdx = 0; // baseInstance for instanced slime batches
        u32 matIdx    = 0;
        u32 flags     = 0;
        u32 pad       = 0;
    };
    static_assert(sizeof(DrawPushConstants) == 16);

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

    // Frustum-culled Pink(C0|Near|Far)-then-Tabby(C0|Near|Far) counts (direct SSBO write, zero staging copy!)
    u32                           m_pinkCount      = 0;
    u32                           m_pinkC0Count    = 0;
    u32                           m_pinkNearCount  = 0;
    u32                           m_tabbyCount     = 0;
    u32                           m_tabbyC0Count   = 0;
    u32                           m_tabbyNearCount = 0;

    // Cascaded Shadow Map resources (3 x 2048x2048 D32_SFLOAT)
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

    VkPipeline m_shadowRanchPipeline    = VK_NULL_HANDLE;
    VkPipeline m_shadowSlimePipeline    = VK_NULL_HANDLE;
    VkPipeline m_skyPipeline            = VK_NULL_HANDLE;
    VkPipeline m_ranchWorldPipeline     = VK_NULL_HANDLE;
    VkPipeline m_slimeBodyInstPipeline  = VK_NULL_HANDLE;
    VkPipeline m_slimeMouthInstPipeline = VK_NULL_HANDLE;
    VkPipeline m_slimeEyesInstPipeline  = VK_NULL_HANDLE;
    VkPipeline m_ambientParticlesPipe   = VK_NULL_HANDLE;

    f32  m_time            = 0.0f;
    f32  m_timeOfDayHours  = 11.5f; // Starts at iconic level3 midday (11:30), advances at 1 game hour / 60s
    f32  m_lastSolverMs    = 0.0f;
    f32  m_titleAccumSec   = 0.0f;
    u32  m_fpsFrames       = 0;
    bool m_mouseLookActive = true;
};

} // namespace slime
