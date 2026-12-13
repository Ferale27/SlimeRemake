#pragma once

#include "assets/MaterialLoader.hpp"
#include "assets/MeshLoader.hpp"
#include "core/Arena.hpp"
#include "core/Types.hpp"
#include "gameplay/PlayerController.hpp"
#include "physics/PhysicsWorld.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/Buffer.hpp"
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
    void render(VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent);

    [[nodiscard]] u32 slimeCount() const noexcept { return m_slimes.count; }
    [[nodiscard]] f32 lastSolverMs() const noexcept { return m_lastSolverMs; }

private:
    struct alignas(16) SceneUniformsGpu {
        glm::mat4 viewProj{1.0f};
        glm::mat4 invViewProj{1.0f};
        glm::vec4 cameraPosTime{0.0f};
        glm::vec4 ambientSky{0.8392f, 0.6980f, 0.5216f, 1.0f};
        glm::vec4 ambientGround{0.8392f, 0.6975f, 0.5233f, 1.0f};
        glm::vec4 sunDirIntensity{0.42f, 0.78f, -0.46f, 1.05f};
        glm::vec4 sunColor{1.0f, 0.96f, 0.88f, 1.0f};
        glm::vec4 fogColor{0.4314f, 0.8784f, 0.6902f, 0.0f};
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
        GpuBuffer       dummyObjSsbo;
        GpuBuffer       slimeBodySsbo;
        GpuBuffer       slimeFaceSsbo;
        GpuBuffer       dummyEnvSsbo;
        GpuBuffer       slimeInstancesSsbo;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    void spawnSlimeBatch(u32 targetTotalCount);
    [[nodiscard]] bool createDescriptorsAndBuffers(VulkanContext& vk);
    [[nodiscard]] bool createPipelines(VulkanContext& vk, const std::filesystem::path& shadersDir);

    BindlessHeap     m_bindless;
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

    // CPU staging for compact Pink-then-Tabby instance upload
    std::vector<SlimeInstanceGpu> m_packedInstances;
    u32                           m_pinkCount  = 0;
    u32                           m_tabbyCount = 0;

    VkDescriptorSetLayout                                        m_sceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool                                             m_scenePool      = VK_NULL_HANDLE;
    std::array<PerFrameGpu, VulkanContext::MAX_FRAMES_IN_FLIGHT> m_frameGpu{};
    VkPipelineLayout                                             m_pipelineLayout = VK_NULL_HANDLE;

    VkPipeline m_skyPipeline            = VK_NULL_HANDLE;
    VkPipeline m_ranchWorldPipeline     = VK_NULL_HANDLE;
    VkPipeline m_slimeBodyInstPipeline  = VK_NULL_HANDLE;
    VkPipeline m_slimeMouthInstPipeline = VK_NULL_HANDLE;
    VkPipeline m_slimeEyesInstPipeline  = VK_NULL_HANDLE;

    f32  m_time            = 0.0f;
    f32  m_lastSolverMs    = 0.0f;
    f32  m_titleAccumSec   = 0.0f;
    u32  m_fpsFrames       = 0;
    bool m_mouseLookActive = true;
};

} // namespace slime
