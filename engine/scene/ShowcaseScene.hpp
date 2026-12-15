#pragma once

#include "assets/MaterialLoader.hpp"
#include "assets/MeshLoader.hpp"
#include "core/Types.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/Buffer.hpp"
#include "rhi/VulkanContext.hpp"

#include <array>
#include <filesystem>
#include <vector>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <vulkan/vulkan.h>

namespace slime {

struct FrameInput;

class ShowcaseScene {
public:
    ShowcaseScene() = default;
    ~ShowcaseScene() = default;

    ShowcaseScene(const ShowcaseScene&)            = delete;
    ShowcaseScene& operator=(const ShowcaseScene&) = delete;

    [[nodiscard]] bool init(
        VulkanContext&               vk,
        const std::filesystem::path& assetsRoot,
        const std::filesystem::path& shadersDir
    );
    void shutdown(VulkanContext& vk);

    void update(const FrameInput& input, f32 dt);
    void render(VkCommandBuffer cmd, u32 frameIndex, VkExtent2D extent);

private:
    struct alignas(16) SceneUniformsGpu {
        glm::mat4 viewProj{1.0f};
        glm::mat4 invViewProj{1.0f};
        glm::vec4 cameraPosTime{0.0f};
        glm::vec4 ambientSky{0.8392f, 0.6980f, 0.5216f, 1.0f};
        glm::vec4 ambientGround{0.8392f, 0.6975f, 0.5233f, 1.0f};
        glm::vec4 sunDirIntensity{0.45f, 0.78f, -0.42f, 1.0f};
        glm::vec4 sunColor{1.0f, 0.96f, 0.88f, 1.0f};
        glm::vec4 fogColor{0.4314f, 0.8784f, 0.6902f, 0.0f};
        glm::vec4 skyZenith{0.059f, 0.514f, 0.651f, 11.5f};
        glm::vec4 skyHorizon{0.431f, 0.882f, 0.694f, 0.0f};
        glm::vec4 fogParams{0.0042f, 38.0f, -2.0f, 0.045f};
        glm::vec4 pointLightPosRadius[4]{};
        glm::vec4 pointLightColor[4]{};
    };

    struct alignas(16) ObjectDataGpu {
        glm::mat4 model{1.0f};
        glm::mat4 normalMat{1.0f};
    };

    struct DrawPushConstants {
        u32 objectIdx = 0;
        u32 matIdx    = 0;
        u32 flags     = 0;
        u32 pad       = 0;
    };
    static_assert(sizeof(DrawPushConstants) == 16);

    struct PerFrameGpu {
        GpuBuffer       sceneUbo;
        GpuBuffer       objectsSsbo;
        GpuBuffer       slimeBodySsbo;
        GpuBuffer       slimeFaceSsbo;
        GpuBuffer       envMatSsbo;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    void resetCamera();
    [[nodiscard]] bool createDescriptorsAndBuffers(VulkanContext& vk);
    [[nodiscard]] bool createPipelines(VulkanContext& vk, const std::filesystem::path& shadersDir);

    BindlessHeap m_bindless;

    // Meshes
    GpuMesh m_slimeBodyMesh;
    GpuMesh m_tabbyEarsMesh;
    GpuMesh m_ranchGroundMesh;
    GpuMesh m_ranchRockMesh;

    // Material tables (CPU-side mirrors uploaded to per-frame SSBOs)
    std::vector<SlimeBodyMaterialGpu> m_slimeBodyMats; // 0 = Pink, 1 = Tabby
    std::vector<SlimeFaceMaterialGpu> m_slimeFaceMats; // 0 = PinkEyes, 1 = PinkMouth, 2 = TabbyEyes, 3 = TabbyMouth
    std::vector<EnvMaterialGpu>       m_envMats;       // 0 = Grass, 1 = Rock
    RanchLightingData                 m_lighting;

    // Expression atlas bindless texture indices (0=Happy, 1=Elated, 2=Blink)
    std::array<u32, 3> m_defaultFaceTex{};
    std::array<u32, 3> m_tabbyFaceTex{};
    u32                m_expressionIdx = 0;

    // Scene objects (0=Ground, 1=RockRight, 2=RockLeft, 3=PinkSlime, 4=TabbySlime)
    std::vector<ObjectDataGpu> m_objects;

    // Descriptors & Pipelines
    VkDescriptorSetLayout                                         m_sceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool                                              m_scenePool      = VK_NULL_HANDLE;
    std::array<PerFrameGpu, VulkanContext::MAX_FRAMES_IN_FLIGHT>  m_frameGpu{};
    VkPipelineLayout                                              m_pipelineLayout = VK_NULL_HANDLE;

    VkPipeline m_skyPipeline        = VK_NULL_HANDLE;
    VkPipeline m_ranchEnvPipeline   = VK_NULL_HANDLE;
    VkPipeline m_slimeBodyPipeline  = VK_NULL_HANDLE;
    VkPipeline m_slimeEyesPipeline  = VK_NULL_HANDLE;
    VkPipeline m_slimeMouthPipeline = VK_NULL_HANDLE;

    // Orbit camera & animation state
    glm::vec3 m_target{0.0f, 0.80f, 0.0f};
    f32       m_yaw      = 0.0f;
    f32       m_pitch    = 0.16f;
    f32       m_distance = 3.05f;
    f32       m_time     = 0.0f;
    bool      m_paused   = false;
};

} // namespace slime
