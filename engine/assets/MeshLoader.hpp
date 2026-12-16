#pragma once

#include "core/Types.hpp"
#include "rhi/Buffer.hpp"

#include <filesystem>
#include <vector>

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace slime {

class VulkanContext;

struct CookedVertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec4 tangent;
    glm::vec2 uv0;
    glm::vec2 uv1;
    glm::vec4 color;
};
static_assert(sizeof(CookedVertex) == 72, "CookedVertex must match .smesh v1 (72 bytes)");

struct CookedSubmesh {
    u32 indexOffset   = 0;
    u32 indexCount    = 0;
    u32 materialIndex = 0;
    u32 reserved      = 0;
};
static_assert(sizeof(CookedSubmesh) == 16);

struct GpuMesh {
    GpuBuffer                  vertexBuffer;
    GpuBuffer                  indexBuffer;
    std::vector<CookedSubmesh> submeshes;
    u32                        vertexCount = 0;
    u32                        indexCount  = 0;
    u32                        attrFlags   = 0;
    glm::vec3                  aabbMin{0.0f};
    glm::vec3                  aabbMax{0.0f};

    [[nodiscard]] bool valid() const noexcept { return vertexBuffer.valid() && indexBuffer.valid(); }
};

[[nodiscard]] bool readSmeshCpu(
    const std::filesystem::path& smeshPath,
    std::vector<CookedVertex>&   outVertices,
    std::vector<u32>&            outIndices,
    std::vector<CookedSubmesh>&  outSubmeshes,
    u32*                         outAttrFlags = nullptr,
    glm::vec3*                   outAabbMin   = nullptr,
    glm::vec3*                   outAabbMax   = nullptr
);

[[nodiscard]] bool loadCookedMesh(
    VulkanContext&               vk,
    const std::filesystem::path& smeshPath,
    GpuMesh&                     outMesh
);

void destroyGpuMesh(VmaAllocator allocator, GpuMesh& mesh);

} // namespace slime
