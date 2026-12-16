#include "assets/MeshLoader.hpp"
#include "rhi/VulkanContext.hpp"
#include "core/Log.hpp"

#include <cstring>
#include <fstream>

namespace slime {

namespace {

#pragma pack(push, 1)
struct SmeshHeader {
    char magic[4];
    u32  version;
    u32  vertexCount;
    u32  indexCount;
    u32  submeshCount;
    u32  attributeFlags;
    u32  reserved0;
    f32  aabbMin[3];
    f32  aabbMax[3];
    u8   pad[12];
};
#pragma pack(pop)
static_assert(sizeof(SmeshHeader) == 64, "SmeshHeader must be 64 bytes");

} // namespace

bool readSmeshCpu(
    const std::filesystem::path& smeshPath,
    std::vector<CookedVertex>&   outVertices,
    std::vector<u32>&            outIndices,
    std::vector<CookedSubmesh>&  outSubmeshes,
    u32*                         outAttrFlags,
    glm::vec3*                   outAabbMin,
    glm::vec3*                   outAabbMax
) {
    outVertices.clear();
    outIndices.clear();
    outSubmeshes.clear();

    std::ifstream file(smeshPath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        log::error("Failed to open .smesh file: '{}'", smeshPath.string());
        return false;
    }

    const auto fileSize = static_cast<usize>(file.tellg());
    if (fileSize < sizeof(SmeshHeader)) {
        log::error(".smesh file too small ({} bytes): '{}'", fileSize, smeshPath.string());
        return false;
    }

    file.seekg(0);
    SmeshHeader hdr{};
    file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (std::memcmp(hdr.magic, "SMSH", 4) != 0 || hdr.version != 1) {
        log::error("Invalid .smesh header in '{}'", smeshPath.string());
        return false;
    }

    const usize expectedSize =
        sizeof(SmeshHeader) +
        static_cast<usize>(hdr.submeshCount) * sizeof(CookedSubmesh) +
        static_cast<usize>(hdr.vertexCount) * sizeof(CookedVertex) +
        static_cast<usize>(hdr.indexCount) * sizeof(u32);

    if (fileSize != expectedSize) {
        log::error(".smesh size mismatch in '{}' ({} != {})", smeshPath.string(), fileSize, expectedSize);
        return false;
    }

    outSubmeshes.resize(hdr.submeshCount);
    file.read(reinterpret_cast<char*>(outSubmeshes.data()),
              static_cast<std::streamsize>(hdr.submeshCount * sizeof(CookedSubmesh)));

    outVertices.resize(hdr.vertexCount);
    file.read(reinterpret_cast<char*>(outVertices.data()),
              static_cast<std::streamsize>(hdr.vertexCount * sizeof(CookedVertex)));

    outIndices.resize(hdr.indexCount);
    file.read(reinterpret_cast<char*>(outIndices.data()),
              static_cast<std::streamsize>(hdr.indexCount * sizeof(u32)));

    if (!file.good()) {
        log::error("Failed reading binary payload of '{}'", smeshPath.string());
        outVertices.clear();
        outIndices.clear();
        outSubmeshes.clear();
        return false;
    }

    if (outAttrFlags) *outAttrFlags = hdr.attributeFlags;
    if (outAabbMin)   *outAabbMin   = {hdr.aabbMin[0], hdr.aabbMin[1], hdr.aabbMin[2]};
    if (outAabbMax)   *outAabbMax   = {hdr.aabbMax[0], hdr.aabbMax[1], hdr.aabbMax[2]};
    return true;
}

bool loadCookedMesh(
    VulkanContext&               vk,
    const std::filesystem::path& smeshPath,
    GpuMesh&                     outMesh
) {
    outMesh = {};
    std::vector<CookedVertex> vertices;
    std::vector<u32>          indices;
    if (!readSmeshCpu(smeshPath, vertices, indices, outMesh.submeshes,
                      &outMesh.attrFlags, &outMesh.aabbMin, &outMesh.aabbMax)) {
        return false;
    }

    if (!uploadToDeviceBuffer(
            vk, vertices.data(), vertices.size() * sizeof(CookedVertex),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            outMesh.vertexBuffer)) {
        return false;
    }

    if (!uploadToDeviceBuffer(
            vk, indices.data(), indices.size() * sizeof(u32),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            outMesh.indexBuffer)) {
        destroyGpuMesh(vk.allocator(), outMesh);
        return false;
    }

    outMesh.vertexCount = static_cast<u32>(vertices.size());
    outMesh.indexCount  = static_cast<u32>(indices.size());

    log::info("Loaded .smesh '{}' (verts={}, tris={}, attrFlags=0x{:x})",
              smeshPath.filename().string(), outMesh.vertexCount, outMesh.indexCount / 3, outMesh.attrFlags);
    return true;
}

void destroyGpuMesh(VmaAllocator allocator, GpuMesh& mesh) {
    destroyGpuBuffer(allocator, mesh.indexBuffer);
    destroyGpuBuffer(allocator, mesh.vertexBuffer);
    mesh = {};
}

} // namespace slime
