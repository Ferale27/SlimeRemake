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

bool loadCookedMesh(
    VulkanContext&               vk,
    const std::filesystem::path& smeshPath,
    GpuMesh&                     outMesh
) {
    outMesh = {};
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

    outMesh.submeshes.resize(hdr.submeshCount);
    file.read(reinterpret_cast<char*>(outMesh.submeshes.data()),
              static_cast<std::streamsize>(hdr.submeshCount * sizeof(CookedSubmesh)));

    std::vector<CookedVertex> vertices(hdr.vertexCount);
    file.read(reinterpret_cast<char*>(vertices.data()),
              static_cast<std::streamsize>(hdr.vertexCount * sizeof(CookedVertex)));

    std::vector<u32> indices(hdr.indexCount);
    file.read(reinterpret_cast<char*>(indices.data()),
              static_cast<std::streamsize>(hdr.indexCount * sizeof(u32)));

    if (!file.good()) {
        log::error("Failed reading binary payload of '{}'", smeshPath.string());
        outMesh = {};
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

    outMesh.vertexCount = hdr.vertexCount;
    outMesh.indexCount  = hdr.indexCount;
    outMesh.attrFlags   = hdr.attributeFlags;
    outMesh.aabbMin     = {hdr.aabbMin[0], hdr.aabbMin[1], hdr.aabbMin[2]};
    outMesh.aabbMax     = {hdr.aabbMax[0], hdr.aabbMax[1], hdr.aabbMax[2]};

    log::info("Loaded .smesh '{}' (verts={}, tris={}, attrFlags=0x{:x})",
              smeshPath.filename().string(), hdr.vertexCount, hdr.indexCount / 3, hdr.attributeFlags);
    return true;
}

void destroyGpuMesh(VmaAllocator allocator, GpuMesh& mesh) {
    destroyGpuBuffer(allocator, mesh.indexBuffer);
    destroyGpuBuffer(allocator, mesh.vertexBuffer);
    mesh = {};
}

} // namespace slime
