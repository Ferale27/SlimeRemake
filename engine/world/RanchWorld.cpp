#include "world/RanchWorld.hpp"
#include "assets/MeshLoader.hpp"
#include "core/Log.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/VulkanContext.hpp"

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <nlohmann/json.hpp>

namespace slime {

namespace {

#pragma pack(push, 1)
struct SmeshHeaderDisk {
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

struct SubmeshSlice {
    u32 firstIndex   = 0;
    u32 indexCount   = 0;
    i32 vertexOffset = 0;
};

bool readSmeshPayload(
    const std::filesystem::path& path,
    std::vector<CookedVertex>&   outVerts,
    std::vector<u32>&            outIndices,
    std::vector<CookedSubmesh>&  outSubmeshes
) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const auto sz = static_cast<usize>(f.tellg());
    if (sz < sizeof(SmeshHeaderDisk)) return false;
    f.seekg(0);

    SmeshHeaderDisk hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (std::memcmp(hdr.magic, "SMSH", 4) != 0 || hdr.version != 1) return false;

    outSubmeshes.resize(hdr.submeshCount);
    f.read(reinterpret_cast<char*>(outSubmeshes.data()),
           static_cast<std::streamsize>(hdr.submeshCount * sizeof(CookedSubmesh)));

    outVerts.resize(hdr.vertexCount);
    f.read(reinterpret_cast<char*>(outVerts.data()),
           static_cast<std::streamsize>(hdr.vertexCount * sizeof(CookedVertex)));

    outIndices.resize(hdr.indexCount);
    f.read(reinterpret_cast<char*>(outIndices.data()),
           static_cast<std::streamsize>(hdr.indexCount * sizeof(u32)));

    return f.good();
}

} // namespace

bool RanchWorld::init(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& ranchCookedRoot
) {
    using json = nlohmann::json;

    // 1. Load materials.json & bindless textures
    json matsJson;
    {
        std::ifstream mf(ranchCookedRoot / "materials.json");
        if (!mf.is_open()) {
            log::error("RanchWorld: missing '{}/materials.json'", ranchCookedRoot.string());
            return false;
        }
        mf >> matsJson;
    }

    auto resolveTex = [&](const std::string& rel, u32 fallback) -> u32 {
        if (rel.empty()) return fallback;
        return heap.loadTexture(vk, ranchCookedRoot / rel, true);
    };

    std::vector<RanchMatGpu> materials;
    materials.reserve(matsJson.size());
    for (const auto& jm : matsJson) {
        RanchMatGpu m{};
        auto readV4 = [&](const char* key, const glm::vec4& fb) -> glm::vec4 {
            if (!jm.contains(key) || jm[key].size() < 4) return fb;
            return {jm[key][0].get<f32>(), jm[key][1].get<f32>(), jm[key][2].get<f32>(), jm[key][3].get<f32>()};
        };
        m.baseColor = readV4("base_color", {1.0f, 1.0f, 1.0f, 1.0f});
        m.rampUpper = readV4("ramp_upper", m.rampUpper);
        m.rampLower = readV4("ramp_lower", m.rampLower);

        const auto& ps = jm.contains("primary_scale") ? jm["primary_scale"] : json::array({1.0f, 1.0f});
        const auto& ts = jm.contains("topper_main_scale") ? jm["topper_main_scale"] : json::array({0.25f, 0.25f});
        const auto& td = jm.contains("topper_detail_scale") ? jm["topper_detail_scale"] : json::array({0.2f, 0.2f});
        const auto& ns = jm.contains("noise_scale") ? jm["noise_scale"] : json::array({0.2f, 0.2f});
        const auto& ds = jm.contains("depth_scale") ? jm["depth_scale"] : json::array({0.25f, 0.25f});

        m.scales0 = {
            ps[0].get<f32>(),
            ps[1].get<f32>(),
            ts[0].get<f32>(),
            td[0].get<f32>(),
        };
        m.scales1 = {
            ns[0].get<f32>(),
            ds[0].get<f32>(),
            jm.value("topper_coverage", 0.75f),
            jm.value("topper_depth_strength", 0.5f),
        };
        const f32 matMode = jm.value("is_window", false)
            ? 2.0f
            : (jm.value("is_recolor", false) ? 1.0f : 0.0f);
        m.flags = {
            jm.value("is_triplanar", false) ? 1.0f : 0.0f,
            jm.value("is_topper_only", false) ? 1.0f : 0.0f,
            jm.value("alpha_cutoff", 0.0f),
            matMode,
        };
        m.extraFlags = {
            jm.value("use_mesh_uvs", false) ? 1.0f : 0.0f,
            jm.value("has_topper", false) ? 1.0f : 0.0f,
            jm.value("ao_uv1", false) ? 1.0f : 0.0f,
            jm.value("override_uv1", false) ? 1.0f : 0.0f,
        };

        m.primaryTexIdx      = resolveTex(jm.value("primary_tex", ""),      heap.whiteTextureIndex());
        m.detailTexIdx       = resolveTex(jm.value("detail_tex", ""),       heap.whiteTextureIndex());
        m.topperMainTexIdx   = resolveTex(jm.value("topper_main_tex", ""),  heap.whiteTextureIndex());
        m.topperDetailTexIdx = resolveTex(jm.value("topper_detail_tex", ""),heap.whiteTextureIndex());
        m.noiseTexIdx        = resolveTex(jm.value("noise_tex", ""),        heap.blackTextureIndex());
        m.depthTexIdx        = resolveTex(jm.value("depth_tex", ""),        heap.whiteTextureIndex());
        m.aoTexIdx           = resolveTex(jm.value("ao_tex", ""),           heap.whiteTextureIndex());
        m.overrideTexIdx     = resolveTex(jm.value("override_tex", ""),     0u);

        if (jm.contains("recolor_dark") && jm["recolor_dark"].size() == 8) {
            for (u32 ci = 0; ci < 8; ++ci) {
                const auto& c = jm["recolor_dark"][ci];
                m.recolorDark[ci] = {c[0].get<f32>(), c[1].get<f32>(), c[2].get<f32>(), c[3].get<f32>()};
            }
        }
        if (jm.contains("recolor_lit") && jm["recolor_lit"].size() == 8) {
            for (u32 ci = 0; ci < 8; ++ci) {
                const auto& c = jm["recolor_lit"][ci];
                m.recolorLit[ci] = {c[0].get<f32>(), c[1].get<f32>(), c[2].get<f32>(), c[3].get<f32>()};
            }
        }
        materials.push_back(m);
    }

    // 2. Load ranch_instances.json & build unified Megabuffer
    json instJson;
    {
        std::ifstream inf(ranchCookedRoot / "ranch_instances.json");
        if (!inf.is_open()) {
            log::error("RanchWorld: missing '{}/ranch_instances.json'", ranchCookedRoot.string());
            return false;
        }
        inf >> instJson;
    }

    if (instJson.contains("spawn_point") && instJson["spawn_point"].size() >= 3) {
        m_spawnPoint = {
            instJson["spawn_point"][0].get<f32>(),
            instJson["spawn_point"][1].get<f32>(),
            instJson["spawn_point"][2].get<f32>(),
        };
    }
    if (instJson.contains("bounds_min") && instJson["bounds_min"].size() >= 3) {
        m_boundsMin = {
            instJson["bounds_min"][0].get<f32>(),
            instJson["bounds_min"][1].get<f32>(),
            instJson["bounds_min"][2].get<f32>(),
        };
    }
    if (instJson.contains("bounds_max") && instJson["bounds_max"].size() >= 3) {
        m_boundsMax = {
            instJson["bounds_max"][0].get<f32>(),
            instJson["bounds_max"][1].get<f32>(),
            instJson["bounds_max"][2].get<f32>(),
        };
    }

    const auto& meshPaths = instJson["meshes"];
    std::vector<CookedVertex>              megaVertices;
    std::vector<u32>                       megaIndices;
    std::vector<std::vector<SubmeshSlice>> meshSlices(meshPaths.size());

    for (usize mi = 0; mi < meshPaths.size(); ++mi) {
        std::vector<CookedVertex>  verts;
        std::vector<u32>           indices;
        std::vector<CookedSubmesh> submeshes;
        const auto mPath = ranchCookedRoot / meshPaths[mi].get<std::string>();
        if (!readSmeshPayload(mPath, verts, indices, submeshes)) {
            log::error("RanchWorld: failed loading mesh '{}'", mPath.string());
            return false;
        }

        const i32 baseVertex = static_cast<i32>(megaVertices.size());
        const u32 baseIndex  = static_cast<u32>(megaIndices.size());

        megaVertices.insert(megaVertices.end(), verts.begin(), verts.end());
        megaIndices.insert(megaIndices.end(), indices.begin(), indices.end());

        meshSlices[mi].reserve(submeshes.size());
        for (const auto& sm : submeshes) {
            meshSlices[mi].push_back({
                baseIndex + sm.indexOffset,
                sm.indexCount,
                baseVertex,
            });
        }
    }

    // 3. Build Multi-Draw Indirect commands + GPU Instance table
    const auto& jsonInstances = instJson["instances"];
    std::vector<VkDrawIndexedIndirectCommand> indirectCmds;
    std::vector<RanchInstanceGpu>             gpuInstances;
    indirectCmds.reserve(jsonInstances.size());
    gpuInstances.reserve(jsonInstances.size());

    for (const auto& ji : jsonInstances) {
        const u32 meshIdx    = ji["meshIdx"].get<u32>();
        const u32 submeshIdx = ji["submeshIdx"].get<u32>();
        const u32 matIdx     = ji["matIdx"].get<u32>();
        if (meshIdx >= meshSlices.size() || submeshIdx >= meshSlices[meshIdx].size() || matIdx >= materials.size()) {
            continue;
        }
        const SubmeshSlice& slice = meshSlices[meshIdx][submeshIdx];
        if (slice.indexCount == 0) continue;

        f32 rawMat[16]{};
        const auto& jm = ji["model"];
        for (int k = 0; k < 16; ++k) {
            rawMat[k] = jm[k].get<f32>();
        }
        const glm::mat4 model = glm::make_mat4(rawMat);

        const u32 drawIdx = static_cast<u32>(indirectCmds.size());

        VkDrawIndexedIndirectCommand cmd{};
        cmd.indexCount    = slice.indexCount;
        cmd.instanceCount = 1;
        cmd.firstIndex    = slice.firstIndex;
        cmd.vertexOffset  = slice.vertexOffset;
        cmd.firstInstance = drawIdx;
        indirectCmds.push_back(cmd);

        RanchInstanceGpu inst{};
        inst.model     = model;
        inst.normalMat = glm::inverseTranspose(model);
        inst.matIdx    = matIdx;
        gpuInstances.push_back(inst);
    }

    m_drawCount = static_cast<u32>(indirectCmds.size());
    if (m_drawCount == 0) {
        log::error("RanchWorld: 0 drawable instances");
        return false;
    }

    // 4. Upload Megabuffer, Indirect Commands, Instances, and Materials to device-local GPU memory
    const bool ok =
        uploadToDeviceBuffer(vk, megaVertices.data(), megaVertices.size() * sizeof(CookedVertex),
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, m_megaVertexBuffer) &&
        uploadToDeviceBuffer(vk, megaIndices.data(), megaIndices.size() * sizeof(u32),
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT, m_megaIndexBuffer) &&
        uploadToDeviceBuffer(vk, indirectCmds.data(), indirectCmds.size() * sizeof(VkDrawIndexedIndirectCommand),
                             VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, m_indirectBuffer) &&
        uploadToDeviceBuffer(vk, gpuInstances.data(), gpuInstances.size() * sizeof(RanchInstanceGpu),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m_instancesBuffer) &&
        uploadToDeviceBuffer(vk, materials.data(), materials.size() * sizeof(RanchMatGpu),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m_materialsBuffer);

    if (!ok) {
        shutdown(vk);
        return false;
    }

    log::info("RanchWorld Megabuffer ready: {} verts, {} tris, {} materials, {} indirect draws (single Multi-Draw Indirect call!)",
              megaVertices.size(), megaIndices.size() / 3, materials.size(), m_drawCount);
    return true;
}

void RanchWorld::drawIndirect(VkCommandBuffer cmd) const {
    if (m_drawCount == 0) return;
    const VkBuffer     vb     = m_megaVertexBuffer.buffer;
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
    vkCmdBindIndexBuffer(cmd, m_megaIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirect(cmd, m_indirectBuffer.buffer, 0, m_drawCount, sizeof(VkDrawIndexedIndirectCommand));
}

void RanchWorld::shutdown(VulkanContext& vk) {
    VmaAllocator alloc = vk.allocator();
    destroyGpuBuffer(alloc, m_materialsBuffer);
    destroyGpuBuffer(alloc, m_instancesBuffer);
    destroyGpuBuffer(alloc, m_indirectBuffer);
    destroyGpuBuffer(alloc, m_megaIndexBuffer);
    destroyGpuBuffer(alloc, m_megaVertexBuffer);
    m_drawCount = 0;
}

} // namespace slime
