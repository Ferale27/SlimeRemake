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
    u32       firstIndex   = 0;
    u32       indexCount   = 0;
    i32       vertexOffset = 0;
    glm::vec3 localCenter{0.0f};
    f32       localRadius  = 1.0f;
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

    auto resolveTex = [&](const std::string& rel, u32 fallback, f32 alphaCutoff = 0.0f) -> u32 {
        if (rel.empty()) return fallback;
        return heap.loadTexture(vk, ranchCookedRoot / rel, true, alphaCutoff);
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
        const auto& detS = jm.contains("detail_scale") ? jm["detail_scale"] : json::array({0.2f, 0.2f});
        const auto& ts = jm.contains("topper_main_scale") ? jm["topper_main_scale"] : json::array({0.25f, 0.25f});
        const auto& td = jm.contains("topper_detail_scale") ? jm["topper_detail_scale"] : json::array({0.2f, 0.2f});
        const auto& ns = jm.contains("noise_scale") ? jm["noise_scale"] : json::array({0.2f, 0.2f});
        const auto& ds = jm.contains("depth_scale") ? jm["depth_scale"] : json::array({0.25f, 0.25f});

        // Pack real detail_scale into unused rampUpper.w / rampLower.w (keeps RanchMatGpu == 400 bytes)
        m.rampUpper.w = detS[0].get<f32>();
        m.rampLower.w = (detS.size() > 1) ? detS[1].get<f32>() : detS[0].get<f32>();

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
        const std::string shaderName = jm.value("shader", "");
        const bool isLeaves  = shaderName.find("Leaves")  != std::string::npos;
        const bool isGrassUV = shaderName.find("GrassUV") != std::string::npos;
        f32 matMode = 0.0f;
        if (jm.value("is_window", false))       matMode = 2.0f;
        else if (jm.value("is_recolor", false)) matMode = 1.0f;
        else if (isLeaves)                      matMode = 3.0f;
        else if (isGrassUV)                     matMode = 4.0f;

        const f32 alphaCutoff = jm.value("alpha_cutoff", 0.0f);
        m.flags = {
            jm.value("is_triplanar", false) ? 1.0f : 0.0f,
            jm.value("is_topper_only", false) ? 1.0f : 0.0f,
            alphaCutoff,
            matMode,
        };
        m.extraFlags = {
            jm.value("use_mesh_uvs", false) ? 1.0f : 0.0f,
            jm.value("has_topper", false) ? 1.0f : 0.0f,
            jm.value("ao_uv1", false) ? 1.0f : 0.0f,
            jm.value("override_uv1", false) ? 1.0f : 0.0f,
        };

        m.primaryTexIdx      = resolveTex(jm.value("primary_tex", ""),      heap.whiteTextureIndex(), alphaCutoff);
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
            glm::vec3 bMin( 1e30f);
            glm::vec3 bMax(-1e30f);
            const u32 iEnd = std::min(sm.indexOffset + sm.indexCount, static_cast<u32>(indices.size()));
            for (u32 k = sm.indexOffset; k < iEnd; ++k) {
                const u32 vi = indices[k];
                if (vi < verts.size()) {
                    const glm::vec3 p(verts[vi].pos[0], verts[vi].pos[1], verts[vi].pos[2]);
                    bMin = glm::min(bMin, p);
                    bMax = glm::max(bMax, p);
                }
            }
            const glm::vec3 center = (bMin.x <= bMax.x) ? ((bMin + bMax) * 0.5f) : glm::vec3(0.0f);
            const f32       radius = (bMin.x <= bMax.x) ? (glm::length(bMax - center) + 0.25f) : 10.0f;
            meshSlices[mi].push_back({
                baseIndex + sm.indexOffset,
                sm.indexCount,
                baseVertex,
                center,
                radius,
            });
        }
    }

    // 3. Build Multi-Draw Indirect commands + GPU Instance table + World Bounding Spheres
    const auto& jsonInstances = instJson["instances"];
    m_allIndirectCmds.clear();
    m_worldSpheres.clear();
    std::vector<RanchInstanceGpu> gpuInstances;
    m_allIndirectCmds.reserve(jsonInstances.size());
    m_worldSpheres.reserve(jsonInstances.size());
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

        const u32 drawIdx = static_cast<u32>(m_allIndirectCmds.size());

        VkDrawIndexedIndirectCommand cmd{};
        cmd.indexCount    = slice.indexCount;
        cmd.instanceCount = 1;
        cmd.firstIndex    = slice.firstIndex;
        cmd.vertexOffset  = slice.vertexOffset;
        cmd.firstInstance = drawIdx;
        m_allIndirectCmds.push_back(cmd);

        // Compute world-space bounding sphere from submesh local sphere + model max axis scale
        const glm::vec3 worldCenter = glm::vec3(model * glm::vec4(slice.localCenter, 1.0f));
        const f32 sx = glm::length(glm::vec3(model[0]));
        const f32 sy = glm::length(glm::vec3(model[1]));
        const f32 sz = glm::length(glm::vec3(model[2]));
        const f32 worldRadius = slice.localRadius * std::max({sx, sy, sz, 0.01f});
        m_worldSpheres.emplace_back(worldCenter, worldRadius);

        RanchInstanceGpu inst{};
        inst.model     = model;
        inst.normalMat = glm::inverseTranspose(model);
        inst.matIdx    = matIdx;
        gpuInstances.push_back(inst);
    }

    m_drawCount = static_cast<u32>(m_allIndirectCmds.size());
    if (m_drawCount == 0) {
        log::error("RanchWorld: 0 drawable instances");
        return false;
    }

    // 4. Upload Megabuffer, Instances, and Materials to device-local GPU memory
    //    Create per-frame host-visible indirect buffers for frustum-culled Main + 3 CSM passes
    const VkDeviceSize indirectBytes = static_cast<VkDeviceSize>(m_drawCount) * PASS_COUNT * sizeof(VkDrawIndexedIndirectCommand);
    bool ok =
        uploadToDeviceBuffer(vk, megaVertices.data(), megaVertices.size() * sizeof(CookedVertex),
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, m_megaVertexBuffer) &&
        uploadToDeviceBuffer(vk, megaIndices.data(), megaIndices.size() * sizeof(u32),
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT, m_megaIndexBuffer) &&
        uploadToDeviceBuffer(vk, gpuInstances.data(), gpuInstances.size() * sizeof(RanchInstanceGpu),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m_instancesBuffer) &&
        uploadToDeviceBuffer(vk, materials.data(), materials.size() * sizeof(RanchMatGpu),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m_materialsBuffer);

    for (u32 f = 0; f < MAX_FRAMES && ok; ++f) {
        ok = createGpuBuffer(vk, indirectBytes, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, true, m_indirectBuffers[f]);
        if (ok) {
            for (u32 p = 0; p < PASS_COUNT; ++p) {
                auto* dst = static_cast<VkDrawIndexedIndirectCommand*>(m_indirectBuffers[f].mappedPtr) + (p * m_drawCount);
                std::memcpy(dst, m_allIndirectCmds.data(), m_drawCount * sizeof(VkDrawIndexedIndirectCommand));
                m_visibleCounts[f][p] = m_drawCount;
            }
        }
    }

    if (!ok) {
        shutdown(vk);
        return false;
    }

    log::info("RanchWorld Megabuffer ready: {} verts, {} tris, {} materials, {} indirect draws (Frustum+CSM Culled MDI!)",
              megaVertices.size(), megaIndices.size() / 3, materials.size(), m_drawCount);
    return true;
}

void RanchWorld::cullAndUpload(u32 frameIndex, u32 passSlot, const std::array<glm::vec4, 6>& planes) noexcept {
    if (m_drawCount == 0 || frameIndex >= MAX_FRAMES || passSlot >= PASS_COUNT) return;
    auto* dst = static_cast<VkDrawIndexedIndirectCommand*>(m_indirectBuffers[frameIndex].mappedPtr)
                + (static_cast<usize>(passSlot) * m_drawCount);

    const glm::vec4 p0 = planes[0];
    const glm::vec4 p1 = planes[1];
    const glm::vec4 p2 = planes[2];
    const glm::vec4 p3 = planes[3];
    const glm::vec4 p4 = planes[4];
    const glm::vec4 p5 = planes[5];

    u32 vis = 0;
    const glm::vec4* spheres = m_worldSpheres.data();
    const VkDrawIndexedIndirectCommand* cmds = m_allIndirectCmds.data();
    for (u32 i = 0; i < m_drawCount; ++i) {
        const glm::vec4 s = spheres[i];
        const f32 negR = -s.w;
        if (p0.x * s.x + p0.y * s.y + p0.z * s.z + p0.w < negR) continue;
        if (p1.x * s.x + p1.y * s.y + p1.z * s.z + p1.w < negR) continue;
        if (p2.x * s.x + p2.y * s.y + p2.z * s.z + p2.w < negR) continue;
        if (p3.x * s.x + p3.y * s.y + p3.z * s.z + p3.w < negR) continue;
        if (p4.x * s.x + p4.y * s.y + p4.z * s.z + p4.w < negR) continue;
        if (p5.x * s.x + p5.y * s.y + p5.z * s.z + p5.w < negR) continue;
        dst[vis++] = cmds[i];
    }
    m_visibleCounts[frameIndex][passSlot] = vis;
}

void RanchWorld::drawIndirect(VkCommandBuffer cmd, u32 frameIndex, u32 passSlot) const {
    const u32 count = (frameIndex < MAX_FRAMES && passSlot < PASS_COUNT) ? m_visibleCounts[frameIndex][passSlot] : 0u;
    if (count == 0) return;
    const VkBuffer     vb     = m_megaVertexBuffer.buffer;
    const VkDeviceSize offset = 0;
    const VkDeviceSize indOff = static_cast<VkDeviceSize>(passSlot) * m_drawCount * sizeof(VkDrawIndexedIndirectCommand);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
    vkCmdBindIndexBuffer(cmd, m_megaIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirect(cmd, m_indirectBuffers[frameIndex].buffer, indOff, count, sizeof(VkDrawIndexedIndirectCommand));
}

void RanchWorld::shutdown(VulkanContext& vk) {
    VmaAllocator alloc = vk.allocator();
    destroyGpuBuffer(alloc, m_materialsBuffer);
    destroyGpuBuffer(alloc, m_instancesBuffer);
    for (auto& buf : m_indirectBuffers) {
        destroyGpuBuffer(alloc, buf);
    }
    destroyGpuBuffer(alloc, m_megaIndexBuffer);
    destroyGpuBuffer(alloc, m_megaVertexBuffer);
    m_allIndirectCmds.clear();
    m_worldSpheres.clear();
    m_drawCount = 0;
}

} // namespace slime
