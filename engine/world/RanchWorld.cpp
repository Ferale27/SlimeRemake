#include "world/RanchWorld.hpp"
#include "assets/MeshLoader.hpp"
#include "core/Log.hpp"
#include "rhi/BindlessHeap.hpp"
#include "rhi/VulkanContext.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/vec2.hpp>
#include <nlohmann/json.hpp>

namespace slime {

namespace {

struct SubmeshSlice {
    u32       firstIndex   = 0;
    u32       indexCount   = 0;
    i32       vertexOffset = 0;
    glm::vec3 localCenter{0.0f};
    f32       localRadius  = 1.0f;
};

enum class RenderBucket : u8 {
    Opaque = 0,
    Cutout = 1,
    Glass  = 2,
};

struct BucketBuild {
    std::vector<VkDrawIndexedIndirectCommand> cmds;
    std::vector<glm::vec4>                    spheres;
    std::vector<RanchInstanceGpu>             insts;
};

inline bool sphereInFrustum(const glm::vec4& s, const glm::vec4 planes[6]) noexcept {
    const f32 negR = -s.w;
    for (u32 i = 0; i < 6; ++i) {
        const glm::vec4& p = planes[i];
        if (p.x * s.x + p.y * s.y + p.z * s.z + p.w < negR) {
            return false;
        }
    }
    return true;
}

} // namespace

bool RanchWorld::init(
    VulkanContext&               vk,
    BindlessHeap&                heap,
    const std::filesystem::path& ranchCookedRoot
) {
    using json = nlohmann::json;

    // 1. Load materials.json & batch-stage all bindless textures into 1 single GPU upload
    json matsJson;
    {
        std::ifstream mf(ranchCookedRoot / "materials.json");
        if (!mf.is_open()) {
            log::error("RanchWorld: missing '{}/materials.json'", ranchCookedRoot.string());
            return false;
        }
        mf >> matsJson;
    }

    auto resolveTex = [&](const std::string& rel, u32 fallback, f32 alphaCutoff = 0.0f, bool preferR8 = false) -> u32 {
        if (rel.empty()) return fallback;
        return heap.loadTexture(vk, ranchCookedRoot / rel, true, alphaCutoff, preferR8);
    };

    heap.beginBatch();

    std::vector<RanchMatGpu>  materials;
    std::vector<RenderBucket> matBuckets;
    materials.reserve(matsJson.size());
    matBuckets.reserve(matsJson.size());

    for (const auto& jm : matsJson) {
        RanchMatGpu m{};
        auto readV4 = [&](const char* key, const glm::vec4& fb) -> glm::vec4 {
            if (!jm.contains(key) || jm[key].size() < 4) return fb;
            return {jm[key][0].get<f32>(), jm[key][1].get<f32>(), jm[key][2].get<f32>(), jm[key][3].get<f32>()};
        };
        auto readV2 = [&](const char* key, const glm::vec2& fb) -> glm::vec2 {
            if (!jm.contains(key) || jm[key].size() < 2) return fb;
            return {jm[key][0].get<f32>(), jm[key][1].get<f32>()};
        };

        m.baseColor = readV4("base_color", {1.0f, 1.0f, 1.0f, 1.0f});
        m.rampUpper = readV4("ramp_upper", m.rampUpper);
        m.rampLower = readV4("ramp_lower", m.rampLower);

        const glm::vec2 ps   = readV2("primary_scale",        {1.0f, 1.0f});
        const glm::vec2 po   = readV2("primary_offset",       {0.0f, 0.0f});
        const glm::vec2 detS = readV2("detail_scale",         {0.2f, 0.2f});
        const glm::vec2 ts   = readV2("topper_main_scale",    {0.25f, 0.25f});
        const glm::vec2 td   = readV2("topper_detail_scale",  {0.2f, 0.2f});
        const glm::vec2 tdo  = readV2("topper_detail_offset", {0.0f, 0.0f});
        const glm::vec2 ns   = readV2("noise_scale",          {0.2f, 0.2f});
        const glm::vec2 ds   = readV2("depth_scale",          {0.25f, 0.25f});
        const glm::vec2 tds  = readV2("topper_depth_scale",   ds);
        const glm::vec2 aos  = readV2("ao_scale",             {1.0f, 1.0f});

        // Pack detail_scale into unused rampUpper.w / rampLower.w (keeps RanchMatGpu == 400 bytes)
        m.rampUpper.w = detS.x;
        m.rampLower.w = detS.y;

        m.scales0 = {ps.x, ps.y, ts.x, td.x};
        m.scales1 = {
            ns.x,
            ds.x,
            jm.value("topper_coverage", 0.75f),
            jm.value("topper_depth_strength", 0.5f),
        };

        const std::string shaderName = jm.value("shader", "");
        const bool isWindow      = jm.value("is_window", false);
        const bool isRecolor     = jm.value("is_recolor", false);
        const bool isLeaves      = jm.value("is_leaves", shaderName.find("Leaves") != std::string::npos);
        const bool isGrassUV     = shaderName.find("GrassUV") != std::string::npos;
        const bool isGlass       = jm.value("is_glass", false);
        const bool isVacGlass    = jm.value("is_vac_glass", false);
        const bool isSpecialProp = jm.value("is_special_prop", false);

        f32 matMode = 0.0f;
        if (isWindow)           matMode = 2.0f;
        else if (isRecolor)     matMode = 1.0f;
        else if (isLeaves)      matMode = 3.0f;
        else if (isGrassUV)     matMode = 4.0f;
        else if (isGlass)       matMode = 5.0f;
        else if (isSpecialProp) matMode = 6.0f;

        const f32 alphaCutoff = isLeaves ? 0.0f : jm.value("alpha_cutoff", 0.0f);
        m.flags = {
            jm.value("is_triplanar", false) ? 1.0f : 0.0f,
            jm.value("is_topper_only", false) ? 1.0f : 0.0f,
            alphaCutoff,
            matMode,
        };

        m.primaryTexIdx      = resolveTex(jm.value("primary_tex", ""),       heap.whiteTextureIndex(), alphaCutoff, false);
        m.detailTexIdx       = resolveTex(jm.value("detail_tex", ""),        heap.whiteTextureIndex(), 0.0f, false);
        m.topperMainTexIdx   = resolveTex(jm.value("topper_main_tex", ""),   heap.whiteTextureIndex(), 0.0f, false);
        m.topperDetailTexIdx = resolveTex(jm.value("topper_detail_tex", ""), heap.whiteTextureIndex(), 0.0f, false);
        m.noiseTexIdx        = resolveTex(jm.value("noise_tex", ""),         heap.blackTextureIndex(), 0.0f, true);
        m.depthTexIdx        = resolveTex(jm.value("depth_tex", ""),         heap.whiteTextureIndex(), 0.0f, true);
        // Recolor AO only reads .r and .a (auto-preserves RGBA8 when alpha != 255, e.g. ao_corral); Window ao_tex holds DXT5nm _Normal
        m.aoTexIdx           = resolveTex(jm.value("ao_tex", ""),            heap.whiteTextureIndex(), 0.0f, isRecolor);
        m.overrideTexIdx     = resolveTex(jm.value("override_tex", ""),      0u,                       0.0f, false);

        if (isRecolor) {
            m.extraFlags = {
                jm.value("nrm_triplanar", true) ? 1.0f : 0.0f,
                jm.value("nrm_uv1", false) ? 1.0f : 0.0f,
                jm.value("ao_uv1", false) ? 1.0f : 0.0f,
                jm.value("override_uv1", false) ? 1.0f : 0.0f,
            };
            m.scales1.z = jm.value("rim_strength", 0.5f);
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
        } else if (isWindow) {
            // Pack Unity _Interior_ST and _IneriorFurniture_ST into unused recolorDark[0..1]
            m.recolorDark[0] = {ps.x, ps.y, po.x, po.y};
            m.recolorDark[1] = {td.x, td.y, tdo.x, tdo.y};
            m.extraFlags     = {jm.value("furniture_spread", 0.333f), aos.x, 0.0f, 0.0f};
        } else if (isGlass) {
            m.extraFlags = {isVacGlass ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
        } else if (isSpecialProp) {
            const bool hasMatcap = !jm.value("topper_main_tex", "").empty();
            m.extraFlags = {hasMatcap ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
        } else {
            // Paintlight / Standard: pack _TopperDepth into unused aoTexIdx and its scale in recolorDark[0].xy
            m.extraFlags = {
                jm.value("use_mesh_uvs", false) ? 1.0f : 0.0f,
                jm.value("has_topper", false) ? 1.0f : 0.0f,
                jm.value("top_or_bottom", 0.0f),
                jm.value("gloss", 0.0f),
            };
            const std::string tdRel = jm.value("topper_depth_tex", "");
            m.aoTexIdx       = tdRel.empty() ? m.depthTexIdx : resolveTex(tdRel, m.depthTexIdx, 0.0f, true);
            m.recolorDark[0] = {tds.x, tds.y, detS.x, detS.y};
        }

        RenderBucket bucket = RenderBucket::Opaque;
        if (isGlass)               bucket = RenderBucket::Glass;
        else if (alphaCutoff > 0.0f) bucket = RenderBucket::Cutout;

        materials.push_back(m);
        matBuckets.push_back(bucket);
    }

    if (!heap.flushBatch(vk)) {
        log::error("RanchWorld: batched texture upload failed");
        return false;
    }

    // 2. Load ranch_instances.json & build unified Megabuffer using shared readSmeshCpu()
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
        if (!readSmeshCpu(mPath, verts, indices, submeshes)) {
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

    // 3. Partition Multi-Draw Indirect commands into [Opaque | Cutout | Glass]
    const auto& jsonInstances = instJson["instances"];
    std::array<BucketBuild, 3> buckets{};
    buckets[0].cmds.reserve(jsonInstances.size());
    buckets[0].spheres.reserve(jsonInstances.size());
    buckets[0].insts.reserve(jsonInstances.size());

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

        VkDrawIndexedIndirectCommand cmd{};
        cmd.indexCount    = slice.indexCount;
        cmd.instanceCount = 1;
        cmd.firstIndex    = slice.firstIndex;
        cmd.vertexOffset  = slice.vertexOffset;

        const glm::vec3 worldCenter = glm::vec3(model * glm::vec4(slice.localCenter, 1.0f));
        const f32 sx = glm::length(glm::vec3(model[0]));
        const f32 sy = glm::length(glm::vec3(model[1]));
        const f32 sz = glm::length(glm::vec3(model[2]));
        const glm::vec4 sphere{worldCenter, slice.localRadius * std::max({sx, sy, sz, 0.01f})};

        RanchInstanceGpu inst{};
        inst.model     = model;
        inst.normalMat = glm::inverseTranspose(model);
        inst.matIdx    = matIdx;

        auto& b = buckets[static_cast<usize>(matBuckets[matIdx])];
        b.cmds.push_back(cmd);
        b.spheres.push_back(sphere);
        b.insts.push_back(inst);
    }

    m_opaqueCount = static_cast<u32>(buckets[0].cmds.size());
    m_cutoutCount = static_cast<u32>(buckets[1].cmds.size());
    m_glassCount  = static_cast<u32>(buckets[2].cmds.size());
    m_drawCount   = m_opaqueCount + m_cutoutCount + m_glassCount;

    if (m_drawCount == 0) {
        log::error("RanchWorld: 0 drawable instances");
        return false;
    }

    m_allIndirectCmds.clear();
    m_worldSpheres.clear();
    std::vector<RanchInstanceGpu> gpuInstances;
    m_allIndirectCmds.reserve(m_drawCount);
    m_worldSpheres.reserve(m_drawCount);
    gpuInstances.reserve(m_drawCount);

    for (auto& b : buckets) {
        for (usize i = 0; i < b.cmds.size(); ++i) {
            b.cmds[i].firstInstance = static_cast<u32>(m_allIndirectCmds.size());
            m_allIndirectCmds.push_back(b.cmds[i]);
            m_worldSpheres.push_back(b.spheres[i]);
            gpuInstances.push_back(b.insts[i]);
        }
    }

    // 4. Upload Megabuffer, Instances, and Materials + create per-frame indirect buffers
    //    Indirect capacity per frame = m_drawCount (Main) + SHADOW_CASCADES * m_opaqueCount (CSM)
    const u32 totalIndirectSlots = m_drawCount + SHADOW_CASCADES * std::max(1u, m_opaqueCount);
    const VkDeviceSize indirectBytes = static_cast<VkDeviceSize>(totalIndirectSlots) * sizeof(VkDrawIndexedIndirectCommand);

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
            auto* base = static_cast<VkDrawIndexedIndirectCommand*>(m_indirectBuffers[f].mappedPtr);
            std::memcpy(base, m_allIndirectCmds.data(), m_drawCount * sizeof(VkDrawIndexedIndirectCommand));
            m_visOpaque[f] = m_opaqueCount;
            m_visCutout[f] = m_cutoutCount;
            m_visGlass[f]  = m_glassCount;
            for (u32 c = 0; c < SHADOW_CASCADES; ++c) {
                if (m_opaqueCount > 0) {
                    std::memcpy(base + m_drawCount + c * m_opaqueCount,
                                m_allIndirectCmds.data(),
                                m_opaqueCount * sizeof(VkDrawIndexedIndirectCommand));
                }
                m_visShadow[f][c] = m_opaqueCount;
            }
        }
    }

    if (!ok) {
        shutdown(vk);
        return false;
    }

    log::info("RanchWorld Megabuffer ready: {} verts, {} tris, {} mats, {} draws (Opaque={}, Cutout={}, Glass={})",
              megaVertices.size(), megaIndices.size() / 3, materials.size(),
              m_drawCount, m_opaqueCount, m_cutoutCount, m_glassCount);
    return true;
}

u32 RanchWorld::cullShadowCascade(
    u32             frameIndex,
    u32             cascadeIdx,
    const glm::vec4 frustumPlanes[6],
    f32             minRadius
) noexcept {
    if (m_opaqueCount == 0 || frameIndex >= MAX_FRAMES || cascadeIdx >= SHADOW_CASCADES) {
        return 0u;
    }
    auto* dst = static_cast<VkDrawIndexedIndirectCommand*>(m_indirectBuffers[frameIndex].mappedPtr)
                + m_drawCount + (static_cast<usize>(cascadeIdx) * m_opaqueCount);

    const glm::vec4* spheres = m_worldSpheres.data();
    const VkDrawIndexedIndirectCommand* cmds = m_allIndirectCmds.data();
    u32 vis = 0;
    for (u32 i = 0; i < m_opaqueCount; ++i) {
        const glm::vec4& s = spheres[i];
        if (s.w < minRadius) continue;
        if (!sphereInFrustum(s, frustumPlanes)) continue;
        dst[vis++] = cmds[i];
    }
    m_visShadow[frameIndex][cascadeIdx] = vis;
    return vis;
}

void RanchWorld::cullMainCamera(u32 frameIndex, const glm::vec4 frustumPlanes[6]) noexcept {
    if (m_drawCount == 0 || frameIndex >= MAX_FRAMES) return;
    auto* base = static_cast<VkDrawIndexedIndirectCommand*>(m_indirectBuffers[frameIndex].mappedPtr);
    const glm::vec4* spheres = m_worldSpheres.data();
    const VkDrawIndexedIndirectCommand* cmds = m_allIndirectCmds.data();

    auto cullRange = [&](u32 start, u32 count) -> u32 {
        auto* dst = base + start;
        u32 vis = 0;
        const u32 end = start + count;
        for (u32 i = start; i < end; ++i) {
            if (sphereInFrustum(spheres[i], frustumPlanes)) {
                dst[vis++] = cmds[i];
            }
        }
        return vis;
    };

    m_visOpaque[frameIndex] = cullRange(0u, m_opaqueCount);
    m_visCutout[frameIndex] = cullRange(m_opaqueCount, m_cutoutCount);
    m_visGlass[frameIndex]  = cullRange(m_opaqueCount + m_cutoutCount, m_glassCount);
}

void RanchWorld::drawBucket(VkCommandBuffer cmd, u32 frameIndex, u32 cmdOffset, u32 count) const {
    if (count == 0 || frameIndex >= MAX_FRAMES) return;
    const VkBuffer     vb     = m_megaVertexBuffer.buffer;
    const VkDeviceSize offset = 0;
    const VkDeviceSize indOff = static_cast<VkDeviceSize>(cmdOffset) * sizeof(VkDrawIndexedIndirectCommand);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
    vkCmdBindIndexBuffer(cmd, m_megaIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirect(cmd, m_indirectBuffers[frameIndex].buffer, indOff, count, sizeof(VkDrawIndexedIndirectCommand));
}

void RanchWorld::drawShadowCascade(VkCommandBuffer cmd, u32 frameIndex, u32 cascadeIdx) const {
    if (frameIndex >= MAX_FRAMES || cascadeIdx >= SHADOW_CASCADES) return;
    const u32 off = m_drawCount + cascadeIdx * m_opaqueCount;
    drawBucket(cmd, frameIndex, off, m_visShadow[frameIndex][cascadeIdx]);
}

void RanchWorld::drawMainOpaque(VkCommandBuffer cmd, u32 frameIndex) const {
    if (frameIndex >= MAX_FRAMES) return;
    drawBucket(cmd, frameIndex, 0u, m_visOpaque[frameIndex]);
}

void RanchWorld::drawMainCutout(VkCommandBuffer cmd, u32 frameIndex) const {
    if (frameIndex >= MAX_FRAMES) return;
    drawBucket(cmd, frameIndex, m_opaqueCount, m_visCutout[frameIndex]);
}

void RanchWorld::drawMainGlass(VkCommandBuffer cmd, u32 frameIndex) const {
    if (frameIndex >= MAX_FRAMES) return;
    drawBucket(cmd, frameIndex, m_opaqueCount + m_cutoutCount, m_visGlass[frameIndex]);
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
    m_drawCount   = 0;
    m_opaqueCount = 0;
    m_cutoutCount = 0;
    m_glassCount  = 0;
}

} // namespace slime
