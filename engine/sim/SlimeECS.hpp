#pragma once

#include "core/Arena.hpp"
#include "core/Types.hpp"

#include <filesystem>
#include <vector>

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace slime {

class PlayerController;

struct HeightGrid {
    u32              res  = 0;
    f32              minX = -55.0f;
    f32              maxX = 55.0f;
    f32              minZ = -55.0f;
    f32              maxZ = 55.0f;
    std::vector<f32> heights;
    std::vector<f32> normals; // 3 floats per cell

    [[nodiscard]] bool load(const std::filesystem::path& path);
    void sample(f32 x, f32 z, f32& outHeight, glm::vec3& outNormal) const noexcept;
};

struct alignas(16) SlimeInstanceGpu {
    glm::vec4 posRadius{0.0f};       // xyz = worldPos, w = scale/radius
    glm::vec4 yawSquashMatExpr{0.0f}; // x = yaw, y = squash, z = float(bodyMatIdx), w = float(exprIdx)
};
static_assert(sizeof(SlimeInstanceGpu) == 32);

// 64-byte aligned Structure-of-Arrays (SoA) ECS for slimes.
// Zero dynamic allocations inside simulation ticks.
struct SlimeWorldSoA {
    static constexpr u32 MAX_SLIMES = 8192;

    f32* posX        = nullptr;
    f32* posY        = nullptr;
    f32* posZ        = nullptr;
    f32* velX        = nullptr;
    f32* velY        = nullptr;
    f32* velZ        = nullptr;
    f32* yaw         = nullptr;
    f32* squash      = nullptr;
    f32* squashVel   = nullptr;
    f32* radius      = nullptr;
    f32* hopTimer    = nullptr;
    f32* vacCooldown = nullptr;
    u8*  typeId      = nullptr; // 0 = Pink, 1 = Tabby
    u8*  exprId      = nullptr; // 0 = Happy, 1 = Elated, 2 = Blink
    u32  count       = 0;

    [[nodiscard]] bool init(ArenaAllocator& permArena);
    void clear() noexcept { count = 0; }
    void spawn(
        f32 x, f32 y, f32 z,
        f32 vx, f32 vy, f32 vz,
        f32 r, u8 type, f32 initialSquash = 0.0f, f32 vacCd = 0.0f
    ) noexcept;
    void removeSwap(u32 idx) noexcept;
};

class SlimeSolver {
public:
    static constexpr u32 HASH_BUCKETS = 16384; // Power of 2
    static constexpr f32 CELL_SIZE    = 1.15f;

    // Steps all slimes in O(N) using AVX2 SIMD integration, HeightGrid ground bounce,
    // Arena-backed Spatial Hashing slime-slime collisions, and Vacpack forces.
    void step(
        SlimeWorldSoA&    world,
        ArenaAllocator&   scratchArena,
        const HeightGrid& ground,
        PlayerController& player,
        f32               dt,
        const glm::vec3&  courtyardCenter
    );
};

} // namespace slime
