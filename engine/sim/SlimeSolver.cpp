#include "sim/SlimeECS.hpp"
#include "core/Log.hpp"
#include "gameplay/PlayerController.hpp"

#include <immintrin.h> // AVX2

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace slime {

namespace {

#pragma pack(push, 1)
struct HeightGridHeader {
    char magic[4];
    u32  res;
    f32  minX;
    f32  maxX;
    f32  minZ;
    f32  maxZ;
};
#pragma pack(pop)
static_assert(sizeof(HeightGridHeader) == 24);

inline u32 hashCell(i32 cx, i32 cy, i32 cz) noexcept {
    const u32 h = static_cast<u32>(cx) * 73856093u ^
                  static_cast<u32>(cy) * 19349663u ^
                  static_cast<u32>(cz) * 83492791u;
    return h & (SlimeSolver::HASH_BUCKETS - 1u);
}

inline f32 fastHash01(u32 seed) noexcept {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return static_cast<f32>(seed & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

} // namespace

bool HeightGrid::load(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        log::error("HeightGrid: failed to open '{}'", path.string());
        return false;
    }

    HeightGridHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f.good() || std::memcmp(hdr.magic, "HGRD", 4) != 0 || hdr.res < 2 || hdr.res > 2048) {
        log::error("HeightGrid: invalid header in '{}'", path.string());
        return false;
    }

    res  = hdr.res;
    minX = hdr.minX;
    maxX = hdr.maxX;
    minZ = hdr.minZ;
    maxZ = hdr.maxZ;

    const usize cellCount = static_cast<usize>(res) * res;
    heights.resize(cellCount);
    normals.resize(cellCount * 3u);

    f.read(reinterpret_cast<char*>(heights.data()), static_cast<std::streamsize>(cellCount * sizeof(f32)));
    f.read(reinterpret_cast<char*>(normals.data()), static_cast<std::streamsize>(cellCount * 3u * sizeof(f32)));
    if (!f.good()) {
        log::error("HeightGrid: failed reading payload from '{}'", path.string());
        return false;
    }

    log::info("HeightGrid loaded: {}x{} (bounds XZ [{:.1f}..{:.1f}])", res, res, minX, maxX);
    return true;
}

void HeightGrid::sample(f32 x, f32 z, f32& outHeight, glm::vec3& outNormal) const noexcept {
    if (res < 2 || heights.empty()) {
        outHeight = 0.0f;
        outNormal = {0.0f, 1.0f, 0.0f};
        return;
    }

    const f32 u = std::clamp((x - minX) / (maxX - minX), 0.0f, 1.0f) * static_cast<f32>(res - 1);
    const f32 v = std::clamp((z - minZ) / (maxZ - minZ), 0.0f, 1.0f) * static_cast<f32>(res - 1);

    const u32 ix0 = std::min(static_cast<u32>(u), res - 2u);
    const u32 iz0 = std::min(static_cast<u32>(v), res - 2u);
    const f32 fx  = u - static_cast<f32>(ix0);
    const f32 fz  = v - static_cast<f32>(iz0);

    const u32 idx00 = iz0 * res + ix0;
    const u32 idx10 = idx00 + 1u;
    const u32 idx01 = idx00 + res;
    const u32 idx11 = idx01 + 1u;

    const f32 h0 = heights[idx00] + (heights[idx10] - heights[idx00]) * fx;
    const f32 h1 = heights[idx01] + (heights[idx11] - heights[idx01]) * fx;
    outHeight = h0 + (h1 - h0) * fz;

    const u32 nIdx = idx00 * 3u;
    outNormal = {normals[nIdx + 0], normals[nIdx + 1], normals[nIdx + 2]};
}

bool SlimeWorldSoA::init(ArenaAllocator& permArena) {
    posX        = permArena.alloc<f32>(MAX_SLIMES, true);
    posY        = permArena.alloc<f32>(MAX_SLIMES, true);
    posZ        = permArena.alloc<f32>(MAX_SLIMES, true);
    velX        = permArena.alloc<f32>(MAX_SLIMES, true);
    velY        = permArena.alloc<f32>(MAX_SLIMES, true);
    velZ        = permArena.alloc<f32>(MAX_SLIMES, true);
    yaw         = permArena.alloc<f32>(MAX_SLIMES, true);
    squash      = permArena.alloc<f32>(MAX_SLIMES, true);
    squashVel   = permArena.alloc<f32>(MAX_SLIMES, true);
    radius      = permArena.alloc<f32>(MAX_SLIMES, true);
    hopTimer    = permArena.alloc<f32>(MAX_SLIMES, true);
    vacCooldown = permArena.alloc<f32>(MAX_SLIMES, true);
    typeId      = permArena.alloc<u8>(MAX_SLIMES, true);
    exprId      = permArena.alloc<u8>(MAX_SLIMES, true);
    count       = 0;

    return posX && posY && posZ && velX && velY && velZ &&
           yaw && squash && squashVel && radius && hopTimer && vacCooldown &&
           typeId && exprId;
}

void SlimeWorldSoA::spawn(
    f32 x, f32 y, f32 z,
    f32 vx, f32 vy, f32 vz,
    f32 r, u8 type, f32 initialSquash, f32 vacCd
) noexcept {
    if (count >= MAX_SLIMES) return;
    const u32 i = count++;
    posX[i]        = x;
    posY[i]        = y;
    posZ[i]        = z;
    velX[i]        = vx;
    velY[i]        = vy;
    velZ[i]        = vz;
    yaw[i]         = std::atan2(-vx, -vz);
    squash[i]      = initialSquash;
    squashVel[i]   = 0.0f;
    radius[i]      = r;
    hopTimer[i]    = 0.4f + fastHash01(i * 1103515245u + 12345u) * 2.2f;
    vacCooldown[i] = vacCd;
    typeId[i]      = type;
    exprId[i]      = 0;
}

void SlimeWorldSoA::removeSwap(u32 idx) noexcept {
    if (idx >= count) return;
    const u32 last = count - 1u;
    if (idx != last) {
        posX[idx]        = posX[last];
        posY[idx]        = posY[last];
        posZ[idx]        = posZ[last];
        velX[idx]        = velX[last];
        velY[idx]        = velY[last];
        velZ[idx]        = velZ[last];
        yaw[idx]         = yaw[last];
        squash[idx]      = squash[last];
        squashVel[idx]   = squashVel[last];
        radius[idx]      = radius[last];
        hopTimer[idx]    = hopTimer[last];
        vacCooldown[idx] = vacCooldown[last];
        typeId[idx]      = typeId[last];
        exprId[idx]      = exprId[last];
    }
    --count;
}

void SlimeSolver::step(
    SlimeWorldSoA&    world,
    ArenaAllocator&   scratchArena,
    const HeightGrid& ground,
    PlayerController& player,
    f32               dt,
    const glm::vec3&  courtyardCenter
) {
    scratchArena.reset();
    const f32 simDt = std::min(dt, 0.033f);

    // ------------------------------------------------------------------
    // 1. Player Vacpack Shoot & AirBurst requests
    // ------------------------------------------------------------------
    {
        u8 shootType = 0;
        glm::vec3 shootOrigin{0.0f};
        glm::vec3 shootDir{0.0f, 0.0f, 1.0f};
        if (player.consumeShootRequest(shootType, shootOrigin, shootDir)) {
            world.spawn(
                shootOrigin.x, shootOrigin.y - 0.35f, shootOrigin.z,
                shootDir.x * PlayerConstants::VAC_EJECT_SPEED,
                shootDir.y * PlayerConstants::VAC_EJECT_SPEED + 2.0f,
                shootDir.z * PlayerConstants::VAC_EJECT_SPEED,
                0.48f, shootType, 0.32f, 1.0f
            );
        }

        glm::vec3 burstOrigin{0.0f};
        glm::vec3 burstDir{0.0f, 0.0f, 1.0f};
        if (player.consumeAirBurstRequest(burstOrigin, burstDir)) {
            const f32 maxR2 = PlayerConstants::VAC_AIRBURST_RADIUS * PlayerConstants::VAC_AIRBURST_RADIUS;
            for (u32 i = 0; i < world.count; ++i) {
                const f32 dx = world.posX[i] - burstOrigin.x;
                const f32 dy = (world.posY[i] + 0.45f) - burstOrigin.y;
                const f32 dz = world.posZ[i] - burstOrigin.z;
                const f32 d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 1e-4f && d2 < maxR2) {
                    const f32 d = std::sqrt(d2);
                    const f32 nx = dx / d;
                    const f32 ny = dy / d;
                    const f32 nz = dz / d;
                    if (nx * burstDir.x + ny * burstDir.y + nz * burstDir.z > 0.0f) {
                        const f32 falloff = 1.0f - (d / PlayerConstants::VAC_AIRBURST_RADIUS);
                        const f32 imp     = (PlayerConstants::VAC_AIRBURST_POWER * 0.015f) * falloff;
                        world.velX[i]      += nx * imp;
                        world.velY[i]      += (ny + 0.45f) * imp;
                        world.velZ[i]      += nz * imp;
                        world.squashVel[i] += 3.5f * falloff;
                    }
                }
            }
        }
    }

    const u32 n = world.count;
    if (n == 0) return;

    // ------------------------------------------------------------------
    // 2. AVX2 SIMD Integration Pass (8 slimes per __m256 vector!)
    //    Gravity + Air Drag + Position Update + Harmonic Jelly Squash Spring
    // ------------------------------------------------------------------
    {
        const __m256 vDt         = _mm256_set1_ps(simDt);
        const __m256 vGrav       = _mm256_set1_ps(-16.5f * simDt);
        const __m256 vDrag       = _mm256_set1_ps(std::max(0.0f, 1.0f - 0.65f * simDt));
        const __m256 vSpringK    = _mm256_set1_ps(-95.0f * simDt);
        const __m256 vSpringDamp = _mm256_set1_ps(-9.5f * simDt);
        const __m256 vSquashMin  = _mm256_set1_ps(-0.38f);
        const __m256 vSquashMax  = _mm256_set1_ps(0.45f);
        const __m256 vZero       = _mm256_setzero_ps();

        u32 i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 px = _mm256_loadu_ps(&world.posX[i]);
            __m256 py = _mm256_loadu_ps(&world.posY[i]);
            __m256 pz = _mm256_loadu_ps(&world.posZ[i]);

            __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(&world.velX[i]), vDrag);
            __m256 vy = _mm256_add_ps(_mm256_loadu_ps(&world.velY[i]), vGrav);
            __m256 vz = _mm256_mul_ps(_mm256_loadu_ps(&world.velZ[i]), vDrag);

            px = _mm256_fmadd_ps(vx, vDt, px);
            py = _mm256_fmadd_ps(vy, vDt, py);
            pz = _mm256_fmadd_ps(vz, vDt, pz);

            __m256 sq  = _mm256_loadu_ps(&world.squash[i]);
            __m256 sqv = _mm256_loadu_ps(&world.squashVel[i]);
            // Harmonic jelly oscillator: sqv += (-95*sq - 9.5*sqv) * dt; sq += sqv * dt
            __m256 acc = _mm256_fmadd_ps(sq, vSpringK, _mm256_mul_ps(sqv, vSpringDamp));
            sqv = _mm256_add_ps(sqv, acc);
            sq  = _mm256_fmadd_ps(sqv, vDt, sq);
            sq  = _mm256_min_ps(vSquashMax, _mm256_max_ps(vSquashMin, sq));

            __m256 ht  = _mm256_sub_ps(_mm256_loadu_ps(&world.hopTimer[i]), vDt);
            __m256 vcd = _mm256_max_ps(vZero, _mm256_sub_ps(_mm256_loadu_ps(&world.vacCooldown[i]), vDt));

            _mm256_storeu_ps(&world.posX[i], px);
            _mm256_storeu_ps(&world.posY[i], py);
            _mm256_storeu_ps(&world.posZ[i], pz);
            _mm256_storeu_ps(&world.velX[i], vx);
            _mm256_storeu_ps(&world.velY[i], vy);
            _mm256_storeu_ps(&world.velZ[i], vz);
            _mm256_storeu_ps(&world.squash[i], sq);
            _mm256_storeu_ps(&world.squashVel[i], sqv);
            _mm256_storeu_ps(&world.hopTimer[i], ht);
            _mm256_storeu_ps(&world.vacCooldown[i], vcd);
        }

        // Scalar tail for remaining < 8 slimes
        const f32 dragScalar = std::max(0.0f, 1.0f - 0.65f * simDt);
        for (; i < n; ++i) {
            world.velX[i] *= dragScalar;
            world.velZ[i] *= dragScalar;
            world.velY[i] -= 16.5f * simDt;

            world.posX[i] += world.velX[i] * simDt;
            world.posY[i] += world.velY[i] * simDt;
            world.posZ[i] += world.velZ[i] * simDt;

            world.squashVel[i] += (-95.0f * world.squash[i] - 9.5f * world.squashVel[i]) * simDt;
            world.squash[i]     = std::clamp(world.squash[i] + world.squashVel[i] * simDt, -0.38f, 0.45f);
            world.hopTimer[i]  -= simDt;
            world.vacCooldown[i] = std::max(0.0f, world.vacCooldown[i] - simDt);
        }
    }

    // ------------------------------------------------------------------
    // 3. Vacpack Cone Suction + Ground Contact + Courtyard Arena Bounds
    // ------------------------------------------------------------------
    const bool      isVaccing = (player.vacMode() == VacMode::Vac);
    const glm::vec3 nozzle    = player.vacNozzlePosition();
    const glm::vec3 camFwd    = player.forwardDir();
    const f32       maxVac2   = PlayerConstants::VAC_MAX_DIST * PlayerConstants::VAC_MAX_DIST;
    const f32       capDist2  = PlayerConstants::VAC_CAPTURE_DIST * PlayerConstants::VAC_CAPTURE_DIST;

    const f32 arenaRadius = 24.0f;

    for (u32 i = 0; i < world.count; ) {
        world.exprId[i] = 0;

        // Vacpack suction check
        if (isVaccing && world.vacCooldown[i] <= 0.0f) {
            const f32 dx = (world.posX[i] - nozzle.x);
            const f32 dy = (world.posY[i] + 0.45f) - nozzle.y;
            const f32 dz = (world.posZ[i] - nozzle.z);
            const f32 d2 = dx * dx + dy * dy + dz * dz;

            if (d2 < capDist2) {
                if (player.tryAddAmmo(world.typeId[i])) {
                    world.removeSwap(i);
                    continue; // Do not increment i; inspect swapped slime
                }
            } else if (d2 < maxVac2) {
                const f32 d   = std::sqrt(d2);
                const f32 inv = 1.0f / d;
                const f32 dotFwd = (dx * camFwd.x + dy * camFwd.y + dz * camFwd.z) * inv;
                if (dotFwd > 0.84f) {
                    const f32 tNorm    = 1.0f - (d / PlayerConstants::VAC_MAX_DIST);
                    const f32 pull     = (PlayerConstants::VAC_MIN_SPRING + tNorm * PlayerConstants::VAC_MAX_SPRING) * 2.2f * simDt;
                    world.velX[i]     += (-dx * inv) * pull;
                    world.velY[i]     += (-dy * inv) * pull + 16.5f * simDt * 0.85f;
                    world.velZ[i]     += (-dz * inv) * pull;
                    world.squashVel[i] += 1.2f * simDt;
                    world.exprId[i]    = 1; // Elated/Awe
                }
            }
        }

        // HeightGrid ground collision & bouncy squash
        f32       groundY = 0.0f;
        glm::vec3 groundN{0.0f, 1.0f, 0.0f};
        ground.sample(world.posX[i], world.posZ[i], groundY, groundN);

        if (world.posY[i] <= groundY) {
            const f32 impactVy = world.velY[i];
            world.posY[i] = groundY;

            if (impactVy < -1.8f) {
                world.velY[i]      = -impactVy * 0.42f;
                world.squashVel[i] -= std::min(6.5f, (-impactVy) * 0.65f);
            } else {
                world.velY[i] = 0.0f;
                world.velX[i] *= std::max(0.0f, 1.0f - 4.0f * simDt);
                world.velZ[i] *= std::max(0.0f, 1.0f - 4.0f * simDt);

                // Cute autonomous slime hop!
                if (world.hopTimer[i] <= 0.0f) {
                    const u32 seed  = i * 747796405u + static_cast<u32>(world.posX[i] * 100.0f) + 2891336453u;
                    const f32 angle = fastHash01(seed) * 6.2831853f;
                    const f32 hopSpd = 1.8f + fastHash01(seed ^ 0x9e3779b9u) * 2.2f;
                    world.velX[i]      += std::sin(angle) * hopSpd;
                    world.velZ[i]      += std::cos(angle) * hopSpd;
                    world.velY[i]       = 4.2f + fastHash01(seed ^ 0x85ebca6bu) * 2.4f;
                    world.squashVel[i] += 3.8f;
                    world.hopTimer[i]   = 0.9f + fastHash01(seed ^ 0xc2b2ae35u) * 2.5f;
                    world.yaw[i]        = std::atan2(-world.velX[i], -world.velZ[i]);
                }
            }
        }

        // Soft courtyard perimeter bounce so 5,000 slimes stay bouncing inside the Ranch courtyard
        const f32 relX = world.posX[i] - courtyardCenter.x;
        const f32 relZ = world.posZ[i] - courtyardCenter.z;
        const f32 distXZ2 = relX * relX + relZ * relZ;
        if (distXZ2 > arenaRadius * arenaRadius) {
            const f32 distXZ = std::sqrt(distXZ2);
            const f32 nx = relX / distXZ;
            const f32 nz = relZ / distXZ;
            world.posX[i] = courtyardCenter.x + nx * arenaRadius;
            world.posZ[i] = courtyardCenter.z + nz * arenaRadius;
            const f32 vn  = world.velX[i] * nx + world.velZ[i] * nz;
            if (vn > 0.0f) {
                world.velX[i] -= 1.6f * vn * nx;
                world.velZ[i] -= 1.6f * vn * nz;
                world.yaw[i]   = std::atan2(-world.velX[i], -world.velZ[i]);
            }
        }

        // Face velocity direction smoothly while moving
        const f32 hSpeed2 = world.velX[i] * world.velX[i] + world.velZ[i] * world.velZ[i];
        if (hSpeed2 > 0.25f) {
            world.yaw[i] = std::atan2(-world.velX[i], -world.velZ[i]);
        }

        ++i;
    }

    // ------------------------------------------------------------------
    // 4. Arena-backed Spatial Hashing O(N) Slime-Slime Elastic Collisions
    // ------------------------------------------------------------------
    const u32 finalCount = world.count;
    if (finalCount < 2) return;

    i32* head = scratchArena.alloc<i32>(HASH_BUCKETS, false);
    i32* next = scratchArena.alloc<i32>(finalCount, false);
    std::memset(head, 0xFF, HASH_BUCKETS * sizeof(i32)); // Fill with -1

    constexpr f32 invCell = 1.0f / CELL_SIZE;

    for (u32 i = 0; i < finalCount; ++i) {
        const i32 cx = static_cast<i32>(std::floor(world.posX[i] * invCell));
        const i32 cy = static_cast<i32>(std::floor(world.posY[i] * invCell));
        const i32 cz = static_cast<i32>(std::floor(world.posZ[i] * invCell));
        const u32 h  = hashCell(cx, cy, cz);
        next[i] = head[h];
        head[h] = static_cast<i32>(i);
    }

    for (u32 i = 0; i < finalCount; ++i) {
        const f32 px = world.posX[i];
        const f32 py = world.posY[i];
        const f32 pz = world.posZ[i];
        const f32 ri = world.radius[i];

        const i32 cx = static_cast<i32>(std::floor(px * invCell));
        const i32 cy = static_cast<i32>(std::floor(py * invCell));
        const i32 cz = static_cast<i32>(std::floor(pz * invCell));

        for (i32 dz = -1; dz <= 1; ++dz) {
            for (i32 dy = -1; dy <= 1; ++dy) {
                for (i32 dx = -1; dx <= 1; ++dx) {
                    const u32 h = hashCell(cx + dx, cy + dy, cz + dz);
                    for (i32 jIdx = head[h]; jIdx != -1; jIdx = next[jIdx]) {
                        const u32 j = static_cast<u32>(jIdx);
                        if (j <= i) continue;

                        const f32 rx = world.posX[j] - px;
                        const f32 ry = world.posY[j] - py;
                        const f32 rz = world.posZ[j] - pz;
                        const f32 minDist = ri + world.radius[j];
                        const f32 d2 = rx * rx + ry * ry + rz * rz;

                        if (d2 < minDist * minDist && d2 > 1e-6f) {
                            const f32 d   = std::sqrt(d2);
                            const f32 inv = 1.0f / d;
                            const f32 nx  = rx * inv;
                            const f32 ny  = ry * inv;
                            const f32 nz  = rz * inv;
                            const f32 pen = (minDist - d) * 0.5f;

                            world.posX[i] -= nx * pen;
                            world.posY[i] -= ny * pen;
                            world.posZ[i] -= nz * pen;
                            world.posX[j] += nx * pen;
                            world.posY[j] += ny * pen;
                            world.posZ[j] += nz * pen;

                            const f32 rvx = world.velX[j] - world.velX[i];
                            const f32 rvy = world.velY[j] - world.velY[i];
                            const f32 rvz = world.velZ[j] - world.velZ[i];
                            const f32 vn  = rvx * nx + rvy * ny + rvz * nz;

                            if (vn < 0.0f) {
                                const f32 imp = -0.68f * vn;
                                world.velX[i] -= nx * imp;
                                world.velY[i] -= ny * imp;
                                world.velZ[i] -= nz * imp;
                                world.velX[j] += nx * imp;
                                world.velY[j] += ny * imp;
                                world.velZ[j] += nz * imp;

                                const f32 sqImp = std::min(2.0f, -vn * 0.25f);
                                world.squashVel[i] -= sqImp;
                                world.squashVel[j] -= sqImp;
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace slime
