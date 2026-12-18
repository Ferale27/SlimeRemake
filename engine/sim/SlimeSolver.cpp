#include "sim/SlimeECS.hpp"
#include "core/Log.hpp"
#include "gameplay/PlayerController.hpp"
#include "physics/PhysicsWorld.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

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

inline f32 fastHash01(u32 seed) noexcept {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return static_cast<f32>(seed & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline f32 fastAtan2(f32 y, f32 x) noexcept {
    constexpr f32 PI     = 3.14159265f;
    constexpr f32 HALFPI = 1.57079633f;
    const f32 ax = std::abs(x);
    const f32 ay = std::abs(y);
    const f32 mn = std::min(ax, ay);
    const f32 mx = std::max(ax, ay);
    if (mx < 1e-7f) return 0.0f;
    const f32 a  = mn / mx;
    const f32 s  = a * a;
    f32 r = ((-0.0464964749f * s + 0.15931422f) * s - 0.327622764f) * s * a + a;
    if (ay > ax) r = HALFPI - r;
    if (x < 0.0f) r = PI - r;
    if (y < 0.0f) r = -r;
    return r;
}

// Fast unit quaternion vector rotation: q * v * q^-1 (q = (x,y,z,w))
inline glm::vec3 quatRotate(f32 qx, f32 qy, f32 qz, f32 qw, const glm::vec3& v) noexcept {
    const f32 tx = 2.0f * (qy * v.z - qz * v.y);
    const f32 ty = 2.0f * (qz * v.x - qx * v.z);
    const f32 tz = 2.0f * (qx * v.y - qy * v.x);
    return {
        v.x + qw * tx + (qy * tz - qz * ty),
        v.y + qw * ty + (qz * tx - qx * tz),
        v.z + qw * tz + (qx * ty - qy * tx),
    };
}

// Fast inverse unit quaternion vector rotation: q^-1 * v * q
inline glm::vec3 quatRotateInv(f32 qx, f32 qy, f32 qz, f32 qw, const glm::vec3& v) noexcept {
    return quatRotate(-qx, -qy, -qz, qw, v);
}

// Rodrigues rotation of vector v around unit axis k by angle (radians)
inline glm::vec3 rotateAroundAxis(const glm::vec3& v, const glm::vec3& k, f32 angleRad) noexcept {
    const f32 c = std::cos(angleRad);
    const f32 s = std::sin(angleRad);
    const f32 kdotv = k.x * v.x + k.y * v.y + k.z * v.z;
    return {
        v.x * c + (k.y * v.z - k.z * v.y) * s + k.x * kdotv * (1.0f - c),
        v.y * c + (k.z * v.x - k.x * v.z) * s + k.y * kdotv * (1.0f - c),
        v.z * c + (k.x * v.y - k.y * v.x) * s + k.z * kdotv * (1.0f - c),
    };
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

    res      = hdr.res;
    minX     = hdr.minX;
    maxX     = hdr.maxX;
    minZ     = hdr.minZ;
    maxZ     = hdr.maxZ;
    maxCoord = static_cast<f32>(res - 1u);
    invSpanX = maxCoord / std::max(maxX - minX, 1e-5f);
    invSpanZ = maxCoord / std::max(maxZ - minZ, 1e-5f);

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

    const f32 u = std::clamp((x - minX) * invSpanX, 0.0f, maxCoord);
    const f32 v = std::clamp((z - minZ) * invSpanZ, 0.0f, maxCoord);

    const u32 ix0 = std::min(static_cast<u32>(u), res - 2u);
    const u32 iz0 = std::min(static_cast<u32>(v), res - 2u);
    const f32 fx  = u - static_cast<f32>(ix0);
    const f32 fz  = v - static_cast<f32>(iz0);

    const u32 idx00 = iz0 * res + ix0;
    const u32 idx01 = idx00 + res;

    const f32 h00 = heights[idx00];
    const f32 h10 = heights[idx00 + 1u];
    const f32 h01 = heights[idx01];
    const f32 h11 = heights[idx01 + 1u];

    const f32 h0 = h00 + (h10 - h00) * fx;
    const f32 h1 = h01 + (h11 - h01) * fx;
    outHeight = h0 + (h1 - h0) * fz;

    const u32 nIdx = idx00 * 3u;
    outNormal = {normals[nIdx + 0], normals[nIdx + 1], normals[nIdx + 2]};
}

f32 HeightGrid::sampleHeightOnly(f32 x, f32 z) const noexcept {
    u32 unusedCell = 0;
    return sampleHeightWithCell(x, z, unusedCell);
}

f32 HeightGrid::sampleHeightWithCell(f32 x, f32 z, u32& outIdx00) const noexcept {
    if (res < 2 || heights.empty()) {
        outIdx00 = UINT32_MAX;
        return 0.0f;
    }

    const f32 u = std::clamp((x - minX) * invSpanX, 0.0f, maxCoord);
    const f32 v = std::clamp((z - minZ) * invSpanZ, 0.0f, maxCoord);

    const u32 ix0 = std::min(static_cast<u32>(u), res - 2u);
    const u32 iz0 = std::min(static_cast<u32>(v), res - 2u);
    const f32 fx  = u - static_cast<f32>(ix0);
    const f32 fz  = v - static_cast<f32>(iz0);

    const u32 idx00 = iz0 * res + ix0;
    const u32 idx01 = idx00 + res;
    outIdx00 = idx00;

    const f32* h = heights.data();
    const f32 h00 = h[idx00];
    const f32 h10 = h[idx00 + 1u];
    const f32 h01 = h[idx01];
    const f32 h11 = h[idx01 + 1u];

    const f32 h0 = h00 + (h10 - h00) * fx;
    const f32 h1 = h01 + (h11 - h01) * fx;
    return h0 + (h1 - h0) * fz;
}

glm::vec3 HeightGrid::normalAtCell(u32 idx00) const noexcept {
    if (idx00 == UINT32_MAX || normals.empty()) {
        return {0.0f, 1.0f, 0.0f};
    }
    const u32 nIdx = idx00 * 3u;
    return {normals[nIdx + 0], normals[nIdx + 1], normals[nIdx + 2]};
}

bool SlimeWorldSoA::init(ArenaAllocator& permArena) {
    posX            = permArena.alloc<f32>(MAX_SLIMES, true);
    posY            = permArena.alloc<f32>(MAX_SLIMES, true);
    posZ            = permArena.alloc<f32>(MAX_SLIMES, true);
    velX            = permArena.alloc<f32>(MAX_SLIMES, true);
    velY            = permArena.alloc<f32>(MAX_SLIMES, true);
    velZ            = permArena.alloc<f32>(MAX_SLIMES, true);
    quatX           = permArena.alloc<f32>(MAX_SLIMES, true);
    quatY           = permArena.alloc<f32>(MAX_SLIMES, true);
    quatZ           = permArena.alloc<f32>(MAX_SLIMES, true);
    quatW           = permArena.alloc<f32>(MAX_SLIMES, true);
    angVelX         = permArena.alloc<f32>(MAX_SLIMES, true);
    angVelY         = permArena.alloc<f32>(MAX_SLIMES, true);
    angVelZ         = permArena.alloc<f32>(MAX_SLIMES, true);
    prevPosX        = permArena.alloc<f32>(MAX_SLIMES, true);
    prevPosY        = permArena.alloc<f32>(MAX_SLIMES, true);
    prevPosZ        = permArena.alloc<f32>(MAX_SLIMES, true);
    prevQuatX       = permArena.alloc<f32>(MAX_SLIMES, true);
    prevQuatY       = permArena.alloc<f32>(MAX_SLIMES, true);
    prevQuatZ       = permArena.alloc<f32>(MAX_SLIMES, true);
    prevQuatW       = permArena.alloc<f32>(MAX_SLIMES, true);
    renderPosX      = permArena.alloc<f32>(MAX_SLIMES, true);
    renderPosY      = permArena.alloc<f32>(MAX_SLIMES, true);
    renderPosZ      = permArena.alloc<f32>(MAX_SLIMES, true);
    renderQuatX     = permArena.alloc<f32>(MAX_SLIMES, true);
    renderQuatY     = permArena.alloc<f32>(MAX_SLIMES, true);
    renderQuatZ     = permArena.alloc<f32>(MAX_SLIMES, true);
    renderQuatW     = permArena.alloc<f32>(MAX_SLIMES, true);
    radius          = permArena.alloc<f32>(MAX_SLIMES, true);
    modeChangeTimer = permArena.alloc<f32>(MAX_SLIMES, true);
    nextJumpTimer   = permArena.alloc<f32>(MAX_SLIMES, true);
    groundCheckTmr  = permArena.alloc<f32>(MAX_SLIMES, true);
    scootDirX       = permArena.alloc<f32>(MAX_SLIMES, true);
    scootDirZ       = permArena.alloc<f32>(MAX_SLIMES, true);
    vacCooldown     = permArena.alloc<f32>(MAX_SLIMES, true);
    vacAnchorX      = permArena.alloc<f32>(MAX_SLIMES, true);
    vacAnchorY      = permArena.alloc<f32>(MAX_SLIMES, true);
    vacAnchorZ      = permArena.alloc<f32>(MAX_SLIMES, true);
    scaleAnim       = permArena.alloc<f32>(MAX_SLIMES, true);
    vacScaleTimer   = permArena.alloc<f32>(MAX_SLIMES, true);
    rubPosX         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubPosY         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubPosZ         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubVelX         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubVelY         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubVelZ         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubOffX         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubOffY         = permArena.alloc<f32>(MAX_SLIMES, true);
    rubOffZ         = permArena.alloc<f32>(MAX_SLIMES, true);
    idlePhase       = permArena.alloc<f32>(MAX_SLIMES, true);
    moveMode        = permArena.alloc<u8>(MAX_SLIMES, true);
    isGrounded      = permArena.alloc<u8>(MAX_SLIMES, true);
    vacHeld         = permArena.alloc<u8>(MAX_SLIMES, true);
    vacState        = permArena.alloc<u8>(MAX_SLIMES, true);
    typeId          = permArena.alloc<u8>(MAX_SLIMES, true);
    count           = 0;

    return posX && posY && posZ && velX && velY && velZ &&
           quatX && quatY && quatZ && quatW && angVelX && angVelY && angVelZ &&
           prevPosX && prevPosY && prevPosZ && prevQuatX && prevQuatY && prevQuatZ && prevQuatW &&
           renderPosX && renderPosY && renderPosZ && renderQuatX && renderQuatY && renderQuatZ && renderQuatW &&
           radius && modeChangeTimer && nextJumpTimer && groundCheckTmr &&
           scootDirX && scootDirZ && vacCooldown &&
           vacAnchorX && vacAnchorY && vacAnchorZ && scaleAnim && vacScaleTimer &&
           rubPosX && rubPosY && rubPosZ && rubVelX && rubVelY && rubVelZ &&
           rubOffX && rubOffY && rubOffZ && idlePhase &&
           moveMode && isGrounded && vacHeld && vacState && typeId;
}

void SlimeWorldSoA::spawn(
    f32 x, f32 y, f32 z,
    f32 vx, f32 vy, f32 vz,
    f32 r, u8 type, f32 vacCd
) noexcept {
    if (count >= MAX_SLIMES) return;
    const u32 i = count++;
    const f32 initYaw = (vx * vx + vz * vz > 0.05f)
        ? fastAtan2(-vx, -vz)
        : (fastHash01(i * 2654435761u + 97u) * 6.2831853f - 3.14159265f);
    const f32 halfYaw = initYaw * 0.5f;

    posX[i]    = x;
    posY[i]    = y;
    posZ[i]    = z;
    velX[i]    = vx;
    velY[i]    = vy;
    velZ[i]    = vz;
    quatX[i]       = 0.0f;
    quatY[i]       = std::sin(halfYaw);
    quatZ[i]       = 0.0f;
    quatW[i]       = std::cos(halfYaw);
    prevPosX[i]    = x;
    prevPosY[i]    = y;
    prevPosZ[i]    = z;
    prevQuatX[i]   = quatX[i];
    prevQuatY[i]   = quatY[i];
    prevQuatZ[i]   = quatZ[i];
    prevQuatW[i]   = quatW[i];
    renderPosX[i]  = x;
    renderPosY[i]  = y;
    renderPosZ[i]  = z;
    renderQuatX[i] = quatX[i];
    renderQuatY[i] = quatY[i];
    renderQuatZ[i] = quatZ[i];
    renderQuatW[i] = quatW[i];
    angVelX[i]     = 0.0f;
    angVelY[i] = 0.0f;
    angVelZ[i] = 0.0f;
    radius[i]  = r;

    // Pick initial SlimeRandomMove mode using exact MODE_WEIGHTS (0.2 IDLE, 0.3 SCOOT, 0.5 JUMP)
    const f32 rMode = fastHash01(i * 1103515245u + 12345u);
    moveMode[i]        = (rMode < 0.2f) ? 0u : ((rMode < 0.5f) ? 1u : 2u);
    modeChangeTimer[i] = fastHash01(i * 747796405u + 17u) * SlimePhysicsConstants::MODE_CHANGE_LENGTH;
    nextJumpTimer[i]   = fastHash01(i * 2246822519u + 31u) * SlimePhysicsConstants::TIME_BETWEEN_JUMPS;
    groundCheckTmr[i]  = fastHash01(i * 3266489917u + 7u) * SlimePhysicsConstants::GROUND_CHECK_INT;

    const f32 scAngle = fastHash01(i * 668265263u + 53u) * 6.2831853f;
    scootDirX[i]     = std::cos(scAngle);
    scootDirZ[i]     = std::sin(scAngle);
    vacCooldown[i]   = vacCd;
    vacAnchorX[i]    = 0.0f;
    vacAnchorY[i]    = 0.0f;
    vacAnchorZ[i]    = 0.0f;
    scaleAnim[i]     = 1.0f;
    vacScaleTimer[i] = 0.0f;

    // Exact RubberBoneEffect.VertexRubber.Reset():
    //   restSag = -((gravity * 5.0 - damping) * 0.75) = -((0.2*5 - 0.75)*0.75) = -0.1875m
    const f32 restSag = -((SlimePhysicsConstants::RUBBER_GRAVITY * 5.0f - SlimePhysicsConstants::RUBBER_DAMPING) * 0.75f);
    rubPosX[i]   = x;
    rubPosY[i]   = y + restSag;
    rubPosZ[i]   = z;
    rubVelX[i]   = 0.0f;
    rubVelY[i]   = 0.0f;
    rubVelZ[i]   = 0.0f;
    rubOffX[i]   = 0.0f;
    rubOffY[i]   = restSag;
    rubOffZ[i]   = 0.0f;
    idlePhase[i] = fastHash01(i * 1597334677u + 31337u) * 6.2831853f;

    isGrounded[i] = 1u;
    vacHeld[i]    = 0u;
    vacState[i]   = 0u;
    typeId[i]     = type;
}

void SlimeWorldSoA::removeSwap(u32 idx) noexcept {
    if (idx >= count) return;
    const u32 last = count - 1u;
    if (idx != last) {
        posX[idx]            = posX[last];
        posY[idx]            = posY[last];
        posZ[idx]            = posZ[last];
        velX[idx]            = velX[last];
        velY[idx]            = velY[last];
        velZ[idx]            = velZ[last];
        quatX[idx]           = quatX[last];
        quatY[idx]           = quatY[last];
        quatZ[idx]           = quatZ[last];
        quatW[idx]           = quatW[last];
        angVelX[idx]         = angVelX[last];
        angVelY[idx]         = angVelY[last];
        angVelZ[idx]         = angVelZ[last];
        prevPosX[idx]        = prevPosX[last];
        prevPosY[idx]        = prevPosY[last];
        prevPosZ[idx]        = prevPosZ[last];
        prevQuatX[idx]       = prevQuatX[last];
        prevQuatY[idx]       = prevQuatY[last];
        prevQuatZ[idx]       = prevQuatZ[last];
        prevQuatW[idx]       = prevQuatW[last];
        renderPosX[idx]      = renderPosX[last];
        renderPosY[idx]      = renderPosY[last];
        renderPosZ[idx]      = renderPosZ[last];
        renderQuatX[idx]     = renderQuatX[last];
        renderQuatY[idx]     = renderQuatY[last];
        renderQuatZ[idx]     = renderQuatZ[last];
        renderQuatW[idx]     = renderQuatW[last];
        radius[idx]          = radius[last];
        modeChangeTimer[idx] = modeChangeTimer[last];
        nextJumpTimer[idx]   = nextJumpTimer[last];
        groundCheckTmr[idx]  = groundCheckTmr[last];
        scootDirX[idx]       = scootDirX[last];
        scootDirZ[idx]       = scootDirZ[last];
        vacCooldown[idx]     = vacCooldown[last];
        vacAnchorX[idx]      = vacAnchorX[last];
        vacAnchorY[idx]      = vacAnchorY[last];
        vacAnchorZ[idx]      = vacAnchorZ[last];
        scaleAnim[idx]       = scaleAnim[last];
        vacScaleTimer[idx]   = vacScaleTimer[last];
        rubPosX[idx]         = rubPosX[last];
        rubPosY[idx]         = rubPosY[last];
        rubPosZ[idx]         = rubPosZ[last];
        rubVelX[idx]         = rubVelX[last];
        rubVelY[idx]         = rubVelY[last];
        rubVelZ[idx]         = rubVelZ[last];
        rubOffX[idx]         = rubOffX[last];
        rubOffY[idx]         = rubOffY[last];
        rubOffZ[idx]         = rubOffZ[last];
        idlePhase[idx]       = idlePhase[last];
        moveMode[idx]        = moveMode[last];
        isGrounded[idx]      = isGrounded[last];
        vacHeld[idx]         = vacHeld[last];
        vacState[idx]        = vacState[last];
        typeId[idx]          = typeId[last];
    }
    --count;
}

SlimeSolver::SlimeSolver() {
    const u32 hw = std::thread::hardware_concurrency();
    const u32 numWorkers = (hw > 2u) ? std::min(hw - 1u, 7u) : 0u;
    m_workers.reserve(numWorkers);

    for (u32 w = 0; w < numWorkers; ++w) {
        m_workers.emplace_back([this, w, totalThreads = numWorkers + 1u]() {
            u32 localGen = 0;
            for (;;) {
                const std::function<void(u32, u32)>* fn = nullptr;
                u32 count = 0;
                {
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_cvStart.wait(lock, [&]() { return m_stop || m_jobGen != localGen; });
                    if (m_stop) return;
                    localGen = m_jobGen;
                    fn       = m_jobFn;
                    count    = m_jobCount;
                }

                const u32 chunk = (count + totalThreads - 1u) / totalThreads;
                const u32 begin = (w + 1u) * chunk;
                if (begin < count && fn) {
                    const u32 end = std::min(begin + chunk, count);
                    (*fn)(begin, end);
                }

                if (m_activeWorkers.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_cvDone.notify_one();
                }
            }
        });
    }
}

SlimeSolver::~SlimeSolver() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_cvStart.notify_all();
    for (auto& t : m_workers) {
        if (t.joinable()) t.join();
    }
}

void SlimeSolver::runParallel(u32 count, const std::function<void(u32 begin, u32 end)>& fn) {
    if (m_workers.empty() || count < 512u) {
        fn(0u, count);
        return;
    }

    const u32 numWorkers   = static_cast<u32>(m_workers.size());
    const u32 totalThreads = numWorkers + 1u;

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_jobFn    = &fn;
        m_jobCount = count;
        m_activeWorkers.store(numWorkers, std::memory_order_release);
        ++m_jobGen;
    }
    m_cvStart.notify_all();

    const u32 chunk = (count + totalThreads - 1u) / totalThreads;
    const u32 end0  = std::min(chunk, count);
    if (end0 > 0u) {
        fn(0u, end0);
    }

    if (m_activeWorkers.load(std::memory_order_acquire) != 0u) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cvDone.wait(lock, [&]() { return m_activeWorkers.load(std::memory_order_acquire) == 0u; });
    }
}

void SlimeSolver::step(
    SlimeWorldSoA&      world,
    ArenaAllocator&     scratchArena,
    const HeightGrid&   ground,
    PlayerController&   player,
    f32                 dt,
    const glm::vec3&    courtyardCenter,
    const PhysicsWorld* physics
) {
    using C = SlimePhysicsConstants;
    namespace P = PlayerConstants;

    const f32 clampedDt = std::min(dt, C::MAX_ALLOWED_DT);

    // Camera / vacOrigin basis (1:1 SimplePlayer -> FPSCamera -> vac shape)
    const glm::vec3 nozzle    = player.vacNozzlePosition();
    const glm::vec3 camFwd    = player.forwardDir();
    const glm::vec3 camRight  = player.rightDir();
    const glm::vec3 camUp     = player.upDir();
    const glm::vec3 playerVel = player.velocity();
    const glm::vec3 eyePos    = player.eyePosition();

    // Exact WeaponVacuum::EnsureNotShootingIntoRock(startPos, ray, objRad, ref vel)
    auto ensureNotShootingIntoRock = [&](glm::vec3& startCenter, const glm::vec3& rayOrig, const glm::vec3& rayDir, f32 objRad, glm::vec3& vel) {
        if (!physics) return;
        constexpr f32 backDist = 0.5f;
        const glm::vec3 castOrig = rayOrig - rayDir * backDist;
        const glm::vec3 toStart  = startCenter - castOrig;
        const f32 castLen = std::sqrt(toStart.x * toStart.x + toStart.y * toStart.y + toStart.z * toStart.z);
        glm::vec3 hitPt{0.0f}, hitN{0.0f};
        if (castLen > 1e-4f && physics->raycastStatic(castOrig, rayDir, castLen, hitPt, hitN)) {
            startCenter = hitPt - rayDir * objRad;
            const f32 vn = vel.x * hitN.x + vel.y * hitN.y + vel.z * hitN.z;
            vel -= hitN * vn;
        }
    };

    // Exact 6-capsule vacRegion overlap test from level3 SimplePlayer -> vac shape
    // Capsules sit at (-0.10, 0, -0.05) in vac shape space, along camFwd.
    const glm::vec3 coneOrigin = nozzle - camRight * 0.10f - camUp * 0.05f;
    struct VacCap { f32 z0; f32 z1; f32 r; };
    static constexpr VacCap kVacCapsules[6] = {
        {  0.26f,  2.46f, 0.40f }, // Capsule6: c=1.36, h=3.0, r=0.40
        {  2.28f,  3.58f, 0.60f }, // Capsule5: c=2.93, h=2.5, r=0.60
        {  4.23f,  5.43f, 0.90f }, // Capsule4: c=4.83, h=3.0, r=0.90
        {  5.75f,  8.25f, 1.25f }, // Capsule3: c=7.00, h=5.0, r=1.25
        {  9.10f, 10.60f, 1.75f }, // Capsule2: c=9.85, h=5.0, r=1.75
        { 11.65f, 13.15f, 2.25f }, // Capsule1: c=12.40, h=6.0, r=2.25
    };
    auto isInVacRegion = [&](f32 cx, f32 cy, f32 cz, f32 slimeR) noexcept -> bool {
        const f32 rx = cx - coneOrigin.x;
        const f32 ry = cy - coneOrigin.y;
        const f32 rz = cz - coneOrigin.z;
        const f32 tz = rx * camFwd.x + ry * camFwd.y + rz * camFwd.z;
        if (tz < -0.5f || tz > 16.0f) return false;
        const f32 px = rx - camFwd.x * tz;
        const f32 py = ry - camFwd.y * tz;
        const f32 pz = rz - camFwd.z * tz;
        const f32 perpSq = px * px + py * py + pz * pz;
        if (perpSq > 9.0f) return false; // fast reject (> 3.0m lateral)
        for (const auto& cap : kVacCapsules) {
            const f32 clampedZ = std::clamp(tz, cap.z0, cap.z1);
            const f32 dz = tz - clampedZ;
            const f32 sumR = cap.r + slimeR;
            if (perpSq + dz * dz <= sumR * sumR) return true;
        }
        return false;
    };

    // Helper: release a captive/held slime (exact Vacuumable::release() -> PreventCaptureFor(1.0f))
    auto releaseSlime = [&](u32 idx) noexcept {
        if (world.vacState[idx] != 0u) {
            world.vacCooldown[idx] = P::VAC_RELEASE_DELAY;
            world.vacState[idx]    = 0u;
            world.vacHeld[idx]     = 0u;
            world.scaleAnim[idx]   = 1.0f;
            world.vacScaleTimer[idx] = 0.0f;
        }
    };

    // Find currently held slime (if any, vacState == 3)
    u32 heldIdx = UINT32_MAX;
    for (u32 i = 0; i < world.count; ++i) {
        if (world.vacState[i] == 3u) {
            heldIdx = i;
            break;
        }
    }

    // ------------------------------------------------------------------
    // 1. Player Vacpack ExpelHeld / ExpelAmmo / AirBurst (1:1 WeaponVacuum)
    // ------------------------------------------------------------------
    {
        if (heldIdx != UINT32_MAX) {
            glm::vec3 shootOrigin{0.0f}, shootDir{0.0f, 0.0f, 1.0f};
            if (player.consumeShootHeldRequest(shootOrigin, shootDir)) {
                const f32 r = world.radius[heldIdx];
                glm::vec3 startCenter = shootOrigin;
                glm::vec3 vel = shootDir * P::VAC_EJECT_SPEED + playerVel;
                ensureNotShootingIntoRock(startCenter, shootOrigin, shootDir, r, vel);

                world.posX[heldIdx]        = startCenter.x;
                world.posY[heldIdx]        = startCenter.y - r;
                world.posZ[heldIdx]        = startCenter.z;
                world.prevPosX[heldIdx]    = world.posX[heldIdx];
                world.prevPosY[heldIdx]    = world.posY[heldIdx];
                world.prevPosZ[heldIdx]    = world.posZ[heldIdx];
                world.velX[heldIdx]        = vel.x;
                world.velY[heldIdx]        = vel.y;
                world.velZ[heldIdx]        = vel.z;
                world.vacState[heldIdx]    = 0u;
                world.vacHeld[heldIdx]     = 0u;
                world.vacCooldown[heldIdx] = P::VAC_RELEASE_DELAY;
                world.isGrounded[heldIdx]  = 0u;
                heldIdx = UINT32_MAX;
            }
        } else {
            u8 shootType = 0;
            glm::vec3 shootOrigin{0.0f}, shootDir{0.0f, 0.0f, 1.0f};
            if (player.consumeShootRequest(shootType, shootOrigin, shootDir)) {
                const f32 r = C::RADIUS;
                const f32 downOffset = (shootDir.y < 0.0f) ? (-0.5f * shootDir.y) : 0.0f;
                glm::vec3 startCenter = shootOrigin + shootDir * (r * 0.2f + downOffset);
                glm::vec3 vel = shootDir * P::VAC_EJECT_SPEED + playerVel;
                ensureNotShootingIntoRock(startCenter, shootOrigin, shootDir, r, vel);

                const u32 spawnedIdx = world.count;
                world.spawn(
                    startCenter.x, startCenter.y - r, startCenter.z,
                    vel.x, vel.y, vel.z,
                    r, shootType, 0.35f
                );
                if (spawnedIdx < world.count) {
                    // Exact WeaponVacuum.Expel: LookAt player + DOScale from 0.2 -> 1.0 in 0.1s
                    const f32 lookYaw = fastAtan2(-shootDir.x, -shootDir.z);
                    const f32 hy = lookYaw * 0.5f;
                    world.quatX[spawnedIdx]      = 0.0f;
                    world.quatY[spawnedIdx]      = std::sin(hy);
                    world.quatZ[spawnedIdx]      = 0.0f;
                    world.quatW[spawnedIdx]      = std::cos(hy);
                    world.prevQuatX[spawnedIdx]  = world.quatX[spawnedIdx];
                    world.prevQuatY[spawnedIdx]  = world.quatY[spawnedIdx];
                    world.prevQuatZ[spawnedIdx]  = world.quatZ[spawnedIdx];
                    world.prevQuatW[spawnedIdx]  = world.quatW[spawnedIdx];
                    world.isGrounded[spawnedIdx] = 0u;
                    world.scaleAnim[spawnedIdx]  = P::VAC_SHOOT_SCALE_FACTOR;
                    world.vacScaleTimer[spawnedIdx] = P::VAC_SHOOT_SCALE_UP_TIME;
                }
            }
        }

        // Exact WeaponVacuum::AirBurst() + PhysicsUtil::SoftExplosionForce(1200 * mass, vacOrigin, 20, body)
        glm::vec3 burstOrigin{0.0f}, burstDir{0.0f, 0.0f, 1.0f};
        if (player.consumeAirBurstRequest(burstOrigin, burstDir)) {
            const f32 maxR2 = P::VAC_AIRBURST_RADIUS * P::VAC_AIRBURST_RADIUS;
            for (u32 i = 0; i < world.count; ++i) {
                releaseSlime(i);
                const f32 dx = world.posX[i] - burstOrigin.x;
                const f32 dy = (world.posY[i] + world.radius[i]) - burstOrigin.y;
                const f32 dz = world.posZ[i] - burstOrigin.z;
                const f32 d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 1e-4f && d2 < maxR2) {
                    const f32 d   = std::sqrt(d2);
                    const f32 inv = 1.0f / d;
                    const f32 nx  = dx * inv;
                    const f32 ny  = dy * inv;
                    const f32 nz  = dz * inv;
                    if (nx * burstDir.x + ny * burstDir.y + nz * burstDir.z > 0.0f) {
                        const f32 falloff = 1.0f - (std::max(2.0f, d) / P::VAC_AIRBURST_RADIUS);
                        const f32 dv      = (P::VAC_AIRBURST_POWER * C::FIXED_DT) * falloff * falloff;
                        world.velX[i] += nx * dv;
                        world.velY[i] += ny * dv;
                        world.velZ[i] += nz * dv;
                        world.isGrounded[i] = 0u;
                    }
                }
            }
            heldIdx = UINT32_MAX;
        }
    }

    if (world.count == 0) return;

    // ------------------------------------------------------------------
    // 2. 1:1 WeaponVacuum Suction, VacJoint Retraction, Consume & Hold
    // ------------------------------------------------------------------
    if (player.vacMode() == VacMode::Vac) {
        const glm::vec3 prevNozzle = player.prevVacNozzlePosition();
        const bool hasPrevNozzle   = player.hasPrevVacNozzle();

        if (heldIdx != UINT32_MAX) {
            // Exact WeaponVacuum::UpdateHeld() — hold 1 slime at LockPos (1.0m ahead), release others
            for (u32 i = 0; i < world.count; ++i) {
                if (i != heldIdx && world.vacState[i] != 0u) {
                    releaseSlime(i);
                }
            }
            const f32 r = world.radius[heldIdx];
            const glm::vec3 lockPos = nozzle + camFwd * P::VAC_LOCK_DIST;
            world.posX[heldIdx]     = lockPos.x;
            world.posY[heldIdx]     = lockPos.y - r;
            world.posZ[heldIdx]     = lockPos.z;
            world.prevPosX[heldIdx] = world.posX[heldIdx];
            world.prevPosY[heldIdx] = world.posY[heldIdx];
            world.prevPosZ[heldIdx] = world.posZ[heldIdx];
            world.velX[heldIdx]     = playerVel.x;
            world.velY[heldIdx]     = playerVel.y;
            world.velZ[heldIdx]     = playerVel.z;
            world.angVelX[heldIdx]  = 0.0f;
            world.angVelY[heldIdx]  = 0.0f;
            world.angVelZ[heldIdx]  = 0.0f;
            world.vacHeld[heldIdx]  = 1u;
            world.isGrounded[heldIdx] = 0u;
            // Face towards player (LateUpdate LookAt heldFaceTowards)
            const f32 lookYaw = fastAtan2(eyePos.x - lockPos.x, eyePos.z - lockPos.z);
            const f32 hy = lookYaw * 0.5f;
            world.quatX[heldIdx]     = 0.0f;
            world.quatY[heldIdx]     = std::sin(hy);
            world.quatZ[heldIdx]     = 0.0f;
            world.quatW[heldIdx]     = std::cos(hy);
            world.prevQuatX[heldIdx] = world.quatX[heldIdx];
            world.prevQuatY[heldIdx] = world.quatY[heldIdx];
            world.prevQuatZ[heldIdx] = world.quatZ[heldIdx];
            world.prevQuatW[heldIdx] = world.quatW[heldIdx];
        } else {
            // Exact WeaponVacuum::Consume() + ConsumeExistingJointed() + StartConsuming()
            for (u32 i = 0; i < world.count; ) {
                const f32 r  = world.radius[i];
                const f32 cx = world.posX[i];
                const f32 cy = world.posY[i] + r;
                const f32 cz = world.posZ[i];
                u8 st = world.vacState[i];

                // State 2: Consuming (0.2s scale-down 1.0 -> 0.1 into nozzle before TryConsume)
                if (st == 2u) {
                    world.vacScaleTimer[i] -= clampedDt;
                    const f32 tRem = std::max(0.0f, world.vacScaleTimer[i]);
                    const f32 frac = tRem / P::VAC_CONSUME_SCALE_DOWN_TIME;
                    world.scaleAnim[i] = P::VAC_CONSUME_SCALE_FACTOR + (1.0f - P::VAC_CONSUME_SCALE_FACTOR) * frac;

                    // Pull smoothly right into the nozzle center while shrinking
                    const f32 pullAlpha = std::min(1.0f, clampedDt * 18.0f);
                    world.posX[i]     = cx + (nozzle.x - cx) * pullAlpha;
                    world.posY[i]     = (cy + (nozzle.y - cy) * pullAlpha) - r;
                    world.posZ[i]     = cz + (nozzle.z - cz) * pullAlpha;
                    world.prevPosX[i] = world.posX[i];
                    world.prevPosY[i] = world.posY[i];
                    world.prevPosZ[i] = world.posZ[i];
                    world.velX[i] = playerVel.x;
                    world.velY[i] = playerVel.y;
                    world.velZ[i] = playerVel.z;
                    world.vacHeld[i] = 1u;

                    if (world.vacScaleTimer[i] <= 0.0f) {
                        u32 acquiredSlot = 0;
                        if (player.tryAddAmmo(world.typeId[i], &acquiredSlot)) {
                            player.notifyVacAcquired(acquiredSlot);
                            world.removeSwap(i);
                            continue;
                        } else {
                            // Slots filled mid-animation: release cleanly + play VacReject
                            player.notifyVacRejected();
                            releaseSlime(i);
                        }
                    }
                    ++i;
                    continue;
                }

                // State 0: Free -> check 6-capsule vacRegion + vacCooldown + LOS raycast
                if (st == 0u && world.vacCooldown[i] <= 0.0f && isInVacRegion(cx, cy, cz, r)) {
                    const f32 dx = cx - nozzle.x;
                    const f32 dy = cy - nozzle.y;
                    const f32 dz = cz - nozzle.z;
                    const f32 d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= P::VAC_MAX_DIST * P::VAC_MAX_DIST) {
                        bool blocked = false;
                        if (physics && d2 > 0.25f) {
                            const f32 d = std::sqrt(d2);
                            const f32 invD = 1.0f / d;
                            glm::vec3 hitPt{0.0f}, hitN{0.0f};
                            if (physics->raycastStatic(nozzle, {dx * invD, dy * invD, dz * invD}, std::max(0.0f, d - r), hitPt, hitN)) {
                                blocked = true;
                            }
                        }
                        if (!blocked) {
                            // Exact WeaponVacuum::CreateJoint() — store anchor in vacOrigin local basis
                            world.vacAnchorX[i] = dx * camRight.x + dy * camRight.y + dz * camRight.z;
                            world.vacAnchorY[i] = dx * camUp.x    + dy * camUp.y    + dz * camUp.z;
                            world.vacAnchorZ[i] = dx * camFwd.x   + dy * camFwd.y   + dz * camFwd.z;
                            world.vacState[i]   = 1u;
                            world.vacHeld[i]    = 1u;
                            st = 1u;
                        }
                    }
                }

                // State 1: Captive -> exact 1:1 WeaponVacuum::ConsumeExistingJointed()
                if (st == 1u) {
                    const f32 ax = world.vacAnchorX[i];
                    const f32 ay = world.vacAnchorY[i];
                    const f32 az = world.vacAnchorZ[i];
                    const f32 anchorDist = std::sqrt(ax * ax + ay * ay + az * az);

                    f32 playerMoved = 0.0f;
                    if (hasPrevNozzle) {
                        const f32 awx = nozzle.x + camRight.x * ax + camUp.x * ay + camFwd.x * az;
                        const f32 awy = nozzle.y + camRight.y * ax + camUp.y * ay + camFwd.y * az;
                        const f32 awz = nozzle.z + camRight.z * ax + camUp.z * ay + camFwd.z * az;
                        const f32 pdx = awx - prevNozzle.x;
                        const f32 pdy = awy - prevNozzle.y;
                        const f32 pdz = awz - prevNozzle.z;
                        playerMoved = std::sqrt(pdx * pdx + pdy * pdy + pdz * pdz) - anchorDist;
                    }

                    const f32 frac       = std::clamp(anchorDist / P::VAC_MAX_DIST, 0.0f, 1.0f);
                    const f32 jointSpeed = P::VAC_MAX_JOINT_SPEED + (P::VAC_MIN_JOINT_SPEED - P::VAC_MAX_JOINT_SPEED) * frac;
                    const f32 newDist    = std::max(0.0f, anchorDist - jointSpeed * clampedDt - playerMoved);
                    if (anchorDist > 1e-5f) {
                        const f32 s = newDist / anchorDist;
                        world.vacAnchorX[i] = ax * s;
                        world.vacAnchorY[i] = ay * s;
                        world.vacAnchorZ[i] = az * s;
                    }

                    world.vacHeld[i] = 1u;

                    // Check captureDist (1.0m from vacOrigin)
                    const f32 dx = cx - nozzle.x;
                    const f32 dy = cy - nozzle.y;
                    const f32 dz = cz - nozzle.z;
                    const f32 d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < P::VAC_CAPTURE_DIST * P::VAC_CAPTURE_DIST) {
                        if (player.hasAmmoSpace(world.typeId[i])) {
                            // StartConsuming: 0.2s scale-down 1.0 -> 0.1
                            world.vacState[i]      = 2u;
                            world.vacScaleTimer[i] = P::VAC_CONSUME_SCALE_DOWN_TIME;
                        } else if (heldIdx == UINT32_MAX) {
                            // Full ammo slots -> hold slime on LockPos (1:1 WeaponVacuum hold)
                            world.vacState[i] = 3u;
                            heldIdx = i;
                            player.notifyVacHeld();
                        }
                    } else if (d2 > (P::VAC_MAX_DIST + 2.0f) * (P::VAC_MAX_DIST + 2.0f)) {
                        releaseSlime(i);
                    }
                }
                ++i;
            }
        }
    } else {
        // Exact WeaponVacuum::ClearVac() — release all captive/held/consuming slimes
        for (u32 i = 0; i < world.count; ++i) {
            if (world.vacState[i] != 0u) {
                releaseSlime(i);
            }
        }
    }

    // Exact WeaponVacuum::UpdateCrosshair() + holding flag for HUD & Vacpack Animator
    bool pointedAtAny = (heldIdx != UINT32_MAX);
    if (!pointedAtAny) {
        for (u32 i = 0; i < world.count; ++i) {
            const f32 r = world.radius[i];
            if (isInVacRegion(world.posX[i], world.posY[i] + r, world.posZ[i], r)) {
                pointedAtAny = true;
                break;
            }
        }
    }
    player.setPointedAtVaccable(pointedAtAny);
    player.setHoldingSlime(heldIdx != UINT32_MAX);

    // Update shoot scale-up tween (0.2 -> 1.0 over 0.1s) for free slimes
    for (u32 i = 0; i < world.count; ++i) {
        if (world.vacState[i] == 0u && world.vacScaleTimer[i] > 0.0f) {
            world.vacScaleTimer[i] = std::max(0.0f, world.vacScaleTimer[i] - clampedDt);
            const f32 frac = 1.0f - (world.vacScaleTimer[i] / P::VAC_SHOOT_SCALE_UP_TIME);
            world.scaleAnim[i] = P::VAC_SHOOT_SCALE_FACTOR + (1.0f - P::VAC_SHOOT_SCALE_FACTOR) * frac;
        }
    }

    const u32 n = world.count;
    if (n == 0) return;

    // ------------------------------------------------------------------
    // 3. Exact 1:1 Unity 40 Hz FixedUpdate Loop (Fixed Timestep = 0.025s)
    //    - Gravity (-9.81) + PhysX Drag (0.2) & AngularDrag (0.5)
    //    - KeepUpright (stability=0.7, speed=4.0, momentum=8.0)
    //    - SlimeSubbehaviourPlexer Ground Check (every 0.25s, factor=1.3)
    //    - SlimeRandomMove (IDLE=0.2, SCOOT=0.3, JUMP=0.5, 10s cycle)
    //    - 3D Sphere Ground Contact (e=0.30 above 2 m/s, Coulomb rolling friction mu=0.8)
    //    - L1-Cache Contiguous 2D-Row Spatial Grid Slime-vs-Slime Collisions (e=0.60 above 2 m/s)
    // ------------------------------------------------------------------
    m_fixedAccum = std::min(m_fixedAccum + clampedDt, C::MAX_ALLOWED_DT);

    constexpr f32 fdt             = C::FIXED_DT;
    constexpr f32 invMass         = 1.0f / C::MASS;
    constexpr f32 invInertia      = 1.0f / C::INERTIA;
    constexpr f32 linDragFactor   = 1.0f - C::LINEAR_DRAG * fdt;
    constexpr f32 angDragFactor   = 1.0f - C::ANGULAR_DRAG * fdt;
    constexpr f32 uprightRadScale = C::UPRIGHT_STABILITY / C::UPRIGHT_SPEED; // 0.7 / 4.0 = 0.175 s
    constexpr f32 arenaRadius     = 24.0f;
    constexpr f32 arenaRadiusSq   = arenaRadius * arenaRadius;
    constexpr f32 TWO_PI          = 6.28318530718f;

    while (m_fixedAccum >= fdt) {
        m_fixedAccum -= fdt;
        m_fixedTime  += fdt;
        ++m_rngStep;

        const f32 scootCycle = std::sin(m_fixedTime * TWO_PI) + 1.0f; // Exact SlimeRandomMove.ScootCycleSpeed()
        const u32 stepSeed   = m_rngStep * 2654435761u;

        // Pass 3a: Parallel prev-snapshot + 3D RigidBody + KeepUpright + SlimeRandomMove + Ground Contact
        runParallel(n, [&](u32 begin, u32 end) {
            for (u32 i = begin; i < end; ++i) {
                f32 px = world.posX[i];
                f32 py = world.posY[i];
                f32 pz = world.posZ[i];
                f32 vx = world.velX[i];
                f32 vy = world.velY[i];
                f32 vz = world.velZ[i];
                f32 qx = world.quatX[i];
                f32 qy = world.quatY[i];
                f32 qz = world.quatZ[i];
                f32 qw = world.quatW[i];
                f32 wx = world.angVelX[i];
                f32 wy = world.angVelY[i];
                f32 wz = world.angVelZ[i];
                const f32 r = world.radius[i];

                // Snapshot previous fixed-step transforms in parallel while already in registers
                world.prevPosX[i]  = px;
                world.prevPosY[i]  = py;
                world.prevPosZ[i]  = pz;
                world.prevQuatX[i] = qx;
                world.prevQuatY[i] = qy;
                world.prevQuatZ[i] = qz;
                world.prevQuatW[i] = qw;

                world.vacCooldown[i] = std::max(0.0f, world.vacCooldown[i] - fdt);

                const u8 vState = world.vacState[i];
                if (vState >= 2u) {
                    // Consuming (2) or Held on LockPos (3): kinematically driven by Vacpack
                    continue;
                }

                // 1) Gravity + Linear & Angular Drag (Unity PhysX)
                //    Exact Vacuumable::SetCaptive(): useGravity = false while captive in VacJoint!
                if (vState == 0u) {
                    vy += C::GRAVITY_Y * fdt;
                } else {
                    // Exact 1:1 PhysX SpringJoint (level3 VacJoint: spring=50..200, damper=20, tol=0.025, breakForce=150)
                    // Pure 1D radial spring-damper along u = normalize(anchorWorld - slimeCenter), zero artificial tangential damping.
                    const f32 ax = world.vacAnchorX[i];
                    const f32 ay = world.vacAnchorY[i];
                    const f32 az = world.vacAnchorZ[i];
                    const f32 anchorDist = std::sqrt(ax * ax + ay * ay + az * az);
                    const f32 frac       = std::clamp(anchorDist / P::VAC_MAX_DIST, 0.0f, 1.0f);
                    const f32 springK    = P::VAC_MAX_SPRING + (P::VAC_MIN_SPRING - P::VAC_MAX_SPRING) * frac;
                    const f32 damperC    = P::VAC_SPRING_DAMPER;

                    const f32 awx = nozzle.x + camRight.x * ax + camUp.x * ay + camFwd.x * az;
                    const f32 awy = nozzle.y + camRight.y * ax + camUp.y * ay + camFwd.y * az;
                    const f32 awz = nozzle.z + camRight.z * ax + camUp.z * ay + camFwd.z * az;

                    const f32 dx = awx - px;
                    const f32 dy = awy - (py + r);
                    const f32 dz = awz - pz;
                    const f32 dLenSq = dx * dx + dy * dy + dz * dz;

                    if (dLenSq > P::VAC_JOINT_TOLERANCE * P::VAC_JOINT_TOLERANCE) {
                        const f32 dLen   = std::sqrt(dLenSq);
                        const f32 invD   = 1.0f / dLen;
                        const f32 ux     = dx * invD;
                        const f32 uy     = dy * invD;
                        const f32 uz     = dz * invD;
                        const f32 rvRad  = (playerVel.x - vx) * ux + (playerVel.y - vy) * uy + (playerVel.z - vz) * uz;
                        const f32 stretch = dLen - P::VAC_JOINT_TOLERANCE;

                        // Implicit 1D radial spring-damper (exact PhysX PxDistanceJoint)
                        const f32 denom     = C::MASS + fdt * damperC + fdt * fdt * springK;
                        const f32 dvRad     = (fdt * springK * stretch + fdt * damperC * rvRad) / denom;
                        const f32 effForce  = std::abs(dvRad * C::MASS / fdt);

                        if (effForce > P::VAC_JOINT_BREAK_FORCE) {
                            // Exact VacJointBreaker::OnJointBreak() -> release() + vel *= 0.5f
                            world.vacState[i]    = 0u;
                            world.vacHeld[i]     = 0u;
                            world.vacCooldown[i] = P::VAC_RELEASE_DELAY;
                            vx *= P::VAC_FLING_REDUCTION;
                            vy *= P::VAC_FLING_REDUCTION;
                            vz *= P::VAC_FLING_REDUCTION;
                        } else {
                            vx += ux * dvRad;
                            vy += uy * dvRad;
                            vz += uz * dvRad;
                        }
                    }
                }

                vx *= linDragFactor;
                vy *= linDragFactor;
                vz *= linDragFactor;
                wx *= angDragFactor;
                wy *= angDragFactor;
                wz *= angDragFactor;

                // 2) KeepUpright.DoUpright(Vector3.up) — 1:1 IL
                const glm::vec3 bodyUp  = quatRotate(qx, qy, qz, qw, {0.0f, 1.0f, 0.0f});
                const glm::vec3 bodyFwd = quatRotate(qx, qy, qz, qw, {0.0f, 0.0f, -1.0f});
                const f32 wMag = std::sqrt(wx * wx + wy * wy + wz * wz);
                glm::vec3 predUp = bodyUp;
                if (wMag > 1e-5f) {
                    const f32 invW = 1.0f / wMag;
                    predUp = rotateAroundAxis(bodyUp, {wx * invW, wy * invW, wz * invW}, wMag * uprightRadScale);
                }
                // cross(predUp, (0, 1, 0)) = (-predUp.z, 0, predUp.x)
                const f32 upTorqueScale = C::UPRIGHT_MOMENTUM * invInertia * fdt;
                wx += (-predUp.z) * upTorqueScale;
                wz += ( predUp.x) * upTorqueScale;

                // 2b) WeaponVacuum::RotateTowards(heldFaceTowards, facingSpeed = 10.0) while captive
                if (vState == 1u) {
                    const f32 tdx = eyePos.x - px;
                    const f32 tdy = eyePos.y - (py + r);
                    const f32 tdz = eyePos.z - pz;
                    const f32 td2 = tdx * tdx + tdy * tdy + tdz * tdz;
                    if (td2 > 1e-4f) {
                        const f32 invTd = 1.0f / std::sqrt(td2);
                        const glm::vec3 dirToEye{tdx * invTd, tdy * invTd, tdz * invTd};
                        glm::vec3 predFwd = bodyFwd;
                        if (wMag > 1e-5f) {
                            const f32 invW = 1.0f / wMag;
                            predFwd = rotateAroundAxis(bodyFwd, {wx * invW, wy * invW, wz * invW}, wMag / P::VAC_FACING_SPEED);
                        }
                        const f32 faceScale = (P::VAC_FACING_SPEED * P::VAC_FACING_SPEED * 0.05f) * invInertia * fdt;
                        wx += (predFwd.y * dirToEye.z - predFwd.z * dirToEye.y) * faceScale;
                        wy += (predFwd.z * dirToEye.x - predFwd.x * dirToEye.z) * faceScale;
                        wz += (predFwd.x * dirToEye.y - predFwd.y * dirToEye.x) * faceScale;
                    }
                }

                // 3) Ground check (SlimeSubbehaviourPlexer: distToGround = 1.3 * r, never stay grounded while rising!)
                const f32 gYPre = ground.sampleHeightOnly(px, pz);
                const f32 distAbovePre = py - gYPre;
                f32 gTmr = world.groundCheckTmr[i] - fdt;
                if (distAbovePre > (C::GROUNDING_FACTOR - 1.0f) * r || vy > 1.2f) {
                    world.isGrounded[i] = 0u;
                } else if (gTmr <= 0.0f) {
                    gTmr = C::GROUND_CHECK_INT;
                    world.isGrounded[i] = 1u;
                }
                world.groundCheckTmr[i] = gTmr;

                // 4) SlimeRandomMove.Action() — 1:1 IL (with safe horizontal scoot projection & anti-launch)
                world.modeChangeTimer[i] -= fdt;
                world.nextJumpTimer[i]   -= fdt;

                if (world.isGrounded[i] != 0u && world.vacHeld[i] == 0u) {
                    if (world.modeChangeTimer[i] <= 0.0f) {
                        const u32 s0 = stepSeed ^ (i * 747796405u + 2891336453u);
                        const f32 rm = fastHash01(s0);
                        world.moveMode[i]        = (rm < 0.2f) ? 0u : ((rm < 0.5f) ? 1u : 2u);
                        world.modeChangeTimer[i] = C::MODE_CHANGE_LENGTH;

                        const f32 fwdAng  = fastAtan2(bodyFwd.z, bodyFwd.x);
                        const f32 dAng    = (fastHash01(s0 ^ 0x9e3779b9u) - 0.5f); // [-0.5, +0.5] rad
                        const f32 newAng  = fwdAng + dAng;
                        world.scootDirX[i] = std::cos(newAng);
                        world.scootDirZ[i] = std::sin(newAng);
                    }

                    const u8 mode = world.moveMode[i];
                    if (mode == 2u) {
                        // Mode.JUMP: every 1.0s if |vel|^2 <= 25.0
                        const f32 vSq = vx * vx + vy * vy + vz * vz;
                        if (world.nextJumpTimer[i] <= 0.0f && vSq <= C::SQR_MAX_VEL_BOUNCE) {
                            const u32 sj = stepSeed ^ (i * 2246822519u + 3266489917u);
                            constexpr f32 halfJ = 0.5f * C::MAX_JUMP; // 3.0 m/s
                            vx += (fastHash01(sj) * 2.0f - 1.0f) * halfJ;
                            vy += C::VERTICAL_FACTOR * (halfJ + fastHash01(sj ^ 0x85ebca6bu) * halfJ);
                            vz += (fastHash01(sj ^ 0xc2b2ae35u) * 2.0f - 1.0f) * halfJ;
                            world.nextJumpTimer[i] = C::TIME_BETWEEN_JUMPS;
                            world.isGrounded[i]    = 0u;
                            m_slimeBounced.store(true, std::memory_order_relaxed);
                        }
                    } else if (mode == 1u) {
                        // Mode.SCOOT: RotateTowards(scootDir, 1, 1) + rhythmic 1 Hz scoot along horizontal forward
                        const glm::vec3 scootDir{world.scootDirX[i], 0.0f, world.scootDirZ[i]};
                        glm::vec3 predFwd = bodyFwd;
                        if (wMag > 1e-5f) {
                            const f32 invW = 1.0f / wMag;
                            predFwd = rotateAroundAxis(bodyFwd, {wx * invW, wy * invW, wz * invW}, wMag * 0.1f);
                        }
                        // cross(predFwd, scootDir) * (facingSpeed^2 * mass)
                        const f32 rotScale = C::MASS * invInertia * fdt;
                        wx += (predFwd.y * scootDir.z - predFwd.z * scootDir.y) * rotScale;
                        wy += (predFwd.z * scootDir.x - predFwd.x * scootDir.z) * rotScale;
                        wz += (predFwd.x * scootDir.y - predFwd.y * scootDir.x) * rotScale;

                        // Project forward onto horizontal ground plane so a pitched slime NEVER rockets upward!
                        f32 fxH = bodyFwd.x;
                        f32 fzH = bodyFwd.z;
                        const f32 fH2 = fxH * fxH + fzH * fzH;
                        if (fH2 > 1e-4f) {
                            const f32 invFH = 1.0f / std::sqrt(fH2);
                            fxH *= invFH;
                            fzH *= invFH;
                        } else {
                            fxH = scootDir.x;
                            fzH = scootDir.z;
                        }

                        // Authentic rhythmic inchworm scoot: cap horizontal speed so scoot pauses cleanly on troughs
                        const f32 fwdSpeed = vx * fxH + vz * fzH;
                        if (fwdSpeed < 2.6f) {
                            const f32 dvTotal = (150.0f * C::SCOOT_SPEED_FACTOR + 270.0f) * fdt * fdt * scootCycle * 0.85f;
                            vx += fxH * dvTotal;
                            vz += fzH * dvTotal;
                        }

                        // Rocking torque from F_bot applied at bottom (0, -r, 0): cross((0, -r, 0), F_bot)
                        const f32 fBotMag  = 270.0f * C::MASS * fdt * scootCycle;
                        const f32 fBotScl  = fBotMag * invInertia * fdt;
                        wx += (-r * fzH) * fBotScl;
                        wz += ( r * fxH) * fBotScl;
                    }
                }

                // 5) Integrate 3D Position & Unit Quaternion
                const f32 prevPx = px;
                const f32 prevPz = pz;
                px += vx * fdt;
                py += vy * fdt;
                pz += vz * fdt;

                const f32 hdt = 0.5f * fdt;
                const f32 dqx = hdt * ( wx * qw + wy * qz - wz * qy);
                const f32 dqy = hdt * (-wx * qz + wy * qw + wz * qx);
                const f32 dqz = hdt * ( wx * qy - wy * qx + wz * qw);
                const f32 dqw = hdt * (-wx * qx - wy * qy - wz * qz);
                qx += dqx; qy += dqy; qz += dqz; qw += dqw;
                const f32 qLen2 = qx * qx + qy * qy + qz * qz + qw * qw;
                if (qLen2 > 1e-8f) {
                    const f32 invQ = 1.0f / std::sqrt(qLen2);
                    qx *= invQ; qy *= invQ; qz *= invQ; qw *= invQ;
                } else {
                    qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
                }

                // 6) PhysX SphereCollider Ground & Wall Contact (NEVER teleport vertically across walls/steps!)
                u32 gCellIdx = UINT32_MAX;
                f32 gYPost = ground.sampleHeightWithCell(px, pz, gCellIdx);
                constexpr f32 MAX_STEP_UP = 0.35f;
                if (gYPost > py + MAX_STEP_UP) {
                    // Hit a vertical step/wall/ledge -> bounce horizontally instead of shooting upward!
                    const f32 hxP = ground.sampleHeightOnly(px + 0.45f, pz);
                    const f32 hxM = ground.sampleHeightOnly(px - 0.45f, pz);
                    const f32 hzP = ground.sampleHeightOnly(px, pz + 0.45f);
                    const f32 hzM = ground.sampleHeightOnly(px, pz - 0.45f);
                    f32 wnx = -(hxP - hxM);
                    f32 wnz = -(hzP - hzM);
                    const f32 wnLen = std::sqrt(wnx * wnx + wnz * wnz);
                    if (wnLen > 1e-4f) {
                        wnx /= wnLen;
                        wnz /= wnLen;
                    } else {
                        const f32 dxB = prevPx - px;
                        const f32 dzB = prevPz - pz;
                        const f32 dBLen = std::sqrt(dxB * dxB + dzB * dzB);
                        if (dBLen > 1e-5f) { wnx = dxB / dBLen; wnz = dzB / dBLen; }
                        else               { wnx = 0.0f; wnz = 1.0f; }
                    }
                    px = prevPx;
                    pz = prevPz;
                    const f32 vWall = vx * wnx + vz * wnz;
                    if (vWall < 0.0f) {
                        const f32 eWall = (-vWall > C::BOUNCE_THRESHOLD) ? C::BOUNCINESS_GROUND : 0.0f;
                        vx -= (1.0f + eWall) * vWall * wnx;
                        vz -= (1.0f + eWall) * vWall * wnz;
                    }
                    world.scootDirX[i] = wnx;
                    world.scootDirZ[i] = wnz;
                    gYPost = ground.sampleHeightWithCell(px, pz, gCellIdx);
                }

                if (py <= gYPost) {
                    py = gYPost;
                    glm::vec3 groundN = ground.normalAtCell(gCellIdx);
                    // Clamp slope normal to walkable cone so noisy border cells never launch slimes sideways
                    if (groundN.y < 0.75f) {
                        const f32 gx = groundN.x * 0.5f;
                        const f32 gz = groundN.z * 0.5f;
                        const f32 invNL = 1.0f / std::sqrt(gx * gx + 1.0f + gz * gz);
                        groundN = {gx * invNL, invNL, gz * invNL};
                    }
                    const f32 nx = groundN.x, ny = groundN.y, nz = groundN.z;
                    const f32 vn = vx * nx + vy * ny + vz * nz;
                    f32 jn = C::MASS * (-C::GRAVITY_Y) * fdt;
                    if (vn < 0.0f) {
                        const f32 e = (-vn > C::BOUNCE_THRESHOLD) ? C::BOUNCINESS_GROUND : 0.0f;
                        const f32 impN = -(1.0f + e) * vn * C::MASS;
                        jn = std::max(jn, impN);
                        const f32 dvN = impN * invMass;
                        vx += nx * dvN;
                        vy += ny * dvN;
                        vz += nz * dvN;
                    }

                    // Contact point r_c = -r * N -> v_contact = v + cross(w, r_c)
                    const f32 rcx = -r * nx, rcy = -r * ny, rcz = -r * nz;
                    const f32 vcx = vx + (wy * rcz - wz * rcy);
                    const f32 vcy = vy + (wz * rcx - wx * rcz);
                    const f32 vcz = vz + (wx * rcy - wy * rcx);
                    const f32 vcN = vcx * nx + vcy * ny + vcz * nz;
                    const f32 vtx = vcx - vcN * nx;
                    const f32 vty = vcy - vcN * ny;
                    const f32 vtz = vcz - vcN * nz;
                    const f32 vtLen = std::sqrt(vtx * vtx + vty * vty + vtz * vtz);
                    if (vtLen > 1e-4f) {
                        // Sphere tangential effective mass = m / (1 + m*r^2/I) = m / 3.5
                        const f32 jtMag = std::min(vtLen * (C::MASS / 3.5f), C::DYNAMIC_FRICTION * jn);
                        const f32 invVt = -jtMag / vtLen;
                        const f32 jtx = vtx * invVt;
                        const f32 jty = vty * invVt;
                        const f32 jtz = vtz * invVt;
                        vx += jtx * invMass;
                        vy += jty * invMass;
                        vz += jtz * invMass;
                        // Rolling spin impulse: cross(r_c, J_t) / I
                        wx += (rcy * jtz - rcz * jty) * invInertia;
                        wy += (rcz * jtx - rcx * jtz) * invInertia;
                        wz += (rcx * jty - rcy * jtx) * invInertia;
                    }
                    // Subtle viscous ground rolling damping when resting/scooting
                    if (vy <= 0.15f) {
                        vx *= 0.94f;
                        vz *= 0.94f;
                    }
                }

                // 7) Courtyard perimeter containment
                const f32 relX    = px - courtyardCenter.x;
                const f32 relZ    = pz - courtyardCenter.z;
                const f32 distXZ2 = relX * relX + relZ * relZ;
                if (distXZ2 > arenaRadiusSq) {
                    const f32 invDist = 1.0f / std::sqrt(distXZ2);
                    const f32 bnx     = relX * invDist;
                    const f32 bnz     = relZ * invDist;
                    px = courtyardCenter.x + bnx * arenaRadius;
                    pz = courtyardCenter.z + bnz * arenaRadius;
                    const f32 vn = vx * bnx + vz * bnz;
                    if (vn > 0.0f) {
                        const f32 eWall = (vn > C::BOUNCE_THRESHOLD) ? C::BOUNCINESS_GROUND : 0.0f;
                        vx -= (1.0f + eWall) * vn * bnx;
                        vz -= (1.0f + eWall) * vn * bnz;
                    }
                    world.scootDirX[i] = -bnx;
                    world.scootDirZ[i] = -bnz;
                }

                // Unity PhysX defaultMaxAngularSpeed = 7.0 rad/s
                const f32 wSqPost = wx * wx + wy * wy + wz * wz;
                if (wSqPost > 49.0f) {
                    const f32 s = 7.0f / std::sqrt(wSqPost);
                    wx *= s; wy *= s; wz *= s;
                }

                world.posX[i]    = px;
                world.posY[i]    = py;
                world.posZ[i]    = pz;
                world.velX[i]    = vx;
                world.velY[i]    = vy;
                world.velZ[i]    = vz;
                world.quatX[i]   = qx;
                world.quatY[i]   = qy;
                world.quatZ[i]   = qz;
                world.quatW[i]   = qw;
                world.angVelX[i] = wx;
                world.angVelY[i] = wy;
                world.angVelZ[i] = wz;
            }
        });

        // Pass 3b: L1-Cache Contiguous 2D-Row Spatial Grid Slime-vs-Slime Collisions (AVX2 8-wide broad-phase + e=0.60)
        if (n >= 2u) {
            scratchArena.reset();
            u32* cellCount = scratchArena.alloc<u32>(GRID_CELLS, true);
            u32* cellStart = scratchArena.alloc<u32>(GRID_CELLS + 1u, false);
            u32* cellWrite = scratchArena.alloc<u32>(GRID_CELLS, false);
            u32* cellOf    = scratchArena.alloc<u32>(n, false);
            u8*  cellXOf   = scratchArena.alloc<u8>(n, false);
            u8*  cellZOf   = scratchArena.alloc<u8>(n, false);

            f32* sPosX  = scratchArena.alloc<f32>(n, false);
            f32* sPosY  = scratchArena.alloc<f32>(n, false);
            f32* sPosZ  = scratchArena.alloc<f32>(n, false);
            f32* sVelX  = scratchArena.alloc<f32>(n, false);
            f32* sVelY  = scratchArena.alloc<f32>(n, false);
            f32* sVelZ  = scratchArena.alloc<f32>(n, false);
            f32* sRad   = scratchArena.alloc<f32>(n, false);
            u32* sOrig  = scratchArena.alloc<u32>(n, false);
            u8*  sCellX = scratchArena.alloc<u8>(n, false);
            u8*  sCellZ = scratchArena.alloc<u8>(n, false);

            constexpr f32 invCell  = 1.0f / CELL_SIZE;
            constexpr f32 halfSpan = static_cast<f32>(GRID_DIM) * 0.5f * CELL_SIZE;
            const f32     originX  = courtyardCenter.x - halfSpan;
            const f32     originZ  = courtyardCenter.z - halfSpan;

            for (u32 i = 0; i < n; ++i) {
                const u32 cx = static_cast<u32>(std::clamp(static_cast<i32>((world.posX[i] - originX) * invCell), 0, static_cast<i32>(GRID_DIM - 1u)));
                const u32 cz = static_cast<u32>(std::clamp(static_cast<i32>((world.posZ[i] - originZ) * invCell), 0, static_cast<i32>(GRID_DIM - 1u)));
                const u32 c  = cz * GRID_DIM + cx;
                cellOf[i]  = c;
                cellXOf[i] = static_cast<u8>(cx);
                cellZOf[i] = static_cast<u8>(cz);
                ++cellCount[c];
            }

            u32 sum = 0;
            for (u32 c = 0; c < GRID_CELLS; ++c) {
                cellStart[c] = sum;
                cellWrite[c] = sum;
                sum += cellCount[c];
            }
            cellStart[GRID_CELLS] = sum;

            for (u32 i = 0; i < n; ++i) {
                const u32 dst = cellWrite[cellOf[i]]++;
                const f32 r   = world.radius[i];
                sPosX[dst]  = world.posX[i];
                sPosY[dst]  = world.posY[i] + r; // sphere center Y
                sPosZ[dst]  = world.posZ[i];
                sVelX[dst]  = world.velX[i];
                sVelY[dst]  = world.velY[i];
                sVelZ[dst]  = world.velZ[i];
                sRad[dst]   = r;
                sOrig[dst]  = i;
                sCellX[dst] = cellXOf[i];
                sCellZ[dst] = cellZOf[i];
            }

            runParallel(n, [&](u32 begin, u32 end) {
                for (u32 s = begin; s < end; ++s) {
                    if (world.vacState[sOrig[s]] >= 2u) continue;
                    const f32 px = sPosX[s];
                    const f32 py = sPosY[s];
                    const f32 pz = sPosZ[s];
                    const f32 vx = sVelX[s];
                    const f32 vy = sVelY[s];
                    const f32 vz = sVelZ[s];
                    const f32 ri = sRad[s];

                    const i32 cx    = static_cast<i32>(sCellX[s]);
                    const i32 cz    = static_cast<i32>(sCellZ[s]);
                    const u32 cxMin = static_cast<u32>(std::max(cx - 1, 0));
                    const u32 cxMax = static_cast<u32>(std::min(cx + 1, static_cast<i32>(GRID_DIM - 1u)));
                    const i32 czMin = std::max(cz - 1, 0);
                    const i32 czMax = std::min(cz + 1, static_cast<i32>(GRID_DIM - 1u));

                    f32 dpX = 0.0f, dpY = 0.0f, dpZ = 0.0f;
                    f32 dvX = 0.0f, dvY = 0.0f, dvZ = 0.0f;
                    u32 hitCount = 0u;

                    auto resolvePair = [&](u32 j) {
                        const f32 rx      = sPosX[j] - px;
                        const f32 ry      = sPosY[j] - py;
                        const f32 rzD     = sPosZ[j] - pz;
                        const f32 minDist = ri + sRad[j];
                        const f32 d2      = rx * rx + ry * ry + rzD * rzD;
                        if (d2 < minDist * minDist && d2 > 1e-6f) {
                            const f32 d   = std::sqrt(d2);
                            const f32 inv = 1.0f / d;
                            const f32 nx  = rx * inv;
                            const f32 ny  = ry * inv;
                            const f32 nz  = rzD * inv;
                            const f32 pen = (minDist - d) * 0.5f;

                            ++hitCount;
                            dpX -= nx * pen;
                            dpY -= ny * pen;
                            dpZ -= nz * pen;

                            const f32 vn = (sVelX[j] - vx) * nx + (sVelY[j] - vy) * ny + (sVelZ[j] - vz) * nz;
                            if (vn < 0.0f) {
                                // PhysicMaterial 'Slime' vs 'Slime': bounciness = 0.60 above 2 m/s
                                const f32 e   = (-vn > C::BOUNCE_THRESHOLD) ? C::BOUNCINESS_SLIME : 0.0f;
                                const f32 imp = -(1.0f + e) * 0.5f * vn;
                                dvX -= nx * imp;
                                dvY -= ny * imp;
                                dvZ -= nz * imp;
                            }
                        }
                    };

#if defined(__AVX2__)
                    const __m256 vPx  = _mm256_set1_ps(px);
                    const __m256 vPy  = _mm256_set1_ps(py);
                    const __m256 vPz  = _mm256_set1_ps(pz);
                    const __m256 vRi  = _mm256_set1_ps(ri);
                    const __m256 vEps = _mm256_set1_ps(1e-6f);
#endif

                    for (i32 rz = czMin; rz <= czMax; ++rz) {
                        const u32 rowBase = static_cast<u32>(rz) * GRID_DIM;
                        const u32 jBegin  = cellStart[rowBase + cxMin];
                        const u32 jEnd    = cellStart[rowBase + cxMax + 1u];

                        u32 j = jBegin;
#if defined(__AVX2__)
                        for (; j + 8u <= jEnd; j += 8u) {
                            const __m256 rx    = _mm256_sub_ps(_mm256_loadu_ps(sPosX + j), vPx);
                            const __m256 ry    = _mm256_sub_ps(_mm256_loadu_ps(sPosY + j), vPy);
                            const __m256 rzV   = _mm256_sub_ps(_mm256_loadu_ps(sPosZ + j), vPz);
                            const __m256 d2    = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_mul_ps(rzV, rzV)));
                            const __m256 minD  = _mm256_add_ps(vRi, _mm256_loadu_ps(sRad + j));
                            const __m256 minD2 = _mm256_mul_ps(minD, minD);
                            const __m256 hit   = _mm256_and_ps(
                                _mm256_cmp_ps(d2, minD2, _CMP_LT_OQ),
                                _mm256_cmp_ps(d2, vEps,  _CMP_GT_OQ)
                            );
                            u32 mask = static_cast<u32>(_mm256_movemask_ps(hit));
                            while (mask != 0u) {
                                const u32 lane = static_cast<u32>(std::countr_zero(mask));
                                mask &= (mask - 1u);
                                const u32 jj = j + lane;
                                if (jj != s) resolvePair(jj);
                            }
                        }
#endif
                        for (; j < jEnd; ++j) {
                            if (j != s) resolvePair(j);
                        }
                    }

                    if (hitCount > 0u) {
                        // Relaxed Jacobi averaging prevents multi-contact pileup explosions & upward rockets!
                        const f32 invHits = 1.0f / static_cast<f32>(hitCount);
                        dpX *= invHits;
                        dpY  = std::clamp(dpY * invHits, -0.20f, 0.20f);
                        dpZ *= invHits;
                        dvX *= invHits;
                        dvY  = std::clamp(dvY * invHits, -3.5f, 3.5f);
                        dvZ *= invHits;

                        const u32 orig = sOrig[s];
                        f32 newX = world.posX[orig] + dpX;
                        f32 newY = world.posY[orig] + dpY;
                        f32 newZ = world.posZ[orig] + dpZ;
                        const f32 gAtNew = ground.sampleHeightOnly(newX, newZ);
                        if (gAtNew > newY + 0.35f) {
                            // Never let a neighbor shove a slime up onto a steep wall/ledge
                            newX = world.posX[orig];
                            newZ = world.posZ[orig];
                        } else if (newY < gAtNew) {
                            newY = gAtNew;
                        }
                        world.posX[orig]  = newX;
                        world.posY[orig]  = newY;
                        world.posZ[orig]  = newZ;
                        world.velX[orig] += dvX;
                        world.velY[orig] += dvY;
                        world.velZ[orig] += dvZ;
                    }
                }
            });
        }
    }

    // ------------------------------------------------------------------
    // 4. Display-Rate Transform Interpolation (40 Hz 1:1 physics -> buttery smooth at any FPS)
    //    + Exact 1:1 RubberBoneEffect.LateUpdate (RubberType.Slime preset #5)
    // ------------------------------------------------------------------
    const f32 alpha          = std::clamp(m_fixedAccum / fdt, 0.0f, 1.0f);
    const f32 timeFactor     = clampedDt * 60.0f;
    const f32 timeAdjDamping = std::pow(C::RUBBER_DAMPING, timeFactor);
    const f32 forceScale     = timeFactor * C::RUBBER_INV_MASS;
    constexpr f32 gravTerm   = C::RUBBER_GRAVITY * 0.1f; // 0.02f

    runParallel(n, [&](u32 begin, u32 end) {
        for (u32 i = begin; i < end; ++i) {
            const f32 r = world.radius[i];

            // Interpolate position & shortest-arc normalized quaternion (nlerp)
            const f32 rx = world.prevPosX[i] + (world.posX[i] - world.prevPosX[i]) * alpha;
            const f32 ry = world.prevPosY[i] + (world.posY[i] - world.prevPosY[i]) * alpha;
            const f32 rz = world.prevPosZ[i] + (world.posZ[i] - world.prevPosZ[i]) * alpha;

            f32 pqx = world.prevQuatX[i], pqy = world.prevQuatY[i], pqz = world.prevQuatZ[i], pqw = world.prevQuatW[i];
            f32 cqx = world.quatX[i],     cqy = world.quatY[i],     cqz = world.quatZ[i],     cqw = world.quatW[i];
            if (pqx * cqx + pqy * cqy + pqz * cqz + pqw * cqw < 0.0f) {
                cqx = -cqx; cqy = -cqy; cqz = -cqz; cqw = -cqw;
            }
            f32 qx = pqx + (cqx - pqx) * alpha;
            f32 qy = pqy + (cqy - pqy) * alpha;
            f32 qz = pqz + (cqz - pqz) * alpha;
            f32 qw = pqw + (cqw - pqw) * alpha;
            const f32 qLen = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
            if (qLen > 1e-6f) {
                const f32 invQ = 1.0f / qLen;
                qx *= invQ; qy *= invQ; qz *= invQ; qw *= invQ;
            } else {
                qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
            }

            world.renderPosX[i]  = rx;
            world.renderPosY[i]  = ry;
            world.renderPosZ[i]  = rz;
            world.renderQuatX[i] = qx;
            world.renderQuatY[i] = qy;
            world.renderQuatZ[i] = qz;
            world.renderQuatW[i] = qw;

            // Appearance.TransformPoint(rootPos=(0,0,0)) = sphereCenter + q * (0, -r, 0)
            const glm::vec3 appDown = quatRotate(qx, qy, qz, qw, {0.0f, -r, 0.0f});
            const f32 tx = rx + appDown.x;
            const f32 ty = (ry + r) + appDown.y;
            const f32 tz = rz + appDown.z;

            f32 rpx = world.rubPosX[i];
            f32 rpy = world.rubPosY[i];
            f32 rpz = world.rubPosZ[i];
            f32 rvx = world.rubVelX[i];
            f32 rvy = world.rubVelY[i];
            f32 rvz = world.rubVelZ[i];

            const f32 dx   = tx - rpx;
            const f32 dy   = ty - rpy;
            const f32 dz   = tz - rpz;
            const f32 dLen = std::sqrt(dx * dx + dy * dy + dz * dz);
            const f32 k    = C::RUBBER_STIFFNESS * std::min(1.0f, dLen);

            const f32 fx = dx * k;
            const f32 fy = dy * k - gravTerm;
            const f32 fz = dz * k;

            rvx = timeAdjDamping * (rvx + fx * forceScale);
            rvy = timeAdjDamping * (rvy + fy * forceScale);
            rvz = timeAdjDamping * (rvz + fz * forceScale);

            rpx += rvx * timeFactor;
            rpy += rvy * timeFactor;
            rpz += rvz * timeFactor;

            // Safety clamp against extreme teleport/eject spikes (>0.24m lag)
            f32 ox = rpx - tx;
            f32 oy = rpy - ty;
            f32 oz = rpz - tz;
            const f32 oSq = ox * ox + oy * oy + oz * oz;
            if (oSq > 0.0576f) {
                const f32 s = 0.24f / std::sqrt(oSq);
                ox *= s; oy *= s; oz *= s;
                rpx = tx + ox;
                rpy = ty + oy;
                rpz = tz + oz;
            }

            world.rubPosX[i] = rpx;
            world.rubPosY[i] = rpy;
            world.rubPosZ[i] = rpz;
            world.rubVelX[i] = rvx;
            world.rubVelY[i] = rvy;
            world.rubVelZ[i] = rvz;

            // Appearance.InverseTransformPoint(rubPos) * heldFactor, soft-clamped so equatorial bones never invert poles
            const f32 heldFactor = (world.vacHeld[i] != 0u) ? C::RUBBER_VAC_FACTOR : 1.0f;
            glm::vec3 locOff = quatRotateInv(qx, qy, qz, qw, {ox, oy, oz}) * heldFactor;
            locOff.x = std::clamp(locOff.x, -0.14f, 0.14f);
            locOff.y = std::clamp(locOff.y, -0.18f, 0.11f);
            locOff.z = std::clamp(locOff.z, -0.14f, 0.14f);
            world.rubOffX[i] = locOff.x;
            world.rubOffY[i] = locOff.y;
            world.rubOffZ[i] = locOff.z;
        }
    });

    // Reset scratchArena for RanchScene's subsequent frustum culling pass
    scratchArena.reset();
}

} // namespace slime
