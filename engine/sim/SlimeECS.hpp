#pragma once

#include "core/Arena.hpp"
#include "core/Types.hpp"

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace slime {

class PlayerController;
class PhysicsWorld;

struct HeightGrid {
    u32              res       = 0;
    f32              minX      = -55.0f;
    f32              maxX      = 55.0f;
    f32              minZ      = -55.0f;
    f32              maxZ      = 55.0f;
    f32              invSpanX  = 0.0f;
    f32              invSpanZ  = 0.0f;
    f32              maxCoord  = 0.0f;
    std::vector<f32> heights;
    std::vector<f32> normals; // 3 floats per cell

    [[nodiscard]] bool load(const std::filesystem::path& path);
    void sample(f32 x, f32 z, f32& outHeight, glm::vec3& outNormal) const noexcept;
    [[nodiscard]] f32 sampleHeightOnly(f32 x, f32 z) const noexcept;
    [[nodiscard]] f32 sampleHeightWithCell(f32 x, f32 z, u32& outIdx00) const noexcept;
    [[nodiscard]] glm::vec3 normalAtCell(u32 idx00) const noexcept;
};

struct alignas(16) SlimeInstanceGpu {
    glm::vec4 posScale{0.0f};            // xyz = sphere center worldPos, w = uniform scale (r / 0.5)
    glm::vec4 rotQuat{0.0f, 0.0f, 0.0f, 1.0f}; // xyzw = exact 3D RigidBody orientation quaternion
    glm::vec4 rubberOffset{0.0f};        // xyz = exact RubberBoneEffect Appearance-local offset, w = idlePhase
};
static_assert(sizeof(SlimeInstanceGpu) == 48);

// Exact 1:1 Slime Rancher Physics & Rig Constants (verified from Assembly-CSharp.dll & sharedassets2.assets)
struct SlimePhysicsConstants {
    static constexpr f32 FIXED_DT            = 0.025f;   // Unity TimeManager Fixed Timestep (40 Hz)
    static constexpr f32 MAX_ALLOWED_DT      = 0.05f;    // Unity TimeManager Maximum Allowed Timestep
    static constexpr f32 GRAVITY_Y           = -9.81f;   // Unity PhysicsManager m_Gravity.y
    static constexpr f32 BOUNCE_THRESHOLD    = 2.0f;     // Unity PhysicsManager m_BounceThreshold
    static constexpr f32 RADIUS              = 0.5f;     // slimePink SphereCollider m_Radius
    static constexpr f32 MASS                = 0.5f;     // slimePink Rigidbody m_Mass
    static constexpr f32 INERTIA             = 0.4f * MASS * RADIUS * RADIUS; // Solid sphere I = 0.05
    static constexpr f32 LINEAR_DRAG         = 0.2f;     // slimePink Rigidbody m_Drag
    static constexpr f32 ANGULAR_DRAG        = 0.5f;     // slimePink Rigidbody m_AngularDrag
    static constexpr f32 BOUNCINESS_SLIME    = 0.6f;     // PhysicMaterial 'Slime' bounciness (Avg w/ 0 = 0.30 ground)
    static constexpr f32 BOUNCINESS_GROUND   = 0.3f;     // Average(0.6, 0.0)
    static constexpr f32 DYNAMIC_FRICTION    = 0.8f;     // PhysicMaterial 'Slime' dynamicFriction (Combine=Max)
    // KeepUpright (serialized on slimePink)
    static constexpr f32 UPRIGHT_STABILITY   = 0.7f;
    static constexpr f32 UPRIGHT_SPEED       = 4.0f;
    static constexpr f32 UPRIGHT_MOMENTUM    = UPRIGHT_SPEED * UPRIGHT_SPEED * MASS; // 8.0
    // SlimeRandomMove & SlimeSubbehaviourPlexer
    static constexpr f32 GROUNDING_FACTOR    = 1.3f;
    static constexpr f32 GROUND_CHECK_INT    = 0.25f;
    static constexpr f32 MODE_CHANGE_LENGTH  = 10.0f;
    static constexpr f32 TIME_BETWEEN_JUMPS  = 1.0f;
    static constexpr f32 MAX_JUMP            = 6.0f;
    static constexpr f32 VERTICAL_FACTOR     = 1.0f;
    static constexpr f32 SCOOT_SPEED_FACTOR  = 1.0f;
    static constexpr f32 SQR_MAX_VEL_BOUNCE  = 25.0f;
    // RubberBoneEffect (RubberType.Slime preset #5)
    static constexpr f32 RUBBER_GRAVITY      = 0.2f;
    static constexpr f32 RUBBER_MASS         = 6.0f;
    static constexpr f32 RUBBER_INV_MASS     = 1.0f / 6.0f;
    static constexpr f32 RUBBER_STIFFNESS    = 1.0f;
    static constexpr f32 RUBBER_DAMPING      = 0.75f;
    static constexpr f32 RUBBER_VAC_FACTOR   = 0.1f;
};

// 64-byte aligned Structure-of-Arrays (SoA) ECS for slimes (1:1 Unity RigidBody + KeepUpright + SlimeRandomMove + RubberBoneEffect).
// Zero dynamic allocations inside simulation ticks.
struct SlimeWorldSoA {
    static constexpr u32 MAX_SLIMES = 8192;

    // 3D RigidBody (posY = bottom of sphere resting at groundY; sphere center = (posX, posY + radius, posZ))
    f32* posX            = nullptr;
    f32* posY            = nullptr;
    f32* posZ            = nullptr;
    f32* velX            = nullptr;
    f32* velY            = nullptr;
    f32* velZ            = nullptr;
    f32* quatX           = nullptr;
    f32* quatY           = nullptr;
    f32* quatZ           = nullptr;
    f32* quatW           = nullptr;
    f32* angVelX         = nullptr;
    f32* angVelY         = nullptr;
    f32* angVelZ         = nullptr;
    // Previous fixed-step & interpolated render transforms (40 Hz 1:1 physics -> buttery smooth at any FPS!)
    f32* prevPosX        = nullptr;
    f32* prevPosY        = nullptr;
    f32* prevPosZ        = nullptr;
    f32* prevQuatX       = nullptr;
    f32* prevQuatY       = nullptr;
    f32* prevQuatZ       = nullptr;
    f32* prevQuatW       = nullptr;
    f32* renderPosX      = nullptr;
    f32* renderPosY      = nullptr;
    f32* renderPosZ      = nullptr;
    f32* renderQuatX     = nullptr;
    f32* renderQuatY     = nullptr;
    f32* renderQuatZ     = nullptr;
    f32* renderQuatW     = nullptr;
    f32* radius          = nullptr;

    // SlimeSubbehaviourPlexer & SlimeRandomMove (1:1)
    f32* modeChangeTimer = nullptr;
    f32* nextJumpTimer   = nullptr;
    f32* groundCheckTmr  = nullptr;
    f32* scootDirX       = nullptr;
    f32* scootDirZ       = nullptr;
    f32* vacCooldown     = nullptr;

    // 1:1 WeaponVacuum / VacJoint SoA state (zero dynamic allocations)
    f32* vacAnchorX      = nullptr; // Local X of VacJoint anchor in vacOrigin basis (camRight)
    f32* vacAnchorY      = nullptr; // Local Y of VacJoint anchor in vacOrigin basis (camUp)
    f32* vacAnchorZ      = nullptr; // Local Z of VacJoint anchor in vacOrigin basis (camFwd)
    f32* scaleAnim       = nullptr; // Visual scale [0.1..1.0] for shoot pop-out & consume slurp-in
    f32* vacScaleTimer   = nullptr; // Countdown timer for shoot (0.1s) / consume (0.2s) scale tween

    // RubberBoneEffect (RubberType.Slime, 1:1 world-space point mass + cached Appearance-local offset)
    f32* rubPosX         = nullptr;
    f32* rubPosY         = nullptr;
    f32* rubPosZ         = nullptr;
    f32* rubVelX         = nullptr;
    f32* rubVelY         = nullptr;
    f32* rubVelZ         = nullptr;
    f32* rubOffX         = nullptr;
    f32* rubOffY         = nullptr;
    f32* rubOffZ         = nullptr;
    f32* idlePhase       = nullptr;

    u8*  moveMode        = nullptr; // 0 = IDLE, 1 = SCOOT, 2 = JUMP
    u8*  isGrounded      = nullptr; // 1 when distToGround <= 1.3 * r
    u8*  vacHeld         = nullptr; // 1 when captive/consuming/held by Vacpack
    u8*  vacState        = nullptr; // 0 = Free, 1 = Captive (VacJoint), 2 = Consuming, 3 = Held (LockPos)
    u8*  typeId          = nullptr; // 0 = Pink, 1 = Tabby
    u32  count           = 0;

    [[nodiscard]] bool init(ArenaAllocator& permArena);
    void clear() noexcept { count = 0; }
    void spawn(
        f32 x, f32 y, f32 z,
        f32 vx, f32 vy, f32 vz,
        f32 r, u8 type, f32 vacCd = 0.0f
    ) noexcept;
    void removeSwap(u32 idx) noexcept;
};

class SlimeSolver {
public:
    static constexpr u32 GRID_DIM  = 48; // 48x48 = 2304 cells (fits in L1 cache!)
    static constexpr u32 GRID_CELLS = GRID_DIM * GRID_DIM;
    static constexpr f32 CELL_SIZE = 1.15f;

    SlimeSolver();
    ~SlimeSolver();

    SlimeSolver(const SlimeSolver&)            = delete;
    SlimeSolver& operator=(const SlimeSolver&) = delete;

    // Steps all slimes in O(N) using AVX2 SIMD integration, HeightGrid ground bounce,
    // L1-cache contiguous 2D-row Spatial Grid + multithreaded Jacobi collisions, and Vacpack forces.
    void step(
        SlimeWorldSoA&      world,
        ArenaAllocator&     scratchArena,
        const HeightGrid&   ground,
        PlayerController&   player,
        f32                 dt,
        const glm::vec3&    courtyardCenter,
        const PhysicsWorld* physics = nullptr
    );
    [[nodiscard]] bool consumeSlimeBounced() noexcept {
        return m_slimeBounced.exchange(false, std::memory_order_relaxed);
    }

private:
    void runParallel(u32 count, const std::function<void(u32 begin, u32 end)>& fn);

    std::vector<std::thread>                m_workers;
    std::mutex                              m_mutex;
    std::condition_variable                 m_cvStart;
    std::condition_variable                 m_cvDone;
    const std::function<void(u32, u32)>*    m_jobFn        = nullptr;
    u32                                     m_jobCount     = 0;
    u32                                     m_jobGen       = 0;
    std::atomic<u32>                        m_activeWorkers{0};
    std::atomic<bool>                       m_slimeBounced{false};
    bool                                    m_stop         = false;
    f32                                     m_fixedAccum   = 0.0f;
    f32                                     m_fixedTime    = 0.0f;
    u32                                     m_rngStep      = 1u;
};

} // namespace slime
