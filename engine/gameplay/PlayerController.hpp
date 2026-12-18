#pragma once

#include "core/Types.hpp"

#include <array>

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

namespace slime {

struct FrameInput;
class PhysicsWorld;

// Exact constants ported 1:1 from reference/Assembly-CSharp/vp_FPController.cs,
// EnergyJetpack.cs, and WeaponVacuum.cs.
namespace PlayerConstants {
    inline constexpr f32 FIXED_DT                    = 1.0f / 60.0f;
    inline constexpr f32 MOTOR_ACCELERATION          = 0.18f;
    inline constexpr f32 MOTOR_DAMPING               = 0.17f;
    inline constexpr f32 MOTOR_BACKWARDS_SPEED       = 0.65f;
    inline constexpr f32 MOTOR_AIR_SPEED             = 0.35f;
    inline constexpr f32 SPRINT_SPEED_MULTIPLIER     = 1.55f;
    inline constexpr f32 MOTOR_JUMP_FORCE            = 0.18f;
    inline constexpr f32 MOTOR_JUMP_FORCE_DAMPING    = 0.08f;
    inline constexpr f32 MOTOR_JUMP_FORCE_HOLD       = 0.003f;
    inline constexpr f32 MOTOR_JUMP_FORCE_HOLD_DAMP  = 0.50f;
    inline constexpr i32 JUMP_HOLD_SKIP_FRAMES       = 2;
    inline constexpr f32 PHYSICS_GRAVITY_MODIFIER    = 0.20f;
    inline constexpr f32 UNITY_FIXED_UNITS_TO_MPS    = 60.0f; // vp_FPController throttle is per fixed frame

    inline constexpr f32 ENERGY_MAX                  = 100.0f;
    inline constexpr f32 ENERGY_REGEN_PER_SEC        = 30.0f;
    inline constexpr f32 SPRINT_ENERGY_PER_SEC       = 12.0f;
    inline constexpr f32 JETPACK_ENERGY_PER_SEC      = 33.3f;
    inline constexpr f32 JETPACK_INIT_ENERGY_USED    = 10.0f;
    inline constexpr f32 JETPACK_START_THRESHOLD_SEC = 0.45f;
    inline constexpr f32 JETPACK_MIN_START_ENERGY    = JETPACK_START_THRESHOLD_SEC * JETPACK_ENERGY_PER_SEC + JETPACK_INIT_ENERGY_USED; // 24.985f
    inline constexpr f32 JETPACK_VEL_THRESHOLD       = 0.5f;
    inline constexpr f32 JETPACK_HOVER_HEIGHT        = 7.0f;
    inline constexpr f32 JETPACK_HOVER_FUDGE         = 2.2f;
    inline constexpr f32 JETPACK_GRAV_PER_Y          = 0.1f;
    inline constexpr f32 JETPACK_FALL_COMP_PER_FRAME = 0.003f;
    inline constexpr f32 JETPACK_THRUST_FORCE        = 0.022f; // Jetpack1 state lift per fixed tick

    inline constexpr f32 VAC_MAX_DIST                = 20.0f;
    inline constexpr f32 VAC_CAPTURE_DIST            = 1.5f;   // level3 WeaponVacuum serialized override
    inline constexpr f32 VAC_EJECT_SPEED             = 30.0f;  // level3 WeaponVacuum serialized override
    inline constexpr f32 VAC_SHOOT_COOLDOWN          = 0.24f;
    inline constexpr f32 VAC_MIN_JOINT_SPEED         = 3.0f;
    inline constexpr f32 VAC_MAX_JOINT_SPEED         = 6.0f;
    inline constexpr f32 VAC_MIN_SPRING              = 50.0f;  // level3 WeaponVacuum serialized override
    inline constexpr f32 VAC_MAX_SPRING              = 200.0f; // level3 WeaponVacuum serialized override
    inline constexpr f32 VAC_SPRING_DAMPER           = 20.0f;  // VacJoint prefab m_Damper
    inline constexpr f32 VAC_JOINT_BREAK_FORCE       = 150.0f; // VacJoint prefab m_BreakForce
    inline constexpr f32 VAC_JOINT_TOLERANCE         = 0.025f; // VacJoint prefab m_Tolerance
    inline constexpr f32 VAC_FLING_REDUCTION         = 0.5f;   // VacJointBreaker.FLING_REDUCTION_FACTOR
    inline constexpr f32 VAC_RELEASE_DELAY           = 1.0f;   // Vacuumable.VAC_RELEASE_DELAY
    inline constexpr f32 VAC_FACING_SPEED            = 10.0f;  // WeaponVacuum.facingSpeed
    inline constexpr f32 VAC_SHOOT_SCALE_UP_TIME     = 0.1f;   // WeaponVacuum.SHOOT_SCALE_UP_TIME
    inline constexpr f32 VAC_SHOOT_SCALE_FACTOR      = 0.2f;   // WeaponVacuum.SHOOT_SCALE_FACTOR
    inline constexpr f32 VAC_CONSUME_SCALE_DOWN_TIME = 0.2f;   // WeaponVacuum.CONSUME_SCALE_DOWN_TIME
    inline constexpr f32 VAC_CONSUME_SCALE_FACTOR    = 0.1f;   // WeaponVacuum.CONSUME_SCALE_FACTOR
    inline constexpr f32 VAC_LOCK_DIST               = 1.0f;   // LockPos local y = 1.0m
    inline constexpr f32 VAC_AIRBURST_POWER          = 1200.0f;
    inline constexpr f32 VAC_AIRBURST_RADIUS         = 20.0f;
    inline constexpr f32 VAC_AIRBURST_ENERGY         = 20.0f;
    inline constexpr u32 VAC_SLOT_CAPACITY           = 20;
} // namespace PlayerConstants

enum class VacMode : u8 {
    None  = 0,
    Vac   = 1,
    Shoot = 2,
};

struct PlayerKinematicsState {
    glm::vec3 motorThrottle{0.0f};
    f32       fallSpeed             = 0.0f;
    f32       jumpForceAcc          = 0.0f;
    i32       jumpHoldSkipFrames    = 0;
    f32       tempGravityMod        = 0.0f;
    f32       energy                = PlayerConstants::ENERGY_MAX;
    f32       hoverY                = 1e9f;
    bool      jumpActive            = false;
    bool      jetpackActive         = false;
    bool      grounded              = true;
    bool      headContact           = false;
    bool      sprinting             = false;
};

struct PlayerMoveInputs {
    f32  moveForward = 0.0f; // [-1, +1]
    f32  moveRight   = 0.0f; // [-1, +1]
    bool jumpHeld    = false;
    bool jumpPressed = false;
    bool sprintHeld  = false;
};

struct AmmoSlot {
    u8  typeId = 0; // 0 = Pink, 1 = Tabby
    u32 count  = 0;
};

// Pure deterministic 1:1 kinematic step (testable headlessly by PhysicsParityTest)
[[nodiscard]] glm::vec3 stepPlayerKinematics(
    PlayerKinematicsState&  state,
    const PlayerMoveInputs& inputs,
    const glm::vec3&        forwardDirXZ,
    const glm::vec3&        rightDirXZ,
    f32                     posY,
    f32                     velY,
    f32                     dt
);

[[nodiscard]] inline f32 computeJetpackDownwardExtraGravity(f32 posY, f32 hoverY, f32 velY) noexcept {
    const f32 diff = posY - hoverY;
    if (diff <= 0.0f) return 0.0f;
    return diff * PlayerConstants::JETPACK_GRAV_PER_Y * (velY > 0.5f ? velY : 0.5f);
}

class PlayerController {
public:
    void init(const glm::vec3& spawnPos);
    void update(const FrameInput& input, PhysicsWorld& physics, f32 dt, bool mouseLookEnabled);

    [[nodiscard]] glm::vec3 eyePosition() const noexcept { return m_eyePos; }
    [[nodiscard]] glm::vec3 feetPosition() const noexcept { return m_feetPos; }
    [[nodiscard]] glm::vec3 velocity() const noexcept { return m_actualVel; }
    [[nodiscard]] glm::vec3 forwardDir() const noexcept;
    [[nodiscard]] glm::vec3 rightDir() const noexcept;
    [[nodiscard]] glm::vec3 upDir() const noexcept;
    [[nodiscard]] glm::vec3 vacNozzlePosition() const noexcept;
    [[nodiscard]] glm::vec3 prevVacNozzlePosition() const noexcept { return m_prevVacOrigin; }
    [[nodiscard]] bool      hasPrevVacNozzle() const noexcept { return m_hasPrevVacOrigin; }

    [[nodiscard]] VacMode   vacMode() const noexcept { return m_vacMode; }
    [[nodiscard]] f32       energy() const noexcept { return m_state.energy; }
    [[nodiscard]] bool      isJetpackActive() const noexcept { return m_state.jetpackActive; }
    [[nodiscard]] bool      isGrounded() const noexcept { return m_state.grounded; }
    [[nodiscard]] bool      isSprinting() const noexcept { return m_state.sprinting; }
    [[nodiscard]] bool      isHoldingSlime() const noexcept { return m_holdingSlime; }
    [[nodiscard]] bool      isPointedAtVaccable() const noexcept { return m_pointedAtVaccable; }
    [[nodiscard]] glm::vec2 lastMouseDelta() const noexcept { return m_lastMouseDelta; }
    [[nodiscard]] bool      justJumped() const noexcept { return m_justJumped; }
    [[nodiscard]] bool      justLanded() const noexcept { return m_justLanded; }
    [[nodiscard]] bool      consumeSlotChanged() noexcept { const bool v = m_slotChanged; m_slotChanged = false; return v; }
    [[nodiscard]] bool      consumeVacFired() noexcept { const bool v = m_vacFired; m_vacFired = false; return v; }
    [[nodiscard]] bool      consumeVacEmpty() noexcept { const bool v = m_vacEmpty; m_vacEmpty = false; return v; }
    [[nodiscard]] bool      consumeVacBurst() noexcept { const bool v = m_vacBurst; m_vacBurst = false; return v; }
    [[nodiscard]] bool      consumeVacBurstNoEnergy() noexcept { const bool v = m_vacBurstNoEnergy; m_vacBurstNoEnergy = false; return v; }
    [[nodiscard]] bool      consumeVacAcquired(u32& outSlot) noexcept {
        const bool v = m_vacAcquired;
        outSlot = m_vacAcquiredSlot;
        m_vacAcquired = false;
        return v;
    }
    [[nodiscard]] bool      consumeVacRejected() noexcept { const bool v = m_vacRejected; m_vacRejected = false; return v; }
    [[nodiscard]] bool      consumeVacHeld() noexcept { const bool v = m_vacHeld; m_vacHeld = false; return v; }

    void setPointedAtVaccable(bool v) noexcept { m_pointedAtVaccable = v; }
    void setHoldingSlime(bool v) noexcept { m_holdingSlime = v; }
    void notifyVacAcquired(u32 slotIdx) noexcept { m_vacAcquired = true; m_vacAcquiredSlot = slotIdx; }
    void notifyVacRejected() noexcept { m_vacRejected = true; }
    void notifyVacHeld() noexcept { m_vacHeld = true; }

    [[nodiscard]] const std::array<AmmoSlot, 4>& ammoSlots() const noexcept { return m_ammo; }
    [[nodiscard]] u32 selectedSlot() const noexcept { return m_selectedSlot; }

    [[nodiscard]] bool hasAmmoSpace(u8 typeId) const noexcept;
    [[nodiscard]] bool tryAddAmmo(u8 typeId, u32* outSlotIdx = nullptr);
    [[nodiscard]] bool consumeShootHeldRequest(glm::vec3& outOrigin, glm::vec3& outDir);
    [[nodiscard]] bool consumeShootRequest(u8& outTypeId, glm::vec3& outOrigin, glm::vec3& outDir);
    [[nodiscard]] bool consumeAirBurstRequest(glm::vec3& outOrigin, glm::vec3& outDir);

private:
    PlayerKinematicsState   m_state{};
    glm::vec3               m_prevFeetPos{0.0f};
    glm::vec3               m_feetPos{0.0f};
    glm::vec3               m_eyePos{0.0f, 1.55f, 0.0f};
    glm::vec3               m_actualVel{0.0f};
    f32                     m_yaw              = 0.0f; // Looking toward +Z (slimes/house)
    f32                     m_pitch            = -0.05f;
    f32                     m_fixedAccum       = 0.0f;
    bool                    m_jumpPressedLatch = false;

    VacMode                 m_vacMode          = VacMode::None;
    f32                     m_shootTimer       = 0.0f;
    bool                    m_burstPending     = false;
    bool                    m_launchedHeld     = false;
    bool                    m_prevLeftDown     = false;
    bool                    m_prevRightDown    = false;
    glm::vec3               m_prevVacOrigin{0.0f};
    bool                    m_hasPrevVacOrigin = false;
    u32                     m_selectedSlot     = 0;
    std::array<AmmoSlot, 4> m_ammo{};
    bool                    m_wasGrounded      = true;
    bool                    m_justJumped       = false;
    bool                    m_justLanded       = false;
    bool                    m_slotChanged      = false;
    bool                    m_vacFired         = false;
    bool                    m_vacEmpty         = false;
    bool                    m_vacBurst         = false;
    bool                    m_vacBurstNoEnergy = false;
    bool                    m_vacAcquired      = false;
    u32                     m_vacAcquiredSlot  = 0;
    bool                    m_vacRejected      = false;
    bool                    m_vacHeld          = false;
    bool                    m_holdingSlime     = false;
    bool                    m_pointedAtVaccable = false;
    glm::vec2               m_lastMouseDelta{0.0f};
};

} // namespace slime
