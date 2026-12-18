#include "gameplay/PlayerController.hpp"
#include "physics/PhysicsWorld.hpp"
#include "platform/Window.hpp"

#include <algorithm>
#include <cmath>

namespace slime {

glm::vec3 stepPlayerKinematics(
    PlayerKinematicsState&  state,
    const PlayerMoveInputs& inputs,
    const glm::vec3&        forwardDirXZ,
    const glm::vec3&        rightDirXZ,
    f32                     posY,
    f32                     velY,
    f32                     dt
) {
    using namespace PlayerConstants;

    // 1. Jump start / stop (vp_FPController + EnergyJetpack)
    if (state.headContact) {
        state.jumpActive = false;
    }

    if (inputs.jumpPressed && state.grounded && !state.jumpActive) {
        state.jumpActive         = true;
        state.jumpHoldSkipFrames = 0;
        state.motorThrottle.y    = MOTOR_JUMP_FORCE;
        state.hoverY = std::min(state.hoverY, posY + JETPACK_HOVER_HEIGHT - JETPACK_HOVER_FUDGE);
    }

    if (!inputs.jumpHeld && state.jumpActive) {
        state.jumpActive    = false;
        state.jetpackActive = false;
    }

    // 2. EnergyJetpack state machine (EnergyJetpack.cs FixedUpdate)
    if (inputs.jumpHeld && !state.grounded && !state.jetpackActive && velY <= JETPACK_VEL_THRESHOLD) {
        if (state.energy >= JETPACK_MIN_START_ENERGY) {
            state.jetpackActive = true;
            state.jumpActive    = true;
            state.hoverY        = std::min(state.hoverY, posY + JETPACK_HOVER_HEIGHT - JETPACK_HOVER_FUDGE);
            state.energy       -= JETPACK_INIT_ENERGY_USED;
        }
    }

    if (state.jetpackActive) {
        state.energy -= dt * JETPACK_ENERGY_PER_SEC;
        if (state.energy <= 0.0f) {
            state.energy        = 0.0f;
            state.jetpackActive = false;
        }
    }

    if (state.grounded && !state.jumpActive && !state.jetpackActive) {
        state.hoverY = 1e9f;
    }

    // Sprinting & Energy regeneration
    state.sprinting = inputs.sprintHeld && state.grounded && (std::abs(inputs.moveForward) > 0.01f || std::abs(inputs.moveRight) > 0.01f) && state.energy > 1.0f;
    if (state.sprinting) {
        state.energy = std::max(0.0f, state.energy - dt * SPRINT_ENERGY_PER_SEC);
    } else if (!state.jetpackActive) {
        state.energy = std::min(ENERGY_MAX, state.energy + dt * ENERGY_REGEN_PER_SEC);
    }

    // 3. Horizontal Motor Throttle (vp_FPController::UpdateThrottleWalk)
    const f32 airMod     = state.grounded ? 1.0f : MOTOR_AIR_SPEED;
    const f32 backMod    = (inputs.moveForward >= 0.0f) ? 1.0f : MOTOR_BACKWARDS_SPEED;
    const f32 sprintMod  = state.sprinting ? SPRINT_SPEED_MULTIPLIER : 1.0f;

    const glm::vec3 fwdStep   = forwardDirXZ * (inputs.moveForward * backMod * MOTOR_ACCELERATION * 0.1f * airMod * sprintMod);
    const glm::vec3 rightStep = rightDirXZ   * (inputs.moveRight * MOTOR_ACCELERATION * 0.1f * airMod * sprintMod);

    state.motorThrottle.x += fwdStep.x + rightStep.x;
    state.motorThrottle.z += fwdStep.z + rightStep.z;

    const f32 dampDenom = 1.0f + MOTOR_DAMPING * airMod;
    state.motorThrottle.x /= dampDenom;
    state.motorThrottle.z /= dampDenom;

    // 4. Vertical Jump / Jetpack / Gravity (vp_FPController::UpdateJump + FixedMove)
    if (state.jumpActive && !state.jetpackActive && !state.grounded) {
        if (state.jumpHoldSkipFrames > JUMP_HOLD_SKIP_FRAMES) {
            if (velY >= 0.0f) {
                state.jumpForceAcc += MOTOR_JUMP_FORCE_HOLD;
            }
        } else {
            ++state.jumpHoldSkipFrames;
        }
    }

    if (state.jetpackActive) {
        const f32 extraGrav = computeJetpackDownwardExtraGravity(posY, state.hoverY, velY);
        state.tempGravityMod = extraGrav;
        // Jetpack lift counteracts fall & lifts smoothly toward hoverY
        state.motorThrottle.y += JETPACK_THRUST_FORCE;
        if (velY < 0.0f && extraGrav <= 0.0f) {
            state.fallSpeed += (-velY) * JETPACK_FALL_COMP_PER_FRAME;
            if (state.fallSpeed > 0.0f) state.fallSpeed = 0.0f;
        }
    } else {
        state.tempGravityMod = 0.0f;
    }

    state.motorThrottle.y += state.jumpForceAcc;
    state.jumpForceAcc    /= (1.0f + MOTOR_JUMP_FORCE_HOLD_DAMP);
    state.motorThrottle.y /= (1.0f + MOTOR_JUMP_FORCE_DAMPING);

    // Gravity accumulation (vp_CharacterController)
    if (state.grounded && state.fallSpeed < 0.0f && !state.jumpActive) {
        state.fallSpeed = -0.02f; // Keep grounded contact firmly without accumulating fall speed
    } else {
        const f32 gravStep = (PHYSICS_GRAVITY_MODIFIER + state.tempGravityMod) * (9.81f / UNITY_FIXED_UNITS_TO_MPS) * 0.16f;
        state.fallSpeed -= gravStep;
        if (state.fallSpeed < -1.2f) state.fallSpeed = -1.2f;
    }

    // Convert per-fixed-tick displacement into m/s velocity for Jolt CharacterVirtual
    glm::vec3 dispPerTick = state.motorThrottle;
    dispPerTick.y += state.fallSpeed;
    return dispPerTick * UNITY_FIXED_UNITS_TO_MPS;
}

void PlayerController::init(const glm::vec3& spawnPos) {
    m_prevFeetPos      = spawnPos;
    m_feetPos          = spawnPos;
    m_eyePos           = spawnPos + glm::vec3(0.0f, 1.55f, 0.0f);
    m_actualVel        = glm::vec3(0.0f);
    m_yaw              = 0.0f;
    m_pitch            = -0.05f;
    m_fixedAccum       = 0.0f;
    m_jumpPressedLatch = false;
    m_state            = {};
    m_vacMode          = VacMode::None;
    m_shootTimer       = 0.0f;
    m_burstPending     = false;
    m_launchedHeld     = false;
    m_prevLeftDown     = false;
    m_prevRightDown    = false;
    m_prevVacOrigin    = vacNozzlePosition();
    m_hasPrevVacOrigin = false;
    m_selectedSlot     = 0;
    m_wasGrounded      = true;
    m_justJumped       = false;
    m_justLanded       = false;
    m_slotChanged      = false;
    m_vacFired          = false;
    m_vacEmpty          = false;
    m_vacBurst          = false;
    m_vacBurstNoEnergy  = false;
    m_vacAcquired       = false;
    m_vacAcquiredSlot   = 0;
    m_vacRejected       = false;
    m_vacHeld           = false;
    m_holdingSlime      = false;
    m_pointedAtVaccable = false;
    m_lastMouseDelta    = glm::vec2(0.0f);
    // Start with a few slimes preloaded in slots 1 & 2 so left-click shooting works right away!
    m_ammo[0] = {0, 10}; // 10 Pink Slimes
    m_ammo[1] = {1, 10}; // 10 Tabby Slimes
    m_ammo[2] = {0, 0};
    m_ammo[3] = {1, 0};
}

glm::vec3 PlayerController::forwardDir() const noexcept {
    const f32 cp = std::cos(m_pitch);
    return {
        std::sin(m_yaw) * cp,
        std::sin(m_pitch),
        std::cos(m_yaw) * cp,
    };
}

glm::vec3 PlayerController::rightDir() const noexcept {
    // Right-handed Y-up: forward × up = (sin(yaw), 0, cos(yaw)) × (0, 1, 0) = (-cos(yaw), 0, sin(yaw))
    return {
        -std::cos(m_yaw),
        0.0f,
        std::sin(m_yaw),
    };
}

glm::vec3 PlayerController::upDir() const noexcept {
    // Exact camera up = rightDir × forwardDir
    const f32 sp = std::sin(m_pitch);
    const f32 cp = std::cos(m_pitch);
    return {
        -std::sin(m_yaw) * sp,
        cp,
        -std::cos(m_yaw) * sp,
    };
}

glm::vec3 PlayerController::vacNozzlePosition() const noexcept {
    // Exact SimplePlayer -> FPSCamera -> vac shape local offset: (0.18, -0.13, 0.80)
    return m_eyePos + forwardDir() * 0.80f + rightDir() * 0.18f - upDir() * 0.13f;
}

void PlayerController::update(const FrameInput& input, PhysicsWorld& physics, f32 dt, bool mouseLookEnabled) {
    m_prevVacOrigin    = vacNozzlePosition();
    m_hasPrevVacOrigin = true;

    if (mouseLookEnabled) {
        m_lastMouseDelta = {input.mouseDeltaX, input.mouseDeltaY};
        m_yaw   -= input.mouseDeltaX * 0.0024f;
        m_pitch -= input.mouseDeltaY * 0.0024f;
        m_pitch  = std::clamp(m_pitch, -1.42f, 1.42f);
    } else {
        m_lastMouseDelta = {0.0f, 0.0f};
    }

    if (input.pressedExpression >= 0 && input.pressedExpression < 4) {
        const u32 nextSlot = static_cast<u32>(input.pressedExpression);
        if (nextSlot != m_selectedSlot) {
            m_selectedSlot = nextSlot;
            m_slotChanged  = true;
        }
    } else if (std::abs(input.wheelDelta) > 0.1f) {
        const i32 dir = (input.wheelDelta > 0.0f) ? -1 : 1;
        m_selectedSlot = static_cast<u32>((static_cast<i32>(m_selectedSlot) + dir + 4) % 4);
        m_slotChanged  = true;
    }

    // WeaponVacuum::Update() resets launchedHeld on fresh attack/vac/burst press
    const bool leftPressed  = input.leftMouseDown && !m_prevLeftDown;
    const bool rightPressed = input.rightMouseDown && !m_prevRightDown;
    m_prevLeftDown  = input.leftMouseDown;
    m_prevRightDown = input.rightMouseDown;
    if (leftPressed || rightPressed || input.pressedE) {
        m_launchedHeld = false;
    }

    // Vacpack mode (Left Mouse = Shoot takes priority over Right Mouse = Vac if held, matching WeaponVacuum)
    if (input.leftMouseDown) {
        m_vacMode = VacMode::Shoot;
    } else if (input.rightMouseDown) {
        m_vacMode = VacMode::Vac;
    } else {
        m_vacMode = VacMode::None;
    }

    if (input.pressedE) {
        if (m_state.energy >= PlayerConstants::VAC_AIRBURST_ENERGY) {
            m_state.energy -= PlayerConstants::VAC_AIRBURST_ENERGY;
            m_burstPending  = true;
        } else {
            m_vacBurstNoEnergy = true;
        }
    }

    m_shootTimer = std::max(0.0f, m_shootTimer - dt);

    const glm::vec3 fwdXZ{std::sin(m_yaw), 0.0f, std::cos(m_yaw)};
    const glm::vec3 rgtXZ = rightDir();

    // Latch edge-triggered jump across high-FPS frames where m_fixedAccum < FIXED_DT
    if (input.pressedSpace) {
        m_jumpPressedLatch = true;
    }

    PlayerMoveInputs moveIn{};
    moveIn.moveForward = (input.keyW ? 1.0f : 0.0f) - (input.keyS ? 1.0f : 0.0f);
    moveIn.moveRight   = (input.keyD ? 1.0f : 0.0f) - (input.keyA ? 1.0f : 0.0f);
    moveIn.jumpHeld    = input.keySpace;
    moveIn.sprintHeld  = input.keyShift;

    m_justJumped = false;
    m_justLanded = false;

    // Fixed 60 Hz physics loop matching Unity FixedUpdate
    m_fixedAccum = std::min(m_fixedAccum + dt, 0.1f);
    while (m_fixedAccum >= PlayerConstants::FIXED_DT) {
        moveIn.jumpPressed = m_jumpPressedLatch;
        m_jumpPressedLatch = false;

        if (moveIn.jumpPressed && m_state.grounded) {
            m_justJumped = true;
        }

        m_prevFeetPos = m_feetPos;
        const glm::vec3 desiredVel = stepPlayerKinematics(
            m_state,
            moveIn,
            fwdXZ,
            rgtXZ,
            m_feetPos.y,
            m_actualVel.y,
            PlayerConstants::FIXED_DT
        );

        const CharacterMoveResult res = physics.movePlayer(desiredVel, PlayerConstants::FIXED_DT);
        m_feetPos           = res.feetPos;
        m_actualVel         = res.actualVel;
        if (!m_wasGrounded && res.grounded && m_actualVel.y < -2.0f) {
            m_justLanded = true;
        }
        m_wasGrounded       = res.grounded;
        m_state.grounded    = res.grounded;
        m_state.headContact = res.headContact;

        m_fixedAccum -= PlayerConstants::FIXED_DT;
    }

    // Smooth display-rate camera interpolation between 60 Hz fixed ticks
    const f32 alpha = std::clamp(m_fixedAccum / PlayerConstants::FIXED_DT, 0.0f, 1.0f);
    const glm::vec3 interpFeet = m_prevFeetPos + (m_feetPos - m_prevFeetPos) * alpha;
    m_eyePos = interpFeet + glm::vec3(0.0f, 1.55f, 0.0f);
}

bool PlayerController::hasAmmoSpace(u8 typeId) const noexcept {
    for (const auto& s : m_ammo) {
        if (s.count > 0 && s.typeId == typeId && s.count < PlayerConstants::VAC_SLOT_CAPACITY) {
            return true;
        }
    }
    for (const auto& s : m_ammo) {
        if (s.count == 0) return true;
    }
    return false;
}

bool PlayerController::tryAddAmmo(u8 typeId, u32* outSlotIdx) {
    // 1. Try existing matching slot
    for (u32 i = 0; i < 4u; ++i) {
        auto& s = m_ammo[i];
        if (s.count > 0 && s.typeId == typeId && s.count < PlayerConstants::VAC_SLOT_CAPACITY) {
            ++s.count;
            if (outSlotIdx) *outSlotIdx = i;
            return true;
        }
    }
    // 2. Try empty slot
    for (u32 i = 0; i < 4u; ++i) {
        auto& s = m_ammo[i];
        if (s.count == 0) {
            s.typeId = typeId;
            s.count  = 1;
            if (outSlotIdx) *outSlotIdx = i;
            return true;
        }
    }
    return false;
}

bool PlayerController::consumeShootHeldRequest(glm::vec3& outOrigin, glm::vec3& outDir) {
    if (m_vacMode != VacMode::Shoot || m_shootTimer > 0.0f || m_launchedHeld) {
        return false;
    }
    outOrigin      = vacNozzlePosition();
    outDir         = forwardDir();
    m_shootTimer   = PlayerConstants::VAC_SHOOT_COOLDOWN;
    m_launchedHeld = true;
    m_vacFired     = true;
    return true;
}

bool PlayerController::consumeShootRequest(u8& outTypeId, glm::vec3& outOrigin, glm::vec3& outDir) {
    if (m_vacMode != VacMode::Shoot || m_shootTimer > 0.0f || m_launchedHeld) {
        return false;
    }
    AmmoSlot& slot = m_ammo[m_selectedSlot];
    if (slot.count == 0) {
        // Fallback to any non-empty slot if current is empty
        bool found = false;
        for (u32 i = 0; i < 4; ++i) {
            if (m_ammo[i].count > 0) {
                m_selectedSlot = i;
                found = true;
                break;
            }
        }
        if (!found) {
            m_shootTimer = PlayerConstants::VAC_SHOOT_COOLDOWN;
            m_vacEmpty   = true;
            return false;
        }
    }

    AmmoSlot& activeSlot = m_ammo[m_selectedSlot];
    --activeSlot.count;
    outTypeId    = activeSlot.typeId;
    outOrigin    = vacNozzlePosition();
    outDir       = forwardDir();
    m_shootTimer = PlayerConstants::VAC_SHOOT_COOLDOWN;
    m_vacFired   = true;
    return true;
}

bool PlayerController::consumeAirBurstRequest(glm::vec3& outOrigin, glm::vec3& outDir) {
    if (!m_burstPending) return false;
    m_burstPending = false;
    outOrigin = vacNozzlePosition();
    outDir    = forwardDir();
    m_vacBurst = true;
    return true;
}

} // namespace slime
