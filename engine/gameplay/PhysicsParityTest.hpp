#pragma once

#include "core/Log.hpp"
#include "gameplay/PlayerController.hpp"

#include <cmath>

namespace slime {

// Headless verification required by .agents/skills/port-system/SKILL.md:
// validates numeric parity against vp_FPController.cs and EnergyJetpack.cs.
[[nodiscard]] inline bool runPhysicsParityTests() {
    using namespace PlayerConstants;

    bool allPass = true;
    auto checkNear = [&](const char* name, f32 actual, f32 expected, f32 eps) {
        const f32 diff = std::abs(actual - expected);
        if (diff <= eps) {
            log::info("  [PASS] {} | actual={:.6f}, expected={:.6f}", name, actual, expected);
        } else {
            log::error("  [FAIL] {} | actual={:.6f}, expected={:.6f} (diff={:.6f} > {})",
                       name, actual, expected, diff, eps);
            allPass = false;
        }
    };

    log::info("Running Phase 3 port-system Headless Physics Parity Tests...");

    // Test 1: vp_FPController walk terminal throttle = (MotorAcceleration * 0.1) / MotorDamping
    {
        PlayerKinematicsState st{};
        st.grounded = true;
        PlayerMoveInputs in{};
        in.moveForward = 1.0f;
        const glm::vec3 fwd{0.0f, 0.0f, 1.0f};
        const glm::vec3 rgt{-1.0f, 0.0f, 0.0f};
        for (int i = 0; i < 200; ++i) {
            (void)stepPlayerKinematics(st, in, fwd, rgt, 0.0f, 0.0f, FIXED_DT);
        }
        const f32 expectedThrottle = (MOTOR_ACCELERATION * 0.1f) / MOTOR_DAMPING;
        checkNear("vp_FPController Forward Terminal Throttle", st.motorThrottle.z, expectedThrottle, 1e-4f);
    }

    // Test 2: Backwards speed multiplier = 0.65
    {
        PlayerKinematicsState st{};
        st.grounded = true;
        PlayerMoveInputs in{};
        in.moveForward = -1.0f;
        const glm::vec3 fwd{0.0f, 0.0f, 1.0f};
        const glm::vec3 rgt{-1.0f, 0.0f, 0.0f};
        for (int i = 0; i < 200; ++i) {
            (void)stepPlayerKinematics(st, in, fwd, rgt, 0.0f, 0.0f, FIXED_DT);
        }
        const f32 expectedBack = -((MOTOR_ACCELERATION * 0.1f) / MOTOR_DAMPING) * MOTOR_BACKWARDS_SPEED;
        checkNear("vp_FPController Backwards Ratio (0.65x)", st.motorThrottle.z, expectedBack, 1e-4f);
    }

    // Test 3: EnergyJetpack minimum start threshold = 24.985f & initial cost = 10.0f
    {
        PlayerKinematicsState st{};
        st.grounded = false;
        st.energy   = 24.5f; // Below 24.985
        PlayerMoveInputs in{};
        in.jumpHeld = true;
        const glm::vec3 fwd{0.0f, 0.0f, 1.0f};
        const glm::vec3 rgt{-1.0f, 0.0f, 0.0f};
        (void)stepPlayerKinematics(st, in, fwd, rgt, 2.0f, -0.5f, FIXED_DT);
        checkNear("EnergyJetpack Reject Below 24.985", st.jetpackActive ? 1.0f : 0.0f, 0.0f, 1e-5f);

        st.energy = 30.0f; // Above 24.985
        (void)stepPlayerKinematics(st, in, fwd, rgt, 2.0f, -0.5f, FIXED_DT);
        checkNear("EnergyJetpack Start Above 24.985", st.jetpackActive ? 1.0f : 0.0f, 1.0f, 1e-5f);
        const f32 expectedEnergyAfter1Tick = 30.0f - JETPACK_INIT_ENERGY_USED - FIXED_DT * JETPACK_ENERGY_PER_SEC;
        checkNear("EnergyJetpack Init + Drain Per Tick", st.energy, expectedEnergyAfter1Tick, 1e-4f);
        checkNear("EnergyJetpack HoverY (posY + 7.0 - 2.2)", st.hoverY, 2.0f + 4.8f, 1e-4f);
    }

    // Test 4: EnergyJetpack DownwardExtraGravity(y, yVel) exact formula
    {
        checkNear("DownwardExtraGravity below hoverY", computeJetpackDownwardExtraGravity(5.0f, 6.8f, 3.0f), 0.0f, 1e-6f);
        checkNear("DownwardExtraGravity above hoverY (fast)", computeJetpackDownwardExtraGravity(8.8f, 6.8f, 2.0f), 2.0f * 0.1f * 2.0f, 1e-5f);
        checkNear("DownwardExtraGravity above hoverY (clamped 0.5)", computeJetpackDownwardExtraGravity(8.8f, 6.8f, 0.1f), 2.0f * 0.1f * 0.5f, 1e-5f);
    }

    if (allPass) {
        log::info("ALL PHYSICS PARITY TESTS PASSED!");
    } else {
        log::error("PHYSICS PARITY TESTS FAILED!");
    }
    return allPass;
}

} // namespace slime
