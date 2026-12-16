#pragma once

#include "core/Log.hpp"
#include "gameplay/PlayerController.hpp"
#include "physics/PhysicsWorld.hpp"
#include "platform/Window.hpp"
#include "sim/SlimeECS.hpp"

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

    // Test 5: 1:1 RubberBoneEffect (RubberType.Slime preset #5) equilibrium viscous sag = -sqrt(gravity * 0.1 / stiffness) = -sqrt(0.02)
    {
        ArenaAllocator perm;
        ArenaAllocator scratch;
        (void)perm.init(4u * 1024u * 1024u);
        (void)scratch.init(1u * 1024u * 1024u);
        SlimeWorldSoA world;
        (void)world.init(perm);
        HeightGrid flatGround; // empty -> y=0, n=(0,1,0)
        PlayerController dummyPlayer;
        SlimeSolver solver;

        world.spawn(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, SlimePhysicsConstants::RADIUS, 0u);
        world.moveMode[0]        = 0u; // IDLE so only gravity + RubberBoneEffect act
        world.modeChangeTimer[0] = 100.0f;

        // Tilt slime 45 deg around X to verify KeepUpright rights it back to upright!
        const f32 halfAng = 0.39269908f; // 45 deg / 2
        world.quatX[0] = std::sin(halfAng);
        world.quatY[0] = 0.0f;
        world.quatZ[0] = 0.0f;
        world.quatW[0] = std::cos(halfAng);

        for (int step = 0; step < 300; ++step) {
            solver.step(world, scratch, flatGround, dummyPlayer, 1.0f / 60.0f, glm::vec3(0.0f));
        }

        // Exact RubberBoneEffect equilibrium: diff * min(1, |diff|) = gravity * 0.1 = 0.02 => offset.y = -sqrt(0.02)
        const f32 expectedSag = -std::sqrt(SlimePhysicsConstants::RUBBER_GRAVITY * 0.1f / SlimePhysicsConstants::RUBBER_STIFFNESS);
        checkNear("RubberBoneEffect (Slime) Equilibrium Sag (-sqrt(0.02))", world.rubOffY[0], expectedSag, 5e-3f);

        // Verify KeepUpright restored slime upright (up.y = 1 - 2*(qx^2 + qz^2) -> 1.0)
        const f32 upY = 1.0f - 2.0f * (world.quatX[0] * world.quatX[0] + world.quatZ[0] * world.quatZ[0]);
        checkNear("KeepUpright (stability=0.7, speed=4.0) Restores Upright", upY, 1.0f, 1e-3f);

        // Test 6: SlimeRandomMove Mode.SCOOT advances slime forward along bodyForward
        world.moveMode[0]        = 1u; // SCOOT
        world.modeChangeTimer[0] = 100.0f;
        world.scootDirX[0]       = 0.0f;
        world.scootDirZ[0]       = -1.0f; // Forward in Vulkan RH
        const f32 startZ = world.posZ[0];
        for (int step = 0; step < 120; ++step) {
            solver.step(world, scratch, flatGround, dummyPlayer, 1.0f / 60.0f, glm::vec3(0.0f));
        }
        const f32 movedForward = startZ - world.posZ[0];
        checkNear("SlimeRandomMove Mode.SCOOT Forward Locomotion (>0.5m in 2s)", movedForward > 0.5f ? 1.0f : 0.0f, 1.0f, 1e-5f);

        // Test 7: 250 slimes over real Ranch HeightGrid for 10s (no wall teleports, no sky rockets, no floating!)
        HeightGrid ranchGrid;
        if (ranchGrid.load("assets_cooked/ranch_home/heightgrid.bin")) {
            world.clear();
            u32 rng = 0x51A9E123u;
            auto r01 = [&]() -> f32 {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                return static_cast<f32>(rng & 0x00FFFFFFu) * (1.0f / 16777216.0f);
            };
            while (world.count < 250u) {
                const f32 a = r01() * 6.2831853f;
                const f32 d = 2.6f + std::sqrt(r01()) * 17.5f;
                const f32 x = std::cos(a) * d;
                const f32 z = std::sin(a) * d;
                const f32 gy = ranchGrid.sampleHeightOnly(x, z);
                if (gy > 0.85f) continue;
                world.spawn(x, gy + 0.15f + r01() * 1.1f, z, (r01() - 0.5f) * 2.2f, 0.0f, (r01() - 0.5f) * 2.2f, 0.48f, 0u);
            }
            f32 maxStepDy = 0.0f;
            f32 maxAbove  = 0.0f;
            f32 maxVy     = 0.0f;
            for (int step = 0; step < 600; ++step) {
                solver.step(world, scratch, ranchGrid, dummyPlayer, 1.0f / 60.0f, glm::vec3(0.0f));
                for (u32 i = 0; i < world.count; ++i) {
                    const f32 dy = world.posY[i] - world.prevPosY[i];
                    if (dy > maxStepDy) maxStepDy = dy;
                    const f32 above = world.posY[i] - ranchGrid.sampleHeightOnly(world.posX[i], world.posZ[i]);
                    if (above > maxAbove) maxAbove = above;
                    if (world.velY[i] > maxVy) maxVy = world.velY[i];
                }
            }
            log::info("  [INFO] 250-Slime 10s Ranch Trajectory Audit: maxStepDy={:.3f}m, maxAboveGround={:.3f}m, maxVy={:.3f}m/s",
                      maxStepDy, maxAbove, maxVy);
            checkNear("Slime Anti-Teleport (maxStepDy < 0.35m)",     maxStepDy < 0.35f ? 1.0f : 0.0f, 1.0f, 1e-5f);
            checkNear("Slime Anti-SkyRocket (maxAbove < 3.5m)",      maxAbove  < 3.50f ? 1.0f : 0.0f, 1.0f, 1e-5f);
            checkNear("Slime Natural Jump Velocity (maxVy < 8.5m/s)", maxVy    < 8.50f ? 1.0f : 0.0f, 1.0f, 1e-5f);
        }

        // Test 8: 1:1 WeaponVacuum Suction (VacJoint), Consume Scale-Down, Expel Speed & SoftExplosionForce
        {
            PhysicsWorld emptyPhys;
            PlayerController vacPlayer;
            vacPlayer.init({0.0f, 0.0f, 0.0f});

            const u32 ammoBefore = vacPlayer.ammoSlots()[0].count;
            const glm::vec3 noz  = vacPlayer.vacNozzlePosition();
            const glm::vec3 fwd  = vacPlayer.forwardDir();

            world.clear();
            const glm::vec3 targetCenter = noz + fwd * 6.0f;
            world.spawn(targetCenter.x, targetCenter.y - 0.5f, targetCenter.z, 0.0f, 0.0f, 0.0f, 0.5f, 0u);
            world.moveMode[0]        = 0u;
            world.modeChangeTimer[0] = 100.0f;

            FrameInput vacIn{};
            vacIn.rightMouseDown = true;
            bool sawCaptive = false;
            bool sawConsuming = false;
            for (int step = 0; step < 240 && world.count > 0; ++step) {
                vacPlayer.update(vacIn, emptyPhys, 1.0f / 60.0f, false);
                solver.step(world, scratch, flatGround, vacPlayer, 1.0f / 60.0f, glm::vec3(0.0f));
                if (world.count > 0) {
                    if (world.vacState[0] == 1u) sawCaptive = true;
                    if (world.vacState[0] == 2u) sawConsuming = true;
                }
            }
            checkNear("WeaponVacuum VacJoint Captive State Activated",    sawCaptive ? 1.0f : 0.0f, 1.0f, 1e-5f);
            checkNear("WeaponVacuum Consume Scale-Down State Activated",  sawConsuming ? 1.0f : 0.0f, 1.0f, 1e-5f);
            checkNear("WeaponVacuum Slime Consumed into Ammo Slot",       (world.count == 0 && vacPlayer.ammoSlots()[0].count == ammoBefore + 1u) ? 1.0f : 0.0f, 1.0f, 1e-5f);

            // Expel speed (25 m/s exact) + 0.1s scale pop-out (0.2 -> 1.0)
            FrameInput shootIn{};
            shootIn.leftMouseDown = true;
            vacPlayer.update(shootIn, emptyPhys, 1.0f / 60.0f, false);
            solver.step(world, scratch, flatGround, vacPlayer, 0.001f, glm::vec3(0.0f));
            f32 expelSpeed = 0.0f;
            f32 startScale = 0.0f;
            if (world.count == 1u) {
                expelSpeed = std::sqrt(world.velX[0]*world.velX[0] + world.velY[0]*world.velY[0] + world.velZ[0]*world.velZ[0]);
                startScale = world.scaleAnim[0];
            }
            checkNear("WeaponVacuum Expel Speed (30.0 m/s)", expelSpeed, PlayerConstants::VAC_EJECT_SPEED, 0.25f);
            checkNear("WeaponVacuum Expel Start Scale (~0.2)", startScale, PlayerConstants::VAC_SHOOT_SCALE_FACTOR, 0.05f);

            // AirBurst PhysicsUtil::SoftExplosionForce (d=10m -> falloff=0.5 -> dv = 1200*0.025*0.25 = 7.5 m/s)
            world.clear();
            const glm::vec3 burstTgt = vacPlayer.vacNozzlePosition() + vacPlayer.forwardDir() * 10.0f;
            world.spawn(burstTgt.x, burstTgt.y - 0.5f, burstTgt.z, 0.0f, 0.0f, 0.0f, 0.5f, 0u);
            FrameInput burstIn{};
            burstIn.pressedE = true;
            vacPlayer.update(burstIn, emptyPhys, 1.0f / 60.0f, false);
            solver.step(world, scratch, flatGround, vacPlayer, 0.001f, glm::vec3(0.0f));
            const f32 burstSpeed = std::sqrt(world.velX[0]*world.velX[0] + world.velY[0]*world.velY[0] + world.velZ[0]*world.velZ[0]);
            checkNear("WeaponVacuum AirBurst SoftExplosionForce (7.5 m/s at 10m)", burstSpeed, 7.5f, 0.15f);
        }

        perm.shutdown();
        scratch.shutdown();
    }

    if (allPass) {
        log::info("ALL PHYSICS PARITY TESTS PASSED!");
    } else {
        log::error("PHYSICS PARITY TESTS FAILED!");
    }
    return allPass;
}

} // namespace slime
