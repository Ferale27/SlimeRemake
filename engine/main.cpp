#include "core/Log.hpp"
#include "core/Types.hpp"
#include "gameplay/PhysicsParityTest.hpp"
#include "platform/Window.hpp"
#include "rhi/VulkanContext.hpp"
#include "scene/RanchScene.hpp"
#include "scene/ShowcaseScene.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

namespace {

std::filesystem::path resolvePath(const std::filesystem::path& exeDir, const std::filesystem::path& relPath) {
    if (std::filesystem::exists(relPath)) {
        return relPath;
    }
    if (std::filesystem::exists(exeDir / relPath)) {
        return exeDir / relPath;
    }
    if (std::filesystem::exists(exeDir.parent_path() / relPath)) {
        return exeDir.parent_path() / relPath;
    }
    return relPath;
}

} // namespace

int main(int argc, char** argv) {
    bool                  smokeTest    = false;
    bool                  stressTest   = false;
    bool                  phase2Viewer = false;
    bool                  testPhysics   = false;
    bool                  hasFrameLimit = false;
    slime::u32            smokeFrames   = 5;
    std::filesystem::path cliScreenshot;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--smoke-test") {
            smokeTest = true;
        } else if (arg == "--stress-test") {
            stressTest = true;
        } else if (arg == "--phase2-viewer") {
            phase2Viewer = true;
        } else if (arg == "--test-physics") {
            testPhysics = true;
        } else if (arg == "--frames" && (i + 1) < argc) {
            smokeFrames = static_cast<slime::u32>(std::strtoul(argv[++i], nullptr, 10));
            hasFrameLimit = true;
        } else if (arg == "--screenshot" && (i + 1) < argc) {
            cliScreenshot = argv[++i];
        }
    }

    if (testPhysics) {
        return slime::runPhysicsParityTests() ? 0 : 1;
    }

    const bool enableValidation = smokeTest || (SLIME_VALIDATION_DEFAULT != 0);
    const std::filesystem::path exeDir          = std::filesystem::path(argv[0]).parent_path();
    const std::filesystem::path phase1Root      = resolvePath(exeDir, "assets_cooked/phase1");
    const std::filesystem::path ranchRoot       = resolvePath(exeDir, "assets_cooked/ranch_home");
    const std::filesystem::path uiVacAudioRoot  = resolvePath(exeDir, "assets_cooked/ui_vac_audio");
    const std::filesystem::path shadersDir      = std::filesystem::exists(exeDir / "shaders")
        ? (exeDir / "shaders")
        : resolvePath(exeDir, "build/shaders");

    const slime::u32 initialSlimes = stressTest ? 5000u : 250u;

    slime::log::info("Starting SlimeEngine Phase 3 (mode={}, slimes={}, smokeTest={}, validation={})",
                     phase2Viewer ? "Phase2Viewer" : "RealRanch",
                     initialSlimes,
                     smokeTest ? "true" : "false",
                     enableValidation ? "ON" : "OFF");

    slime::Window window;
    slime::WindowDesc winDesc{};
    winDesc.title  = phase2Viewer
        ? "SlimeEngine — Phase 2 (El Reto del Slime Perfecto)"
        : "SlimeEngine — Phase 3 (El Rancho Real a 1.000 FPS)";
    winDesc.width  = 1280;
    winDesc.height = 720;

    if (!window.init(winDesc)) {
        slime::log::error("Window initialization failed");
        return 1;
    }

    slime::VulkanContext vk;
    if (!vk.init(window, enableValidation)) {
        slime::log::error("Vulkan 1.3 initialization failed");
        window.shutdown();
        return 1;
    }

    slime::ShowcaseScene phase2Scene;
    slime::RanchScene    ranchScene;

    if (phase2Viewer) {
        if (!phase2Scene.init(vk, phase1Root, shadersDir)) {
            vk.shutdown();
            window.shutdown();
            return 1;
        }
    } else {
        const bool startMouseLook = (!smokeTest && cliScreenshot.empty());
        if (!ranchScene.init(vk, phase1Root, ranchRoot, uiVacAudioRoot, shadersDir, initialSlimes, startMouseLook, !smokeTest)) {
            vk.shutdown();
            window.shutdown();
            return 1;
        }
        if (startMouseLook) {
            window.setRelativeMouseMode(true);
        }
    }

    slime::u32 framesRendered = 0;
    bool       renderOk       = true;
    auto       benchStart     = std::chrono::steady_clock::now();
    auto       lastTime       = benchStart;
    slime::f32 maxSolverMs    = 0.0f;
    slime::f32 sumSolverMs    = 0.0f;

    while (!window.shouldClose()) {
        window.pollEvents();
        if (window.shouldClose()) {
            break;
        }

        const auto now = std::chrono::steady_clock::now();
        const slime::f32 dt = std::chrono::duration<slime::f32>(now - lastTime).count();
        lastTime = now;

        const slime::f32 stepDt = smokeTest ? 0.016f : dt;
        if (phase2Viewer) {
            phase2Scene.update(window.input(), stepDt);
        } else {
            ranchScene.update(window, window.input(), stepDt);
            sumSolverMs += ranchScene.lastSolverMs();
            if (ranchScene.lastSolverMs() > maxSolverMs) {
                maxSolverMs = ranchScene.lastSolverMs();
            }
        }

        std::filesystem::path shotPath;
        const std::filesystem::path* shotPtr = nullptr;

        if (window.input().pressedScreenshot) {
            shotPath = phase1Root / (phase2Viewer ? "captures/slime_engine_phase2.png" : "captures/ranch_phase3_live.png");
            shotPtr  = &shotPath;
        } else if (!cliScreenshot.empty() && (framesRendered + 1) == smokeFrames) {
            shotPath = cliScreenshot;
            shotPtr  = &shotPath;
        }

        if (!vk.prepareSwapchain(window)) {
            continue;
        }
        if (!phase2Viewer) {
            if (!ranchScene.ensurePostSize(vk, vk.swapchainExtent())) {
                renderOk = false;
                break;
            }
        }

        if (!vk.drawFrame(
                window,
                [&](VkCommandBuffer cmd, slime::u32 frameIdx, VkExtent2D extent) {
                    if (phase2Viewer) {
                        phase2Scene.render(cmd, frameIdx, extent);
                    } else {
                        ranchScene.render(cmd, frameIdx, extent);
                    }
                },
                shotPtr,
                [&](VkCommandBuffer cmd, slime::u32 frameIdx, VkExtent2D extent) {
                    if (!phase2Viewer) {
                        ranchScene.renderShadowPass(vk, cmd, frameIdx, extent);
                    }
                },
                /*useSwapchainDepth=*/phase2Viewer)) {
            renderOk = false;
            break;
        }
        ++framesRendered;

        if ((smokeTest || hasFrameLimit || !cliScreenshot.empty()) && framesRendered >= smokeFrames) {
            break;
        }
    }

    const auto benchEnd = std::chrono::steady_clock::now();
    const slime::f32 totalSec = std::chrono::duration<slime::f32>(benchEnd - benchStart).count();
    const slime::f32 avgFps   = (totalSec > 0.0f) ? (static_cast<slime::f32>(framesRendered) / totalSec) : 0.0f;
    const slime::f32 avgSolverMs = (framesRendered > 0) ? (sumSolverMs / static_cast<slime::f32>(framesRendered)) : 0.0f;

    const std::string gpuName = vk.gpuName();
    if (!phase2Viewer) {
        slime::log::info("Phase 3 Stats: Slimes={}, AvgFPS={:.1f}, AvgAVX2SolverMs={:.3f} ms, PeakAVX2SolverMs={:.3f} ms",
                         ranchScene.slimeCount(), avgFps, avgSolverMs, maxSolverMs);
        const auto& gt = vk.gpuTimingStats();
        if (gt.sampleCount > 0) {
            const double inv = 1.0 / static_cast<double>(gt.sampleCount);
            slime::log::info("GPU Timings ({} samples): Total={:.3f} ms | CSM={:.3f} ms | MainHDR={:.3f} ms | GTAO={:.3f} ms | Bloom={:.3f} ms | Composite={:.3f} ms",
                             gt.sampleCount,
                             gt.totalMs * inv, gt.csmMs * inv, gt.mainHdrMs * inv,
                             gt.gtaoMs * inv, gt.bloomMs * inv, gt.compositeMs * inv);
        }
        ranchScene.shutdown(vk);
    } else {
        phase2Scene.shutdown(vk);
    }
    vk.shutdown();
    window.shutdown();

    const slime::u32 valErrors   = vk.validationErrorCount();
    const slime::u32 valWarnings = vk.validationWarningCount();

    slime::log::info("Shutdown complete | GPU='{}' | frames={} | validationErrors={} | validationWarnings={}",
                     gpuName, framesRendered, valErrors, valWarnings);

    if (!renderOk || valErrors > 0 || valWarnings > 0) {
        slime::log::error("SlimeEngine exited with errors (renderOk={}, valErrors={}, valWarnings={})",
                          renderOk, valErrors, valWarnings);
        return 1;
    }

    if (smokeTest) {
        slime::log::info("SMOKE TEST PASSED (0 Vulkan validation errors, 0 warnings)");
    }
    return 0;
}
