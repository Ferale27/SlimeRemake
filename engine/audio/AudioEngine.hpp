#pragma once

#include "core/Types.hpp"

#include <filesystem>
#include <memory>

namespace slime {

class PlayerController;

// Authentic 1:1 Steam Slime Rancher audio engine powered by miniaudio, matching exact
// `SECTR_AudioCue` volume/pitch randomization ranges, smooth VacRun & JetpackRun2 fade-in/out,
// and a fixed-capacity voice pool for zero-glitch layered SFX.
class AudioEngine {
public:
    AudioEngine();
    ~AudioEngine();

    AudioEngine(const AudioEngine&)            = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    [[nodiscard]] bool init(const std::filesystem::path& audioDir, bool enableAudio);
    void shutdown();

    void update(const PlayerController& player, f32 dt, bool slimeBounced);

    void playSlotSelect();
    void playVacShoot();
    void playVacEmpty();
    void playVacBurst();
    void playVacBurstNoEnergy();
    void playVacAcquire();
    void playVacReject();
    void playVacHeld();

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace slime
