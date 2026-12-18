#include "audio/AudioEngine.hpp"
#include "core/Log.hpp"
#include "gameplay/PlayerController.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4127 4244 4245 4267 4324 4456 4457 4458 4459 4701 4703 4706)
#endif
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_FLAC
#define MA_NO_MP3
#include <miniaudio.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace slime {

namespace {

enum class ClipId : u32 {
    VacInit = 0,
    VacEnd,
    VacShoot,
    VacEmpty,
    VacBurst,
    VacClogged,
    VacAcquire,
    VacReject,
    SlotSelect,
    Jump,
    Land,
    Step0,
    Step1,
    Step2,
    Bounce0,
    Bounce1,
    Bounce2,
    Bounce3,
    Count,
};

struct CueSpec {
    ClipId clip;
    f32    volMin;
    f32    volMax;
    f32    pitchMin;
    f32    pitchMax;
};

// Exact `SECTR_AudioCue` volume & pitch tables extracted from Steam `level3`
constexpr CueSpec CUE_VAC_START         = {ClipId::VacInit,    0.700f, 0.700f, 0.900f, 1.000f};
constexpr CueSpec CUE_VAC_END           = {ClipId::VacEnd,     0.250f, 0.250f, 1.000f, 1.000f};
constexpr CueSpec CUE_VAC_SHOOT         = {ClipId::VacShoot,   0.450f, 0.550f, 0.800f, 1.100f};
constexpr CueSpec CUE_VAC_SHOOT_EMPTY   = {ClipId::VacEmpty,   0.500f, 0.600f, 0.600f, 0.640f};
constexpr CueSpec CUE_VAC_AMMO_SELECT   = {ClipId::SlotSelect, 1.000f, 1.000f, 1.000f, 1.000f};
constexpr CueSpec CUE_VAC_PULSE         = {ClipId::VacBurst,   0.700f, 0.700f, 0.980f, 1.020f};
constexpr CueSpec CUE_VAC_PULSE_NO_EN   = {ClipId::VacEmpty,   0.500f, 0.600f, 0.600f, 0.640f};
constexpr CueSpec CUE_VAC_CLOGGED       = {ClipId::VacClogged, 0.700f, 0.700f, 0.980f, 1.020f};
constexpr CueSpec CUE_VAC_ACQUIRE       = {ClipId::VacAcquire, 0.489f, 0.589f, 0.900f, 1.300f};
constexpr CueSpec CUE_VAC_REJECT        = {ClipId::VacReject,  0.450f, 0.550f, 1.500f, 2.000f};
constexpr CueSpec CUE_PLAYER_JUMP       = {ClipId::Jump,       0.550f, 0.620f, 0.950f, 1.050f};
constexpr CueSpec CUE_PLAYER_LAND       = {ClipId::Land,       0.520f, 0.600f, 0.940f, 1.060f};

} // namespace

struct AudioEngine::Impl {
    static constexpr u32 VOICE_POOL_SIZE = 24u;
    static constexpr u32 CLIP_COUNT      = static_cast<u32>(ClipId::Count);

    struct LoopChannel {
        ma_sound sound{};
        bool     valid      = false;
        bool     targetOn   = false;
        f32      fadeLevel  = 0.0f;
        f32      baseVol    = 0.7f;
        f32      fadeInSec  = 0.5f;
        f32      fadeOutSec = 0.5f;
    };

    struct VoiceSlot {
        ma_sound sound{};
        bool     initialized = false;
    };

    ma_engine engine{};
    bool      initialized = false;
    bool      enabled     = false;

    ma_sound    musicRanch{};
    bool        hasMusicRanch = false;
    LoopChannel vacLoop{};
    LoopChannel jetpackLoop{};

    // Pre-decoded master templates for instant zero-I/O `ma_sound_init_copy`
    std::array<ma_sound, CLIP_COUNT>   clipMasters{};
    std::array<bool, CLIP_COUNT>       clipLoaded{};
    std::array<VoiceSlot, VOICE_POOL_SIZE> voices{};
    u32                                nextVoiceCursor = 0;

    u32     rngState       = 0x51A13E7Du;
    VacMode prevVacMode    = VacMode::None;
    f32     stepAccum      = 0.0f;
    u32     stepIdx        = 0;
    f32     bounceCooldown = 0.0f;
    u32     bounceIdx      = 0;

    [[nodiscard]] f32 rand01() noexcept {
        // Fast deterministic xorshift32
        u32 x = rngState;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        rngState = x;
        return static_cast<f32>(x & 0x00FFFFFFu) / static_cast<f32>(0x01000000u);
    }

    [[nodiscard]] f32 randRange(f32 lo, f32 hi) noexcept {
        return (hi <= lo) ? lo : (lo + (hi - lo) * rand01());
    }

    void loadMaster(const std::filesystem::path& dir, ClipId id, const char* filename) {
        const auto p = dir / filename;
        if (!std::filesystem::exists(p)) return;
        const u32 idx = static_cast<u32>(id);
        const std::string s = p.string();
        if (ma_sound_init_from_file(
                &engine,
                s.c_str(),
                MA_SOUND_FLAG_DECODE | MA_SOUND_FLAG_NO_SPATIALIZATION,
                nullptr,
                nullptr,
                &clipMasters[idx]) == MA_SUCCESS) {
            clipLoaded[idx] = true;
        }
    }

    void playCue(const CueSpec& cue) {
        if (!initialized || !enabled) return;
        const u32 ci = static_cast<u32>(cue.clip);
        if (ci >= CLIP_COUNT || !clipLoaded[ci]) return;

        // Pick a finished voice first; otherwise round-robin steal oldest
        u32 chosen = VOICE_POOL_SIZE;
        for (u32 k = 0; k < VOICE_POOL_SIZE; ++k) {
            const u32 idx = (nextVoiceCursor + k) % VOICE_POOL_SIZE;
            if (!voices[idx].initialized || !ma_sound_is_playing(&voices[idx].sound)) {
                chosen = idx;
                break;
            }
        }
        if (chosen == VOICE_POOL_SIZE) {
            chosen = nextVoiceCursor;
        }
        nextVoiceCursor = (chosen + 1u) % VOICE_POOL_SIZE;

        auto& slot = voices[chosen];
        if (slot.initialized) {
            ma_sound_stop(&slot.sound);
            ma_sound_uninit(&slot.sound);
            slot.initialized = false;
        }

        if (ma_sound_init_copy(&engine, &clipMasters[ci], MA_SOUND_FLAG_NO_SPATIALIZATION, nullptr, &slot.sound) != MA_SUCCESS) {
            return;
        }
        slot.initialized = true;
        ma_sound_set_volume(&slot.sound, randRange(cue.volMin, cue.volMax));
        ma_sound_set_pitch(&slot.sound, randRange(cue.pitchMin, cue.pitchMax));
        ma_sound_start(&slot.sound);
    }

    void updateLoopChannel(LoopChannel& ch, bool active, f32 dt, f32 pitchMin, f32 pitchMax) {
        if (!ch.valid) return;
        if (active && !ch.targetOn) {
            ch.targetOn = true;
            if (!ma_sound_is_playing(&ch.sound)) {
                ma_sound_seek_to_pcm_frame(&ch.sound, 0);
                ma_sound_set_pitch(&ch.sound, randRange(pitchMin, pitchMax));
                ma_sound_set_volume(&ch.sound, ch.fadeLevel * ch.baseVol);
                ma_sound_start(&ch.sound);
            }
        } else if (!active && ch.targetOn) {
            ch.targetOn = false;
        }

        if (ch.targetOn) {
            const f32 rate = (ch.fadeInSec > 1e-4f) ? (1.0f / ch.fadeInSec) : 100.0f;
            ch.fadeLevel   = std::min(1.0f, ch.fadeLevel + dt * rate);
            ma_sound_set_volume(&ch.sound, ch.fadeLevel * ch.baseVol);
        } else if (ch.fadeLevel > 0.0f) {
            const f32 rate = (ch.fadeOutSec > 1e-4f) ? (1.0f / ch.fadeOutSec) : 100.0f;
            ch.fadeLevel   = std::max(0.0f, ch.fadeLevel - dt * rate);
            ma_sound_set_volume(&ch.sound, ch.fadeLevel * ch.baseVol);
            if (ch.fadeLevel <= 0.001f && ma_sound_is_playing(&ch.sound)) {
                ma_sound_stop(&ch.sound);
            }
        }
    }
};

AudioEngine::AudioEngine()  = default;
AudioEngine::~AudioEngine() { shutdown(); }

bool AudioEngine::init(const std::filesystem::path& audioDir, bool enableAudio) {
    shutdown();
    m_impl          = std::make_unique<Impl>();
    m_impl->enabled = enableAudio;

    if (!enableAudio) {
        return true;
    }

    ma_engine_config cfg = ma_engine_config_init();
    cfg.channels         = 2;
    cfg.sampleRate       = 48000;
    const ma_result res  = ma_engine_init(&cfg, &m_impl->engine);
    if (res != MA_SUCCESS) {
        log::warn("AudioEngine: ma_engine_init failed ({}) — continuing muted", static_cast<int>(res));
        m_impl->enabled = false;
        return true;
    }
    m_impl->initialized = true;
    ma_engine_set_volume(&m_impl->engine, 0.78f);

    // Pre-decode all extracted Steam WAV one-shot masters
    m_impl->loadMaster(audioDir, ClipId::VacInit,    "vac_initiate_01.wav");
    m_impl->loadMaster(audioDir, ClipId::VacEnd,     "vac_end_01.wav");
    m_impl->loadMaster(audioDir, ClipId::VacShoot,   "vac_shoot_01.wav");
    m_impl->loadMaster(audioDir, ClipId::VacEmpty,   "vac_emptyshot.wav");
    m_impl->loadMaster(audioDir, ClipId::VacBurst,   "vac_pulse_01.wav");
    m_impl->loadMaster(audioDir, ClipId::VacClogged, "vac_pulse_04.wav");
    m_impl->loadMaster(audioDir, ClipId::VacAcquire, "slime_despawn_04.wav");
    m_impl->loadMaster(audioDir, ClipId::VacReject,  "largo_jump_03.wav");
    m_impl->loadMaster(audioDir, ClipId::SlotSelect, "vac_ammo_select.wav");
    m_impl->loadMaster(audioDir, ClipId::Jump,       "player_jump_02.wav");
    m_impl->loadMaster(audioDir, ClipId::Land,       "player_jump_land_01.wav");
    m_impl->loadMaster(audioDir, ClipId::Step0,      "step_dirt_01.wav");
    m_impl->loadMaster(audioDir, ClipId::Step1,      "step_dirt_02.wav");
    m_impl->loadMaster(audioDir, ClipId::Step2,      "step_dirt_03.wav");
    m_impl->loadMaster(audioDir, ClipId::Bounce0,    "slime_bounce_01.wav");
    m_impl->loadMaster(audioDir, ClipId::Bounce1,    "slime_bounce_02.wav");
    m_impl->loadMaster(audioDir, ClipId::Bounce2,    "slime_bounce_03.wav");
    m_impl->loadMaster(audioDir, ClipId::Bounce3,    "slime_bounce_04.wav");

    // Start iconic Steam Ranch background theme in gentle loop
    const auto pMusic = audioDir / "musicRanchTheme.wav";
    if (std::filesystem::exists(pMusic)) {
        const std::string s = pMusic.string();
        if (ma_sound_init_from_file(
                &m_impl->engine,
                s.c_str(),
                MA_SOUND_FLAG_STREAM | MA_SOUND_FLAG_NO_SPATIALIZATION,
                nullptr,
                nullptr,
                &m_impl->musicRanch) == MA_SUCCESS) {
            ma_sound_set_looping(&m_impl->musicRanch, MA_TRUE);
            ma_sound_set_volume(&m_impl->musicRanch, 0.28f);
            ma_sound_start(&m_impl->musicRanch);
            m_impl->hasMusicRanch = true;
        }
    }

    // Prepare looping `VacRun` (`vac_sustained_02.wav`, vol=0.713, pitch=[0.90..1.10], fadeIn=0.66s, fadeOut=0.66s)
    const auto pVacLoop = audioDir / "vac_sustained_02.wav";
    if (std::filesystem::exists(pVacLoop)) {
        const std::string s = pVacLoop.string();
        if (ma_sound_init_from_file(
                &m_impl->engine,
                s.c_str(),
                MA_SOUND_FLAG_DECODE | MA_SOUND_FLAG_NO_SPATIALIZATION,
                nullptr,
                nullptr,
                &m_impl->vacLoop.sound) == MA_SUCCESS) {
            ma_sound_set_looping(&m_impl->vacLoop.sound, MA_TRUE);
            ma_sound_set_volume(&m_impl->vacLoop.sound, 0.0f);
            m_impl->vacLoop.valid      = true;
            m_impl->vacLoop.baseVol    = 0.713f;
            m_impl->vacLoop.fadeInSec  = 0.660f;
            m_impl->vacLoop.fadeOutSec = 0.660f;
        }

        // Prepare looping `JetpackRun2` (exact Steam level3: `vac_sustained_02.wav`, vol=0.650, pitch=[1.939..2.000], fadeIn=0.20s, fadeOut=0.66s)
        if (ma_sound_init_from_file(
                &m_impl->engine,
                s.c_str(),
                MA_SOUND_FLAG_DECODE | MA_SOUND_FLAG_NO_SPATIALIZATION,
                nullptr,
                nullptr,
                &m_impl->jetpackLoop.sound) == MA_SUCCESS) {
            ma_sound_set_looping(&m_impl->jetpackLoop.sound, MA_TRUE);
            ma_sound_set_volume(&m_impl->jetpackLoop.sound, 0.0f);
            m_impl->jetpackLoop.valid      = true;
            m_impl->jetpackLoop.baseVol    = 0.650f;
            m_impl->jetpackLoop.fadeInSec  = 0.200f;
            m_impl->jetpackLoop.fadeOutSec = 0.660f;
        }
    }

    log::info("AudioEngine: initialized 1:1 Steam SECTR cues + 24-voice pool ({})", audioDir.string());
    return true;
}

void AudioEngine::shutdown() {
    if (!m_impl) return;
    for (auto& v : m_impl->voices) {
        if (v.initialized) {
            ma_sound_stop(&v.sound);
            ma_sound_uninit(&v.sound);
            v.initialized = false;
        }
    }
    for (u32 i = 0; i < Impl::CLIP_COUNT; ++i) {
        if (m_impl->clipLoaded[i]) {
            ma_sound_uninit(&m_impl->clipMasters[i]);
            m_impl->clipLoaded[i] = false;
        }
    }
    if (m_impl->jetpackLoop.valid) {
        ma_sound_uninit(&m_impl->jetpackLoop.sound);
        m_impl->jetpackLoop.valid = false;
    }
    if (m_impl->vacLoop.valid) {
        ma_sound_uninit(&m_impl->vacLoop.sound);
        m_impl->vacLoop.valid = false;
    }
    if (m_impl->hasMusicRanch) {
        ma_sound_uninit(&m_impl->musicRanch);
        m_impl->hasMusicRanch = false;
    }
    if (m_impl->initialized) {
        ma_engine_uninit(&m_impl->engine);
        m_impl->initialized = false;
    }
    m_impl.reset();
}

void AudioEngine::update(const PlayerController& player, f32 dt, bool slimeBounced) {
    if (!m_impl || !m_impl->initialized || !m_impl->enabled) return;

    // 1. Vacpack suction state machine (`WeaponVacuum::VacAudioHandler`: VacStart + VacRun 0.66s fade + VacEnd)
    const VacMode mode   = player.vacMode();
    const bool    vacOn  = (mode == VacMode::Vac);
    if (vacOn && m_impl->prevVacMode != VacMode::Vac) {
        m_impl->playCue(CUE_VAC_START);
    } else if (!vacOn && m_impl->prevVacMode == VacMode::Vac) {
        m_impl->playCue(CUE_VAC_END);
    }
    m_impl->prevVacMode = mode;
    m_impl->updateLoopChannel(m_impl->vacLoop, vacOn, dt, 0.900f, 1.100f);

    // 2. EnergyJetpack loop (`JetpackRun2`: vac_sustained_02 @ pitch [1.939..2.000], fadeIn=0.20s, fadeOut=0.66s)
    m_impl->updateLoopChannel(m_impl->jetpackLoop, player.isJetpackActive(), dt, 1.939f, 2.000f);

    // 3. Player jump / landing / dirt footsteps
    if (player.justJumped()) {
        m_impl->playCue(CUE_PLAYER_JUMP);
        m_impl->stepAccum = 0.0f;
    } else if (player.justLanded()) {
        m_impl->playCue(CUE_PLAYER_LAND);
        m_impl->stepAccum = 0.0f;
    }

    if (player.isGrounded()) {
        const glm::vec3 v = player.velocity();
        const f32 horizSpeed = std::sqrt(v.x * v.x + v.z * v.z);
        if (horizSpeed > 1.2f) {
            m_impl->stepAccum += horizSpeed * dt;
            if (m_impl->stepAccum >= 2.35f) {
                m_impl->stepAccum = 0.0f;
                const ClipId stepClips[3] = {ClipId::Step0, ClipId::Step1, ClipId::Step2};
                m_impl->playCue({stepClips[m_impl->stepIdx % 3u], 0.35f, 0.45f, 0.90f, 1.10f});
                ++m_impl->stepIdx;
            }
        } else {
            m_impl->stepAccum = std::min(m_impl->stepAccum, 1.4f);
        }
    }

    // 4. Ambient slime bounce pops (rate-limited, gentle volume + pitch spread)
    m_impl->bounceCooldown = std::max(0.0f, m_impl->bounceCooldown - dt);
    if (slimeBounced && m_impl->bounceCooldown <= 0.0f) {
        const ClipId bounceClips[4] = {ClipId::Bounce0, ClipId::Bounce1, ClipId::Bounce2, ClipId::Bounce3};
        m_impl->playCue({bounceClips[m_impl->bounceIdx % 4u], 0.22f, 0.30f, 0.88f, 1.15f});
        ++m_impl->bounceIdx;
        m_impl->bounceCooldown = 0.42f;
    }
}

void AudioEngine::playSlotSelect()       { if (m_impl) m_impl->playCue(CUE_VAC_AMMO_SELECT); }
void AudioEngine::playVacShoot()         { if (m_impl) m_impl->playCue(CUE_VAC_SHOOT); }
void AudioEngine::playVacEmpty()         { if (m_impl) m_impl->playCue(CUE_VAC_SHOOT_EMPTY); }
void AudioEngine::playVacBurst()         { if (m_impl) m_impl->playCue(CUE_VAC_PULSE); }
void AudioEngine::playVacBurstNoEnergy() { if (m_impl) m_impl->playCue(CUE_VAC_PULSE_NO_EN); }
void AudioEngine::playVacAcquire()       { if (m_impl) m_impl->playCue(CUE_VAC_ACQUIRE); }
void AudioEngine::playVacReject()        { if (m_impl) m_impl->playCue(CUE_VAC_REJECT); }
void AudioEngine::playVacHeld()          { if (m_impl) m_impl->playCue(CUE_VAC_CLOGGED); }

} // namespace slime
