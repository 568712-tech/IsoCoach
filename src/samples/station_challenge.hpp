#pragma once

#include "engine/engine.hpp"

#include <array>
#include <cstddef>
#include <optional>

namespace diver::samples {

struct WalkCamera;
enum class PulseZone { Left, Right };

class StationChallenge {
public:
    explicit StationChallenge(AudioMixer* audio = nullptr) : audio_(audio) {}
    StationChallenge(const StationChallenge&) = delete;
    StationChallenge& operator=(const StationChallenge&) = delete;

    void update(const FrameInput& input, const WalkCamera& camera);
    void drawHud(const WalkCamera& camera, bool menuOpen, bool mouseCaptured, const Engine& engine);

    bool active() const { return active_; }
    bool selectionMenuOpen() const;
    std::optional<PulseZone> targetZone() const;
    static constexpr float zoneRadius = 0.96f;
    static constexpr std::array<float, 3> zoneCenter(PulseZone zone) {
        return {zone == PulseZone::Left ? -3.45f : 3.42f, 0.052f, 2.65f};
    }
    float pumpPower() const;
    std::array<float, 3> lampTint(PulseZone zone) const;

private:
    enum class Phase { Ready, Rest, Countdown, Burst, Complete };
    enum class Retry { None, MissedQuota, WrongButton, LeftZone, ClickedDuringRest };
    static constexpr std::size_t roundsPerPedestal = 3;
    static constexpr std::size_t roundCount = 2 * roundsPerPedestal;

    struct Difficulty {
        const char* label;
        int firstQuota;
        double pulseSeconds;
        double countdownSeconds;
    };
    static constexpr std::array difficulties{
        Difficulty{"Easy", 5, 3.0, 1.25},
        Difficulty{"Standard", 6, 2.5, 0.95},
        Difficulty{"Hard", 8, 2.0, 0.65},
    };

    void start(Retry reason = Retry::None);
    PulseZone pulseZone() const;
    MouseAction pulseButton() const;
    int pulseQuota() const;
    void startBurst();
    void advance(double seconds);
    void press(MouseAction button);
    void retryPulse(Retry reason);
    void cue(float frequency, float seconds, float delay = 0.0f);
    void drawDifficulty(const Engine& engine);
    void drawPanel(const WalkCamera& camera, bool menuOpen, bool mouseCaptured, const Engine& engine);

    AudioMixer* audio_;
    bool active_{};
    bool playRequested_{};
    Phase phase_{Phase::Ready};
    Retry retry_{};
    std::array<MouseAction, roundCount> roundButtons_{};
    std::size_t round_{};
    std::size_t difficulty_{1};
    std::array<std::size_t, difficulties.size()> bestRounds_{};
    int clicks_{};
    double timeLeft_{};
    double peakCps_{};
};

}
