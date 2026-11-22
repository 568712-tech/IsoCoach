#include "samples/station_challenge.hpp"
#include "samples/walk_camera.hpp"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace diver::samples {
namespace {

constexpr ImVec4 teal{0.40f, 0.89f, 0.77f, 1.0f};
constexpr ImVec4 amber{1.0f, 0.72f, 0.35f, 1.0f};
constexpr ImVec4 track{0.09f, 0.17f, 0.22f, 1.0f};

const char* buttonLabel(MouseAction button) {
    return button == MouseAction::Primary ? "LEFT CLICK" : "RIGHT CLICK";
}

const char* pedestalName(PulseZone zone) {
    return zone == PulseZone::Left ? "Left pedestal" : "Right pedestal";
}

float zoneDistance(const WalkCamera& camera, PulseZone zone) {
    const auto center = StationChallenge::zoneCenter(zone);
    return std::hypot(center[0] - camera.x, center[2] - camera.z);
}

void drawMeter(float fraction, ImVec4 color, float height, int segments = 1) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    if (width <= 0.0f) return;
    ImGui::Dummy({width, height});
    auto* draw = ImGui::GetWindowDrawList();
    const float step = width / static_cast<float>(segments);
    const float gap = segments == 1 ? 0.0f : std::min(4.0f, step * 0.3f);
    const float progress = std::clamp(fraction, 0.0f, 1.0f) * static_cast<float>(segments);
    for (int i = 0; i < segments; ++i) {
        const float x = origin.x + step * static_cast<float>(i);
        const float length = step - gap;
        const float fill = length * std::clamp(progress - static_cast<float>(i), 0.0f, 1.0f);
        draw->AddRectFilled({x, origin.y}, {x + length, origin.y + height},
                            ImGui::GetColorU32(track), 2.0f);
        if (fill > 0.0f) {
            draw->AddRectFilled({x, origin.y}, {x + fill, origin.y + height},
                                ImGui::GetColorU32(color), 2.0f);
        }
    }
}

}

StationChallenge::~StationChallenge() {
    if (audio_) SDL_DestroyAudioStream(audio_);
    if (audioInitialized_) SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

void StationChallenge::start(Retry reason) {
    phase_ = Phase::Rest;
    retry_ = reason;
    round_ = 0;
    clicks_ = 0;
    peakCps_ = 0;
    for (auto& button : roundButtons_) {
        button = SDL_rand(2) == 0 ? MouseAction::Primary : MouseAction::Secondary;
    }
    playTone(reason == Retry::None ? 294.0f : 160.0f, 0.12f);
}

PulseZone StationChallenge::pulseZone() const {
    return round_ < roundsPerPedestal ? PulseZone::Right : PulseZone::Left;
}

MouseAction StationChallenge::pulseButton() const {
    return roundButtons_[round_];
}

int StationChallenge::pulseQuota() const {
    return difficulties[difficulty_].firstQuota + static_cast<int>(round_);
}

void StationChallenge::startBurst() {
    phase_ = Phase::Burst;
    retry_ = Retry::None;
    clicks_ = 0;
    timeLeft_ = difficulties[difficulty_].pulseSeconds;
    playTone(pulseButton() == MouseAction::Primary ? 523.25f : 659.25f, 0.065f);
}

void StationChallenge::advance(double seconds) {
    while (phase_ == Phase::Countdown || phase_ == Phase::Burst) {
        if (seconds < timeLeft_) {
            timeLeft_ -= seconds;
            return;
        }
        seconds -= timeLeft_;
        if (phase_ == Phase::Countdown) {
            startBurst();
        } else {
            retryPulse(Retry::MissedQuota);
        }
    }
}

void StationChallenge::press(MouseAction button) {
    if (phase_ == Phase::Rest || phase_ == Phase::Countdown) {
        start(Retry::ClickedDuringRest);
        return;
    }
    if (phase_ != Phase::Burst) return;
    if (button != pulseButton()) {
        start(Retry::WrongButton);
        return;
    }
    if (++clicks_ < pulseQuota()) return;

    peakCps_ = std::max(peakCps_, static_cast<double>(clicks_) /
        std::max(0.01, difficulties[difficulty_].pulseSeconds - timeLeft_));
    ++round_;
    auto& best = bestRounds_[difficulty_];
    best = std::max(best, round_);
    if (round_ == roundCount) {
        phase_ = Phase::Complete;
        playTone(659.25f, 0.09f);
        playTone(880.0f, 0.22f);
        return;
    }
    if (round_ == roundsPerPedestal) {
        phase_ = Phase::Rest;
    } else {
        phase_ = Phase::Countdown;
        timeLeft_ = difficulties[difficulty_].countdownSeconds;
    }
    playTone(349.23f, 0.06f);
}

void StationChallenge::retryPulse(Retry reason) {
    phase_ = Phase::Rest;
    retry_ = reason;
    playTone(160.0f, 0.16f);
}

void StationChallenge::update(const FrameInput& input, const WalkCamera& camera) {
    const bool play = std::exchange(playRequested_, false);
    if (input.minigamePressed) {
        active_ = !active_;
        return;
    }
    if (!active_ || input.gameplayPaused) return;
    const bool canChooseDifficulty = selectionMenuOpen();
    if (canChooseDifficulty && input.difficultySelection && *input.difficultySelection < difficulties.size()) {
        difficulty_ = *input.difficultySelection;
    }
    if (input.restartPressed || ((play || input.startPressed) && canChooseDifficulty)) {
        start();
        return;
    }
    if ((phase_ == Phase::Countdown || phase_ == Phase::Burst) &&
        zoneDistance(camera, pulseZone()) > zoneRadius) {
        retryPulse(Retry::LeftZone);
        return;
    }

    // Process E and mouse presses in timestamp order so arming and rest clicks agree.
    double cursor = input.actionFrameStart;
    const double armTime = std::clamp(input.interactPressedAt.value_or(cursor),
                                      cursor, input.actionFrameEnd);
    bool armPending = input.interactPressed;
    const auto advanceTo = [&](double time) {
        if (armPending && armTime <= time) {
            advance(armTime - cursor);
            cursor = armTime;
            armPending = false;
            if (phase_ == Phase::Rest && zoneDistance(camera, pulseZone()) <= zoneRadius) {
                startBurst();
            }
        }
        advance(time - cursor);
        cursor = time;
    };
    for (const auto& pressEvent : input.mouseActions) {
        advanceTo(std::clamp(pressEvent.seconds, cursor, input.actionFrameEnd));
        press(pressEvent.button);
    }
    advanceTo(input.actionFrameEnd);
}

bool StationChallenge::selectionMenuOpen() const {
    return active_ && (phase_ == Phase::Ready || phase_ == Phase::Complete);
}

std::optional<PulseZone> StationChallenge::targetZone() const {
    if (active_ && (phase_ == Phase::Rest || phase_ == Phase::Countdown || phase_ == Phase::Burst)) {
        return pulseZone();
    }
    return std::nullopt;
}

float StationChallenge::pumpPower() const {
    if (phase_ == Phase::Complete) return 1.0f;
    return 0.62f + 0.05f * static_cast<float>(round_);
}

std::array<float, 3> StationChallenge::lampTint(PulseZone zone) const {
    constexpr std::array<float, 3> standby{0.10f, 0.11f, 0.11f};
    constexpr std::array<float, 3> running{0.12f, 0.94f, 0.73f};
    if (phase_ == Phase::Complete) return running;
    if (phase_ == Phase::Ready || zone != pulseZone()) return standby;
    if (phase_ != Phase::Burst) return {0.13f, 0.72f, 0.26f};
    if (pulseButton() == MouseAction::Primary) {
        return {0.12f, 0.76f, 1.0f};
    }
    return {1.0f, 0.40f, 0.04f};
}

void StationChallenge::playTone(float frequency, float seconds) {
    constexpr int sampleRate = 48000;
    if (!audioAttempted_) {
        audioAttempted_ = true;
        const SDL_AudioSpec format{SDL_AUDIO_F32, 1, sampleRate};
        audioInitialized_ = SDL_InitSubSystem(SDL_INIT_AUDIO);
        if (audioInitialized_) {
            audio_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &format, nullptr, nullptr);
            if (audio_ && !SDL_ResumeAudioStreamDevice(audio_)) {
                SDL_DestroyAudioStream(audio_);
                audio_ = nullptr;
            }
        }
        if (!audio_) SDL_Log("Station audio unavailable: %s", SDL_GetError());
    }
    if (!audio_) return;

    const auto count = static_cast<std::size_t>(seconds * sampleRate);
    std::vector<float> samples(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float t = static_cast<float>(i) / sampleRate;
        const float envelope = std::clamp(std::min(t, seconds - t) * 90.0f, 0.0f, 1.0f);
        const float phase = 2.0f * std::numbers::pi_v<float> * frequency * t;
        samples[i] = 0.15f * envelope * (std::sin(phase) + 0.18f * std::sin(2.0f * phase));
    }
    SDL_PutAudioStreamData(audio_, samples.data(), static_cast<int>(samples.size() * sizeof(float)));
}

void StationChallenge::drawDifficulty() {
    ImGui::TextDisabled("DIFFICULTY");
    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4{0.09f, 0.24f, 0.23f, 1.0f});
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4{0.12f, 0.31f, 0.29f, 1.0f});
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4{0.15f, 0.39f, 0.35f, 1.0f});
    if (ImGui::BeginTable("Pump Pulse difficulty", static_cast<int>(difficulties.size()),
                          ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextRow();
        for (std::size_t i = 0; i < difficulties.size(); ++i) {
            ImGui::TableNextColumn();
            const bool selected = i == difficulty_;
            if (selected) ImGui::PushStyleColor(ImGuiCol_Text, teal);
            if (ImGui::Selectable(difficulties[i].label, selected, 0, {0, 24.0f})) difficulty_ = i;
            ImGui::SetItemTooltip("Press %zu", i + 1);
            if (selected) ImGui::PopStyleColor();
        }
        ImGui::EndTable();
    }
    ImGui::PopStyleColor(3);
    const auto& difficulty = difficulties[difficulty_];
    ImGui::TextWrapped("%d-%d clicks  /  %.2f s per pulse  /  %.2f s countdown",
                       difficulty.firstQuota, difficulty.firstQuota + static_cast<int>(roundCount) - 1,
                       difficulty.pulseSeconds, difficulty.countdownSeconds);
    if (ImGui::Button("Start calibration")) playRequested_ = true;
    ImGui::SameLine();
    ImGui::TextDisabled("Space");
}

void StationChallenge::drawPanel(const WalkCamera& camera, bool menuOpen, bool mouseCaptured) {
    const auto& difficulty = difficulties[difficulty_];
    ImGui::TextColored(teal, "PUMP PULSE");
    ImGui::SameLine();
    ImGui::TextDisabled("  %s  /  BEST %zu OF %zu", difficulty.label, bestRounds_[difficulty_], roundCount);
    ImGui::Separator();

    if (phase_ == Phase::Ready) {
        drawDifficulty();
        ImGui::TextWrapped("WASD / Arrows to move. Enter each marked pump zone and press E.");
        ImGui::TextWrapped("Clear three rounds at the right pedestal, then three at the left.");
        ImGui::TextWrapped("The mouse-button cue appears when each pulse starts. Click only during the pulse.");
    } else if (phase_ == Phase::Complete) {
        ImGui::TextColored(teal, "Pumps synchronized");
        ImGui::Text("%zu rounds cleared   %.1f CPS fastest pulse", roundCount, peakCps_);
        drawDifficulty();
    } else {
        const auto zone = pulseZone();
        const int quota = pulseQuota();
        ImGui::TextDisabled("ROUND %zu / %zu", round_ + 1, roundCount);
        if (phase_ == Phase::Burst) {
            ImGui::TextColored(teal, "%s   %02d / %02d", buttonLabel(pulseButton()), clicks_, quota);
            drawMeter(static_cast<float>(clicks_) / static_cast<float>(quota), teal, 10, quota);
            drawMeter(static_cast<float>(timeLeft_ / difficulty.pulseSeconds), amber, 4);
            ImGui::Text("%.2f s left", timeLeft_);
        } else if (phase_ == Phase::Countdown) {
            ImGui::TextColored(amber, "%d clicks", quota);
            ImGui::Text("Starts in %.2f s   HANDS OFF", timeLeft_);
            drawMeter(static_cast<float>(timeLeft_ / difficulty.countdownSeconds), amber, 6);
        } else {
            ImGui::TextDisabled("REST / HANDS OFF");
            if (retry_ == Retry::ClickedDuringRest) {
                ImGui::TextColored(amber, "Early click. Restarted at round 1.");
            } else if (retry_ == Retry::MissedQuota) {
                ImGui::TextColored(amber, "Time up. Try this pulse again.");
            } else if (retry_ == Retry::WrongButton) {
                ImGui::TextColored(amber, "Wrong button. Restarted at round 1.");
            } else if (retry_ == Retry::LeftZone) {
                ImGui::TextColored(amber, "Return to the ring to retry this pulse.");
            }
            const float distance = zoneDistance(camera, zone);
            if (distance <= zoneRadius) {
                ImGui::TextColored(teal, "E  Start pulse");
            } else {
                const auto center = zoneCenter(zone);
                const float bearing = std::atan2(center[0] - camera.x, camera.z - center[2]);
                const float turnAngle = std::remainder(bearing - camera.yaw, 2.0f * std::numbers::pi_v<float>);
                const char* heading = turnAngle < -0.35f ? "left" : turnAngle > 0.35f ? "right" : "ahead";
                ImGui::TextColored(amber, "%s   %.1f m %s", pedestalName(zone), distance, heading);
            }
            ImGui::Text("%d clicks", quota);
        }
    }
    if (menuOpen) ImGui::TextColored(amber, "Paused. Press F1 to close settings.");
    else if (!mouseCaptured && !selectionMenuOpen()) ImGui::TextColored(amber, "Click to capture the mouse.");
}

void StationChallenge::drawHud(const WalkCamera& camera, bool menuOpen, bool mouseCaptured) {
    const auto& viewport = *ImGui::GetMainViewport();
    const float width = std::min(475.0f, viewport.WorkSize.x - 28.0f);
    if (width < 100.0f) return;
    if (active_) {
        const bool selection = selectionMenuOpen();
        const float y = selection ? viewport.WorkSize.y / 2.0f : viewport.WorkSize.y - 18.0f;
        ImGui::SetNextWindowPos({viewport.WorkPos.x + viewport.WorkSize.x / 2.0f, viewport.WorkPos.y + y},
                                ImGuiCond_Always, {0.5f, selection ? 0.5f : 1.0f});
        ImGui::SetNextWindowSize({width, 0});
    } else return;
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize;
    if (!selectionMenuOpen() || menuOpen) flags |= ImGuiWindowFlags_NoInputs;
    if (ImGui::Begin("Pump Pulse HUD", nullptr, flags)) {
        ImGui::PushTextWrapPos(0);
        drawPanel(camera, menuOpen, mouseCaptured);
        ImGui::PopTextWrapPos();
    }
    ImGui::End();
}

}
