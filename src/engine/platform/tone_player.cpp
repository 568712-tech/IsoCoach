#include "engine/platform/tone_player.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace diver {

TonePlayer::~TonePlayer() {
    if (stream_) SDL_DestroyAudioStream(stream_);
    if (initialized_) SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

void TonePlayer::play(float frequency, float seconds) {
    constexpr int sampleRate = 48000;
    if (!attempted_) {
        attempted_ = true;
        const SDL_AudioSpec format{SDL_AUDIO_F32, 1, sampleRate};
        initialized_ = SDL_InitSubSystem(SDL_INIT_AUDIO);
        if (initialized_) {
            stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &format, nullptr, nullptr);
            if (stream_ && !SDL_ResumeAudioStreamDevice(stream_)) {
                SDL_DestroyAudioStream(stream_);
                stream_ = nullptr;
            }
        }
        if (!stream_) SDL_Log("Station audio unavailable: %s", SDL_GetError());
    }
    if (!stream_) return;

    const auto count = static_cast<std::size_t>(seconds * sampleRate);
    std::vector<float> samples(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float t = static_cast<float>(i) / sampleRate;
        const float envelope = std::clamp(std::min(t, seconds - t) * 90.0f, 0.0f, 1.0f);
        const float phase = 2.0f * std::numbers::pi_v<float> * frequency * t;
        samples[i] = 0.15f * envelope * (std::sin(phase) + 0.18f * std::sin(2.0f * phase));
    }
    if (!SDL_PutAudioStreamData(stream_, samples.data(), static_cast<int>(samples.size() * sizeof(float)))) {
        SDL_Log("Cannot queue station audio: %s", SDL_GetError());
    }
}

}
