#pragma once

#include "engine/math/mat4.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

struct SDL_AudioStream;

namespace diver {

// Control voices from the game thread. Clips contain immutable mono PCM at sampleRate.
class AudioMixer {
public:
    static constexpr int sampleRate = 48000;
    using Clip = std::shared_ptr<const std::vector<float>>;
    using Voice = std::uint64_t;

    struct Emitter {
        std::array<float, 3> position{};
        float referenceDistance = 1.0f; // Full volume within this distance.
        float maxDistance = 20.0f; // Silent at and beyond this distance.
    };

    AudioMixer() = default;
    ~AudioMixer();
    AudioMixer(const AudioMixer&) = delete;
    AudioMixer& operator=(const AudioMixer&) = delete;

    Voice play(Clip clip, float gain = 1.0f, bool loop = false,
               std::optional<Emitter> emitter = {}, float pitch = 1.0f, float delaySeconds = 0.0f);
    void setVoice(Voice voice, float gain, float pitch = 1.0f);
    void setEmitter(Voice voice, Emitter emitter);
    void stop(Voice voice);
    void setListener(const Mat4& view, bool audible);

private:
    struct Source {
        Clip clip;
        Voice id{};
        bool loop{};
        std::optional<Emitter> emitter;
        float gain{};
        float pitch = 1.0f;
        int delay{};
        double cursor{};
        std::array<float, 2> levels{};
    };

    bool open();
    static void refill(void* context, SDL_AudioStream* stream, int additionalBytes, int totalBytes);
    void mix(float* stereo, int frames);

    SDL_AudioStream* stream_{};
    bool attempted_{};
    bool initialized_{};
    Mat4 view_ = Mat4::identity();
    bool audible_ = true;
    Voice nextVoice_ = 1;
    std::array<Source, 48> sources_{};
};

}
