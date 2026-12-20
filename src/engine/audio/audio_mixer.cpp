#include "engine/audio/audio_mixer.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace diver {
namespace {

class StreamLock {
public:
    explicit StreamLock(SDL_AudioStream* stream) : stream_(stream) {
        if (!SDL_LockAudioStream(stream_)) stream_ = nullptr;
    }
    ~StreamLock() { if (stream_) SDL_UnlockAudioStream(stream_); }
    explicit operator bool() const { return stream_ != nullptr; }

private:
    SDL_AudioStream* stream_;
};

}

AudioMixer::~AudioMixer() {
    if (stream_) SDL_DestroyAudioStream(stream_);
    if (initialized_) SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

bool AudioMixer::open() {
    if (attempted_) return stream_ != nullptr;
    attempted_ = true;
    initialized_ = SDL_InitSubSystem(SDL_INIT_AUDIO);
    if (initialized_) {
        constexpr SDL_AudioSpec format{SDL_AUDIO_F32, 2, sampleRate};
        stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &format, refill, this);
        if (stream_ && SDL_ResumeAudioStreamDevice(stream_)) return true;
    }
    SDL_Log("Audio playback unavailable: %s", SDL_GetError());
    if (stream_) SDL_DestroyAudioStream(std::exchange(stream_, nullptr));
    return false;
}

AudioMixer::Voice AudioMixer::play(Clip clip, float gain, bool loop, std::optional<Emitter> emitter,
                                  float pitch, float delaySeconds) {
    if (!clip || clip->empty() || !open()) return 0;
    const StreamLock lock(stream_);
    if (!lock) return 0;
    auto source = std::ranges::find(sources_, Voice{}, &Source::id);
    if (source == sources_.end()) return 0;
    const Voice id = nextVoice_++;
    *source = {.clip = std::move(clip), .id = id, .loop = loop, .emitter = emitter,
               .gain = std::clamp(gain, 0.0f, 1.0f), .pitch = std::clamp(pitch, 0.25f, 4.0f),
               .delay = static_cast<int>(std::clamp(delaySeconds, 0.0f, 60.0f) * sampleRate)};
    return id;
}

void AudioMixer::setVoice(Voice voice, float gain, float pitch) {
    if (!voice || !stream_) return;
    const StreamLock lock(stream_);
    if (!lock) return;
    const auto source = std::ranges::find(sources_, voice, &Source::id);
    if (source == sources_.end()) return;
    source->gain = std::clamp(gain, 0.0f, 1.0f);
    source->pitch = std::clamp(pitch, 0.25f, 4.0f);
}

void AudioMixer::setEmitter(Voice voice, Emitter emitter) {
    if (!voice || !stream_) return;
    const StreamLock lock(stream_);
    if (!lock) return;
    const auto source = std::ranges::find(sources_, voice, &Source::id);
    if (source != sources_.end()) source->emitter = emitter;
}

void AudioMixer::stop(Voice voice) {
    if (!voice || !stream_) return;
    const StreamLock lock(stream_);
    if (!lock) return;
    const auto source = std::ranges::find(sources_, voice, &Source::id);
    if (source != sources_.end()) *source = {};
}

void AudioMixer::setListener(const Mat4& view, bool audible) {
    if (!stream_) {
        view_ = view;
        audible_ = audible;
        return;
    }
    const StreamLock lock(stream_);
    if (!lock) return;
    view_ = view;
    audible_ = audible;
}

void AudioMixer::refill(void* context, SDL_AudioStream* stream, int additionalBytes, int) {
    auto& mixer = *static_cast<AudioMixer*>(context);
    // SDL holds the stream lock during this callback.
    constexpr int bytesPerFrame = static_cast<int>(2 * sizeof(float));
    std::array<float, 512 * 2> stereo;
    for (int remaining = (additionalBytes + bytesPerFrame - 1) / bytesPerFrame; remaining > 0;) {
        const int frames = std::min(remaining, 512);
        mixer.mix(stereo.data(), frames);
        if (!SDL_PutAudioStreamData(stream, stereo.data(), frames * bytesPerFrame)) return;
        remaining -= frames;
    }
}

void AudioMixer::mix(float* stereo, int frames) {
    std::fill_n(stereo, 2 * frames, 0.0f);
    bool mixed = false;
    for (auto& source : sources_) {
        if (!source.id) continue;
        const int firstFrame = std::min(frames, source.delay);
        source.delay -= firstFrame;
        if (firstFrame == frames) continue;

        float pan = 0.0f;
        float gain = audible_ ? source.gain : 0.0f;
        if (source.emitter && gain > 0.0f) {
            const auto& emitter = *source.emitter;
            auto relative = std::array{view_.columns[3][0], view_.columns[3][1], view_.columns[3][2]};
            for (std::size_t axis = 0; axis < 3; ++axis) {
                for (std::size_t row = 0; row < 3; ++row) {
                    relative[row] += view_.columns[axis][row] * emitter.position[axis];
                }
            }
            const float distance = std::hypot(relative[0], relative[1], relative[2]);
            const float reference = std::max(emitter.referenceDistance, 0.01f);
            const float limit = std::max(emitter.maxDistance, reference + 0.01f);
            // Fade out the inverse-distance tail to avoid a discontinuity at the range limit.
            gain *= reference / std::max(reference, distance)
                * std::clamp((limit - distance) / (limit - reference), 0.0f, 1.0f);
            pan = relative[0] / std::max(distance, 0.01f);
        }
        const auto& clip = *source.clip;
        constexpr float silentLevel = 0.00001f;
        if (gain == 0.0f && std::max(source.levels[0], source.levels[1]) <= silentLevel) {
            // Keep inaudible voices in time without interpolating PCM or mixing silence.
            source.levels = {};
            source.cursor += static_cast<double>(source.pitch) * (frames - firstFrame);
            if (source.cursor >= clip.size()) {
                if (source.loop) source.cursor = std::fmod(source.cursor, static_cast<double>(clip.size()));
                else source.id = 0;
            }
            continue;
        }
        const float left = gain * std::sqrt(0.5f * (1.0f - pan));
        const float right = gain * std::sqrt(0.5f * (1.0f + pan));
        mixed = true;
        for (int frame = firstFrame; frame < frames; ++frame) {
            const auto index = static_cast<std::size_t>(source.cursor);
            const auto next = index + 1 < clip.size() ? index + 1 : source.loop ? 0 : index;
            const float sample = std::lerp(clip[index], clip[next], static_cast<float>(source.cursor - index));
            // Smooth listener and source changes over a few milliseconds.
            source.levels[0] += 0.008f * (left - source.levels[0]);
            source.levels[1] += 0.008f * (right - source.levels[1]);
            stereo[frame * 2] += sample * source.levels[0];
            stereo[frame * 2 + 1] += sample * source.levels[1];
            source.cursor += source.pitch;
            if (source.cursor < clip.size()) continue;
            if (!source.loop) {
                source.id = 0; // The game thread releases the clip when it reuses this slot.
                break;
            }
            source.cursor = std::fmod(source.cursor, static_cast<double>(clip.size()));
        }
    }
    if (mixed) {
        for (int i = 0; i < 2 * frames; ++i) stereo[i] = std::clamp(stereo[i], -1.0f, 1.0f);
    }
}

}
