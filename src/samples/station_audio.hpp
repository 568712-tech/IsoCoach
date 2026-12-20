#pragma once

#include "engine/audio/audio_mixer.hpp"

namespace diver::samples {

struct WalkCamera;

class StationAudio {
public:
    struct Footsteps {
        float stride{};
        bool right{};
    };

    explicit StationAudio(AudioMixer& mixer);
    ~StationAudio();

    void step(Footsteps& feet, const WalkCamera& before, const WalkCamera& after, float eyeHeight);
    void fan(std::size_t index, const AudioMixer::Emitter& emitter, float power);
    void fixture(std::size_t index, const AudioMixer::Emitter& emitter, float level, float flicker);
    void alarm(const AudioMixer::Emitter& emitter, float beaconLevel);

private:
    AudioMixer& mixer_;
    AudioMixer::Clip whir_, hum_, arc_, siren_;
    std::array<AudioMixer::Clip, 3> steps_;
    std::array<AudioMixer::Voice, 2> fans_{}, fixtures_{};
    AudioMixer::Voice alarm_{};
    std::array<bool, 2> flickering_{};
    std::size_t nextStep_{};
};

}
