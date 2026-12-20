#include "samples/station_audio.hpp"
#include "samples/walk_camera.hpp"

#include <utility>

namespace diver::samples {
namespace {

constexpr int sampleRate = AudioMixer::sampleRate;
constexpr float turn = 2.0f * std::numbers::pi_v<float>;

float sine(float frequency, float t) {
    return std::sin(turn * frequency * t);
}

template <typename Wave>
AudioMixer::Clip makeClip(float seconds, Wave wave, std::uint32_t seed = 1) {
    std::vector<float> samples(static_cast<std::size_t>(seconds * sampleRate));
    float lowNoise = 0.0f;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float noise = static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
        lowNoise += 0.065f * (noise - lowNoise);
        samples[i] = wave(static_cast<float>(i) / sampleRate, noise, lowNoise);
    }
    return std::make_shared<const std::vector<float>>(std::move(samples));
}

AudioMixer::Clip footstep(float resonance, std::uint32_t seed) {
    return makeClip(0.23f, [resonance](float t, float noise, float lowNoise) {
        const float attack = std::min(1.0f, t * 720.0f);
        const float thud = 0.29f * sine(resonance, t) * std::exp(-42.0f * t);
        const float sole = (0.31f * lowNoise + 0.15f * noise) * std::exp(-25.0f * t);
        const float deckRing = (0.13f * sine(263.0f, t) + 0.05f * sine(557.0f, t)) * std::exp(-31.0f * t);
        return attack * (thud + sole + deckRing) * std::min(1.0f, (0.23f - t) * 160.0f);
    }, seed);
}

}

StationAudio::StationAudio(AudioMixer& mixer)
    : mixer_(mixer),
      whir_(makeClip(4.0f, [](float t, float noise, float lowNoise) {
          // Whole cycles of the motor harmonics and a short fade of the air layer at the loop seam.
          const float seam = std::clamp(std::min(t, 4.0f - t) * 48.0f, 0.0f, 1.0f);
          const float motor = 0.26f * sine(48.0f, t) + 0.22f * sine(96.0f, t)
              + 0.09f * sine(144.0f, t) + 0.035f * sine(288.0f, t);
          const float blades = 0.82f + 0.18f * sine(12.0f, t);
          return blades * (motor + seam * (0.48f * lowNoise + 0.09f * noise));
      })),
      hum_(makeClip(1.0f, [](float t, float, float) {
          return 0.34f * sine(120.0f, t) + 0.24f * sine(240.0f, t) + 0.11f * sine(480.0f, t);
      })),
      arc_(makeClip(0.18f, [](float t, float noise, float lowNoise) {
          const float ripple = std::max(0.0f, sine(63.0f, t));
          return (0.52f * noise + 0.65f * lowNoise + 0.15f * sine(240.0f, t))
              * ripple * std::exp(-27.0f * t) * std::min(1.0f, t * 500.0f);
      })),
      siren_(makeClip(1.0f, [](float t, float, float) {
          // Sweep from 1660 Hz down to 820 Hz and back, with whole cycles at the loop seam.
          const float phase = turn * 1240.0f * t + 420.0f * sine(1.0f, t);
          return 0.40f * std::sin(phase) + 0.25f * std::sin(2.0f * phase)
              + 0.14f * std::sin(3.0f * phase) + 0.06f * std::sin(4.0f * phase);
      })),
      steps_{footstep(89.0f, 100), footstep(102.0f, 235), footstep(77.0f, 613)} {}

StationAudio::~StationAudio() {
    for (const auto voice : fans_) mixer_.stop(voice);
    for (const auto voice : fixtures_) mixer_.stop(voice);
    mixer_.stop(alarm_);
}

void StationAudio::step(Footsteps& feet, const WalkCamera& before, const WalkCamera& after, float eyeHeight) {
    if (after.y > eyeHeight) {
        feet.stride = 0.0f;
        return;
    }
    const bool landed = before.y > eyeHeight;
    const float distance = std::hypot(after.x - before.x, after.z - before.z);
    constexpr float strideLength = 1.44f;
    if (distance < 0.001f) feet.stride = 0.0f;
    feet.stride -= distance;
    if (!landed && (distance < 0.001f || feet.stride > 0.0f)) return;

    feet.stride = landed ? strideLength : feet.stride + strideLength;
    feet.right = !feet.right;
    const float side = feet.right ? 0.29f : -0.29f;
    const AudioMixer::Emitter foot{
        .position = {after.x + side * std::cos(after.yaw), 0.05f, after.z + side * std::sin(after.yaw)},
        .referenceDistance = 1.7f, .maxDistance = 6.0f,
    };
    mixer_.play(steps_[nextStep_], landed ? 0.68f : 0.52f, false, foot);
    nextStep_ = (nextStep_ + 1) % steps_.size();
}

void StationAudio::fan(std::size_t index, const AudioMixer::Emitter& emitter, float power) {
    const float gain = 0.29f * power;
    const float pitch = (index == 0 ? 0.45f : 0.36f) + 0.55f * power;
    if (fans_[index]) mixer_.setVoice(fans_[index], gain, pitch);
    else fans_[index] = mixer_.play(whir_, gain, true, emitter, pitch);
}

void StationAudio::fixture(std::size_t index, const AudioMixer::Emitter& emitter, float level, float flicker) {
    const float gain = 0.07f * std::clamp(level, 0.0f, 1.0f);
    const float pitch = index == 0 ? 1.0f : 1.02f;
    if (fixtures_[index]) mixer_.setVoice(fixtures_[index], gain, pitch);
    else fixtures_[index] = mixer_.play(hum_, gain, true, emitter, pitch);
    const bool unstable = flicker < (flickering_[index] ? 0.91f : 0.83f);
    if (unstable != flickering_[index] && level > 0.01f) {
        mixer_.play(arc_, 0.31f, false, emitter, index == 0 ? 1.0f : 1.13f);
    }
    flickering_[index] = unstable;
}

void StationAudio::alarm(const AudioMixer::Emitter& emitter, float beaconLevel) {
    const float gain = 0.85f * std::clamp(beaconLevel, 0.0f, 1.0f);
    if (alarm_) mixer_.setVoice(alarm_, gain);
    else if (gain > 0.0f) alarm_ = mixer_.play(siren_, gain, true, emitter);
}

}
