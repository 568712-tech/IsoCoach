#pragma once

struct SDL_AudioStream;

namespace diver {

class TonePlayer {
public:
    TonePlayer() = default;
    ~TonePlayer();
    TonePlayer(const TonePlayer&) = delete;
    TonePlayer& operator=(const TonePlayer&) = delete;

    void play(float frequency, float seconds);

private:
    SDL_AudioStream* stream_{};
    bool attempted_{};
    bool initialized_{};
};

}
