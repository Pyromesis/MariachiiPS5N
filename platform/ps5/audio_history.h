// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)

#include "platform/ps5/audio_out.h"

#include <algorithm>
#include <cstring>

namespace mariachii::platform {

// One bounded, explicit recording. Never roll over or silently discard the
// beginning of a long capture. Only the output pump appends mixed samples.
class GameAudioHistory {
public:
    static constexpr size_t kFrames = 5u * Ps5AudioOut::kSampleRate;
    static constexpr size_t kChannels = Ps5AudioOut::kChannels;
    static constexpr size_t kGrain = Ps5AudioOut::kGrainFrames;

    void Reset() {
        std::memset(samples_, 0, count_ * kChannels * sizeof(int16_t));
        count_ = remaining_ = 0;
        overflow_ = false;
    }
    void Append(const int16_t* grain) {
        if (overflow_ || kGrain > kFrames - count_) {
            overflow_ = true;
            return;
        }
        std::memcpy(samples_ + count_ * kChannels, grain, kGrain * kChannels * sizeof(int16_t));
        count_ += kGrain;
    }
    bool Copy(std::vector<int16_t>& out) const {
        out.clear();
        if (overflow_ || !count_) return false;
        out.assign(samples_, samples_ + count_ * kChannels);
        return true;
    }
    bool StartPreview() {
        remaining_ = overflow_ ? 0 : count_;
        return Previewing();
    }
    bool Previewing() const { return remaining_ != 0; }
    void StopPreview() { remaining_ = 0; }
    size_t ReadPreview(int16_t* out, size_t capacity) {
        const size_t frames = std::min(capacity, remaining_);
        if (frames) {
            std::memcpy(out, samples_ + (count_ - remaining_) * kChannels, frames * kChannels * sizeof(int16_t));
            remaining_ -= frames;
        }
        return frames;
    }

private:
    int16_t samples_[kFrames * kChannels]{};
    size_t count_ = 0, remaining_ = 0;
    bool overflow_ = false;
};

} // namespace mariachii::platform

#endif
