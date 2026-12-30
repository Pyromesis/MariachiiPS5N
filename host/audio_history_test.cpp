// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/audio_history.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <unistd.h>

using mariachii::platform::GameAudioHistory;
using mariachii::platform::Ps5AudioOut;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "audio history test failed at line %d\n", __LINE__); return false; \
} } while (0)

namespace {
using Grain = std::array<int16_t, Ps5AudioOut::kGrainFrames * Ps5AudioOut::kChannels>;
static_assert(GameAudioHistory::kFrames == 240000 && Ps5AudioOut::kChannels == 2);

bool History() {
    auto ring = std::make_unique<GameAudioHistory>();
    std::vector<int16_t> out{123};
    Grain grain{};
    CHECK(!ring->StartPreview() && !ring->Previewing());
    CHECK(!ring->Copy(out) && out.empty());
    constexpr size_t grains = GameAudioHistory::kFrames / GameAudioHistory::kGrain;
    constexpr size_t total = grains * GameAudioHistory::kGrain;
    std::vector<int16_t> expected;
    for (size_t i = 0; i < grains; ++i) {
        for (size_t j = 0; j < grain.size(); ++j) grain[j] = int16_t(i + j);
        ring->Append(grain.data());
        expected.insert(expected.end(), grain.begin(), grain.end());
    }
    CHECK(ring->Copy(out) && out == expected);
    CHECK(ring->StartPreview() && ring->ReadPreview(grain.data(), 37) == 37);
    CHECK(ring->StartPreview());
    for (size_t pos = 0; pos < total;) {
        CHECK(ring->Previewing());
        grain.fill(31000);
        const size_t got = ring->ReadPreview(grain.data(), 256);
        CHECK(got == std::min<size_t>(256, total - pos));
        CHECK(std::equal(grain.begin(), grain.begin() + 2 * got, out.begin() + 2 * pos));
        if (got < 256) CHECK(grain[2 * got] == 31000);
        pos += got;
    }
    CHECK(!ring->Previewing() && !ring->ReadPreview(grain.data(), 256));
    CHECK(ring->Copy(expected) && expected == out);
    CHECK(ring->StartPreview());
    ring->StopPreview();
    CHECK(!ring->ReadPreview(grain.data(), 256));
    CHECK(ring->StartPreview());
    ring->StopPreview();
    ring->Append(grain.data());
    CHECK(!ring->StartPreview() && !ring->Copy(out) && out.empty());
    ring->Reset();
    CHECK(!ring->Previewing() && !ring->Copy(out) && out.empty());
    return true;
}

struct Clock {
    Ps5AudioOut& output;
    std::atomic<unsigned> left{0};
    static void Consumed(uint32_t, void* user) {
        auto& clock = *static_cast<Clock*>(user);
        const unsigned pending = clock.left.load();
        if (!pending) return;
        if (pending > 1) {
            clock.left.store(pending - 1);
            return;
        }
        // Post a pause before the next grain. This callback holds the pump.
        (void)clock.output.TrySetPlayback(0);
        clock.left.store(0);
    }
    bool Advance(unsigned speed, unsigned grains = 1) {
        left.store(grains);
        output.SetPlayback(speed);
        for (unsigned i = 0; i < 1000 && left.load(); ++i) ::usleep(1000);
        output.SetPlayback(0);
        return !left.load();
    }
};

bool Device() {
    auto output = std::make_unique<Ps5AudioOut>();
    Clock clock{*output};
    struct Stop {
        Ps5AudioOut& output;
        ~Stop() { output.Shutdown(); }
    } stop{*output};
    std::vector<int16_t> out;
    Grain grain{};
    for (size_t i = 0; i < grain.size(); i += 2) {
        grain[i] = 20000;
        grain[i + 1] = -20000;
    }
    output->EnableGameAudioHistory();
    CHECK(output->Init(Clock::Consumed, &clock));
    CHECK(!output->CopyRecentGameAudio(out) && !output->PreviewRecentGameAudio());
    output->SetPlayback(0);
    CHECK(!output->PreviewRecentGameAudio());
    // Ordinary play and single-step output are not passively retained.
    output->PushStereoS16(grain.data(), 256);
    CHECK(clock.Advance(1));
    output->SilenceStep(true);
    output->PushStereoS16(grain.data(), 256);
    CHECK(clock.Advance(1));
    CHECK(!output->CopyRecentGameAudio(out) && !output->PreviewRecentGameAudio());
    output->MenuSound(grain.data(), 256);
    ::usleep(15000);
    CHECK(output->BeginGameAudioCapture() && !output->BeginGameAudioCapture());
    output->PushStereoS16(grain.data(), 256);
    output->PushAuxStereoS16(grain.data(), 256);
    output->SetMasterVolume(0.5f);
    CHECK(clock.Advance(1, 33));
    CHECK(!output->CopyRecentGameAudio(out));
    output->EndGameAudioCapture();
    CHECK(output->CopyRecentGameAudio(out) && out.size() == grain.size() * 33);
    // Includes the full first grain (no crossfade) and real underruns.
    for (size_t i = 0; i < grain.size(); i += 2)
        CHECK(out[i] == 16383 && out[i + 1] == -16384);
    CHECK(std::all_of(out.begin() + grain.size(), out.end(), [](int16_t s) { return s == 0; }));
    const auto played = out;
    output->PushStereoS16(grain.data(), 256);
    CHECK(clock.Advance(1));
    output->SilenceStep(false);
    CHECK(output->CopyRecentGameAudio(out) && out == played);
    output->PushStereoS16(grain.data(), 256);
    CHECK(clock.Advance(2));
    CHECK(output->CopyRecentGameAudio(out) && out == played);
    const auto clip = out;
    const auto guest_frames = output->TotalFramesOutput();
    output->PushStereoS16(grain.data(), 256);
    output->MenuSound(grain.data(), 256);
    CHECK(output->PreviewRecentGameAudio() && output->PreviewingGameAudio());
    for (unsigned i = 0; i < 1000 && output->PreviewingGameAudio(); ++i) ::usleep(1000);
    CHECK(!output->PreviewingGameAudio() && output->CopyRecentGameAudio(out) && out == clip);
    CHECK(!output->PopMixedGrain(grain.data(), 256)); // no residual menu cue
    CHECK(output->BufferedFrames() == 256 && output->TotalFramesOutput() == guest_frames);
    CHECK(output->PreviewRecentGameAudio());
    output->MenuSound(grain.data(), 256);
    CHECK(!output->PreviewingGameAudio());
    CHECK(output->PreviewRecentGameAudio());
    output->StopGameAudioPreview();
    CHECK(!output->PreviewingGameAudio());
    CHECK(output->PreviewRecentGameAudio());
    CHECK(clock.Advance(2) && !output->PreviewingGameAudio());
    CHECK(output->CopyRecentGameAudio(out) && out == clip);
    CHECK(output->PreviewRecentGameAudio());
    CHECK(output->RestoreGuestPcm({9, -9}, {}));
    CHECK(!output->PreviewingGameAudio());
    CHECK(!output->CopyRecentGameAudio(out) && out.empty());
    CHECK(output->BeginGameAudioCapture());
    output->SilenceStep(true);
    CHECK(clock.Advance(1));
    output->EndGameAudioCapture();
    output->SilenceStep(false);
    CHECK(output->CopyRecentGameAudio(out) && out.size() == grain.size());
    CHECK(std::all_of(out.begin(), out.end(), [](int16_t value) { return value >= -9 && value <= 9; }));
    output->DiscardGameAudio();
    CHECK(!output->CopyRecentGameAudio(out) && !output->PreviewRecentGameAudio());
    output->SetPlayback(1);
    CHECK(!output->BeginGameAudioCapture());
    CHECK(!output->CopyRecentGameAudio(out) && out.empty() && !output->PreviewRecentGameAudio());
    output->Shutdown();
    CHECK(!output->CopyRecentGameAudio(out));
    // A different output session, such as the launcher, did not opt in.
    CHECK(output->Init(Clock::Consumed, &clock));
    output->SetPlayback(0);
    output->PushStereoS16(grain.data(), 256);
    CHECK(clock.Advance(1));
    CHECK(!output->CopyRecentGameAudio(out) && out.empty());
    output->Shutdown();
    output->EnableGameAudioHistory();
    CHECK(output->Init(Clock::Consumed, &clock));
    output->SetPlayback(0);
    CHECK(!output->CopyRecentGameAudio(out) && out.empty() && !output->PreviewRecentGameAudio());
    return true;
}
} // namespace

int main() {
    return History() && Device() ? 0 : 1;
}
