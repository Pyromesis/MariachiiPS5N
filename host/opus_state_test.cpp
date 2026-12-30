// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "audio/audren_mixer.h"
#include "state/audio_state.h"

#include <opus.h>
#include <opus_multistream.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
using mariachii::audio::HwOpusPool;
using namespace mariachii::state;

void Check(bool ok, int line, const char* expr) {
    if (ok) return;
    std::fprintf(stderr, "Opus state test failed at %d: %s\n", line, expr);
    std::exit(1);
}
#define CHECK(expr) Check((expr), __LINE__, #expr)

constexpr int kRate = 48000;
constexpr int kFrames = 960;
constexpr uint64_t kSession = 5;
constexpr unsigned char kMapping[] = {0, 1, 4, 2, 3, 5};

void RoundTrip(const std::string& path, HwOpusPool& source, HwOpusPool& destination, bool read_only) {
    constexpr Identity key{1, 2, 3};
    if (!read_only) {
        AudioHidSnapshot saved;
        CHECK(source.CaptureSnapshot(saved.hwopus));
        saved.audren.started = true;
        saved.audren.event_handle = 54;
        saved.audren.tick_acc = 63;
        saved.audren.tick_credits = 3;
        saved.audout.state = 0;
        saved.audout.event_handle = 55;
        saved.audout.played_samples = kFrames * source.TotalPacketsDecoded();
        saved.audout.appended.push_back({11, 0x1000, 4096, 1024, 257, 2});
        saved.audout.released = {10, 12};
        auto& voice = saved.mixer.voices.emplace_back();
        voice.in_use = true;
        voice.played_sample_count = saved.audout.played_samples;
        voice.fraction = 0.125;
        voice.sample_history[0][0] = 0.25f;
        voice.sample_history[0][7] = -0.5f;
        voice.adpcm_ctx.yn1 = -55;
        voice.biquads[0].enabled = true;
        voice.bq_state[0][0].x1 = 0.375;
        voice.bq_state[0][0].y2 = -0.75;
        voice.bq_state[0][0].s0 = 17293;
        voice.bq_state[0][0].s1 = -8421;
        Archive out;
        CHECK(out.Create(path, key, Preview{1234, 56, {1}}));
        CHECK(AudioHidState::Transfer(out, saved));
        CHECK(out.Finish());
    }
    AudioHidSnapshot loaded;
    Preview preview{};
    Archive in;
    CHECK(in.Open(path, key, preview));
    CHECK(AudioHidState::Transfer(in, loaded));
    CHECK(in.Finish());
    CHECK(loaded.audren.tick_acc == 63 && loaded.audren.tick_credits == 3);
    const auto actions = ComputeAudioRestoreActions(loaded);
    CHECK(actions.resignal_audren_event && actions.audren_event_handle == 54);
    CHECK(actions.resignal_audout_event && actions.audout_event_handle == 55);
    CHECK(loaded.audout.played_samples == kFrames * source.TotalPacketsDecoded());
    CHECK(loaded.audout.appended.size() == 1 && loaded.audout.appended[0].frames_consumed == 257);
    CHECK((loaded.audout.released == std::vector<uint64_t>{10, 12}));
    auto mixer = std::make_unique<mariachii::audio::AudrenMixer>();
    mixer->RestoreSnapshot(loaded.mixer);
    AudrenMixerSnapshot captured;
    mixer->CaptureSnapshot(captured);
    CHECK(!captured.voices.empty());
    const auto& voice = captured.voices[0];
    CHECK(voice.played_sample_count == loaded.audout.played_samples);
    CHECK(voice.fraction == 0.125 && voice.adpcm_ctx.yn1 == -55);
    CHECK(voice.sample_history[0][0] == 0.25f && voice.sample_history[0][7] == -0.5f);
    CHECK(voice.bq_state[0][0].s0 == 17293 && voice.bq_state[0][0].s1 == -8421);
    CHECK(voice.bq_state[0][0].x1 == 0.375 && voice.bq_state[0][0].y2 == -0.75);
    CHECK(destination.RestoreSnapshot(loaded.hwopus));
    CHECK(destination.TotalPacketsDecoded() == source.TotalPacketsDecoded());

    // Neither a malformed record nor a decoder output mismatch may replace
    // the healthy pool. Continuation below still uses this same destination.
    auto bad = loaded.hwopus;
    bad.entries.push_back(bad.entries.front());
    CHECK(!destination.RestoreSnapshot(bad));
    bad = loaded.hwopus;
    bad.entries.front().history.pop_back();
    CHECK(!destination.RestoreSnapshot(bad));
    bad = loaded.hwopus;
    bad.entries.front().history[offsetof(HwOpusPacketRecord, pcm_crc)] ^= 1u;
    CHECK(ValidateHwOpusSnapshot(bad));
    CHECK(!destination.RestoreSnapshot(bad));
    CHECK(destination.TotalPacketsDecoded() == source.TotalPacketsDecoded());
}

bool CheckContinuation(const std::string& path, int channels, bool reset, bool read_only = false,
                       int split = 8) {
    int err = 0;
    const bool multi = channels > 2;
    auto* single = multi ? nullptr : opus_encoder_create(kRate, channels, OPUS_APPLICATION_AUDIO, &err);
    auto* ms = multi ? opus_multistream_encoder_create(
        kRate, channels, 4, 2, kMapping, OPUS_APPLICATION_AUDIO, &err) : nullptr;
    CHECK(err == OPUS_OK && (multi ? ms != nullptr : single != nullptr));
    HwOpusPool reference, control, restored;
    for (auto* pool : {&reference, &control}) {
        CHECK(multi ? pool->OpenMultiStream(kSession, kRate, channels, 4, 2, kMapping)
                    : pool->OpenSingle(kSession, kRate, channels));
    }
    std::vector<int16_t> input(kFrames * channels), a(input.size()), b(input.size()), c(input.size());
    std::array<unsigned char, 8192> packet{};
    uint32_t rng = 17;
    unsigned different = 0;
    int peak = 0;
    if (split > 8) {
        // Keep the 20-minute stream inside the same bounded history as games.
        CHECK(single && opus_encoder_ctl(single, OPUS_SET_BITRATE(64000)) == OPUS_OK);
        CHECK(opus_encoder_ctl(single, OPUS_SET_VBR(0)) == OPUS_OK);
        CHECK(opus_encoder_ctl(single, OPUS_SET_COMPLEXITY(0)) == OPUS_OK);
    }
    for (int n = 0; n < split + 7; ++n) {
        for (auto& sample : input) {
            rng = 1664525u * rng + 1013904223u;
            sample = static_cast<int16_t>(static_cast<int>(rng >> 18) - 8192);
        }
        const int bytes = multi
            ? opus_multistream_encode(ms, input.data(), kFrames, packet.data() + 8, packet.size() - 8)
            : opus_encode(single, input.data(), kFrames, packet.data() + 8, packet.size() - 8);
        CHECK(bytes > 0);
        opus_uint32 range = 0;
        CHECK((multi ? opus_multistream_encoder_ctl(ms, OPUS_GET_FINAL_RANGE(&range))
                     : opus_encoder_ctl(single, OPUS_GET_FINAL_RANGE(&range))) == OPUS_OK);
        for (int i = 0; i < 4; ++i) {
            packet[i] = static_cast<unsigned char>(bytes >> (24 - 8 * i));
            packet[4 + i] = static_cast<unsigned char>(range >> (24 - 8 * i));
        }
        if (n == split) {
            CHECK(std::any_of(a.begin(), a.end(), [](int16_t x) { return x != 0; }));
            RoundTrip(path, reference, restored, read_only);
        }
        if (n == split + 3) {
            HwOpusSnapshot second;
            CHECK(restored.CaptureSnapshot(second));
            CHECK(second.entries[0].history_packets == (reset ? 3u : split + 3u));
            CHECK(second.entries[0].began_with_reset == reset);
            CHECK(restored.RestoreSnapshot(second));
        }
        auto decode = [&](HwOpusPool& pool, std::vector<int16_t>& pcm) {
            uint32_t used = 0, frames = 0;
            CHECK(pool.DecodePacket(kSession, packet.data(), bytes + 8,
                                    reinterpret_cast<uint8_t*>(pcm.data()), pcm.size() * sizeof(int16_t),
                                    reset && n == split, &used, &frames));
            CHECK(frames == kFrames && used == static_cast<unsigned>(bytes + 8));
        };
        decode(reference, a);
        decode(control, b);
        CHECK(a == b);
        if (n < split) continue;
        decode(restored, c);
        CHECK(reference.TotalPacketsDecoded() == restored.TotalPacketsDecoded());
        for (size_t i = 0; i < c.size(); ++i) {
            const int delta = std::abs(int(a[i]) - int(c[i]));
            different += delta != 0;
            peak = std::max(peak, delta);
        }
    }
    if (ms) opus_multistream_encoder_destroy(ms);
    if (single) opus_encoder_destroy(single);
    std::fprintf(stderr, "Opus %dch reset=%d mismatched samples=%u peak=%d\n",
                 channels, int(reset), different, peak);
    if (split > 8) std::fprintf(stderr, "Encoded playback duration=%d s before restore\n", split / 50);
    return different == 0;
}

void CheckBounds() {
    HwOpusPool pool;
    CHECK(pool.OpenSingle(kSession, kRate, 1));
    const unsigned char silence[] = {0xf8, 0xff, 0xfe};
    std::array<int16_t, kFrames> pcm{};
    auto decode = [&](bool reset) {
        uint32_t consumed = 0, frames = 0;
        CHECK(pool.DecodePacket(kSession, silence, sizeof(silence),
                                reinterpret_cast<uint8_t*>(pcm.data()), sizeof(pcm),
                                reset, &consumed, &frames));
        CHECK(consumed == sizeof(silence) && frames == kFrames);
    };
    // More than twenty minutes of raw packets without implicit resets.
    for (uint32_t n = 0; n < kMaxHwOpusHistoryPackets; ++n) decode(false);
    HwOpusSnapshot snapshot;
    CHECK(pool.CaptureSnapshot(snapshot));
    CHECK(snapshot.entries.front().history_packets == kMaxHwOpusHistoryPackets);
    CHECK(pool.RestoreSnapshot(snapshot));
    decode(false);
    CHECK(!pool.CaptureSnapshot(snapshot));
    decode(true);
    CHECK(pool.CaptureSnapshot(snapshot));
    CHECK(snapshot.entries.front().history_packets == 1 && snapshot.entries.front().began_with_reset);
    CHECK(snapshot.total_packets == kMaxHwOpusHistoryPackets + 2u);
    pool.Close(kSession);
    for (size_t i = 0; i < kMaxHwOpusDecoders + 1; ++i)
        CHECK(pool.OpenSingle(i, 8000u, 1u));
    CHECK(!pool.CaptureSnapshot(snapshot));
    pool.Close(0);
    CHECK(pool.CaptureSnapshot(snapshot) && snapshot.entries.size() == kMaxHwOpusDecoders);
}

void CheckMixerContinuation(bool filter) {
    using mariachii::audio::AudrenMixer;
    constexpr uint64_t input = 0x1000000u, output = input + 0x1000u, wave = input + 0x2000u;
    constexpr uint32_t count = 2400;
    std::vector<uint8_t> memory(wave + count * 2u);
    auto put = [&](size_t offset, auto value) { std::memcpy(memory.data() + offset, &value, sizeof(value)); };
    put(input, 0x34564552u); // REV4
    put(input + 0x0c, 0x170u);
    put(input + 0x3c, 0x1b0u);
    const auto voice = input + 0x40;
    memory[voice + 8] = memory[voice + 9] = 1;
    memory[voice + 11] = 2; // mono PCM16
    put(voice + 0x0c, 48000u);
    put(voice + 0x18, 1u);
    put(voice + 0x1c, 0.875f);
    put(voice + 0x20, 1.0f);
    memory[voice + 0x24] = filter;
    put(voice + 0x26, int16_t(8192));
    put(voice + 0x28, int16_t(4096));
    put(voice + 0x2c, int16_t(2048));
    put(voice + 0x5c, -1);
    put(voice + 0x60, wave);
    put(voice + 0x68, uint64_t(count * 2u));
    put(voice + 0x74, count);
    memory[voice + 0x15e] = 1; // eight-tap resampling
    for (uint32_t n = 0; n < count; ++n)
        put(wave + 2u * n, static_cast<int16_t>(int(n * 47u % 16384u) - 8192));

    AudrenMixer running, restored;
    running.SetStarted(true);
    std::array<int16_t, AudrenMixer::kFrameSamples * 2u> a{}, b{};
    auto render = [&](AudrenMixer& mixer, auto& pcm) {
        AudrenMixer::UpdateStats stats{};
        CHECK(mixer.ProcessUpdate(memory.data(), input, 0x1b0, output, 0x200, pcm.data(), &stats));
        CHECK(stats.active_voices == 1 && stats.peak_abs_s16 != 0);
    };
    render(running, a);
    memory[voice + 8] = 0;
    memory[voice + 0x7a] = 1;
    AudrenMixerSnapshot snapshot;
    running.CaptureSnapshot(snapshot);
    restored.RestoreSnapshot(snapshot);
    unsigned mismatches = 0;
    for (int tick = 0; tick < 3; ++tick) {
        render(running, a);
        render(restored, b);
        for (size_t i = 0; i < a.size(); ++i) mismatches += a[i] != b[i];
    }
    std::fprintf(stderr, "Mixer filtered=%d mismatched samples=%u\n", int(filter), mismatches);
    CHECK(!mismatches);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--restore")
        return CheckContinuation(argv[2], 2, false, true) ? 0 : 1;
    char root[] = "/tmp/mariachii-opus-state-XXXXXX";
    CHECK(mkdtemp(root) != nullptr);
    const std::string path = std::string(root) + "/audio.sol";
    if (argc == 2 && std::string(argv[1]) == "--long") {
        CHECK(CheckContinuation(path, 2, false, false, 60000));
        CHECK(unlink(path.c_str()) == 0 && rmdir(root) == 0);
        return 0;
    }
    bool ok = true;
    for (int channels : {1, 2, 6}) {
        ok &= CheckContinuation(path, channels, false);
        if (channels == 2) {
            const pid_t child = fork();
            CHECK(child >= 0);
            if (!child) {
                execlp(argv[0], argv[0], "--restore", path.c_str(), static_cast<char*>(nullptr));
                _exit(127);
            }
            int status = 0;
            CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
        ok &= CheckContinuation(path, channels, true);
    }
    CheckBounds();
    CheckMixerContinuation(true);
    CheckMixerContinuation(false);
    CHECK(unlink(path.c_str()) == 0);
    CHECK(rmdir(root) == 0);
    CHECK(ok);
    return 0;
}
