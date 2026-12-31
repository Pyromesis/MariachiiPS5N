// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "audio/audren_mixer.h"
#include "platform/ps5/audio_out.h"

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

inline void WriteU32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
inline void WriteS32(uint8_t* p, int32_t v) { std::memcpy(p, &v, 4); }
inline void WriteU64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
inline void WriteF32(uint8_t* p, float v) { std::memcpy(p, &v, 4); }
inline void WriteS16(uint8_t* p, int16_t v) { std::memcpy(p, &v, 2); }
inline void WriteU16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

inline uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t ReadU64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

constexpr uint32_t MakeRev(uint32_t rev, bool native = false) {
    return static_cast<uint32_t>('R') |
           (static_cast<uint32_t>('E') << 8) |
           (static_cast<uint32_t>(native ? 'v' : 'V') << 16) |
           ((static_cast<uint32_t>('0') + rev) << 24);
}

// Builds a standard REV4 (v1) Update input buffer with optional VoiceChannelResource,
// N v1 voices, 1 Mix (FinalMix 0), and 1 CircularBufferSink.
struct UpdateLayoutV1 {
    std::vector<uint8_t> mem;
    uint64_t a_addr = 0x1000000ull;
    uint64_t b_addr = 0x1040000ull;
    uint64_t pcm_addr = 0x1080000ull;
    uint64_t ring_addr = 0x1100000ull;
    uint32_t voice_cnt = 1;
    uint32_t ch_res_cnt = 1;
    uint32_t sink_cnt = 1;
    uint32_t rev = MakeRev(4u);

    explicit UpdateLayoutV1(uint32_t voices = 1, uint32_t ch_res = 1, uint32_t sinks = 1)
        : mem(0x1400000u, 0u), voice_cnt(voices), ch_res_cnt(ch_res), sink_cnt(sinks) {}

    uint64_t InSize() const {
        return 0x40ull + 0x20ull + ch_res_cnt * 0x70ull + voice_cnt * 0x170ull +
               0x20ull + 0x930ull + sink_cnt * 0x140ull;
    }

    uint64_t OutSize() const {
        return 0x40ull + 0xB0ull + voice_cnt * 0x10ull + sink_cnt * 0x20ull + 0x20ull;
    }

    uint8_t* ChResPtr(uint32_t idx) {
        return mem.data() + a_addr + 0x40ull + 0x20ull + idx * 0x70ull;
    }

    uint8_t* VoicePtr(uint32_t idx) {
        return mem.data() + a_addr + 0x40ull + 0x20ull + ch_res_cnt * 0x70ull + idx * 0x170ull;
    }

    uint8_t* MixPtr() {
        return mem.data() + a_addr + 0x40ull + 0x20ull + ch_res_cnt * 0x70ull +
               voice_cnt * 0x170ull + 0x20ull;
    }

    uint8_t* SinkPtr(uint32_t idx) {
        return MixPtr() + 0x930ull + idx * 0x140ull;
    }

    void WriteHeaders() {
        uint8_t* a = mem.data() + a_addr;
        std::memset(a, 0, static_cast<size_t>(InSize()));
        WriteU32(a + 0x00, rev);
        WriteU32(a + 0x04, 0x20u); // behavior size
        WriteU32(a + 0x08, 0u);    // mem_pools
        WriteU32(a + 0x0C, voice_cnt * 0x170u);
        WriteU32(a + 0x10, ch_res_cnt * 0x70u);
        WriteU32(a + 0x14, 0u); // effects
        WriteU32(a + 0x18, 0x20u + 0x930u);
        WriteU32(a + 0x1C, sink_cnt * 0x140u);
        WriteU32(a + 0x3C, static_cast<uint32_t>(InSize()));

        // Channel resources (identity 1.0 to buffer 0)
        for (uint32_t i = 0; i < ch_res_cnt; ++i) {
            uint8_t* cr = ChResPtr(i);
            WriteU32(cr + 0x00, i);
            WriteF32(cr + 0x04, 1.0f);
            cr[0x64] = 1;
        }

        // Mix dirty header + FinalMix 0
        uint8_t* mh = MixPtr() - 0x20ull;
        WriteS32(mh + 0x04, 1);
        uint8_t* mx = MixPtr();
        WriteF32(mx + 0x00, 1.0f);
        WriteU32(mx + 0x08, 6u);
        mx[0x0C] = 1;
        WriteS32(mx + 0x10, 0);
        WriteS32(mx + 0x924, 0x7FFFFFFF);
        WriteS32(mx + 0x928, -1);
    }

    void SetupCircularSink(uint32_t idx, uint32_t ring_bytes, bool in_use = true) {
        uint8_t* sk = SinkPtr(idx);
        std::memset(sk, 0, 0x140);
        sk[0x00] = 2u; // CircularBufferSink
        sk[0x01] = in_use ? 1u : 0u;
        WriteU64(sk + 0x20, in_use ? ring_addr : 0ull);
        WriteU32(sk + 0x28, in_use ? ring_bytes : 0u);
        WriteU32(sk + 0x2C, 1u);
        WriteU32(sk + 0x30, 240u);
        sk[0x3C] = 0u;
    }

    uint64_t OutVoicePlayed(uint32_t idx) const {
        return ReadU64(mem.data() + b_addr + 0x40ull + idx * 0x10ull);
    }

    uint32_t OutVoiceConsumed(uint32_t idx) const {
        return ReadU32(mem.data() + b_addr + 0x40ull + idx * 0x10ull + 8ull);
    }

    uint32_t OutSinkOffset(uint32_t idx) const {
        return ReadU32(mem.data() + b_addr + 0x40ull + voice_cnt * 0x10ull + idx * 0x20ull);
    }
};

void TestMemorySinkExactHardwareWaveform() {
    UpdateLayoutV1 u(1, 1, 1);
    u.WriteHeaders();
    u.SetupCircularSink(0, 30720u, true);

    // Exact D11_MEMORY_SINK 960-sample stimulus
    std::vector<int16_t> stim(960u, 0);
    stim[32] = 16384;
    stim[257] = -8191;
    stim[515] = 32767;
    stim[820] = -32768;
    std::memcpy(u.mem.data() + u.pcm_addr, stim.data(), stim.size() * sizeof(int16_t));

    // Configure voice 0: 48 kHz mono PCM16, pitch=1.0, vol=0.5, biquad0 Q14 [8192, 4096, 0]
    uint8_t* vp = u.VoicePtr(0);
    vp[0x08] = 1; // is_new
    vp[0x09] = 1; // in_use
    vp[0x0A] = 0; // Started
    vp[0x0B] = 2; // PcmInt16
    WriteU32(vp + 0x0C, 48000u);
    WriteU32(vp + 0x18, 1u);
    WriteF32(vp + 0x1C, 1.0f);
    WriteF32(vp + 0x20, 0.5f);

    // Biquad 0
    vp[0x24] = 1;
    WriteS16(vp + 0x26, 8192);
    WriteS16(vp + 0x28, 4096);
    WriteS16(vp + 0x2A, 0);
    WriteS16(vp + 0x2C, 0);
    WriteS16(vp + 0x2E, 0);

    WriteU16(vp + 0x40, 0u); // wave_buffer_index
    WriteS32(vp + 0x58, 0);  // mix_id
    WriteS32(vp + 0x5C, -1); // splitter_id
    WriteU32(vp + 0x140, 0u);
    vp[0x15E] = 0u; // SrcQuality::Medium

    // WaveBuffer 0
    uint8_t* wp = vp + 0x60;
    WriteU64(wp + 0x00, u.pcm_addr);
    WriteU64(wp + 0x08, 1920ull);
    WriteS32(wp + 0x10, 0);
    WriteS32(wp + 0x14, 960);
    wp[0x1A] = 0; // sent_to_DSP = false

    mariachii::audio::AudrenMixer mixer;
    mixer.SetStarted(true);
    int16_t stereo[mariachii::audio::AudrenMixer::kFrameSamples * 2u]{};

    const uint64_t expected_played[10] = {240, 480, 720, 960, 960, 960, 960, 960, 960, 960};
    const uint32_t expected_consumed[10] = {0, 0, 0, 1, 1, 1, 1, 1, 1, 1};
    const uint32_t expected_sink_off[10] = {0, 0, 0, 480, 960, 1440, 1920, 2400, 2880, 3360};

    for (int f = 0; f < 10; ++f) {
        if (f == 1) {
            vp[0x08] = 0; // is_new = false
            wp[0x1A] = 1; // sent_to_DSP = true
        }
        const bool ok = mixer.ProcessUpdate(u.mem.data(), u.a_addr, u.InSize(),
                                            u.b_addr, u.OutSize(), stereo);
        Check(ok, "D11_MEMORY_SINK ProcessUpdate returns true");
        Check(u.OutVoicePlayed(0) == expected_played[f], "played_sample_count advances by exact 240/frame");
        Check(u.OutVoiceConsumed(0) == expected_consumed[f], "wave_buffers_consumed matches");
        Check(u.OutSinkOffset(0) == expected_sink_off[f], "CircularBufferSink writeOffset lag matches");
    }

    // Verify exact 960-sample output against hardware reference at +3 sample group delay.
    std::vector<int16_t> expected_ring(960u, 0);
    expected_ring[34] = 8;
    expected_ring[35] = 4084;
    expected_ring[36] = 2032;
    expected_ring[37] = -4;
    expected_ring[258] = 1;
    expected_ring[259] = -4;
    expected_ring[260] = -2042;
    expected_ring[261] = -1016;
    expected_ring[262] = 2;
    expected_ring[516] = -1;
    expected_ring[517] = 17;
    expected_ring[518] = 8168;
    expected_ring[519] = 4063;
    expected_ring[520] = -8;
    expected_ring[821] = 2;
    expected_ring[822] = -16;
    expected_ring[823] = -8168;
    expected_ring[824] = -4063;
    expected_ring[825] = 9;

    int32_t max_diff = 0;
    for (size_t i = 0; i < 960u; ++i) {
        int16_t got = 0;
        std::memcpy(&got, u.mem.data() + u.ring_addr + i * 2u, 2);
        const int32_t diff = std::abs(static_cast<int32_t>(got) - static_cast<int32_t>(expected_ring[i]));
        if (diff > max_diff) max_diff = diff;
    }
    Check(max_diff == 0, "D11_MEMORY_SINK waveform matches hardware bit-for-bit (0 LSB error)");

    // Verify disabling sink clears state cleanly and does not write guest memory.
    std::memset(u.mem.data() + u.ring_addr, 0x5A, 480u);
    u.SetupCircularSink(0, 0u, false);
    Check(mixer.ProcessUpdate(u.mem.data(), u.a_addr, u.InSize(), u.b_addr, u.OutSize(), stereo),
          "disabled sink update succeeds");
    Check(u.OutSinkOffset(0) == 0u, "disabled sink writeOffset is 0");
    bool untouched = true;
    for (size_t i = 0; i < 480u; ++i) {
        if (u.mem[u.ring_addr + i] != 0x5Au) untouched = false;
    }
    Check(untouched, "disabled sink does not overwrite guest ring memory");
}

void TestSrcQualitiesPitchAndGuards() {
    auto run_quality = [](uint8_t src_quality, uint8_t flags, float pitch, uint32_t sr,
                          int32_t wb_start, int32_t wb_end, uint64_t* out_played,
                          std::vector<int16_t>& out_pcm) {
        UpdateLayoutV1 u(1, 1, 0);
        u.WriteHeaders();
        std::vector<int16_t> stim(960u, 0);
        stim[16] = 16000;
        for (size_t i = 100; i < 960; ++i) stim[i] = 1000;
        std::memcpy(u.mem.data() + u.pcm_addr, stim.data(), stim.size() * sizeof(int16_t));

        uint8_t* vp = u.VoicePtr(0);
        vp[0x08] = 1;
        vp[0x09] = 1;
        vp[0x0A] = 0;
        vp[0x0B] = 2;
        WriteU32(vp + 0x0C, sr);
        WriteU32(vp + 0x18, 1u);
        WriteF32(vp + 0x1C, pitch);
        WriteF32(vp + 0x20, 1.0f);
        WriteS32(vp + 0x58, 0);
        WriteS32(vp + 0x5C, -1);
        WriteU32(vp + 0x140, 0u);
        vp[0x15C] = flags;
        vp[0x15E] = src_quality;

        uint8_t* wp = vp + 0x60;
        WriteU64(wp + 0x00, u.pcm_addr);
        WriteU64(wp + 0x08, 1920ull);
        WriteS32(wp + 0x10, wb_start);
        WriteS32(wp + 0x14, wb_end);
        wp[0x1A] = 0;

        mariachii::audio::AudrenMixer mixer;
        mixer.SetStarted(true);
        int16_t stereo[mariachii::audio::AudrenMixer::kFrameSamples * 2u]{};
        mixer.ProcessUpdate(u.mem.data(), u.a_addr, u.InSize(), u.b_addr, u.OutSize(), stereo);
        *out_played = u.OutVoicePlayed(0);
        out_pcm.resize(mariachii::audio::AudrenMixer::kFrameSamples);
        for (size_t i = 0; i < out_pcm.size(); ++i) out_pcm[i] = stereo[i * 2u];
    };

    uint64_t played = 0;
    std::vector<int16_t> pcm;

    // Low quality (nearest neighbor)
    run_quality(2u, 0u, 1.0f, 48000u, 0, 960, &played, pcm);
    Check(played == 240u, "SrcQuality::Low advances by 240 samples");
    Check(pcm[20] > 10000, "SrcQuality::Low emits impulse");

    // High quality (8-tap polyphase)
    run_quality(1u, 0u, 1.0f, 48000u, 0, 960, &played, pcm);
    Check(played == 240u, "SrcQuality::High advances by 240 samples");
    Check(pcm[20] > 10000 || pcm[21] > 10000, "SrcQuality::High emits impulse");

    // skip_src (flags & 2) -> zero delay at index 16
    run_quality(0u, 2u, 2.0f, 48000u, 0, 960, &played, pcm);
    Check(played == 240u, "skip_src advances by 240 samples regardless of pitch");
    Check(pcm[16] >= 15998 && pcm[16] <= 16000, "skip_src preserves zero delay at index 16");

    // Pitch scaling (0.5x and 1.5x)
    run_quality(0u, 0u, 0.5f, 48000u, 0, 960, &played, pcm);
    Check(played == 120u, "pitch=0.5 advances by 120 samples");
    run_quality(0u, 0u, 1.5f, 48000u, 0, 960, &played, pcm);
    Check(played == 360u, "pitch=1.5 advances by 360 samples");

    // Negative / zero / NaN pitch guards -> silence and no progress
    for (float bad_pitch : {-1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN()}) {
        run_quality(0u, 0u, bad_pitch, 48000u, 0, 960, &played, pcm);
        Check(played == 0u, "invalid pitch does not advance played_sample_count");
        bool all_zero = true;
        for (int16_t s : pcm) {
            if (s != 0) all_zero = false;
        }
        Check(all_zero, "invalid pitch outputs silence");
    }

    // Invalid WaveBuf bounds (end <= start or start < 0)
    run_quality(0u, 0u, 1.0f, 48000u, 50, 50, &played, pcm);
    Check(played == 0u, "empty wavebuf ignored");
    run_quality(0u, 0u, 1.0f, 48000u, -1, 100, &played, pcm);
    Check(played == 0u, "negative start_offset wavebuf ignored");
}

void TestVoiceV2And49VoiceCollision() {
    // 1. 49 v1 voices on REV4: 49 * 0x170 == 46 * 0x188 == 18032.
    // Voice 48 (index 48) must be parsed as v1 and produce non-zero audio.
    {
        UpdateLayoutV1 u(49u, 1u, 0u);
        u.rev = MakeRev(4u);
        u.WriteHeaders();
        std::vector<int16_t> tone(240u, 5000);
        std::memcpy(u.mem.data() + u.pcm_addr, tone.data(), tone.size() * sizeof(int16_t));

        uint8_t* vp = u.VoicePtr(48u);
        vp[0x08] = 1;
        vp[0x09] = 1;
        vp[0x0A] = 0;
        vp[0x0B] = 2;
        WriteU32(vp + 0x0C, 48000u);
        WriteU32(vp + 0x18, 1u);
        WriteF32(vp + 0x1C, 1.0f);
        WriteF32(vp + 0x20, 1.0f);
        WriteS32(vp + 0x58, 0);
        WriteS32(vp + 0x5C, -1);
        WriteU32(vp + 0x140, 0u);
        uint8_t* wp = vp + 0x60;
        WriteU64(wp + 0x00, u.pcm_addr);
        WriteU64(wp + 0x08, 480ull);
        WriteS32(wp + 0x10, 0);
        WriteS32(wp + 0x14, 240);

        mariachii::audio::AudrenMixer mixer;
        mixer.SetStarted(true);
        int16_t stereo[mariachii::audio::AudrenMixer::kFrameSamples * 2u]{};
        mariachii::audio::AudrenMixer::UpdateStats stats{};
        Check(mixer.ProcessUpdate(u.mem.data(), u.a_addr, u.InSize(),
                                  u.b_addr, u.OutSize(), stereo, &stats),
              "49-voice REV4 update succeeds");
        Check(stats.total_voices == 49u, "49 v1 voices detected (not misparsed as 46 v2 voices)");
        Check(stats.active_voices == 1u && u.OutVoicePlayed(48u) == 240u,
              "voice 48 active and played 240 samples");
        Check(stereo[20] > 4000, "voice 48 rendered into FinalMix");
    }

    // 2. Voice v2 (REV15): verify 0x188 stride, float biquad, +0x174 flags, +0x176 src_quality
    {
        std::vector<uint8_t> mem(0x1400000u, 0u);
        const uint64_t a_addr = 0x1000000ull;
        const uint64_t b_addr = 0x1040000ull;
        const uint64_t pcm_addr = 0x1080000ull;
        const uint64_t in_sz = 0x40ull + 0x20ull + 0x70ull + 0x188ull + 0x20ull + 0x930ull;
        const uint64_t out_sz = 0x40ull + 0xB0ull + 0x10ull + 0x20ull;

        std::vector<int16_t> tone(240u, 4000);
        std::memcpy(mem.data() + pcm_addr, tone.data(), tone.size() * sizeof(int16_t));

        uint8_t* a = mem.data() + a_addr;
        WriteU32(a + 0x00, MakeRev(15u, true)); // REv?
        WriteU32(a + 0x04, 0x20u);
        WriteU32(a + 0x0C, 0x188u);
        WriteU32(a + 0x10, 0x70u);
        WriteU32(a + 0x18, 0x20u + 0x930u);
        WriteU32(a + 0x3C, static_cast<uint32_t>(in_sz));

        uint8_t* cr = a + 0x60;
        WriteU32(cr + 0x00, 0u);
        WriteF32(cr + 0x04, 1.0f);
        cr[0x64] = 1;

        uint8_t* vp = cr + 0x70;
        vp[0x08] = 1;
        vp[0x09] = 1;
        vp[0x0A] = 0;
        vp[0x0B] = 2;
        WriteU32(vp + 0x0C, 48000u);
        WriteU32(vp + 0x18, 1u);
        WriteF32(vp + 0x1C, 1.0f);
        WriteF32(vp + 0x20, 1.0f);
        // Float biquad 0 at +0x24: gain 0.5f
        vp[0x24] = 1;
        WriteF32(vp + 0x28, 0.5f);
        WriteU32(vp + 0x58, 0u);
        WriteS32(vp + 0x70, 0);
        WriteS32(vp + 0x74, -1);
        uint8_t* wp = vp + 0x78;
        WriteU64(wp + 0x00, pcm_addr);
        WriteU64(wp + 0x08, 480ull);
        WriteS32(wp + 0x10, 0);
        WriteS32(wp + 0x14, 240);
        WriteU32(vp + 0x158, 0u);
        vp[0x174] = 2u; // skip_src
        vp[0x176] = 1u; // High

        uint8_t* mh = vp + 0x188;
        WriteS32(mh + 0x04, 1);
        uint8_t* mx = mh + 0x20;
        WriteF32(mx + 0x00, 1.0f);
        WriteU32(mx + 0x08, 2u);
        mx[0x0C] = 1;
        WriteS32(mx + 0x10, 0);
        WriteS32(mx + 0x924, 0x7FFFFFFF);
        WriteS32(mx + 0x928, -1);

        mariachii::audio::AudrenMixer mixer;
        mixer.SetStarted(true);
        int16_t stereo[mariachii::audio::AudrenMixer::kFrameSamples * 2u]{};
        mariachii::audio::AudrenMixer::UpdateStats stats{};
        Check(mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo, &stats),
              "v2 REV15 update succeeds");
        Check(stats.total_voices == 1u && stats.active_voices == 1u, "v2 voice active");
        Check(stereo[0] >= 1999 && stereo[0] <= 2000 && stereo[478] >= 1999 && stereo[478] <= 2000,
              "v2 float biquad + skip_src produces 2000");
    }
}

void TestAdpcmLoopAndSplitterSubmix() {
    // Test ADPCM decode + loop + reset_played_on_loop + Splitter -> Submix1 -> FinalMix0
    std::vector<uint8_t> mem(0x1400000u, 0u);
    const uint64_t a_addr = 0x1000000ull;
    const uint64_t b_addr = 0x1040000ull;
    const uint64_t coef_addr = 0x1070000ull;
    const uint64_t adpcm_addr = 0x1080000ull;

    // Identity ADPCM coefs (c0=0, c1=0), scale=8 -> step 1 = 256
    // 10 ADPCM frames = 140 samples (80 bytes)
    for (int f = 0; f < 10; ++f) {
        uint8_t* fr = mem.data() + adpcm_addr + f * 8;
        fr[0] = 0x08u; // scale=8, coef_idx=0
        std::memset(fr + 1, 0x22u, 7); // +2, +2
    }

    // Splitter section: SNDH(0x20) + SNDI(0x10 + 4 + 12 = 0x20) + SNDD(0x70) = 0xB0 bytes
    const uint32_t sp_sz = 0xB0u;
    const uint32_t mix_sz = 0x20u + 2u * 0x930u;
    const uint64_t in_sz = 0x40ull + 0x20ull + 0x70ull + 0x170ull + sp_sz + mix_sz;
    const uint64_t out_sz = 0x40ull + 0xB0ull + 0x10ull + 0x20ull;

    uint8_t* a = mem.data() + a_addr;
    WriteU32(a + 0x00, MakeRev(10u)); // REV10 -> v1
    WriteU32(a + 0x04, 0x20u);
    WriteU32(a + 0x0C, 0x170u);
    WriteU32(a + 0x10, 0x70u);
    WriteU32(a + 0x18, mix_sz);
    WriteU32(a + 0x24, sp_sz);
    WriteU32(a + 0x3C, static_cast<uint32_t>(in_sz));

    uint8_t* cr = a + 0x60;
    WriteU32(cr + 0x00, 0u);
    WriteF32(cr + 0x04, 1.0f);
    cr[0x64] = 1;

    uint8_t* vp = cr + 0x70;
    vp[0x08] = 1;
    vp[0x09] = 1;
    vp[0x0A] = 0;
    vp[0x0B] = 6; // Adpcm
    WriteU32(vp + 0x0C, 48000u);
    WriteU32(vp + 0x18, 1u);
    WriteF32(vp + 0x1C, 1.0f);
    WriteF32(vp + 0x20, 1.0f);
    WriteU64(vp + 0x48, coef_addr);
    WriteU64(vp + 0x50, 32ull);
    WriteS32(vp + 0x58, 0x7FFFFFFF); // UnusedMixId -> route via splitter
    WriteS32(vp + 0x5C, 0);          // splitter_id = 0
    WriteU32(vp + 0x140, 0u);
    vp[0x15C] = 1u; // reset_played_on_loop

    uint8_t* wp = vp + 0x60;
    WriteU64(wp + 0x00, adpcm_addr);
    WriteU64(wp + 0x08, 80ull);
    WriteS32(wp + 0x10, 0);
    WriteS32(wp + 0x14, 140);
    wp[0x18] = 1; // loop
    WriteS32(wp + 0x1C, 1); // loop_count = 1
    WriteU32(wp + 0x30, 0u);
    WriteU32(wp + 0x34, 140u);

    // Splitter
    uint8_t* sp = vp + 0x170;
    WriteU32(sp + 0x00, 0x48444E53u); // 'SNDH'
    WriteU32(sp + 0x04, 1u);
    WriteU32(sp + 0x08, 1u);
    uint8_t* si = sp + 0x20;
    WriteU32(si + 0x00, 0x49444E53u); // 'SNDI'
    WriteS32(si + 0x04, 0);
    WriteU32(si + 0x0C, 1u);
    WriteU32(si + 0x10, 0u); // dest_id 0
    uint8_t* sd = sp + 0x40;
    WriteU32(sd + 0x00, 0x44444E53u); // 'SNDD'
    WriteS32(sd + 0x04, 0);
    WriteF32(sd + 0x08, 1.0f);
    WriteU32(sd + 0x68, 1u); // mix_id = 1
    sd[0x6C] = 1;            // in_use

    // Mixes: submix 1 -> FinalMix 0
    uint8_t* mh = sp + sp_sz;
    WriteS32(mh + 0x04, 2);
    uint8_t* m0 = mh + 0x20;
    WriteF32(m0 + 0x00, 1.0f);
    WriteU32(m0 + 0x08, 2u);
    m0[0x0C] = 1;
    WriteS32(m0 + 0x10, 0);
    WriteS32(m0 + 0x924, 0x7FFFFFFF);
    WriteS32(m0 + 0x928, -1);

    uint8_t* m1 = m0 + 0x930;
    WriteF32(m1 + 0x00, 1.0f);
    WriteU32(m1 + 0x08, 2u);
    m1[0x0C] = 1;
    WriteS32(m1 + 0x10, 1);
    WriteF32(m1 + 0x24, 1.0f); // sb 0 -> db 0
    WriteS32(m1 + 0x924, 0);   // dest FinalMix 0
    WriteS32(m1 + 0x928, -1);

    mariachii::audio::AudrenMixer mixer;
    mixer.SetStarted(true);
    int16_t stereo[mariachii::audio::AudrenMixer::kFrameSamples * 2u]{};
    mariachii::audio::AudrenMixer::UpdateStats stats{};
    Check(mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo, &stats),
          "ADPCM loop + splitter + submix update succeeds");
    Check(stats.adpcm_voices == 1u, "ADPCM voice counted");
    Check(stereo[10] > 400 && stereo[10] < 600, "ADPCM + Splitter -> Submix -> FinalMix produces ~512");
    // On first 240-sample frame over 140-sample buffer with loop_count=1:
    // plays 140 -> loops (resets played to 0) -> plays remaining 100 -> played == 100
    const uint64_t played = ReadU64(mem.data() + b_addr + 0x40ull);
    Check(played == 100u, "ADPCM reset_played_on_loop resets at loop point and ends at 100");
}

void TestHwOpusPoolValidation() {
    mariachii::audio::HwOpusPool pool;
    Check(pool.OpenSingle(1u, 48000u, 2u), "OpenSingle 48k stereo succeeds");
    Check(pool.OpenSingle(2u, 24000u, 1u), "OpenSingle 24k mono succeeds");
    Check(!pool.OpenSingle(3u, 48000u, 0u), "OpenSingle 0ch rejected");
    Check(!pool.OpenSingle(4u, 48000u, 3u), "OpenSingle 3ch rejected");

    const uint8_t map2[2]{0, 1};
    Check(pool.OpenMultiStream(10u, 48000u, 2u, 1u, 1u, map2), "OpenMultiStream 2ch 1/1 valid");

    const uint8_t map6[6]{0, 1, 2, 3, 4, 255};
    Check(pool.OpenMultiStream(11u, 48000u, 6u, 4u, 2u, map6), "OpenMultiStream 6ch with silent 255 valid");

    // Invalid multistream configs
    Check(!pool.OpenMultiStream(12u, 48000u, 0u, 1u, 0u, map2), "OpenMultiStream 0ch rejected");
    Check(!pool.OpenMultiStream(13u, 48000u, 9u, 1u, 0u, map6), "OpenMultiStream 9ch rejected");
    Check(!pool.OpenMultiStream(14u, 48000u, 2u, 0u, 0u, map2), "OpenMultiStream 0 streams rejected");
    Check(!pool.OpenMultiStream(15u, 48000u, 2u, 9u, 0u, map2), "OpenMultiStream >8 streams rejected");
    Check(!pool.OpenMultiStream(16u, 48000u, 2u, 1u, 2u, map2), "OpenMultiStream coupled > streams rejected");
    const uint8_t bad_map[2]{0, 2}; // 1/1 -> max stream ch = 2, so index 2 is invalid
    Check(!pool.OpenMultiStream(17u, 48000u, 2u, 1u, 1u, bad_map), "OpenMultiStream invalid mapping entry rejected");
    Check(!pool.OpenMultiStream(18u, 48000u, 2u, 1u, 0u, nullptr),
          "OpenMultiStream null mapping with ch > streams+coupled rejected");

    // Invalid DecodePacket inputs
    uint8_t out_pcm[1920 * 4]{};
    uint32_t consumed = 0, spc = 0;
    const uint8_t tiny[4]{};
    Check(!pool.DecodePacket(1u, nullptr, 4u, out_pcm, sizeof(out_pcm), false, &consumed, &spc),
          "DecodePacket nullptr rejected");
    Check(!pool.DecodePacket(1u, tiny, 0u, out_pcm, sizeof(out_pcm), false, &consumed, &spc),
          "DecodePacket empty rejected");
    Check(!pool.DecodePacket(1u, tiny, 4u, out_pcm, 2u, false, &consumed, &spc),
          "DecodePacket tiny output buffer rejected");
    pool.Shutdown();
}

void TestPs5AudioOutRingAndClamping() {
    mariachii::platform::Ps5AudioOut ao;
    Check(ao.Init(), "Ps5AudioOut Init succeeds");

    // Push chunk larger than kMaxLatencyFrames: ring must clamp to <= kMaxLatencyFrames and keep newest tail.
    std::vector<int16_t> big(6000u * 2u);
    for (size_t i = 0; i < 6000u; ++i) {
        big[i * 2u + 0u] = static_cast<int16_t>(i);
        big[i * 2u + 1u] = static_cast<int16_t>(i);
    }
    ao.PushStereoS16(big.data(), 6000u);
    Check(ao.BufferedFrames() <= mariachii::platform::Ps5AudioOut::kMaxLatencyFrames,
          "BufferedFrames bounded by kMaxLatencyFrames after oversized push");
    Check(ao.DroppedFrames() > 0u, "DroppedFrames increments on latency cap drop");

    std::vector<int16_t> popped(mariachii::platform::Ps5AudioOut::kMaxLatencyFrames * 2u, 0);
    const size_t got = ao.PopMixedGrain(popped.data(), ao.BufferedFrames());
    Check(got > 0u && popped[(got - 1u) * 2u] == 5999,
          "Newest tail sample preserved on ring overflow drop");

    // Verify dual-ring mixing saturation & NaN master volume safety
    ao.SetMasterVolume(std::numeric_limits<float>::quiet_NaN());
    const int16_t a[4] = {30000, -30000, 1234, -1234};
    const int16_t b[4] = {10000, -10000, 1000, -1000};
    ao.PushStereoS16(a, 2u);
    ao.PushAuxStereoS16(b, 2u);
    int16_t mixed[4]{};
    Check(ao.PopMixedGrain(mixed, 2u) == 2u, "dual-ring mixed pop returns 2 frames");
    Check(mixed[0] == 32767 && mixed[1] == -32768 && mixed[2] == 2234 && mixed[3] == -2234,
          "dual-ring mixing saturates cleanly");

    ao.Shutdown();
}

void TestAdversarialAudioEdgeCases() {
    using mariachii::audio::AudrenMixer;

    // 1. 49 v1 voices on REV10 (0x3A564552) vs 46 v2 voices on REV15 (0x3F764552) (exact 18032-byte collision)
    {
        std::vector<uint8_t> mem(0x1400000u, 0u);
        const uint64_t a_addr = 0x1000000ull, b_addr = 0x1040000ull, pcm_addr = 0x1080000ull;
        std::vector<int16_t> tone(240u, 3000);
        std::memcpy(mem.data() + pcm_addr, tone.data(), tone.size() * 2u);

        {
            const uint64_t in_sz = 0x40ull + 0x20ull + 0x70ull + 49ull * 0x170ull + 0x20ull + 0x930ull;
            const uint64_t out_sz = 0x40ull + 0xB0ull + 49ull * 0x10ull + 0x20ull;
            uint8_t* a = mem.data() + a_addr;
            std::memset(a, 0, in_sz);
            WriteU32(a + 0x00, MakeRev(10u));
            WriteU32(a + 0x04, 0x20u);
            WriteU32(a + 0x0C, 49u * 0x170u);
            WriteU32(a + 0x10, 0x70u);
            WriteU32(a + 0x18, 0x20u + 0x930u);
            WriteU32(a + 0x3C, static_cast<uint32_t>(in_sz));
            uint8_t* cr = a + 0x60;
            WriteF32(cr + 0x04, 1.0f);
            cr[0x64] = 1;
            uint8_t* vp = cr + 0x70 + 48u * 0x170u;
            vp[0x08] = 1;
            vp[0x09] = 1;
            vp[0x0A] = 0;
            vp[0x0B] = 2;
            WriteU32(vp + 0x0C, 48000u);
            WriteU32(vp + 0x18, 1u);
            WriteF32(vp + 0x1C, 1.0f);
            WriteF32(vp + 0x20, 1.0f);
            WriteS32(vp + 0x58, 0);
            WriteS32(vp + 0x5C, -1);
            uint8_t* wp = vp + 0x60;
            WriteU64(wp + 0x00, pcm_addr);
            WriteU64(wp + 0x08, 480ull);
            WriteS32(wp + 0x14, 240);
            uint8_t* mh = cr + 0x70 + 49u * 0x170u;
            WriteS32(mh + 0x04, 1);
            uint8_t* mx = mh + 0x20;
            WriteF32(mx + 0x00, 1.0f);
            WriteU32(mx + 0x08, 2u);
            mx[0x0C] = 1;
            WriteS32(mx + 0x924, 0x7FFFFFFF);
            WriteS32(mx + 0x928, -1);

            AudrenMixer mixer;
            mixer.SetStarted(true);
            int16_t stereo[AudrenMixer::kFrameSamples * 2u]{};
            AudrenMixer::UpdateStats st{};
            Check(mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo, &st),
                  "REV10 49-voice update succeeds");
            Check(st.total_voices == 49u && st.active_voices == 1u && stereo[20] > 2000,
                  "REV10 49 v1 voices parsed without v2 collision");
        }

        {
            const uint64_t in_sz = 0x40ull + 0x20ull + 0x70ull + 46ull * 0x188ull + 0x20ull + 0x930ull;
            const uint64_t out_sz = 0x40ull + 0xB0ull + 46ull * 0x10ull + 0x20ull;
            uint8_t* a = mem.data() + a_addr;
            std::memset(a, 0, in_sz);
            WriteU32(a + 0x00, MakeRev(15u, true));
            WriteU32(a + 0x04, 0x20u);
            WriteU32(a + 0x0C, 46u * 0x188u);
            WriteU32(a + 0x10, 0x70u);
            WriteU32(a + 0x18, 0x20u + 0x930u);
            WriteU32(a + 0x3C, static_cast<uint32_t>(in_sz));
            uint8_t* cr = a + 0x60;
            WriteF32(cr + 0x04, 1.0f);
            cr[0x64] = 1;
            uint8_t* vp = cr + 0x70 + 45u * 0x188u;
            vp[0x08] = 1;
            vp[0x09] = 1;
            vp[0x0A] = 0;
            vp[0x0B] = 2;
            WriteU32(vp + 0x0C, 48000u);
            WriteU32(vp + 0x18, 1u);
            WriteF32(vp + 0x1C, 1.0f);
            WriteF32(vp + 0x20, 1.0f);
            WriteS32(vp + 0x70, 0);
            WriteS32(vp + 0x74, -1);
            uint8_t* wp = vp + 0x78;
            WriteU64(wp + 0x00, pcm_addr);
            WriteU64(wp + 0x08, 480ull);
            WriteS32(wp + 0x14, 240);
            uint8_t* mh = cr + 0x70 + 46u * 0x188u;
            WriteS32(mh + 0x04, 1);
            uint8_t* mx = mh + 0x20;
            WriteF32(mx + 0x00, 1.0f);
            WriteU32(mx + 0x08, 2u);
            mx[0x0C] = 1;
            WriteS32(mx + 0x924, 0x7FFFFFFF);
            WriteS32(mx + 0x928, -1);

            AudrenMixer mixer;
            mixer.SetStarted(true);
            int16_t stereo[AudrenMixer::kFrameSamples * 2u]{};
            AudrenMixer::UpdateStats st{};
            Check(mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo, &st),
                  "REV15 46-voice v2 update succeeds");
            Check(st.total_voices == 46u && st.active_voices == 1u && stereo[20] > 2000,
                  "REV15 46 v2 voices parsed cleanly");
        }
    }

    // 2. Extreme pitch clamping (0.001..8.0, +inf/-inf) & multi-frame unaligned CircularBufferSink wraparound
    {
        std::vector<uint8_t> mem(0x1400000u, 0u);
        const uint64_t a_addr = 0x1000000ull, b_addr = 0x1040000ull, pcm_addr = 0x1080000ull, ring_addr = 0x1100000ull;
        std::vector<int16_t> stim(2400u, 2000);
        std::memcpy(mem.data() + pcm_addr, stim.data(), stim.size() * 2u);

        const uint64_t in_sz = 0x40ull + 0x20ull + 0x70ull + 0x170ull + 0x20ull + 0x930ull + 0x140ull;
        const uint64_t out_sz = 0x40ull + 0xB0ull + 0x10ull + 0x20ull + 0x20ull;
        auto setup = [&](float pitch, uint8_t qual, int32_t end_samp, uint32_t ring_sz) {
            uint8_t* a = mem.data() + a_addr;
            std::memset(a, 0, in_sz);
            WriteU32(a + 0x00, MakeRev(4u));
            WriteU32(a + 0x04, 0x20u);
            WriteU32(a + 0x0C, 0x170u);
            WriteU32(a + 0x10, 0x70u);
            WriteU32(a + 0x18, 0x20u + 0x930u);
            WriteU32(a + 0x1C, 0x140u);
            WriteU32(a + 0x3C, static_cast<uint32_t>(in_sz));
            uint8_t* cr = a + 0x60;
            WriteF32(cr + 0x04, 1.0f);
            cr[0x64] = 1;
            uint8_t* vp = cr + 0x70;
            vp[0x08] = 1;
            vp[0x09] = 1;
            vp[0x0A] = 0;
            vp[0x0B] = 2;
            WriteU32(vp + 0x0C, 48000u);
            WriteU32(vp + 0x18, 1u);
            WriteF32(vp + 0x1C, pitch);
            WriteF32(vp + 0x20, 1.0f);
            WriteS32(vp + 0x58, 0);
            WriteS32(vp + 0x5C, -1);
            vp[0x15E] = qual;
            uint8_t* wp = vp + 0x60;
            WriteU64(wp + 0x00, pcm_addr);
            WriteU64(wp + 0x08, stim.size() * 2u);
            WriteS32(wp + 0x14, end_samp);
            uint8_t* mh = vp + 0x170;
            WriteS32(mh + 0x04, 1);
            uint8_t* mx = mh + 0x20;
            WriteF32(mx + 0x00, 1.0f);
            WriteU32(mx + 0x08, 2u);
            mx[0x0C] = 1;
            WriteS32(mx + 0x924, 0x7FFFFFFF);
            WriteS32(mx + 0x928, -1);
            uint8_t* sk = mx + 0x930;
            sk[0] = 2u;
            sk[1] = 1u;
            WriteU64(sk + 0x20, ring_addr);
            WriteU32(sk + 0x28, ring_sz);
            WriteU32(sk + 0x2C, 1u);
            WriteU32(sk + 0x30, 240u);
        };

        AudrenMixer mixer;
        mixer.SetStarted(true);
        int16_t stereo[AudrenMixer::kFrameSamples * 2u]{};

        setup(1e38f, 1u, 2400, 4800u);
        mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        Check(ReadU64(mem.data() + b_addr + 0x40ull) == 1920ull,
              "extreme finite pitch clamps rate_ratio to 8.0x on High quality");

        setup(std::numeric_limits<float>::infinity(), 1u, 2400, 4800u);
        mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        Check(ReadU64(mem.data() + b_addr + 0x40ull) == 0ull, "+inf pitch rejected");

        setup(-std::numeric_limits<float>::infinity(), 1u, 2400, 4800u);
        mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        Check(ReadU64(mem.data() + b_addr + 0x40ull) == 0ull, "-inf pitch rejected");

        setup(1e-7f, 0u, 2400, 4800u);
        for (int f = 0; f < 5; ++f) {
            if (f == 1) {
                mem[a_addr + 0x60 + 0x70 + 0x08] = 0;
                mem[a_addr + 0x60 + 0x70 + 0x60 + 0x1A] = 1;
            }
            mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        }
        Check(ReadU64(mem.data() + b_addr + 0x40ull) == 1ull,
              "tiny positive pitch clamps rate_ratio to 0.001x");

        setup(1.0f, 0u, 2400, 500u);
        std::memset(mem.data() + ring_addr, 0, 512u);
        for (int f = 0; f < 5; ++f) {
            if (f == 1) {
                mem[a_addr + 0x60 + 0x70 + 0x08] = 0;
                mem[a_addr + 0x60 + 0x70 + 0x60 + 0x1A] = 1;
            }
            mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        }
        bool guard_ok = true;
        for (size_t i = 500; i < 512; ++i) {
            if (mem[ring_addr + i] != 0) guard_ok = false;
        }
        Check(guard_ok, "CircularBufferSink multi-frame unaligned wraparound has no OOB write");
    }

    // 3. Starvation (got=238 < 240) -> 5 starved frames -> silent recovery must reset sample_history
    {
        std::vector<uint8_t> mem(0x1400000u, 0u);
        const uint64_t a_addr = 0x1000000ull, b_addr = 0x1040000ull, pcm0 = 0x1080000ull, pcm1 = 0x1090000ull;
        std::vector<int16_t> loud(238u, 30000);
        std::memcpy(mem.data() + pcm0, loud.data(), loud.size() * 2u);

        const uint64_t in_sz = 0x40ull + 0x20ull + 0x70ull + 0x170ull + 0x20ull + 0x930ull;
        const uint64_t out_sz = 0x40ull + 0xB0ull + 0x10ull + 0x20ull;
        uint8_t* a = mem.data() + a_addr;
        WriteU32(a + 0x00, MakeRev(4u));
        WriteU32(a + 0x04, 0x20u);
        WriteU32(a + 0x0C, 0x170u);
        WriteU32(a + 0x10, 0x70u);
        WriteU32(a + 0x18, 0x20u + 0x930u);
        WriteU32(a + 0x3C, static_cast<uint32_t>(in_sz));
        uint8_t* cr = a + 0x60;
        WriteF32(cr + 0x04, 1.0f);
        cr[0x64] = 1;
        uint8_t* vp = cr + 0x70;
        vp[0x08] = 1;
        vp[0x09] = 1;
        vp[0x0A] = 0;
        vp[0x0B] = 2;
        WriteU32(vp + 0x0C, 48000u);
        WriteU32(vp + 0x18, 1u);
        WriteF32(vp + 0x1C, 1.0f);
        WriteF32(vp + 0x20, 1.0f);
        WriteS32(vp + 0x58, 0);
        WriteS32(vp + 0x5C, -1);
        uint8_t* wp0 = vp + 0x60;
        WriteU64(wp0 + 0x00, pcm0);
        WriteU64(wp0 + 0x08, 476ull);
        WriteS32(wp0 + 0x14, 238);
        uint8_t* mh = vp + 0x170;
        WriteS32(mh + 0x04, 1);
        uint8_t* mx = mh + 0x20;
        WriteF32(mx + 0x00, 1.0f);
        WriteU32(mx + 0x08, 2u);
        mx[0x0C] = 1;
        WriteS32(mx + 0x924, 0x7FFFFFFF);
        WriteS32(mx + 0x928, -1);

        AudrenMixer mixer;
        mixer.SetStarted(true);
        int16_t stereo[AudrenMixer::kFrameSamples * 2u]{};
        mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        vp[0x08] = 0;
        wp0[0x1A] = 1;
        for (int f = 0; f < 5; ++f) {
            mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        }
        uint8_t* wp1 = vp + 0x60 + 0x38;
        WriteU64(wp1 + 0x00, pcm1);
        WriteU64(wp1 + 0x08, 480ull);
        WriteS32(wp1 + 0x14, 240);
        wp1[0x1A] = 0;
        mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, out_sz, stereo);
        int32_t max_pop = 0;
        for (int i = 0; i < 480; ++i) {
            const int32_t av = std::abs(static_cast<int32_t>(stereo[i]));
            if (av > max_pop) max_pop = av;
        }
        Check(max_pop == 0, "starvation -> silent recovery resets stale sample_history (no pop)");
    }

    // 4. Splitter SNDI dcnt=0x40000001u 32-bit overflow must be rejected without crash/OOM
    {
        const pid_t pid = ::fork();
        if (pid == 0) {
            struct rlimit rl{256ull * 1024ull * 1024ull, 256ull * 1024ull * 1024ull};
            setrlimit(RLIMIT_AS, &rl);
            std::vector<uint8_t> mem(0x1200000u, 0u);
            const uint64_t a_addr = 0x1000000ull, b_addr = 0x1040000ull;
            const uint32_t sp_sz = 0x40u;
            const uint64_t in_sz = 0x40ull + sp_sz;
            uint8_t* a = mem.data() + a_addr;
            WriteU32(a + 0x00, MakeRev(10u));
            WriteU32(a + 0x24, sp_sz);
            WriteU32(a + 0x3C, static_cast<uint32_t>(in_sz));
            uint8_t* sp = a + 0x40;
            WriteU32(sp + 0x00, 0x48444E53u); // 'SNDH'
            WriteU32(sp + 0x04, 1u);
            WriteU32(sp + 0x08, 0u);
            WriteU32(sp + 0x20, 0x49444E53u); // 'SNDI'
            WriteS32(sp + 0x24, 0);
            WriteU32(sp + 0x2C, 0x40000001u); // dcnt * 4u overflows uint32_t to 4u
            AudrenMixer mixer;
            int16_t stereo[AudrenMixer::kFrameSamples * 2u]{};
            mixer.ProcessUpdate(mem.data(), a_addr, in_sz, b_addr, 0x200u, stereo);
            _exit(0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        Check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "Splitter SNDI dcnt*4u integer overflow rejected cleanly");
    }
}

void TestAutonomousDspAndPacing() {
    using mariachii::audio::AudrenMixer;
    // 1. Compare 4 synchronous ProcessUpdate ticks against 1 ApplyUpdateInput +
    //    4 RenderFrame ticks (simulating a 50-60 Hz caller with 3 autonomous 200 Hz
    //    DSP ticks between RequestUpdate IPC calls) + WriteUpdateOutput.
    UpdateLayoutV1 sync_u(1, 1, 1);
    UpdateLayoutV1 auto_u(1, 1, 1);
    sync_u.rev = MakeRev(5u);
    auto_u.rev = MakeRev(5u);
    sync_u.WriteHeaders();
    auto_u.WriteHeaders();
    sync_u.SetupCircularSink(0, 30720u, true);
    auto_u.SetupCircularSink(0, 30720u, true);

    std::vector<int16_t> tone(960u, 0);
    for (size_t i = 0; i < tone.size(); ++i) {
        tone[i] = static_cast<int16_t>(std::sin(2.0 * 3.14159265358979 * 440.0 * static_cast<double>(i) / 48000.0) * 16000.0);
    }
    std::memcpy(sync_u.mem.data() + sync_u.pcm_addr, tone.data(), tone.size() * sizeof(int16_t));
    std::memcpy(auto_u.mem.data() + auto_u.pcm_addr, tone.data(), tone.size() * sizeof(int16_t));

    auto init_voice = [](UpdateLayoutV1& u) {
        uint8_t* vp = u.VoicePtr(0);
        vp[0x08] = 1; // is_new
        vp[0x09] = 1; // in_use
        vp[0x0A] = 0; // Started
        vp[0x0B] = 2; // PcmInt16
        WriteU32(vp + 0x0C, 48000u);
        WriteU32(vp + 0x18, 1u);
        WriteF32(vp + 0x1C, 1.0f);
        WriteF32(vp + 0x20, 1.0f);
        WriteU16(vp + 0x40, 0u);
        WriteS32(vp + 0x58, 0);
        WriteS32(vp + 0x5C, -1);
        WriteU32(vp + 0x140, 0u);
        vp[0x15E] = 0u;
        uint8_t* wp = vp + 0x60;
        WriteU64(wp + 0x00, u.pcm_addr);
        WriteU64(wp + 0x08, 1920ull);
        WriteS32(wp + 0x10, 0);
        WriteS32(wp + 0x14, 960);
        wp[0x1A] = 0;
    };
    init_voice(sync_u);
    init_voice(auto_u);

    AudrenMixer sync_mixer;
    AudrenMixer auto_mixer;
    sync_mixer.SetStarted(true);
    auto_mixer.SetStarted(true);

    std::vector<int16_t> sync_pcm(4u * AudrenMixer::kFrameSamples * 2u, 0);
    std::vector<int16_t> auto_pcm(4u * AudrenMixer::kFrameSamples * 2u, 0);
    for (uint32_t t = 0; t < 4u; ++t) {
        if (t == 1u) {
            sync_u.VoicePtr(0)[0x08] = 0;
            sync_u.VoicePtr(0)[0x60 + 0x1A] = 1;
        }
        Check(sync_mixer.ProcessUpdate(sync_u.mem.data(), sync_u.a_addr, sync_u.InSize(),
                                       sync_u.b_addr, sync_u.OutSize(),
                                       sync_pcm.data() + t * AudrenMixer::kFrameSamples * 2u),
              "sync ProcessUpdate succeeds");
    }

    AudrenMixer::UpdateContext ctx{};
    Check(auto_mixer.ApplyUpdateInput(auto_u.mem.data(), auto_u.a_addr, auto_u.InSize(), ctx),
          "ApplyUpdateInput succeeds");
    uint32_t sink_pre[AudrenMixer::kMaxSinks]{};
    for (uint32_t t = 0; t < 4u; ++t) {
        Check(auto_mixer.RenderFrame(auto_u.mem.data(),
                                     auto_pcm.data() + t * AudrenMixer::kFrameSamples * 2u,
                                     nullptr, sink_pre, AudrenMixer::kMaxSinks),
              "autonomous RenderFrame succeeds");
    }
    Check(auto_mixer.WriteUpdateOutput(auto_u.mem.data(), auto_u.a_addr, auto_u.InSize(),
                                       auto_u.b_addr, auto_u.OutSize(), ctx,
                                       sink_pre, AudrenMixer::kMaxSinks),
          "WriteUpdateOutput after autonomous ticks succeeds");

    Check(sync_pcm == auto_pcm, "autonomous 200 Hz RenderFrame output is bit-exact with sync ProcessUpdate");
    Check(auto_u.OutVoicePlayed(0) == 960ull && auto_u.OutVoiceConsumed(0) == 1u,
          "autonomous RenderFrame advances VoiceOutStatus played_sample_count and wave_buffers_consumed");
    Check(auto_u.OutSinkOffset(0) == sync_u.OutSinkOffset(0),
          "autonomous RenderFrame preserves CircularBufferSink reported offset");

    // 2. Over-rate update (WriteUpdateOutput without RenderFrame) must not advance frames_elapsed
    //    or drop voice progress.
    auto_u.VoicePtr(0)[0x08] = 0;
    auto_u.VoicePtr(0)[0x60 + 0x1A] = 1;
    Check(auto_mixer.ApplyUpdateInput(auto_u.mem.data(), auto_u.a_addr, auto_u.InSize(), ctx),
          "over-rate ApplyUpdateInput succeeds");
    Check(auto_mixer.WriteUpdateOutput(auto_u.mem.data(), auto_u.a_addr, auto_u.InSize(),
                                       auto_u.b_addr, auto_u.OutSize(), ctx),
          "over-rate WriteUpdateOutput without RenderFrame succeeds");
    const uint32_t out_total = ReadU32(auto_u.mem.data() + auto_u.b_addr + 0x3Cu);
    const uint64_t elapsed = ReadU64(auto_u.mem.data() + auto_u.b_addr + out_total - 0x10u);
    Check(elapsed == 4ull, "over-rate RequestUpdate skips extra RenderFrame and keeps frames_elapsed == 4");
}

} // namespace

int main() {
    TestMemorySinkExactHardwareWaveform();
    TestSrcQualitiesPitchAndGuards();
    TestVoiceV2And49VoiceCollision();
    TestAdpcmLoopAndSplitterSubmix();
    TestHwOpusPoolValidation();
    TestPs5AudioOutRingAndClamping();
    TestAdversarialAudioEdgeCases();
    TestAutonomousDspAndPacing();

    if (g_failures != 0) {
        std::fprintf(stderr, "audren_oracle_test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("audren_oracle_test: PASS\n");
    return EXIT_SUCCESS;
}
