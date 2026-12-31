// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

// Audio IPC service family (AudRen, AudDmg, AudSmx, AudOut, HwOpus/Hwacod).
// Member handlers are declared on IpcHle in kernel/ipc_hle.h and defined in
// kernel/ipc_audio.cpp to preserve exact lock ordering (audren_mtx_,
// audsmx_mtx_, hwopus_mtx_) and MARIACHII_PUBLIC_BUILD visibility.

#include <cstdint>

namespace mariachii::kernel {

// Wire layout of Horizon's AudioRendererParameterInternal (0x34 bytes).
struct AudioRendererParameterInternal {
    uint32_t sample_rate = 0;
    uint32_t sample_count = 0;
    uint32_t mixes = 0;
    uint32_t sub_mixes = 0;
    uint32_t voices = 0;
    uint32_t sinks = 0;
    uint32_t effects = 0;
    uint32_t perf_frames = 0;
    uint8_t voice_drop_enabled = 0;
    uint8_t unk_21 = 0;
    uint8_t rendering_device = 0;
    uint8_t execution_mode = 0;
    uint32_t splitter_infos = 0;
    int32_t splitter_destinations = 0;
    uint32_t external_context_size = 0;
    uint32_t revision = 0;
};
static_assert(sizeof(AudioRendererParameterInternal) == 0x34,
              "AudioRendererParameterInternal must match Horizon's 0x34-byte layout");

// Faithful port of Horizon's System::GetWorkBufferSize(AudioRendererParameterInternal).
// Uses LP64 struct sizes matching the reference audio_core implementation, saturating
// arithmetic against malformed inputs, and returns a 0x1000-aligned size in
// [0x1000, 0x10000000].

inline uint64_t ComputeAudioRendererWorkBufferSize(
    const AudioRendererParameterInternal& params) {
    constexpr uint64_t kMinWorkBuf = 0x1000ull;
    constexpr uint64_t kMaxWorkBuf = 0x10000000ull; // 256 MiB sanity cap
    constexpr uint64_t kMaxEffects = 256ull;
    constexpr uint64_t kMaxChannels = 6ull;
    constexpr uint64_t kMaxMixBuffers = 24ull;
    constexpr uint64_t kMaxWaveBuffers = 4ull;
    constexpr uint64_t kMaxBiquadFilters = 2ull;
    constexpr uint64_t kTargetSampleCount = 240ull;
    constexpr uint64_t kMaxDetailEntries = 100ull;

    // Reference LP64 sizeof values from audio_core/renderer/*:
    constexpr uint64_t kMixInfoSize = 2368ull;
    constexpr uint64_t kVoiceInfoSize = 560ull;
    constexpr uint64_t kVoiceChannelResourceSize = 200ull;
    constexpr uint64_t kVoiceStateSize = 296ull;
    constexpr uint64_t kBitArraySize = 48ull; // std::vector<bool> (libstdc++) + u32
    constexpr uint64_t kSplitterInfoSize = 32ull;
    constexpr uint64_t kSplitterDestSize = 264ull;
    constexpr uint64_t kMemoryPoolInfoSize = 32ull;
    constexpr uint64_t kEffectResultStateSize = 0x80ull;
    constexpr uint64_t kUpsamplerInfoSize = 616ull;
    constexpr uint64_t kEffectInfoBaseSize = 1592ull;
    constexpr uint64_t kSinkInfoBaseSize = 0x160ull;
    constexpr uint64_t kPerfHdr1Size = 0x18ull;
    constexpr uint64_t kPerfEnt1Size = 0x10ull;
    constexpr uint64_t kPerfDet1Size = 0x10ull;
    constexpr uint64_t kPerfHdr2Size = 0x30ull;
    constexpr uint64_t kPerfEnt2Size = 0x18ull;
    constexpr uint64_t kPerfDet2Size = 0x18ull;
    constexpr uint64_t kAdpcmCmdSize = 296ull;
    constexpr uint64_t kBiquadFilterCmdSize = 80ull;
    constexpr uint64_t kVolumeRampCmdSize = 40ull;
    constexpr uint64_t kMixRampGroupedCmdSize = 328ull;
    constexpr uint64_t kDepopPrepareCmdSize = 96ull;
    constexpr uint64_t kDepopForMixBuffersCmdSize = 48ull;
    constexpr uint64_t kMixCmdSize = 40ull;
    constexpr uint64_t kVolumeCmdSize = 40ull;
    constexpr uint64_t kMixRampCmdSize = 48ull;
    constexpr uint64_t kDeviceSinkCmdSize = 320ull;
    constexpr uint64_t kPerformanceCmdSize = 48ull;

    auto align_up = [](uint64_t v, uint64_t a) -> uint64_t {
        if (v > kMaxWorkBuf) return kMaxWorkBuf;
        const uint64_t mask = a - 1ull;
        return (v + mask) & ~mask;
    };
    auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
        if (a >= kMaxWorkBuf || b >= kMaxWorkBuf) return kMaxWorkBuf;
        const uint64_t s = a + b;
        return (s < a || s > kMaxWorkBuf) ? kMaxWorkBuf : s;
    };
    auto sat_mul = [](uint64_t a, uint64_t b) -> uint64_t {
        if (a == 0ull || b == 0ull) return 0ull;
        if (a > kMaxWorkBuf / b) return kMaxWorkBuf;
        return a * b;
    };

    // Decode revision ("REV0".."REV?", native "REv0".."REv@", or raw numeric < 0x100).
    uint32_t rev = ~0u;
    if (params.revision < 0x100u) {
        rev = params.revision;
    } else {
        const uint32_t tag = params.revision & 0x00FFFFFFu;
        constexpr uint32_t kRevMagic =
            static_cast<uint32_t>('R') | (static_cast<uint32_t>('E') << 8) |
            (static_cast<uint32_t>('V') << 16);
        constexpr uint32_t kNativeRevMagic =
            static_cast<uint32_t>('R') | (static_cast<uint32_t>('E') << 8) |
            (static_cast<uint32_t>('v') << 16);
        const uint32_t encoded = params.revision >> 24;
        if ((tag == kRevMagic || tag == kNativeRevMagic) && encoded >= '0') {
            rev = encoded - '0';
        }
    }
    const bool rev_valid = (rev != ~0u);
    const bool splitter_supported = rev_valid && (rev >= 2u);
    const bool splitter_bug_fixed = rev_valid && (rev >= 5u);
    const bool variadic_cmd_buf = rev_valid && (rev >= 5u);
    const bool perf_v2 = rev_valid && (rev >= 5u);
    const bool effect_v2 = rev_valid && (rev >= 9u);

    const uint64_t sample_count = params.sample_count;
    const uint64_t mixes = params.mixes;
    const uint64_t sub_mixes = params.sub_mixes;
    const uint64_t voices = params.voices;
    const uint64_t sinks = params.sinks;
    const uint64_t effects = params.effects;
    const uint64_t perf_frames = params.perf_frames;
    const uint64_t splitter_infos = params.splitter_infos;
    const uint64_t splitter_dests =
        (params.splitter_destinations > 0) ? static_cast<uint64_t>(params.splitter_destinations) : 0ull;

    const uint64_t node_count = sat_add(sub_mixes, 1ull);
    const uint64_t sink_plus_sub = sat_add(sinks, sub_mixes);

    uint64_t size = 0ull;
    size = sat_add(size, align_up(sat_mul(mixes, sizeof(int32_t)), 0x40ull));
    size = sat_add(size, sat_mul(sub_mixes, kMaxEffects * sizeof(int32_t)));
    size = sat_add(size, sat_mul(node_count, kMixInfoSize));
    size = sat_add(size, sat_mul(voices, kVoiceInfoSize + kVoiceChannelResourceSize + kVoiceStateSize));
    size = sat_add(size, align_up(sat_mul(node_count, sizeof(void*)), 0x10ull));
    size = sat_add(size, align_up(sat_mul(voices, sizeof(void*)), 0x10ull));
    {
        const uint64_t per_ch_samples = sat_add(
            sat_mul(sat_mul(sink_plus_sub, kTargetSampleCount), sizeof(int32_t)),
            sat_mul(sample_count, sizeof(int32_t)));
        size = sat_add(size, align_up(sat_mul(per_ch_samples, sat_add(mixes, kMaxChannels)), 0x40ull));
    }

    if (splitter_supported) {
        const uint64_t nc_sq = sat_mul(node_count, node_count);
        uint64_t node_size = sat_mul(align_up(node_count, 0x40ull) / sizeof(uint64_t), 2ull);
        node_size = sat_add(node_size, sat_mul(node_count, kBitArraySize));
        node_size = sat_add(node_size, sat_mul(nc_sq, sizeof(uint32_t)));
        const uint64_t edge_size = align_up(nc_sq, 0x40ull) / sizeof(uint64_t);
        size = sat_add(size, align_up(sat_add(node_size, edge_size), 0x10ull));

        size = sat_add(size, sat_mul(splitter_dests, kSplitterDestSize));
        size = sat_add(size, sat_mul(splitter_infos, kSplitterInfoSize));
        if (splitter_bug_fixed) {
            size = sat_add(size, align_up(sat_mul(splitter_dests, sizeof(uint32_t)), 0x10ull));
        }
    }

    size = sat_add(size, sat_mul(sat_add(effects, sat_mul(voices, kMaxWaveBuffers)), kMemoryPoolInfoSize));
    if (effect_v2) {
        size = sat_add(size, sat_mul(effects, kEffectResultStateSize));
    }
    size = sat_add(size, 0x50ull);
    size = align_up(size, 0x40ull);

    size = sat_add(size, sat_mul(sink_plus_sub, kUpsamplerInfoSize));
    size = sat_add(size, sat_mul(effects, kEffectInfoBaseSize));
    size = sat_add(size, align_up(sat_mul(voices, kVoiceStateSize), 0x40ull));
    size = sat_add(size, sat_mul(sinks, kSinkInfoBaseSize));
    if (effect_v2) {
        size = sat_add(size, sat_mul(effects, kEffectResultStateSize));
    }

    if (perf_frames > 0ull) {
        const uint64_t entry_count = sat_add(sat_add(sat_add(voices, effects), sink_plus_sub), 1ull);
        const uint64_t perf_per_frame =
            perf_v2 ? sat_add(kPerfHdr2Size + kMaxDetailEntries * kPerfDet2Size,
                              sat_mul(entry_count, kPerfEnt2Size))
                    : sat_add(kPerfHdr1Size + kMaxDetailEntries * kPerfDet1Size,
                              sat_mul(entry_count, kPerfEnt1Size));
        size = sat_add(size, align_up(sat_add(sat_mul(perf_per_frame, sat_add(perf_frames, 1ull)), 0xC0ull),
                                      0x100ull));
    }

    constexpr uint64_t kCmdPad = (0x40ull - 1ull) * 2ull;
    if (variadic_cmd_buf) {
        uint64_t cmd_size = sat_mul(effects, kEffectInfoBaseSize);
        const uint64_t voice_cmd_size =
            kAdpcmCmdSize + kBiquadFilterCmdSize * kMaxBiquadFilters +
            kVolumeRampCmdSize + kMixRampGroupedCmdSize;
        cmd_size = sat_add(cmd_size, sat_mul(voices, sat_add(sat_mul(splitter_infos, kDepopPrepareCmdSize),
                                                             voice_cmd_size)));
        cmd_size = sat_add(cmd_size, sat_mul(sub_mixes, kDepopForMixBuffersCmdSize +
                                                            (kMixCmdSize * kMaxMixBuffers) * kMaxMixBuffers));
        cmd_size = sat_add(cmd_size, kDepopForMixBuffersCmdSize + kVolumeCmdSize * kMaxMixBuffers);
        cmd_size = sat_add(cmd_size, sat_mul(splitter_dests, kMixRampCmdSize * kMaxMixBuffers));
        cmd_size = sat_add(cmd_size, sat_mul(sinks, kDeviceSinkCmdSize));
        const uint64_t perf_entries =
            sat_add(sat_add(sat_add(effects, voices), sink_plus_sub), 1ull + kMaxDetailEntries);
        cmd_size = sat_add(cmd_size, sat_mul(perf_entries, kPerformanceCmdSize));
        size = sat_add(size, sat_add(cmd_size, kCmdPad));
    } else {
        size = sat_add(size, 0x18000ull + kCmdPad);
    }

    size = align_up(size, 0x1000ull);
    if (size < kMinWorkBuf) size = kMinWorkBuf;
    if (size > kMaxWorkBuf) size = kMaxWorkBuf;
    return size;
}


} // namespace mariachii::kernel
