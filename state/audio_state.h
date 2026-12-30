// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "state/archive.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mariachii::state {

inline constexpr uint32_t kTagAudioHid = 0x31445541u; // "AUD1" LE
inline constexpr uint32_t kAudioHidSectionVersion = 3u;

inline constexpr uint32_t kAudrenMaxVoices = 256u;
inline constexpr uint32_t kAudrenMaxMixes = 32u;
inline constexpr uint32_t kAudrenMaxMixBuffers = 24u;
inline constexpr uint32_t kAudrenMaxSplitters = 128u;
inline constexpr uint32_t kAudrenMaxSplitterDests = 1024u;
inline constexpr uint32_t kAudrenMaxEffects = 64u;
inline constexpr uint32_t kAudrenMaxSinks = 16u;
inline constexpr uint32_t kAudrenHistoryTaps = 8u;
inline constexpr size_t kMaxAudOutBuffers = 64u;
inline constexpr size_t kMaxAudSmxStreams = 64u;
inline constexpr size_t kMaxAudSmxHandles = 256u;
inline constexpr size_t kMaxDeviceFrames = 16384u;
inline constexpr size_t kMaxServiceMixFrames = 4096u;
inline constexpr size_t kMaxHwOpusDecoders = 64u;
// Aggregate limits bound both retained packet memory and restore work.
inline constexpr size_t kMaxHwOpusHistoryBytes = 16u * 1024u * 1024u;
inline constexpr uint32_t kMaxHwOpusHistoryPackets = 65536u;

struct AudrenWaveBufRecord {
    uint64_t address = 0;
    uint64_t size = 0;
    int32_t start_offset = 0;
    int32_t end_offset = 0;
    uint32_t loop_start = 0;
    uint32_t loop_end = 0;
    int32_t loop_count = 0;
    bool loop = false;
    bool stream_ended = false;
    uint64_t context_address = 0;
    uint64_t context_size = 0;
};

struct AudrenAdpcmContextRecord {
    uint16_t header = 0;
    int16_t yn0 = 0;
    int16_t yn1 = 0;
};

struct AudrenBiquadStateRecord {
    double x1 = 0.0;
    double x2 = 0.0;
    double y1 = 0.0;
    double y2 = 0.0;
    int64_t s0 = 0;
    int64_t s1 = 0;
};

struct AudrenBiquadParamRecord {
    bool enabled = false;
    float b[3]{1.0f, 0.0f, 0.0f};
    float a[2]{0.0f, 0.0f};
    bool is_float = true;
    bool was_enabled = false;
};

struct AudrenVoiceRecord {
    bool in_use = false;
    bool voice_v2 = false;
    bool skip_src = false;
    uint8_t src_quality = 0;
    uint8_t play_state = 1; // 0=Started, 1=Stopped, 2=Paused
    uint8_t sample_format = 0;
    uint32_t sample_rate = 48000u;
    uint32_t channel_count = 1u;
    float pitch = 1.0f;
    float volume = 1.0f;
    uint64_t src_data_address = 0;
    uint64_t src_data_size = 0;
    int32_t mix_id = 0x7FFFFFFF;
    int32_t splitter_id = -1;
    uint32_t channel_resource_ids[6]{};
    AudrenBiquadParamRecord biquads[2]{};
    bool reset_played_on_loop = false;

    AudrenWaveBufRecord wbufs[4]{};
    bool wbuf_valid[4]{};
    uint32_t wave_buffer_index = 0;
    uint32_t offset = 0;
    double fraction = 0.0;
    int32_t loop_count = 0;
    uint64_t played_sample_count = 0;
    uint32_t wave_buffers_consumed = 0;
    AudrenAdpcmContextRecord adpcm_ctx{};
    int16_t adpcm_coefs[16]{};
    bool adpcm_coefs_loaded = false;
    float sample_history[6][kAudrenHistoryTaps]{};
    AudrenBiquadStateRecord bq_state[6][2]{};
};

struct AudrenChannelResRecord {
    bool in_use = false;
    float mix_volumes[kAudrenMaxMixBuffers]{};
};

struct AudrenSplitterDestRecord {
    bool in_use = false;
    uint32_t mix_id = 0x7FFFFFFFu;
    float mix_volumes[kAudrenMaxMixBuffers]{};
};

struct AudrenSplitterRecord {
    std::vector<uint32_t> dest_ids;
};

struct AudrenMixRecord {
    bool in_use = false;
    float volume = 1.0f;
    uint32_t buffer_count = 2u;
    int32_t mix_id = 0x7FFFFFFF;
    int32_t dest_mix_id = 0x7FFFFFFF;
    int32_t dest_splitter_id = -1;
    float mix_volumes[kAudrenMaxMixBuffers][kAudrenMaxMixBuffers]{};
};

struct AudrenEffectRecord {
    uint8_t type = 0;
    bool is_new = false;
    bool enabled = false;
};

struct AudrenSinkRecord {
    uint8_t type = 0;
    bool in_use = false;
    uint64_t address = 0;
    uint32_t size = 0;
    uint32_t input_count = 0;
    uint32_t sample_count = 0;
    int8_t inputs[6]{0, 1, 2, 3, 4, 5};
    uint32_t current_pos = 0;
    uint32_t last_pos = 0;
    uint32_t last_pos2 = 0;
};

struct AudrenMixerSnapshot {
    bool started = false;
    uint64_t frames_elapsed = 0;
    std::vector<AudrenVoiceRecord> voices;
    std::vector<AudrenChannelResRecord> ch_res;
    std::vector<AudrenSplitterRecord> splitters;
    std::vector<AudrenSplitterDestRecord> splitter_dests;
    std::vector<AudrenMixRecord> mixes;
    std::vector<AudrenEffectRecord> effects;
    std::vector<AudrenSinkRecord> sinks;
};

struct AudRenSessionRecord {
    bool started = false;
    uint32_t sample_rate = 48000u;
    uint32_t sample_count = 240u;
    uint32_t mix_buffer_count = 24u;
    uint32_t time_limit = 100u;
    uint32_t voice_drop_param = 0x3f800000u;
    uint32_t event_handle = 0;
    uint32_t tick_acc = 0;
    uint32_t tick_credits = 0;
    uint32_t auddev_event_handle = 0;
    uint32_t auddev_notif_event_handle = 0;
    uint32_t auddmg_state_ev = 0;
};

struct AudOutBufRecord {
    uint64_t client_ptr = 0;
    uint64_t samples_va = 0;
    uint64_t data_sz = 0;
    uint64_t frames_total = 0;
    uint64_t frames_consumed = 0;
    uint32_t channels = 2;
};

struct AudOutSnapshot {
    uint32_t state = 1; // 0=Started, 1=Stopped
    uint32_t channels = 2;
    uint32_t event_handle = 0;
    uint64_t played_samples = 0;
    std::vector<AudOutBufRecord> appended;
    std::vector<AudOutBufRecord> registered;
    std::vector<uint64_t> released;
};

struct AudSmxStreamRecord {
    uint32_t id = 0;
    uint64_t buffer = 0;
    uint64_t size = 0;
    uint32_t creation_flags = 0;
    bool input_stream = false;
    uint32_t sample_type = 2;
    uint32_t channels = 2;
    uint32_t sample_rate = 48000u;
    uint32_t frame_bytes = 4;
    uint32_t slots = 2;
    uint32_t consumer = 0;
    uint32_t data_mode = 0;
    int32_t threshold = 0;
    float gain = 1.0f;
    bool open = false;
    bool engaged = false;
    bool faulted = false;
    uint32_t state_event = 0;
    uint32_t data_event = 0;
    uint64_t copied_frames = 0;
    uint64_t ticks = 0;
};

struct AudSmxSnapshot {
    uint32_t next_id = 1;
    bool clear_mix_ring = true;
    std::vector<int16_t> queued_pcm;
    std::vector<AudSmxStreamRecord> streams;
    std::vector<std::pair<uint32_t, uint32_t>> dom_to_id;
    std::vector<std::pair<uint32_t, uint32_t>> handle_to_id;
};

// Followed by the exact bytes submitted to the decoder since open or reset.
// Zero samples denotes a failed decode attempt. It may have changed decoder
// state and must be reproduced, but does not count as a successful packet.
struct HwOpusPacketRecord {
    uint32_t bytes;
    uint16_t frame_limit;
    uint16_t samples;
    uint32_t pcm_crc;
};
static_assert(sizeof(HwOpusPacketRecord) == 12);

struct HwOpusDecoderRecord {
    uint64_t session_key = 0;
    bool is_multistream = false;
    uint32_t sample_rate = 48000u;
    uint32_t channel_count = 2u;
    uint32_t streams = 1u;
    uint32_t coupled_streams = 0u;
    uint8_t mapping[255]{};
    bool began_with_reset = false;
    uint32_t history_packets = 0;
    std::vector<uint8_t> history;
};

struct HwOpusSnapshot {
    uint64_t total_packets = 0;
    std::vector<HwOpusDecoderRecord> entries;
};

struct HidSnapshot {
    uint64_t hid_shmem_va = 0;
    uint32_t supported_styles = 0x1Fu;
    uint32_t supported_npad_ids = 0x3FFu;
    uint64_t joy_hold_type = 1;
    uint64_t handheld_mode = 0;
    bool mouse_active = false;
    bool keyboard_active = false;
    int64_t slot_sample_num[10]{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint32_t slot_active_style[10]{};
    uint32_t connected_player_mask = 0x1u;
    uint32_t slot_style_update_ev[10]{};
    uint32_t nfp_activate_ev = 0;
    uint32_t nfp_deactivate_ev = 0;
    uint32_t nfp_avail_ev = 0;
    uint32_t bt_ble_event = 0;
    uint32_t btm_ble_event = 0;
    bool zero_rumble_on_restore = true;
    bool arm_release_gate_on_restore = true;
    // Version 2 lacks these fields. Start each player in normal mode with no pending assignment.
    uint32_t drift_mode[8]{1, 1, 1, 1, 1, 1, 1, 1};
    uint8_t sixaxis_newly_assigned[10][6]{};
};

struct AudioHidSnapshot {
    AudRenSessionRecord audren;
    AudrenMixerSnapshot mixer;
    AudOutSnapshot audout;
    AudSmxSnapshot audsmx;
    // Already consumed by guest services, still waiting to be heard.
    std::vector<int16_t> main_pcm, aux_pcm;
    HwOpusSnapshot hwopus;
    HidSnapshot hid;
};

// Deterministic post-restore side effects to prevent crackle, event deadlocks, and menu-input bleed.
struct AudioRestoreActions {
    bool clear_audout_aux = false;
    bool clear_audsmx_mix_ring = false;
    bool resignal_audren_event = false;
    uint32_t audren_event_handle = 0;
    bool resignal_audout_event = false;
    uint32_t audout_event_handle = 0;
    bool zero_rumble = true;
    bool arm_shortcut_release_gate = true;
};

AudioRestoreActions ComputeAudioRestoreActions(const AudioHidSnapshot& snap);
bool ValidateHwOpusSnapshot(const HwOpusSnapshot& snap, std::string* err = nullptr);
bool ValidateAudioHidSnapshot(const AudioHidSnapshot& snap, std::string* err = nullptr);

// Narrow integration hook: IpcHle + AudrenMixer + HwOpusPool + Ps5AudioOut bind here on merge.
class AudioHidBackend {
public:
    virtual ~AudioHidBackend() = default;
    virtual bool Capture(AudioHidSnapshot& out, std::string* err = nullptr) = 0;
    virtual bool Restore(const AudioHidSnapshot& snap, std::string* err = nullptr) = 0;
};

class AudioHidState {
public:
    static bool Transfer(Archive& ar, AudioHidSnapshot& snap, std::string* err = nullptr);
};

} // namespace mariachii::state
