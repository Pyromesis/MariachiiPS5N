// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/audio_state.h"

#include <cmath>
#include <cstring>

namespace mariachii::state {
namespace {

bool SetErr(std::string* err, const char* msg) {
    if (err) *err = msg;
    return false;
}

bool ValidSampleRate(uint32_t hz) { return hz >= 8000u && hz <= 192000u; }

bool TransferWaveBuf(Archive& ar, AudrenWaveBufRecord& wb) {
    return ar(wb.address, wb.size, wb.start_offset, wb.end_offset, wb.loop_start, wb.loop_end,
              wb.loop_count, wb.loop, wb.stream_ended, wb.context_address, wb.context_size);
}

bool TransferBiquadParam(Archive& ar, AudrenBiquadParamRecord& bp) {
    return ar(bp.enabled, bp.b, bp.a, bp.is_float, bp.was_enabled);
}

bool TransferBiquadState(Archive& ar, AudrenBiquadStateRecord& bs) {
    return ar(bs.x1, bs.x2, bs.y1, bs.y2, bs.s0, bs.s1);
}

bool TransferVoice(Archive& ar, AudrenVoiceRecord& v) {
    if (!ar(v.in_use, v.voice_v2, v.skip_src, v.src_quality, v.play_state, v.sample_format,
            v.sample_rate, v.channel_count, v.pitch, v.volume,
            v.src_data_address, v.src_data_size, v.mix_id, v.splitter_id, v.channel_resource_ids,
            v.reset_played_on_loop, v.wbuf_valid, v.wave_buffer_index, v.offset, v.fraction,
            v.loop_count, v.played_sample_count, v.wave_buffers_consumed, v.adpcm_ctx.header,
            v.adpcm_ctx.yn0, v.adpcm_ctx.yn1, v.adpcm_coefs, v.adpcm_coefs_loaded, v.sample_history))
        return false;
    for (auto& bp : v.biquads)
        if (!TransferBiquadParam(ar, bp)) return false;
    for (auto& wb : v.wbufs)
        if (!TransferWaveBuf(ar, wb)) return false;
    for (auto& ch : v.bq_state)
        for (auto& bs : ch)
            if (!TransferBiquadState(ar, bs)) return false;
    return ar.Good();
}

bool TransferAudOutBuf(Archive& ar, AudOutBufRecord& b) {
    return ar(b.client_ptr, b.samples_va, b.data_sz, b.frames_total, b.frames_consumed, b.channels);
}

} // namespace

AudioRestoreActions ComputeAudioRestoreActions(const AudioHidSnapshot& snap) {
    AudioRestoreActions out{};
    out.clear_audout_aux = true;
    out.clear_audsmx_mix_ring = snap.audsmx.clear_mix_ring || !snap.audsmx.streams.empty();
    out.resignal_audren_event = snap.audren.started && snap.audren.event_handle != 0u;
    out.audren_event_handle = snap.audren.event_handle;
    out.resignal_audout_event = (snap.audout.state == 0u) && snap.audout.event_handle != 0u;
    out.audout_event_handle = snap.audout.event_handle;
    out.zero_rumble = snap.hid.zero_rumble_on_restore;
    out.arm_shortcut_release_gate = snap.hid.arm_release_gate_on_restore;
    return out;
}

bool ValidateHwOpusSnapshot(const HwOpusSnapshot& op, std::string* err) {
    if (op.entries.size() > kMaxHwOpusDecoders) return SetErr(err, "HwOpus decoder count exceeds limit");
    size_t bytes_left = kMaxHwOpusHistoryBytes;
    uint32_t packets_left = kMaxHwOpusHistoryPackets;
    uint64_t successes = 0;
    for (size_t i = 0; i < op.entries.size(); ++i) {
        const auto& e = op.entries[i];
        for (size_t j = 0; j < i; ++j)
            if (e.session_key == op.entries[j].session_key)
                return SetErr(err, "Duplicate HwOpus session");
        if ((e.sample_rate != 8000u && e.sample_rate != 12000u && e.sample_rate != 16000u &&
             e.sample_rate != 24000u && e.sample_rate != 48000u) ||
            e.channel_count < 1u || e.channel_count > (e.is_multistream ? 8u : 2u))
            return SetErr(err, "Invalid HwOpus decoder format");
        if (e.streams < 1u || e.streams > 8u || (!e.is_multistream && e.streams != 1u))
            return SetErr(err, "Invalid HwOpus stream count");
        if (e.coupled_streams > e.streams || (!e.is_multistream && e.coupled_streams != e.channel_count - 1u))
            return SetErr(err, "Invalid HwOpus stream/coupled count");
        if (e.is_multistream) {
            for (uint32_t ch = 0; ch < e.channel_count; ++ch)
                if (e.mapping[ch] >= e.streams + e.coupled_streams && e.mapping[ch] != 255u)
                    return SetErr(err, "Invalid HwOpus channel mapping");
        }
        if (e.history.size() > bytes_left || e.history_packets > packets_left)
            return SetErr(err, "HwOpus history exceeds limit");
        bytes_left -= e.history.size();
        packets_left -= e.history_packets;
        size_t pos = 0;
        for (uint32_t n = 0; n < e.history_packets; ++n) {
            HwOpusPacketRecord packet;
            if (e.history.size() - pos < sizeof(packet))
                return SetErr(err, "Truncated HwOpus packet header");
            std::memcpy(&packet, e.history.data() + pos, sizeof(packet));
            pos += sizeof(packet);
            if (!packet.bytes || packet.bytes > e.history.size() - pos ||
                !packet.frame_limit || packet.frame_limit > e.sample_rate * 120u / 1000u ||
                packet.samples > packet.frame_limit || (!packet.samples && packet.pcm_crc))
                return SetErr(err, "Invalid HwOpus packet history");
            pos += packet.bytes;
            successes += packet.samples != 0;
        }
        if (pos != e.history.size() || (e.began_with_reset && !e.history_packets))
            return SetErr(err, "Invalid HwOpus packet count");
    }
    if (successes > op.total_packets) return SetErr(err, "Invalid HwOpus total");
    return true;
}

bool ValidateAudioHidSnapshot(const AudioHidSnapshot& snap, std::string* err) {
    const auto& r = snap.audren;
    if (r.tick_credits > 4u) return SetErr(err, "Invalid AudRen tick credits");
    if (!ValidSampleRate(r.sample_rate)) return SetErr(err, "Invalid AudRen sample rate");
    if (r.sample_count < 32u || r.sample_count > 2048u)
        return SetErr(err, "Invalid AudRen sample count");
    if (r.mix_buffer_count < 1u || r.mix_buffer_count > 256u)
        return SetErr(err, "Invalid AudRen mix buffer count");
    if (r.time_limit < 1u || r.time_limit > 100u)
        return SetErr(err, "Invalid AudRen time limit");

    const auto& m = snap.mixer;
    if (m.voices.size() > kAudrenMaxVoices || m.ch_res.size() > kAudrenMaxVoices ||
        m.splitters.size() > kAudrenMaxSplitters || m.splitter_dests.size() > kAudrenMaxSplitterDests ||
        m.mixes.size() > kAudrenMaxMixes || m.effects.size() > kAudrenMaxEffects ||
        m.sinks.size() > kAudrenMaxSinks)
        return SetErr(err, "AudrenMixer table exceeds capacity");

    for (const auto& v : m.voices) {
        if (v.play_state > 2u || v.sample_format > 6u || v.src_quality > 2u)
            return SetErr(err, "Invalid Audren voice play state or format");
        if (!ValidSampleRate(v.sample_rate))
            return SetErr(err, "Invalid Audren voice sample rate");
        if (v.channel_count < 1u || v.channel_count > 6u)
            return SetErr(err, "Invalid Audren voice channel count");
        if (!std::isfinite(v.pitch) || v.pitch <= 0.0f || !std::isfinite(v.volume) || v.volume < 0.0f ||
            !std::isfinite(v.fraction) || v.fraction < 0.0 || v.fraction >= 1.0)
            return SetErr(err, "Non-finite or invalid Audren voice DSP parameter");
        if (v.wave_buffer_index >= 4u)
            return SetErr(err, "Invalid Audren voice wave buffer index");
        if (v.splitter_id < -1 || v.splitter_id >= int32_t(kAudrenMaxSplitters))
            return SetErr(err, "Invalid Audren voice splitter ID");
        if (v.mix_id != 0x7FFFFFFF && (v.mix_id < 0 || v.mix_id >= int32_t(kAudrenMaxMixes)))
            return SetErr(err, "Invalid Audren voice mix ID");
        for (const auto& bp : v.biquads) {
            for (float b : bp.b)
                if (!std::isfinite(b)) return SetErr(err, "Non-finite Audren biquad b coefficient");
            for (float a : bp.a)
                if (!std::isfinite(a)) return SetErr(err, "Non-finite Audren biquad a coefficient");
        }
        for (const auto& channel : v.sample_history)
            for (float s : channel)
                if (!std::isfinite(s)) return SetErr(err, "Non-finite Audren sample history");
        for (const auto& ch : v.bq_state) {
            for (const auto& bs : ch) {
                // At most four signed 16-bit coefficient × 32-bit sample products.
                constexpr int64_t bound = 1ll << 48;
                if (bs.s0 < -bound || bs.s0 > bound || bs.s1 < -bound || bs.s1 > bound)
                    return SetErr(err, "Invalid fixed-point Audren biquad state");
                if (!std::isfinite(bs.x1) || !std::isfinite(bs.x2) ||
                    !std::isfinite(bs.y1) || !std::isfinite(bs.y2))
                    return SetErr(err, "Non-finite Audren biquad state");
            }
        }
    }

    for (const auto& cr : m.ch_res) {
        for (float mv : cr.mix_volumes)
            if (!std::isfinite(mv)) return SetErr(err, "Non-finite Audren channel resource mix volume");
    }

    for (const auto& sp : m.splitters) {
        if (sp.dest_ids.size() > kAudrenMaxSplitterDests)
            return SetErr(err, "Audren splitter dest list exceeds limit");
        for (uint32_t did : sp.dest_ids) {
            if (did >= kAudrenMaxSplitterDests)
                return SetErr(err, "Audren splitter dest ID out of range");
        }
    }

    for (const auto& sd : m.splitter_dests) {
        if (sd.mix_id != 0x7FFFFFFFu && sd.mix_id >= kAudrenMaxMixes)
            return SetErr(err, "Invalid Audren splitter dest mix ID");
        for (float mv : sd.mix_volumes)
            if (!std::isfinite(mv)) return SetErr(err, "Non-finite Audren splitter dest volume");
    }

    for (const auto& mx : m.mixes) {
        if (!std::isfinite(mx.volume) || mx.volume < 0.0f)
            return SetErr(err, "Invalid Audren mix volume");
        if (mx.buffer_count < 1u || mx.buffer_count > kAudrenMaxMixBuffers)
            return SetErr(err, "Invalid Audren mix buffer count");
        if (mx.mix_id != 0x7FFFFFFF && (mx.mix_id < 0 || mx.mix_id >= int32_t(kAudrenMaxMixes)))
            return SetErr(err, "Invalid Audren mix ID");
        if (mx.dest_mix_id != 0x7FFFFFFF &&
            (mx.dest_mix_id < 0 || mx.dest_mix_id >= int32_t(kAudrenMaxMixes)))
            return SetErr(err, "Invalid Audren mix destination ID");
        if (mx.dest_splitter_id < -1 || mx.dest_splitter_id >= int32_t(kAudrenMaxSplitters))
            return SetErr(err, "Invalid Audren mix destination splitter ID");
        for (const auto& row : mx.mix_volumes) {
            for (float mv : row)
                if (!std::isfinite(mv)) return SetErr(err, "Non-finite Audren mix matrix volume");
        }
    }

    for (const auto& sk : m.sinks) {
        if (sk.input_count > 6u) return SetErr(err, "Invalid Audren sink input count");
        for (int8_t in_ch : sk.inputs) {
            if (in_ch < -1 || in_ch >= int8_t(kAudrenMaxMixBuffers))
                return SetErr(err, "Invalid Audren sink input channel");
        }
    }

    const auto& ao = snap.audout;
    if (ao.state > 1u) return SetErr(err, "Invalid AudOut state");
    if (ao.channels != 2u && ao.channels != 6u) return SetErr(err, "Invalid AudOut channel count");
    if (ao.appended.size() > kMaxAudOutBuffers || ao.registered.size() > kMaxAudOutBuffers ||
        ao.released.size() > kMaxAudOutBuffers)
        return SetErr(err, "AudOut buffer queue exceeds limit");
    for (const auto& b : ao.appended) {
        if ((b.channels != 2u && b.channels != 6u) || b.frames_consumed > b.frames_total)
            return SetErr(err, "Invalid AudOut appended buffer");
    }
    for (const auto& b : ao.registered) {
        if ((b.channels != 2u && b.channels != 6u) || b.frames_consumed > b.frames_total)
            return SetErr(err, "Invalid AudOut registered buffer");
    }

    const auto& smx = snap.audsmx;
    auto stereo = [](const auto& samples, size_t frames) {
        return samples.size() <= 2 * frames && samples.size() % 2 == 0;
    };
    if (!stereo(snap.main_pcm, kMaxDeviceFrames) || !stereo(snap.aux_pcm, kMaxDeviceFrames) ||
        !stereo(smx.queued_pcm, kMaxServiceMixFrames))
        return SetErr(err, "Invalid queued stereo audio");
    if (smx.streams.size() > kMaxAudSmxStreams || smx.dom_to_id.size() > kMaxAudSmxHandles ||
        smx.handle_to_id.size() > kMaxAudSmxHandles)
        return SetErr(err, "AudSmx table exceeds limit");
    for (const auto& st : smx.streams) {
        if (st.channels < 1u || st.channels > 6u || !ValidSampleRate(st.sample_rate))
            return SetErr(err, "Invalid AudSmx stream audio format");
        if (st.slots < 2u || st.consumer >= st.slots)
            return SetErr(err, "Invalid AudSmx slot/consumer index");
        if (!std::isfinite(st.gain) || st.gain < 0.0f)
            return SetErr(err, "Invalid AudSmx stream gain");
    }

    if (!ValidateHwOpusSnapshot(snap.hwopus, err)) return false;

    const auto& h = snap.hid;
    if ((h.hid_shmem_va & 0xFFFull) != 0ull || h.hid_shmem_va >= (1ull << 48))
        return SetErr(err, "Invalid HID shared memory VA");
    for (int64_t sn : h.slot_sample_num) {
        if (sn < 0) return SetErr(err, "Invalid HID negative sample number");
    }
    for (uint32_t mode : h.drift_mode)
        if (mode > 2u) return SetErr(err, "Invalid gyroscope drift mode");
    for (const auto& slot : h.sixaxis_newly_assigned)
        for (uint8_t flag : slot)
            if (flag > 1u) return SetErr(err, "Invalid six-axis assignment flag");

    return true;
}

bool AudioHidState::Transfer(Archive& ar, AudioHidSnapshot& snap, std::string* err) {
    const uint32_t version = ar.AudioHidVersion();
    if (!ar.BeginSection(kTagAudioHid, version)) return SetErr(err, ar.Error());
    if (!ar.Reading()) {
        std::string v_err;
        if (!ValidateAudioHidSnapshot(snap, &v_err)) {
            ar.Require(false, v_err.c_str());
            return SetErr(err, v_err.c_str());
        }
        ar.SetFlags(ar.Flags() | kSecAudioHid);
    } else {
        snap = {};
    }

    auto& r = snap.audren;
    if (!ar(r.started, r.sample_rate, r.sample_count, r.mix_buffer_count, r.time_limit,
            r.voice_drop_param, r.event_handle, r.tick_acc, r.tick_credits, r.auddev_event_handle,
            r.auddev_notif_event_handle, r.auddmg_state_ev))
        return SetErr(err, ar.Error());

    auto& m = snap.mixer;
    if (!ar(m.started, m.frames_elapsed)) return SetErr(err, ar.Error());

    uint32_t v_cnt = 0;
    if (!ar.Count(m.voices, kAudrenMaxVoices, v_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) m.voices.resize(v_cnt);
    for (auto& v : m.voices)
        if (!TransferVoice(ar, v)) return SetErr(err, ar.Error());

    uint32_t cr_cnt = 0;
    if (!ar.Count(m.ch_res, kAudrenMaxVoices, cr_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) m.ch_res.resize(cr_cnt);
    for (auto& cr : m.ch_res)
        if (!ar(cr.in_use, cr.mix_volumes)) return SetErr(err, ar.Error());

    uint32_t sp_cnt = 0;
    if (!ar.Count(m.splitters, kAudrenMaxSplitters, sp_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) m.splitters.resize(sp_cnt);
    for (auto& sp : m.splitters)
        if (!ar.Vector(sp.dest_ids, kAudrenMaxSplitterDests)) return SetErr(err, ar.Error());

    uint32_t sd_cnt = 0;
    if (!ar.Count(m.splitter_dests, kAudrenMaxSplitterDests, sd_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) m.splitter_dests.resize(sd_cnt);
    for (auto& sd : m.splitter_dests)
        if (!ar(sd.in_use, sd.mix_id, sd.mix_volumes)) return SetErr(err, ar.Error());

    uint32_t mx_cnt = 0;
    if (!ar.Count(m.mixes, kAudrenMaxMixes, mx_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) m.mixes.resize(mx_cnt);
    for (auto& mx : m.mixes)
        if (!ar(mx.in_use, mx.volume, mx.buffer_count, mx.mix_id, mx.dest_mix_id, mx.dest_splitter_id,
                mx.mix_volumes))
            return SetErr(err, ar.Error());

    uint32_t ef_cnt = 0;
    if (!ar.Count(m.effects, kAudrenMaxEffects, ef_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) m.effects.resize(ef_cnt);
    for (auto& ef : m.effects)
        if (!ar(ef.type, ef.is_new, ef.enabled)) return SetErr(err, ar.Error());

    uint32_t sk_cnt = 0;
    if (!ar.Count(m.sinks, kAudrenMaxSinks, sk_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) m.sinks.resize(sk_cnt);
    for (auto& sk : m.sinks)
        if (!ar(sk.type, sk.in_use, sk.address, sk.size, sk.input_count, sk.sample_count, sk.inputs,
                sk.current_pos, sk.last_pos, sk.last_pos2))
            return SetErr(err, ar.Error());

    auto& ao = snap.audout;
    if (!ar(ao.state, ao.channels, ao.event_handle, ao.played_samples)) return SetErr(err, ar.Error());
    uint32_t app_cnt = 0, reg_cnt = 0;
    if (!ar.Count(ao.appended, kMaxAudOutBuffers, app_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) ao.appended.resize(app_cnt);
    for (auto& b : ao.appended)
        if (!TransferAudOutBuf(ar, b)) return SetErr(err, ar.Error());
    if (!ar.Count(ao.registered, kMaxAudOutBuffers, reg_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) ao.registered.resize(reg_cnt);
    for (auto& b : ao.registered)
        if (!TransferAudOutBuf(ar, b)) return SetErr(err, ar.Error());
    if (!ar.Vector(ao.released, kMaxAudOutBuffers)) return SetErr(err, ar.Error());

    auto& smx = snap.audsmx;
    if (!ar(smx.next_id, smx.clear_mix_ring) ||
        !ar.Vector(smx.queued_pcm, 2 * kMaxServiceMixFrames) ||
        !ar.Vector(snap.main_pcm, 2 * kMaxDeviceFrames) ||
        !ar.Vector(snap.aux_pcm, 2 * kMaxDeviceFrames))
        return SetErr(err, ar.Error());
    uint32_t st_cnt = 0;
    if (!ar.Count(smx.streams, kMaxAudSmxStreams, st_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) smx.streams.resize(st_cnt);
    for (auto& st : smx.streams) {
        if (!ar(st.id, st.buffer, st.size, st.creation_flags, st.input_stream, st.sample_type,
                st.channels, st.sample_rate, st.frame_bytes, st.slots, st.consumer, st.data_mode,
                st.threshold, st.gain, st.open, st.engaged, st.faulted, st.state_event, st.data_event,
                st.copied_frames, st.ticks))
            return SetErr(err, ar.Error());
    }
    uint32_t dom_cnt = 0, hnd_cnt = 0;
    if (!ar.Count(smx.dom_to_id, kMaxAudSmxHandles, dom_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) smx.dom_to_id.resize(dom_cnt);
    for (auto& kv : smx.dom_to_id)
        if (!ar(kv.first, kv.second)) return SetErr(err, ar.Error());
    if (!ar.Count(smx.handle_to_id, kMaxAudSmxHandles, hnd_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) smx.handle_to_id.resize(hnd_cnt);
    for (auto& kv : smx.handle_to_id)
        if (!ar(kv.first, kv.second)) return SetErr(err, ar.Error());

    auto& op = snap.hwopus;
    if (!ar(op.total_packets)) return SetErr(err, ar.Error());
    uint32_t op_cnt = 0;
    if (!ar.Count(op.entries, kMaxHwOpusDecoders, op_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) op.entries.resize(op_cnt);
    size_t history_left = kMaxHwOpusHistoryBytes;
    for (auto& e : op.entries) {
        if (!ar(e.session_key, e.is_multistream, e.sample_rate, e.channel_count, e.streams,
                e.coupled_streams, e.mapping, e.began_with_reset, e.history_packets) ||
            !ar.Vector(e.history, history_left))
            return SetErr(err, ar.Error());
        history_left -= e.history.size();
    }

    auto& h = snap.hid;
    if (!ar(h.hid_shmem_va, h.supported_styles, h.supported_npad_ids, h.joy_hold_type,
            h.handheld_mode, h.mouse_active, h.keyboard_active, h.slot_sample_num,
            h.slot_active_style, h.connected_player_mask, h.slot_style_update_ev,
            h.nfp_activate_ev, h.nfp_deactivate_ev, h.nfp_avail_ev, h.bt_ble_event,
            h.btm_ble_event, h.zero_rumble_on_restore, h.arm_release_gate_on_restore))
        return SetErr(err, ar.Error());
    if (version >= 3u && !ar(h.drift_mode, h.sixaxis_newly_assigned))
        return SetErr(err, ar.Error());

    if (!ar.EndSection(kTagAudioHid)) return SetErr(err, ar.Error());
    std::string v_err;
    if (!ValidateAudioHidSnapshot(snap, &v_err)) {
        ar.Require(false, v_err.c_str());
        return SetErr(err, v_err.c_str());
    }
    return true;
}

} // namespace mariachii::state
