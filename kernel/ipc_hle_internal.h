// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "kernel/ipc_hle.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <pthread.h>

namespace mariachii::kernel {
extern std::atomic<uint32_t> g_ipc_session_gen;
} // namespace mariachii::kernel

namespace mariachii::kernel::ipc_internal {

inline constexpr uint64_t kResultSuccess = 0;
inline constexpr uint64_t kResultInvalidHandle = 0xE401;
inline constexpr uint64_t kResultNotFound = 0xE801;
inline constexpr uint64_t kResultSessionClosed = 0xF601;
inline constexpr uint32_t kResultHipcNotSupported = (1u << 9) | 11u;

inline constexpr uint32_t kSfciMagic = 0x49434653u; // "SFCI"
inline constexpr uint32_t kSfcoMagic = 0x4F434653u; // "SFCO"

extern std::atomic<bool> g_ounce_tipc_move_handles;

struct ScopedLock {
    pthread_mutex_t& m;
    explicit ScopedLock(pthread_mutex_t& mtx) : m(mtx) { pthread_mutex_lock(&m); }
    ~ScopedLock() { pthread_mutex_unlock(&m); }
};

void EnsureDirHierarchy(const char* path);
bool JoinSavePath(const char* root, const char* guest, char* out, size_t out_cap);
bool RemoveSaveTree(const char* dir, bool keep_self, int depth = 0);

void WriteCmifResponse(uint32_t* tls, uint64_t result, uint32_t move_handle,
                       const uint32_t* extra_words, uint32_t extra_count,
                       bool is_domain = false, uint32_t domain_obj_id = 0,
                       uint32_t copy_handle = 0, uint32_t copy_handle2 = 0);

void WriteCmifResponseMultiCopy(uint32_t* tls, uint64_t result,
                                const uint32_t* extra_words, uint32_t extra_count,
                                bool is_domain, const uint32_t* copy_handles,
                                uint32_t num_copy);

void WriteTipcResponse(uint32_t* tls, uint32_t msg_type, uint32_t result32, uint32_t move_handle,
                       const uint32_t* extra_words, uint32_t extra_count,
                       uint32_t copy_handle = 0, uint32_t copy_handle2 = 0);

bool GetCmifSendBuffer(const uint32_t* tls, uint32_t idx, uint64_t* out_addr, uint64_t* out_size);
bool GetCmifRecvBuffer(const uint32_t* tls, uint32_t idx, uint64_t* out_addr, uint64_t* out_size);
uint32_t GetCmifCopyHandle(const uint32_t* tls, uint32_t idx);


struct DecoderImageLayout {
    uint32_t code = 0;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    bool is_nv12 = true;
    bool is_bgra = false;
    uint64_t pitch = 0;
    uint64_t chroma_offset = 0;
    uint64_t size = 0;
};

inline DecoderImageLayout CalcDecoderImageLayout(const uint32_t* pref) {
    auto align_up = [](uint64_t v, uint64_t a) -> uint64_t { return (v + a - 1ull) & ~(a - 1ull); };
    DecoderImageLayout l{};
    l.code = pref[1];
    l.width = (pref[2] & 0xFFFFu) + 1u;
    l.height = (pref[2] >> 16) + 1u;
    l.is_nv12 = (l.code == 1u || l.code == 4u);
    l.is_bgra = (l.code == 2u || l.code == 5u);
    const bool is_pitch_linear = (l.code >= 1u && l.code <= 3u) || l.code == 10u || l.code == 11u;
    if (is_pitch_linear) {
        l.pitch = align_up(static_cast<uint64_t>(l.width) * (l.is_nv12 ? 1ull : 4ull), 256ull);
        l.chroma_offset = l.pitch * static_cast<uint64_t>(l.height);
        l.size = l.chroma_offset + (l.is_nv12 ? l.pitch * ((static_cast<uint64_t>(l.height) + 1ull) / 2ull) : 0ull);
    } else {
        l.pitch = align_up(static_cast<uint64_t>(l.width) * (l.is_nv12 ? 1ull : 4ull), 64ull);
        l.chroma_offset = l.pitch * align_up(static_cast<uint64_t>(l.height), 128ull);
        l.size = l.chroma_offset + (l.is_nv12 ? l.pitch * align_up((static_cast<uint64_t>(l.height) + 1ull) / 2ull, 128ull) : 0ull);
    }
    return l;
}


constexpr uint64_t PresentationTick(bool enabled, uint64_t guest, uint64_t previous, uint32_t interval) {
    if (!enabled) return 0;
    const uint64_t earliest = guest + 1;
    const uint64_t next = previous ? previous + interval : earliest;
    return next < earliest || next > earliest + interval ? earliest : next;
}
static_assert(PresentationTick(true, 10, 0, 1) == 11);
static_assert(PresentationTick(true, 10, 10, 2) == 12);
static_assert(PresentationTick(true, 15, 10, 2) == 16);
static_assert(PresentationTick(true, 10, 20, 1) == 11);
static_assert(PresentationTick(false, 10, 11, 1) == 0);

// Advances the guest-pacing VSync anchor without double-jumping across a vblank edge
// when vsync_ticks_ ticks once during the present snapshot wait (which would cause
// the following frame's target_vt and pres_vt to skip a display refresh).
constexpr uint64_t NextPaceVsyncTick(uint64_t target_vt, uint64_t cur_vt, uint32_t swap_interval) {
    const uint64_t sw = swap_interval > 0u ? static_cast<uint64_t>(swap_interval) : 1ull;
    return (cur_vt > target_vt + sw) ? (cur_vt - sw) : target_vt;
}

} // namespace mariachii::kernel::ipc_internal
