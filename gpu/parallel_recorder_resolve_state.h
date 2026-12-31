// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"

namespace mariachii::gpu {

// The resolver owns the TIC words, destination and direct-mapped cache.
// Only a promotion candidate borrows them, synchronously, for one binding.
struct ParallelRecorder::ResolveSurface {
    struct TicFrameSlot {
        uint64_t pool_va;
        uint32_t tic_idx;
        uint32_t epoch;
        const CachedTexture* tex;
    };

    const std::vector<PassBatch>& passes;
    std::vector<ComputeDispatchPacket>* computes;
    uint64_t cur_rt_frame;
    bool& cb_open;
    TicFrameSlot (&s_tic_cache)[4096];
    uint32_t& s_frame_cache_epoch;

    uint64_t tic_pool_key;
    DrawBoundSlot& out_slot;
    uint32_t tic_key;
    uint32_t tslot;
    const uint32_t (&tic)[8];
    uint32_t tic_fmt;
    uint64_t tex_gva;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t tex_type;
    bool srgb;
    uint32_t swizzle_bits;
};

inline void ParallelRecorder::EnsureTextureUpload(bool& cb_open) {
    if (cb_open) return;
    ctx_->BeginOneShot(upload_pool_, upload_cb_);
    cb_open = true;
}

} // namespace mariachii::gpu
