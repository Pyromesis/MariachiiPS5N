// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cstdint>

namespace mariachii::gpu {

// Pure, zero-allocation large-pass render segment split planner shared by BOTH
// `last_seg_start_ci` prediction and execution in ParallelRecorder::RenderFrameParallel.
// Ensures `apply_seg_resolve(is_final)` fires strictly on the actual final segment even
// when mid-pass self-sampling copies, depth read-only layout transitions, draw-budget
// splits, or inline fallback chunks (`ready_state == 2`) occur anywhere in the pass.
struct LargePassSplitConfig {
    uint32_t max_draws_per_seg = 128u;
    uint32_t self_split_draw = UINT32_MAX;
    bool mid_pass_self_sample = false;
    bool has_depth = false;
    bool depth_ro_pass = false;
};

struct LargePassChunkMeta {
    uint32_t first_draw = 0u;
    uint32_t draw_count = 0u;
    uint8_t depth_ro = 0u;
    bool force_split_before = false; // e.g. replay comparison split after previous chunk
    bool is_inline_fallback = false; // ready_state == 2u
    bool has_secondary_cb = false;   // ready_state != 2u && pass_sec_cbs_[ci] != VK_NULL_HANDLE
};

struct LargePassSplitState {
    uint8_t cur_depth_ro = 0u;
    uint32_t draws_in_seg = 0u;
    bool rendering_open = false;
};

struct LargePassSplitDecision {
    bool need_mid_self_copy = false;
    bool need_depth_ro_split = false;
    bool need_draw_budget_split = false;
    bool close_before_chunk = false;
    uint8_t next_depth_ro = 0u;
};

inline LargePassSplitDecision EvaluateLargePassChunk(const LargePassSplitConfig& cfg,
                                                     const LargePassSplitState& st,
                                                     bool is_first_chunk,
                                                     const LargePassChunkMeta& ch) noexcept {
    LargePassSplitDecision d{};
    const uint8_t eff_ro = cfg.depth_ro_pass ? 1u : ch.depth_ro;
    d.next_depth_ro = st.cur_depth_ro;
    d.need_mid_self_copy =
        cfg.mid_pass_self_sample && !is_first_chunk && ch.first_draw == cfg.self_split_draw;
    d.need_depth_ro_split = cfg.has_depth && (eff_ro != st.cur_depth_ro);
    if (d.need_depth_ro_split) {
        d.next_depth_ro = eff_ro;
    }
    const bool forced_before = !is_first_chunk && ch.force_split_before;
    if (ch.is_inline_fallback) {
        d.close_before_chunk = st.rendering_open;
    } else if (ch.has_secondary_cb) {
        if (!d.need_mid_self_copy && !d.need_depth_ro_split && !forced_before &&
            st.rendering_open && st.draws_in_seg > 0u &&
            (st.draws_in_seg >= cfg.max_draws_per_seg ||
             st.draws_in_seg + ch.draw_count > cfg.max_draws_per_seg)) {
            d.need_draw_budget_split = true;
        }
        d.close_before_chunk =
            d.need_mid_self_copy || d.need_depth_ro_split || forced_before || d.need_draw_budget_split;
    } else {
        d.close_before_chunk = d.need_mid_self_copy || d.need_depth_ro_split;
    }
    return d;
}

// Simulates the exact execution loop rules over chunks[0..count) to find the index of the
// chunk that opens the final render segment (0 <= return < count, or 0 if count == 0).
inline uint32_t PredictLastRenderSegmentStart(const LargePassSplitConfig& cfg,
                                              uint8_t initial_depth_ro,
                                              const LargePassChunkMeta* chunks,
                                              uint32_t count) noexcept {
    if (chunks == nullptr || count <= 1u) return 0u;
    LargePassSplitState st{};
    st.cur_depth_ro = initial_depth_ro;
    uint32_t last_seg_start = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const auto& ch = chunks[i];
        const LargePassSplitDecision d = EvaluateLargePassChunk(cfg, st, i == 0u, ch);
        if (d.need_depth_ro_split) {
            st.cur_depth_ro = d.next_depth_ro;
        }
        if (ch.is_inline_fallback) {
            st.rendering_open = false;
            st.draws_in_seg = 0u;
            // Inline fallback executes its own Begin/EndRendering; any subsequent chunk starts a new segment.
            if (i + 1u < count && i + 1u > last_seg_start) {
                last_seg_start = i + 1u;
            }
            continue;
        }
        if (i > 0u && (d.need_mid_self_copy || d.need_depth_ro_split ||
                       d.need_draw_budget_split || ch.force_split_before)) {
            last_seg_start = i;
            st.draws_in_seg = 0u;
        }
        st.rendering_open = ch.has_secondary_cb || st.rendering_open;
        st.draws_in_seg += ch.draw_count;
    }
    return last_seg_start;
}

} // namespace mariachii::gpu
