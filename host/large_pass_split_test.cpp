// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/large_pass_split.h"

#include <cstdio>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "large_pass_split_test FAIL line %d: %s\n", __LINE__, #cond);  \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

int main() {
    using namespace mariachii::gpu;

    // 1. Single segment within draw budget stays at segment start 0.
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 64u;
        LargePassChunkMeta ch[3] = {
            {0u, 16u, 0u, false, false, true},
            {16u, 16u, 0u, false, false, true},
            {32u, 16u, 0u, false, false, true},
        };
        CHECK(PredictLastRenderSegmentStart(cfg, 0u, ch, 3u) == 0u);
    }

    // 2. Inline fallback chunk in the middle advances last_seg_start past it.
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 64u;
        LargePassChunkMeta ch[3] = {
            {0u, 10u, 0u, false, false, true},
            {10u, 10u, 0u, false, true, false},
            {20u, 10u, 0u, false, false, true},
        };
        CHECK(PredictLastRenderSegmentStart(cfg, 0u, ch, 3u) == 2u);
    }

    // 3. Inline fallback chunk as the FINAL chunk leaves last_seg_start on the inline chunk itself.
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 64u;
        LargePassChunkMeta ch[3] = {
            {0u, 10u, 0u, false, false, true},
            {10u, 10u, 0u, false, false, true},
            {20u, 10u, 0u, false, true, false},
        };
        // Predictor matches execution: chunk 2 executes inline with inl_is_final=true.
        CHECK(PredictLastRenderSegmentStart(cfg, 0u, ch, 3u) == 0u);
        LargePassSplitState st{};
        st.rendering_open = true;
        st.draws_in_seg = 20u;
        const auto d = EvaluateLargePassChunk(cfg, st, false, ch[2]);
        CHECK(d.close_before_chunk);
    }

    // 4. Depth layout transitions 0->1 and 1->0 trigger splits at each transition.
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 128u;
        cfg.has_depth = true;
        LargePassChunkMeta ch[4] = {
            {0u, 10u, 0u, false, false, true},
            {10u, 10u, 1u, false, false, true},
            {20u, 10u, 1u, false, false, true},
            {30u, 10u, 0u, false, false, true},
        };
        CHECK(PredictLastRenderSegmentStart(cfg, 0u, ch, 4u) == 3u);

        LargePassSplitState st{};
        st.rendering_open = true;
        auto d1 = EvaluateLargePassChunk(cfg, st, false, ch[1]);
        CHECK(d1.need_depth_ro_split && d1.next_depth_ro == 1u && d1.close_before_chunk);
        st.cur_depth_ro = d1.next_depth_ro;
        auto d2 = EvaluateLargePassChunk(cfg, st, false, ch[2]);
        CHECK(!d2.need_depth_ro_split && !d2.close_before_chunk);
        auto d3 = EvaluateLargePassChunk(cfg, st, false, ch[3]);
        CHECK(d3.need_depth_ro_split && d3.next_depth_ro == 0u && d3.close_before_chunk);
    }

    // 5. Self-sampling split inside a large pass.
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 128u;
        cfg.mid_pass_self_sample = true;
        cfg.self_split_draw = 20u;
        LargePassChunkMeta ch[3] = {
            {0u, 20u, 0u, false, false, true},
            {20u, 15u, 0u, false, false, true},
            {35u, 10u, 0u, false, false, true},
        };
        CHECK(PredictLastRenderSegmentStart(cfg, 0u, ch, 3u) == 1u);
    }

    // 6. Combined draw-budget + depth transition + inline fallback.
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 25u;
        cfg.has_depth = true;
        LargePassChunkMeta ch[4] = {
            {0u, 15u, 0u, false, false, true},
            {15u, 15u, 0u, false, false, true}, // exceeds 25 -> split at 1
            {30u, 5u, 1u, false, false, true},  // depth_ro 0->1 -> split at 2
            {35u, 5u, 1u, false, true, false},  // inline fallback final
        };
        CHECK(PredictLastRenderSegmentStart(cfg, 0u, ch, 4u) == 2u);
    }

    // 7. depth_ro_pass overrides chunk depth_ro (no spurious transitions).
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 128u;
        cfg.has_depth = true;
        cfg.depth_ro_pass = true;
        LargePassChunkMeta ch[2] = {
            {0u, 10u, 0u, false, false, true},
            {10u, 10u, 1u, false, false, true},
        };
        CHECK(PredictLastRenderSegmentStart(cfg, 1u, ch, 2u) == 0u);
    }

    // 8. 512-draw render-segment cap splits heavy high-draw passes cleanly.
    {
        LargePassSplitConfig cfg{};
        cfg.max_draws_per_seg = 512u;
        LargePassChunkMeta ch[4] = {
            {0u, 300u, 0u, false, false, true},
            {300u, 300u, 0u, false, false, true}, // 600 > 512 -> split at 1
            {600u, 200u, 0u, false, false, true}, // 500 <= 512 -> stays in seg 1
            {800u, 100u, 0u, false, false, true}, // 600 > 512 -> split at 3
        };
        CHECK(PredictLastRenderSegmentStart(cfg, 0u, ch, 4u) == 3u);
    }

    std::puts("PASS: large_pass_split_test");
    return 0;
}
