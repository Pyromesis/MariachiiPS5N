// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/geometry_plan.h"

#include <cstdio>
#include <cstring>
#include <sys/mman.h>

namespace {

int g_fails = 0;

void ExpectEq(uint64_t got, uint64_t want, const char* label) {
    if (got != want) {
        std::fprintf(stderr, "vertex-preflight-test FAIL [%s]: got=%llu want=%llu\n",
                     label, static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want));
        ++g_fails;
    }
}

void TestVertexSpanCache() {
    constexpr uint64_t base = 0x200000u;
    for (unsigned streams = 2; streams <= 4; ++streams) {
        mariachii::gpu::VertexSpanCache cache;
        uint64_t delta = 0x400000u, epoch = 5u, remaining = 0;
        unsigned calls = 0;
        auto translate = [&](uint64_t g, uint64_t* size) {
            ++calls;
            *size = 0x10000u - (g & 0xffffu);
            return g + delta;
        };
        auto lookup = [&](uint64_t g) {
            ExpectEq(cache.Lookup(g, &remaining, epoch, translate), g + delta, "stream_mapping");
            ExpectEq(remaining, 0x10000u - (g & 0xffffu), "stream_contiguous");
        };
        for (unsigned draw = 0; draw < 128; ++draw) {
            for (unsigned s = 0; s < streams; ++s) lookup(base + s * 0x10000u + 16u + draw);
        }
        ExpectEq(calls, streams, "alternating_streams");
        for (unsigned s = 0; s < streams; ++s) lookup(base + s * 0x10000u);
        for (unsigned s = 0; s < streams; ++s) lookup(base + s * 0x10000u + 0xffffu);
        ExpectEq(calls, 2 * streams, "aligned_block_covers_tail");
        if (streams == 4) {
            lookup(base);
            lookup(base + 0x40000u);
            lookup(base);
            ExpectEq(calls, 9, "recent_survives_fifth_stream");
            lookup(base + 0x10000u);
            ExpectEq(calls, 10, "oldest_evicted");
        }
        ++epoch;
        delta += 0x100000u;
        const auto before = calls;
        for (unsigned s = 0; s < streams; ++s) lookup(base + s * 0x10000u + 32u);
        ExpectEq(calls - before, streams, "remap_drops_all_streams");
    }
    mariachii::gpu::VertexSpanCache cache;
    uint64_t remaining;
    unsigned calls = 0;
    for (unsigned i = 0; i < 2; ++i) {
        for (auto g : {0ull, 1ull, 2ull, UINT64_MAX - 3ull}) {
            cache.Lookup(g, &remaining, 0, [&](uint64_t address, uint64_t* span) -> uint64_t {
                ++calls;
                *span = address == 1 ? 0 : 16;
                return address == 0 ? 0 : address == 2 ? 0x3fffffffffull : 0x100000ull;
            });
        }
    }
    ExpectEq(calls, 8, "no_unmapped_empty_or_wrapped_entries");
}

} // namespace

int main() {
    TestVertexSpanCache();
    using mariachii::gpu::ComputeStreamUploadBytes;

    // 1. Instanced stream on huge vertex buffer (must NOT inflate by mv = 1,000,000!)
    ExpectEq(ComputeStreamUploadBytes(/*stride=*/16u, /*is_inst=*/true, /*div=*/1u,
                                      /*first_inst=*/0u, /*inst_cnt=*/1u,
                                      /*mv=*/1000000ull, /*bias=*/0ull,
                                      /*vcnt=*/1000000ull, /*ind=*/false, /*vblim=*/0u, /*zero=*/0ull),
             16ull, "inst_1_huge_mv");

    // 2. Instanced stream with divisor=0 uses first_instance + 1.
    ExpectEq(ComputeStreamUploadBytes(16u, true, 0u, 5u, 64u, 500000ull, 0ull, 500000ull, false, 0u, 0ull),
             96ull, "inst_div0_first5");

    // 3. Instanced stream with divisor=4 rounds up ceil(instance_count / 4) + first_instance.
    ExpectEq(ComputeStreamUploadBytes(32u, true, 4u, 2u, 9u, 500000ull, 0ull, 500000ull, false, 0u, 0ull),
             (2ull + 3ull) * 32ull, "inst_div4_first2_cnt9");

    // 4. Instanced stream with vblim clamps down cleanly.
    ExpectEq(ComputeStreamUploadBytes(16u, true, 1u, 0u, 100u, 500000ull, 0ull, 500000ull, false, 128u, 0ull),
             128ull, "inst_vblim_clamp");

    // 5. Indirect instanced stream with vblim=0 uses min 2048 capped at 262144 bytes.
    ExpectEq(ComputeStreamUploadBytes(16u, true, 1u, 0u, 1u, 900000ull, 0ull, 100ull, true, 0u, 0ull),
             2048ull * 16ull, "inst_indirect_lim0_floor");
    ExpectEq(ComputeStreamUploadBytes(256u, true, 1u, 0u, 1u, 900000ull, 0ull, 100ull, true, 0u, 0ull),
             262144ull, "inst_indirect_lim0_cap");

    // 6. Indirect instanced stream with vblim>0 uses exact vblim.
    ExpectEq(ComputeStreamUploadBytes(16u, true, 1u, 0u, 1u, 900000ull, 0ull, 100ull, true, 512u, 0ull),
             512ull, "inst_indirect_vblim");

    // 7. Non-instanced stream still scales by (mv - bias_elems) * stride.
    ExpectEq(ComputeStreamUploadBytes(24u, false, 1u, 0u, 1u, 1000ull, 200ull, 800ull, false, 0u, 0ull),
             800ull * 24ull, "non_inst_biased");

    // 8. Non-instanced zero-stride uses zero_stride_bytes clamped by vblim.
    ExpectEq(ComputeStreamUploadBytes(0u, false, 1u, 0u, 1u, 1000ull, 0ull, 1000ull, false, 0u, 16u),
             16ull, "zero_stride_no_lim");
    ExpectEq(ComputeStreamUploadBytes(0u, false, 1u, 0u, 1u, 1000ull, 0ull, 1000ull, false, 8u, 16u),
             8ull, "zero_stride_lim8");

    // 9. IsDiscontinuousRangeCpuDirty: contiguous clean/dirty + 1-entry span cache hit.
    {
        using mariachii::gpu::IsDiscontinuousRangeCpuDirty;
        using mariachii::gpu::SpanCache1;
        SpanCache1 cache{};
        uint32_t tcalls = 0u;
        auto tspan = [&](uint64_t g, uint64_t* cg) -> uint64_t {
            ++tcalls;
            if (g >= 0x200000ull && g < 0x210000ull) {
                *cg = 0x210000ull - g;
                return 0x500000ull + (g - 0x200000ull);
            }
            if (g >= 0x210000ull && g < 0x220000ull) {
                *cg = 0x220000ull - g;
                return 0x900000ull + (g - 0x210000ull);
            }
            if (g >= 0x220000ull && g < 0x230000ull) {
                *cg = 0x230000ull - g;
                return 0xC00000ull + (g - 0x220000ull);
            }
            *cg = 0ull;
            return 0ull;
        };
        uint64_t cpu0 = 0ull, cg0 = 0ull;
        bool d = IsDiscontinuousRangeCpuDirty(
            0x200000ull, 0x4000u, tspan,
            [](uint64_t, uint64_t) { return false; }, cache, &cpu0, &cg0);
        ExpectEq(d ? 1u : 0u, 0u, "disc_contig_clean");
        ExpectEq(tcalls, 1u, "disc_contig_tcalls_1");
        ExpectEq(cpu0, 0x500000ull, "disc_contig_cpu0");
        ExpectEq(cg0, 0x10000ull, "disc_contig_cg0");

        // Second adjacent range inside the same cached span avoids translate_span completely.
        d = IsDiscontinuousRangeCpuDirty(
            0x204000ull, 0x4000u, tspan,
            [](uint64_t c, uint64_t len) { return c == 0x504000ull && len == 0x4000ull; },
            cache, &cpu0, &cg0);
        ExpectEq(d ? 1u : 0u, 1u, "disc_cache_hit_dirty");
        ExpectEq(tcalls, 1u, "disc_cache_hit_no_translate");

        // 3-way split span with middle clean and tail dirty.
        SpanCache1 c3{};
        d = IsDiscontinuousRangeCpuDirty(
            0x208000ull, 0x1A000u, tspan,
            [](uint64_t c, uint64_t len) {
                return c >= 0xC00000ull && c < 0xC02000ull && len == 0x2000ull;
            }, c3, &cpu0, &cg0);
        ExpectEq(d ? 1u : 0u, 1u, "disc_3way_tail_dirty");
        ExpectEq(cpu0, 0x508000ull, "disc_3way_cpu0");
        ExpectEq(cg0, 0x8000ull, "disc_3way_cg0");

        // Unmapped gap in the middle does not crash or stall; tail still checked.
        SpanCache1 cg{};
        d = IsDiscontinuousRangeCpuDirty(
            0x228000ull, 0x10000u, tspan,
            [](uint64_t c, uint64_t) { return c >= 0xC08000ull && c < 0xC10000ull; }, cg);
        ExpectEq(d ? 1u : 0u, 1u, "disc_gap_first_dirty");
        d = IsDiscontinuousRangeCpuDirty(
            0x230000ull, 0x4000u, tspan,
            [](uint64_t, uint64_t) { return true; }, cg);
        ExpectEq(d ? 1u : 0u, 0u, "disc_all_unmapped_clean");
    }

    // 10. SafeReadGuestCpuBytes: false-returning safe reader avoids faulting on PROT_NONE memory.
    {
        using mariachii::gpu::SafeReadGuestCpuBytes;
        void* prot = mmap(nullptr, 4096u, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ExpectEq(prot != MAP_FAILED ? 1u : 0u, 1u, "safe_read_mmap_ok");
        if (prot != MAP_FAILED) {
            uint8_t dst[64]{};
            std::memset(dst, 0xAA, sizeof(dst));
            auto reject_all = [](uint64_t, void*, size_t, void*) -> bool { return false; };
            const bool ok = SafeReadGuestCpuBytes(static_cast<const uint8_t*>(prot), 0x200000ull,
                                                  dst, sizeof(dst), reject_all, nullptr);
            ExpectEq(ok ? 1u : 0u, 0u, "safe_read_prot_none_returns_false");
            ExpectEq(dst[0], 0xAAu, "safe_read_dst_untouched");
            munmap(prot, 4096u);
        }
        // Fallback memcpy path still rejects out-of-range low addresses safely.
        uint8_t tmp[16]{};
        ExpectEq(SafeReadGuestCpuBytes(tmp, 0x1000ull, tmp, sizeof(tmp), nullptr, nullptr) ? 1u : 0u,
                 0u, "safe_read_low_va_rejected");
    }

    if (g_fails != 0) return 1;
    std::printf("vertex-preflight-test: PASS\n");
    return 0;
}
