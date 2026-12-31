// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "a64_jit_tests_internal.h"

namespace mariachii::a64_jit_test {

uint32_t RunA64JitTier2Tests(Harness& h) {
    // 10. Tier-2 Optimizing JIT: OSR loop promotion, atomic branch redirection, selective invalidation,
    //     GPR+Vreg borrowing, cross-block copy forwarding, LDP/STP+STR/LDR coalescing, AVX2/FMA3 256-bit
    //     paired NEON, 2-way icache + RetMismatch unwind, D01 FPCR/FPSR fast-path, and Tier-1 vs Tier-2 bench.
    {
        using mariachii::hot::GlobalHotConfig;
        auto& hcfg = GlobalHotConfig();
        std::string herr;
        const bool cfg_ok = hcfg.StageTransaction(
            {{"jit_tier2_enable", "1"}, {"jit_tier2_threshold", "16"}, {"jit_vector_fast", "1"}}, &herr);
        hcfg.CommitAtFrameBoundary(100);
        h.Expect("t2_cfg_ok", cfg_ok ? 1ull : 0ull, 1ull, 0);

        std::vector<uint8_t> dirty_buf(mariachii::cpu::kDirtyPageEntries, 0u);
        auto watcher = std::make_unique<mariachii::gpu::SsboReadWatcher>();
        const uint64_t src_a = kGuestBase + (3u << 20) + 0x1000ull;
        const mariachii::gpu::SsboReadWatcher::WatchedRange watch_rng = {
            src_a, src_a + 64ull, 0x1200001000ull, 0u, 100u, 0u, 0u
        };
        watcher->Publish(&watch_rng, 1u, false, 100u);
        Harness t2;
        t2.jit.SetDirtyPageTable(dirty_buf.data());
        t2.jit.SetReadWatch(watcher->Table(), &mariachii::gpu::SsboReadWatcher::OnGuestReadTrampoline, watcher.get());
        if (!t2.Init()) {
            h.Fail("t2_init", 0, 1, 0);
        } else {

            // 10a. Unpinned GPR + Vreg loop borrowing + early exit + OSR backedge promotion + selective invalidation
            const uint64_t callee_pc = kGuestBase + (1u << 20);
            const uint64_t caller_pc = kGuestBase + (1u << 20) + 0x200ull;
            // Callee:
            //   0: mov x4, #0
            //   1: mov x5, #1
            //   2: mov x6, x0        (n = loop count in x0, Wait: keep x0 unused inside loop! pass count in x7!)
            // Let's keep x0, x19, v0, v9 UNUSED inside [hdr..tail] so BorrowScope borrows them for x4, x5, x6, x7 & v12..v15!
            // Pre-loop:
            //   0: mov x4, #0
            //   1: mov x5, #3
            //   2: mov x6, #7
            //   3: mov x7, #64       (loop iters)
            // loop (idx=4):
            //   4: add x4, x4, x5
            //   5: add x5, x5, x6
            //   6: fadd v12.4s, v12.4s, v14.4s
            //   7: fadd v13.4s, v13.4s, v15.4s
            //   8: cmp x7, #1000     (never taken early exit test, exercises BorrowExit fixup)
            //   9: b.eq +3 (idx=12, after loop)
            //  10: subs x7, x7, #1
            //  11: b.ne -7 (idx=4 -> loop)
            // after_loop (idx=12):
            //  12: ret
            const uint32_t callee_code[] = {
                0xD2800004u, // mov x4, #0
                0xD2800065u, // mov x5, #3
                0xD28000E6u, // mov x6, #7
                0xD2800807u, // mov x7, #64
                // loop hdr (idx 4):
                0x8B050084u, // add x4, x4, x5
                0x8B0600A5u, // add x5, x5, x6
                0x4E2ED58Cu, // fadd v12.4s, v12.4s, v14.4s
                0x4E2FD5ADu, // fadd v13.4s, v13.4s, v15.4s
                0xF10FA0FFu, // cmp x7, #1000
                0x54000060u, // b.eq +3 (idx 12)
                0xF10004E7u, // subs x7, x7, #1
                0x54FFFF21u, // b.ne -7 (idx 4)
                0xD65F03C0u, // ret
            };
            const uint32_t caller_code[] = {
                0x94000000u | (static_cast<uint32_t>((static_cast<int64_t>(callee_pc) - static_cast<int64_t>(caller_pc)) >> 2) & 0x03FFFFFFu), // bl callee
                kEnd,
            };
            std::memcpy(t2.fastmem + callee_pc, callee_code, sizeof(callee_code));
            std::memcpy(t2.fastmem + caller_pc, caller_code, sizeof(caller_code));

            auto run_osr_once = [&](CpuState& st) {
                t2.jit.InitState(st, 0, caller_pc, kGuestBase + (8u << 20));
                st.x[0] = 0xCAFEBABEDEADBEEFull;
                st.x[19] = 0x1122334455667788ull;
                float f1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
                float f2[4] = {0.5f, 0.5f, 0.5f, 0.5f};
                std::memcpy(&st.v[0][0], f1, 16);
                std::memcpy(&st.v[9][0], f2, 16);
                std::memcpy(&st.v[12][0], f1, 16);
                std::memcpy(&st.v[13][0], f1, 16);
                std::memcpy(&st.v[14][0], f2, 16);
                std::memcpy(&st.v[15][0], f2, 16);
                const HaltReason hr = t2.jit.RunUntilHalt(st);
                t2.Expect("t2_osr_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), caller_code[0]);
            };

            CpuState st1{};
            run_osr_once(st1);
            // Reference: x4 = sum_{k=0..63} (3 + 7*k) = 64*3 + 7*(63*64/2) = 192 + 14112 = 14304
            t2.Expect("t2_osr_x4", st1.x[4], 14304ull, callee_code[4]);
            t2.Expect("t2_osr_x0_sentinel", st1.x[0], 0xCAFEBABEDEADBEEFull, callee_code[4]);
            t2.Expect("t2_osr_x19_sentinel", st1.x[19], 0x1122334455667788ull, callee_code[4]);
            t2.Expect("t2_osr_promos", t2.jit.Tier2Promotions() >= 1u ? 1ull : 0ull, 1ull, callee_code[4]);
            t2.Expect("t2_osr_no_epoch_reset", t2.jit.JitEpoch(), 0ull, callee_code[4]);
            t2.Expect("t2_osr_fpcr_fastpath", t2.jit.IsFpcrExactMode() ? 1ull : 0ull, 0ull, callee_code[4]);
            t2.Expect("t2_osr_regions", t2.jit.Tier2RegionCount() >= 1u ? 1ull : 0ull, 1ull, callee_code[4]);

            float out_v12[4]{};
            std::memcpy(out_v12, &st1.v[12][0], 16);
            t2.Expect("t2_avx_v12_0", FBits(out_v12[0]), FBits(1.0f + 64.0f * 0.5f), callee_code[6]);
            t2.Expect("t2_avx_v12_3", FBits(out_v12[3]), FBits(4.0f + 64.0f * 0.5f), callee_code[6]);
            uint64_t want_v0[2]{};
            float f1_ref[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            std::memcpy(want_v0, f1_ref, 16);
            t2.Expect("t2_v0_sentinel_lo", st1.v[0][0], want_v0[0], callee_code[6]);
            t2.Expect("t2_v0_sentinel_hi", st1.v[0][1], want_v0[1], callee_code[6]);

            // Run a second time through atomically patched Tier-1 BL -> Tier-2 direct jump
            CpuState st2{};
            run_osr_once(st2);
            t2.Expect("t2_patched_x4", st2.x[4], 14304ull, caller_code[0]);

            // Selective Tier-2 invalidation preserves Tier-1 & runs cleanly again
            const size_t reverted = t2.jit.InvalidateCache(1u);
            t2.Expect("t2_inval_reverted", reverted > 0u ? 1ull : 0ull, 1ull, 0);
            t2.Expect("t2_inval_cnt0", t2.jit.Tier2RegionCount(), 0ull, 0);
            t2.Expect("t2_inval_bytes0", t2.jit.Tier2CodeBytes(), 0ull, 0);

            CpuState st3{};
            run_osr_once(st3);
            t2.Expect("t2_post_inval_x4", st3.x[4], 14304ull, callee_code[4]);

            // 10b. Cross-block redundant [R14+disp] copy forwarding across diamond + STR/LDR W coalescing + dirty-pages
            const uint64_t cb_pc = kGuestBase + (2u << 20);
            const uint64_t mem_buf = kGuestBase + (3u << 20);
            // x4 holds base ptr (unpinned), x0 selector:
            //   0: mov x4, x0 (save selector) -- wait: x4 = mem_buf (passed in st.x[4]), x0 selector
            //   0: ldr x5, [x4]        (RememberGpr(5, reg))
            //   1: cbz x0, +3 (idx 4: else_blk)
            //   2: add x6, x5, #10     (Forwarded x5!)
            //   3: b +2 (idx 5: merge)
            // else_blk (idx 4):
            //   4: add x6, x5, #20     (Forwarded x5 via single-pred!)
            // merge (idx 5):
            //   5: add x7, x5, x6      (Forwarded x5 via 2-pred IntersectGprState!)
            //   6: str w6, [x4, #8]    (adjacent STR W6 + STR W7 coalesced -> StoreIndexed64!)
            //   7: str w7, [x4, #12]
            //   8: ldr w8, [x4, #8]    (adjacent LDR W8 + LDR W9 coalesced -> LoadIndexed64!)
            //   9: ldr w9, [x4, #12]
            //  10: svc #0
            const uint32_t cb_code[] = {
                0xF9400085u, // ldr x5, [x4]
                0xB4000060u, // cbz x0, +3 (idx 4)
                0x910028A6u, // add x6, x5, #10
                0x14000002u, // b +2 (idx 5)
                0x910050A6u, // add x6, x5, #20
                0x8B0600A7u, // add x7, x5, x6
                0xB9000886u, // str w6, [x4, #8]
                0xB9000C87u, // str w7, [x4, #12]
                0xB9400889u, // ldr w9, [x4, #8]
                0xB9400C8Au, // ldr w10, [x4, #12]
                kEnd,
            };
            std::memcpy(t2.fastmem + cb_pc, cb_code, sizeof(cb_code));
            void* cb_t2 = t2.jit.CompileRegionTier2(cb_pc);
            t2.Expect("t2_cb_compiled", cb_t2 != nullptr ? 1ull : 0ull, 1ull, cb_code[0]);
            for (uint64_t sel : {0ull, 1ull}) {
                std::fill(dirty_buf.begin(), dirty_buf.end(), 0u);
                CpuState st{};
                t2.jit.InitState(st, 0, cb_pc, kGuestBase + (8u << 20));
                st.x[0] = sel;
                st.x[4] = mem_buf;
                const uint64_t seed_val = 1000ull;
                std::memcpy(t2.fastmem + mem_buf, &seed_val, 8);
                t2.jit.RunUntilHalt(st);
                const uint64_t want6 = (sel == 0ull) ? 1020ull : 1010ull;
                const uint64_t want7 = 1000ull + want6;
                t2.Expect("t2_cb_x7", st.x[7], want7, cb_code[5]);
                t2.Expect("t2_coal_w9", st.x[9], want6, cb_code[8]);
                t2.Expect("t2_coal_w10", st.x[10], want7, cb_code[9]);
                t2.Expect("t2_coal_dirty", dirty_buf[(mem_buf >> mariachii::cpu::kDirtyPageShift) & mariachii::cpu::kDirtyPageMask], 1u, cb_code[7]);
            }

            // 10c. Tier-2 256-bit AVX2/FMA3 LDP Q + FMLA + FMLA + STP Q + ReadWatch + VZEROUPPER SSE interop
            const uint64_t avx_pc = kGuestBase + (2u << 20) + 0x400ull;
            const uint64_t src_b = kGuestBase + (3u << 20) + 0x2000ull;
            const uint64_t dst_c = kGuestBase + (3u << 20) + 0x3000ull;
            // Loop processing 8 floats/iter with unpinned x4, x5, x6, x7 & v10..v15:
            // loop (idx=0):
            //   0: ldp q10, q11, [x4], #32
            //   1: ldp q12, q13, [x5], #32
            //   2: fmla v14.4s, v10.4s, v12.4s
            //   3: fmla v15.4s, v11.4s, v13.4s
            //   4: stp q14, q15, [x6], #32
            //   5: subs x7, x7, #1
            //   6: b.ne -6 (idx 0)
            //   7: fadd s0, s0, s1   (VZEROUPPER -> legacy SSE transition check!)
            //   8: svc #0
            const uint32_t avx_code[] = {
                0xACC12C8Au, // ldp q10, q11, [x4], #32
                0xACC134ACu, // ldp q12, q13, [x5], #32
                0x4E2CCD4Eu, // fmla v14.4s, v10.4s, v12.4s
                0x4E2DCD6Fu, // fmla v15.4s, v11.4s, v13.4s
                0xAC813CCEu, // stp q14, q15, [x6], #32
                0xF10004E7u, // subs x7, x7, #1
                0x54FFFF41u, // b.ne -6 (idx 0)
                0x1E212800u, // fadd s0, s0, s1
                kEnd,
            };
            std::memcpy(t2.fastmem + avx_pc, avx_code, sizeof(avx_code));
            void* avx_t2 = t2.jit.CompileRegionTier2(avx_pc);
            t2.Expect("t2_avx_compiled", avx_t2 != nullptr ? 1ull : 0ull, 1ull, avx_code[0]);
            float fa[16]{}, fb[16]{}, fc[16]{};
            for (int k = 0; k < 16; ++k) {
                fa[k] = static_cast<float>(k + 1);
                fb[k] = 2.0f;
            }
            std::memcpy(t2.fastmem + src_a, fa, 64);
            std::memcpy(t2.fastmem + src_b, fb, 64);
            std::memset(t2.fastmem + dst_c, 0, 64);
            {
                CpuState st{};
                t2.jit.InitState(st, 0, avx_pc, kGuestBase + (8u << 20));
                st.x[4] = src_a;
                st.x[5] = src_b;
                st.x[6] = dst_c;
                st.x[7] = 2ull;
                const float fzero = 1.25f, fone = 2.75f;
                std::memcpy(&st.v[0][0], &fzero, 4);
                std::memcpy(&st.v[1][0], &fone, 4);
                t2.jit.RunUntilHalt(st);
                std::memcpy(fc, t2.fastmem + dst_c, 64);
                for (int k = 0; k < 8; ++k) {
                    const float ref = fa[k] * 2.0f + fa[k + 8] * 2.0f;
                    // Iter 1 writes dst_c[0..7] = fa[0..7]*2, iter 2 accumulates into v14/v15 and writes dst_c[8..15]
                    const float ref_first = fa[k] * 2.0f;
                    t2.Expect("t2_avx_fma_lo", FBits(fc[k]), FBits(ref_first), avx_code[2]);
                    t2.Expect("t2_avx_fma_hi", FBits(fc[k + 8]), FBits(ref), avx_code[3]);
                }
                float fs0 = 0.0f;
                std::memcpy(&fs0, &st.v[0][0], 4);
                t2.Expect("t2_vzeroupper_sse", FBits(fs0), FBits(4.0f), avx_code[7]);
                t2.Expect("t2_avx_readwatch", watcher->IsObserved(0x1200001000ull, src_a) ? 1ull : 0ull, 1ull, avx_code[0]);
                t2.Expect("t2_avx_dirty", dirty_buf[(dst_c >> mariachii::cpu::kDirtyPageShift) & mariachii::cpu::kDirtyPageMask], 1u, avx_code[4]);
            }

            // 10d. 2-way L1D icache polymorphic BLR test (two targets colliding into same 2-way set)
            const uint64_t poly_t1 = kGuestBase + (4u << 20) + 0x0000ull;
            const uint64_t poly_t2 = poly_t1 + (1024ull << 2); // XOR hash collides into same set as poly_t1!
            const uint64_t poly_main = kGuestBase + (4u << 20) + 0x4000ull;
            const uint32_t poly_ret1[] = {0x91000400u, 0xD65F03C0u}; // add x0, x0, #1; ret
            const uint32_t poly_ret2[] = {0x91000800u, 0xD65F03C0u}; // add x0, x0, #2; ret
            const uint32_t poly_loop[] = {
                0xD63F0140u, // blr x10
                0xAA0A03ECu, // mov x12, x10
                0xAA0B03EAu, // mov x10, x11
                0xAA0C03EBu, // mov x11, x12  (swap x10 <-> x11 each iter!)
                0xF10004E7u, // subs x7, x7, #1
                0x54FFFF61u, // b.ne -5 (idx 0)
                kEnd,
            };
            std::memcpy(t2.fastmem + poly_t1, poly_ret1, sizeof(poly_ret1));
            std::memcpy(t2.fastmem + poly_t2, poly_ret2, sizeof(poly_ret2));
            std::memcpy(t2.fastmem + poly_main, poly_loop, sizeof(poly_loop));
            {
                CpuState st{};
                t2.jit.InitState(st, 0, poly_main, kGuestBase + (8u << 20));
                st.x[0] = 0ull;
                st.x[7] = 100ull;
                st.x[10] = poly_t1;
                st.x[11] = poly_t2;
                t2.jit.RunUntilHalt(st);
                t2.Expect("t2_2way_icache", st.x[0], 150ull, poly_loop[0]);
            }

            // 10e. Tier-2 vs Tier-1 hot-loop microbenchmark (GPR borrow + AVX2 FMA kernel)
            hcfg.StageTransaction({{"jit_tier2_enable", "0"}, {"jit_vector_fast", "1"}}, &herr);
            hcfg.CommitAtFrameBoundary(101);
            Harness t1_bench, t2_bench;
            if (t1_bench.Init() && t2_bench.Init()) {
                const uint64_t bench_pc = kGuestBase + (5u << 20);
                // 500,000-iteration mixed unpinned-GPR + 8-float AVX2/FMA3 loop
                const uint32_t bench_code[] = {
                    0x4E2CCD4Eu, // fmla v14.4s, v10.4s, v12.4s
                    0x4E2DCD6Fu, // fmla v15.4s, v11.4s, v13.4s
                    0x8B050084u, // add x4, x4, x5
                    0x8B0600A5u, // add x5, x5, x6
                    0xF10004E7u, // subs x7, x7, #1
                    0x54FFFF61u, // b.ne -5 (idx 0)
                    kEnd,
                };
                std::memcpy(t1_bench.fastmem + bench_pc, bench_code, sizeof(bench_code));
                std::memcpy(t2_bench.fastmem + bench_pc, bench_code, sizeof(bench_code));
                t1_bench.jit.GetOrCompile(bench_pc); // Tier-1 (compiled & run with jit_tier2_enable=0)

                auto run_bench = [](A64Jit& j, uint64_t pc, uint64_t iters, double* out_ms) -> uint64_t {
                    CpuState st{};
                    j.InitState(st, 0, pc, kGuestBase + (8u << 20));
                    st.x[4] = 0ull; st.x[5] = 1ull; st.x[6] = 2ull; st.x[7] = iters;
                    const float f1[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    std::memcpy(&st.v[10][0], f1, 16);
                    std::memcpy(&st.v[11][0], f1, 16);
                    std::memcpy(&st.v[12][0], f1, 16);
                    std::memcpy(&st.v[13][0], f1, 16);
                    const auto t0 = std::chrono::steady_clock::now();
                    j.RunUntilHalt(st);
                    const auto t1 = std::chrono::steady_clock::now();
                    *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    return st.x[4];
                };

                // Warmup + measure median of 3 runs (500k iters each)
                double m1[3]{}, m2[3]{};
                uint64_t r1 = 0, r2 = 0;
                for (int r = 0; r < 3; ++r) {
                    r1 = run_bench(t1_bench.jit, bench_pc, 500000ull, &m1[r]);
                }
                hcfg.StageTransaction({{"jit_tier2_enable", "1"}, {"jit_vector_fast", "1"}}, &herr);
                hcfg.CommitAtFrameBoundary(102);
                t2_bench.jit.CompileRegionTier2(bench_pc); // Tier-2
                for (int r = 0; r < 3; ++r) {
                    r2 = run_bench(t2_bench.jit, bench_pc, 500000ull, &m2[r]);
                }
                std::sort(m1, m1 + 3);
                std::sort(m2, m2 + 3);
                const double t1_ms = m1[1], t2_ms = m2[1];
                const double speedup = (t1_ms > 0.0) ? ((t1_ms - t2_ms) / t1_ms * 100.0) : 0.0;
                std::printf("  a64_jit bench (500k iters): Tier-1=%.3f ms Tier-2=%.3f ms (%.1f%% faster, code=%llu B)\n",
                            t1_ms, t2_ms, speedup, static_cast<unsigned long long>(t2_bench.jit.Tier2CodeBytes()));
                h.Expect("t2_bench_eq", r2, r1, bench_code[0]);
                h.Expect("t2_bench_faster", (t2_ms < t1_ms) ? 1ull : 0ull, 1ull, bench_code[0]);
                munmap(t1_bench.map, 16u << 20);
                munmap(t2_bench.map, 16u << 20);
            }

            // 10f. Gate 2 YmmPairCache Regressions:
            //   (1) FlushYmmSlot using XMM2 when yn is live in YMM0 (rn0 == rn1)
            //   (2) AcquireYmmWritePair(is_rmw=true) forwarding avoid_a/b into AllocYmmSlot
            //   (3) AcquireYmmReadPair(ym) avoiding eviction of clean yn when 2 dirty slots exist
            {
                const uint64_t reg_pc = kGuestBase + (4u << 20) + 0x5000ull;
                const uint64_t reg_in = kGuestBase + (3u << 20) + 0x4000ull;
                const uint64_t reg_out = kGuestBase + (3u << 20) + 0x5000ull;
                const uint32_t r1_code[] = {
                    0xAD404C92u, // ldp q18, q19, [x4] (unpinned -> dirty slot YMM3)
                    0x4E32D554u, // fadd v20.4s, v10.4s, v18.4s (rn0==rn1 -> YMM0; rm flushes YMM3 via XMM2!)
                    0x4E33D555u, // fadd v21.4s, v10.4s, v19.4s
                    0xAD0054B4u, // stp q20, q21, [x5]
                    kEnd,
                };
                float in_buf[8]{}, out_buf[8]{}, v10_val[4] = {10.0f, 20.0f, 30.0f, 40.0f};
                for (int i = 0; i < 8; ++i) in_buf[i] = static_cast<float>(i + 1);
                std::memcpy(t2.fastmem + reg_in, in_buf, 32);
                std::memcpy(t2.fastmem + reg_pc, r1_code, sizeof(r1_code));
                t2.jit.CompileRegionTier2(reg_pc);
                CpuState st{};
                t2.jit.InitState(st, 0, reg_pc, kGuestBase + (8u << 20));
                st.x[4] = reg_in;
                st.x[5] = reg_out;
                std::memcpy(&st.v[10][0], v10_val, 16);
                t2.jit.RunUntilHalt(st);
                std::memcpy(out_buf, t2.fastmem + reg_out, 32);
                for (int i = 0; i < 8; ++i) {
                    t2.Expect("t2_reg1_xmm2", FBits(out_buf[i]), FBits(v10_val[i & 3] + in_buf[i]), r1_code[1]);
                }

                // (2) FMLA RMW avoid_a/b when 3 pairs live simultaneously (yn, ym, and dirty third slot)
                const uint64_t r2_pc = kGuestBase + (4u << 20) + 0x5200ull;
                const uint64_t r2_in_a = kGuestBase + (3u << 20) + 0x5200ull;
                const uint64_t r2_in_b = kGuestBase + (3u << 20) + 0x5300ull;
                const uint64_t r2_in_c = kGuestBase + (3u << 20) + 0x5400ull;
                const uint64_t r2_out  = kGuestBase + (3u << 20) + 0x5500ull;
                float a_buf[8]{}, b_buf[8]{}, c_buf[8]{}, r2_out_buf[8]{};
                for (int i = 0; i < 8; ++i) { a_buf[i] = 2.0f; b_buf[i] = static_cast<float>(i + 1); c_buf[i] = 100.0f; }
                std::memcpy(t2.fastmem + r2_in_a, a_buf, 32);
                std::memcpy(t2.fastmem + r2_in_b, b_buf, 32);
                std::memcpy(t2.fastmem + r2_in_c, c_buf, 32);
                const uint32_t r2_code[] = {
                    0xAD402C8Au, // ldp q10, q11, [x4]
                    0xAD4034ACu, // ldp q12, q13, [x5]
                    0xAD403CCEu, // ldp q14, q15, [x6] (3rd slot dirty!)
                    0x4E2CCD50u, // fmla v16.4s, v10.4s, v12.4s (must NOT evict yn or ym!)
                    0x4E2DCD71u, // fmla v17.4s, v11.4s, v13.4s
                    0xAD0044F0u, // stp q16, q17, [x7]
                    kEnd,
                };
                std::memcpy(t2.fastmem + r2_pc, r2_code, sizeof(r2_code));
                t2.jit.CompileRegionTier2(r2_pc);
                CpuState st_r2{};
                t2.jit.InitState(st_r2, 0, r2_pc, kGuestBase + (8u << 20));
                st_r2.x[4] = r2_in_a; st_r2.x[5] = r2_in_b; st_r2.x[6] = r2_in_c; st_r2.x[7] = r2_out;
                float init16[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                std::memcpy(&st_r2.v[16][0], init16, 16);
                std::memcpy(&st_r2.v[17][0], init16, 16);
                t2.jit.RunUntilHalt(st_r2);
                std::memcpy(r2_out_buf, t2.fastmem + r2_out, 32);
                for (int i = 0; i < 8; ++i) {
                    t2.Expect("t2_reg2_fmla_avoid", FBits(r2_out_buf[i]), FBits(1.0f + 2.0f * b_buf[i]), r2_code[3]);
                }

                // (3) 2 dirty slots + clean yn -> loading ym with avoid_a=yn must evict dirty slot, not clean yn
                const uint64_t r3_pc = kGuestBase + (4u << 20) + 0x5600ull;
                const uint32_t r3_code[] = {
                    0xAD403C8Eu, // ldp q14, q15, [x4] (dirty slot 0)
                    0xAD4044B0u, // ldp q16, q17, [x5] (dirty slot 1)
                    0x4E36D692u, // fadd v18.4s, v20.4s, v22.4s (yn=(20,21) clean in slot 2; ym=(22,23) must evict dirty slot!)
                    0x4E37D6B3u, // fadd v19.4s, v21.4s, v23.4s
                    0xAD004CD2u, // stp q18, q19, [x6]
                    0xAD003CEEu, // stp q14, q15, [x7]
                    kEnd,
                };
                std::memcpy(t2.fastmem + r3_pc, r3_code, sizeof(r3_code));
                t2.jit.CompileRegionTier2(r3_pc);
                CpuState st_r3{};
                t2.jit.InitState(st_r3, 0, r3_pc, kGuestBase + (8u << 20));
                st_r3.x[4] = r2_in_a; st_r3.x[5] = r2_in_b; st_r3.x[6] = r2_out; st_r3.x[7] = r2_out + 64ull;
                float v_a[4] = {3.0f, 3.0f, 3.0f, 3.0f}, v_b[4] = {4.0f, 4.0f, 4.0f, 4.0f};
                std::memcpy(&st_r3.v[20][0], v_a, 16); std::memcpy(&st_r3.v[21][0], v_a, 16);
                std::memcpy(&st_r3.v[22][0], v_b, 16); std::memcpy(&st_r3.v[23][0], v_b, 16);
                t2.jit.RunUntilHalt(st_r3);
                float r3_out_18[8]{}, r3_out_14[8]{};
                std::memcpy(r3_out_18, t2.fastmem + r2_out, 32);
                std::memcpy(r3_out_14, t2.fastmem + r2_out + 64ull, 32);
                for (int i = 0; i < 8; ++i) {
                    t2.Expect("t2_reg3_yn_intact", FBits(r3_out_18[i]), FBits(7.0f), r3_code[2]);
                    t2.Expect("t2_reg3_dirty_evict", FBits(r3_out_14[i]), FBits(2.0f), r3_code[0]);
                }

                // (4) LD3 (28r) YMM flush before clobbering XMM3..XMM5
                const uint64_t r4_pc = kGuestBase + (4u << 20) + 0x5800ull;
                const uint64_t r4_ld3_src = kGuestBase + (3u << 20) + 0x5800ull;
                float ld3_src[12]{};
                for (int i = 0; i < 12; ++i) ld3_src[i] = static_cast<float>(i + 10);
                std::memcpy(t2.fastmem + r4_ld3_src, ld3_src, 48);
                const uint32_t r4_code[] = {
                    0xAD402C8Au, // ldp q10, q11, [x4]
                    0x4E2AD54Cu, // fadd v12.4s, v10.4s, v10.4s (dirty in YMM)
                    0x4E2BD56Du, // fadd v13.4s, v11.4s, v11.4s
                    0x4C4048AEu, // ld3 {v14.4s, v15.4s, v16.4s}, [x5] (must flush YMM first!)
                    0xAD0034CCu, // stp q12, q13, [x6]
                    kEnd,
                };
                std::memcpy(t2.fastmem + r4_pc, r4_code, sizeof(r4_code));
                t2.jit.CompileRegionTier2(r4_pc);
                CpuState st_r4{};
                t2.jit.InitState(st_r4, 0, r4_pc, kGuestBase + (8u << 20));
                st_r4.x[4] = r2_in_a; st_r4.x[5] = r4_ld3_src; st_r4.x[6] = r2_out + 128ull;
                t2.jit.RunUntilHalt(st_r4);
                float r4_out[8]{}, r4_v14[4]{};
                std::memcpy(r4_out, t2.fastmem + r2_out + 128ull, 32);
                std::memcpy(r4_v14, &st_r4.v[14][0], 16);
                t2.Expect("t2_reg4_ld3_ymmsafe0", FBits(r4_out[0]), FBits(4.0f), r4_code[1]);
                t2.Expect("t2_reg4_ld3_ymmsafe7", FBits(r4_out[7]), FBits(4.0f), r4_code[2]);
                t2.Expect("t2_reg4_ld3_deint", FBits(r4_v14[1]), FBits(13.0f), r4_code[3]);
            }

            // 10g. SBC Rm borrow safety + Inner-loop OSR guard + InvalidateCache(1) post-promotion revert
            {
                // SBC reading X19 inside a loop must mark X19 as used so BorrowScope does NOT borrow R9!
                const uint64_t sbc_pc = kGuestBase + (4u << 20) + 0x5A00ull;
                const uint32_t sbc_code[] = {
                    0xD2800205u, // mov x5, #16
                    0xD2800006u, // mov x6, #0
                    0xD2800087u, // mov x7, #4
                    // loop hdr (idx 3):
                    0xB10000FFu, // cmn x7, #0 -> clears C (borrow=1)
                    0xDA1300A6u, // sbc x6, x5, x19 (reads x19! C=0 so x6 = x5 - x19 - 1)
                    0x8B0600A5u, // add x5, x5, x6
                    0xF10004E7u, // subs x7, x7, #1
                    0x54FFFF81u, // b.ne -4 (idx 3)
                    kEnd,
                };
                std::memcpy(t2.fastmem + sbc_pc, sbc_code, sizeof(sbc_code));
                t2.jit.CompileRegionTier2(sbc_pc);
                CpuState st_sbc{};
                t2.jit.InitState(st_sbc, 0, sbc_pc, kGuestBase + (8u << 20));
                st_sbc.x[19] = 3ull;
                t2.jit.RunUntilHalt(st_sbc);
                // Iter1: x6=16-3-1=12, x5=28; Iter2: x6=28-4=24, x5=52; Iter3: x6=52-4=48, x5=100; Iter4: x6=100-4=96
                t2.Expect("t2_reg5_sbc_x19_safe", st_sbc.x[6], 96ull, sbc_code[4]);
                t2.Expect("t2_reg5_sbc_x19_keep", st_sbc.x[19], 3ull, sbc_code[4]);

                // Inner-loop inside outer BorrowScope: inner OSR must NOT skip outer EmitBorrow
                const uint64_t nest_pc = kGuestBase + (4u << 20) + 0x5C00ull;
                const uint32_t nest_code[] = {
                    0xD2800004u, // mov x4, #0
                    0xD2800045u, // mov x5, #2 (outer)
                    // outer hdr (idx 2):
                    0xD2800406u, // mov x6, #32 (inner >= threshold 16!)
                    // inner hdr (idx 3):
                    0x91000484u, // add x4, x4, #1
                    0xF10004C6u, // subs x6, x6, #1
                    0x54FFFFC1u, // b.ne -2 (idx 3)
                    0xF10004A5u, // subs x5, x5, #1
                    0x54FFFF61u, // b.ne -5 (idx 2)
                    kEnd,
                };
                std::memcpy(t2.fastmem + nest_pc, nest_code, sizeof(nest_code));
                for (int run = 0; run < 2; ++run) {
                    CpuState st_nest{};
                    t2.jit.InitState(st_nest, 0, nest_pc, kGuestBase + (8u << 20));
                    st_nest.x[19] = 0x5555666677778888ull;
                    t2.jit.RunUntilHalt(st_nest);
                    t2.Expect("t2_reg6_nested_x4", st_nest.x[4], 64ull, nest_code[3]);
                    t2.Expect("t2_reg6_nested_x19", st_nest.x[19], 0x5555666677778888ull, nest_code[3]);
                }

                // InvalidateCache(1) reverts callers compiled AFTER CompileRegionTier2
                const uint64_t inv_callee = kGuestBase + (4u << 20) + 0x5E00ull;
                const uint64_t inv_caller = kGuestBase + (4u << 20) + 0x5F00ull;
                const uint32_t inv_callee_code[] = {0x91001C00u, 0xD65F03C0u}; // add x0, x0, #7; ret
                const uint32_t inv_caller_code[] = {
                    0x94000000u | (static_cast<uint32_t>((static_cast<int64_t>(inv_callee) - static_cast<int64_t>(inv_caller)) >> 2) & 0x03FFFFFFu),
                    kEnd,
                };
                std::memcpy(t2.fastmem + inv_callee, inv_callee_code, sizeof(inv_callee_code));
                std::memcpy(t2.fastmem + inv_caller, inv_caller_code, sizeof(inv_caller_code));
                t2.jit.CompileRegionTier2(inv_callee); // Direct Tier-2 promotion (tier1_rx == nullptr)
                CpuState st_inv{};
                t2.jit.InitState(st_inv, 0, inv_caller, kGuestBase + (8u << 20));
                st_inv.x[0] = 10ull;
                t2.jit.RunUntilHalt(st_inv);
                t2.Expect("t2_reg7_pre_inval", st_inv.x[0], 17ull, inv_caller_code[0]);
                t2.jit.InvalidateCache(1u);
                t2.Expect("t2_reg7_cnt0", t2.jit.Tier2RegionCount(), 0ull, 0);
                t2.jit.InitState(st_inv, 0, inv_caller, kGuestBase + (8u << 20));
                st_inv.x[0] = 20ull;
                t2.jit.RunUntilHalt(st_inv);
                t2.Expect("t2_reg7_post_inval", st_inv.x[0], 27ull, inv_caller_code[0]);
            }

            // 10h. Multi-core preemption inside BorrowScope + heapify alias/LDP(Rn==Rt2) + internal BL + SHL-imm borrow guard
            {
                // (1) Preemption inside a BorrowScope loop must unborrow on ColdStub::PreemptPc!
                const uint64_t pre_pc = kGuestBase + (4u << 20) + 0x6000ull;
                const uint32_t pre_code[] = {
                    0xD280000Bu, // mov x11, #0
                    0xD280002Cu, // mov x12, #1
                    0xD280004Eu, // mov x14, #2
                    0x529FFFEAu, // mov w10, #65535
                    // loop hdr (idx 4, BorrowScope):
                    0x8B0C016Bu, // add x11, x11, x12
                    0x8B0E018Cu, // add x12, x12, x14
                    0x7100054Au, // subs w10, w10, #1
                    0x54FFFFA1u, // b.ne -3 (idx 4)
                    kEnd,
                };
                std::memcpy(t2.fastmem + pre_pc, pre_code, sizeof(pre_code));
                t2.jit.CompileRegionTier2(pre_pc);
                CpuState st_pre{};
                t2.jit.InitState(st_pre, 0, pre_pc, kGuestBase + (8u << 20));
                st_pre.x[0] = 0x1111000011110000ull;
                st_pre.x[1] = 0x2222000022220000ull;
                st_pre.x[2] = 0x3333000033330000ull;
                st_pre.x[3] = 0x4444000044440000ull;
                st_pre.x[8] = 0x5555000055550000ull;
                st_pre.x[19] = 0x6666000066660000ull;
                st_pre.x[29] = 0x7777000077770000ull;
                std::atomic<uint32_t> preempt_flag{0u};
                std::atomic<bool> stop_preempter{false};
                st_pre.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&preempt_flag);
                std::thread preempter([&]() {
                    while (!stop_preempter.load(std::memory_order_acquire)) {
                        preempt_flag.store(1u, std::memory_order_release);
                        std::this_thread::yield();
                    }
                });
                uint32_t preempt_hits = 0u;
                while (t2.jit.RunUntilHalt(st_pre) == HaltReason::SliceDone) {
                    ++preempt_hits;
                    preempt_flag.store(0u, std::memory_order_release);
                }
                stop_preempter.store(true, std::memory_order_release);
                preempter.join();
                (void)preempt_hits;
                t2.Expect("t2_preempt_borrow_x11", st_pre.x[11], 65535ull * 65535ull, pre_code[4]);
                t2.Expect("t2_preempt_borrow_x12", st_pre.x[12], 131071ull, pre_code[5]);
                t2.Expect("t2_preempt_borrow_x19", st_pre.x[19], 0x6666000066660000ull, pre_code[4]);
                t2.Expect("t2_preempt_borrow_x29", st_pre.x[29], 0x7777000077770000ull, pre_code[4]);
                t2.Expect("t2_preempt_borrow_x8", st_pre.x[8], 0x5555000055550000ull, pre_code[4]);
                t2.Expect("t2_preempt_borrow_x0", st_pre.x[0], 0x1111000011110000ull, pre_code[4]);

                // (2) Heapify pattern with x10 = x8 - 8 aliasing, ldp x16, x14, [x14, #-8] (Rn == Rt2), uxtw/sxtw
                const uint64_t heap_pc = kGuestBase + (4u << 20) + 0x6200ull;
                const uint64_t heap_obj = kGuestBase + (3u << 20) + 0x6000ull;
                const uint64_t heap_arr = kGuestBase + (3u << 20) + 0x6100ull;
                const uint64_t node0 = kGuestBase + (3u << 20) + 0x6200ull;
                const uint64_t node1 = kGuestBase + (3u << 20) + 0x6280ull;
                const uint64_t node2 = kGuestBase + (3u << 20) + 0x6300ull;
                const uint32_t heap_code[] = {
                    0xB9400808u, // 0:  ldr w8, [x0, #8]
                    0x36180328u, // 1:  tbz w8, #3, +25 (idx 26 -> kEnd)
                    0xB9405809u, // 2:  ldr w9, [x0, #88]
                    0x7100093Fu, // 3:  cmp w9, #2
                    0x540002EBu, // 4:  b.lt +23 (idx 26? 4+23=27 -> wait: fix below!)
                    0xF9403008u, // 5:  ldr x8, [x0, #96]
                    0xD341FD2Bu, // 6:  lsr x11, x9, #1
                    0xD100210Au, // 7:  sub x10, x8, #8
                    0xF86B794Cu, // 8:  ldr x12, [x10, x11, lsl #3]
                    0x531F796Fu, // 9:  lsl w15, w11, #1
                    0x6B0901FFu, // 10: cmp w15, w9
                    0x5400020Cu, // 11: b.gt +16 (idx 27)
                    0x2A0B03EDu, // 12: mov w13, w11
                    0x6B0901FFu, // 13: cmp w15, w9
                    0x5400018Au, // 14: b.ge +12 (idx 26)
                    0x8B2F4D0Eu, // 15: add x14, x8, w15, uxtw #3
                    0xA97FB9D0u, // 16: ldp x16, x14, [x14, #-8]
                    0xB94021CEu, // 17: ldr w14, [x14, #32]
                    0xB9402210u, // 18: ldr w16, [x16, #32]
                    0x6B1001DFu, // 19: cmp w14, w16
                    0x1A8FA5EEu, // 20: cinc w14, w15, lt
                    0xF86ED94Fu, // 21: ldr x15, [x10, w14, sxtw #3]
                    0xB9402191u, // 22: ldr w17, [x12, #32]
                    0xB94021F0u, // 23: ldr w16, [x15, #32]
                    0x6B11021Fu, // 24: cmp w16, w17
                    0x540000CAu, // 25: b.ge +6 (idx 31)
                    0xF82DD94Fu, // 26: str x15, [x10, w13, sxtw #3]
                    0x531F79CFu, // 27: lsl w15, w14, #1
                    0x2A0E03EDu, // 28: mov w13, w14
                    0x6B0901FFu, // 29: cmp w15, w9
                    0x54FFFE0Du, // 30: b.le -16 (idx 14? wait: 30-16=14? 13 is -17!)
                    0xF100056Bu, // 31: subs x11, x11, #1
                    0xF82ED94Cu, // 32: str x12, [x10, w14, sxtw #3]
                    0x54FFFC8Cu, // 33: b.gt -28 (idx 5? 33-25=8)
                    kEnd,        // 34
                };
                // Encode exact branch offsets into a mutable copy of heap_code
                uint32_t hcode[sizeof(heap_code) / 4]{};
                std::memcpy(hcode, heap_code, sizeof(heap_code));
                auto patch_bcond = [&](size_t from, size_t to, uint32_t cond) {
                    const uint32_t imm19 = static_cast<uint32_t>(static_cast<int32_t>(to) - static_cast<int32_t>(from)) & 0x7FFFFu;
                    hcode[from] = 0x54000000u | (imm19 << 5) | (cond & 0xFu);
                };
                auto patch_tbz = [&](size_t from, size_t to, uint32_t bit, uint32_t rt) {
                    const uint32_t imm14 = static_cast<uint32_t>(static_cast<int32_t>(to) - static_cast<int32_t>(from)) & 0x3FFFu;
                    hcode[from] = 0x36000000u | (bit << 19) | (imm14 << 5) | rt;
                };
                patch_tbz(1, 34, 3, 8);
                patch_bcond(4, 34, 0xBu);   // b.lt -> kEnd
                patch_bcond(11, 31, 0xCu);  // b.gt -> subs x11
                patch_bcond(14, 31, 0xAu);  // b.ge -> subs x11 (skip leaf w15==w9)
                patch_bcond(25, 31, 0xAu);  // b.ge -> subs x11
                patch_bcond(30, 13, 0xDu);  // b.le -> idx 13
                patch_bcond(33, 8, 0xCu);   // b.gt -> idx 8
                std::memcpy(t2.fastmem + heap_pc, hcode, sizeof(hcode));
                t2.jit.CompileRegionTier2(heap_pc);
                std::memset(t2.fastmem + heap_obj, 0, 128);
                const uint32_t flags_val = 8u, n_val = 3u;
                std::memcpy(t2.fastmem + heap_obj + 8, &flags_val, 4);
                std::memcpy(t2.fastmem + heap_obj + 88, &n_val, 4);
                std::memcpy(t2.fastmem + heap_obj + 96, &heap_arr, 8);
                const uint64_t ptrs[3] = {node0, node1, node2};
                std::memcpy(t2.fastmem + heap_arr, ptrs, sizeof(ptrs));
                const uint32_t k0 = 30u, k1 = 10u, k2 = 20u;
                std::memcpy(t2.fastmem + node0 + 32, &k0, 4);
                std::memcpy(t2.fastmem + node1 + 32, &k1, 4);
                std::memcpy(t2.fastmem + node2 + 32, &k2, 4);
                CpuState st_heap{};
                t2.jit.InitState(st_heap, 0, heap_pc, kGuestBase + (8u << 20));
                st_heap.x[0] = heap_obj;
                t2.jit.RunUntilHalt(st_heap);
                uint64_t out_ptrs[3]{};
                std::memcpy(out_ptrs, t2.fastmem + heap_arr, sizeof(out_ptrs));
                t2.Expect("t2_heap_root_min", out_ptrs[0], node1, hcode[16]);
                t2.Expect("t2_heap_left_old", out_ptrs[1], node0, hcode[26]);
                t2.Expect("t2_heap_right", out_ptrs[2], node2, hcode[16]);

                // (3) SHL-imm (0x4F2154A5) in a loop must not corrupt borrowed X19/V0
                const uint64_t shl_pc = kGuestBase + (4u << 20) + 0x6400ull;
                const uint32_t shl_code[] = {
                    0xD2800084u, // mov x4, #4
                    // loop hdr (idx 1):
                    0x4F2154A5u, // shl v5.4s, v5.4s, #1 (calls MariachiiSimdShiftImm!)
                    0xF1000484u, // subs x4, x4, #1
                    0x54FFFFC1u, // b.ne -2 (idx 1)
                    kEnd,
                };
                std::memcpy(t2.fastmem + shl_pc, shl_code, sizeof(shl_code));
                t2.jit.CompileRegionTier2(shl_pc);
                CpuState st_shl{};
                t2.jit.InitState(st_shl, 0, shl_pc, kGuestBase + (8u << 20));
                st_shl.x[19] = 0x123456789ABCDEF0ull;
                const uint32_t v0_init[4] = {11u, 22u, 33u, 44u};
                const uint32_t v5_init[4] = {1u, 2u, 3u, 4u};
                std::memcpy(&st_shl.v[0][0], v0_init, 16);
                std::memcpy(&st_shl.v[5][0], v5_init, 16);
                t2.jit.RunUntilHalt(st_shl);
                uint32_t v0_out[4]{}, v5_out[4]{};
                std::memcpy(v0_out, &st_shl.v[0][0], 16);
                std::memcpy(v5_out, &st_shl.v[5][0], 16);
                t2.Expect("t2_shl_x19_intact", st_shl.x[19], 0x123456789ABCDEF0ull, shl_code[1]);
                t2.Expect("t2_shl_v0_intact", v0_out[0], 11u, shl_code[1]);
                t2.Expect("t2_shl_v5_res0", v5_out[0], 16u, shl_code[1]);
                t2.Expect("t2_shl_v5_res3", v5_out[3], 64u, shl_code[1]);

                // (4) Internal BL target inside Tier-2 region
                const uint64_t ibl_pc = kGuestBase + (4u << 20) + 0x6600ull;
                const uint32_t ibl_code[] = {
                    0xD280028Au, // 0: mov x10, #20
                    0x94000003u, // 1: bl +3 (idx 4)
                    0xD2800C8Au, // 2: mov x10, #100 -> add x10, x10, x11 (0x8B0B014Au)
                    kEnd,        // 3: kEnd
                    0x9100054Bu, // 4: add x11, x10, #1
                    0xD65F03C0u, // 5: ret
                };
                uint32_t ibl_patched[6]{};
                std::memcpy(ibl_patched, ibl_code, sizeof(ibl_code));
                ibl_patched[2] = 0x8B0B014Au; // add x10, x10, x11
                std::memcpy(t2.fastmem + ibl_pc, ibl_patched, sizeof(ibl_patched));
                t2.jit.CompileRegionTier2(ibl_pc);
                CpuState st_ibl{};
                t2.jit.InitState(st_ibl, 0, ibl_pc, kGuestBase + (8u << 20));
                t2.jit.RunUntilHalt(st_ibl);
                t2.Expect("t2_internal_bl_x10", st_ibl.x[10], 41ull, ibl_patched[2]);

                // (5) Tier-2 NEON BorrowScope with 28i LD1 single-lane + 28h INS element + V17..V26 borrowing V0..V7
                {
                    const uint64_t neon_pc = kGuestBase + (4u << 20) + 0x6800ull;
                    const uint64_t src_buf = kGuestBase + (5u << 20) + 0x2000ull;
                    const uint64_t dst_buf = kGuestBase + (5u << 20) + 0x2400ull;
                    // x0=src, x1=dst, x4=4, v17=(2,2,2,2), v19=(10,20,30,40), v21=(1,1,1,0), v26=(0,0,0,0)
                    const uint32_t bcode[] = {
                        0xD2800084u, // 0: mov x4, #4
                        0xFC408408u, // 1: ldr d8, [x0], #8
                        0x4D408008u, // 2: ld1 {v8.s}[2], [x0]
                        0x6E28DE29u, // 3: fmul v9.4s, v17.4s, v8.4s
                        0x6E1C0675u, // 4: mov v21.s[3], v19.s[0]
                        0x4E29D75Au, // 5: fadd v26.4s, v26.4s, v9.4s
                        0x4E35D75Au, // 6: fadd v26.4s, v26.4s, v21.4s
                        0x91002000u, // 7: add x0, x0, #8
                        0xF1000484u, // 8: subs x4, x4, #1
                        0x54FFFF01u, // 9: b.ne -8 (idx 1)
                        0x3D80003Au, // 10: str q26, [x1]
                        kEnd,
                    };
                    float sdata[16]{};
                    for (int i = 0; i < 4; ++i) {
                        sdata[i * 4 + 0] = 1.0f + float(i);
                        sdata[i * 4 + 1] = 2.0f + float(i);
                        sdata[i * 4 + 2] = 3.0f + float(i);
                        sdata[i * 4 + 3] = 0.0f;
                    }
                    std::memcpy(t2.fastmem + src_buf, sdata, sizeof(sdata));
                    std::memset(t2.fastmem + dst_buf, 0, 16);
                    std::memcpy(t2.fastmem + neon_pc, bcode, sizeof(bcode));
                    t2.jit.CompileRegionTier2(neon_pc);
                    CpuState st_n{};
                    t2.jit.InitState(st_n, 0, neon_pc, kGuestBase + (8u << 20));
                    st_n.x[0] = src_buf;
                    st_n.x[1] = dst_buf;
                    const float f_v0[4]  = {99.0f, 98.0f, 97.0f, 96.0f};
                    const float f_v17[4] = {2.0f, 2.0f, 2.0f, 2.0f};
                    const float f_v19[4] = {10.0f, 20.0f, 30.0f, 40.0f};
                    const float f_v21[4] = {1.0f, 1.0f, 1.0f, 0.0f};
                    const float f_v26[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    std::memcpy(&st_n.v[0][0],  f_v0,  16);
                    std::memcpy(&st_n.v[17][0], f_v17, 16);
                    std::memcpy(&st_n.v[19][0], f_v19, 16);
                    std::memcpy(&st_n.v[21][0], f_v21, 16);
                    std::memcpy(&st_n.v[26][0], f_v26, 16);
                    t2.jit.RunUntilHalt(st_n);
                    float out_v26[4]{}, out_v0[4]{};
                    std::memcpy(out_v26, t2.fastmem + dst_buf, 16);
                    std::memcpy(out_v0, &st_n.v[0][0], 16);
                    // lane 0: sum(2*(1+i)+1, i=0..3) = 2*(1+2+3+4) + 4 = 24
                    // lane 1: sum(2*(2+i)+1, i=0..3) = 2*(2+3+4+5) + 4 = 32
                    // lane 2: sum(2*(3+i)+1, i=0..3) = 2*(3+4+5+6) + 4 = 40
                    // lane 3: sum(2*0 + 10,  i=0..3) = 40
                    t2.Expect("t2_neon_borrow_v0_preserved", static_cast<uint32_t>(out_v0[0]), 99u, bcode[2]);
                    t2.Expect("t2_neon_borrow_l0", static_cast<uint32_t>(out_v26[0]), 24u, bcode[2]);
                    t2.Expect("t2_neon_borrow_l1", static_cast<uint32_t>(out_v26[1]), 32u, bcode[3]);
                    t2.Expect("t2_neon_borrow_l2", static_cast<uint32_t>(out_v26[2]), 40u, bcode[2]);
                    t2.Expect("t2_neon_borrow_l3", static_cast<uint32_t>(out_v26[3]), 40u, bcode[4]);
                }
            }

            // Merge failures/checks from t2 harness
            h.checks += t2.checks;
            h.failures += t2.failures;
            munmap(t2.map, 16u << 20);
        }
        hcfg.StageRestoreBaseline();
        hcfg.CommitAtFrameBoundary(103);
    }

    // Native video-codec NEON lowerings: SHADD/UHADD/SRHADD/URHADD/SHSUB/UHSUB (B/H/S),
    // SQSHRN/SQRSHRN/SQSHRUN/SQRSHRUN/UQSHRN/UQRSHRN + UQXTN (+ exact FPSR.QC),
    // SSHR .16B, SRSRA/URSRA, ADDHN/RADDHN/SUBHN/RSUBHN, SABDL/UABDL/SABAL/UABAL, LD2/ST2 B/H.
    {
        auto set_v = [](CpuState& st, unsigned r, uint64_t lo, uint64_t hi) {
            st.v[r][0] = lo;
            st.v[r][1] = hi;
        };
        auto enc_3same = [](bool q, bool u, uint32_t sz, uint32_t rm, uint32_t opc, uint32_t rn, uint32_t rd) -> uint32_t {
            return (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) | 0x0E200400u |
                   (sz << 22) | (rm << 16) | (opc << 11) | (rn << 5) | rd;
        };
        // 1) Halving add/sub B/H/S (includes exact 4e610412 SHADD.8H and 6e210410 UHADD.16B)
        {
            const uint8_t a8[16] = {0, 1, 0x7F, 0x80, 0xFF, 0xFE, 0x55, 0xAA, 0x80, 0x7F, 0x00, 0xFF, 10, 200, 127, 128};
            const uint8_t b8[16] = {0, 1, 0x7F, 0x80, 0xFF, 0x01, 0xAA, 0x55, 0x7F, 0x80, 0xFF, 0x00, 200, 10, 128, 127};
            uint64_t alo = 0, ahi = 0, blo = 0, bhi = 0;
            std::memcpy(&alo, a8, 8); std::memcpy(&ahi, a8 + 8, 8);
            std::memcpy(&blo, b8, 8); std::memcpy(&bhi, b8 + 8, 8);
            for (uint32_t opc : {0x00u, 0x02u, 0x04u}) {
                for (int u = 0; u <= 1; ++u) {
                    const uint32_t insn = enc_3same(true, u != 0, 0u, 1u, opc, 0u, 16u);
                    CpuState st{};
                    set_v(st, 0, alo, ahi);
                    set_v(st, 1, blo, bhi);
                    h.Run({insn}, st);
                    uint8_t got[16]{};
                    std::memcpy(got, st.v[16], 16);
                    for (int i = 0; i < 16; ++i) {
                        int32_t av = u ? static_cast<int32_t>(a8[i]) : static_cast<int32_t>(static_cast<int8_t>(a8[i]));
                        int32_t bv = u ? static_cast<int32_t>(b8[i]) : static_cast<int32_t>(static_cast<int8_t>(b8[i]));
                        int32_t r = (opc == 0x00u) ? ((av + bv) >> 1)
                                  : (opc == 0x02u) ? ((av + bv + 1) >> 1)
                                                   : ((av - bv) >> 1);
                        h.Expect("hadd_b", got[i], static_cast<uint8_t>(r), insn);
                    }
                }
            }
            const uint16_t a16[8] = {0, 1, 0x7FFF, 0x8000, 0xFFFF, 0x1234, 0x8001, 0x7FFE};
            const uint16_t b16[8] = {0, 1, 0x7FFF, 0x8000, 0xFFFF, 0xEDCB, 0x7FFF, 0x8000};
            std::memcpy(&alo, a16, 8); std::memcpy(&ahi, a16 + 4, 8);
            std::memcpy(&blo, b16, 8); std::memcpy(&bhi, b16 + 4, 8);
            for (uint32_t opc : {0x00u, 0x02u, 0x04u}) {
                for (int u = 0; u <= 1; ++u) {
                    const uint32_t insn = enc_3same(true, u != 0, 1u, 1u, opc, 0u, 18u);
                    CpuState st{};
                    set_v(st, 0, alo, ahi);
                    set_v(st, 1, blo, bhi);
                    h.Run({insn}, st);
                    uint16_t got[8]{};
                    std::memcpy(got, st.v[18], 16);
                    for (int i = 0; i < 8; ++i) {
                        int32_t av = u ? static_cast<int32_t>(a16[i]) : static_cast<int32_t>(static_cast<int16_t>(a16[i]));
                        int32_t bv = u ? static_cast<int32_t>(b16[i]) : static_cast<int32_t>(static_cast<int16_t>(b16[i]));
                        int32_t r = (opc == 0x00u) ? ((av + bv) >> 1)
                                  : (opc == 0x02u) ? ((av + bv + 1) >> 1)
                                                   : ((av - bv) >> 1);
                        h.Expect("hadd_h", got[i], static_cast<uint16_t>(r), insn);
                    }
                }
            }
            const uint32_t a32[4] = {0u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu};
            const uint32_t b32[4] = {1u, 0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu};
            std::memcpy(&alo, a32, 8); std::memcpy(&ahi, a32 + 2, 8);
            std::memcpy(&blo, b32, 8); std::memcpy(&bhi, b32 + 2, 8);
            for (uint32_t opc : {0x00u, 0x02u, 0x04u}) {
                for (int u = 0; u <= 1; ++u) {
                    const uint32_t insn = enc_3same(true, u != 0, 2u, 1u, opc, 0u, 2u);
                    CpuState st{};
                    set_v(st, 0, alo, ahi);
                    set_v(st, 1, blo, bhi);
                    h.Run({insn}, st);
                    uint32_t got[4]{};
                    std::memcpy(got, st.v[2], 16);
                    for (int i = 0; i < 4; ++i) {
                        int64_t av = u ? static_cast<int64_t>(a32[i]) : static_cast<int64_t>(static_cast<int32_t>(a32[i]));
                        int64_t bv = u ? static_cast<int64_t>(b32[i]) : static_cast<int64_t>(static_cast<int32_t>(b32[i]));
                        int64_t r = (opc == 0x00u) ? ((av + bv) >> 1)
                                  : (opc == 0x02u) ? ((av + bv + 1) >> 1)
                                                   : ((av - bv) >> 1);
                        h.Expect("hadd_s", got[i], static_cast<uint32_t>(r), insn);
                    }
                }
            }
        }
        // 2) UQRSHRN / SQRSHRUN / SQRSHRN (8H->8B, rsh=1, incl. 0x8000 unsigned overflow trap + FPSR.QC)
        {
            const uint16_t src16[8] = {0x0000u, 0x0001u, 0x01FEu, 0x01FFu, 0x8000u, 0xFFFFu, 0xFF00u, 0x00FEu};
            uint64_t slo = 0, shi = 0;
            std::memcpy(&slo, src16, 8); std::memcpy(&shi, src16 + 4, 8);
            // UQRSHRN v2.8b, v0.8h, #1: Q=0 U=1 immh=1 immb=7 opc=0x13 rn=0 rd=2 -> 0x2F0F9C02
            CpuState st{};
            set_v(st, 0, slo, shi);
            h.Run({0x2F0F9C02u}, st);
            uint8_t got[16]{};
            std::memcpy(got, st.v[2], 16);
            const uint8_t want_uqr[8] = {0, 1, 255, 255, 255, 255, 255, 127};
            for (int i = 0; i < 8; ++i) h.Expect("uqrshrn_b", got[i], want_uqr[i], 0x2F0F9C02u);
            h.Expect("uqrshrn_qc", (st.fpsr >> 27) & 1u, 1u, 0x2F0F9C02u);
            // SQRSHRUN v2.8b, v0.8h, #1: Q=0 U=1 immh=1 immb=7 opc=0x11 rn=0 rd=2 -> 0x2F0F8C02
            CpuState st2{};
            set_v(st2, 0, slo, shi);
            h.Run({0x2F0F8C02u}, st2);
            std::memcpy(got, st2.v[2], 16);
            const uint8_t want_sqr[8] = {0, 1, 255, 255, 0, 0, 0, 127};
            for (int i = 0; i < 8; ++i) h.Expect("sqrshrun_b", got[i], want_sqr[i], 0x2F0F8C02u);
            h.Expect("sqrshrun_qc", (st2.fpsr >> 27) & 1u, 1u, 0x2F0F8C02u);
            // UQXTN v2.8b, v0.8h: Q=0 U=1 sz=0 opc=0x14 rn=0 rd=2 -> 0x2E214802
            CpuState st3{};
            set_v(st3, 0, slo, shi);
            h.Run({0x2E214802u}, st3);
            std::memcpy(got, st3.v[2], 16);
            const uint8_t want_uqx[8] = {0, 1, 255, 255, 255, 255, 255, 254};
            for (int i = 0; i < 8; ++i) h.Expect("uqxtn_b", got[i], want_uqx[i], 0x2E214802u);
            h.Expect("uqxtn_qc", (st3.fpsr >> 27) & 1u, 1u, 0x2E214802u);
        }
        // 3) SSHR.16B, URSRA.8H, RADDHN.8B, UABDL.8H, LD2/ST2.16B
        {
            // SSHR v2.16b, v0.16b, #2: Q=1 U=0 immh=1 immb=6 opc=0x00 rn=0 rd=2 -> 0x4F0E0402
            CpuState st{};
            set_v(st, 0, 0x80F07F040081FFFCull, 0x0102030480818283ull);
            h.Run({0x4F0E0402u}, st);
            uint8_t got[16]{};
            std::memcpy(got, st.v[2], 16);
            h.Expect("sshr_b0", got[0], static_cast<uint8_t>(static_cast<int8_t>(0xFC) >> 2), 0x4F0E0402u);
            h.Expect("sshr_b7", got[7], static_cast<uint8_t>(static_cast<int8_t>(0x80) >> 2), 0x4F0E0402u);
            // LD2 {v2.16b, v3.16b}, [x0] (0x4C408002) + ST2 {v2.16b, v3.16b}, [x1] (0x4C008022)
            const uint64_t src_addr = kGuestBase + 0x50000ull;
            const uint64_t dst_addr = kGuestBase + 0x50100ull;
            for (int i = 0; i < 32; ++i) h.fastmem[src_addr + i] = static_cast<uint8_t>(i);
            CpuState st_ld{};
            st_ld.x[0] = src_addr;
            st_ld.x[1] = dst_addr;
            h.Run({0x4C408002u, 0x4C008022u}, st_ld);
            uint8_t ev[16]{}, od[16]{};
            std::memcpy(ev, st_ld.v[2], 16);
            std::memcpy(od, st_ld.v[3], 16);
            for (int i = 0; i < 16; ++i) {
                h.Expect("ld2_b_ev", ev[i], static_cast<uint8_t>(i * 2), 0x4C408002u);
                h.Expect("ld2_b_od", od[i], static_cast<uint8_t>(i * 2 + 1), 0x4C408002u);
            }
            for (int i = 0; i < 32; ++i) {
                h.Expect("st2_b_rt", h.fastmem[dst_addr + i], static_cast<uint8_t>(i), 0x4C008022u);
            }
        }
        // 4) Upgrade 3D: Tier-2 BorrowScope with SCVTF/FABS/FNEG/FCSEL/FMOV + CAS dirty-page skip on failure
        {
            const uint64_t t2_pc = kGuestBase + 0x5E400ull;
            // Loop over x0 iterations:
            //   scvtf s18, w0           (0x1E220012)
            //   fneg  s19, s18          (0x1E214253)
            //   fabs  s20, s19          (0x1E20C274)
            //   fcmp  s20, s18          (0x1E322280)
            //   fcsel s21, s20, s19, eq (0x1E330E95)
            //   fadd  s22, s22, s21     (0x1E352AD6)
            //   fmov  w4, s22           (0x1E2602C4)
            //   fmov  s22, w4           (0x1E270096)
            //   subs  x0, x0, #1        (0xF1000400)
            //   b.ne  loop              (0x54FFFEE1 -> -9 insns = -36 bytes)
            //   svc   #0                (kEnd)
            const uint32_t t2_loop[] = {
                0x1E220012u, 0x1E214253u, 0x1E20C274u, 0x1E322280u, 0x1E330E95u,
                0x1E352AD6u, 0x1E2602C4u, 0x1E270096u, 0xF1000400u, 0x54FFFEE1u,
                kEnd,
            };
            std::memcpy(h.fastmem + t2_pc, t2_loop, sizeof(t2_loop));
            h.jit.CompileRegionTier2(t2_pc);
            CpuState st{};
            h.jit.InitState(st, 0, t2_pc, kGuestBase + (8u << 20));
            st.x[0] = 10ull;
            st.v[22][0] = 0ull;
            h.jit.RunUntilHalt(st);
            // sum(1..10) = 55.0f = 0x425C0000
            h.Expect("t2_borrow_fcsel_fmov_sum", st.v[22][0], 0x425C0000ull, t2_loop[4]);

            // Fix 11O: Tier-2 borrow across FCVTZS + 2-hop unconditional B in AreFlagsDeadAt (FCMP+B.cond fusion)
            // Loop clamps float32 inputs in [x1] to [s1=-32768.0f, s4=32767.0f], converts via FCVTZS, stores s16 to [x2]:
            //   0: ldr   s3, [x1], #4      (0xBC404423)
            //   1: fcmp  s3, s4            (0x1E242060)
            //   2: b.lt  +2 (insn 4)       (0x5400004B)
            //   3: fmov  s3, s4            (0x1E204083)
            //   4: fcmp  s3, s1            (0x1E212060)
            //   5: b.gt  +2 (insn 7)       (0x5400004C)
            //   6: fmov  s3, s1            (0x1E204023)
            //   7: fcvtzs w18, s3          (0x1E380072)
            //   8: strh  w18, [x2], #2     (0x78002452)
            //   9: subs  x0, x0, #1        (0xF1000400)
            //  10: b.eq  +2 (insn 12)      (0x54000040)
            //  11: b     -11 (insn 0)      (0x17FFFFF5)
            //  12: svc   #0                (kEnd)
            const uint64_t dsp_pc = kGuestBase + 0x5E200ull;
            const uint64_t dsp_in = kGuestBase + 0x5E400ull;
            const uint64_t dsp_out = kGuestBase + 0x5E500ull;
            const uint32_t dsp_loop[] = {
                0xBC404423u, 0x1E242060u, 0x5400004Bu, 0x1E204083u,
                0x1E212060u, 0x5400004Cu, 0x1E204023u, 0x1E380072u,
                0x78002452u, 0xF1000400u, 0x54000040u, 0x17FFFFF5u,
                kEnd,
            };
            const float in_samples[6] = {0.0f, 1234.9f, -5678.7f, 99999.0f, -99999.0f, -0.5f};
            const int16_t exp_samples[6] = {0, 1234, -5678, 32767, -32768, 0};
            std::memcpy(h.fastmem + dsp_pc, dsp_loop, sizeof(dsp_loop));
            std::memcpy(h.fastmem + dsp_in, in_samples, sizeof(in_samples));
            std::memset(h.fastmem + dsp_out, 0, sizeof(exp_samples));
            h.jit.CompileRegionTier2(dsp_pc);
            CpuState dst{};
            h.jit.InitState(dst, 0, dsp_pc, kGuestBase + (8u << 20));
            dst.x[0] = 6ull;
            dst.x[1] = dsp_in;
            dst.x[2] = dsp_out;
            const float lo_c = -32768.0f, hi_c = 32767.0f;
            std::memcpy(&dst.v[1][0], &lo_c, 4);
            std::memcpy(&dst.v[4][0], &hi_c, 4);
            h.jit.RunUntilHalt(dst);
            int16_t got_samples[6]{};
            std::memcpy(got_samples, h.fastmem + dsp_out, sizeof(got_samples));
            for (int si = 0; si < 6; ++si) {
                h.Expect("t2_fcvtzs_clamp_loop", static_cast<uint64_t>(static_cast<uint16_t>(got_samples[si])),
                         static_cast<uint64_t>(static_cast<uint16_t>(exp_samples[si])), dsp_loop[7]);
            }

            {
                constexpr uint64_t kSentX19 = 0x1122334455667788ull;
                constexpr uint64_t kSentX29 = 0x5151515151515151ull;
                constexpr uint64_t kSentX8 = 0x8877665544332211ull;
                constexpr uint64_t kSentSp = kGuestBase + (8u << 20) - 0x40ull;
                // Companion Tier-2 helper check: MSR FPSR / SCVTF / AdvSIMD FRECPS(0*inf -> MariachiiSimd3SameFp) / MRS FPSR
                const uint64_t b50_sys_pc = kGuestBase + 0x5EF00ull;
                const uint32_t b50_sys_code[] = {
                    0xD51B442Au, // 0: msr    fpsr, x10       (clear FPSR)
                    0x1E2201E6u, // 1: scvtf  s6, w15         (exact_fp -> MariachiiExactScalarFp)
                    0x1E3800AFu, // 2: fcvtzs w15, s5         (NaN -> IOC + MariachiiScalarFpToInt)
                    0x4E2DFCECu, // 3: frecps v12.4s, v7.4s, v13.4s (0*inf -> MariachiiSimd3SameFp slow path!)
                    0xD53B442Bu, // 4: mrs    x11, fpsr       (MariachiiReadFpsr)
                    kEnd,
                };
                std::memcpy(h.fastmem + b50_sys_pc, b50_sys_code, sizeof(b50_sys_code));
                h.jit.CompileRegionTier2(b50_sys_pc);
                CpuState sst{};
                h.jit.InitState(sst, 0, b50_sys_pc, kSentSp);
                sst.x[8] = kSentX8;
                sst.x[10] = 0ull;
                sst.x[15] = 123ull;
                sst.x[19] = kSentX19;
                sst.x[29] = kSentX29;
                const uint32_t qnan_bits = 0x7FC00000u;
                std::memcpy(&sst.v[5][0], &qnan_bits, 4u);
                const uint32_t v7_f[4]  = {0x00000000u, 0x3F800000u, 0x40000000u, 0x7F800000u}; // {0, 1, 2, +inf}
                const uint32_t v13_f[4] = {0x7F800000u, 0x3F800000u, 0x3F000000u, 0x00000000u}; // {+inf, 1, 0.5, 0}
                std::memcpy(&sst.v[7][0], v7_f, 16u);
                std::memcpy(&sst.v[13][0], v13_f, 16u);
                h.jit.RunUntilHalt(sst);
                uint32_t frecps_out[4]{};
                std::memcpy(frecps_out, &sst.v[12][0], 16u);
                // ARMv8 FRECPS(0.0, +inf) = 2.0f (0x40000000), FRECPS(1.0, 1.0) = 1.0f (0x3F800000),
                // FRECPS(2.0, 0.5) = 1.0f (0x3F800000), FRECPS(+inf, 0.0) = 2.0f (0x40000000).
                h.Expect("ai0050_sys_fcvtzs_nan", sst.x[15], 0ull, b50_sys_code[2]);
                h.Expect("ai0050_sys_frecps_0", frecps_out[0], 0x40000000u, b50_sys_code[3]);
                h.Expect("ai0050_sys_frecps_1", frecps_out[1], 0x3F800000u, b50_sys_code[3]);
                h.Expect("ai0050_sys_frecps_3", frecps_out[3], 0x40000000u, b50_sys_code[3]);
                h.Expect("ai0050_sys_fpsr_ioc", sst.x[11] & 1ull, 1ull, b50_sys_code[4]);
                h.Expect("ai0050_sys_x19_intact", sst.x[19], kSentX19, b50_sys_code[4]);
                h.Expect("ai0050_sys_x29_intact", sst.x[29], kSentX29, b50_sys_code[4]);
                h.Expect("ai0050_sys_x8_intact",  sst.x[8],  kSentX8,  b50_sys_code[4]);
                h.Expect("ai0050_sys_sp_intact",  sst.sp,    kSentSp,  b50_sys_code[4]);
            }

            // CAS dirty-page skip on failure vs mark on success
            const uint64_t cas_va = kGuestBase + 0x5E800ull;
            uint32_t init_v = 0x12345678u;
            std::memcpy(h.fastmem + cas_va, &init_v, 4u);
            std::vector<uint8_t> dirty_tbl(1u << 23, 0u);
            const uint64_t cas_pc = kGuestBase + 0x5E600ull;
            // cas w1, w2, [x0] -> 0x88A17C02; svc #0
            const uint32_t cas_prog[] = {0x88A17C02u, kEnd};
            std::memcpy(h.fastmem + cas_pc, cas_prog, sizeof(cas_prog));
            A64Jit cjit;
            cjit.Init(h.fastmem, 4u << 20);
            cjit.SetDirtyPageTable(dirty_tbl.data());
            CpuState cst{};
            cjit.InitState(cst, 0, cas_pc, kGuestBase + (8u << 20));
            cst.dirty_pages = dirty_tbl.data();
            cst.x[0] = cas_va;
            cst.x[1] = 0xDEADBEEFu; // mismatch -> CAS fails
            cst.x[2] = 0x99999999u;
            cjit.RunUntilHalt(cst);
            const size_t dp_idx = static_cast<size_t>(
                (cas_va >> mariachii::cpu::kDirtyPageShift) & (mariachii::cpu::kDirtyPageEntries - 1u));
            h.Expect("cas_fail_old_val", cst.x[1], 0x12345678ull, cas_prog[0]);
            h.Expect("cas_fail_no_dirty", dirty_tbl[dp_idx], 0ull, cas_prog[0]);
            // Now retry with matching expected value -> CAS succeeds and marks dirty page!
            cst.pc = cas_pc;
            cst.x[1] = 0x12345678u;
            cst.x[2] = 0xCAFEBABEu;
            cjit.RunUntilHalt(cst);
            uint32_t new_v = 0u;
            std::memcpy(&new_v, h.fastmem + cas_va, 4u);
            h.Expect("cas_ok_mem_val", new_v, 0xCAFEBABEull, cas_prog[0]);
            h.Expect("cas_ok_dirty_set", dirty_tbl[dp_idx], 1ull, cas_prog[0]);
            cjit.Shutdown();

            // Wave 12C: 6-thread concurrent cold Tier-1 + non-blocking async background Tier-2 worker test
            {
                using mariachii::hot::GlobalHotConfig;
                auto& hcfg = GlobalHotConfig();
                std::string herr;
                hcfg.StageTransaction({{"jit_tier2_enable", "1"}, {"jit_tier2_threshold", "16"}}, &herr);
                hcfg.CommitAtFrameBoundary(200);

                A64Jit bjit;
                if (bjit.Init(h.fastmem, 16u << 20)) {
                    bjit.StartTier2Worker();
                    constexpr uint32_t kNumFuncs = 12u;
                    const uint64_t fbase = kGuestBase + 0x70000ull;
                    // Each function loops x1 times adding (func_id + 1) into x0, then svc #0.
                    for (uint32_t fi = 0u; fi < kNumFuncs; ++fi) {
                        const uint32_t imm = (fi + 1u) & 0xFFFu;
                        const uint32_t fn_code[] = {
                            0x91000000u | (imm << 10), // add x0, x0, #(fi+1)
                            0xF1000421u,               // subs x1, x1, #1
                            0x54FFFFC1u,               // b.ne -2
                            kEnd,
                        };
                        std::memcpy(h.fastmem + fbase + fi * 0x100ull, fn_code, sizeof(fn_code));
                    }
                    std::atomic<uint32_t> thread_errs{0u};
                    std::thread workers[6];
                    for (uint32_t tid = 0u; tid < 6u; ++tid) {
                        workers[tid] = std::thread([&, tid]() {
                            for (uint32_t iter = 0u; iter < 64u; ++iter) {
                                const uint32_t fi = (tid * 2u + (iter & 1u)) % kNumFuncs;
                                const uint64_t fpc = fbase + fi * 0x100ull;
                                CpuState st{};
                                bjit.InitState(st, tid, fpc, kGuestBase + (8u << 20) - tid * 0x10000ull);
                                st.x[0] = 0ull;
                                st.x[1] = 200ull;
                                bjit.RunUntilHalt(st);
                                if (st.x[0] != 200ull * static_cast<uint64_t>(fi + 1u)) {
                                    thread_errs.fetch_add(1u, std::memory_order_relaxed);
                                }
                            }
                        });
                    }
                    for (auto& w : workers) w.join();
                    // Wait briefly (<= 200 ms) for background Tier-2 worker to publish >= 1 hot region.
                    for (int wait = 0; wait < 200 && bjit.Tier2RegionCount() == 0u; ++wait) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    h.Expect("t2_async_6thread_errs", thread_errs.load(), 0ull, 0u);
                    h.Expect("t2_async_promoted", bjit.Tier2RegionCount() >= 1u ? 1ull : 0ull, 1ull, 0u);
                    bjit.StopTier2Worker();
                    bjit.Shutdown();
                }
            }
        }
    }
    // Verify JitMemory::Reserve() rejects overflowing requests without corrupting UsedBytes().
    {
        mariachii::cpu::JitMemory jm;
        const bool ok = jm.Init(2u * 1024u * 1024u);
        h.Expect("jit_mem_ovf_init", ok ? 1ull : 0ull, 1ull, 0u);
        if (ok) {
            const mariachii::cpu::JitSlice a = jm.Reserve(1536u * 1024u);
            h.Expect("jit_mem_ovf_a_ok", a.rw != nullptr ? 1ull : 0ull, 1ull, 0u);
            const mariachii::cpu::JitSlice b = jm.Reserve(1024u * 1024u); // exceeds 2 MiB
            h.Expect("jit_mem_ovf_b_null", b.rw == nullptr ? 1ull : 0ull, 1ull, 0u);
            h.Expect("jit_mem_ovf_used_bounded", jm.UsedBytes() <= jm.TotalBytes() ? 1ull : 0ull, 1ull, 0u);
            const mariachii::cpu::JitSlice c = jm.Reserve(256u * 1024u); // still fits cleanly!
            h.Expect("jit_mem_ovf_c_ok", c.rw != nullptr ? 1ull : 0ull, 1ull, 0u);
            h.Expect("jit_mem_ovf_final_bounded", jm.UsedBytes() <= jm.TotalBytes() ? 1ull : 0ull, 1ull, 0u);
            jm.Shutdown();
        }
    }
    // Phase 8C: Verify EmitHelperCall preserves borrowed GPRs, borrowed V regs, and guest NZCV.
    {
        CpuState st{};
        // Warm up Tier-2 loop containing repeated GPR/V accesses, CMP, MRS FPSR (helper call), and CSEL.
        // Note: Harness::Run only preserves x0..x3 and v0..v31, so seed x20/x5/x6 from [x3].
        const uint64_t seed_va = kGuestBase + (4u << 20);
        auto* seed = reinterpret_cast<uint64_t*>(h.fastmem + seed_va);
        seed[0] = 100ull;                  // x20
        seed[1] = 0x1122334455667788ull;   // x5
        seed[2] = 0x99AABBCCDDEEFF00ull;   // x6
        const uint32_t kLdrX20 = 0xF9400074u;     // ldr x20, [x3, #0]
        const uint32_t kLdrX5 = 0xF9400465u;      // ldr x5, [x3, #8]
        const uint32_t kLdrX6 = 0xF9400866u;      // ldr x6, [x3, #16]
        const uint32_t kCmpX1X2 = 0xEB02003Fu;    // cmp x1, x2 (sets Z=1 when equal)
        const uint32_t kMrsFpsrX4 = 0xD53B4424u;  // mrs x4, fpsr (triggers EmitHelperCall)
        const uint32_t kCselEq = 0x9A8600A7u;     // csel x7, x5, x6, eq (reads preserved NZCV)
        const uint32_t kAddV16 = 0x4EA18610u;     // add v16.4s, v16.4s, v1.4s (borrowed V reg)
        const uint32_t kAddX20 = 0x8B010294u;     // add x20, x20, x1 (borrowed GPR)
        const uint32_t kSubX0 = 0xF1000400u;      // subs x0, x0, #1
        const uint32_t kBneBack = 0x54FFFF41u;    // b.ne -24 (back 6 insns to kAddX20)
        st.x[0] = 64u;
        st.x[1] = 42u;
        st.x[2] = 42u;
        st.x[3] = seed_va;
        st.v[1][0] = 0x0000000200000001ull;
        st.v[1][1] = 0x0000000400000003ull;
        st.v[16][0] = 0x0000002000000010ull;
        st.v[16][1] = 0x0000004000000030ull;
        h.Run({
            kLdrX20,
            kLdrX5,
            kLdrX6,
            kAddX20,
            kAddV16,
            kCmpX1X2,
            kMrsFpsrX4,
            kCselEq,
            kSubX0,
            kBneBack,
        }, st);
        h.Expect("p8c_x20", st.x[20], 100ull + 64ull * 42ull, kAddX20);
        h.Expect("p8c_nzcv_csel_eq", st.x[7], 0x1122334455667788ull, kCselEq);
        h.Expect("p8c_v16_lo", st.v[16][0], 0x0000002000000010ull + 64ull * 0x0000000200000001ull, kAddV16);
        h.Expect("p8c_v16_hi", st.v[16][1], 0x0000004000000030ull + 64ull * 0x0000000400000003ull, kAddV16);
        // Verify NE path as well
        st = {};
        st.x[0] = 16u;
        st.x[1] = 42u;
        st.x[2] = 99u;
        st.x[3] = seed_va;
        h.Run({
            kLdrX20,
            kLdrX5,
            kLdrX6,
            kAddX20,
            kAddV16,
            kCmpX1X2,
            kMrsFpsrX4,
            kCselEq,
            kSubX0,
            kBneBack,
        }, st);
        h.Expect("p8c_nzcv_csel_ne", st.x[7], 0x99AABBCCDDEEFF00ull, kCselEq);
    }

    // Independent hardcoded IEEE-754 reference vectors for NEON FMLA/FMLS (not computed via fp_exact::FpMulAdd).
    {
        constexpr uint32_t kFmla4S = 0x4E22CC20u; // fmla v0.4s, v1.4s, v2.4s
        constexpr uint32_t kFmls4S = 0x4EA2CC20u; // fmls v0.4s, v1.4s, v2.4s
        constexpr uint32_t kFmla2D = 0x4E62CC20u; // fmla v0.2d, v1.2d, v2.2d
        A64Jit ejit;
        ejit.NoteFpsrObserved();
        ejit.EnableFpcrExactMode();
        if (!ejit.Init(h.fastmem, 2u << 20)) {
            h.Fail("neon_fma_ejit_init", 0, 1, kFmla4S);
            return 1u;
        }
        uint64_t epc = kGuestBase + 0x180000ull;
        auto run_fma_vec = [&](uint32_t insn, const CpuState& init, bool exact_mode, const char* tag,
                               uint64_t want_lo, uint64_t want_hi, bool check_nan_only = false) {
            CpuState st = init;
            if (exact_mode) {
                const uint32_t prog[2] = {insn, kEnd};
                std::memcpy(h.fastmem + epc, prog, sizeof(prog));
                uint64_t saved_v[4][2];
                std::memcpy(saved_v, st.v, sizeof(saved_v));
                const uint32_t saved_fpcr = st.fpcr;
                const uint32_t saved_mxcsr = st.guest_mxcsr;
                ejit.InitState(st, 0, epc, kGuestBase + (8u << 20));
                std::memcpy(st.v, saved_v, sizeof(saved_v));
                st.fpcr = saved_fpcr;
                st.guest_mxcsr = saved_mxcsr;
                const HaltReason hr = ejit.RunUntilHalt(st);
                h.Expect(tag, static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), insn);
                epc += 64ull;
            } else {
                h.Run({insn}, st);
            }
            if (check_nan_only) {
                // Lane 0 is F32 qNaN check (exp=0xFF, mantissa!=0)
                const uint32_t l0 = static_cast<uint32_t>(st.v[0][0]);
                const bool is_qnan = ((l0 & 0x7FC00000u) == 0x7FC00000u);
                h.Expect(tag, is_qnan ? 1u : 0u, 1u, insn);
            } else {
                h.Expect(tag, st.v[0][0], want_lo, insn);
                h.Expect(tag, st.v[0][1], want_hi, insn);
            }
        };

        // 1. FMLA 4S: fused vs unfused cancellation ((1+2^-23)^2 - (1+2^-22) == +2^-46 = 0x28800000),
        //    signed zero (-0.0 * +0.0 + (-0.0) == -0.0 = 0x80000000), exact 1.5*2.0+0.25 = 3.25 (0x40500000),
        //    and -1.0 * 3.0 + 3.0 = +0.0 (0x00000000).
        CpuState st{};
        st.v[1][0] = (0x80000000ull << 32) | 0x3F800001ull;
        st.v[2][0] = (0x00000000ull << 32) | 0x3F800001ull;
        st.v[0][0] = (0x80000000ull << 32) | 0xBF800002ull;
        st.v[1][1] = (0xBF800000ull << 32) | 0x3FC00000ull;
        st.v[2][1] = (0x40400000ull << 32) | 0x40000000ull;
        st.v[0][1] = (0x40400000ull << 32) | 0x3E800000ull;
        const uint64_t want_lo = (0x80000000ull << 32) | 0x28800000ull;
        const uint64_t want_hi = (0x00000000ull << 32) | 0x40500000ull;
        run_fma_vec(kFmla4S, st, false, "neon_fmla4s_fast", want_lo, want_hi);
        run_fma_vec(kFmla4S, st, true, "neon_fmla4s_exact", want_lo, want_hi);

        // 2. FMLS 4S: +1.0 - (1+2^-23)*(1-2^-23) == +2^-46 (0x28800000), exact fused negation.
        st = {};
        st.v[1][0] = (0x3F800001ull << 32) | 0x3F800001ull;
        st.v[2][0] = (0x3F800001ull << 32) | 0x3F7FFFFEull;
        st.v[0][0] = (0x3F800002ull << 32) | 0x3F800000ull;
        st.v[1][1] = (0x00000000ull << 32) | 0x3FC00000ull;
        st.v[2][1] = (0x00000000ull << 32) | 0x40000000ull;
        st.v[0][1] = (0x80000000ull << 32) | 0x40500000ull;
        run_fma_vec(kFmls4S, st, true, "neon_fmls4s_exact",
                    (0xA8800000ull << 32) | 0x28800000ull,
                    (0x80000000ull << 32) | 0x3E800000ull);

        // 3. FMLA 2D: (1+2^-52)*(1-2^-52) - 1 == -2^-104 = 0xB970000000000000 (unfused gives 0.0!).
        st = {};
        st.v[1][0] = 0x3FF0000000000001ull;
        st.v[2][0] = 0x3FEFFFFFFFFFFFFEull;
        st.v[0][0] = 0xBFF0000000000000ull;
        st.v[1][1] = 0x3FF8000000000000ull; // 1.5
        st.v[2][1] = 0x4000000000000000ull; // 2.0
        st.v[0][1] = 0x3FD0000000000000ull; // 0.25
        run_fma_vec(kFmla2D, st, false, "neon_fmla2d_fast", 0xB970000000000000ull, 0x400A000000000000ull);
        run_fma_vec(kFmla2D, st, true, "neon_fmla2d_exact", 0xB970000000000000ull, 0x400A000000000000ull);

        // 4. FPCR.FZ (bit 24) flushes F32 subnormal 0x00400000 * 1.0 + 0.0 -> +0.0, and 0*inf -> qNaN (DN=bit 25).
        st = {};
        st.fpcr = (1u << 24) | (1u << 25); // FZ | DN
        st.guest_mxcsr = 0x9FC0u; // MXCSR: all exceptions masked + FTZ (bit 15) + DAZ (bit 6)
        st.v[1][0] = (0x00000000ull << 32) | 0x00400000ull;
        st.v[2][0] = (0x7F800000ull << 32) | 0x3F800000ull;
        st.v[0][0] = (0x00000000ull << 32) | 0x00000000ull;
        run_fma_vec(kFmla4S, st, true, "neon_fmla4s_fz_dn", (0x7FC00000ull << 32) | 0x0ull, 0x0ull);
        // Check 0 * inf lane with DN returns ARM canonical qNaN 0x7FC00000
        st.v[1][0] = 0x00000000ull;
        st.v[2][0] = 0x7F800000ull;
        st.v[0][0] = 0x00000000ull;
        run_fma_vec(kFmla4S, st, true, "neon_fmla4s_dn_qnan", 0x7FC00000ull, 0x0ull);
        ejit.Shutdown();
    }

    // Video-DSP NEON fast-paths: SQDMULH/SQRDMULH (vec & by-elem 4H/8H + FPSR.QC),
    // ADDP/SMAXP/UMAXP/SMINP/UMINP (B/H/S/D), SLI/SRI (B/H/S/D incl. #0 & #bits),
    // ST4.4H/.8H, and LD4/ST4.8B/.16B (with post-index & dirty-page marking).
    {
        auto qc_bit = [](const CpuState& s) -> uint64_t { return (s.fpsr >> 27) & 1u; };
        auto pack_h = [](std::initializer_list<int16_t> vals) -> std::array<uint64_t, 2> {
            uint16_t raw[8]{};
            size_t i = 0;
            for (int16_t v : vals) if (i < 8) raw[i++] = static_cast<uint16_t>(v);
            std::array<uint64_t, 2> out{};
            std::memcpy(out.data(), raw, 16);
            return out;
        };
        auto pack_b = [](std::initializer_list<uint8_t> vals) -> std::array<uint64_t, 2> {
            uint8_t raw[16]{};
            size_t i = 0;
            for (uint8_t v : vals) if (i < 16) raw[i++] = v;
            std::array<uint64_t, 2> out{};
            std::memcpy(out.data(), raw, 16);
            return out;
        };
        auto pack_s = [](std::initializer_list<uint32_t> vals) -> std::array<uint64_t, 2> {
            uint32_t raw[4]{};
            size_t i = 0;
            for (uint32_t v : vals) if (i < 4) raw[i++] = v;
            std::array<uint64_t, 2> out{};
            std::memcpy(out.data(), raw, 16);
            return out;
        };

        // 1. SQDMULH / SQRDMULH vector 4H & 8H + by-element 4H & 8H + FPSR.QC
        {
            const auto a = pack_h({-32768, -32768, -32767, 16384, -32768, 12345, -12345, 32767});
            const auto b = pack_h({-32768,  32767,  32767, 16384,  32767, -6789,  23456, 32767});
            auto ref_qdm = [](std::array<uint64_t, 2> av, std::array<uint64_t, 2> bv,
                              bool is_round, bool is_q, bool* out_qc) -> std::array<uint64_t, 2> {
                int16_t aa[8], bb[8], rr[8]{};
                std::memcpy(aa, av.data(), 16);
                std::memcpy(bb, bv.data(), 16);
                bool sat = false;
                const int n = is_q ? 8 : 4;
                for (int i = 0; i < n; ++i) {
                    const int64_t p = 2ll * aa[i] * bb[i];
                    const int64_t v = is_round ? ((p + (1ll << 15)) >> 16) : (p >> 16);
                    if (v > 32767) { rr[i] = 32767; sat = true; }
                    else if (v < -32768) { rr[i] = -32768; sat = true; }
                    else rr[i] = static_cast<int16_t>(v);
                }
                *out_qc = sat;
                std::array<uint64_t, 2> out{};
                std::memcpy(out.data(), rr, 16);
                return out;
            };
            const uint32_t insns[4] = {0x0E62B420u, 0x4E62B420u, 0x2E62B420u, 0x6E62B420u};
            for (int k = 0; k < 4; ++k) {
                const bool is_q = (k & 1) != 0;
                const bool is_r = (k & 2) != 0;
                bool wqc = false;
                const auto want = ref_qdm(a, b, is_r, is_q, &wqc);
                CpuState st{};
                st.v[0][0] = 0xDEADBEEFDEADBEEFull; st.v[0][1] = 0xCAFEBABECAFEBABEull;
                std::memcpy(st.v[1], a.data(), 16);
                std::memcpy(st.v[2], b.data(), 16);
                h.Run({insns[k]}, st);
                h.Expect("qdmulh_lo", st.v[0][0], want[0], insns[k]);
                h.Expect("qdmulh_hi", st.v[0][1], want[1], insns[k]);
                h.Expect("qdmulh_qc", qc_bit(st), wqc ? 1u : 0u, insns[k]);
            }
            // No-saturation check: -32768 * 32767 -> 0x8001, QC must remain 0
            {
                const auto a_ns = pack_h({-32768, -32768, -32768, -32768, -32768, -32768, -32768, -32768});
                const auto b_ns = pack_h({ 32767,  32767,  32767,  32767,  32767,  32767,  32767,  32767});
                for (uint32_t insn : {0x4E62B420u, 0x6E62B420u}) {
                    bool wqc = false;
                    const auto want = ref_qdm(a_ns, b_ns, (insn & 0x20000000u) != 0u, true, &wqc);
                    CpuState st{};
                    std::memcpy(st.v[1], a_ns.data(), 16);
                    std::memcpy(st.v[2], b_ns.data(), 16);
                    h.Run({insn}, st);
                    h.Expect("qdmulh_ns_lo", st.v[0][0], want[0], insn);
                    h.Expect("qdmulh_ns_hi", st.v[0][1], want[1], insn);
                    h.Expect("qdmulh_ns_qc", qc_bit(st), 0u, insn);
                }
            }
            // By-element SQDMULH.4H (lane 3 = -32768) & SQRDMULH.8H (lane 5 = -32768)
            {
                const auto a_el = pack_h({-32768, 1000, -2000, 32767, -32768, -32767, 1, -1});
                const auto b_el = pack_h({1, 2, 3, -32768, 5, -32768, 7, 8});
                const auto b_sp = pack_h({-32768, -32768, -32768, -32768, -32768, -32768, -32768, -32768});
                bool wqc = false;
                auto want = ref_qdm(a_el, b_sp, false, false, &wqc);
                CpuState st{};
                st.v[0][1] = 0x1122334455667788ull;
                std::memcpy(st.v[1], a_el.data(), 16);
                std::memcpy(st.v[2], b_el.data(), 16);
                h.Run({0x0F72C020u}, st); // sqdmulh v0.4h, v1.4h, v2.h[3]
                h.Expect("qdmulh_el4_lo", st.v[0][0], want[0], 0x0F72C020u);
                h.Expect("qdmulh_el4_hi", st.v[0][1], 0u, 0x0F72C020u);
                h.Expect("qdmulh_el4_qc", qc_bit(st), 1u, 0x0F72C020u);

                want = ref_qdm(a_el, b_sp, true, true, &wqc);
                st = {};
                std::memcpy(st.v[1], a_el.data(), 16);
                std::memcpy(st.v[2], b_el.data(), 16);
                h.Run({0x4F52D820u}, st); // sqrdmulh v0.8h, v1.8h, v2.h[5]
                h.Expect("qrdmulh_el8_lo", st.v[0][0], want[0], 0x4F52D820u);
                h.Expect("qrdmulh_el8_hi", st.v[0][1], want[1], 0x4F52D820u);
                h.Expect("qrdmulh_el8_qc", qc_bit(st), 1u, 0x4F52D820u);
            }
        }

        // 2. Pairwise integer ADDP / SMAXP / UMAXP / SMINP / UMINP
        {
            const auto ab = pack_b({1, 250, 200, 10, 127, 128, 0, 5, 10, 20, 30, 40, 255, 1, 12, 13});
            const auto bb = pack_b({2, 3, 254, 1, 129, 127, 9, 8, 7, 6, 5, 4, 2, 1, 100, 200});
            const auto check_b = [&](uint32_t insn, bool is_q, int op) {
                uint8_t a[16], b[16], r[16]{};
                std::memcpy(a, ab.data(), 16);
                std::memcpy(b, bb.data(), 16);
                const int n = is_q ? 16 : 8;
                for (int i = 0; i < n; ++i) {
                    const uint8_t* s = (i < n / 2) ? a : b;
                    const int p = (i < n / 2) ? i * 2 : (i - n / 2) * 2;
                    if (op == 0) r[i] = static_cast<uint8_t>(s[p] + s[p + 1]);
                    else if (op == 1) r[i] = static_cast<int8_t>(s[p]) > static_cast<int8_t>(s[p + 1]) ? s[p] : s[p + 1];
                    else if (op == 2) r[i] = s[p] > s[p + 1] ? s[p] : s[p + 1];
                }
                uint64_t wl = 0, wh = 0;
                std::memcpy(&wl, r, 8); std::memcpy(&wh, r + 8, 8);
                CpuState st{};
                st.v[0][1] = 0xFFFFFFFFFFFFFFFFull;
                std::memcpy(st.v[1], ab.data(), 16);
                std::memcpy(st.v[2], bb.data(), 16);
                h.Run({insn}, st);
                h.Expect("pairb_lo", st.v[0][0], wl, insn);
                h.Expect("pairb_hi", st.v[0][1], wh, insn);
            };
            check_b(0x0E22BC20u, false, 0); // addp 8b
            check_b(0x4E22BC20u, true,  0); // addp 16b
            check_b(0x0E22A420u, false, 1); // smaxp 8b
            check_b(0x6E22A420u, true,  2); // umaxp 16b

            const auto ah = pack_h({-30000, 1000, 2000, -5, 32767, -32768, 7, 8});
            const auto bh = pack_h({100, -100, 32760, 10, -2, -3, 1000, 2000});
            const auto check_h = [&](uint32_t insn, bool is_q, int op) {
                uint16_t a[8], b[8], r[8]{};
                std::memcpy(a, ah.data(), 16);
                std::memcpy(b, bh.data(), 16);
                const int n = is_q ? 8 : 4;
                for (int i = 0; i < n; ++i) {
                    const uint16_t* s = (i < n / 2) ? a : b;
                    const int p = (i < n / 2) ? i * 2 : (i - n / 2) * 2;
                    if (op == 0) r[i] = static_cast<uint16_t>(s[p] + s[p + 1]);
                    else if (op == 1) r[i] = static_cast<int16_t>(s[p]) < static_cast<int16_t>(s[p + 1]) ? s[p] : s[p + 1];
                    else r[i] = s[p] < s[p + 1] ? s[p] : s[p + 1];
                }
                uint64_t wl = 0, wh = 0;
                std::memcpy(&wl, r, 8); std::memcpy(&wh, r + 4, 8);
                CpuState st{};
                st.v[0][1] = 0xFFFFFFFFFFFFFFFFull;
                std::memcpy(st.v[1], ah.data(), 16);
                std::memcpy(st.v[2], bh.data(), 16);
                h.Run({insn}, st);
                h.Expect("pairh_lo", st.v[0][0], wl, insn);
                h.Expect("pairh_hi", st.v[0][1], wh, insn);
            };
            check_h(0x0E62BC20u, false, 0); // addp 4h
            check_h(0x4E62BC20u, true,  0); // addp 8h
            check_h(0x0E62AC20u, false, 1); // sminp 4h
            check_h(0x6E62AC20u, true,  2); // uminp 8h

            const auto as = pack_s({0x80000001u, 0x00000010u, 0x7FFFFFFFu, 0x00000001u});
            const auto bs = pack_s({0x00000005u, 0x00000003u, 0xFFFFFFFEu, 0x00000004u});
            {
                CpuState st{};
                std::memcpy(st.v[1], as.data(), 16);
                std::memcpy(st.v[2], bs.data(), 16);
                h.Run({0x0EA2BC20u}, st); // addp 2s
                h.Expect("addp2s_lo", st.v[0][0], (0x00000008ull << 32) | 0x80000011ull, 0x0EA2BC20u);
                h.Expect("addp2s_hi", st.v[0][1], 0u, 0x0EA2BC20u);

                st = {};
                std::memcpy(st.v[1], as.data(), 16);
                std::memcpy(st.v[2], bs.data(), 16);
                h.Run({0x4EA2BC20u}, st); // addp 4s
                h.Expect("addp4s_lo", st.v[0][0], (0x80000000ull << 32) | 0x80000011ull, 0x4EA2BC20u);
                h.Expect("addp4s_hi", st.v[0][1], (0x00000002ull << 32) | 0x00000008ull, 0x4EA2BC20u);

                st = {};
                std::memcpy(st.v[1], as.data(), 16);
                std::memcpy(st.v[2], bs.data(), 16);
                h.Run({0x0EA2A420u}, st); // smaxp 2s
                h.Expect("smaxp2s_lo", st.v[0][0], (0x00000005ull << 32) | 0x00000010ull, 0x0EA2A420u);
                h.Expect("smaxp2s_hi", st.v[0][1], 0u, 0x0EA2A420u);

                st = {};
                std::memcpy(st.v[1], as.data(), 16);
                std::memcpy(st.v[2], bs.data(), 16);
                h.Run({0x6EA2AC20u}, st); // uminp 4s
                h.Expect("uminp4s_lo", st.v[0][0], (0x00000001ull << 32) | 0x00000010ull, 0x6EA2AC20u);
                h.Expect("uminp4s_hi", st.v[0][1], (0x00000004ull << 32) | 0x00000003ull, 0x6EA2AC20u);

                st = {};
                st.v[1][0] = 10; st.v[1][1] = 20;
                st.v[2][0] = 30; st.v[2][1] = 40;
                h.Run({0x4EE2BC20u}, st); // addp 2d
                h.Expect("addp2d_lo", st.v[0][0], 30ull, 0x4EE2BC20u);
                h.Expect("addp2d_hi", st.v[0][1], 70ull, 0x4EE2BC20u);
            }
        }

        // 3. SLI / SRI (B/H/S/D including #0 and #bits)
        {
            CpuState st{};
            st.v[0][0] = 0x1122334455667788ull; st.v[0][1] = 0x99AABBCCDDEEFF00ull;
            st.v[1][0] = 0xF1E2D3C4B5A69788ull; st.v[1][1] = 0x0102030405060708ull;
            h.Run({0x2F085420u}, st); // sli v0.8b, v1.8b, #0
            h.Expect("sli8b0_lo", st.v[0][0], 0xF1E2D3C4B5A69788ull, 0x2F085420u);
            h.Expect("sli8b0_hi", st.v[0][1], 0u, 0x2F085420u);

            const auto check_shift_ins = [&](uint32_t insn, int esz, bool is_q, bool is_sli, int sh) {
                uint8_t d[16], s[16], w[16]{};
                CpuState s0{};
                s0.v[0][0] = 0xA55AF00F12345678ull; s0.v[0][1] = 0x89ABCDEF01234567ull;
                s0.v[1][0] = 0xDEADBEEFCAFEBABEull; s0.v[1][1] = 0xFEDCBA9876543210ull;
                std::memcpy(d, s0.v[0], 16);
                std::memcpy(s, s0.v[1], 16);
                const int lanes = (is_q ? 16 : 8) / esz;
                const int bits = esz * 8;
                const uint64_t emask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
                for (int i = 0; i < lanes; ++i) {
                    uint64_t dv = 0, sv = 0;
                    std::memcpy(&dv, d + i * esz, static_cast<size_t>(esz));
                    std::memcpy(&sv, s + i * esz, static_cast<size_t>(esz));
                    uint64_t rv = 0;
                    if (is_sli) {
                        const uint64_t m = (sh >= bits) ? 0ull : ((emask << sh) & emask);
                        rv = (dv & ~m) | ((sv << sh) & m);
                    } else {
                        const uint64_t m = (sh >= bits) ? 0ull : (emask >> sh);
                        rv = (sh >= bits) ? dv : ((dv & ~m) | ((sv >> sh) & m));
                    }
                    std::memcpy(w + i * esz, &rv, static_cast<size_t>(esz));
                }
                uint64_t wl = 0, wh = 0;
                std::memcpy(&wl, w, 8); std::memcpy(&wh, w + 8, 8);
                h.Run({insn}, s0);
                h.Expect("slisri_lo", s0.v[0][0], wl, insn);
                h.Expect("slisri_hi", s0.v[0][1], wh, insn);
            };
            check_shift_ins(0x6F0B5420u, 1, true,  true,  3);  // sli v0.16b, v1.16b, #3
            check_shift_ins(0x6F1C4420u, 2, true,  false, 4);  // sri v0.8h,  v1.8h,  #4
            check_shift_ins(0x2F204420u, 4, false, false, 32); // sri v0.2s,  v1.2s,  #32
            check_shift_ins(0x6F4C5420u, 8, true,  true,  12); // sli v0.2d,  v1.2d,  #12
            check_shift_ins(0x6F404420u, 8, true,  false, 64); // sri v0.2d,  v1.2d,  #64
        }

        // 4. ST4.4H/.8H and LD4/ST4.8B/.16B with post-index & dirty-page marking
        {
            std::vector<uint8_t> dirty(mariachii::cpu::kDirtyPageEntries, 0u);
            A64Jit djit;
            djit.SetDirtyPageTable(dirty.data());
            if (!djit.Init(h.fastmem, 2u << 20)) {
                h.Fail("ld4st4_djit_init", 0, 1, 0u);
            } else {
                const uint64_t base_a = kGuestBase + 0x200000ull;
                const uint64_t base_b = kGuestBase + 0x208000ull;
                const size_t dirty_idx_b = static_cast<size_t>((base_b >> mariachii::cpu::kDirtyPageShift) & mariachii::cpu::kDirtyPageMask);
                for (int i = 0; i < 64; ++i) {
                    h.fastmem[base_a + i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
                    h.fastmem[base_b + i] = 0u;
                }
                uint64_t test_pc = kGuestBase + 0x210000ull;
                auto run_d = [&](std::initializer_list<uint32_t> code, CpuState& st) {
                    std::vector<uint32_t> prog(code);
                    prog.push_back(kEnd);
                    std::memcpy(h.fastmem + test_pc, prog.data(), prog.size() * 4u);
                    const uint64_t x0 = st.x[0], x1 = st.x[1];
                    djit.InitState(st, 0, test_pc, kGuestBase + (8u << 20));
                    st.x[0] = x0; st.x[1] = x1;
                    h.Expect("ld4st4_halt", static_cast<uint64_t>(djit.RunUntilHalt(st)),
                             static_cast<uint64_t>(HaltReason::Svc), *code.begin());
                    test_pc += 64ull;
                };
                // 8B LD4 + ST4 roundtrip + post-index + dirty check
                dirty[dirty_idx_b] = 0u;
                CpuState st{}; st.x[0] = base_a; st.x[1] = base_b;
                run_d({0x0CDF0004u, 0x0C9F0024u}, st);
                h.Expect("ld4_8b_x0", st.x[0], base_a + 32u, 0x0CDF0004u);
                h.Expect("st4_8b_x1", st.x[1], base_b + 32u, 0x0C9F0024u);
                h.Expect("st4_8b_mem", std::memcmp(h.fastmem + base_a, h.fastmem + base_b, 32u), 0u, 0x0C9F0024u);
                h.Expect("st4_8b_dirty", dirty[dirty_idx_b], 1u, 0x0C9F0024u);
                h.Expect("ld4_8b_v4_hi", st.v[4][1], 0u, 0x0CDF0004u);

                // 16B LD4 + ST4 roundtrip + post-index + dirty check
                std::memset(h.fastmem + base_b, 0, 64u);
                dirty[dirty_idx_b] = 0u;
                st = {}; st.x[0] = base_a; st.x[1] = base_b;
                run_d({0x4CDF0004u, 0x4C9F0024u}, st);
                h.Expect("ld4_16b_x0", st.x[0], base_a + 64u, 0x4CDF0004u);
                h.Expect("st4_16b_x1", st.x[1], base_b + 64u, 0x4C9F0024u);
                h.Expect("st4_16b_mem", std::memcmp(h.fastmem + base_a, h.fastmem + base_b, 64u), 0u, 0x4C9F0024u);
                h.Expect("st4_16b_dirty", dirty[dirty_idx_b], 1u, 0x4C9F0024u);

                // 4H LD4 + ST4 roundtrip + dirty check
                std::memset(h.fastmem + base_b, 0, 64u);
                dirty[dirty_idx_b] = 0u;
                st = {}; st.x[0] = base_a; st.x[1] = base_b;
                run_d({0x0C400400u, 0x0C000420u}, st);
                h.Expect("st4_4h_mem", std::memcmp(h.fastmem + base_a, h.fastmem + base_b, 32u), 0u, 0x0C000420u);
                h.Expect("st4_4h_dirty", dirty[dirty_idx_b], 1u, 0x0C000420u);

                // 8H LD4 + ST4 roundtrip + post-index + dirty check
                std::memset(h.fastmem + base_b, 0, 64u);
                dirty[dirty_idx_b] = 0u;
                st = {}; st.x[0] = base_a; st.x[1] = base_b;
                run_d({0x4C400400u, 0x4C9F0420u}, st);
                h.Expect("st4_8h_x1", st.x[1], base_b + 64u, 0x4C9F0420u);
                h.Expect("st4_8h_mem", std::memcmp(h.fastmem + base_a, h.fastmem + base_b, 64u), 0u, 0x4C9F0420u);
                h.Expect("st4_8h_dirty", dirty[dirty_idx_b], 1u, 0x4C9F0420u);

                djit.Shutdown();
            }
        }
    }

    // Step 2: Synthetic 16-bit integer NEON DSP loop through Tier-2 BorrowScope (v10..v19, x4..x6).
    {
        const std::vector<uint32_t> loop_prog = {
            0x4CDF748Au, // ld1 {v10.8h}, [x4], #16
            0x4CDF748Bu, // ld1 {v11.8h}, [x4], #16
            0x0E6B014Cu, // saddl v12.4s, v10.4h, v11.4h
            0x6E6BB54Du, // sqrdmulh v13.8h, v10.8h, v11.8h
            0x4F1255AEu, // shl v14.8h, v13.8h, #2
            0x0F1F958Fu, // sqshrn v15.4h, v12.4s, #1
            0x4E4F39D0u, // zip1 v16.8h, v14.8h, v15.8h
            0x4E4D1A11u, // uzp1 v17.8h, v16.8h, v13.8h
            0x6E0E2232u, // ext v18.16b, v17.16b, v14.16b, #4
            0x4E71BE53u, // addp v19.8h, v18.8h, v17.8h
            0x4C9F74B3u, // st1 {v19.8h}, [x5], #16
            0xF10004C6u, // subs x6, x6, #1
            0x54FFFE81u, // b.ne -48
            kEnd,
        };
        const uint64_t in_addr = kGuestBase + 0x220000ull;
        const uint64_t out_t1 = kGuestBase + 0x221000ull;
        const uint64_t out_t2 = kGuestBase + 0x222000ull;
        const uint64_t loop_pc = kGuestBase + 0x224000ull;
        for (size_t i = 0; i < 512u; ++i) {
            const int16_t val = (i == 0u || i == 8u) ? int16_t(-32768)
                              : static_cast<int16_t>((static_cast<int>(i * 251) % 65535) - 32767);
            std::memcpy(h.fastmem + in_addr + i * 2u, &val, 2u);
        }
        std::memset(h.fastmem + out_t1, 0, 256u);
        std::memset(h.fastmem + out_t2, 0, 256u);
        std::memcpy(h.fastmem + loop_pc, loop_prog.data(), loop_prog.size() * 4u);

        A64Jit j1, j2;
        if (!j1.Init(h.fastmem, 4u << 20) || !j2.Init(h.fastmem, 4u << 20)) {
            h.Fail("neon_t2_init", 0, 1, loop_prog[0]);
        } else {
            CpuState s1{};
            j1.InitState(s1, 0, loop_pc, kGuestBase + (8u << 20));
            s1.x[4] = in_addr; s1.x[5] = out_t1; s1.x[6] = 16u;
            h.Expect("neon_t1_halt", static_cast<uint64_t>(j1.RunUntilHalt(s1)),
                     static_cast<uint64_t>(HaltReason::Svc), loop_prog[0]);

            const uint64_t gpr_sc0 = mariachii::cpu::test_gpr_borrow_scopes.load(std::memory_order_relaxed);
            const uint64_t vec_b0 = mariachii::cpu::test_vector_borrows.load(std::memory_order_relaxed);
            void* t2_rx = j2.CompileRegionTier2(loop_pc);
            const uint64_t gpr_sc1 = mariachii::cpu::test_gpr_borrow_scopes.load(std::memory_order_relaxed);
            const uint64_t vec_b1 = mariachii::cpu::test_vector_borrows.load(std::memory_order_relaxed);
            h.Expect("neon_t2_compiled", t2_rx != nullptr ? 1u : 0u, 1u, loop_prog[0]);
            h.Expect("neon_t2_gpr_borrow", (gpr_sc1 > gpr_sc0) ? 1u : 0u, 1u, loop_prog[0]);
            h.Expect("neon_t2_vec_borrow", (vec_b1 > vec_b0) ? 1u : 0u, 1u, loop_prog[0]);

            CpuState s2{};
            j2.InitState(s2, 0, loop_pc, kGuestBase + (8u << 20));
            s2.x[4] = in_addr; s2.x[5] = out_t2; s2.x[6] = 16u;
            h.Expect("neon_t2_halt", static_cast<uint64_t>(j2.RunUntilHalt(s2)),
                     static_cast<uint64_t>(HaltReason::Svc), loop_prog[0]);
            h.Expect("neon_t2_mem", std::memcmp(h.fastmem + out_t1, h.fastmem + out_t2, 256u), 0u, loop_prog[0]);
            h.Expect("neon_t2_fpsr", s2.fpsr, s1.fpsr, loop_prog[0]);
            h.Expect("neon_t2_x4", s2.x[4], s1.x[4], loop_prog[0]);
            h.Expect("neon_t2_x5", s2.x[5], out_t2 + 256u, loop_prog[0]);
            h.Expect("neon_t2_x6", s2.x[6], s1.x[6], loop_prog[0]);
            for (int v = 10; v <= 19; ++v) {
                h.Expect("neon_t2_vlo", s2.v[v][0], s1.v[v][0], static_cast<uint32_t>(v));
                h.Expect("neon_t2_vhi", s2.v[v][1], s1.v[v][1], static_cast<uint32_t>(v));
            }
            j1.Shutdown();
            j2.Shutdown();
        }
    }

    // Step 3: Remote out-of-region backward-loop promotion (>256 insns, <1536 insns) into Tier-2 BorrowScope.
    {
        std::vector<uint32_t> big_loop;
        big_loop.reserve(512u);
        // x4 = accumulator, x5 = step, x6 = counter
        // 500 non-trivial adds/NOPs so the loop spans well past Tier-1's 256-insn window.
        for (int i = 0; i < 498; ++i) {
            big_loop.push_back((i % 3 == 0) ? 0x8B050084u : 0xD503201Fu); // add x4, x4, x5 | nop
        }
        big_loop.push_back(0xF10004C6u); // subs x6, x6, #1 (idx 498)
        // b.ne back to idx 0: -499 insns
        const uint32_t imm19 = static_cast<uint32_t>(-499) & 0x7FFFFu;
        big_loop.push_back(0x54000001u | (imm19 << 5)); // idx 499
        big_loop.push_back(kEnd);

        const uint64_t big_pc = kGuestBase + 0x240000ull; // 64 KiB aligned
        std::memcpy(h.fastmem + big_pc, big_loop.data(), big_loop.size() * 4u);

        A64Jit rjit;
        if (!rjit.Init(h.fastmem, 8u << 20)) {
            h.Fail("remote_t2_init", 0, 1, big_loop[0]);
        } else {
            const uint64_t gpr_sc0 = mariachii::cpu::test_gpr_borrow_scopes.load(std::memory_order_relaxed);
            CpuState st{};
            rjit.InitState(st, 0, big_pc, kGuestBase + (8u << 20));
            constexpr uint64_t kIters = 320u;
            st.x[4] = 7u;
            st.x[5] = 3u;
            st.x[6] = kIters;
            const HaltReason hr = rjit.RunUntilHalt(st);
            const uint64_t gpr_sc1 = mariachii::cpu::test_gpr_borrow_scopes.load(std::memory_order_relaxed);
            h.Expect("remote_t2_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), big_loop[0]);
            h.Expect("remote_t2_count", rjit.Tier2RegionCount() > 0u ? 1u : 0u, 1u, big_loop[0]);
            h.Expect("remote_t2_borrow", gpr_sc1 > gpr_sc0 ? 1u : 0u, 1u, big_loop[0]);
            h.Expect("remote_t2_x4", st.x[4], 7u + kIters * 166u * 3u, big_loop[0]);
            h.Expect("remote_t2_x5", st.x[5], 3u, big_loop[0]);
            h.Expect("remote_t2_x6", st.x[6], 0u, big_loop[0]);
            rjit.Shutdown();
        }
    }

#ifndef MARIACHII_PUBLIC_BUILD
    // Stage 2D: WarmStaticRegions plan feedback guard + warmed hit accounting + DrawSkip/ExposedBlocking telemetry.
    {
        auto before = mariachii::shader::GetGlobalPsoCompileStats();
        mariachii::shader::RecordDrawSkipComputeInGfx(1u);
        mariachii::shader::RecordDrawSkipZeroPipeline(2u);
        mariachii::shader::RecordDrawSkipFailedShader(3u);
        mariachii::shader::RecordDrawSkipDescOverflow(4u);
        mariachii::shader::RecordDrawSkipDescStride(5u);
        mariachii::shader::RecordDrawSkipDescUncommitted(6u);
        auto after = mariachii::shader::GetGlobalPsoCompileStats();
        h.Expect("s2d_draw_skips_sum", after.TotalNonGuestDrawSkips() - before.TotalNonGuestDrawSkips(), 21ull, 0u);
        // Overlapping exposed blocking intervals [100, 150] and [120, 180] union to 80 (not 110!).
        const uint64_t eff0 = after.worker_compile_effort_ns;
        const uint64_t exp0 = after.exposed_blocking_ns;
        mariachii::shader::RecordWorkerCompileEffort(100000000000ull, 50ull);
        mariachii::shader::RecordWorkerCompileEffort(100000000020ull, 60ull);
        mariachii::shader::RecordWorkerCompileEffort(100000000030ull, 10ull); // completely inside [20, 80]
        auto after_c = mariachii::shader::GetGlobalPsoCompileStats();
        h.Expect("s2d_worker_effort", after_c.worker_compile_effort_ns - eff0, 120ull, 0u);
        h.Expect("s2d_exposed_union", after_c.exposed_blocking_ns - exp0, 80ull, 0u);

        A64Jit wjit;
        if (wjit.Init(h.fastmem, 2u << 20)) {
            const uint64_t wpc = kGuestBase + 0x190000ull;
            wjit.NoteWarmedBlockCompiled(wpc);
            wjit.NoteWarmedBlockCompiled(wpc + 0x10ull);
            h.Expect("s2d_warmed_cnt", wjit.WarmedBlocks(), 2ull, 0u);
            h.Expect("s2d_warmed_exec_0", wjit.WarmedBlocksExecuted(), 0ull, 0u);
            wjit.NoteWarmedBlockExecuted(wpc);
            wjit.NoteWarmedBlockExecuted(wpc); // duplicate must NOT double-count
            h.Expect("s2d_warmed_exec_1", wjit.WarmedBlocksExecuted(), 1ull, 0u);
            wjit.Shutdown();
        } else {
            h.Fail("s2d_wjit_init", 0, 1, 0u);
        }
    }
#endif
    return 0u;
}

} // namespace mariachii::a64_jit_test
