// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "a64_jit_tests_internal.h"

namespace mariachii::a64_jit_test {

void RunA64JitFpSimdRegressionTests(Harness& h) {
    // Comprehensive regression suite for A64 FP/SIMD & X64Emitter correctness fixes:
    // 1. Pinned GPR flush before FP16 SCVTF/UCVTF Hd, Wn/Xn
    // 2. AdvSIMD scalar FCVTZU/FCVTZS/UCVTF (saturation, NaN, >=2^63 sticky rounding, rd==rn)
    // 3. Scalar FP <-> fixed-point (saturation, NaN, scale==0/#64, FP16)
    // 4. Vector FCVTZS 4S/2S/2D (saturation, NaN, rd==rn, upper-64 zeroing)
    // 5. FRECPS/FRSQRTS 0*inf -> 2.0/1.5 (vector 4S + scalar S/D, rd==rn)
    // 6. FMULX (3-same + by-elem), FP16 by-element (FMUL/FMLA/FMLS/FMULX), FP16 across-lanes,
    //    pairwise 2D & FMAXNMP/FMINNMP, FCVTXN/FCVTXN2 (scalar + vector round-to-odd)
    // 7. AdvSIMD shift-imm fixed-point (4H/H/4S/D), 64-bit URSHR/SRSHR (#1/#64),
    //    SQSHL/UQSHL/SQSHLU, SQABS/SQNEG (INT_MIN), SQDMULL/SQDMLAL/SQDMLSL/PMULL (8B & 1D)
    // 8. X64Emitter EmitRex on XMM8..XMM15 (via Paddd/Psubd/Pshufb/Pmaxsd on direct emitter buffer)
    {
        auto fbits = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
        auto dbits = [](double d) -> uint64_t { uint64_t u = 0; std::memcpy(&u, &d, 8); return u; };
        auto pack4u = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
            out[1] = static_cast<uint64_t>(c) | (static_cast<uint64_t>(d) << 32);
        };
        auto pack4f = [&](float a, float b, float c, float d, uint64_t out[2]) {
            pack4u(fbits(a), fbits(b), fbits(c), fbits(d), out);
        };
        auto pack8h = [](uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3,
                         uint16_t h4, uint16_t h5, uint16_t h6, uint16_t h7, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(h0) | (static_cast<uint64_t>(h1) << 16) |
                     (static_cast<uint64_t>(h2) << 32) | (static_cast<uint64_t>(h3) << 48);
            out[1] = static_cast<uint64_t>(h4) | (static_cast<uint64_t>(h5) << 16) |
                     (static_cast<uint64_t>(h6) << 32) | (static_cast<uint64_t>(h7) << 48);
        };
        auto run_blk = [&](uint64_t pc, const uint32_t* insns, size_t n, CpuState& st) {
            std::memcpy(h.fastmem + pc, insns, n * sizeof(uint32_t));
            st.pc = pc;
            st.halt_reason = 0;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("edge_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        };
        const float qnan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();
        const double qnan_d = std::numeric_limits<double>::quiet_NaN();
        const double inf_d = std::numeric_limits<double>::infinity();

        // A. Pinned GPR -> FP16 SCVTF/UCVTF + Scalar fixed-point FCVTZS/FCVTZU/SCVTF (S/D/H, #4/#64)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59000ull, kGuestBase + (8u << 20));
            st.x[0] = 0; // modified in-block to 42 in pinned RBX before SCVTF H0, W0
            st.x[1] = 0; // modified in-block to 100 in pinned RBP before UCVTF H1, X1
            st.v[0][0] = fbits(inf_f);       // s0 = +inf -> FCVTZS w0, s0, #4 == INT32_MAX
            st.v[1][0] = fbits(-1.5f);       // s1 = -1.5f -> FCVTZU w1, s1, #4 == 0
            st.v[2][0] = dbits(0.25);        // d2 = 0.25 -> FCVTZS x2, d2, #64 == 2^62
            st.v[3][0] = dbits(0.75);        // d3 = 0.75 -> FCVTZU x3, d3, #64 == 3*2^62
            st.v[5][0] = 0xBE00ull;          // h5 = -1.5 -> FCVTZU w3, h5, #4 == 0
            const uint32_t blk[] = {
                0x1100A800u, // add w0, w0, #42
                0x1EE20000u, // scvtf h0, w0    -> 42.0 (0x5140)
                0x91019021u, // add x1, x1, #100
                0x9EE30021u, // ucvtf h1, x1    -> 100.0 (0x5640)
                0x1EC2F004u, // scvtf h4, w0, #4 -> 42/16 = 2.625 (0x4140)
                0x1ED8F082u, // fcvtzs w2, h4, #4 -> 42
                0x1ED9F0A3u, // fcvtzu w3, h5, #4 -> 0 (-1.5 saturated)
                kEnd,
            };
            run_blk(kGuestBase + 0x59000ull, blk, std::size(blk), st);
            h.Expect("fp16_scvtf_pin", st.v[0][0], 0x5140ull, 0x1EE20000u);
            h.Expect("fp16_ucvtf_pin", st.v[1][0], 0x5640ull, 0x9EE30021u);
            h.Expect("fix_scvtf_h", st.v[4][0], 0x4140ull, 0x1EC2F004u);
            h.Expect("fix_fcvtzs_h", st.x[2], 42ull, 0x1ED8F082u);
            h.Expect("fix_fcvtzu_h_neg", st.x[3], 0ull, 0x1ED9F0A3u);

            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x59200ull, kGuestBase + (8u << 20));
            st2.v[0][0] = fbits(inf_f);
            st2.v[1][0] = fbits(-1.5f);
            st2.v[2][0] = dbits(0.25);
            st2.v[3][0] = dbits(0.75);
            const uint32_t blk2[] = {
                0x1E18F000u, // fcvtzs w0, s0, #4 (+inf -> INT32_MAX)
                0x1E19F021u, // fcvtzu w1, s1, #4 (-1.5 -> 0)
                0x9E580042u, // fcvtzs x2, d2, #64 (0.25 * 2^64 -> 0x4000000000000000)
                0x9E590063u, // fcvtzu x3, d3, #64 (0.75 * 2^64 -> 0xC000000000000000)
                kEnd,
            };
            run_blk(kGuestBase + 0x59200ull, blk2, std::size(blk2), st2);
            h.Expect("fix_fcvtzs_inf", st2.x[0], 0x7FFFFFFFull, 0x1E18F000u);
            h.Expect("fix_fcvtzu_neg", st2.x[1], 0ull, 0x1E19F021u);
            h.Expect("fix_fcvtzs_64", st2.x[2], 0x4000000000000000ull, 0x9E580042u);
            h.Expect("fix_fcvtzu_64", st2.x[3], 0xC000000000000000ull, 0x9E590063u);

            // Also NaN and overflow on fixed-point FCVTZS/FCVTZU
            st2.v[0][0] = fbits(qnan_f);
            st2.v[1][0] = fbits(1e20f);
            st2.v[2][0] = dbits(1.0);   // 1.0 * 2^64 saturates to INT64_MAX
            st2.v[3][0] = dbits(-0.5);  // negative unsigned saturates to 0
            run_blk(kGuestBase + 0x59200ull, blk2, std::size(blk2), st2);
            h.Expect("fix_fcvtzs_nan", st2.x[0], 0ull, 0x1E18F000u);
            h.Expect("fix_fcvtzu_ovf", st2.x[1], 0xFFFFFFFFull, 0x1E19F021u);
            h.Expect("fix_fcvtzs_64_ovf", st2.x[2], 0x7FFFFFFFFFFFFFFFull, 0x9E580042u);
            h.Expect("fix_fcvtzu_64_neg", st2.x[3], 0ull, 0x9E590063u);
        }

        // B. AdvSIMD Scalar FCVTZU/FCVTZS/UCVTF (rd==rn aliasing + saturation + >=2^63 sticky rounding)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59400ull, kGuestBase + (8u << 20));
            st.v[0][0] = fbits(-1.5f); st.v[0][1] = ~0ull;
            st.v[1][0] = fbits(1e20f); st.v[1][1] = ~0ull;
            st.v[2][0] = dbits(-10.5); st.v[2][1] = ~0ull;
            st.v[3][0] = fbits(1e20f); st.v[3][1] = ~0ull;
            st.v[4][0] = dbits(1e30);  st.v[4][1] = ~0ull;
            st.v[5][0] = 0x8000000000000801ull; st.v[5][1] = ~0ull; // sticky-bit rounding test >= 2^63
            const uint32_t blk[] = {
                0x7EA1B800u, // fcvtzu s0, s0 (-1.5f -> 0, not 0xFFFFFFFF!)
                0x7EA1B821u, // fcvtzu s1, s1 (1e20f -> 0xFFFFFFFF)
                0x7EE1B842u, // fcvtzu d2, d2 (-10.5 -> 0)
                0x5EA1B863u, // fcvtzs s3, s3 (1e20f -> 0x7FFFFFFF, not 0x80000000!)
                0x5EE1B884u, // fcvtzs d4, d4 (1e30 -> INT64_MAX)
                0x7E61D8A5u, // ucvtf  d5, d5 (>= 2^63 unsigned -> positive double)
                kEnd,
            };
            run_blk(kGuestBase + 0x59400ull, blk, std::size(blk), st);
            h.Expect("sfcvtzu_s_neg", st.v[0][0], 0ull, 0x7EA1B800u);
            h.Expect("sfcvtzu_s_hi", st.v[0][1], 0ull, 0x7EA1B800u);
            h.Expect("sfcvtzu_s_ovf", st.v[1][0], 0xFFFFFFFFull, 0x7EA1B821u);
            h.Expect("sfcvtzu_d_neg", st.v[2][0], 0ull, 0x7EE1B842u);
            h.Expect("sfcvtzs_s_ovf", st.v[3][0], 0x7FFFFFFFull, 0x5EA1B863u);
            h.Expect("sfcvtzs_d_ovf", st.v[4][0], 0x7FFFFFFFFFFFFFFFull, 0x5EE1B884u);
            h.Expect("sucvtf_d_big", st.v[5][0], dbits(static_cast<double>(0x8000000000000801ull)), 0x7E61D8A5u);

            // NaN & in-range >2^63 unsigned cases
            st.v[0][0] = fbits(qnan_f);
            st.v[1][0] = fbits(42.9f);
            st.v[2][0] = dbits(15000000000000000000.0); // between 2^63 and 2^64
            st.v[3][0] = fbits(qnan_f);
            st.v[4][0] = dbits(qnan_d);
            st.v[5][0] = 0xFFFFFFFFFFFFFFFFull;
            run_blk(kGuestBase + 0x59400ull, blk, std::size(blk), st);
            h.Expect("sfcvtzu_s_nan", st.v[0][0], 0ull, 0x7EA1B800u);
            h.Expect("sfcvtzu_s_ok", st.v[1][0], 42ull, 0x7EA1B821u);
            h.Expect("sfcvtzu_d_big", st.v[2][0], static_cast<uint64_t>(15000000000000000000.0), 0x7EE1B842u);
            h.Expect("sfcvtzs_s_nan", st.v[3][0], 0ull, 0x5EA1B863u);
            h.Expect("sfcvtzs_d_nan", st.v[4][0], 0ull, 0x5EE1B884u);
            h.Expect("sucvtf_d_max", st.v[5][0], dbits(static_cast<double>(0xFFFFFFFFFFFFFFFFull)), 0x7E61D8A5u);
        }

        // C. Vector FCVTZS 4S / 2S / 2D (with rd==rn aliasing + NaN + overflow)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59600ull, kGuestBase + (8u << 20));
            pack4f(qnan_f, 1e20f, -1e20f, -2147483648.0f, st.v[0]);
            pack4f(1e20f, -5.9f, qnan_f, qnan_f, st.v[1]);
            st.v[2][0] = dbits(1e30);
            st.v[2][1] = dbits(qnan_d);
            const uint32_t blk[] = {
                0x4EA1B800u, // fcvtzs v0.4s, v0.4s
                0x0EA1B821u, // fcvtzs v1.2s, v1.2s
                0x4EE1B842u, // fcvtzs v2.2d, v2.2d
                kEnd,
            };
            run_blk(kGuestBase + 0x59600ull, blk, std::size(blk), st);
            uint64_t exp0[2]; pack4u(0u, 0x7FFFFFFFu, 0x80000000u, 0x80000000u, exp0);
            uint64_t exp1[2]; pack4u(0x7FFFFFFFu, 0xFFFFFFFBu, 0u, 0u, exp1);
            h.Expect("vfcvtzs_4s_lo", st.v[0][0], exp0[0], 0x4EA1B800u);
            h.Expect("vfcvtzs_4s_hi", st.v[0][1], exp0[1], 0x4EA1B800u);
            h.Expect("vfcvtzs_2s_lo", st.v[1][0], exp1[0], 0x0EA1B821u);
            h.Expect("vfcvtzs_2s_hi", st.v[1][1], 0ull, 0x0EA1B821u);
            h.Expect("vfcvtzs_2d_lo", st.v[2][0], 0x7FFFFFFFFFFFFFFFull, 0x4EE1B842u);
            h.Expect("vfcvtzs_2d_hi", st.v[2][1], 0ull, 0x4EE1B842u);
        }

        // D. FRECPS / FRSQRTS 0*inf (vector 4S + scalar S/D, rd==rn aliasing)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59800ull, kGuestBase + (8u << 20));
            pack4f(0.0f, inf_f, 2.0f, -0.0f, st.v[0]);
            pack4f(inf_f, -0.0f, 0.5f, -inf_f, st.v[1]);
            pack4f(0.0f, -inf_f, 1.0f, 2.0f, st.v[2]);
            pack4f(inf_f, 0.0f, 1.0f, 0.5f, st.v[3]);
            st.v[4][0] = fbits(0.0f);  st.v[5][0] = fbits(inf_f);
            st.v[6][0] = fbits(-inf_f); st.v[7][0] = fbits(0.0f);
            st.v[8][0] = dbits(0.0);   st.v[9][0] = dbits(inf_d);
            st.v[10][0] = dbits(inf_d); st.v[11][0] = dbits(-0.0);
            const uint32_t blk[] = {
                0x4E21FC00u, // frecps  v0.4s, v0.4s, v1.4s
                0x4EA3FC42u, // frsqrts v2.4s, v2.4s, v3.4s
                0x5E25FC84u, // frecps  s4, s4, s5
                0x5EA7FCC6u, // frsqrts s6, s6, s7
                0x5E69FD08u, // frecps  d8, d8, d9
                0x5EEBFD4Au, // frsqrts d10, d10, d11
                kEnd,
            };
            run_blk(kGuestBase + 0x59800ull, blk, std::size(blk), st);
            uint64_t exp_rec[2]; pack4f(2.0f, 2.0f, 1.0f, 2.0f, exp_rec);
            uint64_t exp_rsq[2]; pack4f(1.5f, 1.5f, 1.0f, 1.0f, exp_rsq);
            h.Expect("frecps_4s_lo", st.v[0][0], exp_rec[0], 0x4E21FC00u);
            h.Expect("frecps_4s_hi", st.v[0][1], exp_rec[1], 0x4E21FC00u);
            h.Expect("frsqrts_4s_lo", st.v[2][0], exp_rsq[0], 0x4EA3FC42u);
            h.Expect("frsqrts_4s_hi", st.v[2][1], exp_rsq[1], 0x4EA3FC42u);
            h.Expect("frecps_s", st.v[4][0], fbits(2.0f), 0x5E25FC84u);
            h.Expect("frsqrts_s", st.v[6][0], fbits(1.5f), 0x5EA7FCC6u);
            h.Expect("frecps_d", st.v[8][0], dbits(2.0), 0x5E69FD08u);
            h.Expect("frsqrts_d", st.v[10][0], dbits(1.5), 0x5EEBFD4Au);
        }

        // E1. FMULX (3-same + by-elem) + Pairwise 2D & FMAXNMP/FMINNMP + FCVTXN/FCVTXN2
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59A00ull, kGuestBase + (8u << 20));
            pack4f(0.0f, -0.0f, 2.0f, inf_f, st.v[1]);
            pack4f(inf_f, inf_f, 3.0f, -0.0f, st.v[2]);
            st.v[4][0] = dbits(0.0);  st.v[4][1] = dbits(-inf_d);
            st.v[5][0] = dbits(-inf_d); st.v[5][1] = dbits(0.0);
            st.v[7][0] = fbits(0.0f); st.v[8][0] = fbits(inf_f);
            pack4f(0.0f, -0.0f, 3.0f, 0.0f, st.v[10]);
            pack4f(1.0f, 2.0f, inf_f, 4.0f, st.v[11]); // s[2] = +inf
            st.v[13][0] = dbits(-0.0);
            st.v[14][0] = dbits(1.0); st.v[14][1] = dbits(-inf_d); // d[1] = -inf
            const uint32_t blk[] = {
                0x4E22DC20u, // fmulx v0.4s, v1.4s, v2.4s
                0x4E65DC83u, // fmulx v3.2d, v4.2d, v5.2d
                0x5E28DCE6u, // fmulx s6, s7, s8
                0x6F8B9949u, // fmulx v9.4s, v10.4s, v11.s[2]
                0x7FCE99ACu, // fmulx d12, d13, v14.d[1]
                kEnd,
            };
            run_blk(kGuestBase + 0x59A00ull, blk, std::size(blk), st);
            uint64_t exp_m0[2]; pack4f(2.0f, -2.0f, 6.0f, -2.0f, exp_m0);
            uint64_t exp_m9[2]; pack4f(2.0f, -2.0f, inf_f, 2.0f, exp_m9);
            h.Expect("fmulx_4s_lo", st.v[0][0], exp_m0[0], 0x4E22DC20u);
            h.Expect("fmulx_4s_hi", st.v[0][1], exp_m0[1], 0x4E22DC20u);
            h.Expect("fmulx_2d_lo", st.v[3][0], dbits(-2.0), 0x4E65DC83u);
            h.Expect("fmulx_2d_hi", st.v[3][1], dbits(-2.0), 0x4E65DC83u);
            h.Expect("fmulx_s", st.v[6][0], fbits(2.0f), 0x5E28DCE6u);
            h.Expect("fmulx_el4s_lo", st.v[9][0], exp_m9[0], 0x6F8B9949u);
            h.Expect("fmulx_el4s_hi", st.v[9][1], exp_m9[1], 0x6F8B9949u);
            h.Expect("fmulx_eld", st.v[12][0], dbits(2.0), 0x7FCE99ACu);

            // Pairwise FMAXP/FMINP/FMINNMP 2D, FMAXNMP 4S, and FCVTXN/FCVTXN2 round-to-odd
            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x59C00ull, kGuestBase + (8u << 20));
            st2.v[1][0] = dbits(3.0);  st2.v[1][1] = dbits(7.0);
            st2.v[2][0] = dbits(qnan_d); st2.v[2][1] = dbits(-4.0);
            pack4f(qnan_f, 5.0f, -2.0f, 1.0f, st2.v[5]);
            pack4f(9.0f, qnan_f, 4.0f, 8.0f, st2.v[6]);
            const uint32_t blk2[] = {
                0x6E62F420u, // fmaxp   v0.2d, v1.2d, v2.2d -> {7.0, NaN}
                0x6EE2F423u, // fminp   v3.2d, v1.2d, v2.2d -> {3.0, NaN}
                0x6E26C4A4u, // fmaxnmp v4.4s, v5.4s, v6.4s -> {5.0, 1.0, 9.0, 8.0}
                0x6EE2C427u, // fminnmp v7.2d, v1.2d, v2.2d -> {3.0, -4.0}
                kEnd,
            };
            run_blk(kGuestBase + 0x59C00ull, blk2, std::size(blk2), st2);
            uint64_t exp_nm4s[2]; pack4f(5.0f, 1.0f, 9.0f, 8.0f, exp_nm4s);
            h.Expect("fmaxp_2d_0", st2.v[0][0], dbits(7.0), 0x6E62F420u);
            h.Expect("fmaxp_2d_1", CanonD(st2.v[0][1]), 0x7FF8000000000000ull, 0x6E62F420u);
            h.Expect("fminp_2d_0", st2.v[3][0], dbits(3.0), 0x6EE2F423u);
            h.Expect("fmaxnmp_4s_lo", st2.v[4][0], exp_nm4s[0], 0x6E26C4A4u);
            h.Expect("fmaxnmp_4s_hi", st2.v[4][1], exp_nm4s[1], 0x6E26C4A4u);
            h.Expect("fminnmp_2d_0", st2.v[7][0], dbits(3.0), 0x6EE2C427u);
            h.Expect("fminnmp_2d_1", st2.v[7][1], dbits(-4.0), 0x6EE2C427u);

            // FCVTXN scalar & vector + FCVTXN2 (1.0 + 2^-52 rounds to odd 0x3F800001; exact 1.0 stays 0x3F800000)
            CpuState st3{};
            h.jit.InitState(st3, 0, kGuestBase + 0x59E00ull, kGuestBase + (8u << 20));
            st3.v[1][0] = 0x3FF0000000000001ull; // 1.0 + 2^-52 -> 0x3F800001 (odd!)
            st3.v[3][0] = 0x3FF0000000000001ull; st3.v[3][1] = 0x3FF0000000000000ull; // {inexact, exact 1.0}
            st3.v[4][0] = 0x4000000000000001ull; st3.v[4][1] = 0xBFF0000000000001ull; // {2.0+eps, -1.0-eps}
            const uint32_t blk3[] = {
                0x7E616820u, // fcvtxn  s0, d1
                0x2E616862u, // fcvtxn  v2.2s, v3.2d
                0x6E616882u, // fcvtxn2 v2.4s, v4.2d
                kEnd,
            };
            run_blk(kGuestBase + 0x59E00ull, blk3, std::size(blk3), st3);
            uint64_t exp_xn[2]; pack4u(0x3F800001u, 0x3F800000u, 0x40000001u, 0xBF800001u, exp_xn);
            h.Expect("fcvtxn_s", st3.v[0][0], 0x3F800001ull, 0x7E616820u);
            h.Expect("fcvtxn_s_hi", st3.v[0][1], 0ull, 0x7E616820u);
            h.Expect("fcvtxn_v_lo", st3.v[2][0], exp_xn[0], 0x2E616862u);
            h.Expect("fcvtxn2_v_hi", st3.v[2][1], exp_xn[1], 0x6E616882u);
        }

        // E2. FP16 By-Element (FMUL/FMLA/FMLS/FMULX) & FP16 Across-Lanes (FMAXV/FMINV/FMAXNMV/FMINNMV)
        {
            // FP16 encodings: 0.0=0x0000, 1.0=0x3C00, 1.5=0x3E00, 2.0=0x4000, 3.0=0x4200, 4.0=0x4400,
            //                 -1.0=0xBC00, -2.0=0xC000, +inf=0x7C00, qNaN=0x7E00
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5A000ull, kGuestBase + (8u << 20));
            pack8h(0x3C00, 0x4000, 0xBC00, 0x4200, 0x3E00, 0x0000, 0x4400, 0xC000, st.v[1]); // {1,2,-1,3,1.5,0,4,-2}
            pack8h(0x0000, 0x0000, 0x0000, 0x4000, 0x3C00, 0x4000, 0x7C00, 0x0000, st.v[2]); // h[3]=2, h[4]=1, h[5]=2, h[6]=+inf
            st.v[4][0] = 0x0000ull; // h4 = 0.0
            pack8h(0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x7C00, 0x0000, st.v[5]); // h[6] = +inf
            const uint32_t blk[] = {
                0x4F329020u, // fmul  v0.8h, v1.8h, v2.h[3] (*2 -> {2,4,-2,6,3,0,8,-4})
                0x4F021820u, // fmla  v0.8h, v1.8h, v2.h[4] (+v1*1 -> {3,6,-3,9,4.5,0,12,-6})
                0x0F125820u, // fmls  v0.4h, v1.4h, v2.h[5] (-v1*2 -> {1,2,-1,3}, upper 64 bits zeroed!)
                0x7F259883u, // fmulx h3, h4, v5.h[6]       (0.0 * +inf -> +2.0 = 0x4000)
                kEnd,
            };
            run_blk(kGuestBase + 0x5A000ull, blk, std::size(blk), st);
            uint64_t exp_h0[2]; pack8h(0x3C00, 0x4000, 0xBC00, 0x4200, 0, 0, 0, 0, exp_h0);
            h.Expect("fp16_byel_lo", st.v[0][0], exp_h0[0], 0x0F125820u);
            h.Expect("fp16_byel_hi", st.v[0][1], 0ull, 0x0F125820u);
            h.Expect("fp16_fmulx_h", st.v[3][0], 0x4000ull, 0x7F259883u);

            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x5A200ull, kGuestBase + (8u << 20));
            pack8h(0x3C00, 0x4400, 0xBC00, 0x4000, 0x7E00, 0xC000, 0x4200, 0x3E00, st2.v[1]); // lo:{1,4,-1,2}, hi:{NaN,-2,3,1.5}
            pack4f(1.0f, 9.0f, -3.0f, 4.0f, st2.v[6]);
            const uint32_t blk2[] = {
                0x0E30F820u, // fmaxv   h0, v1.4h -> 4.0 (0x4400)
                0x4EB0F822u, // fminv   h2, v1.8h -> NaN (propagates NaN)
                0x4E30C823u, // fmaxnmv h3, v1.8h -> 4.0 (0x4400, ignores NaN)
                0x0EB0C824u, // fminnmv h4, v1.4h -> -1.0 (0xBC00)
                0x6E30F8C5u, // fmaxv   s5, v6.4s -> 9.0f
                kEnd,
            };
            run_blk(kGuestBase + 0x5A200ull, blk2, std::size(blk2), st2);
            h.Expect("fmaxv_4h", st2.v[0][0], 0x4400ull, 0x0E30F820u);
            h.Expect("fminv_8h_nan", (st2.v[2][0] & 0x7C00u) == 0x7C00u && (st2.v[2][0] & 0x03FFu) != 0u ? 1ull : 0ull, 1ull, 0x4EB0F822u);
            h.Expect("fmaxnmv_8h", st2.v[3][0], 0x4400ull, 0x4E30C823u);
            h.Expect("fminnmv_4h", st2.v[4][0], 0xBC00ull, 0x0EB0C824u);
            h.Expect("fmaxv_4s", st2.v[5][0], fbits(9.0f), 0x6E30F8C5u);
        }

        // F. AdvSIMD Shift-Imm Fixed-Point (4H/H/4S/D), 64-bit URSHR/SRSHR, SQSHL/UQSHL/SQSHLU, SQABS/SQNEG, SQDMULL/PMULL
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5A400ull, kGuestBase + (8u << 20));
            pack8h(16, static_cast<uint16_t>(-24), 32, 0, 0, 0, 0, 0, st.v[1]);
            pack8h(0x3E00, 0xC100, 0x7C00, 0x7E00, 0, 0, 0, 0, st.v[3]); // {1.5, -2.5, +inf, NaN}
            pack8h(0x3E00, 0xBE00, 0x7C00, 0x7E00, 0, 0, 0, 0, st.v[5]); // {1.5, -1.5, +inf, NaN}
            st.v[7][0] = static_cast<uint16_t>(-32);
            pack4f(-1.5f, 2.5f, inf_f, qnan_f, st.v[9]);
            st.v[11][0] = dbits(0.25);
            const uint32_t blk[] = {
                0x0F1CE420u, // scvtf  v0.4h, v1.4h, #4 -> {1.0, -1.5, 2.0, 0.0}
                0x0F1CFC62u, // fcvtzs v2.4h, v3.4h, #4 -> {24, -40, 32767, 0}
                0x2F1CFCA4u, // fcvtzu v4.4h, v5.4h, #4 -> {24, 0, 65535, 0}
                0x5F1CE4E6u, // scvtf  h6, h7, #4       -> -2.0 (0xC000)
                0x6F3CFD28u, // fcvtzu v8.4s, v9.4s, #4 -> {0, 40, 0xFFFFFFFF, 0}
                0x5F40FD6Au, // fcvtzs d10, d11, #64    -> 0x4000000000000000
                kEnd,
            };
            run_blk(kGuestBase + 0x5A400ull, blk, std::size(blk), st);
            uint64_t exp_h_f[2]; pack8h(0x3C00, 0xBE00, 0x4000, 0x0000, 0, 0, 0, 0, exp_h_f);
            uint64_t exp_h_s[2]; pack8h(24, static_cast<uint16_t>(-40), 0x7FFF, 0, 0, 0, 0, 0, exp_h_s);
            uint64_t exp_h_u[2]; pack8h(24, 0, 0xFFFF, 0, 0, 0, 0, 0, exp_h_u);
            uint64_t exp_4s_u[2]; pack4u(0u, 40u, 0xFFFFFFFFu, 0u, exp_4s_u);
            h.Expect("sh_scvtf_4h", st.v[0][0], exp_h_f[0], 0x0F1CE420u);
            h.Expect("sh_fcvtzs_4h", st.v[2][0], exp_h_s[0], 0x0F1CFC62u);
            h.Expect("sh_fcvtzu_4h", st.v[4][0], exp_h_u[0], 0x2F1CFCA4u);
            h.Expect("sh_scvtf_h", st.v[6][0], 0xC000ull, 0x5F1CE4E6u);
            h.Expect("sh_fcvtzu_4s_lo", st.v[8][0], exp_4s_u[0], 0x6F3CFD28u);
            h.Expect("sh_fcvtzu_4s_hi", st.v[8][1], exp_4s_u[1], 0x6F3CFD28u);
            h.Expect("sh_fcvtzs_d64", st.v[10][0], 0x4000000000000000ull, 0x5F40FD6Au);

            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x5A600ull, kGuestBase + (8u << 20));
            st2.v[1][0] = 0xFFFFFFFFFFFFFFFFull; st2.v[1][1] = 0x7FFFFFFFFFFFFFFFull;
            st2.v[4][0] = 0x7FFFFFFFFFFFFFFFull;
            pack4u(static_cast<uint32_t>(-5), 1u, 0x10000000u, 0xF0000000u, st2.v[6]);
            pack4u(1u, 0x10000000u, 0x0FFFFFFFu, 0u, st2.v[9]);
            pack4u(0x80000000u, static_cast<uint32_t>(-42), 42u, 0x7FFFFFFFu, st2.v[11]);
            const uint32_t blk2[] = {
                0x6F7F2420u, // urshr  v0.2d, v1.2d, #1  -> {2^63, 2^62}
                0x6F402422u, // urshr  v2.2d, v1.2d, #64 -> {1, 0}
                0x5F7F2483u, // srshr  d3, d4, #1        -> 2^62 (no signed overflow!)
                0x6F2464C5u, // sqshlu v5.4s, v6.4s, #4  -> {0, 16, 0xFFFFFFFF, 0}
                0x4F2474C7u, // sqshl  v7.4s, v6.4s, #4  -> {-80, 16, 0x7FFFFFFF, 0x80000000}
                0x6F247528u, // uqshl  v8.4s, v9.4s, #4  -> {16, 0xFFFFFFFF, 0xFFFFFFF0, 0}
                0x4EA0796Au, // sqabs  v10.4s, v11.4s    -> {0x7FFFFFFF, 42, 42, 0x7FFFFFFF}
                0x6EA0796Cu, // sqneg  v12.4s, v11.4s    -> {0x7FFFFFFF, 42, -42, -0x7FFFFFFF}
                kEnd,
            };
            run_blk(kGuestBase + 0x5A600ull, blk2, std::size(blk2), st2);
            uint64_t exp_sqshlu[2]; pack4u(0u, 16u, 0xFFFFFFFFu, 0u, exp_sqshlu);
            uint64_t exp_sqshl[2];  pack4u(static_cast<uint32_t>(-80), 16u, 0x7FFFFFFFu, 0x80000000u, exp_sqshl);
            uint64_t exp_uqshl[2];  pack4u(16u, 0xFFFFFFFFu, 0xFFFFFFF0u, 0u, exp_uqshl);
            uint64_t exp_sqabs[2];  pack4u(0x7FFFFFFFu, 42u, 42u, 0x7FFFFFFFu, exp_sqabs);
            uint64_t exp_sqneg[2];  pack4u(0x7FFFFFFFu, 42u, static_cast<uint32_t>(-42), static_cast<uint32_t>(-0x7FFFFFFF), exp_sqneg);
            h.Expect("urshr_d1_0", st2.v[0][0], 0x8000000000000000ull, 0x6F7F2420u);
            h.Expect("urshr_d1_1", st2.v[0][1], 0x4000000000000000ull, 0x6F7F2420u);
            h.Expect("urshr_d64_0", st2.v[2][0], 1ull, 0x6F402422u);
            h.Expect("urshr_d64_1", st2.v[2][1], 0ull, 0x6F402422u);
            h.Expect("srshr_d1", st2.v[3][0], 0x4000000000000000ull, 0x5F7F2483u);
            h.Expect("sqshlu_lo", st2.v[5][0], exp_sqshlu[0], 0x6F2464C5u);
            h.Expect("sqshlu_hi", st2.v[5][1], exp_sqshlu[1], 0x6F2464C5u);
            h.Expect("sqshl_lo", st2.v[7][0], exp_sqshl[0], 0x4F2474C7u);
            h.Expect("sqshl_hi", st2.v[7][1], exp_sqshl[1], 0x4F2474C7u);
            h.Expect("uqshl_lo", st2.v[8][0], exp_uqshl[0], 0x6F247528u);
            h.Expect("uqshl_hi", st2.v[8][1], exp_uqshl[1], 0x6F247528u);
            h.Expect("sqabs_lo", st2.v[10][0], exp_sqabs[0], 0x4EA0796Au);
            h.Expect("sqabs_hi", st2.v[10][1], exp_sqabs[1], 0x4EA0796Au);
            h.Expect("sqneg_lo", st2.v[12][0], exp_sqneg[0], 0x6EA0796Cu);
            h.Expect("sqneg_hi", st2.v[12][1], exp_sqneg[1], 0x6EA0796Cu);

            // SQDMULL / SQDMLAL / SQDMLSL / PMULL (8B->8H & 1D->1Q & PMULL2)
            CpuState st3{};
            h.jit.InitState(st3, 0, kGuestBase + 0x5A800ull, kGuestBase + (8u << 20));
            pack8h(0x8000, 100, static_cast<uint16_t>(-100), 32767, 0, 0, 0, 0, st3.v[1]);
            pack8h(0x8000, 200, 200, 32767, 0, 0, 0, 0, st3.v[2]);
            pack4u(10u, 1000u, 1000u, 0x80000000u, st3.v[3]); // initial acc for SQDMLSL
            st3.v[5][0] = 0x0000000000008003ull; // b[0]=0x03, b[1]=0x80
            st3.v[6][0] = 0x0000000000008005ull; // b[0]=0x05, b[1]=0x80
            st3.v[8][0] = 0x8000000000000003ull; st3.v[8][1] = 0x0000000000000007ull;
            st3.v[9][0] = 0x8000000000000005ull; st3.v[9][1] = 0x8000000000000001ull;
            const uint32_t blk3[] = {
                0x0E62D020u, // sqdmull v0.4s, v1.4h, v2.4h -> {INT32_MAX, 40000, -40000, 2*32767*32767}
                0x0E629020u, // sqdmlal v0.4s, v1.4h, v2.4h -> {INT32_MAX, 80000, -80000, INT32_MAX}
                0x0E62B023u, // sqdmlsl v3.4s, v1.4h, v2.4h -> {10 - sat(2^31)=0x8000000B, -39000, 41000, INT32_MIN}
                0x0E26E0A4u, // pmull   v4.8h, v5.8b, v6.8b -> h[0]=0x000F, h[1]=0x4000
                0x0EE9E107u, // pmull   v7.1q, v8.1d, v9.1d -> {0x000000000000000F, 0x4000000000000003}
                0x4EE9E10Au, // pmull2  v10.1q, v8.2d, v9.2d -> {0x0000000000000007, 0x0000000000000003}
                kEnd,
            };
            run_blk(kGuestBase + 0x5A800ull, blk3, std::size(blk3), st3);
            uint64_t exp_dmlal[2]; pack4u(0x7FFFFFFFu, 80000u, static_cast<uint32_t>(-80000), 0x7FFFFFFFu, exp_dmlal);
            uint64_t exp_dmlsl[2]; pack4u(0x8000000Bu, static_cast<uint32_t>(-39000), 41000u, 0x80000000u, exp_dmlsl);
            uint64_t exp_pm8[2]; pack8h(0x000F, 0x4000, 0, 0, 0, 0, 0, 0, exp_pm8);
            // (2^63 + 3) * (2^63 + 5) in GF(2)[x] = 2^126 + (5+3)*2^63 + 3*5 = 2^126 + 6*2^63 + 15
            // = 2^126 + 0x06 * 2^63 (bit 63 = 0, hi bits = 0x03) + 0x0F -> hi = 0x4000000000000003, lo = 0x000000000000000F
            // (7) * (2^63 + 1) in GF(2)[x] = 7*2^63 + 7 -> lo = 0x8000000000000007, hi = 0x0000000000000003
            h.Expect("sqdmlal_lo", st3.v[0][0], exp_dmlal[0], 0x0E629020u);
            h.Expect("sqdmlal_hi", st3.v[0][1], exp_dmlal[1], 0x0E629020u);
            h.Expect("sqdmlsl_lo", st3.v[3][0], exp_dmlsl[0], 0x0E62B023u);
            h.Expect("sqdmlsl_hi", st3.v[3][1], exp_dmlsl[1], 0x0E62B023u);
            h.Expect("pmull_8b_lo", st3.v[4][0], exp_pm8[0], 0x0E26E0A4u);
            h.Expect("pmull_1d_lo", st3.v[7][0], 0x000000000000000Full, 0x0EE9E107u);
            h.Expect("pmull_1d_hi", st3.v[7][1], 0x4000000000000003ull, 0x0EE9E107u);
            h.Expect("pmull2_1d_lo", st3.v[10][0], 0x8000000000000007ull, 0x4EE9E10Au);
            h.Expect("pmull2_1d_hi", st3.v[10][1], 0x0000000000000003ull, 0x4EE9E10Au);
        }

        // G. X64Emitter REX encoding check for high XMM8..XMM15 operands (Paddd, Pshufb, Psllw, Pabsd, Movmskps)
        {
            using namespace mariachii::cpu;
            uint8_t buf[64]{};
            X64Emitter em(buf, sizeof(buf));
            em.Paddd(XMM10, XMM12); // 66 45 0F FE D4 (REX.R=1, REX.B=1)
            h.Expect("rex_paddd_len", em.Size(), 5ull, 0);
            h.Expect("rex_paddd_b0", buf[0], 0x66ull, 0);
            h.Expect("rex_paddd_rex", buf[1], 0x45ull, 0);
            h.Expect("rex_paddd_op", buf[3], 0xFEull, 0);
            X64Emitter em2(buf, sizeof(buf));
            em2.Psllw(XMM9, 3); // 66 41 0F 71 F1 03 (REX.B=1)
            h.Expect("rex_psllw_len", em2.Size(), 6ull, 0);
            h.Expect("rex_psllw_rex", buf[1], 0x41ull, 0);
            X64Emitter em3(buf, sizeof(buf));
            em3.Pshufb(XMM11, XMM8); // 66 45 0F 38 00 D8 (REX.R=1, REX.B=1)
            h.Expect("rex_pshufb_len", em3.Size(), 6ull, 0);
            h.Expect("rex_pshufb_rex", buf[1], 0x45ull, 0);
            X64Emitter em4(buf, sizeof(buf));
            em4.Movmskps(R8, XMM11); // 45 0F 50 C3 (REX.R=1, REX.B=1)
            h.Expect("rex_movmskps_len", em4.Size(), 4ull, 0);
            h.Expect("rex_movmskps_rex", buf[0], 0x45ull, 0);
            h.Expect("rex_movmskps_op", buf[2], 0x50ull, 0);
        }
    }
    // H. ARMv8.0 Cryptographic Extension (FIPS 180-4 SHA-1 / SHA-256 + FIPS 197 AES-128)
    {
        auto enc_aese   = [](uint32_t rn, uint32_t rd) { return 0x4E284800u | (rn << 5) | rd; };
        auto enc_aesd   = [](uint32_t rn, uint32_t rd) { return 0x4E285800u | (rn << 5) | rd; };
        auto enc_aesmc  = [](uint32_t rn, uint32_t rd) { return 0x4E286800u | (rn << 5) | rd; };
        auto enc_aesimc = [](uint32_t rn, uint32_t rd) { return 0x4E287800u | (rn << 5) | rd; };
        auto enc_sha1h  = [](uint32_t rn, uint32_t rd) { return 0x5E280800u | (rn << 5) | rd; };
        auto enc_sha1su1 = [](uint32_t rn, uint32_t rd) { return 0x5E281800u | (rn << 5) | rd; };
        auto enc_sha256su0 = [](uint32_t rn, uint32_t rd) { return 0x5E282800u | (rn << 5) | rd; };
        auto enc_sha1c  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E000000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha1p  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E001000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha1m  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E002000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha1su0 = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E003000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha256h  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E004000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha256h2 = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E005000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha256su1 = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E006000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_add4s = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x4EA08400u | (rm << 16) | (rn << 5) | rd; };
        auto enc_eor16b = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x6E201C00u | (rm << 16) | (rn << 5) | rd; };
        auto enc_orr16b = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x4EA01C00u | (rm << 16) | (rn << 5) | rd; }; // mov vd, vn when rm==rn
        auto pack4u = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
            out[1] = static_cast<uint64_t>(c) | (static_cast<uint64_t>(d) << 32);
        };
        auto run_blk = [&](uint64_t pc, const uint32_t* insns, size_t n, CpuState& st) {
            std::memcpy(h.fastmem + pc, insns, n * sizeof(uint32_t));
            st.pc = pc;
            st.halt_reason = 0;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("crypto_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        };

        // 1. FIPS 180-4 SHA-1("abc") full 80 rounds
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5B000ull, kGuestBase + (8u << 20));
            pack4u(0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, st.v[0]); // abcd
            st.v[1][0] = 0xC3D2E1F0u; // e
            pack4u(0x61626380u, 0u, 0u, 0u, st.v[4]); // w0..3
            pack4u(0u, 0u, 0u, 0u, st.v[5]);          // w4..7
            pack4u(0u, 0u, 0u, 0u, st.v[6]);          // w8..11
            pack4u(0u, 0u, 0u, 24u, st.v[7]);         // w12..15 (len = 24 bits)
            pack4u(0x5A827999u, 0x5A827999u, 0x5A827999u, 0x5A827999u, st.v[8]);  // k0
            pack4u(0x6ED9EBA1u, 0x6ED9EBA1u, 0x6ED9EBA1u, 0x6ED9EBA1u, st.v[9]);  // k1
            pack4u(0x8F1BBCDCu, 0x8F1BBCDCu, 0x8F1BBCDCu, 0x8F1BBCDCu, st.v[10]); // k2
            pack4u(0xCA62C1D6u, 0xCA62C1D6u, 0xCA62C1D6u, 0xCA62C1D6u, st.v[11]); // k3
            std::vector<uint32_t> code;
            code.push_back(enc_orr16b(0, 0, 12)); // v12 = abcd_init
            code.push_back(enc_orr16b(1, 1, 13)); // v13 = e_init
            for (uint32_t blk = 0; blk < 20u; ++blk) {
                const uint32_t wreg = 4u + (blk & 3u);
                const uint32_t kreg = 8u + (blk / 5u);
                code.push_back(enc_add4s(kreg, wreg, 2)); // v2 = w + k
                code.push_back(enc_sha1h(0, 3));          // s3 = sha1h(v0.s[0])
                if (blk < 5u) code.push_back(enc_sha1c(2, 1, 0));
                else if (blk < 10u) code.push_back(enc_sha1p(2, 1, 0));
                else if (blk < 15u) code.push_back(enc_sha1m(2, 1, 0));
                else code.push_back(enc_sha1p(2, 1, 0));
                code.push_back(enc_orr16b(3, 3, 1));      // v1 = next e
                if (blk < 16u) {
                    const uint32_t w_m3 = 4u + ((blk + 1u) & 3u);
                    const uint32_t w_m2 = 4u + ((blk + 2u) & 3u);
                    const uint32_t w_m1 = 4u + ((blk + 3u) & 3u);
                    code.push_back(enc_sha1su0(w_m2, w_m3, wreg));
                    code.push_back(enc_sha1su1(w_m1, wreg));
                }
            }
            code.push_back(enc_add4s(12, 0, 0)); // abcd += abcd_init
            code.push_back(enc_add4s(13, 1, 1)); // e += e_init
            code.push_back(kEnd);
            run_blk(kGuestBase + 0x5B000ull, code.data(), code.size(), st);
            uint64_t exp_abcd[2];
            pack4u(0xA9993E36u, 0x4706816Au, 0xBA3E2571u, 0x7850C26Cu, exp_abcd);
            h.Expect("sha1_abc_lo", st.v[0][0], exp_abcd[0], 0x5E000000u);
            h.Expect("sha1_abc_hi", st.v[0][1], exp_abcd[1], 0x5E000000u);
            h.Expect("sha1_abc_e",  st.v[1][0] & 0xFFFFFFFFull, 0x9CD0D89Dull, 0x5E280800u);
        }

        // 2. FIPS 180-4 SHA-256("abc") full 64 rounds
        {
            static constexpr uint32_t kSha256K[64] = {
                0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
                0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
                0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
                0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
                0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
                0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
                0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
                0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
            };
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5B400ull, kGuestBase + (8u << 20));
            pack4u(0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, st.v[0]); // abcd
            pack4u(0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u, st.v[1]); // efgh
            pack4u(0x61626380u, 0u, 0u, 0u, st.v[4]);
            pack4u(0u, 0u, 0u, 0u, st.v[5]);
            pack4u(0u, 0u, 0u, 0u, st.v[6]);
            pack4u(0u, 0u, 0u, 24u, st.v[7]);
            for (uint32_t i = 0; i < 16u; ++i) {
                pack4u(kSha256K[i * 4u + 0u], kSha256K[i * 4u + 1u], kSha256K[i * 4u + 2u], kSha256K[i * 4u + 3u],
                       st.v[12u + i]);
            }
            std::vector<uint32_t> code;
            code.push_back(enc_orr16b(0, 0, 8)); // v8 = abcd_init
            code.push_back(enc_orr16b(1, 1, 9)); // v9 = efgh_init
            for (uint32_t blk = 0; blk < 16u; ++blk) {
                const uint32_t wreg = 4u + (blk & 3u);
                const uint32_t kreg = 12u + blk;
                code.push_back(enc_add4s(kreg, wreg, 2)); // v2 = w + k
                code.push_back(enc_orr16b(0, 0, 3));      // v3 = old abcd
                code.push_back(enc_sha256h(2, 1, 0));     // v0 = new abcd
                code.push_back(enc_sha256h2(2, 3, 1));    // v1 = new efgh
                if (blk < 12u) {
                    const uint32_t w_m3 = 4u + ((blk + 1u) & 3u);
                    const uint32_t w_m2 = 4u + ((blk + 2u) & 3u);
                    const uint32_t w_m1 = 4u + ((blk + 3u) & 3u);
                    code.push_back(enc_sha256su0(w_m3, wreg));
                    code.push_back(enc_sha256su1(w_m1, w_m2, wreg));
                }
            }
            code.push_back(enc_add4s(8, 0, 0));
            code.push_back(enc_add4s(9, 1, 1));
            code.push_back(kEnd);
            run_blk(kGuestBase + 0x5B400ull, code.data(), code.size(), st);
            uint64_t exp0[2], exp1[2];
            pack4u(0xBA7816BFu, 0x8F01CFEAu, 0x414140DEu, 0x5DAE2223u, exp0);
            pack4u(0xB00361A3u, 0x96177A9Cu, 0xB410FF61u, 0xF20015ADu, exp1);
            h.Expect("sha256_abc_0", st.v[0][0], exp0[0], 0x5E004000u);
            h.Expect("sha256_abc_1", st.v[0][1], exp0[1], 0x5E004000u);
            h.Expect("sha256_abc_2", st.v[1][0], exp1[0], 0x5E005000u);
            h.Expect("sha256_abc_3", st.v[1][1], exp1[1], 0x5E005000u);
        }

        // 3. FIPS 197 Appendix B AES-128 Encrypt (AESE/AESMC) + Decrypt (AESD/AESIMC)
        {
            static constexpr uint8_t kAesRkeys[11][16] = {
                {0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c},
                {0xa0,0xfa,0xfe,0x17,0x88,0x54,0x2c,0xb1,0x23,0xa3,0x39,0x39,0x2a,0x6c,0x76,0x05},
                {0xf2,0xc2,0x95,0xf2,0x7a,0x96,0xb9,0x43,0x59,0x35,0x80,0x7a,0x73,0x59,0xf6,0x7f},
                {0x3d,0x80,0x47,0x7d,0x47,0x16,0xfe,0x3e,0x1e,0x23,0x7e,0x44,0x6d,0x7a,0x88,0x3b},
                {0xef,0x44,0xa5,0x41,0xa8,0x52,0x5b,0x7f,0xb6,0x71,0x25,0x3b,0xdb,0x0b,0xad,0x00},
                {0xd4,0xd1,0xc6,0xf8,0x7c,0x83,0x9d,0x87,0xca,0xf2,0xb8,0xbc,0x11,0xf9,0x15,0xbc},
                {0x6d,0x88,0xa3,0x7a,0x11,0x0b,0x3e,0xfd,0xdb,0xf9,0x86,0x41,0xca,0x00,0x93,0xfd},
                {0x4e,0x54,0xf7,0x0e,0x5f,0x5f,0xc9,0xf3,0x84,0xa6,0x4f,0xb2,0x4e,0xa6,0xdc,0x4f},
                {0xea,0xd2,0x73,0x21,0xb5,0x8d,0xba,0xd2,0x31,0x2b,0xf5,0x60,0x7f,0x8d,0x29,0x2f},
                {0xac,0x77,0x66,0xf3,0x19,0xfa,0xdc,0x21,0x28,0xd1,0x29,0x41,0x57,0x5c,0x00,0x6e},
                {0xd0,0x14,0xf9,0xa8,0xc9,0xee,0x25,0x89,0xe1,0x3f,0x0c,0xc8,0xb6,0x63,0x0c,0xa6},
            };
            static constexpr uint8_t kPt[16] = {
                0x32,0x43,0xf6,0xa8,0x88,0x5a,0x30,0x8d,0x31,0x31,0x98,0xa2,0xe0,0x37,0x07,0x34
            };
            static constexpr uint8_t kCt[16] = {
                0x39,0x25,0x84,0x1d,0x02,0xdc,0x09,0xfb,0xdc,0x11,0x85,0x97,0x19,0x6a,0x0b,0x32
            };
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5B800ull, kGuestBase + (8u << 20));
            std::memcpy(st.v[0], kPt, 16);
            for (uint32_t r = 0; r < 11u; ++r) std::memcpy(st.v[1u + r], kAesRkeys[r], 16);
            std::vector<uint32_t> code;
            for (uint32_t r = 0; r < 9u; ++r) {
                code.push_back(enc_aese(1u + r, 0));
                code.push_back(enc_aesmc(0, 0));
            }
            code.push_back(enc_aese(10, 0));
            code.push_back(enc_eor16b(11, 0, 0)); // v0 = ciphertext
            code.push_back(enc_orr16b(0, 0, 12)); // v12 = copy of ciphertext to decrypt
            // Equivalent inverse cipher: AESD(r10), AESIMC, AESD(AESIMC(r9)), AESIMC, ... AESD(AESIMC(r1)), EOR(r0)
            code.push_back(enc_aesd(11, 12));
            code.push_back(enc_aesimc(12, 12));
            for (uint32_t r = 9u; r >= 1u; --r) {
                code.push_back(enc_aesimc(1u + r, 13));
                code.push_back(enc_aesd(13, 12));
                if (r > 1u) code.push_back(enc_aesimc(12, 12));
            }
            code.push_back(enc_eor16b(1, 12, 12)); // v12 = recovered plaintext
            code.push_back(kEnd);
            run_blk(kGuestBase + 0x5B800ull, code.data(), code.size(), st);
            uint64_t exp_ct[2], exp_pt[2];
            std::memcpy(exp_ct, kCt, 16);
            std::memcpy(exp_pt, kPt, 16);
            h.Expect("aes128_enc_lo", st.v[0][0], exp_ct[0], 0x4E284800u);
            h.Expect("aes128_enc_hi", st.v[0][1], exp_ct[1], 0x4E284800u);
            h.Expect("aes128_dec_lo", st.v[12][0], exp_pt[0], 0x4E285800u);
            h.Expect("aes128_dec_hi", st.v[12][1], exp_pt[1], 0x4E285800u);
        }
    }
    // MRS Xt, NZCV & MSR NZCV, Xt round-trip and flag propagation
    {
        CpuState st{};
        h.jit.InitState(st, 0, kGuestBase + 0x5BC00ull, kGuestBase + (8u << 20));
        st.x[0] = 5;
        st.x[1] = 5;
        st.x[2] = 0xFFFFFFFFFFFFFFFFull;
        st.x[3] = 0x5FFFFFFFull; // N=0, Z=1, C=0, V=1 -> masked to 0x50000000
        st.x[4] = 11;
        st.x[5] = 22;
        const uint32_t blk[] = {
            0xEB01001Fu, // cmp x0, x1        (Z=1, C=1 -> NZCV = 0x60000000)
            0xD53B420Cu, // mrs x12, nzcv     -> 0x60000000
            0xD51B4203u, // msr nzcv, x3      -> 0x50000000 (Z=1, V=1; low 28 bits cleared)
            0xD53B420Du, // mrs x13, nzcv     -> 0x50000000
            0x9A850086u, // csel x6, x4, x5, eq (Z==1 -> x4=11)
            0x9A856087u, // csel x7, x4, x5, vs (V==1 -> x4=11)
            0x9A852088u, // csel x8, x4, x5, cs (C==0 -> x5=22)
            0xB100045Fu, // cmn x2, #1        (0xFFFFFFFFFFFFFFFF + 1 -> Z=1, C=1 -> 0x60000000)
            0xD53B420Eu, // mrs x14, nzcv     -> 0x60000000
            kEnd,
        };
        std::memcpy(h.fastmem + kGuestBase + 0x5BC00ull, blk, sizeof(blk));
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("nzcv_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xD53B420Cu);
        h.Expect("nzcv_mrs_cmp", st.x[12], 0x60000000ull, 0xD53B420Cu);
        h.Expect("nzcv_msr_mrs", st.x[13], 0x50000000ull, 0xD51B4203u);
        h.Expect("nzcv_csel_eq", st.x[6], 11ull, 0x9A850086u);
        h.Expect("nzcv_csel_vs", st.x[7], 11ull, 0x9A856087u);
        h.Expect("nzcv_csel_cs", st.x[8], 22ull, 0x9A852088u);
        h.Expect("nzcv_mrs_cmn", st.x[14], 0x60000000ull, 0xD53B420Eu);
    }
    // AdvSIMD 3-Same SQSHL/UQSHL/SRSHL/URSHL/SQRSHL/UQRSHL + SQDMULH/SQRDMULH (vector & scalar)
    {
        CpuState st{};
        h.jit.InitState(st, 0, kGuestBase + 0x5BE00ull, kGuestBase + (8u << 20));
        auto pack4u = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
            out[1] = static_cast<uint64_t>(c) | (static_cast<uint64_t>(d) << 32);
        };
        pack4u(0x40000000u, 0xC0000000u, 0xFFFFFFFBu, 0x80000000u, st.v[5]);
        pack4u(2u, 2u, 0xFFu, 0xE0u, st.v[4]); // shifts: +2, +2, -1, -32
        st.v[0][0] = 0x0001FFFF40008000ull; // 16-bit lanes: -32768, 16384, -1, 1
        st.v[0][1] = 0x0000000000000000ull;
        st.v[1][0] = 0x0001000140008000ull; // 16-bit lanes: -32768, 16384, 1, 1
        st.v[1][1] = 0x0000000000000000ull;
        pack4u(0xFFFFFFFFu, 0x80000000u, 0x40000000u, 0x00000000u, st.v[2]);
        pack4u(0x00000001u, 0x80000000u, 0x40000000u, 0x00000000u, st.v[3]);
        st.v[11][0] = 0x4000000000000000ull; st.v[11][1] = ~0ull;
        st.v[12][0] = 0x8000000000000000ull; st.v[12][1] = ~0ull;
        st.v[13][0] = 2ull;                  // scalar shift +2
        st.v[14][0] = static_cast<uint64_t>(static_cast<uint8_t>(-64)); // scalar shift -64
        const uint32_t blk[] = {
            0x6EA44CA6u, // uqshl  v6.4s, v5.4s, v4.4s
            0x4EA454A7u, // srshl  v7.4s, v5.4s, v4.4s
            0x6EA454A8u, // urshl  v8.4s, v5.4s, v4.4s
            0x4EA45CA9u, // sqrshl v9.4s, v5.4s, v4.4s
            0x6EA45CAAu, // uqrshl v10.4s, v5.4s, v4.4s
            0x4EA44CA5u, // sqshl  v5.4s, v5.4s, v4.4s
            0x5EED4D6Bu, // sqshl  d11, d11, d13  (0x4000... << 2 -> INT64_MAX, upper zeroed)
            0x7EEE558Cu, // urshl  d12, d12, d14  (0x8000... rsh 64 rounding -> 1, upper zeroed)
            0x4E61B40Fu, // sqdmulh  v15.8h, v0.8h, v1.8h
            0x6EA3B450u, // sqrdmulh v16.4s, v2.4s, v3.4s
            kEnd,
        };
        std::memcpy(h.fastmem + kGuestBase + 0x5BE00ull, blk, sizeof(blk));
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("simd_qshl_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0x4EA44CA5u);
        uint64_t exp[2];
        pack4u(0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFDu, 0xFFFFFFFFu, exp);
        h.Expect("sqshl_4s_lo", st.v[5][0], exp[0], 0x4EA44CA5u);
        h.Expect("sqshl_4s_hi", st.v[5][1], exp[1], 0x4EA44CA5u);
        pack4u(0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFDu, 0x00000000u, exp);
        h.Expect("uqshl_4s_lo", st.v[6][0], exp[0], 0x6EA44CA6u);
        h.Expect("uqshl_4s_hi", st.v[6][1], exp[1], 0x6EA44CA6u);
        pack4u(0x00000000u, 0x00000000u, 0xFFFFFFFEu, 0x00000000u, exp);
        h.Expect("srshl_4s_lo", st.v[7][0], exp[0], 0x4EA454A7u);
        h.Expect("srshl_4s_hi", st.v[7][1], exp[1], 0x4EA454A7u);
        pack4u(0x00000000u, 0x00000000u, 0x7FFFFFFEu, 0x00000001u, exp);
        h.Expect("urshl_4s_lo", st.v[8][0], exp[0], 0x6EA454A8u);
        h.Expect("urshl_4s_hi", st.v[8][1], exp[1], 0x6EA454A8u);
        pack4u(0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0x00000000u, exp);
        h.Expect("sqrshl_4s_lo", st.v[9][0], exp[0], 0x4EA45CA9u);
        h.Expect("sqrshl_4s_hi", st.v[9][1], exp[1], 0x4EA45CA9u);
        pack4u(0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFEu, 0x00000001u, exp);
        h.Expect("uqrshl_4s_lo", st.v[10][0], exp[0], 0x6EA45CAAu);
        h.Expect("uqrshl_4s_hi", st.v[10][1], exp[1], 0x6EA45CAAu);
        h.Expect("sqshl_d_sat", st.v[11][0], 0x7FFFFFFFFFFFFFFFull, 0x5EED4D6Bu);
        h.Expect("sqshl_d_hi0", st.v[11][1], 0ull, 0x5EED4D6Bu);
        h.Expect("urshl_d_64", st.v[12][0], 1ull, 0x7EEE558Cu);
        h.Expect("urshl_d_hi0", st.v[12][1], 0ull, 0x7EEE558Cu);
        h.Expect("sqdmulh_8h_lo", st.v[15][0], 0x0000FFFF20007FFFull, 0x4E61B40Fu);
        pack4u(0x00000000u, 0x7FFFFFFFu, 0x20000000u, 0x00000000u, exp);
        h.Expect("sqrdmulh_4s_lo", st.v[16][0], exp[0], 0x6EA3B450u);
        h.Expect("sqrdmulh_4s_hi", st.v[16][1], exp[1], 0x6EA3B450u);
    }
    // Exclusive store address-mismatch check (STXR, STXRB, STXP must fail and not store if addr != excl_addr)
    {
        CpuState st{};
        const uint64_t a0 = kGuestBase + 0x180000ull;
        const uint64_t a1 = kGuestBase + 0x180020ull;
        std::memset(h.fastmem + a0, 0, 64);
        const uint64_t init_a = 0x1122334455667788ull;
        const uint64_t init_b = 0xAABBCCDDEEFF0011ull;
        std::memcpy(h.fastmem + a0, &init_a, 8);
        std::memcpy(h.fastmem + a0 + 8, &init_b, 8);
        std::memcpy(h.fastmem + a1, &init_a, 8);
        std::memcpy(h.fastmem + a1 + 8, &init_b, 8);

        h.jit.InitState(st, 0, kGuestBase + 0x5C000ull, kGuestBase + (8u << 20));
        st.x[0] = a0;
        st.x[1] = a1;
        st.x[2] = 0xDEADBEEFCAFEBABEull;
        st.x[3] = 0x0102030405060708ull;
        const uint32_t blk[] = {
            // 64-bit LDXR [x0], STXR w4, x2, [x1] -> must fail (w4=1), [x1] unchanged
            0xC85F7C0Au, // ldxr x10, [x0]
            0xC8047C22u, // stxr w4, x2, [x1]
            // 8-bit LDXRB [x0], STXRB w5, w2, [x1] -> must fail (w5=1), [x1] unchanged
            0x085F7C0Bu, // ldxrb w11, [x0]
            0x08057C22u, // stxrb w5, w2, [x1]
            // 64-bit pair LDXP x12, x13, [x0], STXP w6, x2, x3, [x1] -> must fail (w6=1), [x1] unchanged
            0xC87F340Cu, // ldxp x12, x13, [x0]
            0xC8260C22u, // stxp w6, x2, x3, [x1]
            // Matching address STXR w7, x2, [x0] -> must succeed (w7=0)
            0xC85F7C0Au, // ldxr x10, [x0]
            0xC8077C02u, // stxr w7, x2, [x0]
            kEnd,
        };
        std::memcpy(h.fastmem + kGuestBase + 0x5C000ull, blk, sizeof(blk));
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("excl_mismatch_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xC8047C22u);
        h.Expect("stxr_mismatch_fail", st.x[4], 1ull, 0xC8047C22u);
        h.Expect("stxrb_mismatch_fail", st.x[5], 1ull, 0x08057C22u);
        h.Expect("stxp_mismatch_fail", st.x[6], 1ull, 0xC8260C22u);
        h.Expect("stxr_match_ok", st.x[7], 0ull, 0xC8077C02u);
        uint64_t got_a1_lo = 0, got_a1_hi = 0, got_a0_lo = 0;
        std::memcpy(&got_a1_lo, h.fastmem + a1, 8);
        std::memcpy(&got_a1_hi, h.fastmem + a1 + 8, 8);
        std::memcpy(&got_a0_lo, h.fastmem + a0, 8);
        h.Expect("excl_a1_lo_untouched", got_a1_lo, init_a, 0xC8047C22u);
        h.Expect("excl_a1_hi_untouched", got_a1_hi, init_b, 0xC8260C22u);
        h.Expect("excl_a0_lo_updated", got_a0_lo, 0xDEADBEEFCAFEBABEull, 0xC8077C02u);
    }
    // LSE CASAL/LDADDAL + CMN/BICS/BFXIL bitmap allocator sequence (verifies exact bit-find & atomic count)
    {
        const uint64_t pool_va = kGuestBase + 0x181000ull;
        const uint64_t flag_va = kGuestBase + 0x182000ull;
        const uint64_t data_va = kGuestBase + 0x200000ull;
        std::memset(h.fastmem + pool_va, 0, 0x1000);
        std::memset(h.fastmem + flag_va, 0, 64);
        // Header at pool_va: +8=block_size(128), +12=used_count(1 sentinel), +16=bitmap[500]
        const uint32_t bs = 128u, uc = 1u;
        std::memcpy(h.fastmem + pool_va + 8, &bs, 4);
        std::memcpy(h.fastmem + pool_va + 12, &uc, 4);

        const uint64_t alloc_va = kGuestBase + 0x5C400ull;
        const uint32_t alloc_fn[] = {
            0x2a1f03e9u, 0x91002008u, 0x88e9fd1fu, 0x7100013fu, 0x54000061u, // 0x00..0x10
            0xaa1f03e0u, 0xd65f03c0u,                                        // 0x14..0x18: ret NULL
            0x5288000au, 0x2a1f03e8u, 0x9100300bu, 0x72a003eau, 0x88e8fd7fu, // 0x1c..0x2c
            0x1ac90d4au, 0xd503201fu, 0xd503201fu, 0xd503201fu,              // 0x30..0x3c
            0x6b03011fu, 0x54fffe8bu, 0x6b0a011fu, 0x540007a0u,              // 0x40..0x4c
            0x1100050bu, 0x9100300cu, 0x2a0803edu, 0x88edfd8bu,              // 0x50..0x5c
            0x6b0d011fu, 0x2a0d03e8u, 0x54fffec1u,                           // 0x60..0x68
            0x11007d48u, 0x7100811fu, 0x54fffd03u, 0xaa1f03eau,              // 0x6c..0x78
            0x53057d0bu, 0x529fe00cu, 0x52801e0du, 0x5280018eu, 0x5280002fu, // 0x7c..0x8c
            0x8b0a0808u, 0x2a1f03f0u, 0x91004108u, 0x88f0fd1fu,              // 0x90..0x9c
            0x3100061fu, 0x54000440u,                                        // 0xa0..0xa4
            0x3140421fu, 0x1a9f27f1u, 0x531c6e31u,                           // 0xa8..0xb0
            0x1ad12a12u, 0x6a32019fu, 0x1a9f07f2u, 0x2a120e31u,              // 0xb4..0xc0
            0x1ad12a12u, 0x6a3201bfu, 0x1a9f07f2u, 0x2a120a31u,              // 0xc4..0xd0
            0x1ad12a12u, 0x6a3201dfu, 0x1a9f07f2u, 0x2a120631u,              // 0xd4..0xe0
            0x1ad12a12u, 0x33010651u, 0x52000231u, 0x1ad121f2u,              // 0xe4..0xf0
            0xd503201fu, 0xd503201fu, 0xd503201fu,                           // 0xf4..0xfc
            0x6a12021fu, 0x54000101u, 0x2a120202u, 0x2a1003e3u,              // 0x100..0x10c
            0x88e3fd02u, 0x6b03021fu, 0x2a0303f0u, 0x54ffff21u,              // 0x110..0x11c
            0x14000012u,                                                     // 0x120: b +72 -> 0x168
            0x2a1f03f0u, 0x17ffffddu,                                        // 0x124..0x128
            0xaa1f03e8u, 0x9100054au, 0xeb0b015fu, 0x54fffac1u, 0x1400000eu, // 0x12c..0x13c
            0x2a1f03e8u, 0x88e8fc5fu, 0x36fff668u, 0x12007909u,              // 0x140..0x14c
            0x2a0803eau, 0x88eafc49u, 0x6b0a011fu, 0x2a0a03e8u,              // 0x150..0x15c
            0x54ffff41u, 0x17ffffacu,                                        // 0x160..0x164
            0x2a0a1628u, 0x1b097d08u, 0x8b010108u, 0xaa0803e0u, 0xd65f03c0u, // 0x168..0x178
        };
        const uint64_t driver_va = kGuestBase + 0x5C800ull;
        const uint32_t driver[] = {
            0x97ffff00u, // bl alloc_va (driver - 0x400 = -256 insns)
            kEnd,
        };
        std::memcpy(h.fastmem + alloc_va, alloc_fn, sizeof(alloc_fn));
        std::memcpy(h.fastmem + driver_va, driver, sizeof(driver));

        bool seen[128]{};
        bool dup = false;
        for (uint32_t k = 0; k < 128u; ++k) {
            CpuState st{};
            h.jit.InitState(st, 0, driver_va, kGuestBase + (8u << 20));
            st.x[0] = pool_va;
            st.x[1] = data_va;
            st.x[2] = flag_va;
            st.x[3] = 1;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            if (hr != HaltReason::Svc || st.x[0] < data_va) {
                h.Expect("lse_bmp_alloc_ok", st.x[0], data_va, 0x88e3fd02u);
                break;
            }
            const uint64_t slot = (st.x[0] - data_va) / 128ull;
            if (slot >= 128u || seen[slot]) dup = true;
            else seen[slot] = true;
        }
        uint32_t final_uc = 0, bmp0 = 0, bmp1 = 0, bmp2 = 0, bmp3 = 0;
        std::memcpy(&final_uc, h.fastmem + pool_va + 12, 4);
        std::memcpy(&bmp0, h.fastmem + pool_va + 16, 4);
        std::memcpy(&bmp1, h.fastmem + pool_va + 20, 4);
        std::memcpy(&bmp2, h.fastmem + pool_va + 24, 4);
        std::memcpy(&bmp3, h.fastmem + pool_va + 28, 4);
        h.Expect("lse_bmp_no_dup", dup ? 1ull : 0ull, 0ull, 0x33010651u);
        h.Expect("lse_bmp_used_count", final_uc, 129ull, 0x88edfd8bu);
        h.Expect("lse_bmp_word0", bmp0, 0xFFFFFFFFull, 0x88e3fd02u);
        h.Expect("lse_bmp_word1", bmp1, 0xFFFFFFFFull, 0x88e3fd02u);
        h.Expect("lse_bmp_word2", bmp2, 0xFFFFFFFFull, 0x88e3fd02u);
        h.Expect("lse_bmp_word3", bmp3, 0xFFFFFFFFull, 0x88e3fd02u);
    }

    // 41. SsboReadWatcher + A64Jit read-watch bloom + cold-stub ABI preservation test
    {
        auto watcher = std::make_unique<mariachii::gpu::SsboReadWatcher>();
        A64Jit rw_jit;
        rw_jit.SetReadWatch(watcher->Table(), &mariachii::gpu::SsboReadWatcher::OnGuestReadTrampoline,
                            watcher.get());
        if (!rw_jit.Init(h.fastmem, 4u << 20)) {
            h.Fail("rw_jit_init", 0, 1, 0);
        } else {
            const uint64_t ssbo_cpu = kGuestBase + 0x00402000ull; // inside same 16 KiB page as sibling
            const uint64_t ssbo_gva = 0x1200402000ull;
            const uint64_t sib_cpu  = kGuestBase + 0x00400100ull; // sibling on same 16 KiB page, different 1 KiB block
            const uint64_t adj_cpu  = kGuestBase + 0x00402100ull; // sibling in SAME 1 KiB block, outside [ssbo_cpu, +64)
            const uint64_t ldp_cpu  = kGuestBase + 0x00406000ull;
            const uint64_t ldp_gva  = 0x1200406000ull;
            const uint64_t val_ssbo = 0xCAFEBABE12345678ull;
            const uint64_t val_sib  = 0x1122334455667788ull;
            const uint64_t val_adj  = 0x99AABBCCDDEEFF00ull;
            std::memcpy(h.fastmem + ssbo_cpu, &val_ssbo, 8);
            std::memcpy(h.fastmem + sib_cpu, &val_sib, 8);
            std::memcpy(h.fastmem + adj_cpu, &val_adj, 8);
            std::memcpy(h.fastmem + ldp_cpu + 8, &val_ssbo, 8);

            const uint64_t pf_cpu   = kGuestBase + 0x0040A000ull;
            const uint64_t pf_gva   = 0x120040A000ull;
            const uint64_t ar_cpu   = kGuestBase + 0x0040E000ull;
            const uint64_t ar_gva   = 0x120040E000ull;
            std::memcpy(h.fastmem + pf_cpu, &val_ssbo, 8);
            std::memcpy(h.fastmem + ar_cpu, &val_ssbo, 8);

            const mariachii::gpu::SsboReadWatcher::WatchedRange ranges[4] = {
                {ssbo_cpu, ssbo_cpu + 64ull, ssbo_gva, 0u, 100u, 0u, 0u}, // age == 0 -> SameFrame
                {ldp_cpu, ldp_cpu + 64ull, ldp_gva, 1u, 100u, 0u, 0u},    // age == 0 -> SameFrame
                {pf_cpu, pf_cpu + 64ull, pf_gva, 2u, 99u, 0u, 0u},        // age == 1 -> PrevFrame
                {ar_cpu, ar_cpu + 64ull, ar_gva, 3u, 98u, 0u, 0u},        // age == 2 -> AsyncRing
            };
            watcher->Publish(ranges, 4u, false, 100u);

            // Code: ldr x1, [x0]; svc #0 (unsigned offset, rn=x0)
            const uint64_t pc_ldr = kGuestBase + 0x62000ull;
            const uint32_t prog_ldr[2] = {0xF9400001u, kEnd};
            std::memcpy(h.fastmem + pc_ldr, prog_ldr, sizeof(prog_ldr));

            // Code: str x1, [x0]; svc #0 (store into SSBO range must NOT trigger read watch)
            const uint64_t pc_str = kGuestBase + 0x62100ull;
            const uint32_t prog_str[2] = {0xF9000001u, kEnd};
            std::memcpy(h.fastmem + pc_str, prog_str, sizeof(prog_str));

            // Code: ldp x2, x3, [x0]; svc #0 (verify LDP catches hit and preserves regs)
            const uint64_t pc_ldp = kGuestBase + 0x62200ull;
            const uint32_t prog_ldp[2] = {0xA9400C02u, kEnd};
            std::memcpy(h.fastmem + pc_ldp, prog_ldp, sizeof(prog_ldp));

            CpuState st{};
            // 1. Sibling LDR on same 16 KiB page -> NOT observed
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = sib_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_sib_val", st.x[1], val_sib, 0xF9400001u);
            h.Expect("rw_sib_unobs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);

            // 2. Sibling LDR in SAME 1 KiB bloom block (cold stub runs!) but outside byte range -> NOT observed, regs intact!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = adj_cpu; st.x[2] = 0xDEADBEEFull; st.x[8] = 0x13579BDFull; st.x[19] = 0x2468ACE0ull;
            st.v[0][0] = 0x0102030405060708ull; st.v[0][1] = 0x090A0B0C0D0E0F10ull;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_adj_val", st.x[1], val_adj, 0xF9400001u);
            h.Expect("rw_adj_x2", st.x[2], 0xDEADBEEFull, 0xF9400001u);
            h.Expect("rw_adj_x8", st.x[8], 0x13579BDFull, 0xF9400001u);
            h.Expect("rw_adj_x19", st.x[19], 0x2468ACE0ull, 0xF9400001u);
            h.Expect("rw_adj_v0lo", st.v[0][0], 0x0102030405060708ull, 0xF9400001u);
            h.Expect("rw_adj_v0hi", st.v[0][1], 0x090A0B0C0D0E0F10ull, 0xF9400001u);
            h.Expect("rw_adj_unobs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);

            // 3. STR inside SSBO byte range -> NOT observed (write is not a CPU read)
            rw_jit.InitState(st, 0, pc_str, kGuestBase + (8u << 20));
            st.x[0] = ssbo_cpu; st.x[1] = val_ssbo;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_str_unobs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 0ull, 0xF9000001u);

            // 4. Direct LDR inside age==0 SSBO -> kTierSameFrame IMMEDIATELY observed!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = ssbo_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_ldr_val", st.x[1], val_ssbo, 0xF9400001u);
            h.Expect("rw_ldr_obs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 1ull, 0xF9400001u);
            h.Expect("rw_ldr_recent_150", watcher->IsSameFrameRecent(ssbo_gva, 150u, 60u) ? 1ull : 0ull, 1ull, 0xF9400001u);
            h.Expect("rw_ldr_expired_200", watcher->IsSameFrameRecent(ssbo_gva, 200u, 60u) ? 1ull : 0ull, 0ull, 0xF9400001u);
            h.Expect("rw_ldp_still_unobs", watcher->IsObserved(ldp_gva, ldp_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);

            // 5. LDP inside second age==0 SSBO -> kTierSameFrame IMMEDIATELY observed!
            rw_jit.InitState(st, 0, pc_ldp, kGuestBase + (8u << 20));
            st.x[0] = ldp_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_ldp_x3", st.x[3], val_ssbo, 0xA9400C02u);
            h.Expect("rw_ldp_obs", watcher->IsObserved(ldp_gva, ldp_cpu) ? 1ull : 0ull, 1ull, 0xA9400C02u);

            // 5b. Odd-depth BL call into LDR inside watched SSBO -> dynamic RSP alignment & X1(RBP) preserved!
            const uint64_t pc_bl_caller = kGuestBase + 0x62300ull;
            const uint64_t pc_bl_callee = kGuestBase + 0x62310ull; // +16 bytes = +4 insns
            const uint32_t prog_caller[2] = {0x94000004u, kEnd};   // bl +16; svc #0
            const uint32_t prog_callee[2] = {0xF9400001u, 0xD65F03C0u}; // ldr x1, [x0]; ret
            std::memcpy(h.fastmem + pc_bl_caller, prog_caller, sizeof(prog_caller));
            std::memcpy(h.fastmem + pc_bl_callee, prog_callee, sizeof(prog_callee));
            rw_jit.InitState(st, 0, pc_bl_caller, kGuestBase + (8u << 20));
            st.x[0] = ssbo_cpu; st.x[1] = 0x1122334455667788ull;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_bl_odd_val", st.x[1], val_ssbo, 0x94000004u);

            // 6. LDR inside age==1 (2-frame ping-pong) -> kTierPrevFrame ONLY, NOT kTierSameFrame!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = pf_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_pf_not_sf", watcher->IsObserved(pf_gva, pf_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);
            h.Expect("rw_pf_tier", watcher->GetObservedTier(pf_gva),
                     static_cast<uint64_t>(mariachii::gpu::SsboReadWatcher::kTierPrevFrame), 0xF9400001u);

            // 7. LDR inside age==2 (4-frame async ring) -> kTierAsyncRing ONLY, NOT kTierSameFrame!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = ar_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_ar_not_sf", watcher->IsObserved(ar_gva, ar_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);
            h.Expect("rw_ar_tier", watcher->GetObservedTier(ar_gva),
                     static_cast<uint64_t>(mariachii::gpu::SsboReadWatcher::kTierAsyncRing), 0xF9400001u);

            // 8. Capacity stress test: 2,500 distinct buffers must not overflow kObservedSlots (16384)
            std::vector<mariachii::gpu::SsboReadWatcher::WatchedRange> bulk;
            bulk.reserve(2500u);
            for (uint32_t bi = 0u; bi < 2500u; ++bi) {
                const uint64_t bc = kGuestBase + 0x01000000ull + static_cast<uint64_t>(bi) * 64ull;
                bulk.push_back({bc, bc + 64ull, 0x1300000000ull + static_cast<uint64_t>(bi) * 64ull, bi, 200u, 0u, 0u});
            }
            watcher->Publish(bulk.data(), bulk.size(), false, 202u);
            for (uint32_t bi = 0u; bi < 2500u; ++bi) {
                watcher->OnGuestRead(bulk[bi].cpu_lo);
            }
            h.Expect("rw_bulk_no_ovf", watcher->Overflowed() ? 1ull : 0ull, 0ull, 0u);
            h.Expect("rw_bulk_tier", watcher->GetObservedTier(bulk[2499].guest_va),
                     static_cast<uint64_t>(mariachii::gpu::SsboReadWatcher::kTierAsyncRing), 0u);
            h.Expect("rw_bulk_unobs_ok", watcher->GetObservedTier(0x1399999900ull), 0ull, 0u);
            rw_jit.Shutdown();
        }
    }
    // Exhaustive differential tests for Pkg C inlined AdvSIMD/NEON opcodes
    // (ByElem MUL/MLA/MLS & widening, ShiftImm B/USRA/SSRA/URSHR/SRSHR,
    //  3SameInt URHADD/UQADD/SQADD/UQSUB/SQSUB/UABD/SABD/UABA/SABA,
    //  TBL1/TBL2 with out-of-range indices, and 2RegMiscInt ABS/NEG).
    {
        auto exec_neon = [&](uint32_t insn, const CpuState& init, CpuState& out) {
            static uint64_t s_slot = 0u;
            const uint64_t pc = kGuestBase + 0x70000ull + ((s_slot++ & 0xFFFu) * 16ull);
            const uint32_t prog[2] = {insn, kEnd};
            std::memcpy(h.fastmem + pc, prog, sizeof(prog));
            h.jit.InitState(out, 0, pc, kGuestBase + (8u << 20));
            std::memcpy(out.v, init.v, sizeof(out.v));
            h.jit.RunUntilHalt(out);
        };
        auto check_v = [&](const char* name, uint32_t insn, uint32_t rd,
                           const uint8_t exp[16], const CpuState& got) {
            uint64_t elo = 0, ehi = 0;
            std::memcpy(&elo, exp, 8);
            std::memcpy(&ehi, exp + 8, 8);
            h.Expect(name, got.v[rd][0], elo, insn);
            h.Expect(name, got.v[rd][1], ehi, insn);
        };
        uint64_t rng = 0xD00DFEEDCAFEBABEull;
        auto next_u64 = [&]() -> uint64_t {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return rng * 2685821657736338717ull;
        };
        auto fill_edges = [&](CpuState& st) {
            static constexpr uint8_t kBEdges[16] = {
                0x00, 0x01, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF,
                0x40, 0xC0, 0x3F, 0xBF, 0x55, 0xAA, 0x10, 0x20};
            static constexpr uint16_t kHEdges[8] = {
                0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0x4000, 0xC000};
            static constexpr uint32_t kSEdges[4] = {
                0x00000000u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu};
            std::memcpy(&st.v[0], kBEdges, 16);
            std::memcpy(&st.v[1], kHEdges, 16);
            std::memcpy(&st.v[2], kSEdges, 16);
            for (int r = 3; r < 16; ++r) {
                st.v[r][0] = next_u64();
                st.v[r][1] = next_u64();
            }
        };

        auto enc_by_elem = [](bool q, bool u, uint32_t sz, uint32_t rm, uint32_t opc, uint32_t idx, uint32_t rn, uint32_t rd) {
            uint32_t H = 0, L = 0, M = 0, rml = rm & 0xFu;
            if (sz == 1u) { H = (idx >> 2) & 1u; L = (idx >> 1) & 1u; M = idx & 1u; }
            else { H = (idx >> 1) & 1u; L = idx & 1u; M = (rm >> 4) & 1u; }
            return 0x0F000000u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) | (sz << 22) |
                   (L << 21) | (M << 20) | (rml << 16) | (opc << 12) | (H << 11) | (rn << 5) | rd;
        };
        auto enc_shift_imm = [](bool q, bool u, uint32_t immh, uint32_t immb, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0F000400u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) |
                   (immh << 19) | (immb << 16) | (opc << 11) | (rn << 5) | rd;
        };
        auto enc_3same = [](bool q, bool u, uint32_t sz, uint32_t rm, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0E200400u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) |
                   (sz << 22) | (rm << 16) | (opc << 11) | (rn << 5) | rd;
        };
        auto enc_tbl = [](bool q, uint32_t rm, uint32_t len_m1, uint32_t rn, uint32_t rd) {
            return 0x0E000000u | (q ? (1u << 30) : 0u) | (rm << 16) | (len_m1 << 13) | (rn << 5) | rd;
        };
        auto enc_misc2 = [](bool q, bool u, uint32_t sz, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0E200800u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) |
                   (sz << 22) | (opc << 12) | (rn << 5) | rd;
        };

        CpuState st{}, got{};
        fill_edges(st);

        // 1. ByElem integer MUL / MLA / MLS + widening SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL
        for (int trial = 0; trial < 4; ++trial) {
            if (trial > 0) {
                for (int r = 0; r < 16; ++r) { st.v[r][0] = next_u64(); st.v[r][1] = next_u64(); }
            }
            for (bool q : {false, true}) {
                const uint32_t rn = 1u, rm = (trial == 0 ? 1u : 3u), rd = (trial == 3 ? 1u : 4u);
                for (uint32_t opc : {0x8u, 0x0u, 0x4u}) {
                    for (uint32_t idx : {0u, 3u, 4u, 7u}) {
                        const uint32_t insn = enc_by_elem(q, false, 1u, rm, opc, idx, rn, rd);
                        exec_neon(insn, st, got);
                        uint16_t a[8], b[8], d[8], r[8]{};
                        std::memcpy(a, &st.v[rn], 16); std::memcpy(b, &st.v[rm], 16); std::memcpy(d, &st.v[rd], 16);
                        const int n = q ? 8 : 4;
                        for (int i = 0; i < n; ++i) {
                            const uint16_t p = static_cast<uint16_t>(a[i] * b[idx]);
                            r[i] = (opc == 0x8u) ? p : (opc == 0x0u ? static_cast<uint16_t>(d[i] + p) : static_cast<uint16_t>(d[i] - p));
                        }
                        uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                        check_v("byelem_h", insn, rd, exp, got);
                    }
                    for (uint32_t idx : {0u, 1u, 2u, 3u}) {
                        const uint32_t rm32 = 2u;
                        const uint32_t insn = enc_by_elem(q, false, 2u, rm32, opc, idx, 2u, rd);
                        exec_neon(insn, st, got);
                        uint32_t a[4], b[4], d[4], r[4]{};
                        std::memcpy(a, &st.v[2], 16); std::memcpy(b, &st.v[rm32], 16); std::memcpy(d, &st.v[rd], 16);
                        const int n = q ? 4 : 2;
                        for (int i = 0; i < n; ++i) {
                            const uint32_t p = a[i] * b[idx];
                            r[i] = (opc == 0x8u) ? p : (opc == 0x0u ? (d[i] + p) : (d[i] - p));
                        }
                        uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                        check_v("byelem_s", insn, rd, exp, got);
                    }
                }
                for (bool u : {false, true}) {
                    for (uint32_t opc : {0xAu, 0x2u, 0x6u}) {
                        for (uint32_t idx : {0u, 3u, 5u, 7u}) {
                            const uint32_t insn = enc_by_elem(q, u, 1u, rm, opc, idx, rn, rd);
                            exec_neon(insn, st, got);
                            uint16_t a[4], b[8]; uint32_t d[4], r[4]{};
                            std::memcpy(a, reinterpret_cast<const uint8_t*>(&st.v[rn]) + (q ? 8 : 0), 8);
                            std::memcpy(b, &st.v[rm], 16); std::memcpy(d, &st.v[rd], 16);
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t p = u ? (uint32_t(a[i]) * uint32_t(b[idx]))
                                                     : uint32_t(int32_t(int16_t(a[i])) * int32_t(int16_t(b[idx])));
                                r[i] = (opc == 0xAu) ? p : (opc == 0x2u ? (d[i] + p) : (d[i] - p));
                            }
                            uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                            check_v("byelem_widen_hs", insn, rd, exp, got);
                        }
                        for (uint32_t idx : {0u, 1u, 2u, 3u}) {
                            const uint32_t insn = enc_by_elem(q, u, 2u, 2u, opc, idx, 2u, rd);
                            exec_neon(insn, st, got);
                            uint32_t a[2], b[4]; uint64_t d[2], r[2]{};
                            std::memcpy(a, reinterpret_cast<const uint8_t*>(&st.v[2]) + (q ? 8 : 0), 8);
                            std::memcpy(b, &st.v[2], 16); std::memcpy(d, &st.v[rd], 16);
                            for (int i = 0; i < 2; ++i) {
                                const uint64_t p = u ? (uint64_t(a[i]) * uint64_t(b[idx]))
                                                     : uint64_t(int64_t(int32_t(a[i])) * int64_t(int32_t(b[idx])));
                                r[i] = (opc == 0xAu) ? p : (opc == 0x2u ? (d[i] + p) : (d[i] - p));
                            }
                            uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                            check_v("byelem_widen_sd", insn, rd, exp, got);
                        }
                    }
                }
            }
        }

        // 2. ShiftImm: 8-bit SHL/USHR, USRA/SSRA (B/H/S), URSHR/SRSHR (B/H/S) across full shift range
        fill_edges(st);
        for (bool q : {false, true}) {
            const uint32_t rd = 5u;
            for (uint32_t sh = 0u; sh <= 7u; ++sh) { // 8-bit SHL
                const uint32_t insn = enc_shift_imm(q, false, 1u, sh, 0x0Au, 0u, rd);
                exec_neon(insn, st, got);
                uint8_t a[16], exp[16]{}; std::memcpy(a, &st.v[0], 16);
                for (int i = 0; i < (q ? 16 : 8); ++i) exp[i] = static_cast<uint8_t>(a[i] << sh);
                check_v("shl_b", insn, rd, exp, got);
            }
            for (int esz : {1, 2, 4}) {
                const int bits = esz * 8;
                const uint32_t rn = (esz == 1) ? 0u : (esz == 2 ? 1u : 2u);
                const uint32_t rsh_list[5] = {1u, 2u, static_cast<uint32_t>(bits / 2),
                                              static_cast<uint32_t>(bits - 1), static_cast<uint32_t>(bits)};
                for (uint32_t rsh : rsh_list) {
                    const uint32_t immhb = static_cast<uint32_t>(bits * 2) - rsh;
                    const uint32_t immh = immhb >> 3, immb = immhb & 7u;
                    for (uint32_t opc : {0x00u, 0x02u, 0x04u}) {
                        for (bool u : {false, true}) {
                            if (opc == 0x00u && (!u || esz != 1)) continue;
                            const uint32_t insn = enc_shift_imm(q, u, immh, immb, opc, rn, rd);
                            exec_neon(insn, st, got);
                            uint8_t a[16], d[16], exp[16]{};
                            std::memcpy(a, &st.v[rn], 16); std::memcpy(d, &st.v[rd], 16);
                            const int n = (q ? 16 : 8) / esz;
                            for (int i = 0; i < n; ++i) {
                                uint64_t uv = 0, dv = 0;
                                std::memcpy(&uv, a + i * esz, static_cast<size_t>(esz));
                                std::memcpy(&dv, d + i * esz, static_cast<size_t>(esz));
                                const int64_t sv = static_cast<int64_t>(uv << (64 - bits)) >> (64 - bits);
                                uint64_t res = 0;
                                if (opc == 0x00u) res = uv >> rsh;
                                else if (opc == 0x02u) res = dv + (u ? (uv >> rsh) : static_cast<uint64_t>(sv >> rsh));
                                else {
                                    const unsigned __int128 rnd = static_cast<unsigned __int128>(1) << (rsh - 1u);
                                    res = u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rsh)
                                            : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rsh);
                                }
                                std::memcpy(exp + i * esz, &res, static_cast<size_t>(esz));
                            }
                            check_v("shift_imm", insn, rd, exp, got);
                        }
                    }
                }
            }
        }

        // 3. 3SameInt: URHADD, UQADD/SQADD/UQSUB/SQSUB, UABD/SABD/UABA/SABA
        for (bool q : {false, true}) {
            const uint32_t rd = 6u;
            for (int sz = 0; sz <= 2; ++sz) {
                const uint32_t rn = static_cast<uint32_t>(sz);
                const uint32_t rm = 3u;
                const int esz = 1 << sz, bits = esz * 8;
                const int n = (q ? 16 : 8) / esz;
                const uint64_t umax = (1ull << bits) - 1ull;
                const __int128 smin = -(static_cast<__int128>(1) << (bits - 1));
                const __int128 smax = (static_cast<__int128>(1) << (bits - 1)) - 1;
                const uint32_t opcs[] = {0x02u, 0x01u, 0x05u, 0x0Eu, 0x0Fu};
                for (uint32_t opc : opcs) {
                    for (bool u : {false, true}) {
                        if (opc == 0x02u && (!u || sz == 2)) continue;
                        if ((opc == 0x01u || opc == 0x05u) && sz == 2) continue;
                        const uint32_t insn = enc_3same(q, u, static_cast<uint32_t>(sz), rm, opc, rn, rd);
                        exec_neon(insn, st, got);
                        uint8_t a[16], b[16], d[16], exp[16]{};
                        std::memcpy(a, &st.v[rn], 16); std::memcpy(b, &st.v[rm], 16); std::memcpy(d, &st.v[rd], 16);
                        for (int i = 0; i < n; ++i) {
                            uint64_t ua = 0, ub = 0, ud = 0;
                            std::memcpy(&ua, a + i * esz, static_cast<size_t>(esz));
                            std::memcpy(&ub, b + i * esz, static_cast<size_t>(esz));
                            std::memcpy(&ud, d + i * esz, static_cast<size_t>(esz));
                            const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
                            const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
                            uint64_t res = 0;
                            if (opc == 0x02u) res = (ua + ub + 1ull) >> 1;
                            else if (opc == 0x01u) {
                                if (u) res = std::min<uint64_t>(ua + ub, umax);
                                else { __int128 s = __int128(sa) + sb; res = static_cast<uint64_t>(std::clamp(s, smin, smax)); }
                            } else if (opc == 0x05u) {
                                if (u) res = (ua > ub) ? (ua - ub) : 0ull;
                                else { __int128 s = __int128(sa) - sb; res = static_cast<uint64_t>(std::clamp(s, smin, smax)); }
                            } else {
                                const uint64_t ad = u ? (ua >= ub ? ua - ub : ub - ua)
                                                      : static_cast<uint64_t>((__int128(sa) - sb) < 0 ? -( __int128(sa) - sb) : (__int128(sa) - sb));
                                res = (opc == 0x0Fu) ? (ud + ad) : ad;
                            }
                            std::memcpy(exp + i * esz, &res, static_cast<size_t>(esz));
                        }
                        check_v("3same_int", insn, rd, exp, got);
                    }
                }
            }
        }

        // 4. TBL1 & TBL2 with in-range and out-of-range indices (0..255)
        for (int sweep = 0; sweep < 16; ++sweep) {
            uint8_t idx_bytes[16]{};
            for (int i = 0; i < 16; ++i) idx_bytes[i] = static_cast<uint8_t>((sweep * 16 + i) & 0xFFu);
            std::memcpy(&st.v[7], idx_bytes, 16);
            uint8_t tbl[32]{};
            std::memcpy(tbl, &st.v[8], 16);
            std::memcpy(tbl + 16, &st.v[9], 16);
            for (bool q : {false, true}) {
                for (uint32_t len_m1 : {0u, 1u}) {
                    const uint32_t insn = enc_tbl(q, 7u, len_m1, 8u, 10u);
                    exec_neon(insn, st, got);
                    uint8_t exp[16]{};
                    const uint32_t tlen = (len_m1 + 1u) * 16u;
                    for (int i = 0; i < (q ? 16 : 8); ++i) {
                        exp[i] = (idx_bytes[i] < tlen) ? tbl[idx_bytes[i]] : 0u;
                    }
                    check_v("tbl12", insn, 10u, exp, got);
                }
            }
        }

        // 5. 2RegMiscInt ABS / NEG (B/H/S) including INT_MIN wrap semantics
        for (bool q : {false, true}) {
            for (int sz = 0; sz <= 2; ++sz) {
                const uint32_t rn = static_cast<uint32_t>(sz);
                const int esz = 1 << sz, bits = esz * 8;
                const int n = (q ? 16 : 8) / esz;
                for (bool u : {false, true}) {
                    const uint32_t insn = enc_misc2(q, u, static_cast<uint32_t>(sz), 0x0Bu, rn, 11u);
                    exec_neon(insn, st, got);
                    uint8_t a[16], exp[16]{};
                    std::memcpy(a, &st.v[rn], 16);
                    for (int i = 0; i < n; ++i) {
                        uint64_t uv = 0;
                        std::memcpy(&uv, a + i * esz, static_cast<size_t>(esz));
                        const int64_t sv = static_cast<int64_t>(uv << (64 - bits)) >> (64 - bits);
                        const uint64_t res = u ? static_cast<uint64_t>(-sv)
                                               : static_cast<uint64_t>(sv < 0 ? -sv : sv);
                        std::memcpy(exp + i * esz, &res, static_cast<size_t>(esz));
                    }
                    check_v("abs_neg", insn, 11u, exp, got);
                }
            }
        }

        // 6. ARMv8-A FMAXNM / FMINNM sNaN vs qNaN propagation (scalar S/D + vector 2S/4S,
        //    regression for EmitScalarFpMinMax / EmitVectorFpMinMax4S caught by mariachii-a64-fuzz).
        {
            auto is_qnan32 = [](uint32_t u) {
                return ((u & 0x7FFFFFFFu) > 0x7F800000u) && ((u & 0x00400000u) != 0u);
            };
            auto is_qnan64 = [](uint64_t u) {
                return ((u & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) && ((u & 0x0008000000000000ull) != 0ull);
            };
            constexpr uint32_t kSNaN32 = 0xFFA00000u;
            constexpr uint32_t kQNaN32 = 0x7FC00000u;
            constexpr uint64_t kSNaN64 = 0xFFF4000000000000ull;
            constexpr uint64_t kQNaN64 = 0x7FF8000000000000ull;

            CpuState st{};
            const uint64_t pc = kGuestBase + 0x5EE00ull;
            h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
            // Scalar S: V0 = +0.0f, V1 = -sNaN, V2 = +qNaN, V3 = -0.0f
            st.v[0][0] = 0x00000000ull;
            st.v[1][0] = kSNaN32;
            st.v[2][0] = kQNaN32;
            st.v[3][0] = 0x80000000ull;
            // Scalar D: V10 = +1.0, V11 = -sNaN64, V12 = +qNaN64
            st.v[10][0] = 0x3FF0000000000000ull;
            st.v[11][0] = kSNaN64;
            st.v[12][0] = kQNaN64;
            // Vector 4S: V20 = {+0.0, -sNaN, +qNaN, +0.0}, V21 = {-sNaN, +1.0, +2.0, -0.0}
            st.v[20][0] = static_cast<uint64_t>(0x00000000u) | (static_cast<uint64_t>(kSNaN32) << 32);
            st.v[20][1] = static_cast<uint64_t>(kQNaN32) | (static_cast<uint64_t>(0x00000000u) << 32);
            st.v[21][0] = static_cast<uint64_t>(kSNaN32) | (static_cast<uint64_t>(0x3F800000u) << 32);
            st.v[21][1] = static_cast<uint64_t>(0x40000000u) | (static_cast<uint64_t>(0x80000000u) << 32);

            const uint32_t blk[] = {
                0x1E216804u, // fmaxnm s4, s0, s1   -> quieted sNaN
                0x1E206825u, // fmaxnm s5, s1, s0   -> quieted sNaN
                0x1E226806u, // fmaxnm s6, s0, s2   -> +0.0f (qNaN ignored)
                0x1E217807u, // fminnm s7, s0, s1   -> quieted sNaN
                0x1E236808u, // fmaxnm s8, s0, s3   -> +0.0f
                0x1E237809u, // fminnm s9, s0, s3   -> -0.0f
                0x1E6B694Du, // fmaxnm d13, d10, d11 -> quieted sNaN64
                0x1E6A696Eu, // fmaxnm d14, d11, d10 -> quieted sNaN64
                0x1E6C694Fu, // fmaxnm d15, d10, d12 -> +1.0 (qNaN ignored)
                0x4E35C696u, // fmaxnm v22.4s, v20.4s, v21.4s -> {qNaN, qNaN, +2.0, +0.0}
                0x4EB5C697u, // fminnm v23.4s, v20.4s, v21.4s -> {qNaN, qNaN, +2.0, -0.0}
                0x0E35C698u, // fmaxnm v24.2s, v20.2s, v21.2s -> {qNaN, qNaN, 0, 0}
                kEnd,
            };
            std::memcpy(h.fastmem + pc, blk, sizeof(blk));
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("fmaxnm_snan_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
            h.Expect("fmaxnm_s_num_snan", is_qnan32(static_cast<uint32_t>(st.v[4][0])) ? 1ull : 0ull, 1ull, blk[0]);
            h.Expect("fmaxnm_s_snan_num", is_qnan32(static_cast<uint32_t>(st.v[5][0])) ? 1ull : 0ull, 1ull, blk[1]);
            h.Expect("fmaxnm_s_num_qnan", st.v[6][0], 0x00000000ull, blk[2]);
            h.Expect("fminnm_s_num_snan", is_qnan32(static_cast<uint32_t>(st.v[7][0])) ? 1ull : 0ull, 1ull, blk[3]);
            h.Expect("fmaxnm_s_p0_m0", st.v[8][0], 0x00000000ull, blk[4]);
            h.Expect("fminnm_s_p0_m0", st.v[9][0], 0x80000000ull, blk[5]);
            h.Expect("fmaxnm_d_num_snan", is_qnan64(st.v[13][0]) ? 1ull : 0ull, 1ull, blk[6]);
            h.Expect("fmaxnm_d_snan_num", is_qnan64(st.v[14][0]) ? 1ull : 0ull, 1ull, blk[7]);
            h.Expect("fmaxnm_d_num_qnan", st.v[15][0], 0x3FF0000000000000ull, blk[8]);
            h.Expect("fmaxnm_4s_l0_snan", is_qnan32(static_cast<uint32_t>(st.v[22][0])) ? 1ull : 0ull, 1ull, blk[9]);
            h.Expect("fmaxnm_4s_l1_snan", is_qnan32(static_cast<uint32_t>(st.v[22][0] >> 32)) ? 1ull : 0ull, 1ull, blk[9]);
            h.Expect("fmaxnm_4s_l2_qnan", static_cast<uint32_t>(st.v[22][1]), 0x40000000ull, blk[9]);
            h.Expect("fmaxnm_4s_l3_p0", static_cast<uint32_t>(st.v[22][1] >> 32), 0x00000000ull, blk[9]);
            h.Expect("fminnm_4s_l0_snan", is_qnan32(static_cast<uint32_t>(st.v[23][0])) ? 1ull : 0ull, 1ull, blk[10]);
            h.Expect("fminnm_4s_l1_snan", is_qnan32(static_cast<uint32_t>(st.v[23][0] >> 32)) ? 1ull : 0ull, 1ull, blk[10]);
            h.Expect("fminnm_4s_l2_qnan", static_cast<uint32_t>(st.v[23][1]), 0x40000000ull, blk[10]);
            h.Expect("fminnm_4s_l3_m0", static_cast<uint32_t>(st.v[23][1] >> 32), 0x80000000ull, blk[10]);
            h.Expect("fmaxnm_2s_l0_snan", is_qnan32(static_cast<uint32_t>(st.v[24][0])) ? 1ull : 0ull, 1ull, blk[11]);
            h.Expect("fmaxnm_2s_hi_zero", st.v[24][1], 0ull, blk[11]);
        }

        // 7. ARMv8.2 FEAT_FP16 (3-same, 2-reg misc, scalar H), FRECPX (H/S/D), and FEAT_RDM (SQRDMLAH/SQRDMLSH).
        {
            CpuState st{};
            const uint64_t pc = kGuestBase + 0x5EF00ull;
            h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
            // v0.4h = {1.0h(0x3C00), 2.0h(0x4000), -3.0h(0xC200), 4.0h(0x4400)}
            // v1.4h = {0.5h(0x3800), 4.0h(0x4400),  3.0h(0x4200), 2.0h(0x4000)}
            st.v[0][0] = 0x4400C20040003C00ull;
            st.v[0][1] = 0x4800460044004200ull; // {3.0h, 4.0h, 6.0h, 8.0h}
            st.v[1][0] = 0x4000420044003800ull;
            st.v[1][1] = 0x3C003C003C003C00ull; // {1.0h, 1.0h, 1.0h, 1.0h}
            // v2 = 1.0f(0x3F800000) for FRECPX S; v3 = 0x3C0038003F800000 for FRECPX D; v4 = +0.0h for FRECPX H
            st.v[2][0] = 0x3F800000ull;
            st.v[3][0] = 0x3C0038003F800000ull;
            st.v[4][0] = 0x00000000ull;
            // v5 = {0x4000(0.5 Q15), 0x8000(-1.0 Q15), ...}, v6 = {0x4000, 0x8000, ...}, v7 = {0x1000, 0x7FFF, ...}
            st.v[5][0] = 0x0000000080004000ull;
            st.v[6][0] = 0x0000000080004000ull;
            st.v[7][0] = 0x000000007FFF1000ull; // initial Rd for SQRDMLAH/SQRDMLSH 8H
            st.v[8][0] = 0x0000000040000000ull; // 32-bit Q31: 0.5
            st.v[9][0] = 0x0000000040000000ull;
            st.v[10][0] = 0x0000000010000000ull; // Rd for SQRDMLAH 4S

            const uint32_t blk[] = {
                0x5EA1F84Bu, // frecpx s11, s2  -> 2.0f (0x40000000)
                0x5EE1F86Cu, // frecpx d12, d3  -> 0x43F0000000000000
                0x5EF9F88Du, // frecpx h13, h4  -> 0x7800
                0x0E41140Eu, // fadd v14.4h, v0.4h, v1.4h -> {1.5h(0x3E00), 6.0h(0x4600), 0.0h(0x0000), 6.0h(0x4600)}
                0x4E41140Fu, // fadd v15.8h, v0.8h, v1.8h -> hi {4.0h(0x4400), 5.0h(0x4500), 7.0h(0x4700), 9.0h(0x4880)}
                0x0EF8F810u, // fabs v16.4h, v0.4h -> {1.0h, 2.0h, +3.0h(0x4200), 4.0h}
                0x0EF9B811u, // fcvtzs v17.4h, v0.4h -> {1, 2, -3(0xFFFD), 4}
                0x7EC11412u, // fabd h18, h0, h1 -> |1.0 - 0.5| = 0.5h (0x3800)
                0x6E4684A7u, // sqrdmlah v7.8h, v5.8h, v6.8h -> lane0: 0x1000 + 0x2000 = 0x3000; lane1: sat(0x7FFF + 0x8000) = 0x7FFF
                0x6E89850Au, // sqrdmlah v10.4s, v8.4s, v9.4s -> lane0: 0x10000000 + 0x20000000 = 0x30000000
                0x7E468CA5u, // sqrdmlsh h5, h5, h6 -> lane0: 0x4000 - 0x2000 = 0x2000, upper bits zeroed
                kEnd,
            };
            std::memcpy(h.fastmem + pc, blk, sizeof(blk));
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("fp16_rdm_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
            h.Expect("frecpx_s", st.v[11][0], 0x40000000ull, blk[0]);
            h.Expect("frecpx_d", st.v[12][0], 0x43F0000000000000ull, blk[1]);
            h.Expect("frecpx_h", st.v[13][0], 0x7800ull, blk[2]);
            h.Expect("fadd_4h_lo", st.v[14][0], 0x4600000046003E00ull, blk[3]);
            h.Expect("fadd_4h_hi", st.v[14][1], 0ull, blk[3]);
            h.Expect("fadd_8h_hi", st.v[15][1], 0x4880470045004400ull, blk[4]);
            h.Expect("fabs_4h_lo", st.v[16][0], 0x4400420040003C00ull, blk[5]);
            h.Expect("fcvtzs_4h_lo", st.v[17][0], 0x0004FFFD00020001ull, blk[6]);
            h.Expect("fabd_h", st.v[18][0], 0x3800ull, blk[7]);
            h.Expect("sqrdmlah_8h", st.v[7][0] & 0xFFFFFFFFull, 0x7FFF3000ull, blk[8]);
            h.Expect("sqrdmlah_4s", st.v[10][0] & 0xFFFFFFFFull, 0x30000000ull, blk[9]);
            h.Expect("sqrdmlsh_h", st.v[5][0], 0x2000ull, blk[10]);
            h.Expect("sqrdmlsh_h_hi", st.v[5][1], 0ull, blk[10]);
        }

        // 8. AArch64 floating-point regressions:
        //    FP16 FMAXNM/FMINNM/FMAXNMV/FMINNMV sNaN quietening, FRSQRTS overflow-free (3-a*b)/2,
        //    and bit-exact ARMv8 FRECPE/FRSQRTE (H/S/D).
        {
            CpuState st{};
            const uint64_t pc = kGuestBase + 0x5F000ull;
            h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
            // v0.4h = {1.0h, 1.0h, 1.0h, 1.0h}, v1.4h = {+sNaN(0x7C01), ...}, v2.4h = {+qNaN(0x7E00), ...}
            st.v[0][0] = 0x3C003C003C003C00ull;
            st.v[1][0] = 0x7C017C017C017C01ull;
            st.v[2][0] = 0x7E007E007E007E00ull;
            // v3.4h = {2.0h(0x4000), -2.5h(0xC100), +inf(0x7C00), -sNaN(0xFC01)}:
            // Pairwise tree: pair0=maxnm(2.0,-2.5)=2.0, pair1=maxnm(+inf,-sNaN)=-qNaN(0xFE01);
            // top=maxnm(2.0, -qNaN)=2.0(0x4000)! Same for FMINNMV -> -2.5(0xC100).
            st.v[3][0] = 0xFC017C00C1004000ull;
            // v10 = FLT_MAX(0x7F7FFFFF), v11 = 2.0f(0x40000000) -> frsqrts s12 = -FLT_MAX(0xFF7FFFFF)
            st.v[10][0] = 0x7F7FFFFFull;
            st.v[11][0] = 0x40000000ull;

            const uint32_t blk1[] = {
                0x5EABFD4Cu, // frsqrts s12, s10, s11    -> -FLT_MAX (0xFF7FFFFF) [before h10/h11 clobber v10/v11]
                0x1EE16804u, // fmaxnm h4, h0, h1        -> quieted sNaN 0x7E01
                0x1EE17805u, // fminnm h5, h0, h1        -> quieted sNaN 0x7E01
                0x1EE26806u, // fmaxnm h6, h0, h2        -> 1.0h (0x3C00), qNaN ignored
                0x0E410408u, // fmaxnm v8.4h, v0.4h, v1.4h -> {0x7E01 x4}
                0x0EC10409u, // fminnm v9.4h, v0.4h, v1.4h -> {0x7E01 x4}
                0x0E30C86Au, // fmaxnmv h10, v3.4h       -> 2.0h (0x4000)
                0x0EB0C86Bu, // fminnmv h11, v3.4h       -> -2.5h (0xC100)
                kEnd,
            };
            std::memcpy(h.fastmem + pc, blk1, sizeof(blk1));
            const HaltReason hr1 = h.jit.RunUntilHalt(st);
            h.Expect("fp_rounding_halt", static_cast<uint64_t>(hr1), static_cast<uint64_t>(HaltReason::Svc), 0);
            h.Expect("frsqrts_s_overflow", st.v[12][0], 0xFF7FFFFFull, blk1[0]);
            h.Expect("fmaxnm_h_snan", st.v[4][0], 0x7E01ull, blk1[1]);
            h.Expect("fminnm_h_snan", st.v[5][0], 0x7E01ull, blk1[2]);
            h.Expect("fmaxnm_h_qnan", st.v[6][0], 0x3C00ull, blk1[3]);
            h.Expect("fmaxnm_4h_snan", st.v[8][0], 0x7E017E017E017E01ull, blk1[4]);
            h.Expect("fminnm_4h_snan", st.v[9][0], 0x7E017E017E017E01ull, blk1[5]);
            h.Expect("fmaxnmv_4h_snan_tree", st.v[10][0], 0x4000ull, blk1[6]);
            h.Expect("fminnmv_4h_snan_tree", st.v[11][0], 0xC100ull, blk1[7]);

            // Block 2: FRSQRTS D overflow + bit-exact ARMv8 FRECPE / FRSQRTE (H/S/D) on 1.5
            const uint64_t pc2 = kGuestBase + 0x5F100ull;
            CpuState st2{};
            h.jit.InitState(st2, 0, pc2, kGuestBase + (8u << 20));
            st2.v[10][0] = 0x7FEFFFFFFFFFFFFFull; // DBL_MAX
            st2.v[11][0] = 0x4000000000000000ull; // 2.0
            const uint32_t blk2[] = {
                0x5EEBFD4Du, // frsqrts d13, d10, d11 -> -DBL_MAX (0xFFEFFFFFFFFFFFFF)
                kEnd,
            };
            std::memcpy(h.fastmem + pc2, blk2, sizeof(blk2));
            const HaltReason hr2 = h.jit.RunUntilHalt(st2);
            h.Expect("fp_special_halt", static_cast<uint64_t>(hr2), static_cast<uint64_t>(HaltReason::Svc), 0);
            h.Expect("frsqrts_d_overflow", st2.v[13][0], 0xFFEFFFFFFFFFFFFFull, blk2[0]);

            // Block 3: FRECPE & FRSQRTE on 1.5 across H (0x3E00), S (0x3FC00000), D (0x3FF8000000000000)
            const uint64_t pc3 = kGuestBase + 0x5F200ull;
            CpuState st3{};
            h.jit.InitState(st3, 0, pc3, kGuestBase + (8u << 20));
            st3.v[10][0] = 0x3E00ull; // 1.5h
            const uint32_t blk3h[] = {
                0x5EF9D94Eu, // frecpe h14, h10  -> 0x3954
                0x7EF9D951u, // frsqrte h17, h10 -> 0x3A88
                kEnd,
            };
            std::memcpy(h.fastmem + pc3, blk3h, sizeof(blk3h));
            h.jit.RunUntilHalt(st3);
            h.Expect("frecpe_h_1p5", st3.v[14][0], 0x3954ull, blk3h[0]);
            h.Expect("frsqrte_h_1p5", st3.v[17][0], 0x3A88ull, blk3h[1]);

            const uint64_t pc4 = kGuestBase + 0x5F300ull;
            CpuState st4{};
            h.jit.InitState(st4, 0, pc4, kGuestBase + (8u << 20));
            st4.v[10][0] = 0x3FC00000ull; // 1.5f
            const uint32_t blk4s[] = {
                0x5EA1D94Fu, // frecpe s15, s10  -> 0x3F2A8000
                0x7EA1D952u, // frsqrte s18, s10 -> 0x3F510000
                kEnd,
            };
            std::memcpy(h.fastmem + pc4, blk4s, sizeof(blk4s));
            h.jit.RunUntilHalt(st4);
            h.Expect("frecpe_s_1p5", st4.v[15][0], 0x3F2A8000ull, blk4s[0]);
            h.Expect("frsqrte_s_1p5", st4.v[18][0], 0x3F510000ull, blk4s[1]);

            const uint64_t pc5 = kGuestBase + 0x5F400ull;
            CpuState st5{};
            h.jit.InitState(st5, 0, pc5, kGuestBase + (8u << 20));
            st5.v[10][0] = 0x3FF8000000000000ull; // 1.5
            const uint32_t blk5d[] = {
                0x5EE1D950u, // frecpe d16, d10  -> 0x3FE5500000000000
                0x7EE1D953u, // frsqrte d19, d10 -> 0x3FEA200000000000
                kEnd,
            };
            std::memcpy(h.fastmem + pc5, blk5d, sizeof(blk5d));
            h.jit.RunUntilHalt(st5);
            h.Expect("frecpe_d_1p5", st5.v[16][0], 0x3FE5500000000000ull, blk5d[0]);
            h.Expect("frsqrte_d_1p5", st5.v[19][0], 0x3FEA200000000000ull, blk5d[1]);
        }

        // 9. AArch64 FPCR/FPSR/CTR_EL0 hardware conformance suite:
        //    - CTR_EL0 == 0x9444C004 (Cortex-A78C)
        //    - RMode (RN/RP/RM/RZ) on scalar/vector FADD, FRINTI (no IXC), FRINTX (IXC)
        //    - FZ=1 (IDC on subnormal in, UFC-only without IXC on tiny out, before-rounding tinyness)
        //    - FZ16=1 (flushes FP16 subnormal in WITHOUT IDC, UFC on tiny out, ignored by FCVT S<->H)
        //    - DN=1 default +qNaN, FMADD 0*Inf+qNaN -> default +qNaN + IOC, FRECPS/FRSQRTS negated-NaN sign,
        //      and F64 FRSQRTS tiny-product without spurious IDC under FZ=1
        //    - FPSR.QC sticky bit on inline (SQADD/UQSUB/SQXTN) & helper (SQDMULH) saturating ops
        //    - Cross-region MSR FPCR -> BL into pre-translated callee (fpcr_reclaim_pending_ transition)
        {
            auto run_exact = [&](uint64_t pc, const uint32_t* insns, size_t n, CpuState& st) {
                std::memcpy(h.fastmem + pc, insns, n * sizeof(uint32_t));
                st.pc = pc;
                st.halt_reason = 0;
                for (int guard = 0; guard < 8; ++guard) {
                    const HaltReason hr = h.jit.RunUntilHalt(st);
                    if (hr == HaltReason::Svc) return;
                    if (hr != HaltReason::SliceDone) {
                        h.Expect("fpcr_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
                        return;
                    }
                }
                h.Expect("fpcr_guard", 0ull, 1ull, 0);
            };

            // 9a. Cross-region test FIRST on a fresh A64Jit (before fpcr_exact_mode_ is active!)
            //     Pre-translate callee at +0x5F500 with FPCR==0, then enable FZ|DN via MSR FPCR and BL callee.
            {
                A64Jit fresh_jit;
                fresh_jit.Init(h.fastmem, 4u << 20);

                const uint64_t callee_pc = kGuestBase + 0x5F500ull;
                const uint32_t callee[] = {
                    0x1E212800u, // fadd s0, s0, s1 (tests DN=1 on -qNaN + 1.0f)
                    0x1E230842u, // fmul s2, s2, s3 (tests FZ=1 tiny output -> +0.0f with UFC-only)
                    0xD65F03C0u, // ret
                };
                std::memcpy(h.fastmem + callee_pc, callee, sizeof(callee));

                // Warm callee in fast (FPCR==0) mode first!
                const uint64_t warm_pc = kGuestBase + 0x5F540ull;
                const uint32_t warm_blk[] = {
                    0x97FFFFF0u, // bl -0x40 (callee_pc)
                    kEnd,
                };
                std::memcpy(h.fastmem + warm_pc, warm_blk, sizeof(warm_blk));
                CpuState wst{};
                fresh_jit.InitState(wst, 0, warm_pc, kGuestBase + (8u << 20));
                wst.v[0][0] = 0xFFC01234ull; // -qNaN
                wst.v[1][0] = 0x3F800000ull; // 1.0f
                wst.v[2][0] = 0x00800000ull; // FLT_MIN
                wst.v[3][0] = 0x3F000000ull; // 0.5f
                fresh_jit.RunUntilHalt(wst);
                h.Expect("fpcr_warm_subnorm", wst.v[2][0], 0x00400000ull, callee[1]);

                // Now set FPCR = DN|FZ (0x03000000) and call the SAME pre-translated callee!
                const uint64_t caller_pc = kGuestBase + 0x5F580ull;
                const uint32_t caller_blk[] = {
                    0xD51B4400u, // msr fpcr, x0
                    0xD51B4421u, // msr fpsr, x1
                    0x97FFFFDEu, // bl -0x88 (callee_pc = caller_pc+8 - 0x88 = 0x5F500)
                    0xD53B4422u, // mrs x2, fpsr
                    kEnd,
                };
                std::memcpy(h.fastmem + caller_pc, caller_blk, sizeof(caller_blk));
                CpuState cst{};
                fresh_jit.InitState(cst, 0, caller_pc, kGuestBase + (8u << 20));
                cst.x[0] = 0x03000000ull; // DN | FZ
                cst.x[1] = 0ull;
                cst.v[0][0] = 0xFFC01234ull; // -qNaN -> must canonicalize to 0x7FC00000 under DN=1
                cst.v[1][0] = 0x3F800000ull;
                cst.v[2][0] = 0x00800000ull; // FLT_MIN * 0.5f -> must flush to 0 with UFC-only (0x08)
                cst.v[3][0] = 0x3F000000ull;
                for (int g = 0; g < 4; ++g) {
                    if (fresh_jit.RunUntilHalt(cst) == HaltReason::Svc) break;
                }
                h.Expect("fpcr_reclaim_dn", cst.v[0][0], 0x7FC00000ull, callee[0]);
                h.Expect("fpcr_reclaim_fz_val", cst.v[2][0], 0x00000000ull, callee[1]);
                h.Expect("fpcr_reclaim_fz_fpsr", cst.x[2], 0x08ull, caller_blk[3]);
                fresh_jit.Shutdown();
            }

            // 9a2. Retail-game fast path: MSR FPCR with FZ|DN without MRS FPSR MUST NOT trigger global
            //      fpcr_exact_mode_ (keeps native SSE/AVX speed) while hardware MXCSR FTZ/DAZ still flushes subnormals.
            {
                A64Jit fast_jit;
                fast_jit.Init(h.fastmem, 4u << 20);
                const uint64_t fpc = kGuestBase + 0x5F5C0ull;
                const uint32_t fblk[] = {
                    0xD51B4400u, // msr fpcr, x0 (DN|FZ = 0x03000000)
                    0x1E210802u, // fmul s2, s0, s1 (FLT_MIN * 0.5f -> 0.0f via hardware MXCSR FTZ)
                    kEnd,
                };
                std::memcpy(h.fastmem + fpc, fblk, sizeof(fblk));
                CpuState fst{};
                fast_jit.InitState(fst, 0, fpc, kGuestBase + (8u << 20));
                fst.x[0] = 0x03000000ull;
                fst.v[0][0] = 0x00800000ull;
                fst.v[1][0] = 0x3F000000ull;
                fast_jit.RunUntilHalt(fst);
                h.Expect("fpcr_fast_no_exact_mode", fast_jit.IsFpcrExactMode() ? 1ull : 0ull, 0ull, fblk[0]);
                h.Expect("fpcr_fast_hw_ftz", fst.v[2][0], 0x00000000ull, fblk[1]);
                fast_jit.Shutdown();
            }

            // 9a3. Boot fegetenv() + fesetenv(FZ) pattern: MRS FPSR under FPCR==0 followed by
            //      MSR FPCR=FZ in a separate region without MRS FPSR MUST NOT trigger global
            //      fpcr_exact_mode_, while hardware MXCSR FTZ/DAZ still flushes subnormals.
            {
                A64Jit fe_jit;
                fe_jit.Init(h.fastmem, 4u << 20);
                const uint64_t p_feget = kGuestBase + 0x5F5D8ull;
                const uint32_t feget_blk[] = {
                    0xD53B4422u, // mrs x2, fpsr (with FPCR==0)
                    kEnd,
                };
                std::memcpy(h.fastmem + p_feget, feget_blk, sizeof(feget_blk));
                CpuState fest{};
                fe_jit.InitState(fest, 0, p_feget, kGuestBase + (8u << 20));
                fe_jit.RunUntilHalt(fest);

                const uint64_t p_feset = kGuestBase + 0x5F5E8ull;
                const uint32_t feset_blk[] = {
                    0xD51B4400u, // msr fpcr, x0 (FZ = 0x01000000)
                    0x1E210802u, // fmul s2, s0, s1 (FLT_MIN * 0.5f -> 0.0f via hardware MXCSR FTZ)
                    kEnd,
                };
                std::memcpy(h.fastmem + p_feset, feset_blk, sizeof(feset_blk));
                fest.pc = p_feset;
                fest.x[0] = 0x01000000ull;
                fest.v[0][0] = 0x00800000ull;
                fest.v[1][0] = 0x3F000000ull;
                fe_jit.RunUntilHalt(fest);
                h.Expect("fegetenv_no_exact_mode", fe_jit.IsFpcrExactMode() ? 1ull : 0ull, 0ull, feset_blk[0]);
                h.Expect("fegetenv_hw_ftz", fest.v[2][0], 0x00000000ull, feset_blk[1]);
                fe_jit.Shutdown();
            }

            // 9a4. Same-region fegetenv() + fesetenv(FZ=1): MRS FPSR under FPCR==0 BEFORE
            //      MSR FPCR=FZ in the SAME block MUST NOT trigger global fpcr_exact_mode_, while
            //      a subsequent MRS FPSR executed under FPCR=FZ DOES enable fpcr_exact_mode_.
            {
                A64Jit fe2_jit;
                fe2_jit.Init(h.fastmem, 4u << 20);
                const uint64_t p_same = kGuestBase + 0x5F5F0ull;
                const uint32_t same_blk[] = {
                    0xD53B4422u, // mrs x2, fpsr (with FPCR==0: fegetenv save)
                    0xD51B4400u, // msr fpcr, x0 (FZ = 0x01000000)
                    0x1E210802u, // fmul s2, s0, s1 (FLT_MIN * 0.5f -> 0.0f via hardware MXCSR FTZ)
                    kEnd,
                };
                std::memcpy(h.fastmem + p_same, same_blk, sizeof(same_blk));
                CpuState s2{};
                fe2_jit.InitState(s2, 0, p_same, kGuestBase + (8u << 20));
                s2.x[0] = 0x01000000ull; // FZ=1
                s2.v[0][0] = 0x00800000ull;
                s2.v[1][0] = 0x3F000000ull;
                fe2_jit.RunUntilHalt(s2);
                h.Expect("fegetenv_same_blk_no_exact", fe2_jit.IsFpcrExactMode() ? 1ull : 0ull, 0ull, same_blk[1]);
                h.Expect("fegetenv_same_blk_hw_ftz", s2.v[2][0], 0x00000000ull, same_blk[2]);

                // Subsequent MRS FPSR while FPCR=FZ MUST enable exact mode.
                const uint64_t p_post = kGuestBase + 0x5F600ull;
                const uint32_t post_blk[] = {
                    0xD53B4423u, // mrs x3, fpsr (under FPCR=FZ)
                    kEnd,
                };
                std::memcpy(h.fastmem + p_post, post_blk, sizeof(post_blk));
                s2.pc = p_post;
                fe2_jit.RunUntilHalt(s2);
                h.Expect("fegetenv_post_fz_exact", fe2_jit.IsFpcrExactMode() ? 1ull : 0ull, 1ull, post_blk[0]);
                fe2_jit.Shutdown();
            }

            // 9b. CTR_EL0 + RMode (RN/RP/RM/RZ) + FRINTI/FRINTX + Vector 4S FADD
            {
                CpuState st{};
                const uint64_t pc = kGuestBase + 0x5F600ull;
                h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
                st.x[0] = 0x00400000ull; // RP (+inf)
                st.x[1] = 0x00800000ull; // RM (-inf)
                st.x[2] = 0x00C00000ull; // RZ (zero)
                st.x[3] = 0ull;          // RN + clear FPSR
                st.v[0][0] = 0x3F800000ull | (0xBF800000ull << 32); // {1.0f, -1.0f}
                st.v[1][0] = 0x33800000ull | (0xB3800000ull << 32); // {2^-24, -2^-24}
                st.v[2][0] = 0x3FC00000ull; // 1.5f
                st.v[3][0] = 0xBF800000ull; // -1.0f
                st.v[4][0] = 0xB3800000ull; // -2^-24
                const uint32_t blk[] = {
                    0xD53B002Au, // mrs x10, ctr_el0
                    0xD51B4400u, // msr fpcr, x0 (RP)
                    0xD51B4423u, // msr fpsr, x3 (0)
                    0x1E212805u, // fadd s5, s0, s1         -> 0x3F800001 (RP)
                    0x4E21D406u, // fadd v6.4s, v0.4s, v1.4s -> lane0=0x3F800001, lane1=0xBF800000
                    0xD53B442Bu, // mrs x11, fpsr           -> IXC (0x10)
                    0xD51B4423u, // msr fpsr, x3 (0)
                    0x1E27C047u, // frinti s7, s2 (1.5f, RP) -> 2.0f (0x40000000), NO IXC!
                    0xD53B442Cu, // mrs x12, fpsr           -> 0
                    0xD51B4401u, // msr fpcr, x1 (RM)
                    0x1E242868u, // fadd s8, s3, s4 (-1 - 2^-24, RM) -> 0xBF800001
                    0xD51B4423u, // msr fpsr, x3 (0)
                    0x1E274049u, // frintx s9, s2 (1.5f, RM) -> 1.0f (0x3F800000), IXC!
                    0xD53B442Du, // mrs x13, fpsr           -> 0x10
                    0xD51B4402u, // msr fpcr, x2 (RZ)
                    0x1E24286Au, // fadd s10, s3, s4 (-1 - 2^-24, RZ) -> 0xBF800000
                    0xD51B4403u, // msr fpcr, x3 (RN)
                    kEnd,
                };
                run_exact(pc, blk, std::size(blk), st);
                h.Expect("ctr_el0_a78c", st.x[10], 0x9444C004ull, blk[0]);
                h.Expect("fpcr_rp_fadd_s", st.v[5][0], 0x3F800001ull, blk[3]);
                h.Expect("fpcr_rp_fadd_4s", st.v[6][0], 0xBF8000003F800001ull, blk[4]);
                h.Expect("fpcr_rp_ixc", st.x[11], 0x10ull, blk[5]);
                h.Expect("fpcr_rp_frinti_val", st.v[7][0], 0x40000000ull, blk[7]);
                h.Expect("fpcr_rp_frinti_fpsr", st.x[12], 0ull, blk[8]);
                h.Expect("fpcr_rm_fadd_s", st.v[8][0], 0xBF800001ull, blk[10]);
                h.Expect("fpcr_rm_frintx_val", st.v[9][0], 0x3F800000ull, blk[12]);
                h.Expect("fpcr_rm_frintx_fpsr", st.x[13], 0x10ull, blk[13]);
                h.Expect("fpcr_rz_fadd_s", st.v[10][0], 0xBF800000ull, blk[15]);
            }

            // 9c. FZ=0/FZ=1 before-rounding tinyness, FZ16=1 (no IDC on FP16 subnormal in, FCVT ignores FZ16),
            //     FMADD 0*Inf+qNaN, FRECPS NaN sign negation, and F64 FRSQRTS under FZ=1
            {
                CpuState st{};
                const uint64_t pc = kGuestBase + 0x5F700ull;
                h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
                st.x[0] = 0ull;          // FZ=0
                st.x[1] = 0x01000000ull; // FZ=1
                st.x[2] = 0x00080000ull; // FZ16=1
                st.v[0][0] = 0x00800000ull; // FLT_MIN
                st.v[1][0] = 0x3F7FFFFFull; // 1.0f - 2^-24 (product = FLT_MIN*(1-2^-24), rounds up to FLT_MIN!)
                st.v[2][0] = 0x00400000ull; // F32 subnormal (FLT_MIN * 0.5)
                st.v[3][0] = 0x00000000ull; // +0.0f / +0.0h
                st.v[4][0] = 0x0200ull;     // F16 subnormal (2^-15)
                st.v[5][0] = 0x0400ull;     // F16 min normal (2^-14)
                st.v[6][0] = 0x3800ull;     // F16 0.5h
                st.v[7][0] = 0x7F800000ull; // +Inf f32
                st.v[8][0] = 0xFFC01234ull; // -qNaN f32
                st.v[9][0] = 0x3F800000ull; // 1.0f
                st.v[10][0] = 0x0010000000000000ull; // DBL_MIN
                const uint32_t blk[] = {
                    // Before-rounding tinyness at FZ=0: FLT_MIN*(1-2^-24) -> FLT_MIN + UFC|IXC (0x18)
                    0xD51B4400u, // msr fpcr, x0 (0)
                    0xD51B4420u, // msr fpsr, x0 (0)
                    0x1E21080Bu, // fmul s11, s0, s1
                    0xD53B442Au, // mrs x10, fpsr           -> 0x18 (UFC|IXC)
                    // Same at FZ=1: flushes to +0.0f with UFC ONLY (0x08, NO IXC!)
                    0xD51B4401u, // msr fpcr, x1 (FZ=1)
                    0xD51B4420u, // msr fpsr, x0 (0)
                    0x1E21080Cu, // fmul s12, s0, s1
                    0xD53B442Bu, // mrs x11, fpsr           -> 0x08 (UFC only)
                    // F32 subnormal input at FZ=1: flushes to +0.0f + IDC (0x80)
                    0xD51B4420u, // msr fpsr, x0 (0)
                    0x1E23284Du, // fadd s13, s2, s3
                    0xD53B442Cu, // mrs x12, fpsr           -> 0x80 (IDC)
                    // F64 FRSQRTS(DBL_MIN, DBL_MIN) at FZ=1 -> 1.5 with IXC ONLY (0x10, NO IDC!)
                    0xD51B4420u, // msr fpsr, x0 (0)
                    0x5EEAFD4Eu, // frsqrts d14, d10, d10
                    0xD53B442Du, // mrs x13, fpsr           -> 0x10 (IXC only)
                    // FZ16=1: subnormal FP16 input -> +0.0h WITHOUT IDC (0x00)
                    0xD51B4402u, // msr fpcr, x2 (FZ16=1)
                    0xD51B4420u, // msr fpsr, x0 (0)
                    0x1EE3288Fu, // fadd h15, h4, h3
                    0xD53B442Eu, // mrs x14, fpsr           -> 0x00 (NO IDC!)
                    // FZ16=1: tiny FP16 output -> +0.0h WITH UFC (0x08)
                    0x1EE608B0u, // fmul h16, h5, h6
                    0xD53B442Fu, // mrs x15, fpsr           -> 0x08 (UFC)
                    // FZ16=1: FCVT S, H and FCVT H, S ignore FZ16!
                    0xD51B4420u, // msr fpsr, x0 (0)
                    0x1EE24091u, // fcvt s17, h4 (2^-15 -> 0x38000000)
                    0x1E23C232u, // fcvt h18, s17 (0x38000000 -> 0x0200)
                    0xD53B4430u, // mrs x16, fpsr           -> 0x00
                    // FMADD 0*Inf + (-qNaN) at DN=0 -> default +qNaN (0x7FC00000) + IOC (0x01)
                    0xD51B4400u, // msr fpcr, x0 (0)
                    0xD51B4420u, // msr fpsr, x0 (0)
                    0x1F072073u, // fmadd s19, s3, s7, s8
                    0xD53B4431u, // mrs x17, fpsr           -> 0x01 (IOC)
                    // FRECPS(-qNaN, 1.0f) at DN=0 -> +qNaN (0x7FC01234, sign negated before NaN check!)
                    0x5E29FD14u, // frecps s20, s8, s9
                    kEnd,
                };
                run_exact(pc, blk, std::size(blk), st);
                h.Expect("fz0_tiny_val", st.v[11][0], 0x00800000ull, blk[2]);
                h.Expect("fz0_tiny_fpsr", st.x[10], 0x18ull, blk[3]);
                h.Expect("fz1_tiny_val", st.v[12][0], 0x00000000ull, blk[6]);
                h.Expect("fz1_tiny_fpsr", st.x[11], 0x08ull, blk[7]);
                h.Expect("fz1_sub_val", st.v[13][0], 0x00000000ull, blk[9]);
                h.Expect("fz1_sub_fpsr", st.x[12], 0x80ull, blk[10]);
                h.Expect("fz1_frsqrts_d_val", st.v[14][0], 0x3FF8000000000000ull, blk[12]);
                h.Expect("fz1_frsqrts_d_fpsr", st.x[13], 0x10ull, blk[13]);
                h.Expect("fz16_sub_val", st.v[15][0], 0x0000ull, blk[16]);
                h.Expect("fz16_sub_no_idc", st.x[14], 0x00ull, blk[17]);
                h.Expect("fz16_tiny_val", st.v[16][0], 0x0000ull, blk[18]);
                h.Expect("fz16_tiny_ufc", st.x[15], 0x08ull, blk[19]);
                h.Expect("fz16_fcvt_sh", st.v[17][0], 0x38000000ull, blk[21]);
                h.Expect("fz16_fcvt_hs", st.v[18][0], 0x0200ull, blk[22]);
                h.Expect("fz16_fcvt_fpsr", st.x[16], 0x00ull, blk[23]);
                h.Expect("fmadd_0inf_qnan", st.v[19][0], 0x7FC00000ull, blk[26]);
                h.Expect("fmadd_0inf_ioc", st.x[17], 0x01ull, blk[27]);
                h.Expect("frecps_nan_neg", st.v[20][0], 0x7FC01234ull, blk[28]);
            }

            // 9d. FPSR.QC (bit 27 = 0x08000000) on inline (SQADD 8B, UQSUB 8H, SQXTN 4H) & helper (SQDMULH 4S)
            {
                CpuState st{};
                const uint64_t pc = kGuestBase + 0x5F800ull;
                h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
                st.x[0] = 0ull;
                st.v[0][0] = 0x000000000000007Full; // 127 (s8)
                st.v[1][0] = 0x0000000000000001ull; // 1 (s8)
                st.v[2][0] = 0x0000000000000000ull; // 0 (u16)
                st.v[3][0] = 0x0000000000000001ull; // 1 (u16)
                st.v[4][0] = 0x0000000000010000ull; // 65536 (s32 -> overflows s16)
                st.v[5][0] = 0x0000000080000000ull; // INT32_MIN
                const uint32_t blk[] = {
                    0xD51B4420u, // msr fpsr, x0
                    0x0E210C06u, // sqadd v6.8b, v0.8b, v1.8b
                    0xD53B442Au, // mrs x10, fpsr -> 0x08000000
                    0xD51B4420u, // msr fpsr, x0
                    0x6E632C47u, // uqsub v7.8h, v2.8h, v3.8h
                    0xD53B442Bu, // mrs x11, fpsr -> 0x08000000
                    0xD51B4420u, // msr fpsr, x0
                    0x0E614888u, // sqxtn v8.4h, v4.4s
                    0xD53B442Cu, // mrs x12, fpsr -> 0x08000000
                    0xD51B4420u, // msr fpsr, x0
                    0x4EA5B4A9u, // sqdmulh v9.4s, v5.4s, v5.4s
                    0xD53B442Du, // mrs x13, fpsr -> 0x08000000
                    kEnd,
                };
                run_exact(pc, blk, std::size(blk), st);
                h.Expect("qc_sqadd_8b", st.x[10], 0x08000000ull, blk[1]);
                h.Expect("qc_uqsub_8h", st.x[11], 0x08000000ull, blk[4]);
                h.Expect("qc_sqxtn_4h", st.x[12], 0x08000000ull, blk[7]);
                h.Expect("qc_sqdmulh_4s", st.x[13], 0x08000000ull, blk[10]);
            }
        }
    }

}

} // namespace mariachii::a64_jit_test
