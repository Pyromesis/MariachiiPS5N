// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


// A64 JIT instruction tests on the Linux host: each case runs one instruction through cpu::A64Jit and
// compares the register file with A64 semantics computed natively.
#include "a64_jit_tests_internal.h"

namespace mariachii::cpu {
std::atomic<uint64_t> test_gpr_borrow_scopes{}, test_vector_borrows{}, test_fp_to_int_calls{};
}


namespace mariachii::a64_jit_test {
namespace {
void TestLiterals(Harness& h) {
    CpuState st{};
    st.x[0] = 0x1111;
    h.Run({0x1C000040u}, st, {0x3F317218u}); // ldr s0, pc+8 (ln 2)
    h.Expect("ldr_s_lit", st.v[0][0], 0x3F317218u, 0x1C000040u);
    h.Expect("ldr_s_gpr", st.x[0], 0x1111, 0x1C000040u); // must not touch X0
    st = {};
    h.Run({0x5C000041u}, st, {0x54442D18u, 0x400921FBu}); // ldr d1, pc+8 (pi)
    h.Expect("ldr_d_lit", st.v[1][0], 0x400921FB54442D18ull, 0x5C000041u);
    st = {};
    h.Run({0x9C000042u}, st, {1, 2, 3, 4}); // ldr q2, pc+8
    h.Expect("ldr_q_lo", st.v[2][0], 0x0000000200000001ull, 0x9C000042u);
    h.Expect("ldr_q_hi", st.v[2][1], 0x0000000400000003ull, 0x9C000042u);
}

void TestScalarArith(Harness& h) {
    struct Op { uint32_t base; int kind; } ops[] = {{0x1E202800u, 0}, {0x1E203800u, 1}, {0x1E200800u, 2}, {0x1E201800u, 3}};
    for (const auto& op : ops) {
        for (double a : kVals) {
            for (double b : {1.5, -2.5, 0.0, 3e9}) {
                for (int is_d = 0; is_d < 2; ++is_d) {
                    const uint32_t insn = op.base | (is_d ? 0x00400000u : 0u) | (1u << 16) | (0u << 5) | 2u; // v2 = v0 op v1
                    CpuState st{};
                    const float fa = static_cast<float>(a), fb = static_cast<float>(b);
                    st.v[0][0] = is_d ? DBits(a) : FBits(fa);
                    st.v[1][0] = is_d ? DBits(b) : FBits(fb);
                    h.Run({insn}, st);
                    auto calc = [&](auto x, auto y) { return op.kind == 0 ? x + y : op.kind == 1 ? x - y : op.kind == 2 ? x * y : x / y; };
                    if (is_d) h.Expect("fp_arith_d", CanonD(st.v[2][0]), CanonD(DBits(calc(a, b))), insn);
                    else h.Expect("fp_arith_s", CanonF(st.v[2][0]), CanonF(FBits(calc(fa, fb))), insn);
                }
            }
        }
    }
    // FMADD / FMSUB / FNMADD / FNMSUB: d3 = f(a = v2, n = v0, m = v1), fused
    const uint32_t fma_base[4] = {0x1F000000u, 0x1F008000u, 0x1F200000u, 0x1F208000u};
    for (int k = 0; k < 4; ++k) {
        for (double n : {1.0000001, 3.7, -2.5}) {
            for (double m : {1.0000003, 1e10, 0.3}) {
                const double a = -1.0;
                const uint32_t insn = fma_base[k] | 0x00400000u | (1u << 16) | (2u << 10) | (0u << 5) | 3u;
                CpuState st{};
                st.v[0][0] = DBits(n); st.v[1][0] = DBits(m); st.v[2][0] = DBits(a);
                h.Run({insn}, st);
                const double want = k == 0 ? std::fma(n, m, a) : k == 1 ? std::fma(-n, m, a) : k == 2 ? std::fma(-n, m, -a) : std::fma(n, m, -a);
                h.Expect("fmadd_d", st.v[3][0], DBits(want), insn);
            }
        }
    }
}

void TestConversions(Harness& h) {
    // Scalar FP -> GPR: rmode/opcode pairs for N, P, M, Z, A (signed and unsigned)
    struct Cv { uint32_t rmode, opc; int mode; bool uns; } cvs[] = {
        {0, 0, 0, false}, {0, 1, 0, true}, {1, 0, 1, false}, {1, 1, 1, true}, {2, 0, 2, false},
        {2, 1, 2, true},  {3, 0, 3, false}, {3, 1, 3, true}, {0, 4, 4, false}, {0, 5, 4, true}};
    for (const auto& cv : cvs) {
        for (double v : kVals) {
            for (int sf = 0; sf < 2; ++sf) {
                for (int is_d = 0; is_d < 2; ++is_d) {
                    const uint32_t insn = 0x1E200000u | (static_cast<uint32_t>(sf) << 31) | (is_d ? 0x00400000u : 0u) |
                                          (cv.rmode << 19) | (cv.opc << 16) | (0u << 5) | 1u; // x1 = cvt(v0)
                    CpuState st{};
                    const float fv = static_cast<float>(v);
                    st.v[0][0] = is_d ? DBits(v) : FBits(fv);
                    h.Run({insn}, st);
                    h.Expect("fcvt_gpr", st.x[1], ToInt(is_d ? v : static_cast<double>(fv), cv.mode, cv.uns, sf != 0), insn);
                }
            }
        }
    }
    // Scalar FRINT N, P, M, Z, A, X, I (opcodes 8..12, 14, 15); X and I use the current mode (nearest even)
    const int frint_mode[] = {0, 1, 2, 3, 4, -1, 0, 0};
    for (uint32_t opc = 8; opc <= 15; ++opc) {
        if (opc == 13) continue;
        for (double v : kVals) {
            for (int is_d = 0; is_d < 2; ++is_d) {
                const uint32_t insn = 0x1E204000u | (is_d ? 0x00400000u : 0u) | (opc << 15) | (0u << 5) | 1u;
                CpuState st{};
                const float fv = static_cast<float>(v);
                st.v[0][0] = is_d ? DBits(v) : FBits(fv);
                h.Run({insn}, st);
                const int mode = frint_mode[opc - 8];
                if (is_d) h.Expect("frint_d", CanonD(st.v[1][0]), CanonD(DBits(RoundMode(v, mode))), insn);
                else h.Expect("frint_s", CanonF(st.v[1][0]), CanonF(FBits(static_cast<float>(RoundMode(fv, mode)))), insn);
            }
        }
    }
    // AdvSIMD 2-reg misc, 4S and 2D: FCVT{N,M,A,P,Z}{S,U} and FRINT{N,M,P,Z,A,X,I}
    struct Vc { uint32_t u, sz_hi, opc; int mode; bool to_int; bool uns; } vcs[] = {
        {0, 0, 0x1A, 0, true, false}, {0, 0, 0x1B, 2, true, false}, {0, 0, 0x1C, 4, true, false}, {0, 1, 0x1A, 1, true, false},
        {0, 1, 0x1B, 3, true, false}, {1, 0, 0x1A, 0, true, true},  {1, 0, 0x1B, 2, true, true},  {1, 0, 0x1C, 4, true, true},
        {1, 1, 0x1A, 1, true, true},  {1, 1, 0x1B, 3, true, true},  {0, 0, 0x18, 0, false, false}, {0, 0, 0x19, 2, false, false},
        {0, 1, 0x18, 1, false, false}, {0, 1, 0x19, 3, false, false}, {1, 0, 0x18, 4, false, false}, {1, 0, 0x19, 0, false, false},
        {1, 1, 0x19, 0, false, false}};
    const double vin[4] = {2.5, -1.5, 3.7, -0.5};
    for (const auto& vc : vcs) {
        for (int is_d = 0; is_d < 2; ++is_d) {
            const uint32_t insn = 0x4E200800u | (vc.u << 29) | (vc.sz_hi << 23) | (is_d ? 0x00400000u : 0u) | (vc.opc << 12) | (0u << 5) | 1u;
            CpuState st{};
            if (is_d) { st.v[0][0] = DBits(vin[0]); st.v[0][1] = DBits(vin[1]); }
            else {
                st.v[0][0] = FBits(static_cast<float>(vin[0])) | (FBits(static_cast<float>(vin[1])) << 32);
                st.v[0][1] = FBits(static_cast<float>(vin[2])) | (FBits(static_cast<float>(vin[3])) << 32);
            }
            h.Run({insn}, st);
            for (int lane = 0; lane < (is_d ? 2 : 4); ++lane) {
                const uint64_t got = is_d ? st.v[1][lane] : ((st.v[1][lane / 2] >> (32 * (lane & 1))) & 0xFFFFFFFFull);
                uint64_t want;
                if (vc.to_int) want = ToInt(vin[lane], vc.mode, vc.uns, is_d != 0);
                else want = is_d ? DBits(RoundMode(vin[lane], vc.mode)) : FBits(static_cast<float>(RoundMode(vin[lane], vc.mode)));
                h.Expect(vc.to_int ? "simd_fcvt" : "simd_frint", got, want, insn);
            }
        }
    }
    // SCVTF / UCVTF from W and X
    for (uint64_t x : {0ull, 1ull, 0x7FFFFFFFull, 0x80000000ull, 0xFFFFFFFFull, 0x8000000000000001ull, 0xFFFFFFFFFFFFFFFFull}) {
        for (int uns = 0; uns < 2; ++uns) {
            for (int sf = 0; sf < 2; ++sf) {
                const uint32_t insn = 0x1E620000u | (static_cast<uint32_t>(sf) << 31) | (static_cast<uint32_t>(uns) << 16) | (0u << 5) | 1u; // d1 = cvtf(x0)
                CpuState st{};
                st.x[0] = x;
                h.Run({insn}, st);
                const double want = sf ? (uns ? static_cast<double>(x) : static_cast<double>(static_cast<int64_t>(x)))
                                       : (uns ? static_cast<double>(static_cast<uint32_t>(x)) : static_cast<double>(static_cast<int32_t>(x)));
                h.Expect("cvtf_d", st.v[1][0], DBits(want), insn);
            }
        }
    }
}

void TestIntegerFlags(Harness& h) {
    for (uint32_t flags = 0; flags < 16; ++flags) {
        const bool n = flags & 8u, z = flags & 4u, c = flags & 2u, v = flags & 1u;
        const bool truth[] = {z, !z, c, !c, n, !n, v, !v, c && !z, !c || z, n == v, n != v,
                              !z && n == v, z || n != v, true, true};
        for (uint32_t cond = 0; cond < 16; ++cond) {
            CpuState st{};
            st.x[0] = flags << 28;
            st.x[1] = 23;
            st.x[2] = 47;
            const uint32_t sel = 0x9A820023u | (cond << 12); // csel x3, x1, x2, cond
            const uint32_t branch = 0x54000040u | cond;       // b.cond +8
            h.Run({0xD51B4200u, sel, branch, 0x91000421u}, st);
            h.Expect("flags_select", st.x[3], truth[cond] ? 23 : 47, sel);
            h.Expect("flags_branch", st.x[1], truth[cond] ? 23 : 24, branch);
            h.Expect("flags_kept", st.nzcv, flags << 28, branch);
        }
    }
    for (unsigned width : {32u, 64u}) {
        const uint64_t sign = 1ull << (width - 1u);
        const uint64_t mask = sign | (sign - 1u);
        const uint64_t values[] = {0, 1, 0xF5, sign - 1, sign, sign + 1, mask};
        for (auto a : values) for (auto b : values) {
            for (uint32_t bits = 0; bits < 8; ++bits) {
                const bool sub = bits & 4u, set = bits & 2u;
                const unsigned carry_in = bits & 1u;
                const uint64_t rhs = sub ? (~b & mask) : b;
                const __uint128_t sum = static_cast<__uint128_t>(a) + rhs + carry_in;
                const uint64_t value = static_cast<uint64_t>(sum) & mask;
                const bool ov = (~(a ^ rhs) & (a ^ value) & sign) != 0;
                const uint32_t flags = ((value & sign) ? 8u : 0u) | (!value ? 4u : 0u) |
                                       ((sum >> width) ? 2u : 0u) | (ov ? 1u : 0u);
                const uint32_t op = 0x1a010002u | ((bits & 6u) << 28) | (width == 64 ? 1u << 31 : 0u);
                CpuState st{};
                st.x[0] = a;
                st.x[1] = b;
                st.x[3] = (9u | (carry_in << 1)) << 28;
                h.Run({0xd51b4203u, op}, st);
                h.Expect("carry_value", st.x[2], value, op);
                h.Expect("carry_nzcv", st.nzcv, set ? flags << 28 : st.x[3], op);
            }
            for (uint32_t op : {0x2B010002u, 0x6B010002u, 0x6A010002u}) {
                const bool sub = op == 0x6B010002u;
                const bool logical = op == 0x6A010002u;
                const uint64_t result = (logical ? (a & b) : sub ? a - b : a + b) & mask;
                const bool carry = !logical && (sub ? a >= b : result < a);
                const bool ov = !logical && ((a ^ result) & (sub ? a ^ b : ~(a ^ b)) & sign);
                const uint32_t flags = ((result & sign) ? 8u : 0u) | (!result ? 4u : 0u) |
                                       (carry ? 2u : 0u) | (ov ? 1u : 0u);
                CpuState st{};
                st.x[0] = a;
                st.x[1] = b;
                if (width == 64) op |= 1u << 31;
                h.Run({op}, st);
                h.Expect("alu_value", st.x[2], result, op);
                h.Expect("alu_nzcv", st.nzcv, flags << 28, op);
                if (logical) continue;
                const bool n = flags & 8u, z = flags & 4u, c = flags & 2u, v = flags & 1u;
                const bool truth[] = {z, !z, c, !c, n, !n, v, !v, c && !z, !c || z,
                                      n == v, n != v, !z && n == v, z || n != v};
                const uint32_t cmp = op | 31u;
                for (uint32_t cond = 0; cond < 14; ++cond) {
                    const uint32_t branch = 0x54000040u | cond;
                    for (bool imm : {false, true}) {
                        if (imm && b > 4095) continue;
                        const uint32_t update = imm ? ((op & 0xc0000000u) | 0x31000000u |
                                                       (static_cast<uint32_t>(b) << 10))
                                                    : ((op & ~31u) | 7u);
                        CpuState test{};
                        test.x[0] = a;
                        test.x[1] = b;
                        h.Run({update, branch, 0x91000442u, 0xd53b4203u}, test);
                        h.Expect("update_value", test.x[imm ? 0 : 7], result, update);
                        h.Expect("update_branch", test.x[2], !truth[cond], branch);
                        h.Expect("update_nzcv", test.x[3], flags << 28, update);
                    }
                    if (!sub) continue;
                    const uint32_t sel = 0x9a810002u | (cond << 12); // csel x2, x0, x1, cond
                    st.x[2] = 0;
                    h.Run({cmp, branch, 0x91000442u, 0xd53b4203u}, st);
                    h.Expect("cmp_branch", st.x[2], !truth[cond], branch);
                    h.Expect("branch_mrs", st.x[3], flags << 28, branch);
                    h.Run({cmp, sel, 0xd53b4203u}, st);
                    h.Expect("cmp_select", st.x[2], truth[cond] ? a : b, sel);
                    h.Expect("select_mrs", st.x[3], flags << 28, sel);
                }
            }
        }
    }
}

void TestFastSvcFlags(Harness& h) {
    uint32_t observed = 0;
    h.jit.SetFastSvcCallback([](CpuState* s, uint32_t svc, void* p) {
        *static_cast<uint32_t*>(p) = s->nzcv | svc;
        s->nzcv = 0x90000000u;
        return true;
    }, &observed);
    CpuState st{};
    // cmp x0,x1; csel x2,x0,x1,eq; svc #0xc; mrs x3,nzcv
    constexpr uint32_t svc = 0xd4000181u;
    h.Run({0xeb01001fu, 0x9a810002u, svc, 0xd53b4203u}, st);
    h.Expect("svc_in", observed, 0x6000000cu, svc);
    h.Expect("svc_out", st.x[3], 0x90000000u, svc);
    h.Expect("svc_exit", st.nzcv, 0x90000000u, svc);
    h.jit.SetFastSvcCallback(nullptr, nullptr);
}

void TestGprForwarding(Harness& h) {
    // Mixed W/X chains exercise pinned and spilled registers, overlapping
    // destinations and stale aliases. Check every live register at exit.
    uint32_t seed = 0x452af5d3u;
    const auto pick = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (unsigned case_no = 0; case_no < 128; ++case_no) {
        uint32_t code[49];
        uint64_t expected[31];
        CpuState state{};
        h.jit.InitState(state, 0, h.next_pc, kGuestBase + (8u << 20));
        for (unsigned i = 0; i < 31; ++i) {
            const uint64_t hi = pick();
            state.x[i] = expected[i] = (hi << 32) | pick();
        }
        uint32_t last = pick() % 31;
        for (int i = 0; i < 48; ++i) {
            const auto dst = pick() % 31;
            const auto a = (pick() & 1) ? last : pick() % 31;
            const auto b = (pick() & 1) ? last : pick() % 31;
            const auto bit = pick() & 0x80000000u;
            const auto op = pick() % 5;
            const auto shift = pick() % 4;
            uint32_t word = bit | (a << 5) | dst;
            if (op < 2) {
                const auto imm = pick() & 4095;
                word |= (op == 0 ? 0x11000000u : 0x51000000u) | (imm << 10);
                expected[dst] = op == 0 ? expected[a] + imm : expected[a] - imm;
            } else {
                word |= (b << 16) | (shift << 10);
                const auto rhs = expected[b] << shift;
                if (op == 2) { word |= 0x0b000000u; expected[dst] = expected[a] + rhs; }
                if (op == 3) { word |= 0x4b000000u; expected[dst] = expected[a] - rhs; }
                if (op == 4) { word |= 0x4a000000u; expected[dst] = expected[a] ^ rhs; }
            }
            if (!bit) expected[dst] &= 0xffffffffull;
            code[i] = word;
            last = dst;
        }
        code[48] = kEnd;
        std::memcpy(h.fastmem + h.next_pc, code, sizeof(code));
        h.next_pc += 256;
        h.Expect("copy_exit", static_cast<uint64_t>(h.jit.RunUntilHalt(state)),
                 static_cast<uint64_t>(HaltReason::Svc), code[0]);
        for (unsigned i = 0; i < 31; ++i) h.Expect("copy_chain", state.x[i], expected[i], code[0]);
    }
    {
        using namespace mariachii::cpu;
        uint8_t block[512]{};
        X64Emitter e(block, sizeof(block));
        e.RememberGpr(7, RCX);
        e.StoreGpr(4, RAX, 0);
        e.LoadIndexed32(RDX, R15, RCX, 16);
        e.Lea(R8, RDX, 32, true);
        h.Expect("survive_load", e.ForwardGpr(7, RDX, true), true, 0);
        h.Expect("survive_lea", e.ForwardGpr(4, R8, true), true, 0);
        e.AddImm32(RCX, 1, false);
        h.Expect("clobber_low", e.ForwardGpr(7, RDX, true), false, 0);
        e.RememberGpr(4, RCX);
        e.Load64(RCX, R14, 32);
        h.Expect("no_old_alias", e.ForwardGpr(4, RDX, true), false, 0);
        e.RememberGpr(5, RAX);
        e.Emit8(0x90);
        e.Mov(R8, RDX, true);
        h.Expect("raw_barrier", e.ForwardGpr(5, RCX, false), false, 0);
        e.RememberGpr(6, RCX);
        e.ForgetGpr();
        e.RememberGpr(9, RAX);
        h.Expect("join_barrier", e.ForwardGpr(6, RDX, true), false, 0);
        e.Store64(R14, 0, R8);
        h.Expect("state_barrier", e.ForwardGpr(9, R8, true), false, 0);
        e.RememberGpr(5, RAX);
        e.RememberGpr(6, R8);
        e.RememberGpr(7, R10);
        e.StoreIndexed8(R15, RCX, 3, RAX);
        e.MovdquStoreIndexed(R15, RDX, 8, XMM0);
        e.CallDirtyTracker(0);
        h.Expect("dirty_addr_clobber", e.ForwardGpr(6, RDX, true), false, 0);
        h.Expect("dirty_tmp_clobber", e.ForwardGpr(7, RDX, true), false, 0);
        h.Expect("store_src_live", e.ForwardGpr(5, RAX, true), true, 0);
        h.Expect("noop_src_live", e.ForwardGpr(5, RDX, true), true, 0);
        e.StoreIndexed64(R14, RCX, 0, RAX);
        h.Expect("indexed_state_barrier", e.ForwardGpr(5, RDX, true), false, 0);
        e.RememberGpr(8, RDX);
        e.CallRel32Imm(0);
        e.CallDirtyTracker(0);
        h.Expect("unmodelled_call", e.ForwardGpr(8, RAX, true), false, 0);
    }
    for (uint32_t take : {0u, 1u}) {
        CpuState st{};
        st.x[0] = take;
        st.x[1] = 0x20000001bull;
        // mov x4,#17; cbz x0,+8; add x4,x1,#1; add x2,x4,#5
        h.Run({0xd2800224u, 0xb4000040u, 0x91000424u, 0x91001482u}, st);
        h.Expect("copy_join", st.x[2], take ? st.x[1] + 6 : 22, 0xb4000040u);
        h.Expect("copy_stored", st.x[4], take ? st.x[1] + 1 : 17, 0x91000424u);
        // An unpinned 32-bit result must be extended before a 64-bit read.
        h.Run({0x11000424u, 0x91001482u}, st);
        h.Expect("copy_w_x", st.x[2], 33, 0x11000424u);
        h.Run({0x91000424u, 0x11001482u}, st);
        h.Expect("copy_x_w", st.x[2], 33, 0x11001482u);
        h.Expect("copy_preserve", st.x[4], st.x[1] + 1, 0x11001482u);
    }
}

void TestCompare(Harness& h) {
    for (double a : {1.0, 2.0, -0.0, std::numeric_limits<double>::quiet_NaN()}) {
        for (double b : {1.0, 2.0, 0.0, std::numeric_limits<double>::quiet_NaN()}) {
            const uint32_t nzcv = (std::isnan(a) || std::isnan(b)) ? 0x3u : a == b ? 0x6u : a < b ? 0x8u : 0x2u;
            const bool n = nzcv & 8u, z = nzcv & 4u, c = nzcv & 2u, v = nzcv & 1u;
            const bool conds[14] = {z, !z, c, !c, n, !n, v, !v, c && !z, !c || z, n == v, n != v, !z && n == v, z || n != v};
            for (uint32_t cond = 0; cond < 14; ++cond) {
                const uint32_t fcmp = 0x1E602000u | (1u << 16) | (0u << 5);         // fcmp d0, d1
                const uint32_t cset = 0x1A9F07E0u | ((cond ^ 1u) << 12) | 2u;       // cset w2, cond
                CpuState st{};
                st.v[0][0] = DBits(a); st.v[1][0] = DBits(b);
                h.Run({fcmp, cset}, st);
                h.Expect("fcmp_cset", st.x[2], conds[cond] ? 1u : 0u, fcmp | cond);
            }
        }
    }
}

} // namespace
} // namespace mariachii::a64_jit_test

using namespace mariachii::a64_jit_test;

void TestPackedInteger(Harness& h) {
    using Bytes = std::array<uint8_t, 16>;
    auto load = [](const void* p, unsigned offset, unsigned bytes) {
        uint64_t result = 0;
        std::memcpy(&result, static_cast<const uint8_t*>(p) + offset, bytes);
        return result;
    };
    auto check = [&](const char* what, uint32_t op, CpuState& st, Bytes result) {
        h.Run({op}, st);
        for (unsigned j = 0; j < 2; ++j)
            h.Expect(what, st.v[op & 31u][j], load(result.data(), 8 * j, 8), op);
    };
    auto init = [](CpuState& st) {
        for (unsigned v = 0; v < 32; ++v) {
            st.v[v][0] = 0xffff80007fff0041ull ^ (v * 0x5010040401ull);
            st.v[v][1] = 0x80018080ff00ff7full + v * 0x100101ull;
        }
    };
    for (unsigned sz = 0; sz < 3; ++sz) {
        const unsigned bytes = 1u << sz;
        for (unsigned q : {0u, 1u}) for (unsigned u : {0u, 1u}) for (unsigned rd : {0u, 17u}) {
            for (unsigned sh = 0; sh <= 8 * bytes; ++sh) {
                CpuState st{};
                init(st);
                if (rd == 17u) st.v[0][1] = UINT64_MAX;
                Bytes out{};
                if (q) std::memcpy(out.data(), st.v[rd], 8);
                const uint32_t op = sh ? 0x0f008400u | ((16 * bytes - sh) << 16) | (u << 11) :
                                         0x0e212800u | (sz << 22);
                for (unsigned j = 0; j < 8; j += bytes) {
                    const uint64_t x = load(st.v[0], 2 * j, bytes * 2);
                    const uint64_t y = (x + (u && sh ? 1ull << (sh - 1) : 0ull)) >> sh;
                    std::memcpy(out.data() + q * 8 + j, &y, bytes);
                }
                check("narrow", op | (q << 30) | rd, st, out);
            }
            for (unsigned acc : {0u, 1u}) {
                CpuState st{};
                init(st);
                Bytes out{};
                const unsigned op = 0x0e202800u | (sz << 22) | (u << 29) | (q << 30) | (acc << 14) | rd;
                for (unsigned j = 0; j < (q ? 16u : 8u); j += 2 * bytes) {
                    uint64_t x = acc ? load(st.v[rd], j, 2 * bytes) : 0u;
                    for (unsigned off : {j, j + bytes}) {
                        uint64_t elem = load(st.v[0], off, bytes);
                        if (!u && (elem >> (8 * bytes - 1))) elem |= UINT64_MAX << (8 * bytes);
                        x += elem;
                    }
                    std::memcpy(out.data() + j, &x, 2 * bytes);
                }
                check("pair_long", op, st, out);
            }
        }
    }
    for (unsigned len = 1; len <= 4; ++len) for (unsigned keep : {0u, 1u})
        for (unsigned q : {0u, 1u}) for (unsigned rd : {0u, 31u, 23u, 7u}) {
            CpuState st{};
            init(st);
            const Bytes index{0, 15, 16, 31, 32, 47, 48, 63, 64, 65, 127, 128, 255, 12, 56, 27};
            std::memcpy(st.v[7], index.data(), 16);
            Bytes out{};
            for (unsigned j = 0; j < (q ? 16u : 8u); ++j) {
                const unsigned idx = index[j];
                if (idx < len * 16)
                    out[j] = load(st.v[(31u + idx / 16) & 31u], idx & 15u, 1);
                else if (keep) out[j] = load(st.v[rd], j, 1);
            }
            check("table", 0x0e0703e0u | (q << 30) | ((len - 1) << 13) | (keep << 12) | rd, st, out);
        }
}

void TestDirtyPageTracking(Harness& h) {
    // Dedicated JIT instance with an 8 MiB dirty-page table attached BEFORE block compilation.
    std::vector<uint8_t> dirty(mariachii::cpu::kDirtyPageEntries, 0u);
    A64Jit djit;
    djit.SetDirtyPageTable(dirty.data());
    if (!djit.Init(h.fastmem, 4u << 20)) {
        h.Fail("dp_init", 0, 1, 0);
        return;
    }

    // Use pages inside h.map (guest VA kGuestBase + 0x200000 .. +0x240000) for store targets.
    const uint64_t code_base = kGuestBase + 0x100000ull;
    const uint64_t data_base = kGuestBase + 0x200000ull;
    uint64_t pc = code_base;

    auto run_dp = [&](std::initializer_list<uint32_t> code, CpuState& st) {
        std::vector<uint32_t> prog(code);
        prog.push_back(kEnd);
        std::memcpy(h.fastmem + pc, prog.data(), prog.size() * 4u);
        const uint64_t saved_x[8] = {st.x[0], st.x[1], st.x[2], st.x[3], st.x[4], st.x[5], st.x[6], st.x[7]};
        uint64_t saved_v[4][2];
        std::memcpy(saved_v, st.v, sizeof(saved_v));
        djit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        std::memcpy(st.x, saved_x, sizeof(saved_x));
        std::memcpy(st.v, saved_v, sizeof(saved_v));
        const HaltReason halt = djit.RunUntilHalt(st);
        h.Expect("dp_halt", static_cast<uint64_t>(halt), static_cast<uint64_t>(HaltReason::Svc), *code.begin());
        pc += (prog.size() * 4u + 63u) & ~63ull;
    };
    auto pg_idx = [](uint64_t va) -> size_t {
        return static_cast<size_t>((va >> mariachii::cpu::kDirtyPageShift) & (mariachii::cpu::kDirtyPageEntries - 1u));
    };
    constexpr uint32_t kSh = mariachii::cpu::kDirtyPageShift;
    constexpr uint64_t kSz = mariachii::cpu::kDirtyPageSize;
    auto clear_window = [&]() {
        for (uint64_t p = 0; p < 32u; ++p) dirty[pg_idx(data_base + (p << kSh))] = 0u;
    };

    // 1. STR (64-bit), STRB (8-bit), STRH (16-bit), STUR (negative disp), STP (16-byte pair), ST1 (16-byte SIMD)
    struct StoreCase {
        const char* name;
        uint32_t insn;
        uint64_t addr_off;
        uint64_t page;
    };
    const StoreCase cases[] = {
        {"str_x",   0xF9000001u, 0x000u, 1u}, // str  x1, [x0]
        {"strb_w",  0x39000001u, 0x010u, 2u}, // strb w1, [x0]
        {"strh_w",  0x79000001u, 0x020u, 3u}, // strh w1, [x0]
        {"stur_x",  0xF81F8001u, 0x040u, 4u}, // stur x1, [x0, #-8]
        {"stp_x",   0xA9000801u, 0x080u, 5u}, // stp  x1, x2, [x0]
        {"st1_16b", 0x4C007800u, 0x100u, 6u}, // st1  {v0.16b}, [x0]
        {"dc_zva",  0xD50B7420u, 0x200u, 7u}, // dc   zva, x0
    };
    for (const auto& tc : cases) {
        clear_window();
        CpuState st{};
        st.x[0] = data_base + (tc.page << kSh) + tc.addr_off;
        st.x[1] = 0x1122334455667788ull;
        st.x[2] = 0x99AABBCCDDEEFF00ull;
        st.v[0][0] = 0xCAFEBABE12345678ull;
        st.v[0][1] = 0xDEADBEEF87654321ull;
        run_dp({tc.insn}, st);
        h.Expect(tc.name, dirty[pg_idx(data_base + (tc.page << kSh))], 1u, tc.insn);
        h.Expect("dp_adj_clean", dirty[pg_idx(data_base + ((tc.page + 1u) << kSh))], 0u, tc.insn);
    }

    // 2. Exclusive store (LDXR + STXR), LSE CAS (64-bit), LSE CASP (64-bit pair)
    {
        clear_window();
        const uint64_t a_ex = data_base + (8ull << kSh);
        std::memset(h.fastmem + a_ex, 0, 64);
        CpuState st{};
        st.x[0] = a_ex;
        st.x[1] = 0xAABBCCDD11223344ull;
        run_dp({0xC85F7C02u, 0xC8037C01u}, st);
        h.Expect("stxr_ok", st.x[3], 0u, 0xC8037C01u);
        h.Expect("stxr_dp", dirty[pg_idx(a_ex)], 1u, 0xC8037C01u);
    }
    {
        clear_window();
        const uint64_t a_cas = data_base + (9ull << kSh);
        const uint64_t init_v = 0x1234ull;
        std::memcpy(h.fastmem + a_cas, &init_v, 8);
        CpuState st{};
        st.x[0] = a_cas;
        st.x[1] = 0x5678ull;
        st.x[2] = 0x1234ull;
        run_dp({0xC8A27C01u}, st);
        uint64_t got_v = 0;
        std::memcpy(&got_v, h.fastmem + a_cas, 8);
        h.Expect("cas_val", got_v, 0x5678ull, 0xC8A27C01u);
        h.Expect("cas_dp", dirty[pg_idx(a_cas)], 1u, 0xC8A27C01u);
    }
    {
        clear_window();
        const uint64_t a_casp = data_base + (10ull << kSh);
        const uint64_t init_p[2] = {0x1111ull, 0x2222ull};
        std::memcpy(h.fastmem + a_casp, init_p, 16);
        CpuState st{};
        st.x[4] = a_casp;
        st.x[0] = 0x3333ull; st.x[1] = 0x4444ull;
        st.x[2] = 0x1111ull; st.x[3] = 0x2222ull;
        run_dp({0x48227C80u}, st);
        uint64_t got_p[2]{};
        std::memcpy(got_p, h.fastmem + a_casp, 16);
        h.Expect("casp_lo", got_p[0], 0x3333ull, 0x48227C80u);
        h.Expect("casp_hi", got_p[1], 0x4444ull, 0x48227C80u);
        h.Expect("casp_dp", dirty[pg_idx(a_casp)], 1u, 0x48227C80u);
    }

    // 3. Cross-page unaligned 8-byte store spanning page 12 and page 13
    {
        clear_window();
        const uint64_t p12 = data_base + (12ull << kSh);
        const uint64_t p13 = data_base + (13ull << kSh);
        CpuState st{};
        st.x[0] = p12 + (kSz - 4ull);
        st.x[1] = 0xFEDCBA9876543210ull;
        run_dp({0xF9000001u}, st); // str x1, [x0]
        h.Expect("cross_p0", dirty[pg_idx(p12)], 1u, 0xF9000001u);
        h.Expect("cross_p1", dirty[pg_idx(p13)], 1u, 0xF9000001u);
        h.Expect("cross_p2_clean", dirty[pg_idx(data_base + (14ull << kSh))], 0u, 0xF9000001u);

        // Exact 1-store fast-path boundary: 8-byte store at +(kSz-8) stays in p12; +(kSz-7) crosses into p13.
        clear_window();
        st = {};
        st.x[0] = p12 + (kSz - 8ull);
        st.x[1] = 0x1122334455667788ull;
        run_dp({0xF9000001u}, st);
        h.Expect("edge_stay_p0", dirty[pg_idx(p12)], 1u, 0xF9000001u);
        h.Expect("edge_stay_p1_clean", dirty[pg_idx(p13)], 0u, 0xF9000001u);

        clear_window();
        st = {};
        st.x[0] = p12 + (kSz - 7ull);
        st.x[1] = 0x1122334455667788ull;
        run_dp({0xF9000001u}, st);
        h.Expect("edge_cross_p0", dirty[pg_idx(p12)], 1u, 0xF9000001u);
        h.Expect("edge_cross_p1_dirty", dirty[pg_idx(p13)], 1u, 0xF9000001u);
    }

    // 3b. Explicit 16 KiB dirty-page boundary (0x3FF8) and 64 KiB memory-unit boundary (0xFFF8)
    //     straddles across STR, STP, ST1, STXR, and STXP (written bytes + both page bits).
    {
        const uint64_t bbase = data_base + 0x80000ull; // 64 KiB-aligned inside h.map
        auto clear_b = [&]() {
            for (uint64_t off = 0; off < 0x30000ull; off += kSz) {
                dirty[pg_idx(bbase + off)] = 0u;
            }
            std::memset(h.fastmem + bbase, 0xAA, 0x20000u);
        };
        const uint64_t bounds[] = {0x4000ull, 0x10000ull};
        for (uint64_t bnd : bounds) {
            const uint64_t lo_va = bbase + bnd - 8ull;
            const uint64_t hi_va = bbase + bnd;
            // STR X1, [X0] at bnd-4 (4 bytes in lo, 4 bytes in hi)
            clear_b();
            {
                CpuState st{};
                st.x[0] = bbase + bnd - 4ull;
                st.x[1] = 0x1122334455667788ull;
                run_dp({0xF9000001u}, st);
                uint64_t got = 0;
                std::memcpy(&got, h.fastmem + bbase + bnd - 4ull, 8);
                h.Expect("straddle_str_val", got, 0x1122334455667788ull, 0xF9000001u);
                h.Expect("straddle_str_lo", dirty[pg_idx(lo_va)], 1u, 0xF9000001u);
                h.Expect("straddle_str_hi", dirty[pg_idx(hi_va)], 1u, 0xF9000001u);
            }
            // STP X1, X2, [X0] at bnd-8 (8 bytes in lo, 8 bytes in hi)
            clear_b();
            {
                CpuState st{};
                st.x[0] = lo_va;
                st.x[1] = 0x0102030405060708ull;
                st.x[2] = 0x1112131415161718ull;
                run_dp({0xA9000801u}, st);
                uint64_t g0 = 0, g1 = 0;
                std::memcpy(&g0, h.fastmem + lo_va, 8);
                std::memcpy(&g1, h.fastmem + hi_va, 8);
                h.Expect("straddle_stp_lo_val", g0, 0x0102030405060708ull, 0xA9000801u);
                h.Expect("straddle_stp_hi_val", g1, 0x1112131415161718ull, 0xA9000801u);
                h.Expect("straddle_stp_lo", dirty[pg_idx(lo_va)], 1u, 0xA9000801u);
                h.Expect("straddle_stp_hi", dirty[pg_idx(hi_va)], 1u, 0xA9000801u);
            }
            // ST1 {V0.16B}, [X0] at bnd-8 (8 bytes in lo, 8 bytes in hi)
            clear_b();
            {
                CpuState st{};
                st.x[0] = lo_va;
                st.v[0][0] = 0xCAFEBABE12345678ull;
                st.v[0][1] = 0xDEADBEEF87654321ull;
                run_dp({0x4C007800u}, st);
                uint64_t g0 = 0, g1 = 0;
                std::memcpy(&g0, h.fastmem + lo_va, 8);
                std::memcpy(&g1, h.fastmem + hi_va, 8);
                h.Expect("straddle_st1_lo_val", g0, 0xCAFEBABE12345678ull, 0x4C007800u);
                h.Expect("straddle_st1_hi_val", g1, 0xDEADBEEF87654321ull, 0x4C007800u);
                h.Expect("straddle_st1_lo", dirty[pg_idx(lo_va)], 1u, 0x4C007800u);
                h.Expect("straddle_st1_hi", dirty[pg_idx(hi_va)], 1u, 0x4C007800u);
            }
            // LDXR X2, [X0]; STXR W3, X1, [X0] at bnd-4 (4 bytes in lo, 4 bytes in hi)
            clear_b();
            {
                CpuState st{};
                st.x[0] = bbase + bnd - 4ull;
                st.x[1] = 0xAABBCCDDEEFF0011ull;
                run_dp({0xC85F7C02u, 0xC8037C01u}, st);
                uint64_t got = 0;
                std::memcpy(&got, h.fastmem + bbase + bnd - 4ull, 8);
                h.Expect("straddle_stxr_ok", st.x[3], 0u, 0xC8037C01u);
                h.Expect("straddle_stxr_val", got, 0xAABBCCDDEEFF0011ull, 0xC8037C01u);
                h.Expect("straddle_stxr_lo", dirty[pg_idx(lo_va)], 1u, 0xC8037C01u);
                h.Expect("straddle_stxr_hi", dirty[pg_idx(hi_va)], 1u, 0xC8037C01u);
            }
            // LDXP X2, X4, [X0]; STXP W3, X1, X5, [X0]: AArch64/x64 require 16-byte alignment,
            // so verify exact page edges at bnd-16 (lo only) and bnd (hi only).
            clear_b();
            {
                const uint64_t lo16 = bbase + bnd - 16ull;
                CpuState st{};
                st.x[0] = lo16;
                st.x[1] = 0x2233445566778899ull;
                st.x[5] = 0x9988776655443322ull;
                run_dp({0xC87F1002u, 0xC8231401u}, st);
                uint64_t g0 = 0, g1 = 0;
                std::memcpy(&g0, h.fastmem + lo16, 8);
                std::memcpy(&g1, h.fastmem + lo16 + 8ull, 8);
                h.Expect("edge_stxp_lo_ok", st.x[3], 0u, 0xC8231401u);
                h.Expect("edge_stxp_lo_v0", g0, 0x2233445566778899ull, 0xC8231401u);
                h.Expect("edge_stxp_lo_v1", g1, 0x9988776655443322ull, 0xC8231401u);
                h.Expect("edge_stxp_lo_dirty", dirty[pg_idx(lo16)], 1u, 0xC8231401u);
                h.Expect("edge_stxp_hi_clean", dirty[pg_idx(hi_va)], 0u, 0xC8231401u);
            }
            clear_b();
            {
                CpuState st{};
                st.x[0] = hi_va;
                st.x[1] = 0x33445566778899AAull;
                st.x[5] = 0xAA99887766554433ull;
                run_dp({0xC87F1002u, 0xC8231401u}, st);
                uint64_t g0 = 0, g1 = 0;
                std::memcpy(&g0, h.fastmem + hi_va, 8);
                std::memcpy(&g1, h.fastmem + hi_va + 8ull, 8);
                h.Expect("edge_stxp_hi_ok", st.x[3], 0u, 0xC8231401u);
                h.Expect("edge_stxp_hi_v0", g0, 0x33445566778899AAull, 0xC8231401u);
                h.Expect("edge_stxp_hi_v1", g1, 0xAA99887766554433ull, 0xC8231401u);
                h.Expect("edge_stxp_lo_clean", dirty[pg_idx(lo_va)], 0u, 0xC8231401u);
                h.Expect("edge_stxp_hi_dirty", dirty[pg_idx(hi_va)], 1u, 0xC8231401u);
            }
        }
    }

    // 4. 3-state (0 -> 1 -> 2 -> 0) concurrent-write safety:
    {
        clear_window();
        const size_t i15 = pg_idx(data_base + (15ull << kSh));
        const size_t i16 = pg_idx(data_base + (16ull << kSh));
        dirty[i15] = 2u;
        dirty[i16] = 2u;
        CpuState st{};
        st.x[0] = data_base + (15ull << kSh) + 0x100u;
        st.x[1] = 0x42ull;
        run_dp({0xF9000001u}, st);
        uint8_t exp15 = 2u, exp16 = 2u;
        __atomic_compare_exchange_n(&dirty[i15], &exp15, 0u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        __atomic_compare_exchange_n(&dirty[i16], &exp16, 0u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        h.Expect("cas3_conc_kept", dirty[i15], 1u, 0xF9000001u);
        h.Expect("cas3_clean_clr", dirty[i16], 0u, 0xF9000001u);
    }

    // 5. MarkGuestDirtyPages helper across multi-page & boundary spans
    {
        clear_window();
        const uint64_t base_s = data_base + (20ull << kSh) + (kSz - 0x100u);
        mariachii::cpu::MarkGuestDirtyPages(dirty.data(), base_s, 2ull * kSz + 0x200ull); // touches pages 20..23
        h.Expect("mark_p20", dirty[pg_idx(data_base + (20ull << kSh))], 1u, 0u);
        h.Expect("mark_p21", dirty[pg_idx(data_base + (21ull << kSh))], 1u, 0u);
        h.Expect("mark_p22", dirty[pg_idx(data_base + (22ull << kSh))], 1u, 0u);
        h.Expect("mark_p23", dirty[pg_idx(data_base + (23ull << kSh))], 1u, 0u);
        h.Expect("mark_p24_clean", dirty[pg_idx(data_base + (24ull << kSh))], 0u, 0u);
    }

    // 6. Rotating indirect dirty_pages_ptr (zero-RFO multi-table mode)
    {
        std::vector<uint8_t> d0(mariachii::cpu::kDirtyPageEntries, 0u);
        std::vector<uint8_t> d1(mariachii::cpu::kDirtyPageEntries, 0u);
        std::atomic<uint8_t*> active_dp{d0.data()};
        A64Jit rjit;
        rjit.SetDirtyPageTablePtr(&active_dp);
        if (!rjit.Init(h.fastmem, 4u << 20)) {
            h.Fail("rdp_init", 0, 1, 0);
            return;
        }
        const uint64_t rpc = code_base + 0x40000ull;
        const uint32_t prog[2] = {0xF9000001u, kEnd}; // str x1, [x0]; svc #0
        std::memcpy(h.fastmem + rpc, prog, sizeof(prog));
        const uint64_t a0 = data_base + (25ull << kSh) + 0x40u;
        const uint64_t a1 = data_base + (26ull << kSh) + 0x40u;
        CpuState st{};
        rjit.InitState(st, 0, rpc, kGuestBase + (8u << 20));
        st.x[0] = a0; st.x[1] = 0xAA55ull;
        rjit.RunUntilHalt(st);
        h.Expect("rdp_t0_hit", d0[pg_idx(a0)], 1u, 0xF9000001u);
        h.Expect("rdp_t1_clean", d1[pg_idx(a0)], 0u, 0xF9000001u);
        // Flip active pointer without recompiling block -> subsequent store must land in d1!
        active_dp.store(d1.data(), std::memory_order_release);
        rjit.InitState(st, 0, rpc, kGuestBase + (8u << 20));
        st.x[0] = a1; st.x[1] = 0x55AAull;
        rjit.RunUntilHalt(st);
        h.Expect("rdp_t1_hit", d1[pg_idx(a1)], 1u, 0xF9000001u);
        h.Expect("rdp_t0_clean", d0[pg_idx(a1)], 0u, 0xF9000001u);
        // Two byte stores form a variable-width span. Exercise the shared
        // dirty stubs from a nested guest call and rotate tables without
        // recompiling that call. Include the first inline-only width.
        auto& cfg = mariachii::hot::GlobalHotConfig();
        for (unsigned compact = 0; compact <= 1; ++compact) {
            if (!cfg.StageTransaction({{"jit_compact_marks", compact ? "1" : "0"}}) ||
                !cfg.CommitAtFrameBoundary(compact + 1)) {
                h.Fail("rdp_toggle", 0, 1, 0);
                break;
            }
            for (uint32_t width = 1; width <= 65; ++width) {
                const auto entry = rpc + 64u * (width + compact * 128u);
                const uint32_t code[] = {
                    0x94000002u, kEnd,  // bl +8
                    0x39000001u, 0x39000002u | ((width - 1u) << 10), // strb w1/w2
                    0xD65F03C0u, // ret
                };
                std::memcpy(h.fastmem + entry, code, sizeof(code));
                for (uint32_t cross = 0; cross < 2; ++cross) {
                    const auto boundary = data_base + (17ull << kSh);
                    const size_t next = pg_idx(boundary);
                    const auto start = boundary - width + cross;
                    auto& table = cross ? d1 : d0;
                    auto& other = cross ? d0 : d1;
                    table[next - 1] = 2;
                    table[next] = other[next - 1] = other[next] = 0;
                    active_dp.store(table.data(), std::memory_order_release);
                    rjit.InitState(st, 0, entry, kGuestBase + (8u << 20));
                    st.x[0] = start;
                    st.x[1] = 0x55;
                    st.x[2] = 0xAA;
                    const auto halt = rjit.RunUntilHalt(st);
                    h.Expect("rdp_ret", halt == HaltReason::Svc, 1u, width);
                    h.Expect("rdp_first", table[next - 1], cross && width == 1 ? 2u : 1u, width);
                    h.Expect("rdp_cross", table[next], cross, width);
                    h.Expect("rdp_inactive", other[next - 1] | other[next], 0u, width);
                    h.Expect("rdp_data", h.fastmem[start + width - 1], 0xAA, width);
                }
            }
        }
        cfg.StageRestoreBaseline();
        cfg.CommitAtFrameBoundary(3);
    }
}

void TestHwCallRet(Harness& h) {
    auto enc_b = [](int32_t delta_insns, bool is_bl) -> uint32_t {
        return (is_bl ? 0x94000000u : 0x14000000u) | (static_cast<uint32_t>(delta_insns) & 0x03FFFFFFu);
    };
    auto place = [&](uint64_t pc, std::initializer_list<uint32_t> code) {
        std::vector<uint32_t> v(code);
        std::memcpy(h.fastmem + pc, v.data(), v.size() * 4u);
    };
    const uint64_t base = (h.next_pc + 0xFFFull) & ~0xFFFull;
    h.next_pc = base + 0x8000ull;

    // The first caller compiles the callee. A second caller can reuse its
    // straight-line body, preserving both the callee's PC and the new LR.
    {
        const uint64_t fn = base + 0x6400u;
        const uint64_t mem = kGuestBase + 0x280000u;
        place(fn, {0xAA1E03E2u, 0x10000003u, 0xB9400020u, 0x91001400u, 0xD65F03C0u});
        const auto before = h.jit.InlinedCalls();
        for (int i = 1; i <= 2; ++i) {
            const auto caller = fn + 0x100u * i;
            place(caller, {enc_b(-64 * i, true), kEnd});
            place(mem, {uint32_t(7 + i)});
            CpuState st{};
            h.jit.InitState(st, 0, caller, kGuestBase + (8u << 20));
            st.x[1] = mem;
            const auto halt = h.jit.RunUntilHalt(st);
            h.Expect("leaf_exit", halt == HaltReason::Svc, 1, 0);
            h.Expect("leaf_load", st.x[0], 12 + i, 0);
            h.Expect("leaf_lr", st.x[2], caller + 4, 0);
            h.Expect("leaf_pc", st.x[3], fn + 4, 0);
        }
        h.Expect("leaf_inlined", h.jit.InlinedCalls() - before, 1, 0);
        // A leaf modifying the return address must use the guarded RET path.
        const auto ret = fn + 0x40;
        place(ret, {0x910013DEu, 0xD65F03C0u}); // add x30, x30, #4
        h.jit.GetOrCompile(ret);
        const auto count = h.jit.InlinedCalls();
        place(ret + 0x100, {enc_b(-64, true), 0x91000400u, kEnd});
        CpuState st{};
        h.jit.InitState(st, 0, ret + 0x100, kGuestBase + (8u << 20));
        st.x[0] = 46;
        h.Expect("leaf_redirect_exit", h.jit.RunUntilHalt(st) == HaltReason::Svc, 1, 0);
        h.Expect("leaf_redirect", st.x[0], 46, 0);
        h.Expect("leaf_guard", h.jit.InlinedCalls(), count, 0);
    }

    // 1. Deep recursive BL (depth 48 > 32 HW-RAS limit): sum(1..48) == 1176
    const uint64_t rec_fn = base + 0x0000ull;
    const uint64_t rec_main = base + 0x0100ull;
    place(rec_fn, {
        0xB4000100u, // cbz x0, +8 (-> ret)
        0xA9BE7BFDu, // stp x29, x30, [sp, #-32]!
        0xF9000BE0u, // str x0, [sp, #16]
        0xD1000400u, // sub x0, x0, #1
        enc_b(-4, true), // bl rec_fn
        0xF9400BE1u, // ldr x1, [sp, #16]
        0x8B010000u, // add x0, x0, x1
        0xA8C27BFDu, // ldp x29, x30, [sp], #32
        0xD65F03C0u, // ret
    });
    place(rec_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(rec_fn) - static_cast<int64_t>(rec_main)) / 4), true),
        kEnd,
    });
    {
        CpuState st{};
        h.jit.InitState(st, 0, rec_main, kGuestBase + (8u << 20));
        st.x[0] = 48ull;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("hw_rec_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0x94000000u);
        h.Expect("hw_rec_sum48", st.x[0], 1176ull, 0x94000000u);
    }

    // 2. Cross-region BL + BLR + tail-call B + RET (run twice to test back-patched CALL & warm icache!)
    const uint64_t add7_pc = base + 0x1000ull;
    const uint64_t tail_pc = base + 0x2000ull;
    const uint64_t call_main = base + 0x3000ull;
    place(add7_pc, {
        0x91001C00u, // add x0, x0, #7
        0xD65F03C0u, // ret
    });
    place(tail_pc, {
        0x91000C00u, // add x0, x0, #3
        enc_b(static_cast<int32_t>((static_cast<int64_t>(add7_pc) - static_cast<int64_t>(tail_pc + 4)) / 4), false), // b add7
    });
    place(call_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(add7_pc) - static_cast<int64_t>(call_main)) / 4), true), // bl add7 (+7)
        0xD63F0020u, // blr x1 (tail_pc: +10 via tail call!)
        enc_b(static_cast<int32_t>((static_cast<int64_t>(tail_pc) - static_cast<int64_t>(call_main + 8)) / 4), true), // bl tail_pc (+10)
        0xD63F0040u, // blr x2 (add7_pc: +7)
        kEnd,
    });
    for (int iter = 0; iter < 3; ++iter) {
        CpuState st{};
        h.jit.InitState(st, 0, call_main, kGuestBase + (8u << 20));
        st.x[0] = 5ull;
        st.x[1] = tail_pc;
        st.x[2] = add7_pc;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("hw_blr_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xD63F0020u);
        h.Expect("hw_blr_res", st.x[0], 39ull, 0xD63F0020u); // 5 + 7 + 10 + 10 + 7 = 39
    }

    // 3. Mismatched RET (1-frame skip: inner overwrites X30 with outer return PC) + nested SVC unwind
    const uint64_t skip_inner = base + 0x4000ull;
    const uint64_t skip_mid = base + 0x4100ull;
    const uint64_t skip_main = base + 0x4200ull;
    place(skip_inner, {
        0x91005000u, // add x0, x0, #20
        0xAA0203FEu, // mov x30, x2 (skip skip_mid -> return straight to skip_main!)
        0xD65F03C0u, // ret
    });
    place(skip_mid, {
        0xAA1E03E2u, // mov x2, x30 (save outer ret addr in x2)
        enc_b(static_cast<int32_t>((static_cast<int64_t>(skip_inner) - static_cast<int64_t>(skip_mid + 4)) / 4), true),
        0x910FA000u, // add x0, x0, #1000 (MUST BE SKIPPED!)
        0xD65F03C0u, // ret
    });
    place(skip_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(skip_mid) - static_cast<int64_t>(skip_main)) / 4), true),
        0x91000400u, // add x0, x0, #1
        kEnd,
    });
    {
        CpuState st{};
        h.jit.InitState(st, 0, skip_main, kGuestBase + (8u << 20));
        st.x[0] = 100ull;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("hw_skip_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xD65F03C0u);
        h.Expect("hw_skip_res", st.x[0], 121ull, 0xD65F03C0u);
    }

    // 4. Nested SVC inside BL unwinds RSP cleanly so caller resumes properly after SVC
    const uint64_t svc_callee = base + 0x5000ull;
    const uint64_t svc_main = base + 0x5100ull;
    place(svc_callee, {
        0x91002800u, // add x0, x0, #10
        kEnd,        // svc #0 (exits from depth 1 -> EmitExit must restore trampoline_rsp!)
        0x91001400u, // add x0, x0, #5
        0xD65F03C0u, // ret (host stack is now empty -> ColdStub::RetMiss returns via X30!)
    });
    place(svc_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(svc_callee) - static_cast<int64_t>(svc_main)) / 4), true),
        0x91000800u, // add x0, x0, #2
        kEnd,
    });
    {
        CpuState st{};
        h.jit.InitState(st, 0, svc_main, kGuestBase + (8u << 20));
        st.x[0] = 1ull;
        const HaltReason hr1 = h.jit.RunUntilHalt(st);
        h.Expect("hw_svc1_halt", static_cast<uint64_t>(hr1), static_cast<uint64_t>(HaltReason::Svc), kEnd);
        h.Expect("hw_svc1_x0", st.x[0], 11ull, kEnd);
        // Resume after SVC inside callee, then RET back to svc_main -> final SVC
        const HaltReason hr2 = h.jit.RunUntilHalt(st);
        h.Expect("hw_svc2_halt", static_cast<uint64_t>(hr2), static_cast<uint64_t>(HaltReason::Svc), kEnd);
        h.Expect("hw_svc2_x0", st.x[0], 18ull, kEnd); // 11 + 5 + 2 = 18
    }
}

void TestRipSafepoint(Harness& h) {
    const uint64_t pc = kGuestBase + 0x50000ull;
    const uint32_t loop_code[] = {
        0x91000400u, // add x0, x0, #1
        0xF1000421u, // subs x1, x1, #1
        0x54FFFFC1u, // b.ne -8 (back to loop_code[0])
        kEnd,
    };
    std::memcpy(h.fastmem + pc, loop_code, sizeof(loop_code));

    // 1. No preempt: runs all 50 iterations cleanly.
    volatile uint32_t my_preempt = 0;
    h.jit.SetCorePreempt(0, false);
    h.jit.SetCorePreempt(2, false);
    {
        CpuState st{};
        h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        st.preempt_ptr = &my_preempt;
        st.x[0] = 0; st.x[1] = 50;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("rip_sp_none_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        h.Expect("rip_sp_none_x0", st.x[0], 50ull, 0);
    }
    // 2. Another core preempted (global flag != 0, own my_preempt == 0): cold verify resumes seamlessly!
    h.jit.SetCorePreempt(2, true);
    {
        CpuState st{};
        h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        st.preempt_ptr = &my_preempt;
        st.x[0] = 0; st.x[1] = 35;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("rip_sp_other_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        h.Expect("rip_sp_other_x0", st.x[0], 35ull, 0);
    }
    // 3. Own core preempted (global flag != 0 AND my_preempt == 1): halts immediately with SliceDone at loop pc.
    my_preempt = 1;
    h.jit.SetCorePreempt(0, true);
    {
        CpuState st{};
        h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        st.preempt_ptr = &my_preempt;
        st.x[0] = 0; st.x[1] = 100;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("rip_sp_own_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::SliceDone), 0);
        h.Expect("rip_sp_own_pc", st.pc, pc, 0);
    }
    h.jit.SetCorePreempt(0, false);
    h.jit.SetCorePreempt(2, false);
}

void TestGprFastPaths(Harness& h) {
    const uint64_t pc = kGuestBase + 0x52000ull;
    const uint64_t buf_va = kGuestBase + (4u << 20);
    auto* buf64 = reinterpret_cast<uint64_t*>(h.fastmem + buf_va);
    buf64[0] = 0x1122334455667788ull;
    buf64[1] = 0x99AABBCCDDEEFF00ull;
    buf64[2] = 0xCAFEBABE12345678ull;
    buf64[3] = 0xDEADBEEF87654321ull;
    const uint32_t code[] = {
        0x910103E0u, // add x0, sp, #0x40 (LEA pinned <- SP)
        0xD1004001u, // sub x1, x0, #0x10 (LEA pinned <- pinned)
        0x11001C22u, // add w2, w1, #7 (32-bit zero-ext LEA)
        0x91004294u, // add x20, x20, #16 (unpinned direct mem RMW)
        0xD1002294u, // sub x20, x20, #8
        0x8B020C63u, // add x3, x3, x2, lsl #3 (LEA indexed scale 8)
        0x92401C00u, // and x0, x0, #0xFF (logical imm pinned)
        0x1B027C28u, // mul w8, w1, w2 (MUL pinned 32-bit)
        0x53001FA9u, // uxtb w9, w29 (REX on RDI!)
        0x53003C2Au, // uxth w10, w1 (REX on RBP!)
        0x93407FA4u, // sxtw x4, w29 (SXTW on RDI!)
        0xD342FC00u, // lsr x0, x0, #2 (in-place pinned LSR)
        0xF865788Bu, // ldr x11, [x4, x5, lsl #3] -> will be patched below
        kEnd,
    };
    // Run arithmetic & extend checks
    std::memcpy(h.fastmem + pc, code, sizeof(code));
    uint32_t patched_ldr = 0xF86678EBu; // ldr x11, [x7, x6, lsl #3]
    std::memcpy(h.fastmem + pc + 12 * 4, &patched_ldr, 4);
    CpuState st{};
    h.jit.InitState(st, 0, pc, 0x0000000100001000ull);
    st.x[3] = 100ull;
    st.x[6] = 2ull;
    st.x[7] = buf_va;
    st.x[20] = 1000ull;
    st.x[29] = 0x00000000FFFFFF85ull;
    const HaltReason hr = h.jit.RunUntilHalt(st);
    h.Expect("gpr_fast_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
    h.Expect("gpr_lea_sub", st.x[1], 0x0000000100001030ull, 0);
    h.Expect("gpr_lea_w", st.x[2], 0x00001037ull, 0);
    h.Expect("gpr_mem_rmw", st.x[20], 1008ull, 0);
    h.Expect("gpr_lea_scale", st.x[3], 100ull + (0x00001037ull << 3), 0);
    h.Expect("gpr_and_lsr", st.x[0], 0x40ull >> 2, 0);
    h.Expect("gpr_mul_w", st.x[8], static_cast<uint32_t>(0x1030u * 0x1037u), 0);
    h.Expect("gpr_uxtb_rdi", st.x[9], 0x85ull, 0);
    h.Expect("gpr_uxth_rbp", st.x[10], 0x1030ull, 0);
    h.Expect("gpr_sxtw_rdi", st.x[4], 0xFFFFFFFFFFFFFF85ull, 0);
    h.Expect("gpr_ldr_reg_lsl3", st.x[11], buf64[2], 0);

    // Aliasing LDP X0, X1, [X0, #0] and LDP X2, X1, [X1, #0]
    const uint64_t pc2 = kGuestBase + 0x52400ull;
    const uint32_t code2[] = {
        0xA9400400u, // ldp x0, x1, [x0]
        0xA9400863u, // ldp x3, x2, [x3]
        0xF84080A5u, // ldur x5, [x5, #8]
        0xBC4040C0u, // ldur s0, [x6, #4]
        kEnd,
    };
    std::memcpy(h.fastmem + pc2, code2, sizeof(code2));
    CpuState st2{};
    h.jit.InitState(st2, 0, pc2, kGuestBase + (8u << 20));
    st2.x[0] = buf_va;
    st2.x[3] = buf_va + 16;
    st2.x[5] = buf_va;
    st2.x[6] = buf_va;
    st2.v[0][0] = ~0ull; st2.v[0][1] = ~0ull;
    h.jit.RunUntilHalt(st2);
    h.Expect("ldp_alias_x0", st2.x[0], buf64[0], 0);
    h.Expect("ldp_alias_x1", st2.x[1], buf64[1], 0);
    h.Expect("ldp_alias_x3", st2.x[3], buf64[2], 0);
    h.Expect("ldp_alias_x2", st2.x[2], buf64[3], 0);
    h.Expect("ldur_x5", st2.x[5], buf64[1], 0);
    h.Expect("ldur_s0_lo", st2.v[0][0], 0x11223344ull, 0); // hi32 of buf64[0] at +4, bits 32..63 zeroed
    h.Expect("ldur_s0_hi", st2.v[0][1], 0ull, 0);
}

void TestVexFpSimd(Harness& h) {
    const uint64_t pc = kGuestBase + 0x54000ull;
    auto fbits = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
    auto dbits = [](double d) -> uint64_t { uint64_t u = 0; std::memcpy(&u, &d, 8); return u; };
    auto pack4f = [&](float a, float b, float c, float d, uint64_t out[2]) {
        out[0] = static_cast<uint64_t>(fbits(a)) | (static_cast<uint64_t>(fbits(b)) << 32);
        out[1] = static_cast<uint64_t>(fbits(c)) | (static_cast<uint64_t>(fbits(d)) << 32);
    };
    const uint32_t code[] = {
        0x1E212802u, // fadd s2, s0, s1 (scalar S, must zero upper 96 bits!)
        0x1E640863u, // fmul d3, d3, d4 (scalar D rd==rn, must zero upper 64 bits!)
        0x1F011805u, // fmadd s5, s0, s1, s6 (scalar FMADD direct PinnedV(5))
        0x4E27D4C7u, // fadd v7.4s, v6.4s, v7.4s (vector 4S rd==rm!)
        0x4E28CCEAu, // fmla v10.4s, v7.4s, v8.4s (unpinned rd=10, pinned v8!)
        0x4E27CD08u, // fmla v8.4s, v8.4s, v7.4s (pinned rd=v8: tests kNumPinnedV=10!)
        0x4F861829u, // fmla v9.4s, v1.4s, v6.s[2] (H=1,L=0 -> eidx=2, pinned rm=v6=3.0f)
        0x4FB01820u, // fmla v0.4s, v1.4s, v16.s[3] (M=1,rm=0->v16, H=1,L=1->eidx=3, VbroadcastssLoad!)
        0x0F829024u, // fmul v4.2s, v1.2s, v2.s[0] (2S: must zero upper 64 bits!)
        kEnd,
    };
    std::memcpy(h.fastmem + pc, code, sizeof(code));
    CpuState st{};
    h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
    pack4f(2.0f, 99.0f, 88.0f, 77.0f, st.v[0]);
    pack4f(3.0f, 4.0f, 5.0f, 6.0f, st.v[1]);
    pack4f(10.0f, 20.0f, 30.0f, 40.0f, st.v[2]);
    st.v[3][0] = dbits(2.5); st.v[3][1] = 0xDEADBEEFCAFEBABEull;
    st.v[4][0] = dbits(4.0); st.v[4][1] = 0x1122334455667788ull;
    pack4f(1.0f, 2.0f, 3.0f, 4.0f, st.v[6]);
    pack4f(10.0f, 20.0f, 30.0f, 40.0f, st.v[7]);
    pack4f(1.0f, 1.0f, 1.0f, 1.0f, st.v[8]);
    pack4f(5.0f, 6.0f, 7.0f, 8.0f, st.v[9]);
    pack4f(0.5f, 0.5f, 0.5f, 0.5f, st.v[10]);
    pack4f(0.0f, 0.0f, 0.0f, 2.0f, st.v[16]); // v16.s[3] = 2.0f

    const HaltReason hr = h.jit.RunUntilHalt(st);
    h.Expect("vex_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
    // s2 = 2+3 = 5.0f, upper 96 bits MUST be 0!
    h.Expect("vex_fadd_s_lo", st.v[2][0], static_cast<uint64_t>(fbits(5.0f)), 0);
    h.Expect("vex_fadd_s_hi", st.v[2][1], 0ull, 0);
    // d3 = 2.5*4.0 = 10.0, upper 64 bits MUST be 0!
    h.Expect("vex_fmul_d_lo", st.v[3][0], dbits(10.0), 0);
    h.Expect("vex_fmul_d_hi", st.v[3][1], 0ull, 0);
    // s5 = 1.0 + 2.0*3.0 = 7.0f, upper 96 bits 0!
    h.Expect("vex_fmadd_s_lo", st.v[5][0], static_cast<uint64_t>(fbits(7.0f)), 0);
    h.Expect("vex_fmadd_s_hi", st.v[5][1], 0ull, 0);
    // v7 = (1,2,3,4) + (10,20,30,40) = (11,22,33,44)
    uint64_t exp_v7[2]; pack4f(11.0f, 22.0f, 33.0f, 44.0f, exp_v7);
    h.Expect("vex_vadd_4s_lo", st.v[7][0], exp_v7[0], 0);
    h.Expect("vex_vadd_4s_hi", st.v[7][1], exp_v7[1], 0);
    // v10 = 0.5 + v7*1 = (11.5, 22.5, 33.5, 44.5)
    uint64_t exp_v10[2]; pack4f(11.5f, 22.5f, 33.5f, 44.5f, exp_v10);
    h.Expect("vex_fmla_v10_lo", st.v[10][0], exp_v10[0], 0);
    h.Expect("vex_fmla_v10_hi", st.v[10][1], exp_v10[1], 0);
    // v8 = 1 + 1*v7 = (12, 23, 34, 45)
    uint64_t exp_v8[2]; pack4f(12.0f, 23.0f, 34.0f, 45.0f, exp_v8);
    h.Expect("vex_fmla_v8_lo", st.v[8][0], exp_v8[0], 0);
    h.Expect("vex_fmla_v8_hi", st.v[8][1], exp_v8[1], 0);
    // v9 = (5,6,7,8) + (3,4,5,6) * v6.s[2](3.0f) = (14,18,22,26)
    uint64_t exp_v9[2]; pack4f(14.0f, 18.0f, 22.0f, 26.0f, exp_v9);
    h.Expect("vex_fmla_elem_p_lo", st.v[9][0], exp_v9[0], 0);
    h.Expect("vex_fmla_elem_p_hi", st.v[9][1], exp_v9[1], 0);
    // v0 = (2,99,88,77) + (3,4,5,6)*2.0f = (8, 107, 98, 89)
    uint64_t exp_v0[2]; pack4f(8.0f, 107.0f, 98.0f, 89.0f, exp_v0);
    h.Expect("vex_fmla_elem_u_lo", st.v[0][0], exp_v0[0], 0);
    h.Expect("vex_fmla_elem_u_hi", st.v[0][1], exp_v0[1], 0);
    // v4 = (3,4) * v2.s[0](5.0f) = (15, 20), upper 64 bits ZEROED!
    uint64_t exp_v4[2]; pack4f(15.0f, 20.0f, 0.0f, 0.0f, exp_v4);
    h.Expect("vex_fmul_2s_lo", st.v[4][0], exp_v4[0], 0);
    h.Expect("vex_fmul_2s_hi", st.v[4][1], 0ull, 0);

    // FMOV S/D <-> W/X across pinned & unpinned GPRs and V0..V31 (including WZR/XZR & zero-extension)
    const uint64_t pc2 = kGuestBase + 0x54200ull;
    const uint32_t fmov_code[] = {
        0x1E270022u, // fmov s2, w1  (pinned GPR x1 -> pinned v2, must zero upper 96 bits)
        0x9E670043u, // fmov d3, x2  (pinned GPR x2 -> pinned v3, must zero upper 64 bits)
        0x1E27028Cu, // fmov s12, w20 (pinned x20 -> unpinned v12, must zero upper 96 bits)
        0x9E67016Du, // fmov d13, x11 (unpinned x11 -> unpinned v13, must zero upper 64 bits)
        0x1E2703EEu, // fmov s14, wzr (wzr -> unpinned v14, all 128 bits zero)
        0x9E6703E4u, // fmov d4, xzr  (xzr -> pinned v4, all 128 bits zero)
        0x1E260040u, // fmov w0, s2   (pinned v2 -> pinned x0, must zero upper 32 bits)
        0x9E660073u, // fmov x19, d3  (pinned v3 -> pinned x19)
        0x1E26018Au, // fmov w10, s12 (unpinned v12 -> unpinned x10, must zero upper 32 bits)
        0x9E6601A5u, // fmov x5, d13  (unpinned v13 -> unpinned x5)
        kEnd,
    };
    std::memcpy(h.fastmem + pc2, fmov_code, sizeof(fmov_code));
    CpuState st2{};
    h.jit.InitState(st2, 0, pc2, kGuestBase + (8u << 20));
    st2.x[0] = 0xFFFFFFFF11111111ull;
    st2.x[1] = 0xDEADBEEF3F800000ull;
    st2.x[2] = 0x400921FB54442D18ull;
    st2.x[10] = 0xAAAAAAAA22222222ull;
    st2.x[11] = 0xCAFEBABE12345678ull;
    st2.x[20] = 0xFEEDFACEBF000000ull;
    st2.v[2][0] = st2.v[2][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[3][0] = st2.v[3][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[4][0] = st2.v[4][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[12][0] = st2.v[12][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[13][0] = st2.v[13][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[14][0] = st2.v[14][1] = 0xFFFFFFFFFFFFFFFFull;
    const HaltReason hr2 = h.jit.RunUntilHalt(st2);
    h.Expect("fmov_halt", static_cast<uint64_t>(hr2), static_cast<uint64_t>(HaltReason::Svc), 0);
    h.Expect("fmov_s2_lo", st2.v[2][0], 0x3F800000ull, 0);
    h.Expect("fmov_s2_hi", st2.v[2][1], 0ull, 0);
    h.Expect("fmov_d3_lo", st2.v[3][0], 0x400921FB54442D18ull, 0);
    h.Expect("fmov_d3_hi", st2.v[3][1], 0ull, 0);
    h.Expect("fmov_s12_lo", st2.v[12][0], 0xBF000000ull, 0);
    h.Expect("fmov_s12_hi", st2.v[12][1], 0ull, 0);
    h.Expect("fmov_d13_lo", st2.v[13][0], 0xCAFEBABE12345678ull, 0);
    h.Expect("fmov_d13_hi", st2.v[13][1], 0ull, 0);
    h.Expect("fmov_s14_lo", st2.v[14][0], 0ull, 0);
    h.Expect("fmov_s14_hi", st2.v[14][1], 0ull, 0);
    h.Expect("fmov_d4_lo", st2.v[4][0], 0ull, 0);
    h.Expect("fmov_d4_hi", st2.v[4][1], 0ull, 0);
    h.Expect("fmov_w0", st2.x[0], 0x3F800000ull, 0);
    h.Expect("fmov_x19", st2.x[19], 0x400921FB54442D18ull, 0);
    h.Expect("fmov_w10", st2.x[10], 0xBF000000ull, 0);
    h.Expect("fmov_x5", st2.x[5], 0xCAFEBABE12345678ull, 0);
}

static void TestTier2HelperBorrow(Harness& h, bool exact) {
    // The main harness can enter exact FP mode earlier in the suite. Use a fresh
    // compiler for each path so the control cannot disable loop borrowing.
    A64Jit jit;
    if (!jit.Init(h.fastmem, 4u << 20)) {
        h.Fail("borrow_jit_init", 0, 1, 0);
        return;
    }
    if (exact) jit.EnableFpcrExactMode();
    h.Expect("borrow_exact_mode", jit.IsFpcrExactMode(), exact, 0);

    constexpr uint64_t pc = kGuestBase + 0x5E900;
    constexpr uint64_t input = kGuestBase + 0x5EB00;
    constexpr uint64_t signed_out = kGuestBase + 0x5EC00;
    constexpr uint64_t unsigned_out = kGuestBase + 0x5ED00;
    constexpr uint64_t float_out = kGuestBase + 0x5EE00;
    // Keep X19, X29, X8 and V9 free for borrowing across both helper calls.
    constexpr uint32_t loop[] = {
        0xBC404425u, // ldr    s5, [x1], #4
        0x1E3800AFu, // fcvtzs w15, s5
        0xB800444Fu, // str    w15, [x2], #4
        0x1E2201F0u, // scvtf  s16, w15
        0xBC004490u, // str    s16, [x4], #4
        0x1E3900B0u, // fcvtzu w16, s5
        0xB80044B0u, // str    w16, [x5], #4
        0x910001CEu, // add    x14, x14, #0
        0xF10005CEu, // subs   x14, x14, #1
        0x54FFFEE1u, // b.ne   -9
        kEnd,
    };
    // 42.75, +inf, -inf, quiet NaN, positive overflow, -100.25.
    constexpr uint32_t bits[] = {0x422B0000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0x7149F2CAu, 0xC2C88000u};
    constexpr uint32_t exp_s[] = {42, 0x7FFFFFFFu, 0x80000000u, 0, 0x7FFFFFFFu, uint32_t(-100)};
    constexpr uint32_t exp_u[] = {42, 0xFFFFFFFFu, 0, 0, 0xFFFFFFFFu, 0};
    std::memcpy(h.fastmem + pc, loop, sizeof(loop));
    std::memcpy(h.fastmem + input, bits, sizeof(bits));
    for (auto addr : {signed_out, unsigned_out, float_out}) std::memset(h.fastmem + addr, 0xCC, sizeof(bits));

    using namespace mariachii::cpu;
    const auto scopes = test_gpr_borrow_scopes.load();
    const auto vectors = test_vector_borrows.load();
    h.Expect("borrow_tier2_compiled", jit.CompileRegionTier2(pc) != nullptr, 1, loop[0]);
    h.Expect("borrow_scope_active", test_gpr_borrow_scopes.load() > scopes, !exact, loop[0]);
    h.Expect("borrow_vector_active", test_vector_borrows.load() > vectors, !exact, loop[3]);

    constexpr uint64_t sp = kGuestBase + (8u << 20) - 0x40;
    constexpr uint64_t x19 = 0x1122334455667788ull, x29 = 0x5151515151515151ull, x8 = 0x8877665544332211ull;
    CpuState st{};
    jit.InitState(st, 0, pc, sp);
    st.x[1] = input;
    st.x[2] = signed_out;
    st.x[4] = float_out;
    st.x[5] = unsigned_out;
    st.x[8] = x8;
    st.x[14] = std::size(bits);
    st.x[15] = 0xDEADBEEFu;
    st.x[16] = 0xCAFEBABEu;
    st.x[19] = x19;
    st.x[29] = x29;
    st.v[9][0] = x8;
    st.v[9][1] = x19;
    const auto calls = test_fp_to_int_calls.load();
    h.Expect("borrow_halt", jit.RunUntilHalt(st) == HaltReason::Svc, 1, kEnd);
    // The normal path falls back four times for signed and five for unsigned.
    h.Expect("borrow_conversion_helpers", test_fp_to_int_calls.load() - calls, exact ? 12 : 9, loop[1]);

    uint32_t got_s[std::size(bits)], got_u[std::size(bits)], got_f[std::size(bits)];
    std::memcpy(got_s, h.fastmem + signed_out, sizeof(got_s));
    std::memcpy(got_u, h.fastmem + unsigned_out, sizeof(got_u));
    std::memcpy(got_f, h.fastmem + float_out, sizeof(got_f));
    for (size_t i = 0; i < std::size(bits); ++i) {
        h.Expect("borrow_fcvtzs", got_s[i], exp_s[i], loop[1]);
        h.Expect("borrow_fcvtzu", got_u[i], exp_u[i], loop[5]);
        h.Expect("borrow_scvtf", got_f[i], FBits(float(int32_t(exp_s[i]))), loop[3]);
    }
    h.Expect("borrow_x14_done", st.x[14], 0, loop[8]);
    h.Expect("borrow_x15_last", st.x[15], exp_s[5], loop[1]);
    h.Expect("borrow_x16_last", st.x[16], exp_u[5], loop[5]);
    h.Expect("borrow_x19_intact", st.x[19], x19, loop[1]);
    h.Expect("borrow_x29_intact", st.x[29], x29, loop[1]);
    h.Expect("borrow_x8_intact", st.x[8], x8, loop[1]);
    h.Expect("borrow_sp_intact", st.sp, sp, loop[1]);
    h.Expect("borrow_v9_lo", st.v[9][0], x8, loop[1]);
    h.Expect("borrow_v9_hi", st.v[9][1], x19, loop[1]);
    h.Expect("borrow_v16_lo", st.v[16][0], FBits(-100.f), loop[3]);
    h.Expect("borrow_v16_hi", st.v[16][1], 0, loop[3]);
}

uint32_t RunA64JitTests() {
    Harness h;
    if (!h.Init()) {
        std::printf("  a64_jit FAIL: harness init\n");
        return 1;
    }
    TestTier2HelperBorrow(h, true);
    TestTier2HelperBorrow(h, false);
    TestLiterals(h);
    TestScalarArith(h);
    TestConversions(h);
    TestIntegerFlags(h);
    TestFastSvcFlags(h);
    TestGprForwarding(h);
    TestCompare(h);
    TestDirtyPageTracking(h);
    TestPackedInteger(h);
    TestHwCallRet(h);
    TestRipSafepoint(h);
    TestGprFastPaths(h);
    TestVexFpSimd(h);
    {
        auto enc_1src = [](bool d, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x1E204000u | (d ? (1u << 22) : 0u) | (opc << 15) | (rn << 5) | rd;
        };
        auto enc_movi = [](bool q, uint32_t op, uint32_t cmode, uint32_t imm8, uint32_t rd) {
            return 0x0F000400u | (q ? (1u << 30) : 0u) | (op << 29) |
                   (((imm8 >> 5) & 7u) << 16) | (cmode << 12) | ((imm8 & 31u) << 5) | rd;
        };
        auto enc_bit3 = [](bool q, uint32_t op, uint32_t rn, uint32_t rm, uint32_t rd) {
            return 0x0E201C00u | (q ? (1u << 30) : 0u) | ((op >> 2) << 29) | ((op & 3u) << 22) |
                   (rm << 16) | (rn << 5) | rd;
        };
        auto enc_copy = [](bool q, uint32_t op, uint32_t imm5, uint32_t imm4, uint32_t rn, uint32_t rd) {
            return 0x0E000400u | (q ? (1u << 30) : 0u) | (op << 29) | (imm5 << 16) |
                   (imm4 << 11) | (rn << 5) | rd;
        };
        auto enc_misc2 = [](bool q, uint32_t u, uint32_t sz, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0E200800u | (q ? (1u << 30) : 0u) | (u << 29) | (sz << 22) |
                   (opc << 12) | (rn << 5) | rd;
        };
        auto enc_perm = [](bool q, uint32_t sz, uint32_t opc, uint32_t rn, uint32_t rm, uint32_t rd) {
            return 0x0E000800u | (q ? (1u << 30) : 0u) | (sz << 22) | (rm << 16) |
                   (opc << 12) | (rn << 5) | rd;
        };
        auto enc_sdup = [](uint32_t imm5, uint32_t rn, uint32_t rd) {
            return 0x5E000400u | (imm5 << 16) | (rn << 5) | rd;
        };
        auto run_blk = [&](uint64_t pc, const uint32_t* insns, size_t n, CpuState& st) {
            std::memcpy(h.fastmem + pc, insns, n * sizeof(uint32_t));
            st.pc = pc;
            st.halt_reason = 0;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("zstall_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        };

        // Block 1: Scalar FMOV/FABS/FNEG + MOVI/ORR/BIC + Bitwise 3-same (all 8 ops + MOV + !is_q + aliasing)
        CpuState st{};
        h.jit.InitState(st, 0, kGuestBase + 0x56000ull, kGuestBase + (8u << 20));
        st.v[0][0] = 0xBF800000DEADBEEFull; st.v[0][1] = 0xCAFEBABE12345678ull; // S0 = 0xDEADBEEF, D0 = -1.0f..
        st.v[1][0] = 0x0F0F0F0F00FF00FFull; st.v[1][1] = 0xF0F0F0F0FF00FF00ull;
        st.v[2][0] = 0x3333333355555555ull; st.v[2][1] = 0xCCCCCCCCAAAAAAAAull;
        st.v[3][0] = 0xAAAAAAAAAAAAAAAAull; st.v[3][1] = 0x5555555555555555ull; // mask for BSL
        st.v[4][0] = 0x1111111122222222ull; st.v[4][1] = 0x3333333344444444ull; // dst for BIT
        st.v[5][0] = 0x1111111122222222ull; st.v[5][1] = 0x3333333344444444ull; // dst for BIF
        st.v[11][0] = 0xFFFFFFFFFFFFFFFFull; st.v[11][1] = 0xFFFFFFFFFFFFFFFFull;
        const uint32_t blk1[] = {
            enc_1src(false, 1, 0, 6),          // fabs s6, s0
            enc_1src(true,  2, 0, 7),          // fneg d7, d0
            enc_movi(true, 1, 14, 0, 11),      // movi v11.2d, #0 (unpinned!)
            enc_movi(true, 0, 0, 0xAB, 8),     // movi v8.4s, #0xAB
            enc_movi(true, 0, 1, 0x50, 8),     // orr v8.4s, #0x50 -> 0xFB
            enc_movi(false, 1, 1, 0x0B, 8),    // bic v8.2s, #0x0B -> lo 0xF0, hi 0!
            enc_bit3(true, 0, 1, 2, 9),        // and v9.16b, v1, v2
            enc_bit3(true, 1, 1, 2, 10),       // bic v10.16b, v1, v2
            enc_bit3(true, 3, 1, 2, 12),       // orn v12.16b, v1, v2
            enc_bit3(true, 4, 1, 2, 13),       // eor v13.16b, v1, v2
            enc_bit3(true, 5, 1, 2, 3),        // bsl v3.16b, v1, v2 (pinned)
            enc_bit3(true, 6, 1, 2, 4),        // bit v4.16b, v1, v2 (pinned)
            enc_bit3(false, 7, 1, 2, 5),       // bif v5.8b, v1, v2 (!is_q -> hi 0!)
            kEnd,
        };
        run_blk(kGuestBase + 0x56000ull, blk1, std::size(blk1), st);
        h.Expect("s_fabs_lo", st.v[6][0], 0x5EADBEEFull, 0);
        h.Expect("s_fabs_hi", st.v[6][1], 0ull, 0);
        h.Expect("d_fneg_lo", st.v[7][0], 0x3F800000DEADBEEFull, 0);
        h.Expect("d_fneg_hi", st.v[7][1], 0ull, 0);
        h.Expect("movi0_lo", st.v[11][0], 0ull, 0);
        h.Expect("movi0_hi", st.v[11][1], 0ull, 0);
        h.Expect("movi_orr_bic_lo", st.v[8][0], 0x000000F0000000F0ull, 0);
        h.Expect("movi_orr_bic_hi", st.v[8][1], 0ull, 0);
        h.Expect("bit_and_lo", st.v[9][0], st.v[1][0] & st.v[2][0], 0);
        h.Expect("bit_and_hi", st.v[9][1], st.v[1][1] & st.v[2][1], 0);
        h.Expect("bit_bic_lo", st.v[10][0], st.v[1][0] & ~st.v[2][0], 0);
        h.Expect("bit_bic_hi", st.v[10][1], st.v[1][1] & ~st.v[2][1], 0);
        h.Expect("bit_orn_lo", st.v[12][0], st.v[1][0] | ~st.v[2][0], 0);
        h.Expect("bit_orn_hi", st.v[12][1], st.v[1][1] | ~st.v[2][1], 0);
        h.Expect("bit_eor_lo", st.v[13][0], st.v[1][0] ^ st.v[2][0], 0);
        h.Expect("bit_eor_hi", st.v[13][1], st.v[1][1] ^ st.v[2][1], 0);
        h.Expect("bit_bsl_lo", st.v[3][0], (0xAAAAAAAAAAAAAAAAull & st.v[1][0]) | (~0xAAAAAAAAAAAAAAAAull & st.v[2][0]), 0);
        h.Expect("bit_bsl_hi", st.v[3][1], (0x5555555555555555ull & st.v[1][1]) | (~0x5555555555555555ull & st.v[2][1]), 0);
        h.Expect("bit_bit_lo", st.v[4][0], (st.v[2][0] & st.v[1][0]) | (~st.v[2][0] & 0x1111111122222222ull), 0);
        h.Expect("bit_bit_hi", st.v[4][1], (st.v[2][1] & st.v[1][1]) | (~st.v[2][1] & 0x3333333344444444ull), 0);
        h.Expect("bit_bif_lo", st.v[5][0], (~st.v[2][0] & st.v[1][0]) | (st.v[2][0] & 0x1111111122222222ull), 0);
        h.Expect("bit_bif_hi", st.v[5][1], 0ull, 0);

        // Block 2: DUP gen/elem, INS gen/elem (S & D), UMOV (S & D), scalar DUP (S & D), 28k FABS/FNEG/NOT/NEG, 28m Permutes
        CpuState st2{};
        h.jit.InitState(st2, 0, kGuestBase + 0x57000ull, kGuestBase + (8u << 20));
        st2.x[0] = 0xAABBCCDDEEFF1122ull;
        st2.x[5] = 0x1122334455667788ull;
        st2.v[0][0] = 0x2222222211111111ull; st2.v[0][1] = 0x4444444433333333ull; // [11, 22, 33, 44]
        st2.v[1][0] = 0x6666666655555555ull; st2.v[1][1] = 0x8888888877777777ull; // [55, 66, 77, 88]
        st2.v[2][0] = 0x00000002FFFFFFFFull; st2.v[2][1] = 0x8000000000000003ull;
        const uint32_t blk2[] = {
            enc_copy(true, 0, 4, 1, 0, 3),           // dup v3.4s, w0
            enc_copy(false, 0, (2u << 3) | 4u, 0, 0, 4), // dup v4.2s, v0.s[2] -> [33,33,0,0]
            enc_copy(true, 0, (1u << 4) | 8u, 0, 0, 5),  // dup v5.2d, v0.d[1]
            enc_copy(true, 0, (3u << 3) | 4u, 3, 5, 3),  // ins v3.s[3], w5
            enc_copy(true, 1, (1u << 3) | 4u, 2u << 2, 1, 3), // ins v3.s[1], v1.s[2] (77)
            enc_copy(true, 1, (0u << 4) | 8u, 1u << 3, 1, 5), // ins v5.d[0], v1.d[1]
            enc_copy(false, 0, (3u << 3) | 4u, 7, 3, 1), // umov w1, v3.s[3] (pinned X1!)
            enc_copy(true, 0, (0u << 4) | 8u, 7, 5, 6),  // umov x6, v5.d[0] (unpinned X6!)
            enc_sdup((3u << 3) | 4u, 0, 6),              // dup s6, v0.s[3] -> [44,0,0,0]
            enc_sdup((1u << 4) | 8u, 1, 7),              // dup d7, v1.d[1] -> [88..77.., 0]
            enc_misc2(true, 1, 2, 0xB, 2, 8),            // neg v8.4s, v2.4s
            enc_misc2(false, 1, 0, 0x5, 0, 9),           // not v9.8b, v0.8b (!is_q -> hi 0)
            enc_perm(true, 2, 3, 0, 1, 10),              // zip1 v10.4s, v0, v1 -> [11,55,22,66]
            enc_perm(true, 2, 7, 0, 1, 11),              // zip2 v11.4s, v0, v1 -> [33,77,44,88]
            enc_perm(true, 2, 1, 0, 1, 12),              // uzp1 v12.4s, v0, v1 -> [11,33,55,77]
            enc_perm(true, 2, 5, 0, 1, 13),              // uzp2 v13.4s, v0, v1 -> [22,44,66,88]
            enc_perm(true, 2, 2, 0, 1, 14),              // trn1 v14.4s, v0, v1 -> [11,55,33,77]
            enc_perm(true, 2, 6, 0, 1, 15),              // trn2 v15.4s, v0, v1 -> [22,66,44,88]
            enc_perm(false, 2, 5, 0, 1, 16),             // uzp2 v16.2s, v0, v1 -> [22,66,0,0]
            enc_perm(true, 3, 7, 0, 1, 17),              // zip2 v17.2d, v0, v1 -> [v0.d1, v1.d1]
            kEnd,
        };
        run_blk(kGuestBase + 0x57000ull, blk2, std::size(blk2), st2);
        h.Expect("dup_ins_v3_lo", st2.v[3][0], 0x77777777EEFF1122ull, 0);
        h.Expect("dup_ins_v3_hi", st2.v[3][1], 0x55667788EEFF1122ull, 0);
        h.Expect("dup_2s_lo", st2.v[4][0], 0x3333333333333333ull, 0);
        h.Expect("dup_2s_hi", st2.v[4][1], 0ull, 0);
        h.Expect("dup_ins_d_lo", st2.v[5][0], st2.v[1][1], 0);
        h.Expect("dup_ins_d_hi", st2.v[5][1], st2.v[0][1], 0);
        h.Expect("umov_w1", st2.x[1], 0x55667788ull, 0);
        h.Expect("umov_x6", st2.x[6], st2.v[1][1], 0);
        h.Expect("sdup_s6_lo", st2.v[6][0], 0x44444444ull, 0);
        h.Expect("sdup_s6_hi", st2.v[6][1], 0ull, 0);
        h.Expect("sdup_d7_lo", st2.v[7][0], st2.v[1][1], 0);
        h.Expect("sdup_d7_hi", st2.v[7][1], 0ull, 0);
        h.Expect("neg_4s_lo", st2.v[8][0], 0xFFFFFFFE00000001ull, 0);
        h.Expect("neg_4s_hi", st2.v[8][1], 0x80000000FFFFFFFDull, 0);
        h.Expect("not_8b_lo", st2.v[9][0], ~st2.v[0][0], 0);
        h.Expect("not_8b_hi", st2.v[9][1], 0ull, 0);
        h.Expect("zip1_4s_lo", st2.v[10][0], 0x5555555511111111ull, 0);
        h.Expect("zip1_4s_hi", st2.v[10][1], 0x6666666622222222ull, 0);
        h.Expect("zip2_4s_lo", st2.v[11][0], 0x7777777733333333ull, 0);
        h.Expect("zip2_4s_hi", st2.v[11][1], 0x8888888844444444ull, 0);
        h.Expect("uzp1_4s_lo", st2.v[12][0], 0x3333333311111111ull, 0);
        h.Expect("uzp1_4s_hi", st2.v[12][1], 0x7777777755555555ull, 0);
        h.Expect("uzp2_4s_lo", st2.v[13][0], 0x4444444422222222ull, 0);
        h.Expect("uzp2_4s_hi", st2.v[13][1], 0x8888888866666666ull, 0);
        h.Expect("trn1_4s_lo", st2.v[14][0], 0x5555555511111111ull, 0);
        h.Expect("trn1_4s_hi", st2.v[14][1], 0x7777777733333333ull, 0);
        h.Expect("trn2_4s_lo", st2.v[15][0], 0x6666666622222222ull, 0);
        h.Expect("trn2_4s_hi", st2.v[15][1], 0x8888888844444444ull, 0);
        h.Expect("uzp2_2s_lo", st2.v[16][0], 0x6666666622222222ull, 0);
        h.Expect("uzp2_2s_hi", st2.v[16][1], 0ull, 0);
        h.Expect("zip2_2d_lo", st2.v[17][0], st2.v[0][1], 0);
        h.Expect("zip2_2d_hi", st2.v[17][1], st2.v[1][1], 0);

        // Block 3: Scalar & vector FP16 conversions (FCVT H<->S<->D, FMOV H, FCVTN/FCVTL) + FCVTNS
        CpuState st3{};
        h.jit.InitState(st3, 0, kGuestBase + 0x58000ull, kGuestBase + (8u << 20));
        st3.v[0][0] = 0x3FC00000ull; // S0 = 1.5f
        st3.v[1][0] = 0xC004000000000000ull; // D1 = -2.5
        st3.v[2][0] = 0x40000000BF800000ull; // V2.4S = {-1.0f, 2.0f, 0.5f, -0.25f}
        st3.v[2][1] = 0xBE8000003F000000ull;
        st3.v[3][0] = 0x40200000ull; // S3 = 2.5f (round-to-nearest-even -> 2)
        st3.v[4][0] = 0xC0600000ull; // S4 = -3.5f (round-to-nearest-even -> -4)
        st3.x[0] = 0x3E00ull; // FP16 1.5
        const uint32_t blk3[] = {
            0x1E23C005u, // fcvt h5, s0       (1.5f -> 0x3E00)
            0x1EE240A6u, // fcvt s6, h5       (0x3E00 -> 1.5f = 0x3FC00000)
            0x1E63C027u, // fcvt h7, d1       (-2.5 -> 0xC100)
            0x1EE2C0E8u, // fcvt d8, h7       (0xC100 -> -2.5 = 0xC004000000000000)
            0x1EE70009u, // fmov h9, w0       (0x3E00)
            0x1EE60121u, // fmov w1, h9       (w1 = 0x3E00)
            0x0E21684Au, // fcvtn v10.4h, v2.4s -> {0xBC00, 0x4000, 0x3800, 0xB400}
            0x0E21794Bu, // fcvtl v11.4s, v10.4h -> {-1.0f, 2.0f, 0.5f, -0.25f}
            0x1E200062u, // fcvtns w2, s3     (2.5f -> 2)
            0x1E200083u, // fcvtns w3, s4     (-3.5f -> -4 = 0xFFFFFFFC)
            kEnd,
        };
        run_blk(kGuestBase + 0x58000ull, blk3, std::size(blk3), st3);
        h.Expect("fcvt_h_s", st3.v[5][0], 0x3E00ull, 0);
        h.Expect("fcvt_s_h", st3.v[6][0], 0x3FC00000ull, 0);
        h.Expect("fcvt_h_d", st3.v[7][0], 0xC100ull, 0);
        h.Expect("fcvt_d_h", st3.v[8][0], 0xC004000000000000ull, 0);
        h.Expect("fmov_h_w", st3.v[9][0], 0x3E00ull, 0);
        h.Expect("fmov_w_h", st3.x[1], 0x3E00ull, 0);
        h.Expect("fcvtn_4h_lo", st3.v[10][0], 0xB40038004000BC00ull, 0);
        h.Expect("fcvtn_4h_hi", st3.v[10][1], 0ull, 0);
        h.Expect("fcvtl_4s_lo", st3.v[11][0], st3.v[2][0], 0);
        h.Expect("fcvtl_4s_hi", st3.v[11][1], st3.v[2][1], 0);
        h.Expect("fcvtns_pos", st3.x[2], 2ull, 0);
        h.Expect("fcvtns_neg", st3.x[3], 0xFFFFFFFCull, 0);
    }


    RunA64JitFpSimdRegressionTests(h);
    if (const uint32_t rc = RunA64JitTier2Tests(h); rc != 0u) return rc;

    std::printf("  a64_jit: %u checks, %u failures\n", h.checks, h.failures);
    return h.failures;
}
