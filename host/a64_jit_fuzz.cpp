// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "a64_jit_fuzz_internal.h"

namespace mariachii::a64_fuzz {

struct FuzzRunner {
    uint8_t* map = nullptr;
    uint8_t* fastmem = nullptr;
    std::vector<uint8_t> dirty_pages;
    A64Jit jit;
    uint64_t next_pc = kCodeBase;
    bool exact_fp = false;

    bool Init(bool enable_dirty, bool enable_exact_fp) {
        exact_fp = enable_exact_fp;
        map = static_cast<uint8_t*>(
            ::mmap(nullptr, 16u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (map == MAP_FAILED) return false;
        fastmem = map - kGuestBase;
        if (!jit.Init(fastmem, 16u << 20)) return false;
        if (enable_dirty) {
            dirty_pages.assign(mariachii::cpu::kDirtyPageEntries, 0u);
            jit.SetDirtyPageTable(dirty_pages.data());
        }
        if (exact_fp) {
            jit.NoteFpsrObserved();
            jit.EnableFpcrExactMode();
        }
        return true;
    }

    ~FuzzRunner() {
        jit.Shutdown();
        if (map && map != MAP_FAILED) ::munmap(map, 16u << 20);
    }

    struct Diff {
        bool mismatch = false;
        bool reached_jit = false;
        bool fully_compared = false;
        char msg[256]{};
    };

    struct Counters {
        uint64_t generated = 0;
        uint64_t reached_jit = 0;
        uint64_t fully_compared = 0;
        uint64_t skipped_nan_raw = 0;
        uint64_t skipped_nan_d = 0;
        uint64_t skipped_oracle_reject = 0;
        uint64_t skipped_oracle_oob = 0;
        uint64_t skipped_oracle_loop = 0;
        uint64_t mismatched = 0;
    };

    Diff RunAndCompare(const std::vector<uint32_t>& seq, const RefState& init_st,
                       Counters* counters = nullptr, bool inject_neg_control = false) {
        Diff diff{};
        if (counters) ++counters->generated;
        // Allocate code VA upfront so StepOracle gets exact cur_pc / code_va for ADR/BL/BR/BLR/RET!
        const size_t nwords = seq.size() + 1u;
        if (next_pc + nwords * 4u + 128u >= kCodeLimit) {
            jit.InvalidateCache(2u);
            next_pc = kCodeBase;
        }
        const uint64_t code_va = next_pc;

        // 1. Run oracle (tracking per-reg NaN taint in Fast mode only; Exact mode checks bit-exact NaNs)
        RefState ref = init_st;
        uint8_t nan_taint[32]{}; // Fast mode: 0=clean, 1=S, 2=D, 3=VS, 4=VD, 5=H, 6=VH
        size_t pc_i = 0;
        uint32_t steps = 0;
        while (pc_i < seq.size() && steps < 128u) {
            const uint64_t cur_pc = code_va + static_cast<uint64_t>(pc_i) * 4ull;
            const StepResult sr = StepOracle(ref, seq[pc_i], cur_pc, code_va, seq.size(), exact_fp);
            if (!sr.ok) {
                std::snprintf(diff.msg, sizeof(diff.msg), "oracle rejected insn[%zu]=0x%08x", pc_i, seq[pc_i]);
                diff.mismatch = true;
                if (counters) { ++counters->skipped_oracle_reject; ++counters->mismatched; }
                return diff;
            }
            if (!exact_fp) {
                if (sr.raw_v_read_mask != 0u) {
                    for (uint32_t r = 0; r < 32u; ++r) {
                        if (((sr.raw_v_read_mask >> r) & 1u) && nan_taint[r] != 0u) {
                            if (counters) ++counters->skipped_nan_raw;
                            return diff;
                        }
                    }
                }
                if (sr.reads_d_regs) {
                    for (uint32_t r = 0; r < 32u; ++r) {
                        if (((sr.d_read_mask >> r) & 1u) &&
                            (nan_taint[r] == 1u || nan_taint[r] == 3u || nan_taint[r] == 5u || nan_taint[r] == 6u)) {
                            if (counters) ++counters->skipped_nan_d;
                            return diff;
                        }
                    }
                }
                if (sr.v_rd2 < 32u) nan_taint[sr.v_rd2] = 0u;
                if (sr.v_rd < 32u) {
                    if (sr.v_copy_src < 32u) {
                        const uint8_t staint = nan_taint[sr.v_copy_src];
                        if (sr.copy_is_d && (staint == 1u || staint == 3u || staint == 5u || staint == 6u)) {
                            nan_taint[sr.v_rd] = 1u;
                        } else {
                            nan_taint[sr.v_rd] = staint;
                        }
                    } else if (sr.nan_out_kind != 0u) {
                        bool is_nan_out = false;
                        if (sr.nan_out_kind == 1u) {
                            is_nan_out = std::isnan(BitsTo<float>(ref.v[sr.v_rd][0]));
                        } else if (sr.nan_out_kind == 2u) {
                            is_nan_out = std::isnan(BitsTo<double>(ref.v[sr.v_rd][0]));
                        } else if (sr.nan_out_kind == 3u) {
                            const uint32_t* f = reinterpret_cast<const uint32_t*>(ref.v[sr.v_rd]);
                            for (int k = 0; k < 4; ++k) if (std::isnan(BitsTo<float>(f[k]))) is_nan_out = true;
                        } else if (sr.nan_out_kind == 4u) {
                            is_nan_out = std::isnan(BitsTo<double>(ref.v[sr.v_rd][0])) ||
                                         std::isnan(BitsTo<double>(ref.v[sr.v_rd][1]));
                        } else if (sr.nan_out_kind == 5u) {
                            is_nan_out = fp_exact::IsNaN(static_cast<uint16_t>(ref.v[sr.v_rd][0]));
                        } else {
                            const uint16_t* h = reinterpret_cast<const uint16_t*>(ref.v[sr.v_rd]);
                            for (int k = 0; k < 8; ++k) if (fp_exact::IsNaN(h[k])) is_nan_out = true;
                        }
                        nan_taint[sr.v_rd] = is_nan_out ? sr.nan_out_kind : 0u;
                    } else {
                        nan_taint[sr.v_rd] = 0u;
                    }
                }
            }
            const int64_t next_i = static_cast<int64_t>(pc_i) + sr.pc_delta_insns;
            if (next_i < 0 || next_i > static_cast<int64_t>(seq.size())) {
                std::snprintf(diff.msg, sizeof(diff.msg), "oracle branch out-of-bounds %lld",
                              static_cast<long long>(next_i));
                diff.mismatch = true;
                if (counters) { ++counters->skipped_oracle_oob; ++counters->mismatched; }
                return diff;
            }
            pc_i = static_cast<size_t>(next_i);
            ++steps;
        }
        if (pc_i != seq.size()) {
            std::snprintf(diff.msg, sizeof(diff.msg), "oracle loop limit at pc_i=%zu", pc_i);
            diff.mismatch = true;
            if (counters) { ++counters->skipped_oracle_loop; ++counters->mismatched; }
            return diff;
        }

        // 2. Emit sequence + SVC #0 into guest fastmem and run A64Jit (bounded multi-slice)
        std::memcpy(fastmem + code_va, seq.data(), seq.size() * 4u);
        std::memcpy(fastmem + code_va + seq.size() * 4u, &kSvcEnd, 4u);
        next_pc += (nwords * 4u + 63u) & ~63ull;

        std::memcpy(fastmem + kMemBase, init_st.mem, kMemBytes);

        CpuState cst{};
        jit.InitState(cst, 0u, code_va, init_st.sp);
        std::memcpy(cst.x, init_st.x, sizeof(cst.x));
        cst.nzcv = init_st.nzcv;
        cst.fpcr = init_st.fpcr;
        cst.fpsr = init_st.fpsr;
        cst.guest_mxcsr = fp_exact::FpcrToMxcsr(init_st.fpcr);
        std::memcpy(cst.v, init_st.v, sizeof(cst.v));

        diff.reached_jit = true;
        if (counters) ++counters->reached_jit;
        HaltReason hr = HaltReason::None;
        for (uint32_t slice = 0; slice < 32u; ++slice) {
            hr = jit.RunUntilHalt(cst);
            if (hr == HaltReason::Svc) break;
            if (hr == HaltReason::SliceDone || hr == HaltReason::UncompiledBranch) continue;
            break;
        }
        if (hr != HaltReason::Svc) {
            std::snprintf(diff.msg, sizeof(diff.msg), "JIT halt=%u (expected Svc) at pc=0x%llx",
                          static_cast<unsigned>(hr), static_cast<unsigned long long>(cst.pc));
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        if (inject_neg_control) {
            cst.x[0] ^= 1ull;
        }

        // 3. Compare full architectural state
        for (uint32_t i = 0; i < 31u; ++i) {
            if (cst.x[i] != ref.x[i]) {
                std::snprintf(diff.msg, sizeof(diff.msg), "X%u got=0x%016llx want=0x%016llx",
                              i, static_cast<unsigned long long>(cst.x[i]), static_cast<unsigned long long>(ref.x[i]));
                diff.mismatch = true;
                if (counters) ++counters->mismatched;
                return diff;
            }
        }
        if (cst.sp != ref.sp) {
            std::snprintf(diff.msg, sizeof(diff.msg), "SP got=0x%016llx want=0x%016llx",
                          static_cast<unsigned long long>(cst.sp), static_cast<unsigned long long>(ref.sp));
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        if (cst.nzcv != ref.nzcv) {
            std::snprintf(diff.msg, sizeof(diff.msg), "NZCV got=0x%08x want=0x%08x", cst.nzcv, ref.nzcv);
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        if ((cst.fpcr & fp_exact::kFpcrWriteMask) != (ref.fpcr & fp_exact::kFpcrWriteMask)) {
            std::snprintf(diff.msg, sizeof(diff.msg), "FPCR got=0x%08x want=0x%08x", cst.fpcr, ref.fpcr);
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        const uint32_t fpsr_mask = exact_fp ? fp_exact::kFpsrWriteMask : fp_exact::kFpsrQc;
        if ((cst.fpsr & fpsr_mask) != (ref.fpsr & fpsr_mask)) {
            std::snprintf(diff.msg, sizeof(diff.msg), "FPSR got=0x%08x want=0x%08x (mask=0x%08x)",
                          cst.fpsr & fpsr_mask, ref.fpsr & fpsr_mask, fpsr_mask);
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        for (uint32_t i = 0; i < 32u; ++i) {
            uint64_t g0 = cst.v[i][0], g1 = cst.v[i][1];
            uint64_t w0 = ref.v[i][0], w1 = ref.v[i][1];
            if (!exact_fp) {
                if (nan_taint[i] == 1u) {
                    g0 = (g0 & 0xFFFFFFFF00000000ull) | CanonF32(static_cast<uint32_t>(g0));
                    w0 = (w0 & 0xFFFFFFFF00000000ull) | CanonF32(static_cast<uint32_t>(w0));
                } else if (nan_taint[i] == 2u) {
                    g0 = CanonF64(g0);
                    w0 = CanonF64(w0);
                } else if (nan_taint[i] == 3u) {
                    auto cf2 = [](uint64_t x) {
                        return static_cast<uint64_t>(CanonF32(static_cast<uint32_t>(x))) |
                               (static_cast<uint64_t>(CanonF32(static_cast<uint32_t>(x >> 32))) << 32);
                    };
                    g0 = cf2(g0); g1 = cf2(g1); w0 = cf2(w0); w1 = cf2(w1);
                } else if (nan_taint[i] == 4u) {
                    g0 = CanonF64(g0); g1 = CanonF64(g1); w0 = CanonF64(w0); w1 = CanonF64(w1);
                } else if (nan_taint[i] == 5u) {
                    g0 = (g0 & 0xFFFFFFFFFFFF0000ull) | CanonF16(static_cast<uint16_t>(g0));
                    w0 = (w0 & 0xFFFFFFFFFFFF0000ull) | CanonF16(static_cast<uint16_t>(w0));
                } else if (nan_taint[i] == 6u) {
                    auto cf4 = [](uint64_t x) {
                        uint64_t out = 0;
                        for (int k = 0; k < 4; ++k) {
                            const uint16_t h = CanonF16(static_cast<uint16_t>(x >> (k * 16)));
                            out |= static_cast<uint64_t>(h) << (k * 16);
                        }
                        return out;
                    };
                    g0 = cf4(g0); g1 = cf4(g1); w0 = cf4(w0); w1 = cf4(w1);
                }
            }
            if (g0 != w0 || g1 != w1) {
                std::snprintf(diff.msg, sizeof(diff.msg),
                              "V%u got=[%016llx %016llx] want=[%016llx %016llx]",
                              i, static_cast<unsigned long long>(cst.v[i][0]), static_cast<unsigned long long>(cst.v[i][1]),
                              static_cast<unsigned long long>(ref.v[i][0]), static_cast<unsigned long long>(ref.v[i][1]));
                diff.mismatch = true;
                if (counters) ++counters->mismatched;
                return diff;
            }
        }
        const uint8_t* jmem = fastmem + kMemBase;
        for (size_t off = 0; off < kMemBytes; ++off) {
            if (jmem[off] != ref.mem[off]) {
                std::snprintf(diff.msg, sizeof(diff.msg),
                              "MEM[+0x%zx] got=0x%02x want=0x%02x", off, jmem[off], ref.mem[off]);
                diff.mismatch = true;
                if (counters) ++counters->mismatched;
                return diff;
            }
        }
        diff.fully_compared = true;
        if (counters) ++counters->fully_compared;
        return diff;
    }

    std::vector<uint32_t> Shrink(const std::vector<uint32_t>& seq, const RefState& init_st) {
        std::vector<uint32_t> cur = seq;
        bool improved = true;
        while (improved && cur.size() > 1u) {
            improved = false;
            // Try removing single instructions, then multi-instruction gadgets (e.g. ADR+BR/BLR+callee+RET).
            for (size_t span = 1u; span <= std::min<size_t>(6u, cur.size() - 1u); ++span) {
                for (size_t i = 0; i + span <= cur.size(); ++i) {
                    std::vector<uint32_t> cand;
                    cand.reserve(cur.size() - span);
                    for (size_t j = 0; j < cur.size(); ++j) {
                        if (j < i || j >= i + span) cand.push_back(cur[j]);
                    }
                    const Diff d = RunAndCompare(cand, init_st);
                    if (d.mismatch && std::strstr(d.msg, "oracle ") == nullptr) {
                        cur = std::move(cand);
                        improved = true;
                        break;
                    }
                }
                if (improved) break;
            }
        }
        return cur;
    }
};

FamilyFilter ParseFamily(const char* s) {
    if (std::strcmp(s, "alu") == 0) return FamilyFilter::Alu;
    if (std::strcmp(s, "bitfield") == 0) return FamilyFilter::Bitfield;
    if (std::strcmp(s, "muldiv") == 0) return FamilyFilter::MulDiv;
    if (std::strcmp(s, "cond") == 0) return FamilyFilter::Cond;
    if (std::strcmp(s, "mem") == 0) return FamilyFilter::Mem;
    if (std::strcmp(s, "atomic") == 0) return FamilyFilter::Atomic;
    if (std::strcmp(s, "fp") == 0) return FamilyFilter::Fp;
    if (std::strcmp(s, "neon") == 0) return FamilyFilter::Neon;
    if (std::strcmp(s, "fusion") == 0) return FamilyFilter::Fusion;
    if (std::strcmp(s, "fp16") == 0) return FamilyFilter::Fp16;
    if (std::strcmp(s, "branch") == 0) return FamilyFilter::Branch;
    return FamilyFilter::All;
}

void EmitFpSysregOp(Rng& rng, std::vector<uint32_t>& seq, bool allow_fpcr_write) {
    if (allow_fpcr_write && rng.Range(3) != 0u) {
        const uint32_t tmp = PickNonBaseNonLrGpr(rng);
        const uint32_t fpcr_val = PickFpcr(rng);
        const uint32_t imm16 = (fpcr_val >> 16) & 0xFFFFu;
        seq.push_back(0xD2A00000u | (imm16 << 5) | tmp); // MOVZ Xtmp, #imm16, LSL #16
        seq.push_back(0xD51B4400u | tmp);                // MSR FPCR, Xtmp
        return;
    }
    if (rng.Coin()) {
        seq.push_back(0xD51B443Fu); // MSR FPSR, XZR
    } else {
        const uint32_t rd = PickNonBaseNonLrGpr(rng);
        seq.push_back((rng.Coin() ? 0xD53B4420u : 0xD53B4400u) | rd); // MRS Xrd, FPSR / FPCR
    }
}

void GenSequence(Rng& rng, FamilyFilter fam, uint32_t max_len, bool exact_fp, std::vector<uint32_t>& seq) {
    seq.clear();
    const uint32_t target = 1u + rng.Range(max_len);
    while (seq.size() < target) {
        if (exact_fp && rng.Range(8) == 0u &&
            (fam == FamilyFilter::All || fam == FamilyFilter::Fp || fam == FamilyFilter::Fp16)) {
            EmitFpSysregOp(rng, seq, true);
            continue;
        }
        if (fam == FamilyFilter::Neon && rng.Range(8) == 0u) {
            // Reset FPSR.QC mid-sequence via MSR FPSR, XZR to test sticky + reset behavior.
            seq.push_back(0xD51B443Fu);
            continue;
        }
        const uint32_t pick = (fam == FamilyFilter::All) ? rng.Range(11) : (static_cast<uint32_t>(fam) - 1u);
        switch (pick) {
        case 0: seq.push_back(GenAlu(rng)); break;
        case 1: seq.push_back(GenBitfield(rng)); break;
        case 2: seq.push_back(GenMulDiv(rng)); break;
        case 3: seq.push_back(GenCond(rng)); break;
        case 4: seq.push_back(GenMem(rng, seq)); break;
        case 5: GenAtomicSeq(rng, seq); break;
        case 6: seq.push_back(GenFp(rng, exact_fp)); break;
        case 7: seq.push_back(GenNeon(rng)); break;
        case 8: GenFusionSeq(rng, seq, exact_fp); break;
        case 9: seq.push_back(GenFp16(rng)); break;
        default: GenBranch(rng, seq); break;
        }
    }
}


} // namespace mariachii::a64_fuzz

using namespace mariachii::a64_fuzz;

int main(int argc, char** argv) {
    uint64_t seed = 0x2026A64F1770BEEFull;
    uint32_t iters = 2500u;
    uint32_t max_len = 8u;
    bool do_shrink = true;
    bool dirty_mode = true;
    bool fpcr_mode = false;
    bool stress_mode = false;
    bool neg_control = false;
    FamilyFilter fam = FamilyFilter::All;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 0);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--max-len") == 0 && i + 1 < argc) {
            max_len = std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0)));
        } else if (std::strcmp(argv[i], "--shrink") == 0) {
            do_shrink = true;
        } else if (std::strcmp(argv[i], "--no-shrink") == 0) {
            do_shrink = false;
        } else if (std::strcmp(argv[i], "--no-dirty") == 0) {
            dirty_mode = false;
        } else if (std::strcmp(argv[i], "--fpcr") == 0) {
            fpcr_mode = true;
        } else if (std::strcmp(argv[i], "--negative-control") == 0) {
            neg_control = true;
        } else if (std::strcmp(argv[i], "--stress") == 0) {
            stress_mode = true;
            fpcr_mode = true;
            iters = 20000u;
            max_len = 12u;
        } else if (std::strcmp(argv[i], "--family") == 0 && i + 1 < argc) {
            fam = ParseFamily(argv[++i]);
        }
    }

    if (neg_control) {
        FuzzRunner runner;
        if (!runner.Init(false, false)) {
            std::fprintf(stderr, "a64_jit_fuzz: Init failed\n");
            return 2;
        }
        RefState init_st{};
        init_st.sp = kMemBase + 0x1000u;
        init_st.x[0] = 0x12345678ull;
        const std::vector<uint32_t> seq = {0x91000400u}; // ADD X0, X0, #1
        FuzzRunner::Counters c{};
        const auto d = runner.RunAndCompare(seq, init_st, &c, /*inject_neg_control=*/true);
        if (d.mismatch && c.mismatched == 1u && c.reached_jit == 1u && c.fully_compared == 0u) {
            std::printf("a64_jit_fuzz: NEGATIVE_CONTROL PASS (caught injected 1-bit mismatch: %s)\n", d.msg);
            return 0;
        }
        std::fprintf(stderr, "a64_jit_fuzz: NEGATIVE_CONTROL FAIL (mismatch=%d mismatched=%llu reached=%llu)\n",
                     d.mismatch ? 1 : 0, static_cast<unsigned long long>(c.mismatched),
                     static_cast<unsigned long long>(c.reached_jit));
        return 1;
    }

    Rng rng(seed);
    uint64_t total_insns = 0;
    uint32_t failures = 0;
    FuzzRunner::Counters total_c{};

    struct CaseGroup {
        bool use_exact_fp;
        uint32_t unique_cases;
        std::vector<bool> dirty_variants;
    };
    std::vector<CaseGroup> groups;
    if (stress_mode) {
        // Replay identical generated cases across dirty=0/1 for each FP mode.
        const uint32_t per_mode = std::max<uint32_t>(1u, iters / (dirty_mode ? 4u : 2u));
        const std::vector<bool> dv = dirty_mode ? std::vector<bool>{false, true} : std::vector<bool>{false};
        groups.push_back({false, per_mode, dv});
        groups.push_back({true, per_mode, dv});
    } else {
        const std::vector<bool> dv = dirty_mode ? std::vector<bool>{false, true} : std::vector<bool>{false};
        const uint32_t uniq = std::max<uint32_t>(1u, dirty_mode ? (iters / 2u + (iters & 1u)) : iters);
        groups.push_back({fpcr_mode, uniq, dv});
    }

    uint64_t unique_cases_total = 0;
    uint64_t total_runs = 0;
    for (const auto& grp : groups) {
        std::vector<std::unique_ptr<FuzzRunner>> runners;
        runners.reserve(grp.dirty_variants.size());
        for (bool use_dirty : grp.dirty_variants) {
            auto r = std::make_unique<FuzzRunner>();
            if (!r->Init(use_dirty, grp.use_exact_fp)) {
                std::fprintf(stderr, "a64_jit_fuzz: Init failed\n");
                return 2;
            }
            runners.push_back(std::move(r));
        }
        std::vector<uint32_t> seq;
        for (uint32_t it = 0; it < grp.unique_cases; ++it) {
            RefState init_st{};
            InitEdgeState(rng, init_st, grp.use_exact_fp, fam);
            GenSequence(rng, fam, max_len, grp.use_exact_fp, seq);
            ++unique_cases_total;
            for (size_t ri = 0; ri < runners.size(); ++ri) {
                total_insns += seq.size();
                ++total_runs;
                const auto d = runners[ri]->RunAndCompare(seq, init_st, &total_c);
                if (d.mismatch) {
                    ++failures;
                    std::vector<uint32_t> min_seq = do_shrink ? runners[ri]->Shrink(seq, init_st) : seq;
                    const auto md = runners[ri]->RunAndCompare(min_seq, init_st);
                    std::printf("FAIL case=%u dirty=%d exact_fp=%d seed=0x%llx | %s\n",
                                it, grp.dirty_variants[ri] ? 1 : 0, grp.use_exact_fp ? 1 : 0,
                                static_cast<unsigned long long>(seed), md.msg);
                    std::printf("  minimal sequence (%zu insns):", min_seq.size());
                    for (uint32_t w : min_seq) std::printf(" 0x%08x", w);
                    std::printf("\n");
                    std::printf("  init: nzcv=0x%08x fpcr=0x%08x fpsr=0x%08x sp=0x%llx x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx x8=0x%llx x19=0x%llx\n",
                                init_st.nzcv, init_st.fpcr, init_st.fpsr,
                                static_cast<unsigned long long>(init_st.sp),
                                static_cast<unsigned long long>(init_st.x[0]), static_cast<unsigned long long>(init_st.x[1]),
                                static_cast<unsigned long long>(init_st.x[2]), static_cast<unsigned long long>(init_st.x[3]),
                                static_cast<unsigned long long>(init_st.x[8]), static_cast<unsigned long long>(init_st.x[19]));
                    if (failures >= 10u) break;
                }
            }
            if (failures >= 10u) break;
        }
        if (failures >= 10u) break;
    }

    const uint64_t skipped_total = total_c.skipped_nan_raw + total_c.skipped_nan_d +
                                   total_c.skipped_oracle_reject + total_c.skipped_oracle_oob +
                                   total_c.skipped_oracle_loop;
    if (failures == 0u) {
        std::printf("a64_jit_fuzz: PASS | seed=0x%llx unique=%llu runs=%llu total_insns=%llu groups=%zu fpcr=%d "
                    "generated=%llu reached_jit=%llu fully_compared=%llu skipped=%llu "
                    "(nan_raw=%llu nan_d=%llu ora_rej=%llu ora_oob=%llu ora_loop=%llu) mismatched=%llu\n",
                    static_cast<unsigned long long>(seed),
                    static_cast<unsigned long long>(unique_cases_total),
                    static_cast<unsigned long long>(total_runs),
                    static_cast<unsigned long long>(total_insns),
                    groups.size(), fpcr_mode ? 1 : 0,
                    static_cast<unsigned long long>(total_c.generated),
                    static_cast<unsigned long long>(total_c.reached_jit),
                    static_cast<unsigned long long>(total_c.fully_compared),
                    static_cast<unsigned long long>(skipped_total),
                    static_cast<unsigned long long>(total_c.skipped_nan_raw),
                    static_cast<unsigned long long>(total_c.skipped_nan_d),
                    static_cast<unsigned long long>(total_c.skipped_oracle_reject),
                    static_cast<unsigned long long>(total_c.skipped_oracle_oob),
                    static_cast<unsigned long long>(total_c.skipped_oracle_loop),
                    static_cast<unsigned long long>(total_c.mismatched));
        return 0;
    }
    std::printf("a64_jit_fuzz: FAILED (%u failures across %llu runs / %llu insns | reached=%llu compared=%llu skipped=%llu)\n",
                failures, static_cast<unsigned long long>(total_runs), static_cast<unsigned long long>(total_insns),
                static_cast<unsigned long long>(total_c.reached_jit),
                static_cast<unsigned long long>(total_c.fully_compared),
                static_cast<unsigned long long>(skipped_total));
    return 1;
}
