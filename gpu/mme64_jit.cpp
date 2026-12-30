// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/mme64_jit.h"
#include "gpu/mme64_dataflow.h"
#include "cpu/x64_emitter.h"
#include "platform/ps5/log.h"

#include <cstddef>
#include <cstring>

namespace mariachii::gpu {

using namespace cpu;

namespace {

inline int32_t SignExtend16(uint32_t v) {
    return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
}

// The caller owns this immutable FIFO for the entire macro call. A short
// input reads as zero after EOF and must never touch the next guest page.
void PadShortFifo(const Mme64JitCtx* ctx, uint32_t* dst, size_t words) {
    if (ctx->param_count) std::memcpy(dst, ctx->params, ctx->param_count * sizeof(uint32_t));
    std::memset(dst + ctx->param_count, 0, (words - ctx->param_count) * sizeof(uint32_t));
}

constexpr int32_t kOffRegs = static_cast<int32_t>(offsetof(Mme64JitCtx, regs));
constexpr int32_t kOffCarry = static_cast<int32_t>(offsetof(Mme64JitCtx, carry));
constexpr int32_t kOffParams = static_cast<int32_t>(offsetof(Mme64JitCtx, params));
constexpr int32_t kOffParamCount = static_cast<int32_t>(offsetof(Mme64JitCtx, param_count));
constexpr int32_t kOffDataRam = static_cast<int32_t>(offsetof(Mme64JitCtx, data_ram));
constexpr int32_t kOffReadFn = static_cast<int32_t>(offsetof(Mme64JitCtx, read_fn));
constexpr int32_t kOffEmitFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_fn));
constexpr int32_t kOffEmitCbDataFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_cb_data_fn));
constexpr int32_t kOffEmitCbDataBulkFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_cb_data_bulk_fn));
constexpr int32_t kOffEmitCbBindFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_cb_bind_fn));
constexpr int32_t kOffEmitAmpereDrawFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_ampere_draw_fn));
constexpr int32_t kOffEmitM3dDrawFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_m3d_draw_fn));
constexpr int32_t kOffEmitRootFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_root_fn));
constexpr int32_t kOffEmitShadowCtrlFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_shadow_ctrl_fn));
constexpr int32_t kOffUser = static_cast<int32_t>(offsetof(Mme64JitCtx, user));
constexpr int32_t kOffLoadVal = static_cast<int32_t>(offsetof(Mme64JitCtx, load_val));
constexpr int32_t kOffAluRes = static_cast<int32_t>(offsetof(Mme64JitCtx, alu_res));
constexpr int32_t kOffEndNext = static_cast<int32_t>(offsetof(Mme64JitCtx, end_next));
constexpr int32_t kOffLoopCount = static_cast<int32_t>(offsetof(Mme64JitCtx, loop_count));
constexpr int32_t kOffBranchTaken = static_cast<int32_t>(offsetof(Mme64JitCtx, branch_taken));
constexpr int32_t kOffStopped = static_cast<int32_t>(offsetof(Mme64JitCtx, stopped));
constexpr int32_t kOffBranchCancelsEnd = static_cast<int32_t>(offsetof(Mme64JitCtx, branch_cancels_end));
constexpr int32_t kOffStepBudget = static_cast<int32_t>(offsetof(Mme64JitCtx, step_budget));
constexpr int32_t kOffFastRegs = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_regs));
constexpr int32_t kOffFastAction = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_action));
constexpr int32_t kOffFastDirty = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_dirty));
constexpr int32_t kOffShadowSaved = static_cast<int32_t>(offsetof(Mme64JitCtx, shadow_saved));
constexpr int32_t kOffFastRegCount = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_reg_count));
constexpr int32_t kOffStateDirtyMask = static_cast<int32_t>(offsetof(Mme64JitCtx, state_dirty_mask));
constexpr int32_t kOffDmaFifo = static_cast<int32_t>(offsetof(Mme64JitCtx, dma_fifo));
constexpr int32_t kOffDmaFifoPos = static_cast<int32_t>(offsetof(Mme64JitCtx, dma_fifo_pos));
constexpr int32_t kOffDmaFifoLen = static_cast<int32_t>(offsetof(Mme64JitCtx, dma_fifo_len));
constexpr int32_t kOffShadowModePlus1 = static_cast<int32_t>(offsetof(Mme64JitCtx, shadow_ram_mode_plus1));
constexpr int32_t kOffCbFastRem = static_cast<int32_t>(offsetof(Mme64JitCtx, cb_fast_rem));
constexpr int32_t kOffCbFastPtr = static_cast<int32_t>(offsetof(Mme64JitCtx, cb_fast_ptr));
constexpr int32_t kOffCurInstanceIdx = static_cast<int32_t>(offsetof(Mme64JitCtx, cur_instance_idx));
constexpr int32_t kOffCurDrawSubsequent = static_cast<int32_t>(offsetof(Mme64JitCtx, cur_draw_subsequent));
constexpr int32_t kOffSubseqFoldPtr = static_cast<int32_t>(offsetof(Mme64JitCtx, subseq_fold_ptr));
constexpr int32_t kOffSubseqFoldVcnt = static_cast<int32_t>(offsetof(Mme64JitCtx, subseq_fold_vcnt));
constexpr int32_t kOffSubseqFoldIndexed = static_cast<int32_t>(offsetof(Mme64JitCtx, subseq_fold_indexed));
constexpr int32_t kOffShortFifoPad = static_cast<int32_t>(offsetof(Mme64JitCtx, short_fifo_pad));

} // namespace

bool Mme64Jit::Init(size_t code_bytes) {
    if (ready_) return true;
    // MME64 dispatches through its own 256-slot array; skip the 32 MiB A64 PC hash table.
    ready_ = mem_.Init(code_bytes, /*allocate_lookup_table=*/false);
    Reset();
    return ready_;
}

void Mme64Jit::Shutdown() {
    if (ready_) {
        mem_.Shutdown();
        ready_ = false;
    }
    std::memset(fast_slots_, 0, sizeof(fast_slots_));
    std::memset(slots_, 0, sizeof(slots_));
    std::memset(shadow_fast_slots_, 0, sizeof(shadow_fast_slots_));
    std::memset(shadow_slots_, 0, sizeof(shadow_slots_));
    std::memset(shadow_compiled_, 0, sizeof(shadow_compiled_));
    std::memset(direct_, 0, sizeof(direct_));
    std::memset(impure_, 0, sizeof(impure_));
    std::memset(linear_, 0, sizeof(linear_));
    std::memset(has_cf_, 1, sizeof(has_cf_));
    std::memset(uses_dma_fifo_, 0, sizeof(uses_dma_fifo_));
    std::memset(written_blk_mask_, 0xFF, sizeof(written_blk_mask_));
    compiled_slots_ = 0;
}

void Mme64Jit::Reset() {
    mem_.ResetAndDecommitAfterFirstChunk(0u);
    std::memset(fast_slots_, 0, sizeof(fast_slots_));
    std::memset(slots_, 0, sizeof(slots_));
    std::memset(shadow_fast_slots_, 0, sizeof(shadow_fast_slots_));
    std::memset(shadow_slots_, 0, sizeof(shadow_slots_));
    std::memset(shadow_compiled_, 0, sizeof(shadow_compiled_));
    std::memset(direct_, 0, sizeof(direct_));
    std::memset(impure_, 0, sizeof(impure_));
    std::memset(linear_, 0, sizeof(linear_));
    std::memset(has_cf_, 1, sizeof(has_cf_));
    std::memset(uses_dma_fifo_, 0, sizeof(uses_dma_fifo_));
    std::memset(written_blk_mask_, 0xFF, sizeof(written_blk_mask_));
    compiled_slots_ = 0;
}

Mme64JitFn Mme64Jit::CompileSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                 size_t code_size, uint32_t start_pc, bool* out_impure) {
    uint32_t cf_mask = 0u;
    bool uses_dma_fifo = false;
    bool had_const_reg_write = false;
    Mme64JitFn fn = CompileSlotInternal(slot, code, code_size, start_pc, /*shadow_mode=*/false,
                                        out_impure, &cf_mask, &uses_dma_fifo, &had_const_reg_write);
    if (fn != nullptr) {
        if (!had_const_reg_write) {
            shadow_slots_[slot] = fn;
            shadow_fast_slots_[slot] = fast_slots_[slot];
            shadow_compiled_[slot] = true;
        }
    } else if (slot < Mme64Interpreter::kMaxMacros) {
        shadow_compiled_[slot] = true;
    }
    return fn;
}

Mme64Jit::FastSlot Mme64Jit::CompileShadowSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                               size_t code_size, uint32_t start_pc) {
    if (slot >= Mme64Interpreter::kMaxMacros) return FastSlot{};
    shadow_compiled_[slot] = true;
    if (!ready_ || !code || start_pc >= code_size) return FastSlot{};
    uint32_t cf_mask = 0u;
    bool uses_dma_fifo = false;
    bool had_const_reg_write = false;
    Mme64JitFn fn = CompileSlotInternal(slot, code, code_size, start_pc, /*shadow_mode=*/true,
                                        nullptr, &cf_mask, &uses_dma_fifo, &had_const_reg_write);
    shadow_slots_[slot] = fn;
    shadow_fast_slots_[slot] = {fn, uses_dma_fifo ? kCfDmaFifo : 0u};
    return shadow_fast_slots_[slot];
}

Mme64JitFn Mme64Jit::CompileSlotInternal(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                         size_t code_size, uint32_t start_pc, bool shadow_mode,
                                         bool* out_impure, uint32_t* out_cf_mask,
                                         bool* out_uses_dma_fifo, bool* out_had_const_reg_write) {
    if (!ready_ || !code || slot >= Mme64Interpreter::kMaxMacros || start_pc >= code_size) {
        return nullptr;
    }

    // 1. Pre-scan macro starting at start_pc (up to 256 insns).
    // Supports ALL ALU ops (including ADDC/SUBB/MULH/CLZ), sequential LOOPs, JAL, and BLT..BEQ!
    constexpr uint32_t kMaxInsns = mme::FlowPlan::kSteps;
    uint32_t count = 0;
    uint32_t max_reach = start_pc;
    bool end_next = false;
    bool is_impure = false;
    bool has_cf = false;
    // END takes effect after exactly one executed successor. Only fallthrough,
    // branch targets and counted loop transitions from END can consume it.
    bool may_end[kMaxInsns + 1]{};
    bool may_stop[kMaxInsns]{};
    bool uses_carry = false;
    bool uses_dma_fifo = false;
    bool uses_params = false;
    bool uses_predicate = false;
    bool may_emit_049 = false;
    bool had_const_reg_write = false;
    uint64_t written_blk_mask = 0ull;
    struct LoopRec {
        int32_t start;
        int32_t end;
    };
    LoopRec loops[16]{};
    uint32_t num_loops = 0;
    bool is_target[kMaxInsns + 1]{};
    auto reject = [&](const char* why, uint32_t detail) -> Mme64JitFn {
        static uint32_t s_rej_logs = 0;
        if (s_rej_logs < 32u) {
            ++s_rej_logs;
            platform::Log("mme64_jit: reject slot=%u pc=%u reason=%s(%u) count=%u",
                          slot, start_pc, why, detail, count);
        }
        return nullptr;
    };
    bool has_imm_158 = false;
    bool has_dyn_out_method = false;
    for (uint32_t pc = start_pc; pc < code_size && (pc - start_pc) < kMaxInsns; ++pc) {
        const auto& insn = code[pc];
        const uint32_t step = pc - start_pc;
        const bool is_pred = (insn.mask_true != 15 || insn.mask_false != 15);
        uses_params |= insn.load[0] || insn.load[1];
        uses_predicate |= is_pred;
        for (uint32_t a = 0; a < 2; ++a) {
            const uint32_t op = insn.op[a];
            if (op == 7) {
                uses_dma_fifo = true;
                is_impure = true;
            }
            if ((insn.imm[a] & 0xFFFu) == 0x158u || ((insn.imm[a] >> 12) & 0xFFFu) == 0x158u) {
                has_imm_158 = true;
            }
            if (op == 1 || op == 3 || op == 5) {
                uses_carry = true;
            }
            if (op == 22 || op == 30 || op == 31) {
                is_impure = true;
            }
            if (op == 23) { // LOOP
                has_cf = true;
                for (uint32_t li = 0; li < num_loops; ++li) {
                    if (static_cast<int32_t>(step) >= loops[li].start && static_cast<int32_t>(step) <= loops[li].end) {
                        return reject("nested_loop", step);
                    }
                }
                if (!insn.imm[a]) return reject("loop_zero", pc);
                const uint32_t skip_pc = pc + insn.imm[a];
                if (skip_pc > code_size || (skip_pc - start_pc) > kMaxInsns) return reject("loop_range", skip_pc - start_pc);
                if (skip_pc > max_reach) max_reach = skip_pc;
                is_target[skip_pc - start_pc] = true;
                if (insn.end) may_end[skip_pc - start_pc] = true;
                if (insn.imm[a] >= 2u) {
                    if (num_loops >= 16u) return reject("many_loops", num_loops);
                    loops[num_loops++] = {static_cast<int32_t>(step), static_cast<int32_t>(step + insn.imm[a] - 1u)};
                    if (step + 1u <= kMaxInsns) is_target[step + 1u] = true;
                }
            } else if (op == 24) { // JAL
                has_cf = true;
                if (!(insn.imm[a] & 0x7fffu)) return reject("jal_zero", pc);
                const uint32_t tpc = pc + (insn.imm[a] & 0x7FFFu);
                if (tpc >= code_size || (tpc - start_pc) >= kMaxInsns) return reject("jal_range", tpc - start_pc);
                if (tpc > max_reach) max_reach = tpc;
                is_target[tpc - start_pc] = true;
                if (insn.end) may_end[tpc - start_pc] = true;
            } else if (op >= 25 && op <= 29) { // BLT..BEQ
                has_cf = true;
                const int32_t off = static_cast<int32_t>(insn.imm[a] << 19) >> 19;
                if (off == -4096) {
                    may_stop[step] = true;
                } else {
                    const int32_t tpc = static_cast<int32_t>(pc) + off;
                    if (tpc < static_cast<int32_t>(start_pc) || tpc >= static_cast<int32_t>(code_size) ||
                        static_cast<uint32_t>(tpc - static_cast<int32_t>(start_pc)) >= kMaxInsns) {
                        return reject("br_range", static_cast<uint32_t>(off & 0xFFFF));
                    }
                    if (static_cast<uint32_t>(tpc) > max_reach) max_reach = static_cast<uint32_t>(tpc);
                    is_target[static_cast<uint32_t>(tpc - static_cast<int32_t>(start_pc))] = true;
                    if (insn.end) may_end[tpc - static_cast<int32_t>(start_pc)] = true;
                }
            }
        }
        if (insn.end) may_end[step + 1u] = true;
        for (uint32_t o = 0; o < 2u; ++o) {
            const uint32_t msel = insn.out_method[o];
            uint32_t raw = 0u;
            bool is_const_m = false;
            if (msel == 5u || msel == 6u) {
                raw = insn.imm[msel - 5u];
                is_const_m = true;
            } else if (msel == 8u || msel == 9u) {
                raw = insn.imm[msel - 8u] >> 12;
                is_const_m = true;
            } else if (msel == 10u) {
                raw = (insn.imm[0] << 16) | insn.imm[1];
                is_const_m = true;
            } else if (msel != 0u && msel <= 4u) {
                has_dyn_out_method = true;
            }
            if (is_const_m) {
                const uint32_t m0 = raw & 0xFFFu;
                const uint32_t inc0 = (raw >> 12) & 0xFu;
                if (m0 == 0x049u) {
                    const uint32_t esel = insn.out_emit[o];
                    bool const_track = (esel == 0u);
                    if (esel == 5u || esel == 6u) {
                        const uint32_t imm_v = insn.imm[esel - 5u];
                        if ((imm_v & 3u) < 2u) const_track = true;
                    }
                    if (!const_track) may_emit_049 = true;
                } else if (m0 < 0x049u && inc0 != 0u) {
                    may_emit_049 = true;
                }
                if (m0 == 0x158u ||
                    (inc0 != 0u && m0 >= 0x154u && m0 < 0x158u && (0x158u - m0) % inc0 == 0u)) {
                    uses_dma_fifo = true;
                    is_impure = true;
                }
            }
        }
        if (insn.out_method[0] >= 8 || insn.out_method[1] >= 8 ||
            insn.out_emit[0] > 10 || insn.out_emit[1] > 10) {
            return reject("out_sel", insn.out_emit[0]);
        }
        ++count;
        if (end_next && pc >= max_reach) break;
        if (insn.end && pc >= max_reach) end_next = true;
    }
    if (has_imm_158 && has_dyn_out_method) {
        uses_dma_fifo = true;
        is_impure = true;
    }
    if (!end_next || count == 0) return reject("max_insns", count);
    for (uint32_t i = 0; i < num_loops; ++i) {
        if (code[start_pc + loops[i].end].end) may_end[loops[i].start + 1] = true;
    }
    bool simple_loop[16]{};
    for (uint32_t i = 0; i < num_loops; ++i) {
        const auto& h_insn = code[start_pc + loops[i].start];
        const auto& h_lane_pred = (h_insn.mask_true != 15 || h_insn.mask_false != 15);
        bool ok = !h_lane_pred && !h_insn.end && !may_end[loops[i].start] && !may_stop[loops[i].start];
        // Header must have only the LOOP op as control-flow (no second branch in the other ALU).
        for (uint32_t a = 0; a < 2u && ok; ++a) {
            if (h_insn.op[a] >= 24u && h_insn.op[a] <= 29u) ok = false;
        }
        // Body [start+1 .. end] must have no inner branches, no END, no STOP, and no external jump targets.
        for (int32_t s = loops[i].start + 1; s <= loops[i].end && ok; ++s) {
            const auto& bi = code[start_pc + s];
            if (bi.end || may_end[s] || may_stop[s]) ok = false;
            if (s > loops[i].start + 1 && is_target[s]) ok = false;
            for (uint32_t a = 0; a < 2u && ok; ++a) {
                if (bi.op[a] >= 23u && bi.op[a] <= 29u) ok = false;
            }
        }
        // Reject if any branch/loop outside the body jumps into [start+1 .. end].
        for (uint32_t s = 0; s < count && ok; ++s) {
            if (static_cast<int32_t>(s) == loops[i].start) continue;
            const auto& si = code[start_pc + s];
            for (uint32_t a = 0; a < 2u && ok; ++a) {
                int32_t tgt = -1;
                if (si.op[a] == 23u) tgt = static_cast<int32_t>(s + si.imm[a]);
                else if (si.op[a] == 24u) tgt = static_cast<int32_t>(s + (si.imm[a] & 0x7FFFu));
                else if (si.op[a] >= 25u && si.op[a] <= 29u) {
                    const int32_t off = static_cast<int32_t>(si.imm[a] << 19) >> 19;
                    if (off != -4096) tgt = static_cast<int32_t>(s) + off;
                }
                if (tgt >= loops[i].start + 1 && tgt <= loops[i].end) ok = false;
            }
        }
        simple_loop[i] = ok;
    }
    // 2. Allocate space in dual-view RX/RW JitMemory
    constexpr size_t kMaxBytes = 98304;
    const JitSlice slice = mem_.Reserve(kMaxBytes);
    if (!slice.rx || !slice.rw) return reject("oom", static_cast<uint32_t>(mem_.UsedBytes()));

    X64Emitter e(slice.rw, slice.capacity);

    struct Fixup {
        size_t j_off;
        uint32_t target_step; // 999 = epilogue
    };
    Fixup fixups[1024];
    uint32_t fixup_count = 0;
    size_t step_off[kMaxInsns + 1]{};
    auto add_fixup = [&](size_t j_off, uint32_t target) {
        if (fixup_count < 1024) {
            fixups[fixup_count++] = {j_off, target};
        }
    };

    // Branching macros often consume their entire FIFO before the first
    // control transfer. A branch cannot skip or repeat a load in that prefix
    // unless some edge reaches the prefix itself. DMA remains dynamic.
    bool fixed_inputs = !uses_dma_fifo;
    if (fixed_inputs && has_cf && uses_params) {
        bool redirected = false;
        for (uint32_t step = 0; step < count; ++step) {
            const auto& insn = code[start_pc + step];
            redirected |= is_target[step];
            if (redirected && (insn.load[0] || insn.load[1])) {
                fixed_inputs = false;
                break;
            }
            for (const uint32_t op : insn.op) redirected |= op >= 23 && op <= 29;
        }
    }
    bool can_inline_pure = !shadow_mode && !may_emit_049;
    bool can_elide_dead_pure = can_inline_pure && (shadow_saved_ == nullptr);
    const bool linear = !has_cf && fixed_inputs && !uses_predicate && count <= mme::LinearPlan::kSteps;
    mme::LinearPlan plan;
    mme::FlowPlan flow;
    if (linear) {
        plan.Build(code + start_pc, count, uses_carry, fast_action_ ? fast_reg_count_ : 0u,
                   fast_action_, can_inline_pure, enable_cb_fast_fns_, shadow_mode, fast_dirty_,
                   can_elide_dead_pure, inline_m3d_draw_begin_);
        if (!shadow_mode && may_emit_049 && !plan.may_emit_049_special) {
            may_emit_049 = false;
            can_inline_pure = true;
            can_elide_dead_pure = (shadow_saved_ == nullptr);
            plan.Build(code + start_pc, count, uses_carry, fast_action_ ? fast_reg_count_ : 0u,
                       fast_action_, can_inline_pure, enable_cb_fast_fns_, shadow_mode, fast_dirty_,
                       can_elide_dead_pure, inline_m3d_draw_begin_);
        }
        uses_params = plan.uses_params;
    } else {
        flow.Build(code + start_pc, count, uses_carry);
    }
    // Use one bounds check for a whole fixed FIFO. Skip unused trailing
    // loads and keep the per-load check for one- and two-word inputs.
    unsigned required = 0, words = 0;
    if (fixed_inputs && uses_params) {
        for (unsigned step = 0; step < count; ++step) {
            for (unsigned l = 0; l < 2; ++l) {
                if (!code[start_pc + step].load[l]) continue;
                ++words;
                if (linear && !plan.events[mme::LinearPlan::Index(step, l)].last) continue;
                required = words;
            }
        }
    }
    // One size check for the full static input prefix. The uncommon short
    // path pads only the words consumed by this program.
    const bool guard_fifo = required != 0;
    const bool pad_in_ctx = guard_fifo && required <= 64u;
    const unsigned frame_bytes = plan.stack_bytes + (pad_in_ctx ? 0u : (required * 4u));
    // Save only the registers the generated function needs. Entry RSP is 8
    // modulo 16, and every call must leave the spill area above the return PC.
    mme::FlowPlan::Bindings pins;
    if (!linear) {
        pins.Count(flow, code + start_pc, count, is_target, fast_action_,
                   fast_action_ ? fast_reg_count_ : 0u, can_inline_pure,
                   enable_cb_fast_fns_, shadow_mode, inline_m3d_draw_begin_);
    }
    const bool cursor = linear ? !plan.static_methods :
        !flow.StaticMethods(code + start_pc, count, is_target, fast_action_ ? fast_reg_count_ : 0u);
    if (!linear) pins.BindTemporaries();
    bool r11_used_linear = false;
    bool has_fast_call_linear = false;
    bool uses_fast_regs_linear = false;
    if (linear) {
        const unsigned end_ev = count * mme::LinearPlan::kEvents;
        for (unsigned n = 1; n <= end_ev; ++n) {
            if (plan.events[n].last && plan.events[n].reg == R11) {
                r11_used_linear = true;
            }
            if (plan.events[n].call) {
                has_fast_call_linear = true;
            }
        }
        uint32_t sim_m = 0u, sim_inc = 0u;
        bool sim_known = true;
        for (uint32_t st = 0; st < count && !has_fast_call_linear; ++st) {
            const auto& si = code[start_pc + st];
            const auto* sn = &plan.events[mme::LinearPlan::Index(st, 0)];
            for (uint32_t o = 0; o < 2u; ++o) {
                if (si.out_method[o] != 0u) {
                    sim_known = !sn[4 + o].x.id;
                    sim_m = sn[4 + o].x.bits & 0xFFFu;
                    sim_inc = (sn[4 + o].x.bits >> 12) & 0xFu;
                }
                if (si.out_emit[o] != 0u) {
                    if (!sn[4 + o].elided) {
                        uses_fast_regs_linear = true;
                        if (!sim_known || fast_action_ == nullptr || sim_m >= fast_reg_count_) {
                            has_fast_call_linear = true;
                        } else if ((fast_action_[sim_m] & 1u) == 0u) {
                            if (sim_m >= 0x80u && (shadow_mode || may_emit_049)) {
                                has_fast_call_linear = true;
                            }
                        } else if (!(enable_cb_fast_fns_ && !shadow_mode &&
                                     (sim_m == 0x5F8u || sim_m == 0x35Eu || sim_m == 0x09Au ||
                                      sim_m == 0x09Cu || sim_m == 0x65Cu ||
                                      (inline_m3d_draw_begin_ && sim_m == 0x586u)))) {
                            has_fast_call_linear = true;
                        }
                    }
                    sim_m = (sim_m + sim_inc) & 0xFFFu;
                }
            }
        }
    }
    const bool leaf_mode = linear && !uses_dma_fifo && !uses_carry && !uses_predicate && !cursor &&
                           !plan.saves12 && !plan.saves13 && plan.stack_bytes == 0u &&
                           (!guard_fifo || pad_in_ctx) && !has_fast_call_linear && !r11_used_linear;
    const Reg ctx_reg = leaf_mode ? RDI : RBP;
    const Reg params_reg = leaf_mode ? RSI : R14;
    const Reg fast_regs_reg = leaf_mode ? R11 : RBX;
    const Reg emit_val_reg = leaf_mode ? RCX : RSI;

    const bool save12 = !leaf_mode && (cursor || plan.saves12 || (!linear && pins.Bind(R12)));
    const bool save13 = !leaf_mode && (cursor || plan.saves13 || (!linear && pins.Bind(R13)));
    const bool save14 = !leaf_mode && (!fixed_inputs || uses_params || (!linear && pins.Bind(R14)));
    const bool save15 = !leaf_mode && (uses_predicate || (!linear && pins.Bind(R15)));
    const unsigned saves = leaf_mode ? 0u : (2u + save12 + save13 + save14 + save15);
    const unsigned pad = (saves & 1u) ? 0u : 8u;
    const unsigned stack = leaf_mode ? 0u : (frame_bytes + ((pad - frame_bytes) & 15u));
    if (!leaf_mode) {
        e.Push(RBP);
        e.Push(RBX);
        if (save12) e.Push(R12);
        if (save13) e.Push(R13);
        if (save14) e.Push(R14);
        if (save15) e.Push(R15);
        if (stack) e.SubImm32(RSP, stack, true);
        e.Mov(RBP, RDI, true);
        e.Load64(RBX, RBP, kOffFastRegs);
        if (cursor) {
            e.Xor(R12, R12, false);
            e.Xor(R13, R13, false);
        }
    }
    int32_t next_input = 0;
    size_t short_jump = 0, fifo_ready = 0;
    if (guard_fifo) {
        if (!leaf_mode) e.Mov(R14, RSI, true);
        e.CmpImm32(RDX, required, true);
        short_jump = e.JccRel32Placeholder(CC_B);
        fifo_ready = e.Size();
    } else if (!fixed_inputs) {
        e.Store64(RBP, kOffParams, RSI);
        e.Store64(RBP, kOffParamCount, RDX);
        e.Xor(R14, R14, false);
    }
    if (leaf_mode && uses_fast_regs_linear) {
        e.Load64(R11, RDI, kOffFastRegs);
    }
    if (uses_carry) {
        e.Xor(RAX, RAX, false);
        e.Store32(RBP, kOffCarry, RAX);
    }
    if (flow.steps[0].live_in) e.Xor(RAX, RAX, false);
    for (auto live = flow.steps[0].live_in; live; live &= live - 1u) {
        const auto r = __builtin_ctz(live);
        if (pins.regs[r] == RSP) e.Store32(RBP, kOffRegs + r * 4, RAX);
        else e.Xor(pins.regs[r], pins.regs[r], false);
    }

    auto load_value = [&](Reg dst, mme::LinearPlan::Value value) {
        if (!value.id) {
            if (value.bits) e.MovImm32(dst, value.bits);
            else e.Xor(dst, dst, false);
        } else {
            const auto& def = plan.events[value.id];
            if (def.reg == RSP) e.Load32(dst, RSP, def.spill);
            else e.Mov(dst, def.reg, false);
        }
    };
    auto save_value = [&](const mme::LinearPlan::Event& def) {
        if (!def.last) return;
        if (def.reg == RSP) e.Store32(RSP, def.spill, RAX);
        else e.Mov(def.reg, RAX, false);
    };

    // Keep instruction-local FIFO values and ALU results in caller-saved registers
    // only when no callback can run before their final use.
    bool register_scratch = false;
    constexpr Reg scratch_regs[] = {R8, R9, R10, R11};
    auto load_scratch = [&](Reg dst, uint32_t index) {
        if (register_scratch) e.Mov(dst, scratch_regs[index], false);
        else e.Load32(dst, RBP, (index < 2 ? kOffLoadVal : kOffAluRes) + static_cast<int32_t>((index & 1u) * 4));
    };
    auto store_scratch = [&](uint32_t index) {
        if (register_scratch) e.Mov(scratch_regs[index], RAX, false);
        else e.Store32(RBP, (index < 2 ? kOffLoadVal : kOffAluRes) + static_cast<int32_t>((index & 1u) * 4), RAX);
    };
    auto emit_read_src = [&](Reg dst, uint32_t sel, uint32_t alu, const Mme64Interpreter::DecodedInsn& insn) {
        if (sel < 24) {
            if (pins.regs[sel] == RSP) e.Load32(dst, RBP, kOffRegs + static_cast<int32_t>(sel * 4));
            else e.Mov(dst, pins.regs[sel], false);
        } else if (sel == 24) {
            e.Xor(dst, dst, false);
        } else if (sel == 25) {
            e.MovImm32(dst, static_cast<uint32_t>(SignExtend16(insn.imm[alu])));
        } else if (sel == 26) {
            e.MovImm32(dst, static_cast<uint32_t>(SignExtend16(insn.imm[1u - alu])));
        } else if (sel == 27) {
            e.MovImm32(dst, (insn.imm[0] << 16) | insn.imm[1]);
        } else if (sel == 28) {
            load_scratch(dst, 0);
        } else if (sel == 29) {
            load_scratch(dst, 1);
        } else {
            e.Xor(dst, dst, false);
        }
    };

    auto emit_resolve_out = [&](Reg dst, uint32_t sel, uint32_t /*idx*/, const Mme64Interpreter::DecodedInsn& insn) {
        switch (sel) {
        case 1: load_scratch(dst, 2); break;
        case 2: load_scratch(dst, 3); break;
        case 3: load_scratch(dst, 0); break;
        case 4: load_scratch(dst, 1); break;
        case 5: e.MovImm32(dst, insn.imm[0]); break;
        case 6: e.MovImm32(dst, insn.imm[1]); break;
        case 8: e.MovImm32(dst, insn.imm[0] >> 12); break;
        case 9: e.MovImm32(dst, insn.imm[1] >> 12); break;
        case 10: e.MovImm32(dst, (insn.imm[0] << 16) | insn.imm[1]); break;
        default: e.Xor(dst, dst, false); break;
        }
    };

    uint32_t cf_mask = 0u;
    uint32_t pending_dirty_mask = 0u;
    bool pending_cb_rem_wipe = false;
    auto flush_pending_dirty = [&]() {
        if (pending_dirty_mask != 0u) {
            e.OrMemImm32(ctx_reg, kOffStateDirtyMask, pending_dirty_mask);
            pending_dirty_mask = 0u;
        }
        if (pending_cb_rem_wipe) {
            e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
            pending_cb_rem_wipe = false;
        }
    };
    struct DynMethodRange {
        uint16_t lo = 0;
        uint16_t stride = 0;
        uint16_t count = 0;
        bool valid = false;
    };
    DynMethodRange known_dyn_range{};
    uint32_t reg_const_val[24]{};
    bool reg_const_valid[24]{};
    uint32_t reg_known_mask[24]{};
    uint32_t reg_known_bits[24]{};
    DynMethodRange reg_dyn_range[24]{};
    uint32_t known_method_km = 0u;
    uint32_t known_method_kb = 0u;
    bool known_method_has_km = false;
    auto clear_const_tracking = [&]() {
        known_dyn_range.valid = false;
        known_method_has_km = false;
        std::memset(reg_const_valid, 0, sizeof(reg_const_valid));
        std::memset(reg_known_mask, 0, sizeof(reg_known_mask));
        std::memset(reg_known_bits, 0, sizeof(reg_known_bits));
        for (auto& rr : reg_dyn_range) rr.valid = false;
    };
    // Track compile-time constant (method, inc) per basic block (even in macros with control flow!)
    int32_t known_method = 0;
    int32_t known_inc = 0;
    // Hint for the most recent static-method safe pure-register stride range [safe_lo, safe_hi)
    // verified against fast_action_ == 0 and uniform fast_dirty_ for counted loop burst fast-paths.
    uint32_t hint_safe_lo = 0u;
    uint32_t hint_safe_hi = 0u;
    uint32_t hint_safe_inc = 0u;
    uint32_t hint_safe_dirty = 0u;
    auto update_safe_hint = [&](uint32_t m0, uint32_t inc0) {
        if (shadow_mode || may_emit_049 || uses_dma_fifo || shadow_saved_ != nullptr ||
            fast_action_ == nullptr || m0 >= fast_reg_count_ ||
            (inc0 != 1u && inc0 != 2u && inc0 != 4u && inc0 != 8u)) {
            return;
        }
        if ((fast_action_[m0] & 1u) != 0u || (m0 >= 0x8E0u && m0 <= 0x8E3u)) return;
        const uint32_t d0 = (fast_dirty_ != nullptr) ? fast_dirty_[m0] : 0u;
        uint32_t end_m = m0;
        while (end_m < fast_reg_count_ && end_m < 0x1000u &&
               (fast_action_[end_m] & 1u) == 0u &&
               !(end_m >= 0x8E0u && end_m <= 0x8E3u) &&
               (fast_dirty_ == nullptr || fast_dirty_[end_m] == d0)) {
            end_m += inc0;
        }
        if (end_m > m0) {
            hint_safe_lo = m0;
            hint_safe_hi = end_m;
            hint_safe_inc = inc0;
            hint_safe_dirty = d0;
        }
    };
    auto materialize_known = [&]() {
        if (known_method >= 0) {
            if (cursor) {
                e.MovImm32(R12, static_cast<uint32_t>(known_method));
                e.MovImm32(R13, static_cast<uint32_t>(known_inc));
            }
            known_method = -1;
        }
    };

    // Terminal delay-slot optimization: if the last instruction (count - 1) has no control-flow
    // or loop back-edge, it already falls straight into epilogue, so checking/setting end_next
    // purely for step == count - 1 is dead work (clears kCfEnd on hot macros like cbuf-bind!).
    bool last_is_terminal = false;
    if (has_cf && count >= 2u) {
        const auto& last_insn = code[start_pc + count - 1u];
        bool last_cf = (flow.steps[count - 1u].loop_back != 0u);
        for (uint32_t a = 0; a < 2u && !last_cf; ++a) {
            if (last_insn.op[a] >= 23u && last_insn.op[a] <= 29u) last_cf = true;
        }
        last_is_terminal = !last_cf;
    }
    bool need_end_flag = false;
    if (has_cf) {
        for (uint32_t s = 0; s < count; ++s) {
            if (may_end[s] && !(last_is_terminal && s == count - 1u)) {
                need_end_flag = true;
                break;
            }
        }
    }
    for (uint32_t step = 0; step < count; ++step) {
        if (is_target[step]) {
            flush_pending_dirty();
            materialize_known();
            clear_const_tracking();
        }
        step_off[step] = e.Size();
        const auto& insn = code[start_pc + step];
        const auto* nodes = linear ? &plan.events[mme::LinearPlan::Index(step, 0)] : nullptr;
        bool step_has_branch = false;
        bool step_branch_is_back = false;
        uint32_t branch_target_step = step + 1;
        bool step_has_loop = false;
        int32_t step_simple_loop_idx = -1;
        uint32_t loop_skip_step = step + 1;
        bool direct_branch = false;
        if (has_cf) {
            for (uint32_t a = 0; a < 2; ++a) {
                if (insn.op[a] >= 24 && insn.op[a] <= 29) step_has_branch = true;
                if (insn.op[a] == 23) step_has_loop = true;
            }
            if (step_has_loop) {
                for (uint32_t li = 0; li < num_loops; ++li) {
                    if (static_cast<int32_t>(step) == loops[li].start && simple_loop[li]) {
                        step_simple_loop_idx = static_cast<int32_t>(li);
                        break;
                    }
                }
            }
            // A single unpredicated branch (including STOP off==-4096) with no output or pending END
            // can branch directly. Preserve the step budget on back edges.
            const auto& lane = flow.steps[step];
            const bool br0 = (lane.execute & 1u) != 0u && insn.op[0] >= 24u && insn.op[0] <= 29u;
            const bool br1 = (lane.execute & 2u) != 0u && insn.op[1] >= 24u && insn.op[1] <= 29u;
            auto other_alu_inert = [&](uint32_t o) -> bool {
                if ((lane.execute & (1u << o)) == 0u) return true;
                return !uses_carry && insn.dst[o] >= 24u && insn.op[o] < 22u && insn.op[o] != 7u;
            };
            direct_branch = step_has_branch && !step_has_loop && !may_end[step] &&
                !lane.loop_back && !insn.end && !lane.write &&
                insn.mask_true == 15 && insn.mask_false == 15 &&
                !insn.out_method[0] && !insn.out_method[1] && !insn.out_emit[0] && !insn.out_emit[1] &&
                ((br0 && !br1 && other_alu_inert(1u)) || (br1 && !br0 && other_alu_inert(0u)));
            if (direct_branch) {
                flush_pending_dirty();
                materialize_known();
            }
            if (!direct_branch && (step_has_branch || (step_has_loop && step_simple_loop_idx < 0))) {
                e.Xor(RAX, RAX, false);
                e.Store32(RBP, kOffBranchTaken, RAX);
                if (insn.end) {
                    e.Store32(RBP, kOffBranchCancelsEnd, RAX);
                }
            }
        }

        const bool is_predicated = (insn.mask_true != 15 || insn.mask_false != 15);
        bool out0_may_call = false;
        if (insn.out_emit[0] != 0) {
            const bool out1_uses_scratch =
                (insn.out_method[1] >= 1u && insn.out_method[1] <= 4u) ||
                (insn.out_emit[1] >= 1u && insn.out_emit[1] <= 4u);
            if (out1_uses_scratch) {
                int32_t m0_est = known_method;
                if (insn.out_method[0] != 0) {
                    const uint32_t msel = insn.out_method[0];
                    if (msel == 5) m0_est = static_cast<int32_t>(insn.imm[0] & 0xFFFu);
                    else if (msel == 6) m0_est = static_cast<int32_t>(insn.imm[1] & 0xFFFu);
                    else if (msel == 8) m0_est = static_cast<int32_t>((insn.imm[0] >> 12) & 0xFFFu);
                    else if (msel == 9) m0_est = static_cast<int32_t>((insn.imm[1] >> 12) & 0xFFFu);
                    else if (msel == 10) m0_est = static_cast<int32_t>(((insn.imm[0] << 16) | insn.imm[1]) & 0xFFFu);
                    else m0_est = -1;
                }
                const bool out0_pred = ((insn.mask_true & insn.mask_false) & 4u) == 0u;
                const bool pure_inline0 =
                    !out0_pred && m0_est >= 0 && fast_action_ != nullptr &&
                    static_cast<uint32_t>(m0_est) < fast_reg_count_ &&
                    ((((fast_action_[m0_est] & 1u) == 0u) && !(m0_est >= 0x80 && (shadow_mode || may_emit_049))) ||
                     (enable_cb_fast_fns_ &&
                      (m0_est == 0x5F8 || m0_est == 0x35E || m0_est == 0x09A || m0_est == 0x09C || m0_est == 0x65C ||
                       (inline_m3d_draw_begin_ && !shadow_mode && m0_est == 0x586))));
                out0_may_call = !pure_inline0;
            }
        }
        register_scratch = insn.op[0] != 22 && insn.op[1] != 22 && !out0_may_call;
        // 1. Load FIFO parameters if referenced
        for (uint32_t l = 0; l < 2; ++l) {
            if (!insn.load[l]) continue;
            if (linear && !nodes[l].last) {
                ++next_input;
                continue;
            }
            if (uses_dma_fifo) {
                // If DMA FIFO has unread words (from 0x158 MME_DMA_READ_FIFOED), consume from dma_fifo first.
                e.Load32(RCX, RBP, kOffDmaFifoPos);
                e.Load32(RDX, RBP, kOffDmaFifoLen);
                e.Cmp(RCX, RDX, false);
                const size_t j_no_dma = e.JccRel32Placeholder(CC_AE);
                e.Load64(RDX, RBP, kOffDmaFifo);
                e.Mov(RAX, RCX, false);
                e.ShlImm(RAX, 2, true);
                e.LoadIndexed32(RAX, RDX, RAX, 0);
                e.AddImm32(RCX, 1, false);
                e.Store32(RBP, kOffDmaFifoPos, RCX);
                const size_t j_done = e.JmpRel32Placeholder();
                e.PatchRel32(j_no_dma, e.Size());
                e.Xor(RAX, RAX, false);
                e.Load64(RDX, RBP, kOffParamCount);
                e.Cmp(R14, RDX, true);
                const size_t j_eof = e.JccRel32Placeholder(CC_AE);
                e.Load64(RDX, RBP, kOffParams);
                e.Mov(RCX, R14, true);
                e.ShlImm(RCX, 2, true);
                e.LoadIndexed32(RAX, RDX, RCX, 0);
                e.AddImm32(R14, 1, true);
                e.PatchRel32(j_eof, e.Size());
                e.PatchRel32(j_done, e.Size());
            } else if (guard_fifo) {
                if (linear && nodes[l].reg != RSP) {
                    e.Load32(nodes[l].reg, params_reg, next_input++ * 4);
                    continue;
                }
                e.Load32(RAX, params_reg, next_input++ * 4);
            } else {
                // if (R14 < ctx->param_count) { EAX = ctx->params[R14++]; } else { EAX = 0; }
                e.Xor(RAX, RAX, false);
                e.CmpMem64(R14, RBP, kOffParamCount);
                const size_t j_eof = e.JccRel32Placeholder(CC_AE);
                e.Load64(RDX, RBP, kOffParams);
                e.Mov(RCX, R14, true);
                e.ShlImm(RCX, 2, true);
                e.LoadIndexed32(RAX, RDX, RCX, 0);
                e.AddImm32(R14, 1, true);
                e.PatchRel32(j_eof, e.Size());
            }
            if (linear) save_value(nodes[l]);
            else store_scratch(l);
        }

        // 2. Predication
        if (is_predicated) {
            emit_read_src(RAX, insn.pred_reg, 0, insn);
            e.MovImm32(R15, insn.mask_false);
            e.MovImm32(RDX, insn.mask_true);
            e.Test(RAX, RAX, false);
            e.Cmovcc(CC_NE, R15, RDX, false);
        }

        // 3. ALU 0 & ALU 1 (VLIW: both ALUs read old registers BEFORE committing dst[0] / dst[1]!)
        bool alu_wrote_dst[2]{false, false};
        bool alu_const_valid[2]{false, false};
        uint32_t alu_const_val[2]{0u, 0u};
        uint32_t alu_known_mask[2]{0u, 0u};
        uint32_t alu_known_bits[2]{0u, 0u};
        DynMethodRange alu_dyn_range[2]{};
        auto resolve_src_const = [&](uint32_t sel, uint32_t a_idx, uint32_t* out_v) -> bool {
            if (sel == 24u) { *out_v = 0u; return true; }
            if (sel == 25u) { *out_v = static_cast<uint32_t>(SignExtend16(insn.imm[a_idx])); return true; }
            if (sel == 26u) { *out_v = static_cast<uint32_t>(SignExtend16(insn.imm[1u - a_idx])); return true; }
            if (sel == 27u) { *out_v = (insn.imm[0] << 16) | insn.imm[1]; return true; }
            if (sel < 24u && reg_const_valid[sel]) { *out_v = reg_const_val[sel]; return true; }
            return false;
        };
        auto resolve_src_known = [&](uint32_t sel, uint32_t a_idx, uint32_t* out_km, uint32_t* out_kb) {
            if (sel == 24u) { *out_km = ~0u; *out_kb = 0u; return; }
            if (sel == 25u) { *out_km = ~0u; *out_kb = static_cast<uint32_t>(SignExtend16(insn.imm[a_idx])); return; }
            if (sel == 26u) { *out_km = ~0u; *out_kb = static_cast<uint32_t>(SignExtend16(insn.imm[1u - a_idx])); return; }
            if (sel == 27u) { *out_km = ~0u; *out_kb = (insn.imm[0] << 16) | insn.imm[1]; return; }
            if (sel < 24u) {
                if (reg_const_valid[sel]) { *out_km = ~0u; *out_kb = reg_const_val[sel]; return; }
                *out_km = reg_known_mask[sel]; *out_kb = reg_known_bits[sel]; return;
            }
            *out_km = 0u;
            *out_kb = 0u;
        };
        for (uint32_t a = 0; a < 2; ++a) {
            if (!linear) {
                uint32_t kma = 0u, ka = 0u, kmb = 0u, kb = 0u;
                resolve_src_known(insn.src_a[a], a, &kma, &ka);
                resolve_src_known(insn.src_b[a], a, &kmb, &kb);
                uint32_t km = 0u, kbits = 0u;
                switch (insn.op[a]) {
                case 0u: // ADD
                    if (!uses_carry) {
                        if (kma == ~0u && kmb == ~0u) {
                            km = ~0u; kbits = ka + kb;
                        } else if (kma == ~0u && ka == 0u) {
                            km = kmb; kbits = kb;
                            if (insn.src_b[a] < 24u && reg_dyn_range[insn.src_b[a]].valid) {
                                alu_dyn_range[a] = reg_dyn_range[insn.src_b[a]];
                            }
                        } else if (kmb == ~0u && kb == 0u) {
                            km = kma; kbits = ka;
                            if (insn.src_a[a] < 24u && reg_dyn_range[insn.src_a[a]].valid) {
                                alu_dyn_range[a] = reg_dyn_range[insn.src_a[a]];
                            }
                        } else if (((ka | ~kma) & (kb | ~kmb)) == 0u) {
                            km = kma & kmb;
                            kbits = (ka | kb) & km;
                        }
                    }
                    break;
                case 2u: // SUB
                    if (!uses_carry) {
                        if (kma == ~0u && kmb == ~0u) { km = ~0u; kbits = ka - kb; }
                        else if (kmb == ~0u && kb == 0u) { km = kma; kbits = ka; }
                    }
                    break;
                case 9u: // SLL
                    if (kmb == ~0u) {
                        const uint32_t sh = kb & 31u;
                        km = (sh == 0u) ? kma : ((kma << sh) | ((1u << sh) - 1u));
                        kbits = (ka << sh) & km;
                    }
                    break;
                case 10u: // SRL
                    if (kmb == ~0u) {
                        const uint32_t sh = kb & 31u;
                        km = (sh == 0u) ? kma : ((kma >> sh) | ~(~0u >> sh));
                        kbits = (ka >> sh) & km;
                    }
                    break;
                case 12u: // AND
                    km = (kma & ~ka) | (kmb & ~kb) | (kma & kmb);
                    kbits = ka & kb & km;
                    break;
                case 14u: // OR
                    km = (kma & ka) | (kmb & kb) | (kma & kmb);
                    kbits = (ka | kb) & km;
                    break;
                case 15u: // XOR
                    km = kma & kmb;
                    kbits = (ka ^ kb) & km;
                    break;
                case 16u: { // MERGE
                    const uint32_t src_bit = insn.imm[a] & 31u;
                    const uint32_t width = (insn.imm[a] >> 5) & 31u;
                    const uint32_t dst_bit = (insn.imm[a] >> 10) & 63u;
                    if (dst_bit >= 32u) {
                        km = ~0u; kbits = 0u;
                    } else if (width == 0u) {
                        km = kma; kbits = ka;
                    } else {
                        const uint64_t mask64 = (1ull << width) - 1ull;
                        const uint32_t dmask = static_cast<uint32_t>((mask64 << dst_bit) & 0xFFFFFFFFull);
                        const uint32_t skm = (src_bit == 0u) ? kmb : ((kmb >> src_bit) | ~(~0u >> src_bit));
                        const uint32_t skb = kb >> src_bit;
                        km = (kma & ~dmask) | ((skm << dst_bit) & dmask);
                        kbits = ((ka & ~dmask) | ((skb << dst_bit) & dmask)) & km;
                    }
                    uint32_t base_v = 0u;
                    if (resolve_src_const(insn.src_a[a], a, &base_v) && width >= 1u && width <= 4u && dst_bit < 12u) {
                        const uint32_t mask = (1u << width) - 1u;
                        const uint32_t m_lo = (base_v & 0xFFFu) & ~(mask << dst_bit);
                        const uint32_t stride = 1u << dst_bit;
                        const uint32_t cnt = 1u << width;
                        if (m_lo + (cnt - 1u) * stride < 0x1000u) {
                            alu_dyn_range[a] = {static_cast<uint16_t>(m_lo), static_cast<uint16_t>(stride),
                                                static_cast<uint16_t>(cnt), true};
                        }
                    }
                    break;
                }
                default:
                    break;
                }
                alu_known_mask[a] = km;
                alu_known_bits[a] = kbits;
                if (km == ~0u) {
                    alu_const_valid[a] = true;
                    alu_const_val[a] = kbits;
                }
                continue;
            }
            if (insn.op[a] == 16u) {
                uint32_t base_v = 0u;
                bool has_base = false;
                if (linear) {
                    if (!nodes[2 + a].x.id) { base_v = nodes[2 + a].x.bits; has_base = true; }
                } else {
                    has_base = resolve_src_const(insn.src_a[a], a, &base_v);
                }
                const uint32_t width = (insn.imm[a] >> 5) & 31u;
                const uint32_t dst_bit = (insn.imm[a] >> 10) & 63u;
                if (has_base && width >= 1u && width <= 4u && dst_bit < 12u) {
                    const uint32_t mask = (1u << width) - 1u;
                    const uint32_t m_lo = (base_v & 0xFFFu) & ~(mask << dst_bit);
                    const uint32_t stride = 1u << dst_bit;
                    const uint32_t cnt = 1u << width;
                    if (m_lo + (cnt - 1u) * stride < 0x1000u) {
                        alu_dyn_range[a] = {static_cast<uint16_t>(m_lo), static_cast<uint16_t>(stride),
                                            static_cast<uint16_t>(cnt), true};
                    }
                }
            } else if (insn.op[a] == 0u) {
                if (linear) {
                    if (!nodes[2 + a].x.id && !nodes[2 + a].y.id) {
                        alu_const_valid[a] = true;
                        alu_const_val[a] = nodes[2 + a].x.bits + nodes[2 + a].y.bits;
                    } else if (!nodes[2 + a].x.id && nodes[2 + a].x.bits == 0u &&
                               insn.src_b[a] < 24u && reg_dyn_range[insn.src_b[a]].valid) {
                        alu_dyn_range[a] = reg_dyn_range[insn.src_b[a]];
                    } else if (!nodes[2 + a].y.id && nodes[2 + a].y.bits == 0u &&
                               insn.src_a[a] < 24u && reg_dyn_range[insn.src_a[a]].valid) {
                        alu_dyn_range[a] = reg_dyn_range[insn.src_a[a]];
                    }
                }
            }
        }
        for (uint32_t a = 0; a < 2; ++a) {
            const bool out_uses_alu = (insn.out_method[0] == a + 1 || insn.out_method[1] == a + 1 ||
                                       insn.out_emit[0] == a + 1 || insn.out_emit[1] == a + 1);
            if (linear ? (!nodes[2 + a].last && !nodes[2 + a].effect)
                       : (!(flow.steps[step].execute & (1u << a)) ||
                          (direct_branch && !(insn.op[a] >= 24u && insn.op[a] <= 29u)))) {
                continue;
            }

            size_t j_skip_alu = 0;
            if (is_predicated) {
                if (out_uses_alu) {
                    e.Xor(RAX, RAX, false);
                    store_scratch(2u + a);
                }
                e.TestImm32(R15, static_cast<int32_t>(1u << a), false);
                j_skip_alu = e.JccRel32Placeholder(CC_E);
            }

            const bool move = !linear && !uses_carry && insn.op[a] == 0 &&
                (insn.src_a[a] == 24 || insn.src_b[a] == 24);
            const bool lin_imm_y =
                linear && !uses_carry && !nodes[2 + a].y.id &&
                (insn.op[a] == 0 || insn.op[a] == 2 || insn.op[a] == 9 || insn.op[a] == 10 ||
                 insn.op[a] == 11 || insn.op[a] == 12 || insn.op[a] == 14 || insn.op[a] == 15 ||
                 insn.op[a] == 16 || (insn.op[a] >= 17 && insn.op[a] <= 21));
            const bool lin_merge_skip_x =
                linear && insn.op[a] == 16 &&
                ((insn.imm[a] >> 10) >= 32u ||
                 (!nodes[2 + a].x.id && nodes[2 + a].x.bits == 0u));
            if (linear) {
                if (!lin_merge_skip_x) {
                    load_value(RAX, nodes[2 + a].x);
                }
                if (insn.op[a] != 30 && !lin_imm_y &&
                    !(insn.op[a] == 16 && (((insn.imm[a] >> 5) & 31u) == 0u || (insn.imm[a] >> 10) >= 32u))) {
                    load_value(RDX, nodes[2 + a].y);
                }
            } else if (insn.op[a] == 30) {
                emit_read_src(RAX, insn.src_a[a], a, insn);
            } else if (move) {
                emit_read_src(RAX, insn.src_a[a] == 24 ? insn.src_b[a] : insn.src_a[a], a, insn);
            } else {
                emit_read_src(RAX, insn.src_a[a], a, insn);
                emit_read_src(RDX, insn.src_b[a], a, insn);
            }
            const bool write_dst = (flow.steps[step].write & (1u << a)) != 0;

            switch (insn.op[a]) {
            case 0: // ADD
                if (move) break;
                if (lin_imm_y) {
                    if (nodes[2 + a].y.bits != 0u) e.AddImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                    break;
                }
                if (uses_carry) e.Xor(RCX, RCX, false);
                e.Add(RAX, RDX, false);
                if (uses_carry) {
                    e.Setcc(CC_B, RCX);
                    e.Store32(RBP, kOffCarry, RCX);
                }
                break;
            case 1: // ADDC
                e.Add(RAX, RDX, false);
                e.Load32(RCX, RBP, kOffCarry);
                e.Add(RAX, RCX, false);
                break;
            case 2: // SUB
                if (lin_imm_y) {
                    if (nodes[2 + a].y.bits != 0u) e.SubImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                    break;
                }
                if (uses_carry) e.Xor(RCX, RCX, false);
                e.Sub(RAX, RDX, false);
                if (uses_carry) {
                    e.Setcc(CC_B, RCX);
                    e.Store32(RBP, kOffCarry, RCX);
                }
                break;
            case 3: // SUBB
                e.Sub(RAX, RDX, false);
                e.Load32(RCX, RBP, kOffCarry);
                e.Sub(RAX, RCX, false);
                break;
            case 4: // MUL
                if (uses_carry) {
                    e.ImulRax(RDX, false);
                    e.Store32(RBP, kOffCarry, RDX);
                } else {
                    e.Imul(RAX, RDX, false);
                }
                break;
            case 5: // MULH
                e.Load32(RAX, RBP, kOffCarry);
                break;
            case 6: // MULU
                if (uses_carry) {
                    e.MulRax(RDX, false);
                    e.Store32(RBP, kOffCarry, RDX);
                } else {
                    e.Imul(RAX, RDX, false);
                }
                break;
            case 7: // EXTENDED (load barrier)
                e.Xor(RAX, RAX, false);
                break;
            case 8: // CLZ
                e.Lzcnt(RAX, RAX, false);
                break;
            case 9: // SLL
                if (lin_imm_y) {
                    const uint8_t s = static_cast<uint8_t>(nodes[2 + a].y.bits & 31u);
                    if (s != 0u) e.ShlImm(RAX, s, false);
                    break;
                }
                e.Mov(RCX, RDX, false);
                e.ShlCl(RAX, false);
                break;
            case 10: // SRL
                if (lin_imm_y) {
                    const uint8_t s = static_cast<uint8_t>(nodes[2 + a].y.bits & 31u);
                    if (s != 0u) e.ShrImm(RAX, s, false);
                    break;
                }
                e.Mov(RCX, RDX, false);
                e.ShrCl(RAX, false);
                break;
            case 11: // SRA
                if (lin_imm_y) {
                    const uint8_t s = static_cast<uint8_t>(nodes[2 + a].y.bits & 31u);
                    if (s != 0u) e.SarImm(RAX, s, false);
                    break;
                }
                e.Mov(RCX, RDX, false);
                e.SarCl(RAX, false);
                break;
            case 12: // AND
                if (lin_imm_y) {
                    e.AndImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                    break;
                }
                e.And(RAX, RDX, false);
                break;
            case 13: // NAND
                e.And(RAX, RDX, false);
                e.Not(RAX, false);
                break;
            case 14: // OR
                if (lin_imm_y) {
                    if (nodes[2 + a].y.bits != 0u) e.OrImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                    break;
                }
                e.Or(RAX, RDX, false);
                break;
            case 15: // XOR
                if (lin_imm_y) {
                    if (nodes[2 + a].y.bits != 0u) e.XorImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                    break;
                }
                e.Xor(RAX, RDX, false);
                break;
            case 16: { // MERGE
                const uint32_t src_bit = insn.imm[a] & 31u;
                const uint32_t width = (insn.imm[a] >> 5) & 31u;
                const uint32_t dst_bit = (insn.imm[a] >> 10) & 63u;
                if (dst_bit >= 32u) {
                    e.Xor(RAX, RAX, false);
                } else if (width == 0u) {
                    // no-op (keep RAX)
                } else {
                    const uint64_t mask64 = (1ull << width) - 1ull;
                    const uint32_t mask = static_cast<uint32_t>(mask64);
                    const uint32_t dst_mask = static_cast<uint32_t>((mask64 << dst_bit) & 0xFFFFFFFFull);
                    if (linear && !nodes[2 + a].x.id && nodes[2 + a].x.bits == 0u) {
                        load_value(RAX, nodes[2 + a].y);
                        if (src_bit != 0u) e.ShrImm(RAX, static_cast<uint8_t>(src_bit), false);
                        if (src_bit + width < 32u && !(src_bit == 0u && dst_bit + width >= 32u)) {
                            e.AndImm32(RAX, static_cast<int32_t>(mask), false);
                        }
                        if (dst_bit != 0u) e.ShlImm(RAX, static_cast<uint8_t>(dst_bit), false);
                    } else if (lin_imm_y) {
                        const uint32_t ins = static_cast<uint32_t>(
                            (static_cast<uint64_t>((nodes[2 + a].y.bits >> src_bit) & mask) << dst_bit) & 0xFFFFFFFFull);
                        if (~dst_mask != ~0u) e.AndImm32(RAX, static_cast<int32_t>(~dst_mask), false);
                        if (ins != 0u) e.OrImm32(RAX, static_cast<int32_t>(ins), false);
                    } else {
                        if (src_bit != 0) e.ShrImm(RDX, static_cast<uint8_t>(src_bit), false);
                        if (src_bit + width < 32u && !(src_bit == 0u && dst_bit + width >= 32u)) {
                            e.AndImm32(RDX, static_cast<int32_t>(mask), false);
                        }
                        if (dst_bit != 0) e.ShlImm(RDX, static_cast<uint8_t>(dst_bit), false);
                        if (~dst_mask != ~0u) e.AndImm32(RAX, static_cast<int32_t>(~dst_mask), false);
                        e.Or(RAX, RDX, false);
                    }
                }
                break;
            }
            case 17: // SLT
                e.Xor(RCX, RCX, false);
                if (lin_imm_y) e.CmpImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                else e.Cmp(RAX, RDX, false);
                e.Setcc(CC_L, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 18: // SLTU
                e.Xor(RCX, RCX, false);
                if (lin_imm_y) e.CmpImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                else e.Cmp(RAX, RDX, false);
                e.Setcc(CC_B, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 19: // SLE
                e.Xor(RCX, RCX, false);
                if (lin_imm_y) e.CmpImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                else e.Cmp(RAX, RDX, false);
                e.Setcc(CC_LE, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 20: // SLEU
                e.Xor(RCX, RCX, false);
                if (lin_imm_y) e.CmpImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                else e.Cmp(RAX, RDX, false);
                e.Setcc(CC_BE, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 21: // SEQ
                e.Xor(RCX, RCX, false);
                if (lin_imm_y) e.CmpImm32(RAX, static_cast<int32_t>(nodes[2 + a].y.bits), false);
                else e.Cmp(RAX, RDX, false);
                e.Setcc(CC_E, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 22: { // STATE: fast inline read from fast_regs[addr] when available!
                e.Add(RAX, RDX, false);
                e.AndImm32(RAX, 0xFFFF, false);
                size_t j_rslow1 = 0;
                if (trust_fast_tables_) {
                    e.Load32(RCX, RBP, kOffFastRegCount);
                    e.Cmp(RAX, RCX, false);
                    const size_t j_rslow2 = e.JccRel32Placeholder(CC_AE);
                    e.ShlImm(RAX, 2, true);
                    e.LoadIndexed32(RAX, RBX, RAX, 0);
                    const size_t j_rdone = e.JmpRel32Placeholder();
                    e.PatchRel32(j_rslow2, e.Size());
                    flush_pending_dirty();
                    e.Mov(RDI, RAX, false);
                    e.Load64(RSI, RBP, kOffUser);
                    e.Load64(RAX, RBP, kOffReadFn);
                    e.CallReg(RAX);
                    e.PatchRel32(j_rdone, e.Size());
                } else {
                    e.Load64(RDX, RBP, kOffFastRegs);
                    e.Test(RDX, RDX, true);
                    j_rslow1 = e.JccRel32Placeholder(CC_E);
                    e.Load32(RCX, RBP, kOffFastRegCount);
                    e.Cmp(RAX, RCX, false);
                    const size_t j_rslow2 = e.JccRel32Placeholder(CC_AE);
                    e.ShlImm(RAX, 2, true);
                    e.LoadIndexed32(RAX, RDX, RAX, 0);
                    const size_t j_rdone = e.JmpRel32Placeholder();
                    const size_t rslow_off = e.Size();
                    e.PatchRel32(j_rslow1, rslow_off);
                    e.PatchRel32(j_rslow2, rslow_off);
                    e.Mov(RDI, RAX, false);
                    e.Load64(RSI, RBP, kOffUser);
                    e.Load64(RAX, RBP, kOffReadFn);
                    e.CallReg(RAX);
                    e.PatchRel32(j_rdone, e.Size());
                }
                break;
            }
            case 23: { // LOOP
                loop_skip_step = step + insn.imm[a];
                if (step_simple_loop_idx >= 0) {
                    // Store raw trip count N in loop_count; 0-trip skip + hoisted step_budget run at step end.
                    e.Store32(RBP, kOffLoopCount, RAX);
                } else {
                    e.Test(RAX, RAX, false);
                    const size_t j_nz = e.JccRel32Placeholder(CC_NE);
                    e.MovImm32(RCX, 1u);
                    e.Store32(RBP, kOffBranchTaken, RCX);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_nz, e.Size());
                    if (insn.imm[a] >= 2u) {
                        e.SubImm32(RAX, 1, false);
                        e.Store32(RBP, kOffLoopCount, RAX);
                    }
                    e.PatchRel32(j_done, e.Size());
                }
                e.Xor(RAX, RAX, false);
                break;
            }
            case 24: // JAL
                branch_target_step = step + (insn.imm[a] & 0x7FFFu);
                if (direct_branch) {
                    add_fixup(e.JmpRel32Placeholder(), branch_target_step);
                    continue;
                }
                e.MovImm32(RCX, 1u);
                e.Store32(RBP, kOffBranchTaken, RCX);
                e.Xor(RAX, RAX, false);
                break;
            case 25: case 26: case 27: case 28: case 29: { // BLT..BEQ
                const uint32_t imm = insn.imm[a];
                const bool want_true = (imm & 0x8000u) != 0;
                const int32_t off = static_cast<int32_t>(imm << 19) >> 19;
                Cc cc = CC_E;
                if (insn.op[a] == 25) cc = want_true ? CC_L : CC_GE;
                else if (insn.op[a] == 26) cc = want_true ? CC_B : CC_AE;
                else if (insn.op[a] == 27) cc = want_true ? CC_LE : CC_G;
                else if (insn.op[a] == 28) cc = want_true ? CC_BE : CC_A;
                else cc = want_true ? CC_E : CC_NE;
                e.Cmp(RAX, RDX, false);
                // Invert cc to skip when branch NOT taken
                Cc skip_cc = (cc == CC_L) ? CC_GE : (cc == CC_GE) ? CC_L :
                             (cc == CC_B) ? CC_AE : (cc == CC_AE) ? CC_B :
                             (cc == CC_LE) ? CC_G : (cc == CC_G) ? CC_LE :
                             (cc == CC_BE) ? CC_A : (cc == CC_A) ? CC_BE :
                             (cc == CC_E) ? CC_NE : CC_E;
                if (direct_branch) {
                    if (off == -4096) {
                        add_fixup(e.JccRel32Placeholder(cc), 999u);
                    } else {
                        const auto target = static_cast<uint32_t>(static_cast<int32_t>(step) + off);
                        if (off > 0) {
                            add_fixup(e.JccRel32Placeholder(cc), target);
                        } else {
                            cf_mask |= kCfBudget;
                            const auto skip = e.JccRel32Placeholder(skip_cc);
                            e.SubMemImm32(RBP, kOffStepBudget, 1, false);
                            add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                            add_fixup(e.JmpRel32Placeholder(), target);
                            e.PatchRel32(skip, e.Size());
                        }
                    }
                    continue;
                }
                const size_t j_nt = e.JccRel32Placeholder(skip_cc);
                if (off == -4096) {
                    e.MovImm32(RCX, 1u);
                    e.Store32(RBP, kOffStopped, RCX);
                } else {
                    branch_target_step = static_cast<uint32_t>(static_cast<int32_t>(step) + off);
                    if (off <= 0) step_branch_is_back = true;
                    e.MovImm32(RCX, 1u);
                    e.Store32(RBP, kOffBranchTaken, RCX);
                    if (insn.end && (imm & 0x4000u) != 0) {
                        e.Store32(RBP, kOffBranchCancelsEnd, RCX);
                    }
                }
                e.PatchRel32(j_nt, e.Size());
                e.Xor(RAX, RAX, false);
                break;
            }
            case 30: // DREAD: data_ram_[va & (kDataRamWords - 1)]
                if ((insn.src_a[a] == 24u || insn.src_a[a] == 25u) && insn.src_b[a] == 24u) {
                    const uint32_t cidx = ((insn.src_a[a] == 25u ? insn.imm[a] : 0u)) &
                                          (Mme64Interpreter::kDataRamWords - 1u);
                    e.Load64(RDX, ctx_reg, kOffDataRam);
                    e.Load32(RAX, RDX, static_cast<int32_t>(cidx * 4u));
                } else {
                    e.AndImm32(RAX, static_cast<int32_t>(Mme64Interpreter::kDataRamWords - 1), false);
                    e.ShlImm(RAX, 2, true);
                    e.Load64(RDX, ctx_reg, kOffDataRam);
                    e.LoadIndexed32(RAX, RDX, RAX, 0);
                }
                break;
            case 31: // DWRITE: data_ram_[va & (kDataRamWords - 1)] = vb
                e.AndImm32(RAX, static_cast<int32_t>(Mme64Interpreter::kDataRamWords - 1), false);
                e.ShlImm(RAX, 2, true);
                e.Load64(RCX, ctx_reg, kOffDataRam);
                e.StoreIndexed32(RCX, RAX, 0, RDX);
                // DWRITE emits the default ALU result, never the temporary RAM index.
                if (out_uses_alu || write_dst) e.Xor(RAX, RAX, false);
                break;
            default:
                break;
            }

            if (linear) {
                save_value(nodes[2 + a]);
                continue;
            }

            const bool a0_conflicts_a1 = (a == 0u) && (insn.dst[0] < 24u) &&
                                         (insn.src_a[1] == insn.dst[0] || insn.src_b[1] == insn.dst[0]);
            const bool a1_conflicts_a0 = (a == 1u) && alu_wrote_dst[0] && (insn.dst[1] == insn.dst[0]);
            if (write_dst && insn.dst[a] < 24 && !out_uses_alu && !a0_conflicts_a1 && !a1_conflicts_a0) {
                const auto reg = pins.regs[insn.dst[a]];
                if (reg == RSP) e.Store32(RBP, kOffRegs + static_cast<int32_t>(insn.dst[a] * 4), RAX);
                else e.Mov(reg, RAX, false);
            } else if (out_uses_alu || (write_dst && insn.dst[a] < 24)) {
                store_scratch(2u + a);
                if (write_dst && insn.dst[a] < 24) alu_wrote_dst[a] = true;
            }

            if (is_predicated) {
                e.PatchRel32(j_skip_alu, e.Size());
            }
        }
        // Commit ALU0 & ALU1 destination registers after both ALUs have read old register state
        for (uint32_t a = 0; a < 2; ++a) {
            if (!alu_wrote_dst[a]) continue;
            size_t j_skip_wb = 0;
            if (is_predicated) {
                e.TestImm32(R15, static_cast<int32_t>(1u << a), false);
                j_skip_wb = e.JccRel32Placeholder(CC_E);
            }
            const auto reg = pins.regs[insn.dst[a]];
            if (reg == RSP) {
                load_scratch(RAX, 2u + a);
                e.Store32(RBP, kOffRegs + static_cast<int32_t>(insn.dst[a] * 4), RAX);
            } else {
                load_scratch(reg, 2u + a);
            }
            if (is_predicated) {
                e.PatchRel32(j_skip_wb, e.Size());
            }
        }

        for (uint32_t a = 0; a < 2; ++a) {
            if (insn.dst[a] < 24u && (linear ? (nodes[2 + a].last || insn.op[a] == 16u || insn.op[a] == 0u)
                                             : ((flow.steps[step].write & (1u << a)) != 0u))) {
                const uint32_t d = insn.dst[a];
                if (is_predicated) {
                    reg_const_valid[d] = false;
                    reg_known_mask[d] = 0u;
                    reg_known_bits[d] = 0u;
                    reg_dyn_range[d].valid = false;
                } else {
                    reg_const_valid[d] = alu_const_valid[a];
                    reg_const_val[d] = alu_const_val[a];
                    reg_known_mask[d] = alu_known_mask[a];
                    reg_known_bits[d] = alu_known_bits[a];
                    reg_dyn_range[d] = alu_dyn_range[a];
                }
            }
        }
        // 4. Method/Emit output units 0 & 1
        for (uint32_t o = 0; o < 2; ++o) {
            if (insn.out_method[o] == 0 && insn.out_emit[o] == 0) continue;

            const bool out_pred = ((insn.mask_true & insn.mask_false) & (1u << (2u + o))) == 0u;
            size_t j_skip_out = 0;
            if (out_pred) {
                flush_pending_dirty();
                materialize_known();
                e.TestImm32(R15, static_cast<int32_t>(1u << (2u + o)), false);
                j_skip_out = e.JccRel32Placeholder(CC_E);
            }

            int32_t slot_const_m = -1;
            int32_t slot_const_inc = 0;
            if (insn.out_method[o] != 0) {
                const uint32_t msel = insn.out_method[o];
                bool is_const_m = false;
                uint32_t cval = 0;
                if (linear) {
                    is_const_m = !nodes[4 + o].x.id;
                    cval = nodes[4 + o].x.bits;
                } else if (msel == 5) { cval = insn.imm[0]; is_const_m = true; }
                else if (msel == 6) { cval = insn.imm[1]; is_const_m = true; }
                else if (msel == 8) { cval = insn.imm[0] >> 12; is_const_m = true; }
                else if (msel == 9) { cval = insn.imm[1] >> 12; is_const_m = true; }
                else if (msel == 10) { cval = (insn.imm[0] << 16) | insn.imm[1]; is_const_m = true; }
                if (is_const_m && !out_pred) {
                    known_method = static_cast<int32_t>(cval & 0xFFFu);
                    known_inc = static_cast<int32_t>((cval >> 12) & 0xFu);
                    known_dyn_range.valid = false;
                    known_method_has_km = false;
                    update_safe_hint(static_cast<uint32_t>(known_method), static_cast<uint32_t>(known_inc));
                } else if (is_const_m) {
                    known_method = -1;
                    known_dyn_range.valid = false;
                    known_method_has_km = false;
                    slot_const_m = static_cast<int32_t>(cval & 0xFFFu);
                    slot_const_inc = static_cast<int32_t>((cval >> 12) & 0xFu);
                    if (insn.out_emit[o] == 0) {
                        e.MovImm32(R12, static_cast<uint32_t>(slot_const_m));
                        e.MovImm32(R13, static_cast<uint32_t>(slot_const_inc));
                    }
                } else {
                    known_method = -1;
                    known_dyn_range.valid = false;
                    known_method_has_km = false;
                    if (!out_pred && (msel == 1u || msel == 2u)) {
                        if (alu_dyn_range[msel - 1u].valid) {
                            known_dyn_range = alu_dyn_range[msel - 1u];
                        }
                        if (!linear && alu_known_mask[msel - 1u] != 0u) {
                            known_method_km = alu_known_mask[msel - 1u];
                            known_method_kb = alu_known_bits[msel - 1u];
                            known_method_has_km = true;
                        }
                    }
                    if (linear) load_value(RAX, nodes[4 + o].x);
                    else emit_resolve_out(RAX, msel, o, insn);
                    e.Mov(R12, RAX, false);
                    e.AndImm32(R12, 0xFFF, false);
                    e.Mov(R13, RAX, false);
                    e.ShrImm(R13, 12, false);
                    e.AndImm32(R13, 0xF, false);
                }
            }
            if (insn.out_emit[o] != 0) {
                const int32_t eff_m = (known_method >= 0) ? known_method : slot_const_m;
                const int32_t eff_inc = (known_method >= 0) ? known_inc : slot_const_inc;
                if (linear && nodes[4 + o].elided) {
                    if (eff_m < 0 || eff_m >= 0x80) had_const_reg_write = true;
                    const uint32_t next_m = static_cast<uint32_t>((eff_m + eff_inc) & 0xFFF);
                    if (known_method >= 0) {
                        known_method = static_cast<int32_t>(next_m);
                    } else {
                        e.MovImm32(R12, next_m);
                        e.MovImm32(R13, static_cast<uint32_t>(eff_inc));
                    }
                    continue;
                }
                const bool is_static_pure_emit =
                    eff_m >= 0 && fast_action_ != nullptr &&
                    static_cast<uint32_t>(eff_m) < fast_reg_count_ &&
                    (fast_action_[eff_m] & 1u) == 0u;
                bool has_const_val = false;
                uint32_t const_val = 0u;
                if (linear) {
                    has_const_val = !nodes[4 + o].y.id;
                    const_val = nodes[4 + o].y.bits;
                } else {
                    const uint32_t esel = insn.out_emit[o];
                    if (esel == 5u) { has_const_val = true; const_val = insn.imm[0]; }
                    else if (esel == 6u) { has_const_val = true; const_val = insn.imm[1]; }
                    else if (esel == 8u) { has_const_val = true; const_val = insn.imm[0] >> 12; }
                    else if (esel == 9u) { has_const_val = true; const_val = insn.imm[1] >> 12; }
                    else if (esel == 10u) { has_const_val = true; const_val = (insn.imm[0] << 16) | insn.imm[1]; }
                    else if ((esel == 1u || esel == 2u) && alu_const_valid[esel - 1u]) {
                        has_const_val = true;
                        const_val = alu_const_val[esel - 1u];
                    }
                }
                const bool skip_val_load =
                    has_const_val && is_static_pure_emit &&
                    !(eff_m >= 0x80 && (shadow_mode || may_emit_049));
                if (!skip_val_load) {
                    if (linear) load_value(emit_val_reg, nodes[4 + o].y);
                    else emit_resolve_out(emit_val_reg, insn.out_emit[o], o, insn);
                }
                if (eff_m >= 0 && eff_m < 0xE00 && eff_inc == 0 && !may_emit_049) {
                    if (eff_m < 0x8E4 || eff_m > 0x8F3) {
                        written_blk_mask |= (1ull << (static_cast<uint32_t>(eff_m) >> 6));
                    }
                } else if (eff_m >= 0 && eff_m < 0xE00 && num_loops == 0 && !may_emit_049) {
                    if (eff_m < 0x8E4 || eff_m > 0x8F3) {
                        written_blk_mask |= (1ull << (static_cast<uint32_t>(eff_m) >> 6));
                    }
                } else if (eff_m < 0 && !may_emit_049) {
                    // Dynamic emits check fast_action_[R12] != 0 at runtime (including inside loops;
                    // shadow_saved_ sets bit 1), so they do not need to poison written_blk_mask to ~0ull!
                } else {
                    written_blk_mask = ~0ull;
                }
                if (eff_m >= 0 && fast_action_ != nullptr &&
                    static_cast<uint32_t>(eff_m) < fast_reg_count_) {
                    if ((fast_action_[eff_m] & 1u) == 0u) {
                        if (eff_m >= 0x80) had_const_reg_write = true;
                        if (eff_m >= 0x80 && (shadow_mode || may_emit_049)) {
                            // Exact shadow-RAM-aware direct store: falls back to emit_fn whenever
                            // fast_action_[eff_m] != 0 (covers both shadow_saved_ bit 1 AND mid-macro
                            // shadow_ram_special_ via kAllActionTable pointer swap!).
                            // Defer pending_dirty_mask flush into the slow branch (zero RMWs on fast path).
                            e.Load64(RAX, ctx_reg, kOffFastAction);
                            e.CmpMem8Imm(RAX, eff_m, 0);
                            const size_t j_slow_fa = e.JccRel32Placeholder(CC_NE);
                            if (shadow_saved_ == nullptr && fast_dirty_ != nullptr && fast_dirty_[eff_m] != 0u) {
                                e.Load32(RAX, fast_regs_reg, eff_m * 4);
                                e.Cmp(RAX, emit_val_reg, false);
                                const size_t j_unch = e.JccRel8Placeholder(CC_E);
                                e.Store32(fast_regs_reg, eff_m * 4, emit_val_reg);
                                e.OrMemImm32(ctx_reg, kOffStateDirtyMask, fast_dirty_[eff_m]);
                                e.PatchRel8(j_unch, e.Size());
                            } else {
                                e.Store32(fast_regs_reg, eff_m * 4, emit_val_reg);
                                if (enable_cb_fast_fns_ && eff_m >= 0x8E0 && eff_m <= 0x8E3) {
                                    if (out_pred) e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
                                    else pending_cb_rem_wipe = true;
                                }
                                if (fast_dirty_ != nullptr && fast_dirty_[eff_m] != 0u) {
                                    if (out_pred) {
                                        e.OrMemImm32(ctx_reg, kOffStateDirtyMask, fast_dirty_[eff_m]);
                                    } else {
                                        pending_dirty_mask |= fast_dirty_[eff_m];
                                    }
                                }
                                if (shadow_saved_ != nullptr && !shadow_mode) {
                                    e.Load64(RAX, ctx_reg, kOffShadowSaved);
                                    e.StoreImm8(RAX, eff_m, 0);
                                }
                            }
                            const size_t j_done = e.JmpRel32Placeholder();
                            e.PatchRel32(j_slow_fa, e.Size());
                            if (pending_dirty_mask != 0u) {
                                e.OrMemImm32(ctx_reg, kOffStateDirtyMask, pending_dirty_mask);
                            }
                            if (pending_cb_rem_wipe) {
                                e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
                            }
                            e.MovImm32(RDI, static_cast<uint32_t>(eff_m));
                            e.Load64(RDX, ctx_reg, kOffUser);
                            e.Load64(RAX, ctx_reg, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_done, e.Size());
                        } else if ((shadow_saved_ == nullptr || compare_before_dirty_) &&
                                   fast_dirty_ != nullptr && fast_dirty_[eff_m] != 0u) {
                            // Compare-before-dirty: avoid setting state_dirty_mask when regs_[eff_m] is unchanged!
                            if (shadow_saved_ != nullptr && eff_m >= 0x80) {
                                e.Load64(RDX, ctx_reg, kOffShadowSaved);
                                e.StoreImm8(RDX, eff_m, 0);
                            }
                            e.Load32(RAX, fast_regs_reg, eff_m * 4);
                            if (skip_val_load) {
                                if (const_val == 0u) e.Test(RAX, RAX, false);
                                else e.CmpImm32(RAX, static_cast<int32_t>(const_val), false);
                                const size_t j_eq = e.JccRel8Placeholder(CC_E);
                                e.StoreImm32(fast_regs_reg, eff_m * 4, const_val);
                                e.OrMemImm32(ctx_reg, kOffStateDirtyMask, fast_dirty_[eff_m]);
                                e.PatchRel8(j_eq, e.Size());
                            } else {
                                e.Cmp(RAX, emit_val_reg, false);
                                const size_t j_eq = e.JccRel8Placeholder(CC_E);
                                e.Store32(fast_regs_reg, eff_m * 4, emit_val_reg);
                                e.OrMemImm32(ctx_reg, kOffStateDirtyMask, fast_dirty_[eff_m]);
                                e.PatchRel8(j_eq, e.Size());
                            }
                        } else {
                            // Direct register store (zero dirty bits)!
                            if (skip_val_load) {
                                e.StoreImm32(fast_regs_reg, eff_m * 4, const_val);
                            } else {
                                e.Store32(fast_regs_reg, eff_m * 4, emit_val_reg);
                            }
                            if (enable_cb_fast_fns_ && eff_m >= 0x8E0 && eff_m <= 0x8E3) {
                                if (out_pred) e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
                                else pending_cb_rem_wipe = true;
                            }
                            if (fast_dirty_ != nullptr && fast_dirty_[eff_m] != 0u) {
                                if (out_pred) {
                                    e.OrMemImm32(ctx_reg, kOffStateDirtyMask, fast_dirty_[eff_m]);
                                } else {
                                    pending_dirty_mask |= fast_dirty_[eff_m];
                                }
                            }
                            if (shadow_saved_ != nullptr && eff_m >= 0x80) {
                                e.Load64(RAX, ctx_reg, kOffShadowSaved);
                                e.StoreImm8(RAX, eff_m, 0);
                            }
                        }
                    } else if (enable_cb_fast_fns_ &&
                               (eff_m == 0x5F8 || eff_m == 0x35E || eff_m == 0x09A || eff_m == 0x09C)) {
                        had_const_reg_write = true;
                        size_t j_cnt_slow1 = 0, j_cnt_slow2 = 0, j_cnt_done = 0;
                        if (shadow_mode) {
                            e.Load32(RAX, ctx_reg, kOffShadowModePlus1);
                            e.CmpImm32(RAX, 2, false);
                            j_cnt_slow1 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RAX, ctx_reg, kOffFastAction);
                            e.CmpMem8Imm(RAX, eff_m, 1);
                            j_cnt_slow2 = e.JccRel32Placeholder(CC_NE);
                        }
                        if (eff_m == 0x5F8) {
                            // kM3dIndexCount: regs_[0x5F8] = v; regs_[0x35E] = 0; (0 function calls!)
                            e.Store32(fast_regs_reg, 0x5F8 * 4, emit_val_reg);
                            e.Xor(RAX, RAX, false);
                            e.Store32(fast_regs_reg, 0x35E * 4, RAX);
                        } else if (eff_m == 0x35E) {
                            // kM3dVertexCount: regs_[0x35E] = v; regs_[0x5F8] = 0; (0 function calls!)
                            e.Store32(fast_regs_reg, 0x35E * 4, emit_val_reg);
                            e.Xor(RAX, RAX, false);
                            e.Store32(fast_regs_reg, 0x5F8 * 4, RAX);
                        } else if (eff_m == 0x09A) {
                            // kAmpereDrawFirstIndex: regs_[0x09A] = v; regs_[kM3dIndexFirst(0x5F7)] = v;
                            e.Store32(fast_regs_reg, 0x09A * 4, emit_val_reg);
                            e.Store32(fast_regs_reg, 0x5F7 * 4, emit_val_reg);
                        } else {
                            // kAmpereDrawFirstVertex: regs_[0x09C] = v; regs_[kM3dVertexFirst(0x35D)] = v;
                            e.Store32(fast_regs_reg, 0x09C * 4, emit_val_reg);
                            e.Store32(fast_regs_reg, 0x35D * 4, emit_val_reg);
                        }
                        if (shadow_mode) {
                            j_cnt_done = e.JmpRel32Placeholder();
                            const size_t slow_cnt = e.Size();
                            e.PatchRel32(j_cnt_slow1, slow_cnt);
                            e.PatchRel32(j_cnt_slow2, slow_cnt);
                            if (pending_dirty_mask != 0u) {
                                e.OrMemImm32(ctx_reg, kOffStateDirtyMask, pending_dirty_mask);
                            }
                            if (pending_cb_rem_wipe) {
                                e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
                            }
                            if (emit_val_reg != RSI) e.Mov(RSI, emit_val_reg, false);
                            e.MovImm32(RDI, static_cast<uint32_t>(eff_m));
                            e.Load64(RDX, ctx_reg, kOffUser);
                            e.Load64(RAX, ctx_reg, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_cnt_done, e.Size());
                        }
                    } else if (enable_cb_fast_fns_ && eff_m == 0x65C) {
                        // kAmpereDrawTopology: branchless inline AmpereToMaxwellTopology(emit_val_reg) -> regs_[0x586] (0 calls!)
                        // In shadow_mode, guard on shadow_ram_mode_plus1 <= 2 && fast_action[0x65C] == 1 (not shadow-saved).
                        had_const_reg_write = true;
                        size_t j_65c_slow1 = 0, j_65c_slow2 = 0, j_65c_done = 0;
                        if (shadow_mode) {
                            e.Load32(RAX, ctx_reg, kOffShadowModePlus1);
                            e.CmpImm32(RAX, 2, false);
                            j_65c_slow1 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RAX, ctx_reg, kOffFastAction);
                            e.CmpMem8Imm(RAX, 0x65C, 1);
                            j_65c_slow2 = e.JccRel32Placeholder(CC_NE);
                        }
                        e.Store32(fast_regs_reg, 0x65C * 4, emit_val_reg);
                        if (emit_val_reg != RCX) e.Mov(RCX, emit_val_reg, false);
                        e.AndImm32(RCX, 0xFFFF, false);
                        e.Mov(RAX, RCX, false);
                        e.AndImm32(RAX, 0xF, false);
                        e.MovImm32(RDX, 6u);
                        e.CmpImm32(RCX, 0x15, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.CmpImm32(RCX, 0x1015, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.MovImm32(RDX, 1u);
                        e.CmpImm32(RCX, 2, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.Xor(RDX, RDX, false);
                        e.CmpImm32(RCX, 1, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.Store32(fast_regs_reg, 0x586 * 4, RAX);
                        if (shadow_mode) {
                            j_65c_done = e.JmpRel32Placeholder();
                            const size_t slow65c = e.Size();
                            e.PatchRel32(j_65c_slow1, slow65c);
                            e.PatchRel32(j_65c_slow2, slow65c);
                            if (pending_dirty_mask != 0u) {
                                e.OrMemImm32(ctx_reg, kOffStateDirtyMask, pending_dirty_mask);
                            }
                            if (pending_cb_rem_wipe) {
                                e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
                            }
                            e.MovImm32(RDI, 0x65Cu);
                            e.Load64(RDX, ctx_reg, kOffUser);
                            e.Load64(RAX, ctx_reg, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_65c_done, e.Size());
                        }
                    } else if (enable_cb_fast_fns_ && (eff_m == 0x09B || eff_m == 0x09D)) {
                        // Direct specialized Ampere draw packet emitter (skips 20-branch emit_fn dispatch!)
                        flush_pending_dirty();
                        e.Store32(RBX, eff_m * 4, RSI);
                        e.MovImm32(RDI, (eff_m == 0x09B) ? 1u : 0u);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitAmpereDrawFn);
                        e.CallReg(RAX);
                    } else if (enable_cb_fast_fns_ && inline_m3d_draw_begin_ && eff_m == 0x586) {
                        // Inline kM3dDrawBegin: updates regs_[0x586], cb_fast_rem=0, cur_instance_idx & cur_draw_subsequent (0 calls!).
                        had_const_reg_write = true;
                        size_t j_586_slow1 = 0, j_586_slow2 = 0, j_586_done = 0;
                        if (shadow_mode) {
                            e.Load32(RAX, ctx_reg, kOffShadowModePlus1);
                            e.CmpImm32(RAX, 2, false);
                            j_586_slow1 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RAX, ctx_reg, kOffFastAction);
                            e.CmpMem8Imm(RAX, 0x586, 1);
                            j_586_slow2 = e.JccRel32Placeholder(CC_NE);
                        }
                        const bool had_pending_cb_rem_wipe = pending_cb_rem_wipe;
                        e.Store32(fast_regs_reg, 0x586 * 4, emit_val_reg);
                        if (pending_cb_rem_wipe) {
                            e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
                            pending_cb_rem_wipe = false;
                        }
                        e.Mov(RAX, emit_val_reg, false);
                        e.ShrImm(RAX, 26, false);
                        e.AndImm32(RAX, 3, false);
                        e.CmpImm32(RAX, 1, false);
                        const size_t j_inst_1 = e.JccRel8Placeholder(CC_E);
                        const size_t j_inst_gt1 = e.JccRel8Placeholder(CC_A);
                        e.StoreImm32(ctx_reg, kOffCurInstanceIdx, 0u);
                        e.StoreImm32(ctx_reg, kOffCurDrawSubsequent, 0u);
                        const size_t j_inst_done1 = e.JmpRel8Placeholder();
                        e.PatchRel8(j_inst_1, e.Size());
                        e.AddMemImm32(ctx_reg, kOffCurInstanceIdx, 1, false);
                        e.StoreImm32(ctx_reg, kOffCurDrawSubsequent, 1u);
                        const size_t j_inst_done2 = e.JmpRel8Placeholder();
                        e.PatchRel8(j_inst_gt1, e.Size());
                        e.StoreImm32(ctx_reg, kOffCurDrawSubsequent, 0u);
                        e.PatchRel8(j_inst_done1, e.Size());
                        e.PatchRel8(j_inst_done2, e.Size());
                        if (shadow_mode) {
                            j_586_done = e.JmpRel32Placeholder();
                            const size_t slow586 = e.Size();
                            e.PatchRel32(j_586_slow1, slow586);
                            e.PatchRel32(j_586_slow2, slow586);
                            if (pending_dirty_mask != 0u) {
                                e.OrMemImm32(ctx_reg, kOffStateDirtyMask, pending_dirty_mask);
                            }
                            if (had_pending_cb_rem_wipe) {
                                e.StoreImm32(ctx_reg, kOffCbFastRem, 0u);
                            }
                            if (emit_val_reg != RSI) e.Mov(RSI, emit_val_reg, false);
                            e.MovImm32(RDI, 0x586u);
                            e.Load64(RDX, ctx_reg, kOffUser);
                            e.Load64(RAX, ctx_reg, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_586_done, e.Size());
                        }
                    } else if (enable_cb_fast_fns_ && inline_m3d_draw_begin_ && eff_m == 0x585) {
                        // Fast inline subsequent-instance fold for kM3dDrawEnd (~82% of DrawEnd calls in Workload C!).
                        // In shadow_mode, guard on shadow_ram_mode_plus1 <= 2 && fast_action[0x585] == 1.
                        had_const_reg_write = true;
                        flush_pending_dirty();
                        size_t j_585_sh1 = 0, j_585_sh2 = 0;
                        if (shadow_mode) {
                            e.Load32(RAX, RBP, kOffShadowModePlus1);
                            e.CmpImm32(RAX, 2, false);
                            j_585_sh1 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RAX, RBP, kOffFastAction);
                            e.CmpMem8Imm(RAX, 0x585, 1);
                            j_585_sh2 = e.JccRel32Placeholder(CC_NE);
                        }
                        e.Load32(RAX, RBP, kOffCurDrawSubsequent);
                        e.Test(RAX, RAX, false);
                        const size_t j_fold_slow1 = e.JccRel32Placeholder(CC_E);
                        e.Load32(RAX, RBP, kOffStateDirtyMask);
                        e.Test(RAX, RAX, false);
                        const size_t j_fold_slow0 = e.JccRel32Placeholder(CC_NE);
                        e.Load64(RDX, RBP, kOffSubseqFoldPtr);
                        e.Test(RDX, RDX, true);
                        const size_t j_fold_slow2 = e.JccRel32Placeholder(CC_E);
                        e.Load32(RAX, RBX, 0x5F8 * 4);
                        e.Test(RAX, RAX, false);
                        const size_t j_fold_nonidx = e.JccRel8Placeholder(CC_E);
                        e.Load32(RCX, RBP, kOffSubseqFoldIndexed);
                        e.Test(RCX, RCX, false);
                        const size_t j_fold_slow3 = e.JccRel32Placeholder(CC_E);
                        e.Load32(RCX, RBP, kOffSubseqFoldVcnt);
                        e.Cmp(RAX, RCX, false);
                        const size_t j_fold_slow4 = e.JccRel32Placeholder(CC_NE);
                        const size_t j_do_fold = e.JmpRel8Placeholder();
                        e.PatchRel8(j_fold_nonidx, e.Size());
                        e.Load32(RCX, RBP, kOffSubseqFoldIndexed);
                        e.Test(RCX, RCX, false);
                        const size_t j_fold_slow5 = e.JccRel32Placeholder(CC_NE);
                        e.Load32(RAX, RBX, 0x35E * 4);
                        e.MovImm32(RCX, 3u);
                        e.Test(RAX, RAX, false);
                        e.Cmovcc(CC_E, RAX, RCX, false);
                        e.Load32(RCX, RBP, kOffSubseqFoldVcnt);
                        e.Cmp(RAX, RCX, false);
                        const size_t j_fold_slow6 = e.JccRel32Placeholder(CC_NE);
                        e.PatchRel8(j_do_fold, e.Size());
                        e.AddMemImm32(RDX, 0, 1, false);
                        e.Xor(RAX, RAX, false);
                        e.Store32(RBP, kOffCurDrawSubsequent, RAX);
                        e.Store32(RBX, 0x35E * 4, RAX);
                        e.Store32(RBX, 0x5F8 * 4, RAX);
                        e.Store32(RBX, 0x585 * 4, RSI);
                        const size_t j_fold_done = e.JmpRel32Placeholder();
                        const size_t fold_slow = e.Size();
                        e.PatchRel32(j_fold_slow0, fold_slow);
                        e.PatchRel32(j_fold_slow1, fold_slow);
                        e.PatchRel32(j_fold_slow2, fold_slow);
                        e.PatchRel32(j_fold_slow3, fold_slow);
                        e.PatchRel32(j_fold_slow4, fold_slow);
                        e.PatchRel32(j_fold_slow5, fold_slow);
                        e.PatchRel32(j_fold_slow6, fold_slow);
                        e.Store32(RBX, 0x585 * 4, RSI);
                        e.MovImm32(RDI, 1u);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitM3dDrawFn);
                        e.CallReg(RAX);
                        if (shadow_mode) {
                            const size_t j_585_after_draw = e.JmpRel32Placeholder();
                            const size_t sh_slow = e.Size();
                            e.PatchRel32(j_585_sh1, sh_slow);
                            e.PatchRel32(j_585_sh2, sh_slow);
                            e.MovImm32(RDI, 0x585u);
                            e.Load64(RDX, RBP, kOffUser);
                            e.Load64(RAX, RBP, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_585_after_draw, e.Size());
                        }
                        e.PatchRel32(j_fold_done, e.Size());
                    } else if (enable_cb_fast_fns_ && (eff_m == 0x585 || eff_m == 0x586)) {
                        // Direct specialized Maxwell3D DrawBegin / DrawEnd emitter!
                        flush_pending_dirty();
                        e.Store32(RBX, eff_m * 4, RSI);
                        e.MovImm32(RDI, (eff_m == 0x585) ? 1u : 0u);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitM3dDrawFn);
                        e.CallReg(RAX);
                    } else if (enable_cb_fast_fns_ && (eff_m == 0x141 || eff_m == 0x142)) {
                        // Direct specialized Ampere RootTableSelect / RootTableLoad emitter!
                        flush_pending_dirty();
                        e.MovImm32(RDI, (eff_m == 0x142) ? 1u : 0u);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitRootFn);
                        e.CallReg(RAX);
                    } else if (enable_cb_fast_fns_ && eff_m == 0x049) {
                        // Direct specialized kM3dMmeShadowRamControl emitter (~26,000 calls/frame in 0xe02/0xe96!):
                        // Skip the indirect C++ call and dirty-mask flush when mode is unchanged.
                        e.Store32(RBX, 0x049 * 4, RSI);
                        e.Mov(RAX, RSI, false);
                        e.AndImm32(RAX, 3, false);
                        e.AddImm32(RAX, 1, false);
                        e.Load32(RCX, RBP, kOffShadowModePlus1);
                        e.Cmp(RAX, RCX, false);
                        const size_t j_noop = e.JccRel32Placeholder(CC_E);
                        if (pending_dirty_mask != 0u) {
                            e.OrMemImm32(RBP, kOffStateDirtyMask, pending_dirty_mask);
                        }
                        if (pending_cb_rem_wipe) {
                            e.StoreImm32(RBP, kOffCbFastRem, 0u);
                        }
                        e.Mov(RDI, RSI, false);
                        e.Load64(RSI, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitShadowCtrlFn);
                        e.CallReg(RAX);
                        e.PatchRel32(j_noop, e.Size());
                    } else if (enable_cb_fast_fns_ && eff_m >= 0x8E4 && eff_m <= 0x8F3) {
                        // Fast inline cbuf word store when cb_fast_rem >= 4 (0 function calls!).
                        // If 0x8E3 was just written in this block (pending_cb_rem_wipe == true),
                        // cb_fast_rem is guaranteed 0, so skip the dead Load/Cmp/fast-path.
                        if (pending_cb_rem_wipe) {
                            pending_cb_rem_wipe = false;
                            e.StoreImm32(RBP, kOffCbFastRem, 0u);
                            flush_pending_dirty();
                            e.Mov(RDI, RSI, false);
                            e.Load64(RSI, RBP, kOffUser);
                            e.Load64(RAX, RBP, kOffEmitCbDataFn);
                            e.CallReg(RAX);
                        } else {
                            e.Load32(RAX, RBP, kOffCbFastRem);
                            e.CmpImm32(RAX, 4, false);
                            const size_t j_slow_cb = e.JccRel32Placeholder(CC_B);
                            e.SubImm32(RAX, 4, false);
                            e.Store32(RBP, kOffCbFastRem, RAX);
                            e.Load64(RCX, RBP, kOffCbFastPtr);
                            e.Store32(RCX, 0, RSI);
                            e.AddImm32(RCX, 4, true);
                            e.Store64(RBP, kOffCbFastPtr, RCX);
                            e.AddMemImm32(RBX, 0x8E3 * 4, 4, false);
                            const size_t j_done_cb = e.JmpRel32Placeholder();
                            e.PatchRel32(j_slow_cb, e.Size());
                            if (pending_dirty_mask != 0u) {
                                e.OrMemImm32(RBP, kOffStateDirtyMask, pending_dirty_mask);
                            }
                            e.Mov(RDI, RSI, false);
                            e.Load64(RSI, RBP, kOffUser);
                            e.Load64(RAX, RBP, kOffEmitCbDataFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_done_cb, e.Size());
                        }
                    } else if (enable_cb_fast_fns_ &&
                               (eff_m == 0x904 || eff_m == 0x90C || eff_m == 0x914 || eff_m == 0x91C || eff_m == 0x924)) {
                        // Direct specialized cbuf bind with compile-time stage index!
                        had_const_reg_write = true;
                        flush_pending_dirty();
                        size_t j_cb_slow1 = 0, j_cb_slow2 = 0, j_cb_done = 0;
                        if (shadow_mode) {
                            e.Load32(RAX, RBP, kOffShadowModePlus1);
                            e.CmpImm32(RAX, 2, false);
                            j_cb_slow1 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RAX, RBP, kOffFastAction);
                            e.CmpMem8Imm(RAX, eff_m, 1);
                            j_cb_slow2 = e.JccRel32Placeholder(CC_NE);
                        }
                        e.Store32(RBX, eff_m * 4, RSI);
                        const uint32_t st_idx = (eff_m == 0x904) ? 0u
                                              : ((eff_m == 0x924) ? 1u
                                              : ((eff_m == 0x91C) ? 2u
                                              : ((eff_m == 0x914) ? 3u : 4u)));
                        e.MovImm32(RDI, st_idx);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbBindFn);
                        e.CallReg(RAX);
                        if (shadow_mode) {
                            j_cb_done = e.JmpRel32Placeholder();
                            const size_t slow_cb = e.Size();
                            e.PatchRel32(j_cb_slow1, slow_cb);
                            e.PatchRel32(j_cb_slow2, slow_cb);
                            e.MovImm32(RDI, static_cast<uint32_t>(eff_m));
                            e.Load64(RDX, RBP, kOffUser);
                            e.Load64(RAX, RBP, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_cb_done, e.Size());
                        }
                    } else {
                        flush_pending_dirty();
                        e.MovImm32(RDI, static_cast<uint32_t>(eff_m));
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitFn);
                        e.CallReg(RAX);
                    }
                    const uint32_t next_m = static_cast<uint32_t>((eff_m + eff_inc) & 0xFFF);
                    if (known_method >= 0) {
                        known_method = static_cast<int32_t>(next_m);
                    } else {
                        e.MovImm32(R12, next_m);
                        e.MovImm32(R13, static_cast<uint32_t>(eff_inc));
                    }
                } else {
                    flush_pending_dirty();
                    if (slot_const_m >= 0) {
                        e.MovImm32(R12, static_cast<uint32_t>(slot_const_m));
                        e.MovImm32(R13, static_cast<uint32_t>(slot_const_inc));
                    }
                    materialize_known();
                    bool dyn_pure_zero_dirty = false;
                    uint16_t dyn_pure_uniform_dirty = 0u;
                    bool dyn_cb_bind_only = false;
                    if (!shadow_mode && fast_action_ != nullptr) {
                        if (known_dyn_range.valid) {
                            bool all_pure = !may_emit_049;
                            for (uint32_t k = 0u; all_pure && k < known_dyn_range.count; ++k) {
                                const uint32_t m = known_dyn_range.lo + k * known_dyn_range.stride;
                                if (m >= fast_reg_count_ || (fast_action_[m] & 1u) != 0u ||
                                    (m >= 0x8E0u && m <= 0x8E3u)) {
                                    all_pure = false;
                                    break;
                                }
                                const uint16_t fd = (fast_dirty_ != nullptr) ? fast_dirty_[m] : 0u;
                                if (k == 0u) dyn_pure_uniform_dirty = fd;
                                else if (fd != dyn_pure_uniform_dirty) {
                                    all_pure = false;
                                    break;
                                }
                            }
                            dyn_pure_zero_dirty = all_pure;
                            if (!all_pure && enable_cb_fast_fns_ &&
                                known_dyn_range.lo == 0x904u && known_dyn_range.stride == 8u &&
                                static_cast<uint32_t>(known_dyn_range.lo) +
                                    static_cast<uint32_t>(known_dyn_range.count - 1u) * known_dyn_range.stride <= 0x93Cu) {
                                dyn_cb_bind_only = true;
                            }
                            if (dyn_pure_zero_dirty || dyn_cb_bind_only) {
                                for (uint32_t k = 0u; k < known_dyn_range.count; ++k) {
                                    const uint32_t m = known_dyn_range.lo + k * known_dyn_range.stride;
                                    written_blk_mask |= (1ull << (m >> 6));
                                }
                            }
                        } else if (linear || known_method_has_km) {
                            const uint32_t km = linear ? nodes[4 + o].x.known_mask : known_method_km;
                            const uint32_t kb = linear ? nodes[4 + o].x.known_bits : known_method_kb;
                            if (!may_emit_049 &&
                                mme::LinearPlan::IsKnownPureRange(km, kb, fast_reg_count_, fast_action_, fast_dirty_, &dyn_pure_uniform_dirty)) {
                                dyn_pure_zero_dirty = true;
                            } else if (enable_cb_fast_fns_ && mme::LinearPlan::IsKnownCbBindRange(km, kb)) {
                                dyn_cb_bind_only = true;
                            }
                            if (dyn_pure_zero_dirty || dyn_cb_bind_only) {
                                const uint32_t unk = (~km) & 0xFFFu;
                                const int pop = __builtin_popcount(unk);
                                uint32_t bp[4]{};
                                uint32_t u = unk;
                                for (int bi = 0; bi < pop; ++bi) {
                                    bp[bi] = static_cast<uint32_t>(__builtin_ctz(u));
                                    u &= u - 1u;
                                }
                                const uint32_t base_m = kb & 0xFFFu;
                                const uint32_t combos = 1u << pop;
                                for (uint32_t c = 0u; c < combos; ++c) {
                                    uint32_t m = base_m;
                                    for (int bi = 0; bi < pop; ++bi) {
                                        if ((c >> bi) & 1u) m |= (1u << bp[bi]);
                                    }
                                    written_blk_mask |= (1ull << (m >> 6));
                                }
                            }
                        }
                    }
                    known_dyn_range.valid = false;
                    known_method_has_km = false;
                    if (dyn_pure_zero_dirty || dyn_cb_bind_only) {
                        had_const_reg_write = true;
                    }
                    if (dyn_pure_zero_dirty) {
                        // Proven pure zero-action, uniform-dirty range (e.g. 0x800..0x85F in 0xe3a/0xe08):
                        // skip store and dirty-bit OR when register value is unchanged!
                        e.Mov(RCX, R12, false);
                        e.ShlImm(RCX, 2, true);
                        e.LoadIndexed32(RAX, RBX, RCX, 0);
                        e.Cmp(RAX, RSI, false);
                        const size_t j_dp_same = e.JccRel8Placeholder(CC_E);
                        e.StoreIndexed32(RBX, RCX, 0, RSI);
                        if (dyn_pure_uniform_dirty != 0u) {
                            e.OrMemImm32(RBP, kOffStateDirtyMask, dyn_pure_uniform_dirty);
                        }
                        e.PatchRel8(j_dp_same, e.Size());
                    } else if (dyn_cb_bind_only) {
                        // Proven kM3dCbBind* MERGE range (0x904 + (0..7)*8 in 0xe02): skip fast_action & 0x8E4 checks!
                        e.Mov(RAX, R12, false);
                        e.SubImm32(RAX, 0x904, false);
                        e.CmpImm32(RAX, 0x20, false);
                        const size_t j_cb_fb1 = e.JccRel32Placeholder(CC_A);
                        e.Load32(RCX, RBP, kOffShadowModePlus1);
                        e.CmpImm32(RCX, 2, false);
                        const size_t j_cb_fb2 = e.JccRel32Placeholder(CC_A);
                        e.Mov(RCX, R12, false);
                        e.ShlImm(RCX, 2, true);
                        e.StoreIndexed32(RBX, RCX, 0, RSI);
                        e.ShrImm(RAX, 3, false);
                        e.MovImm32(RDI, 5);
                        e.Sub(RDI, RAX, false);
                        e.Test(RAX, RAX, false);
                        e.Cmovcc(CC_E, RDI, RAX, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbBindFn);
                        e.CallReg(RAX);
                        const size_t j_cb_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_cb_fb1, e.Size());
                        e.PatchRel32(j_cb_fb2, e.Size());
                        e.Mov(RDI, R12, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitFn);
                        e.CallReg(RAX);
                        e.PatchRel32(j_cb_done, e.Size());
                    } else {
                    // Fast inlined register store when R12 < fast_reg_count && fast_action[R12] == 0
                    size_t j_slow2 = 0;
                    const bool check_bound = !trust_fast_tables_ || fast_reg_count_ < 0x1000u;
                    if (check_bound) {
                        e.Load32(RAX, RBP, kOffFastRegCount);
                        e.Cmp(R12, RAX, false);
                        j_slow2 = e.JccRel32Placeholder(CC_AE);
                    }
                    e.Load64(RCX, RBP, kOffFastAction);
                    e.CmpMem8IndexedImm(RCX, R12, 0, 0);
                    const size_t j_slow3 = e.JccRel32Placeholder(CC_NE);
                    e.Mov(RCX, R12, false);
                    e.ShlImm(RCX, 2, true);
                    // Skip store, cb_fast_rem flush, and false state_dirty_mask OR when value is unchanged!
                    e.LoadIndexed32(RAX, RBX, RCX, 0);
                    e.Cmp(RAX, RSI, false);
                    const size_t j_noop_dyn = e.JccRel32Placeholder(CC_E);
                    e.StoreIndexed32(RBX, RCX, 0, RSI);
                    if (enable_cb_fast_fns_) {
                        e.Mov(RAX, R12, false);
                        e.SubImm32(RAX, 0x8E0, false);
                        e.CmpImm32(RAX, 3, false);
                        const size_t j_no_cb_wipe = e.JccRel8Placeholder(CC_A);
                        e.Xor(RAX, RAX, false);
                        e.Store32(RBP, kOffCbFastRem, RAX);
                        e.PatchRel8(j_no_cb_wipe, e.Size());
                    }
                    if (fast_dirty_ != nullptr) {
                        e.Load64(RCX, RBP, kOffFastDirty);
                        if (!trust_fast_tables_) {
                            e.Test(RCX, RCX, true);
                            const size_t j_nodirty = e.JccRel32Placeholder(CC_E);
                            e.Mov(RDX, R12, true);
                            e.ShlImm(RDX, 1, true);
                            e.LoadIndexed16Zx(RAX, RCX, RDX, 0);
                            e.Test(RAX, RAX, false);
                            const size_t j_zero_d = e.JccRel8Placeholder(CC_E);
                            e.OrMemReg32(RBP, kOffStateDirtyMask, RAX);
                            e.PatchRel8(j_zero_d, e.Size());
                            e.PatchRel32(j_nodirty, e.Size());
                        } else {
                            e.Mov(RDX, R12, true);
                            e.ShlImm(RDX, 1, true);
                            e.LoadIndexed16Zx(RAX, RCX, RDX, 0);
                            e.Test(RAX, RAX, false);
                            const size_t j_zero_d = e.JccRel8Placeholder(CC_E);
                            e.OrMemReg32(RBP, kOffStateDirtyMask, RAX);
                            e.PatchRel8(j_zero_d, e.Size());
                        }
                    }
                    const size_t j_done = e.JmpRel32Placeholder();

                    const size_t slow_off = e.Size();
                    if (check_bound) e.PatchRel32(j_slow2, slow_off);
                    e.PatchRel32(j_slow3, slow_off);
                    size_t j_dyn_cb_done = 0;
                    size_t j_dyn_bind_done = 0;
                    if (enable_cb_fast_fns_) {
                        // Fast dynamic dispatch for 0x8E4..0x8F3 (inline cbuf) and kM3dCbBind* (0x904..0x924)
                        // before falling back to the 20-branch emit_fn (hits ~13.6k/frame in 0xe02!).
                        e.Mov(RAX, R12, false);
                        e.SubImm32(RAX, 0x8E4, false);
                        e.CmpImm32(RAX, 0xF, false);
                        const size_t j_not_cbd = e.JccRel32Placeholder(CC_A);
                        e.Load32(RAX, RBP, kOffCbFastRem);
                        e.CmpImm32(RAX, 4, false);
                        const size_t j_dyn_cbd_slow = e.JccRel32Placeholder(CC_B);
                        e.SubImm32(RAX, 4, false);
                        e.Store32(RBP, kOffCbFastRem, RAX);
                        e.Load64(RCX, RBP, kOffCbFastPtr);
                        e.Store32(RCX, 0, RSI);
                        e.AddImm32(RCX, 4, true);
                        e.Store64(RBP, kOffCbFastPtr, RCX);
                        e.AddMemImm32(RBX, 0x8E3 * 4, 4, false);
                        j_dyn_cb_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_dyn_cbd_slow, e.Size());
                        e.Mov(RDI, RSI, false);
                        e.Load64(RSI, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbDataFn);
                        e.CallReg(RAX);
                        j_dyn_bind_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_not_cbd, e.Size());
                        // Check kM3dCbBind*: 0x904(0), 0x90C(4), 0x914(3), 0x91C(2), 0x924(1)
                        e.Mov(RAX, R12, false);
                        e.SubImm32(RAX, 0x904, false);
                        e.CmpImm32(RAX, 0x20, false);
                        const size_t j_not_bind1 = e.JccRel32Placeholder(CC_A);
                        e.TestImm32(RAX, 7, false);
                        const size_t j_not_bind2 = e.JccRel32Placeholder(CC_NE);
                        // Guard against shadow_ram_special_ (only bypass when mode < 2!)
                        e.Load32(RCX, RBP, kOffShadowModePlus1);
                        e.CmpImm32(RCX, 2, false);
                        const size_t j_not_bind3 = e.JccRel32Placeholder(CC_A);
                        // Store regs_[R12] = RSI; map idx=(RAX>>3) via (0->0, 1->4, 2->3, 3->2, 4->1):
                        // idx==0 ? 0 : (5 - idx)!
                        e.Mov(RCX, R12, false);
                        e.ShlImm(RCX, 2, true);
                        e.StoreIndexed32(RBX, RCX, 0, RSI);
                        e.ShrImm(RAX, 3, false);
                        e.MovImm32(RDX, 5u);
                        e.Sub(RDX, RAX, false);
                        e.Test(RAX, RAX, false);
                        e.Cmovcc(CC_NE, RAX, RDX, false);
                        e.Mov(RDI, RAX, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbBindFn);
                        e.CallReg(RAX);
                        const size_t j_dyn_bind_ok = e.JmpRel32Placeholder();
                        const size_t fallback_emit = e.Size();
                        e.PatchRel32(j_not_bind1, fallback_emit);
                        e.PatchRel32(j_not_bind2, fallback_emit);
                        e.PatchRel32(j_not_bind3, fallback_emit);
                        e.Mov(RDI, R12, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitFn);
                        e.CallReg(RAX);
                        e.PatchRel32(j_dyn_bind_ok, e.Size());
                        e.PatchRel32(j_dyn_cb_done, e.Size());
                        e.PatchRel32(j_dyn_bind_done, e.Size());
                    } else {
                        e.Mov(RDI, R12, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitFn);
                        e.CallReg(RAX);
                    }

                    e.PatchRel32(j_noop_dyn, e.Size());
                    e.PatchRel32(j_done, e.Size());
                    } // end !dyn_pure_zero_dirty && !dyn_cb_bind_only

                    e.Add(R12, R13, false);
                    e.AndImm32(R12, 0xFFF, false);
                }
            }

            if (out_pred) {
                e.PatchRel32(j_skip_out, e.Size());
            }
        }

        if (has_cf && !direct_branch) {
            // 5. Control-flow termination & transitions (skip unreachable / terminal end_next checks!)
            const bool can_have_end = may_end[step] && !(last_is_terminal && step == count - 1u);
            const bool has_stop_branch = may_stop[step] && !(last_is_terminal && step == count - 1u);
            if (can_have_end && has_stop_branch) {
                flush_pending_dirty();
                cf_mask |= kCfEnd | kCfStopped;
                e.Load32(RAX, RBP, kOffEndNext);
                e.Load32(RDX, RBP, kOffStopped);
                e.Or(RAX, RDX, false);
                e.Test(RAX, RAX, false);
                add_fixup(e.JccRel32Placeholder(CC_NE), 999u);
            } else if (can_have_end) {
                flush_pending_dirty();
                cf_mask |= kCfEnd;
                e.Load32(RAX, RBP, kOffEndNext);
                e.Test(RAX, RAX, false);
                add_fixup(e.JccRel32Placeholder(CC_NE), 999u);
            } else if (has_stop_branch) {
                flush_pending_dirty();
                cf_mask |= kCfStopped;
                e.Load32(RAX, RBP, kOffStopped);
                e.Test(RAX, RAX, false);
                add_fixup(e.JccRel32Placeholder(CC_NE), 999u);
            }
            if (insn.end && need_end_flag) {
                if (step_has_branch) {
                    e.Load32(RAX, RBP, kOffBranchCancelsEnd);
                    e.Test(RAX, RAX, false);
                    const size_t j_cancel = e.JccRel32Placeholder(CC_NE);
                    e.MovImm32(RAX, 1u);
                    e.Store32(RBP, kOffEndNext, RAX);
                    e.PatchRel32(j_cancel, e.Size());
                } else {
                    e.MovImm32(RAX, 1u);
                    e.Store32(RBP, kOffEndNext, RAX);
                }
            }
            // A continuing counted loop overrides next_pc, even for a taken branch.
            for (uint32_t li = 0; li < num_loops; ++li) {
                if (static_cast<int32_t>(step) == loops[li].end) {
                    flush_pending_dirty();
                    materialize_known();
                    if (simple_loop[li]) {
                        // Simple counted loop: step_budget was charged once at LOOP entry.
                        e.SubMemImm32(RBP, kOffLoopCount, 1, false);
                        add_fixup(e.JccRel32Placeholder(CC_NE), static_cast<uint32_t>(loops[li].start + 1));
                        e.Load32(RAX, RBP, kOffStepBudget);
                        e.Test(RAX, RAX, false);
                        add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                    } else {
                        cf_mask |= kCfBudget | kCfLoop;
                        e.Load32(RAX, RBP, kOffLoopCount);
                        e.Test(RAX, RAX, false);
                        const size_t j_loop_done = e.JccRel32Placeholder(CC_E);
                        e.SubImm32(RAX, 1, false);
                        e.Store32(RBP, kOffLoopCount, RAX);
                        e.SubMemImm32(RBP, kOffStepBudget, 1, false);
                        add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                        add_fixup(e.JmpRel32Placeholder(), static_cast<uint32_t>(loops[li].start + 1));
                        e.PatchRel32(j_loop_done, e.Size());
                    }
                    break;
                }
            }
            if (step_has_loop) {
                flush_pending_dirty();
                materialize_known();
                if (step_simple_loop_idx >= 0) {
                    cf_mask |= kCfBudget;
                    e.Load32(RAX, RBP, kOffLoopCount);
                    e.Test(RAX, RAX, false);
                    add_fixup(e.JccRel32Placeholder(CC_E), loop_skip_step < count ? loop_skip_step : 999u);
                    // Generic fast burst path for 1-instruction counted inline-cbuf (0x8E4..0x8F3, inc==0)
                    // and register-upload / constant-fill loops.
                    const auto& lp = loops[step_simple_loop_idx];
                    if (lp.end == lp.start + 1 && !uses_dma_fifo && fast_action_ != nullptr) {
                        const auto& bi = code[start_pc + lp.start + 1];
                        const auto& bf = flow.steps[lp.start + 1];
                        const bool body_unpred = (bi.mask_true == 15 && bi.mask_false == 15);
                        const bool body_no_m = (bi.out_method[0] == 0 && bi.out_method[1] == 0);
                        const bool body_no_wr = (bf.write == 0u);
                        const bool body_no_state = (bi.op[0] != 22 && bi.op[1] != 22 && bi.op[0] != 31 && bi.op[1] != 31);
                        const bool body_fifo_pair =
                            body_unpred && body_no_m && body_no_wr && body_no_state && !uses_carry &&
                            bi.load[0] && bi.load[1] && bi.out_emit[0] == 3u && bi.out_emit[1] == 4u;
                        const bool body_fifo_single =
                            !body_fifo_pair && body_unpred && body_no_m && body_no_wr && body_no_state && !uses_carry &&
                            ((bi.load[0] && !bi.load[1] && bi.out_emit[0] == 3u && bi.out_emit[1] == 0u) ||
                             (!bi.load[0] && bi.load[1] && bi.out_emit[0] == 0u && bi.out_emit[1] == 4u));
                        if (enable_cb_fast_fns_ && (body_fifo_pair || body_fifo_single)) {
                            // Bulk 0x8E4..0x8F3 inline constant-buffer upload burst (inc == 0 or inc == 1)!
                            // Guards: N <= step_budget, 0x8E4 <= R12 <= 0x8F3,
                            //         (R13 == 0 || (R13 == 1 && (R12 - 0x8E4) + N*w_per <= 16)),
                            //         R14 + N * w_per <= param_count, emit_cb_data_bulk_fn != nullptr.
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Cmp(RAX, RCX, false);
                            const size_t j_cb1 = e.JccRel32Placeholder(CC_A);
                            e.Mov(RDX, R12, false);
                            e.SubImm32(RDX, 0x8E4, false);
                            e.CmpImm32(RDX, 0xF, false);
                            const size_t j_cb3 = e.JccRel32Placeholder(CC_A);
                            e.Mov(RSI, RAX, true);
                            if (body_fifo_pair) e.Add(RSI, RSI, true); // RSI = N * w_per
                            e.Test(R13, R13, false);
                            const size_t j_inc0 = e.JccRel8Placeholder(CC_E);
                            e.CmpImm32(R13, 1, false);
                            const size_t j_cb2 = e.JccRel32Placeholder(CC_NE);
                            e.Add(RDX, RSI, false);
                            e.CmpImm32(RDX, 16, false);
                            const size_t j_cb2b = e.JccRel32Placeholder(CC_A);
                            e.PatchRel8(j_inc0, e.Size());
                            e.Mov(RCX, RSI, true);
                            e.Add(RCX, R14, true);
                            e.CmpMem64(RCX, RBP, kOffParamCount);
                            const size_t j_cb4 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RDX, RBP, kOffEmitCbDataBulkFn);
                            e.Test(RDX, RDX, true);
                            const size_t j_cb5 = e.JccRel32Placeholder(CC_E);
                            // Commit step_budget, loop_count = 0, advance R12 if inc == 1, call emit_cb_data_bulk_fn
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Sub(RCX, RAX, false);
                            e.AddImm32(RCX, 1, false);
                            e.Store32(RBP, kOffStepBudget, RCX);
                            e.StoreImm32(RBP, kOffLoopCount, 0u);
                            e.Test(R13, R13, false);
                            const size_t j_no_adv = e.JccRel8Placeholder(CC_E);
                            e.Add(R12, RSI, false);
                            e.AndImm32(R12, 0xFFF, false);
                            e.PatchRel8(j_no_adv, e.Size());
                            e.Load64(RDI, RBP, kOffParams);
                            e.LeaIndexedScale(RDI, RDI, R14, 2, 0, true);
                            e.Add(R14, RSI, true);
                            e.Mov(RAX, RDX, true);
                            e.Load64(RDX, RBP, kOffUser);
                            e.CallReg(RAX);
                            add_fixup(e.JmpRel32Placeholder(), loop_skip_step < count ? loop_skip_step : 999u);
                            const size_t cb_fb = e.Size();
                            e.PatchRel32(j_cb1, cb_fb);
                            e.PatchRel32(j_cb2, cb_fb);
                            e.PatchRel32(j_cb2b, cb_fb);
                            e.PatchRel32(j_cb3, cb_fb);
                            e.PatchRel32(j_cb4, cb_fb);
                            e.PatchRel32(j_cb5, cb_fb);
                        }
                        if (!shadow_mode && !may_emit_049 && shadow_saved_ == nullptr && hint_safe_hi > hint_safe_lo) {
                        auto resolve_loop_const_emit = [&](uint32_t sel, bool* is_imm, uint32_t* imm_val, uint32_t* reg_src) -> bool {
                            if (sel == 5u || sel == 6u) {
                                *is_imm = true; *imm_val = bi.imm[sel - 5u]; return true;
                            }
                            if (sel == 8u || sel == 9u) {
                                *is_imm = true; *imm_val = bi.imm[sel - 8u] >> 12; return true;
                            }
                            if (sel == 10u) {
                                *is_imm = true; *imm_val = (bi.imm[0] << 16) | bi.imm[1]; return true;
                            }
                            if (sel == 1u || sel == 2u) {
                                const uint32_t a = sel - 1u;
                                if (bi.op[a] == 0u && (bi.src_a[a] == 24u || bi.src_b[a] == 24u)) {
                                    const uint32_t s = (bi.src_a[a] == 24u) ? bi.src_b[a] : bi.src_a[a];
                                    if (s < 24u) { *is_imm = false; *reg_src = s; return true; }
                                    if (s == 24u) { *is_imm = true; *imm_val = 0u; return true; }
                                }
                            }
                            return false;
                        };
                        bool f0_imm = false, f1_imm = false;
                        uint32_t f0_val = 0, f1_val = 0, f0_reg = 0, f1_reg = 0;
                        const bool body_fill_pair =
                            !body_fifo_pair && body_unpred && body_no_m && body_no_wr && body_no_state && !uses_carry &&
                            !bi.load[0] && !bi.load[1] && bi.out_emit[0] != 0u && bi.out_emit[1] != 0u &&
                            resolve_loop_const_emit(bi.out_emit[0], &f0_imm, &f0_val, &f0_reg) &&
                            resolve_loop_const_emit(bi.out_emit[1], &f1_imm, &f1_val, &f1_reg);
                        if (body_fifo_pair || body_fill_pair) {
                            if (hint_safe_hi > 0x80u) had_const_reg_write = true;
                            const uint32_t inc = hint_safe_inc;
                            const uint32_t inc_shift = (inc == 1u) ? 0u : ((inc == 2u) ? 1u : ((inc == 4u) ? 2u : 3u));
                            // Guard 1: N <= step_budget (RAX holds N > 0)
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Cmp(RAX, RCX, false);
                            const size_t j_fb1 = e.JccRel32Placeholder(CC_A);
                            // Guard 2: R13 == inc && R12 >= hint_safe_lo && alignment && R12 + N*2*inc <= hint_safe_hi
                            e.CmpImm32(R13, static_cast<int32_t>(inc), false);
                            const size_t j_fb2 = e.JccRel32Placeholder(CC_NE);
                            e.CmpImm32(R12, static_cast<int32_t>(hint_safe_lo), false);
                            const size_t j_fb3 = e.JccRel32Placeholder(CC_B);
                            size_t j_fb4 = 0;
                            if (inc > 1u) {
                                e.Mov(RDX, R12, false);
                                e.SubImm32(RDX, static_cast<int32_t>(hint_safe_lo), false);
                                e.TestImm32(RDX, static_cast<int32_t>(inc - 1u), false);
                                j_fb4 = e.JccRel32Placeholder(CC_NE);
                            }
                            e.Mov(RDX, RAX, false);
                            e.ShlImm(RDX, static_cast<uint8_t>(1u + inc_shift), false); // RDX = N * 2 * inc
                            e.Add(RDX, R12, false);
                            e.CmpImm32(RDX, static_cast<int32_t>(hint_safe_hi), false);
                            const size_t j_fb5 = e.JccRel32Placeholder(CC_A);
                            size_t j_fb6 = 0;
                            if (body_fifo_pair) {
                                // Guard 3: R14 + N*2 <= param_count
                                e.Mov(RCX, RAX, true);
                                e.Add(RCX, RCX, true);
                                e.Add(RCX, R14, true);
                                e.CmpMem64(RCX, RBP, kOffParamCount);
                                j_fb6 = e.JccRel32Placeholder(CC_A);
                            }
                            // All runtime guards passed! Commit step_budget, loop_count=0, dirty mask once.
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Sub(RCX, RAX, false);
                            e.AddImm32(RCX, 1, false);
                            e.Store32(RBP, kOffStepBudget, RCX);
                            e.StoreImm32(RBP, kOffLoopCount, 0u);
                            if (hint_safe_dirty != 0u) {
                                e.OrMemImm32(RBP, kOffStateDirtyMask, hint_safe_dirty);
                            }
                            // RCX = &regs_[R12], update R12 = R12 + N*2*inc (already in RDX!)
                            e.LeaIndexedScale(RCX, RBX, R12, 2, 0, true);
                            e.Mov(R12, RDX, false);
                            if (body_fifo_pair) {
                                // RDX = ctx->params + R14 * 4; R14 += N * 2
                                e.Load64(RDX, RBP, kOffParams);
                                e.LeaIndexedScale(RDX, RDX, R14, 2, 0, true);
                                e.Add(R14, RAX, true);
                                e.Add(R14, RAX, true);
                                const size_t lp_top = e.Size();
                                e.Load32(RDI, RDX, 0);
                                e.Load32(RSI, RDX, 4);
                                e.Store32(RCX, 0, RDI);
                                e.Store32(RCX, static_cast<int32_t>(inc * 4u), RSI);
                                e.AddImm32(RDX, 8, true);
                                e.AddImm32(RCX, static_cast<int32_t>(inc * 8u), true);
                                e.SubImm32(RAX, 1, false);
                                const size_t j_back = e.JccRel32Placeholder(CC_NE);
                                e.PatchRel32(j_back, lp_top);
                            } else {
                                if (f0_imm) {
                                    if (f0_val == 0u) e.Xor(RDI, RDI, false);
                                    else e.MovImm32(RDI, f0_val);
                                } else {
                                    if (pins.regs[f0_reg] == RSP) e.Load32(RDI, RBP, kOffRegs + static_cast<int32_t>(f0_reg * 4));
                                    else e.Mov(RDI, pins.regs[f0_reg], false);
                                }
                                if (f1_imm) {
                                    if (f1_val == 0u) e.Xor(RSI, RSI, false);
                                    else e.MovImm32(RSI, f1_val);
                                } else if (!f0_imm && f1_reg == f0_reg) {
                                    e.Mov(RSI, RDI, false);
                                } else {
                                    if (pins.regs[f1_reg] == RSP) e.Load32(RSI, RBP, kOffRegs + static_cast<int32_t>(f1_reg * 4));
                                    else e.Mov(RSI, pins.regs[f1_reg], false);
                                }
                                const size_t lp_top = e.Size();
                                e.Store32(RCX, 0, RDI);
                                e.Store32(RCX, static_cast<int32_t>(inc * 4u), RSI);
                                e.AddImm32(RCX, static_cast<int32_t>(inc * 8u), true);
                                e.SubImm32(RAX, 1, false);
                                const size_t j_back = e.JccRel32Placeholder(CC_NE);
                                e.PatchRel32(j_back, lp_top);
                            }
                            add_fixup(e.JmpRel32Placeholder(), loop_skip_step < count ? loop_skip_step : 999u);
                            const size_t fb_off = e.Size();
                            e.PatchRel32(j_fb1, fb_off);
                            e.PatchRel32(j_fb2, fb_off);
                            e.PatchRel32(j_fb3, fb_off);
                            if (inc > 1u) e.PatchRel32(j_fb4, fb_off);
                            e.PatchRel32(j_fb5, fb_off);
                            if (body_fifo_pair) e.PatchRel32(j_fb6, fb_off);
                        }
                        } // hint_safe_hi > hint_safe_lo
                    }
                    // Charge (N - 1) back-edges against step_budget once on entry; if N > step_budget,
                    // clamp to step_budget iterations and zero step_budget so exit jumps to epilogue.
                    e.Load32(RCX, RBP, kOffStepBudget);
                    e.Cmp(RAX, RCX, false);
                    const size_t j_over = e.JccRel32Placeholder(CC_A);
                    e.Sub(RCX, RAX, false);
                    e.AddImm32(RCX, 1, false);
                    e.Store32(RBP, kOffStepBudget, RCX);
                    const size_t j_enter = e.JmpRel32Placeholder();
                    e.PatchRel32(j_over, e.Size());
                    e.Store32(RBP, kOffLoopCount, RCX);
                    e.Xor(RCX, RCX, false);
                    e.Store32(RBP, kOffStepBudget, RCX);
                    e.PatchRel32(j_enter, e.Size());
                } else {
                    e.Load32(RAX, RBP, kOffBranchTaken);
                    e.Test(RAX, RAX, false);
                    add_fixup(e.JccRel32Placeholder(CC_NE), loop_skip_step < count ? loop_skip_step : 999u);
                }
            } else if (step_has_branch) {
                flush_pending_dirty();
                materialize_known();
                e.Load32(RAX, RBP, kOffBranchTaken);
                e.Test(RAX, RAX, false);
                if (step_branch_is_back) {
                    cf_mask |= kCfBudget;
                    const size_t j_not_taken = e.JccRel32Placeholder(CC_E);
                    e.SubMemImm32(RBP, kOffStepBudget, 1, false);
                    add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                    add_fixup(e.JmpRel32Placeholder(), branch_target_step < count ? branch_target_step : 999u);
                    e.PatchRel32(j_not_taken, e.Size());
                } else {
                    add_fixup(e.JccRel32Placeholder(CC_NE), branch_target_step < count ? branch_target_step : 999u);
                }
            }
        }
    }

    // Epilogue
    flush_pending_dirty();
    const size_t epilogue_off = e.Size();
    step_off[count] = epilogue_off;
    for (uint32_t fi = 0; fi < fixup_count; ++fi) {
        const uint32_t tgt = fixups[fi].target_step;
        const size_t off = (tgt == 999u || tgt >= count) ? epilogue_off : step_off[tgt];
        e.PatchRel32(fixups[fi].j_off, off);
    }
    const uint32_t zero_cf = cf_mask & (kCfEnd | kCfStopped | kCfLoop);
    if (zero_cf != 0u) {
        e.Xor(RAX, RAX, false);
        if (cf_mask & kCfEnd) e.Store32(ctx_reg, kOffEndNext, RAX);
        if (cf_mask & kCfStopped) e.Store32(ctx_reg, kOffStopped, RAX);
        if (cf_mask & kCfLoop) e.Store32(ctx_reg, kOffLoopCount, RAX);
    }
    if (cf_mask & kCfBudget) {
        e.StoreImm32(ctx_reg, kOffStepBudget, 4096u);
    }
    if (!leaf_mode) {
        if (stack) e.AddImm32(RSP, stack, true);
        if (save15) e.Pop(R15);
        if (save14) e.Pop(R14);
        if (save13) e.Pop(R13);
        if (save12) e.Pop(R12);
        e.Pop(RBX);
        e.Pop(RBP);
    }
    e.Ret();
    if (guard_fifo) {
        e.PatchRel32(short_jump, e.Size());
        if (leaf_mode) {
            e.Store64(RDI, kOffParams, RSI);
            e.Store64(RDI, kOffParamCount, RDX);
            e.Push(RDI);
            e.Lea(RSI, RDI, kOffShortFifoPad);
            e.MovImm32(RDX, required);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&PadShortFifo));
            e.CallReg(RAX);
            e.Pop(RDI);
            e.Lea(RSI, RDI, kOffShortFifoPad);
            e.JmpRel32To(fifo_ready);
        } else {
            e.Store64(RBP, kOffParams, R14);
            e.Store64(RBP, kOffParamCount, RDX);
            if (pad_in_ctx) {
                e.Lea(R14, RBP, kOffShortFifoPad);
            } else {
                e.Lea(R14, RSP, plan.stack_bytes);
            }
            e.Mov(RDI, RBP, true);
            e.Mov(RSI, R14, true);
            e.MovImm32(RDX, required);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&PadShortFifo));
            e.CallReg(RAX);
            e.JmpRel32To(fifo_ready);
        }
    }

    if (e.Overflowed()) return reject("overflow", count);
    mem_.Commit(slice, e.Size());

    auto fn = reinterpret_cast<Mme64JitFn>(slice.rx);
    if (uses_dma_fifo) cf_mask |= kCfDmaFifo;
    if (!shadow_mode) {
        slots_[slot] = fn;
        fast_slots_[slot] = {fn, uses_dma_fifo ? kCfDmaFifo : 0u};
        direct_[slot] = !has_cf && fixed_inputs ? fn : nullptr;
        impure_[slot] = is_impure;
        linear_[slot] = linear;
        has_cf_[slot] = has_cf;
        uses_dma_fifo_[slot] = uses_dma_fifo;
        written_blk_mask_[slot] = (may_emit_049 || uses_dma_fifo) ? ~0ull : written_blk_mask;
        ++compiled_slots_;
    }
    if (out_impure) *out_impure = is_impure;
    if (out_cf_mask) *out_cf_mask = cf_mask;
    if (out_uses_dma_fifo) *out_uses_dma_fifo = uses_dma_fifo;
    if (out_had_const_reg_write) *out_had_const_reg_write = had_const_reg_write;
    return fn;
}

} // namespace mariachii::gpu
