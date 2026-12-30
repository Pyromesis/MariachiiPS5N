// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "cpu/x64_emitter.h"
#include "gpu/mme64.h"

#include <algorithm>
#include <cstdint>

namespace mariachii::gpu::mme {

// Preserve both branch successors, the end delay slot and counted loop
// back-edges. Extra fall-through edges only retain more values. A conditional
// write cannot kill the previous value on the path where its lane is disabled.
struct FlowPlan {
    static constexpr unsigned kSteps = 256;
    struct Step {
        uint32_t live_in = 0;
        uint16_t jump[2]{};
        uint16_t loop_back = 0;
        uint8_t execute = 0;
        uint8_t write = 0;
    };
    Step steps[kSteps + 1]{};

    static uint32_t Bit(unsigned reg) { return reg < 24 ? 1u << reg : 0; }

    void Build(const Mme64Interpreter::DecodedInsn* code, unsigned count, bool carry) {
        // Branch ranges were checked by the decoder. Zero denotes no edge,
        // so a branch back to instruction zero is stored as one.
        for (unsigned n = 0; n < count; ++n) {
            const auto& i = code[n];
            for (unsigned a = 0; a < 2; ++a) {
                const auto op = i.op[a], imm = i.imm[a];
                if (op == 23) {
                    steps[n].jump[a] = n + imm + 1;
                    if (imm >= 2) steps[n + imm - 1].loop_back = n + 2;
                } else if (op == 24) {
                    steps[n].jump[a] = n + (imm & 0x7fffu) + 1;
                } else if (op >= 25 && op <= 29) {
                    const auto off = static_cast<int32_t>(imm << 19) >> 19;
                    if (off != -4096) steps[n].jump[a] = static_cast<int>(n) + off + 1;
                }
            }
        }
        bool changed;
        do {
            changed = false;
            for (unsigned n = count; n-- > 0;) {
                auto& s = steps[n];
                const auto& i = code[n];
                uint32_t live = steps[n + 1].live_in;
                for (auto edge : {s.jump[0], s.jump[1], s.loop_back})
                    if (edge && edge <= count) live |= steps[edge - 1].live_in;
                // ALU1 wins on matching destinations. Both read pre-bundle operands.
                uint32_t reads = (i.mask_true != i.mask_false) ? Bit(i.pred_reg) : 0;
                for (unsigned a = 2; a-- > 0;) {
                    const auto op = i.op[a];
                    const auto dest = Bit(i.dst[a]);
                    const bool write = (live & dest) != 0;
                    const bool output = i.out_method[0] == a + 1 || i.out_method[1] == a + 1 ||
                                        i.out_emit[0] == a + 1 || i.out_emit[1] == a + 1;
                    const bool effect = (op >= 22 && op <= 29) || op == 31 ||
                                        (carry && op <= 6 && !(op & 1));
                    if (!write && !output && !effect) continue;
                    s.execute |= 1u << a;
                    if (write) s.write |= 1u << a;
                    if (i.mask_true & i.mask_false & (1u << a)) live &= ~dest;
                    reads |= Bit(i.src_a[a]) | Bit(i.src_b[a]);
                }
                if ((live | reads) != s.live_in) {
                    s.live_in = live | reads;
                    changed = true;
                }
            }
        } while (changed);
    }

    // A block boundary invalidates the known output method. The cursor
    // registers can be reused only if every emit still has a direct address.
    bool StaticMethods(const Mme64Interpreter::DecodedInsn* code, unsigned count,
                       const bool* target, unsigned fast_count) const {
        unsigned method = 0, inc = 0;
        for (unsigned n = 0; n < count; ++n) {
            const auto& i = code[n];
            if (target[n]) method = fast_count;
            for (unsigned o = 0; o < 2; ++o) {
                const bool out_pred = ((i.mask_true & i.mask_false) & (1u << (2u + o))) == 0u;
                if (unsigned m = i.out_method[o]) {
                    if (out_pred || (m != 5 && m != 6)) return false;
                    const auto raw = i.imm[m - 5];
                    method = raw & 0xfffu;
                    inc = raw >> 12 & 15u;
                }
                if (i.out_emit[o]) {
                    if (out_pred || method >= fast_count) return false;
                    method = (method + inc) & 0xfffu;
                }
            }
            for (auto op : i.op) if (op >= 23 && op <= 29) method = fast_count;
            if (steps[n].loop_back) method = fast_count;
        }
        return true;
    }

    // A macro has one allocation across all blocks. Two values may share
    // a register only if their live ranges never touch the same bundle.
    // The caller-saved bank is available between (but never across) calls.
    struct Bindings {
        using Reg = cpu::Reg;
        Reg regs[24];
        unsigned refs[24]{};
        uint32_t conflict[24]{};
        uint32_t across_call = 0;
        uint32_t clobbers_rsi = 0;
        uint32_t scratch[4]{};
        Bindings() { std::fill_n(regs, 24, cpu::RSP); }

        void Count(const FlowPlan& plan, const Mme64Interpreter::DecodedInsn* code, unsigned count,
                   const bool* target = nullptr, const uint8_t* fast_action = nullptr,
                   unsigned fast_count = 0, bool can_inline_pure = false,
                   bool enable_cb_fast = false, bool shadow_mode = false,
                   bool inline_m3d_draw_begin = false) {
            auto ref = [&](unsigned r) { if (r < 24) ++refs[r]; };
            int32_t known_m = 0, known_inc = 0;
            auto is_inline_emit = [&](int32_t m) -> bool {
                if (m < 0 || fast_action == nullptr || static_cast<unsigned>(m) >= fast_count) return false;
                if ((fast_action[m] & 1u) == 0u) return (m < 0x80) || can_inline_pure;
                if (enable_cb_fast && !shadow_mode &&
                    (m == 0x5F8 || m == 0x35E || m == 0x09A || m == 0x09C || m == 0x65C ||
                     (inline_m3d_draw_begin && m == 0x586))) {
                    return true;
                }
                return false;
            };
            for (unsigned n = 0; n < count; ++n) {
                const auto& i = code[n];
                const auto& s = plan.steps[n];
                if (target != nullptr && target[n]) known_m = -1;
                if (i.mask_true != i.mask_false) ref(i.pred_reg);
                for (unsigned a = 0; a < 2; ++a) {
                    if (s.execute & (1u << a)) {
                        ref(i.src_a[a]);
                        ref(i.src_b[a]);
                    }
                    if (s.write & (1u << a)) ref(i.dst[a]);
                }
                uint32_t out = plan.steps[n + 1].live_in;
                for (auto edge : {s.jump[0], s.jump[1], s.loop_back})
                    if (edge && edge <= count) out |= plan.steps[edge - 1].live_in;
                const uint32_t here = s.live_in | out;
                for (uint32_t mask = here; mask; mask &= mask - 1u)
                    conflict[__builtin_ctz(mask)] |= here;
                // A STATE callback can run before the second ALU reads
                // its inputs. Emit callbacks follow both writebacks.
                if (i.op[0] == 22 || i.op[1] == 22) across_call |= here;
                bool step_emit_calls = false;
                for (unsigned o = 0; o < 2; ++o) {
                    const bool out_pred = ((i.mask_true & i.mask_false) & (1u << (2u + o))) == 0u;
                    const unsigned ms = i.out_method[o];
                    if (ms != 0u) {
                        if (!out_pred && (ms == 5u || ms == 6u)) {
                            const unsigned raw = i.imm[ms - 5u];
                            known_m = static_cast<int32_t>(raw & 0xFFFu);
                            known_inc = static_cast<int32_t>((raw >> 12) & 0xFu);
                        } else {
                            known_m = -1;
                        }
                    }
                    if (i.out_emit[o]) {
                        clobbers_rsi |= out;
                        if (out_pred || !is_inline_emit(known_m)) step_emit_calls = true;
                        if (out_pred) known_m = -1;
                        else if (known_m >= 0) known_m = (known_m + known_inc) & 0xFFF;
                    }
                }
                if (step_emit_calls) across_call |= out;
                for (unsigned a = 0; a < 2; ++a) {
                    if (i.op[a] >= 23 && i.op[a] <= 29) known_m = -1;
                }
                if (s.loop_back) known_m = -1;
                for (unsigned a = 0; a < 2; ++a) {
                    if (i.load[a]) scratch[a] |= here;
                    if (s.execute & (1u << a)) scratch[2 + a] |= here;
                }
            }
        }
        bool Bind(Reg reg, uint32_t excluded = 0) {
            bool used = false;
            for (;;) {
                int best = -1;
                for (unsigned r = 0; r < 24; ++r)
                    if (refs[r] >= 2 && !(excluded & Bit(r)) && (best < 0 || refs[r] > refs[best]))
                        best = static_cast<int>(r);
                if (best < 0) return used;
                regs[best] = reg;
                refs[best] = 0;
                excluded |= conflict[best];
                used = true;
            }
        }
        void BindTemporaries() {
            Bind(cpu::RDI, across_call);
            Bind(cpu::RSI, across_call | clobbers_rsi);
            Bind(cpu::R8, across_call | scratch[0]);
            Bind(cpu::R9, across_call | scratch[1]);
            Bind(cpu::R10, across_call | scratch[2]);
            Bind(cpu::R11, across_call | scratch[3]);
        }
    };
};

// One SSA definition per FIFO input or ALU result. Event order within a
// bundle is LOAD0, LOAD1, ALU0, ALU1, OUT0, OUT1. Both ALUs see the incoming
// register map. A value used by a callback can die at the call itself.
struct LinearPlan {
    static constexpr unsigned kSteps = 64;
    static constexpr unsigned kEvents = 6;
    struct Value {
        uint32_t bits = 0;
        uint16_t id = 0; // zero identifies an immediate
        uint16_t dyn_lo = 0;
        uint16_t dyn_stride = 0;
        uint16_t dyn_cnt = 0;
        uint32_t known_mask = 0xFFFFFFFFu;
        uint32_t known_bits = 0;
    };
    struct Event {
        Value x{}, y{};
        uint16_t last = 0;
        uint16_t spill = 0;
        cpu::Reg reg = cpu::RSP; // stack slot
        bool effect = false;
        bool call = false;
        bool elided = false;
    };
    Event events[1 + kEvents * kSteps]{};
    unsigned stack_bytes = 0;
    bool static_methods = true;
    bool uses_params = false;
    bool saves12 = false;
    bool saves13 = false;
    bool may_emit_049_special = false;

    static constexpr unsigned Index(unsigned step, unsigned unit) {
        return 1 + step * kEvents + unit;
    }

    static constexpr Value Const(uint32_t v) {
        return {v, 0, 0, 0, 0, 0xFFFFFFFFu, v};
    }

    static constexpr Value Dynamic(uint16_t id, uint32_t km = 0u, uint32_t kb = 0u) {
        return {0, id, 0, 0, 0, km, kb & km};
    }

    static Value Fold(unsigned op, Value x, Value y, uint32_t imm, Value result) {
        // Carry-producing operations reach here only when carry is unobserved.
        if (!y.id && y.bits == 0 && (op == 0 || op == 2 || op == 14 || op == 15)) return x;
        if (!x.id && x.bits == 0 && (op == 0 || op == 14 || op == 15)) return y;
        if ((op == 9 || op == 10 || op == 11) && !y.id && (y.bits & 31u) == 0u) return x;
        if ((op == 9 || op == 10 || op == 11) && !x.id && x.bits == 0u) return Const(0);
        if ((op == 4 || op == 6) && ((!x.id && x.bits == 0u) || (!y.id && y.bits == 0u))) return Const(0);
        if ((op == 4 || op == 6) && !y.id && y.bits == 1u) return x;
        if ((op == 4 || op == 6) && !x.id && x.bits == 1u) return y;
        if (op == 2 && x.id && x.id == y.id) return Const(0);
        if (op == 12 && ((!x.id && x.bits == 0u) || (!y.id && y.bits == 0u))) return Const(0);
        if (op == 12 && !y.id && y.bits == ~0u) return x;
        if (op == 12 && !x.id && x.bits == ~0u) return y;
        if (op == 12 && x.id && x.id == y.id) return x;
        if (op == 14 && ((!x.id && x.bits == ~0u) || (!y.id && y.bits == ~0u))) return Const(~0u);
        if (op == 14 && x.id && x.id == y.id) return x;
        if (op == 15 && x.id && x.id == y.id) return Const(0);

        if (op == 8 && !x.id) {
            return Const(x.bits ? static_cast<uint32_t>(__builtin_clz(x.bits)) : 32u);
        }
        if (op == 16) { // MERGE
            const uint32_t src_bit = imm & 31u;
            const uint32_t width = (imm >> 5) & 31u;
            const uint32_t dst_bit = (imm >> 10) & 63u;
            if (dst_bit >= 32u) return Const(0);
            if (width == 0u) return x;
            const uint64_t mask64 = (1ull << width) - 1ull;
            const uint32_t dst_mask = static_cast<uint32_t>((mask64 << dst_bit) & 0xFFFFFFFFull);
            const uint32_t y_s_km = (src_bit == 0u) ? y.known_mask : ((y.known_mask >> src_bit) | (~0u << (32u - src_bit)));
            const uint32_t y_s_kb = (y.known_bits >> src_bit) & y_s_km;
            const uint32_t y_d_km = static_cast<uint32_t>((static_cast<uint64_t>(y_s_km) << dst_bit) & dst_mask);
            const uint32_t y_d_kb = static_cast<uint32_t>((static_cast<uint64_t>(y_s_kb) << dst_bit) & dst_mask);
            const uint32_t km = (x.known_mask & ~dst_mask) | y_d_km;
            const uint32_t kb = ((x.known_bits & ~dst_mask) | y_d_kb) & km;
            if (km == 0xFFFFFFFFu) return Const(kb);
            result.known_mask = km;
            result.known_bits = kb;
            return result;
        }

        if (!x.id && !y.id) {
            switch (op) {
            case 0: return Const(x.bits + y.bits);
            case 2: return Const(x.bits - y.bits);
            case 4: case 6: return Const(x.bits * y.bits);
            case 9: return Const(x.bits << (y.bits & 31u));
            case 10: return Const(x.bits >> (y.bits & 31u));
            case 11: return Const(static_cast<uint32_t>(static_cast<int32_t>(x.bits) >> (y.bits & 31u)));
            case 12: return Const(x.bits & y.bits);
            case 13: return Const(~(x.bits & y.bits));
            case 14: return Const(x.bits | y.bits);
            case 15: return Const(x.bits ^ y.bits);
            case 17: return Const((static_cast<int32_t>(x.bits) < static_cast<int32_t>(y.bits)) ? ~0u : 0u);
            case 18: return Const((x.bits < y.bits) ? ~0u : 0u);
            case 19: return Const((static_cast<int32_t>(x.bits) <= static_cast<int32_t>(y.bits)) ? ~0u : 0u);
            case 20: return Const((x.bits <= y.bits) ? ~0u : 0u);
            case 21: return Const((x.bits == y.bits) ? ~0u : 0u);
            default: return result;
            }
        }

        // Propagate partial known-bits for dynamic values
        uint32_t km = 0u, kb = 0u;
        switch (op) {
        case 0: {
            const uint32_t no_carry = (x.known_mask & ~x.known_bits) | (y.known_mask & ~y.known_bits);
            if (no_carry == ~0u) {
                km = (x.known_mask & x.known_bits) | (y.known_mask & y.known_bits) | (x.known_mask & y.known_mask);
                kb = (x.known_bits | y.known_bits) & km;
            }
            break;
        }
        case 9:
            if (!y.id) {
                const uint32_t s = y.bits & 31u;
                km = (s == 0u) ? x.known_mask : ((x.known_mask << s) | ((1u << s) - 1u));
                kb = (x.known_bits << s) & km;
            }
            break;
        case 10:
            if (!y.id) {
                const uint32_t s = y.bits & 31u;
                km = (s == 0u) ? x.known_mask : ((x.known_mask >> s) | (~0u << (32u - s)));
                kb = (x.known_bits >> s) & km;
            }
            break;
        case 11:
            if (!y.id) {
                const uint32_t s = y.bits & 31u;
                km = (s == 0u) ? x.known_mask : ((x.known_mask >> s) | ((x.known_mask >> 31) ? (~0u << (32u - s)) : 0u));
                kb = static_cast<uint32_t>(static_cast<int32_t>(x.known_bits) >> s) & km;
            }
            break;
        case 12:
            km = (x.known_mask & ~x.known_bits) | (y.known_mask & ~y.known_bits) | (x.known_mask & y.known_mask);
            kb = (x.known_bits & y.known_bits) & km;
            break;
        case 13:
            km = (x.known_mask & ~x.known_bits) | (y.known_mask & ~y.known_bits) | (x.known_mask & y.known_mask);
            kb = (~(x.known_bits & y.known_bits)) & km;
            break;
        case 14:
            km = (x.known_mask & x.known_bits) | (y.known_mask & y.known_bits) | (x.known_mask & y.known_mask);
            kb = (x.known_bits | y.known_bits) & km;
            break;
        case 15:
            km = x.known_mask & y.known_mask;
            kb = (x.known_bits ^ y.known_bits) & km;
            break;
        default:
            break;
        }
        if (km == 0xFFFFFFFFu) return Const(kb);
        result.known_mask = km;
        result.known_bits = kb;
        return result;
    }

    static bool IsKnownPureRange(uint32_t km, uint32_t kb, unsigned fast_count,
                                 const uint8_t* fast_action, const uint16_t* fast_dirty,
                                 uint16_t* out_uniform_dirty = nullptr) {
        if (fast_action == nullptr) return false;
        const uint32_t unk = (~km) & 0xFFFu;
        const int pop = __builtin_popcount(unk);
        if (pop == 0 || pop > 4) return false;
        uint32_t bit_pos[4]{};
        uint32_t u = unk;
        for (int i = 0; i < pop; ++i) {
            bit_pos[i] = static_cast<uint32_t>(__builtin_ctz(u));
            u &= u - 1u;
        }
        const uint32_t base = kb & 0xFFFu;
        const uint32_t combos = 1u << pop;
        uint16_t udirty = 0u;
        bool have_ud = false;
        for (uint32_t c = 0u; c < combos; ++c) {
            uint32_t m = base;
            for (int i = 0; i < pop; ++i) {
                if ((c >> i) & 1u) m |= (1u << bit_pos[i]);
            }
            if (m >= fast_count || (fast_action[m] & 1u) != 0u || (m >= 0x8E0u && m <= 0x8E3u)) {
                return false;
            }
            const uint16_t fd = (fast_dirty != nullptr) ? fast_dirty[m] : 0u;
            if (out_uniform_dirty == nullptr) {
                if (fd != 0u) return false;
            } else if (!have_ud) {
                udirty = fd;
                have_ud = true;
            } else if (fd != udirty) {
                return false;
            }
        }
        if (out_uniform_dirty != nullptr) *out_uniform_dirty = udirty;
        return true;
    }

    static bool IsKnownCbBindRange(uint32_t km, uint32_t kb) {
        const uint32_t unk = (~km) & 0xFFFu;
        const int pop = __builtin_popcount(unk);
        if (pop == 0 || pop > 4) return false;
        uint32_t bit_pos[4]{};
        uint32_t u = unk;
        for (int i = 0; i < pop; ++i) {
            bit_pos[i] = static_cast<uint32_t>(__builtin_ctz(u));
            u &= u - 1u;
        }
        const uint32_t base = kb & 0xFFFu;
        const uint32_t combos = 1u << pop;
        for (uint32_t c = 0u; c < combos; ++c) {
            uint32_t m = base;
            for (int i = 0; i < pop; ++i) {
                if ((c >> i) & 1u) m |= (1u << bit_pos[i]);
            }
            if (m < 0x904u || m > 0x93Cu || ((m - 0x904u) & 7u) != 0u) return false;
        }
        return true;
    }

    void Build(const Mme64Interpreter::DecodedInsn* code, unsigned count,
               bool carry, unsigned fast_count, const uint8_t* fast_action = nullptr,
               bool can_inline_pure = false, bool enable_cb_fast = false, bool shadow_mode = false,
               const uint16_t* fast_dirty = nullptr, bool can_elide_dead_pure = false,
               bool inline_m3d_draw_begin = false) {
        stack_bytes = 0;
        static_methods = true;
        uses_params = false;
        saves12 = false;
        saves13 = false;
        may_emit_049_special = false;
        Value regs[24]{};
        unsigned method = 0, inc = 0;
        bool method_known = true;
        uint16_t cur_dyn_lo = 0, cur_dyn_stride = 0, cur_dyn_cnt = 0;
        uint32_t cur_method_km = 0xFFFFFFFFu, cur_method_kb = 0u;
        struct PureWrite {
            uint16_t method;
            uint16_t event_idx;
            uint32_t const_val;
            bool is_const;
        };
        PureWrite pure_writes[128]{};
        unsigned pure_write_cnt = 0;
        for (unsigned step = 0; step < count; ++step) {
            const auto& i = code[step];
            const auto def = [step](unsigned unit) -> Value {
                return Dynamic(static_cast<uint16_t>(Index(step, unit)));
            };
            const auto src = [&](unsigned s, unsigned a) -> Value {
                if (s < 24) return regs[s];
                if (s == 25 || s == 26)
                    return Const(static_cast<uint32_t>(static_cast<int16_t>(i.imm[a ^ (s == 26)])));
                if (s == 27) return Const((i.imm[0] << 16) | i.imm[1]);
                if (s == 28 || s == 29) return def(s - 28);
                return Const(0);
            };
            Value results[2];
            for (unsigned a = 0; a < 2; ++a) {
                auto& node = events[Index(step, 2 + a)];
                const auto op = i.op[a];
                node.x = src(i.src_a[a], a);
                node.y = src(i.src_b[a], a);
                node.call = op == 22;
                node.effect = node.call || op == 31 || (carry && op <= 6 && !(op & 1));
                results[a] = node.effect ? def(2 + a) : Fold(op, node.x, node.y, i.imm[a], def(2 + a));
                if (op == 31) results[a] = Const(0); // DWRITE returns zero
                if (op == 16 && !node.x.id) {
                    const uint32_t width = (i.imm[a] >> 5) & 31u;
                    const uint32_t dst_bit = (i.imm[a] >> 10) & 63u;
                    if (width >= 1u && width <= 4u && dst_bit < 12u) {
                        const uint32_t mask = (1u << width) - 1u;
                        const uint32_t m_lo = (node.x.bits & 0xFFFu) & ~(mask << dst_bit);
                        const uint32_t stride = 1u << dst_bit;
                        const uint32_t cnt = 1u << width;
                        if (m_lo + (cnt - 1u) * stride < 0x1000u) {
                            results[a].dyn_lo = static_cast<uint16_t>(m_lo);
                            results[a].dyn_stride = static_cast<uint16_t>(stride);
                            results[a].dyn_cnt = static_cast<uint16_t>(cnt);
                        }
                    }
                } else if (op == 0) {
                    if (!node.x.id && node.x.bits == 0u && node.y.dyn_cnt > 0u) {
                        results[a].dyn_lo = node.y.dyn_lo;
                        results[a].dyn_stride = node.y.dyn_stride;
                        results[a].dyn_cnt = node.y.dyn_cnt;
                    } else if (!node.y.id && node.y.bits == 0u && node.x.dyn_cnt > 0u) {
                        results[a].dyn_lo = node.x.dyn_lo;
                        results[a].dyn_stride = node.x.dyn_stride;
                        results[a].dyn_cnt = node.x.dyn_cnt;
                    }
                }
            }
            if (i.op[0] == 22u || i.op[1] == 22u) {
                pure_write_cnt = 0;
            }
            for (unsigned a = 0; a < 2; ++a)
                if (i.dst[a] < 24) regs[i.dst[a]] = results[a];
            const auto out = [&](unsigned s) -> Value {
                switch (s) {
                case 1: case 2: return results[s - 1];
                case 3: case 4: return def(s - 3);
                case 5: case 6: return Const(i.imm[s - 5]);
                case 8: case 9: return Const(i.imm[s - 8] >> 12);
                case 10: return Const((i.imm[0] << 16) | i.imm[1]);
                default: return Const(0);
                }
            };
            for (unsigned o = 0; o < 2; ++o) {
                auto& node = events[Index(step, 4 + o)];
                node.x = out(i.out_method[o]);
                node.y = out(i.out_emit[o]);
                node.effect = true;
                if (i.out_method[o]) {
                    method_known = !node.x.id;
                    static_methods &= method_known;
                    method = node.x.bits & 4095u;
                    inc = (node.x.bits >> 12) & 15u;
                    cur_dyn_lo = node.x.dyn_lo;
                    cur_dyn_stride = node.x.dyn_stride;
                    cur_dyn_cnt = node.x.dyn_cnt;
                    cur_method_km = node.x.known_mask;
                    cur_method_kb = node.x.known_bits;
                }
                if (i.out_emit[o]) {
                    bool dyn_pure = false;
                    if (!method_known && !shadow_mode && can_inline_pure && fast_action != nullptr) {
                        uint16_t udirty = 0u;
                        if (cur_dyn_cnt > 0u) {
                            dyn_pure = true;
                            for (uint32_t k = 0u; k < cur_dyn_cnt; ++k) {
                                const uint32_t m = cur_dyn_lo + k * cur_dyn_stride;
                                if (m >= fast_count || (fast_action[m] & 1u) != 0u ||
                                    (m >= 0x8E0u && m <= 0x8E3u)) {
                                    dyn_pure = false;
                                    break;
                                }
                                const uint16_t fd = (fast_dirty != nullptr) ? fast_dirty[m] : 0u;
                                if (k == 0u) udirty = fd;
                                else if (fd != udirty) { dyn_pure = false; break; }
                            }
                        } else if (IsKnownPureRange(cur_method_km, cur_method_kb, fast_count, fast_action, fast_dirty, &udirty)) {
                            dyn_pure = true;
                        }
                    }
                    const bool may_hit_049 =
                        method_known
                            ? (method == 0x049u)
                            : (((cur_method_kb ^ 0x049u) & cur_method_km & 0xFFFu) == 0u);
                    if (may_hit_049) {
                        const bool val_safe_track =
                            !node.y.id ? ((node.y.bits & 3u) < 2u)
                                       : ((node.y.known_mask & 2u) != 0u && (node.y.known_bits & 2u) == 0u);
                        if (!val_safe_track) may_emit_049_special = true;
                    }
                    cur_dyn_cnt = 0;
                    cur_method_km = 0u;
                    const bool is_pure_static =
                        method_known && fast_action != nullptr && method < fast_count &&
                        (fast_action[method] & 1u) == 0u && (method < 0x80u || can_inline_pure);
                    const bool inline_store =
                        dyn_pure || is_pure_static ||
                        (method_known && fast_action != nullptr && method < fast_count &&
                         enable_cb_fast && !shadow_mode &&
                         (method == 0x5F8u || method == 0x35Eu || method == 0x09Au ||
                          method == 0x09Cu || method == 0x65Cu ||
                          (inline_m3d_draw_begin && method == 0x586u)));
                    node.call = !inline_store;
                    static_methods &= method_known && method < fast_count;
                    if (can_elide_dead_pure && is_pure_static && !(method >= 0x8E0u && method <= 0x8E3u)) {
                        int found = -1;
                        for (unsigned pw = 0; pw < pure_write_cnt; ++pw) {
                            if (pure_writes[pw].method == method) {
                                found = static_cast<int>(pw);
                                break;
                            }
                        }
                        if (found >= 0) {
                            auto& pw = pure_writes[found];
                            if (!node.y.id && pw.is_const && pw.const_val == node.y.bits) {
                                node.elided = true;
                                node.effect = false;
                            } else {
                                events[pw.event_idx].elided = true;
                                events[pw.event_idx].effect = false;
                                pw.event_idx = static_cast<uint16_t>(Index(step, 4 + o));
                                pw.const_val = node.y.bits;
                                pw.is_const = !node.y.id;
                            }
                        } else if (pure_write_cnt < 128u) {
                            pure_writes[pure_write_cnt++] = {
                                static_cast<uint16_t>(method),
                                static_cast<uint16_t>(Index(step, 4 + o)),
                                node.y.bits,
                                !node.y.id,
                            };
                        }
                    } else {
                        pure_write_cnt = 0;
                    }
                    method = (method + inc) & 4095u;
                }
            }
        }

        // Trace dependencies back from observable effects. Even a dead load
        // consumes its FIFO position, which is assigned during code emission.
        const unsigned end = count * kEvents;
        for (unsigned n = end; n; --n) {
            auto& node = events[n];
            if (!node.last && !node.effect) continue;
            for (auto v : {node.x, node.y})
                if (v.id && !events[v.id].last) events[v.id].last = static_cast<uint16_t>(n);
        }

        // Linear scan. R12/R13 are free only if no output can materialize
        // the dynamic method cursor. Values spanning a call must survive SysV.
        constexpr cpu::Reg pool[] = {cpu::R8, cpu::R9, cpu::R10, cpu::R11, cpu::R12, cpu::R13};
        unsigned until[6]{};
        unsigned next_call = 0;
        for (unsigned n = 1; n <= end; ++n) {
            auto& node = events[n];
            if (!node.last) continue;
            if ((n - 1) % kEvents < 2) uses_params = true;
            if (next_call <= n) {
                next_call = n + 1;
                while (next_call <= end && !events[next_call].call) ++next_call;
            }
            for (unsigned r = next_call < node.last ? 4 : 0; r < (static_methods ? 6u : 4u); ++r) {
                if (until[r] > n) continue;
                until[r] = node.last;
                node.reg = pool[r];
                saves12 |= r == 4;
                saves13 |= r == 5;
                break;
            }
            if (node.reg == cpu::RSP) {
                node.spill = static_cast<uint16_t>(stack_bytes);
                stack_bytes += 4;
            }
        }
    }
};

} // namespace mariachii::gpu::mme
