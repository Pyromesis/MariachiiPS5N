// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"
#include "shader/descriptor_plan.h"
#include "shader/spirv_cache.h"

#include <algorithm>
#include <functional>

namespace mariachii::shader::native {

namespace {
bool GuardImpossible(const Module& m, Id a, Id b = 0, bool b_neg = false);
} // namespace

Id Translation::StateId(spv::BuiltIn kind, int component) {
    if (kind == spv::BuiltIn::BaseInstance || kind == spv::BuiltIn::BaseVertex ||
        kind == spv::BuiltIn::DrawIndex) {
        m.Require(Capability::DrawParameters);
    }
    const auto slot = kind == spv::BuiltIn::BaseVertex ? 253u
                    : kind == spv::BuiltIn::BaseInstance ? 254u
                    : kind == spv::BuiltIn::DrawIndex ? 255u
                    : Word(kind);
    if (slot >= builtins.size()) { Reject("built-in index"); return zero; }
    const Id type = component < 0 ? m.U32 : m.Vector(m.U32,3);
    auto& var = builtins[slot];
    if (!var) {
        var = m.Builtin(kind,type);
        if (Stage()==ProgramStage::Fragment) m.Decorate(var,Decoration::Flat);
    }
    Id value;
    if (!m.InHelperFunction()) {
        auto& cached = builtin_loads_[slot];
        if (!cached) cached = m.PreambleLoad(type,var);
        value = cached;
    } else {
        value = m.Expr(type,Op::OpLoad,var);
    }
    return component < 0 ? value : m.Extract(m.U32,value,unsigned(component));
}

Id Translation::SystemRegister(unsigned index) {
    using enum spv::BuiltIn;
    if (index == 255) return zero;
    if (index >= 0x21 && index <= 0x23) return StateId(LocalInvocationId,int(index)-0x21);
    if (index >= 0x25 && index <= 0x27) {
        if (Stage() == ProgramStage::Mesh && io.link.mesh && io.link.mesh->has_task)
            return index == 0x25 ? m.Expr(m.U32,Op::OpLoad,io.mesh_group_index) : zero;
        return StateId(WorkgroupId,int(index)-0x25);
    }
    if (index == 0x20) {
        return Or(StateId(LocalInvocationId,0),
                  Or(Shl(StateId(LocalInvocationId,1),K(16)),Shl(StateId(LocalInvocationId,2),K(26))));
    }
    if (index == 0 || (index >= 0x38 && index <= 0x3c)) {
        m.Require(Capability::GroupNonUniform);
        const Id lane = And(StateId(SubgroupLocalInvocationId),K(31));
        const Id bit = Shl(one,lane);
        switch (index) {
        case 0x38: return bit;
        case 0x39: return Minus(bit,one);
        case 0x3a: return Or(bit,Minus(bit,one));
        case 0x3b: return Not(Or(bit,Minus(bit,one)));
        case 0x3c: return Neg(bit);
        default: return lane;
        }
    }
    if (Stage() != ProgramStage::Compute) return GraphicsRegister(index);
    Reject("system register");
    return zero;
}

// Stage 1 packs the eight 256-byte root tables into a single binding.
void Translation::ResolveBank(unsigned& bank, unsigned& offset) {
    if (bank>=24 && bank<32 && offset<256) {
        offset+=(bank-24)*256;
        bank=17;
    }
}

Value Translation::Ubo(unsigned bank, unsigned offset, Id relative, bool hoist) {
    ResolveBank(bank,offset);
    if ((Stage() == ProgramStage::Vertex || Stage() == ProgramStage::VertexA) &&
        input_.env && input_.env->has_hle_draw_params && (!relative || m.Known(relative))) {
        const uint32_t eff = (relative ? (offset + m.Bits(relative)) & 65535u : offset) & ~3u;
        if (bank == input_.env->hle_cb_bank) {
            if (input_.env->hle_bv_off != UINT32_MAX && eff == (input_.env->hle_bv_off & ~3u))
                return {StateId(spv::BuiltIn::BaseVertex)};
            if (input_.env->hle_bi_off != UINT32_MAX && eff == (input_.env->hle_bi_off & ~3u))
                return {StateId(spv::BuiltIn::BaseInstance)};
        }
    }
    const bool proprietary = !input_.env || input_.env->is_proprietary_driver;
    if (bank == 17 && proprietary && (!relative || m.Known(relative)) &&
        (Stage() == ProgramStage::Vertex || Stage() == ProgramStage::Fragment)) {
        auto is_blit_shader = [&]() -> bool {
            const auto& view = input_.program;
            const size_t hdr = view.HeaderSize();
            if (view.size <= hdr) return false;
            const uint32_t limit = function_limit ? function_limit :
                Word(std::min<size_t>(view.size - hdr, 1u << 20));
            const Fetch fetch(view);
            bool reads_nonzero = false;
            const auto in_blit_block = [](uint32_t off) {
                return off < 0x20u || (off >= 0x30u && off < 0x4cu) || (off >= 0x50u && off < 0x60u);
            };
            const auto is_nonzero_word = [](uint32_t off) {
                return off < 0x20u || off == 0x38u || off == 0x3cu || off == 0x58u || off == 0x5cu;
            };
            const auto is_alu_cbuf_op = [](uint32_t op, uint32_t alu, uint32_t form) {
                if (op == 0xabb || op == 0xab9 || op == 0xb82 || op == 0x582) return true;
                if (form != 3 && form != 5) return false;
                switch (alu) {
                case 0x002: case 0x003: case 0x004: case 0x007: case 0x087: case 0x008:
                case 0x009: case 0x00a: case 0x00b: case 0x00c: case 0x08c:
                case 0x010: case 0x090: case 0x011: case 0x091: case 0x012: case 0x092:
                case 0x013: case 0x016: case 0x096: case 0x017: case 0x019: case 0x099:
                case 0x01a: case 0x09a: case 0x01b: case 0x09b:
                case 0x020: case 0x021: case 0x023: case 0x024: case 0x0a4:
                case 0x025: case 0x0a5: case 0x026: case 0x027:
                case 0x028: case 0x029: case 0x02b:
                case 0x030: case 0x031: case 0x032: case 0x033: case 0x034: case 0x040:
                case 0x03e: case 0x043: case 0x045:
                case 0x100: case 0x0bd: case 0x101: case 0x0be: case 0x104: case 0x105:
                case 0x106: case 0x107: case 0x108: case 0x109: case 0x0bf:
                case 0x110: case 0x111: case 0x112:
                    return true;
                default:
                    return false;
                }
            };
            uint64_t ur_c17_ptr = 0ull;
            uint64_t ur_used_ptr = 0ull;
            uint64_t r_c17_ptr[4]{};
            uint64_t r_used_ptr[4]{};
            uint64_t ur_c17_flt = 0ull;
            uint64_t r_c17_flt[4]{};
            const auto has_r = [&](uint32_t r) {
                return r < 255u && (r_c17_flt[r >> 6] & (1ull << (r & 63u))) != 0ull;
            };
            const auto set_r = [&](uint32_t r) {
                if (r < 255u) r_c17_flt[r >> 6] |= (1ull << (r & 63u));
            };
            const auto clr_r = [&](uint32_t r) {
                if (r < 255u) r_c17_flt[r >> 6] &= ~(1ull << (r & 63u));
            };
            const auto has_ur = [&](uint32_t r) {
                return r < 63u && (ur_c17_flt & (1ull << r)) != 0ull;
            };
            const auto set_ur = [&](uint32_t r) {
                if (r < 63u) ur_c17_flt |= (1ull << r);
            };
            const auto clr_ur = [&](uint32_t r) {
                if (r < 63u) ur_c17_flt &= ~(1ull << r);
            };
            const auto has_r_ptr = [&](uint32_t r) {
                return r < 255u && (r_c17_ptr[r >> 6] & (1ull << (r & 63u))) != 0ull;
            };
            const auto set_r_ptr = [&](uint32_t r) {
                if (r < 255u) r_c17_ptr[r >> 6] |= (1ull << (r & 63u));
            };
            const auto clr_r_ptr = [&](uint32_t r) {
                if (r < 255u) r_c17_ptr[r >> 6] &= ~(1ull << (r & 63u));
            };
            const auto has_ur_ptr = [&](uint32_t r) {
                return r < 63u && (ur_c17_ptr & (1ull << r)) != 0ull;
            };
            const auto set_ur_ptr = [&](uint32_t r) {
                if (r < 63u) ur_c17_ptr |= (1ull << r);
            };
            const auto clr_ur_ptr = [&](uint32_t r) {
                if (r < 63u) ur_c17_ptr &= ~(1ull << r);
            };
            const auto is_int_alu = [](uint32_t a) {
                switch (a) {
                case 0x003: case 0x004: case 0x00c: case 0x08c:
                case 0x010: case 0x090: case 0x011: case 0x091:
                case 0x012: case 0x092: case 0x013: case 0x016: case 0x096:
                case 0x017: case 0x019: case 0x099: case 0x01a: case 0x09a:
                case 0x01b: case 0x09b: case 0x024: case 0x0a4:
                case 0x025: case 0x0a5: case 0x026: case 0x027:
                case 0x100: case 0x0bd: case 0x101: case 0x0be:
                case 0x109: case 0x0bf:
                    return true;
                default:
                    return false;
                }
            };
            const auto is_uniform_op = [](uint32_t a, uint32_t o) {
                switch (a) {
                case 0x090: case 0x091: case 0x092: case 0x099:
                case 0x08c: case 0x0a4: case 0x0a5: case 0x087:
                case 0x096: case 0x09b: case 0x09a:
                case 0x0bd: case 0x0be: case 0x0bf:
                    return true;
                default:
                    return o == 0xab9 || o == 0xabb || o == 0x882 || o == 0xc82;
                }
            };
            const auto is_imad_mov = [&](const Instruction& o) {
                const uint32_t a = o.Alu(), f = o.Form();
                if (a != 0x024 && a != 0x0a4) return false;
                const uint32_t zero_r = is_uniform_op(a, o.Opcode()) ? 63u : 255u;
                if (o.A() == zero_r) return true;
                if (o.Reversed()) return o.C() == zero_r;
                if (f == 1) return o.B() == zero_r;
                if (f == 6) return o.U<32,6>() == 63u;
                if (f == 4) return o.words[1] == 0u;
                return false;
            };
            const auto is_sign_bit_lop3 = [](const Instruction& o) {
                const uint32_t a = o.Alu(), f = o.Form();
                return (a == 0x012 || a == 0x092) && (f == 2 || f == 4) &&
                       (o.words[1] == 0x7fffffffu || o.words[1] == 0x80000000u);
            };
            const auto is_1arg_int = [](uint32_t a) {
                return a == 0x013 || a == 0x100 || a == 0x0bd ||
                       a == 0x101 || a == 0x0be || a == 0x109 || a == 0x0bf;
            };
            const auto is_3arg_int = [](uint32_t a) {
                switch (a) {
                case 0x010: case 0x090: case 0x011: case 0x091:
                case 0x012: case 0x092: case 0x016: case 0x096:
                case 0x019: case 0x099: case 0x024: case 0x0a4:
                case 0x025: case 0x0a5: case 0x026: case 0x027:
                    return true;
                default:
                    return false;
                }
            };
            const auto is_no_dst_op = [](uint32_t o, uint32_t a) {
                switch (o) {
                case 0x986: case 0x386: case 0x985: case 0x385:
                case 0x988: case 0x388: case 0x987: case 0x387:
                case 0x947: case 0x94d: case 0x950: case 0x95b:
                case 0x918: case 0xf55: case 0xf56: case 0x355: case 0x91a:
                case 0xb1d: case 0x98f: case 0x9ab: case 0x992:
                case 0x593: case 0x394: case 0x59f: case 0x3a0:
                case 0xfae: case 0x9af: case 0x322: case 0x927:
                case 0x94c: case 0x94e: case 0x94f: case 0x952:
                case 0x81c: case 0x89c:
                    return true;
                default:
                    return a == 0x004 || a == 0x00c || a == 0x08c ||
                           a == 0x00b || a == 0x00a || a == 0x033 || a == 0x02b;
                }
            };
            for (uint32_t pos = 0; pos < limit; pos += 16) {
                Instruction op;
                if (!fetch.Get(hdr + pos, op)) break;
                const uint32_t opc = op.Opcode(), alu = op.Alu(), form = op.Form();
                if (!function_limit && (opc == 0x94d || opc == 0x950) && op.BranchAlways()) break;
                const bool u_op = is_uniform_op(alu, opc);
                const bool imad_mov = is_imad_mov(op);
                const bool sign_lop3 = is_sign_bit_lop3(op);
                // Reject any shader that consumes a c[17][<0x40] word as an integer/bitfield operand.
                if (is_int_alu(alu) && !imad_mov && !sign_lop3 && opc != 0x882 && opc != 0xc82 &&
                    opc != 0xabb && opc != 0xab9 && opc != 0xb82 && opc != 0x582) {
                    const auto reg_hit = [&](uint32_t r, bool u) { return u ? has_ur(r) : has_r(r); };
                    if (!is_1arg_int(alu) && reg_hit(op.A(), u_op)) return false;
                    if (op.Reversed()) {
                        if (reg_hit(op.C(), u_op)) return false;
                    } else if (form == 1) {
                        if (reg_hit(op.B(), u_op)) return false;
                    } else if (form == 6) {
                        if (has_ur(op.U<32,6>())) return false;
                    }
                    if (!op.Reversed() && is_3arg_int(alu) && reg_hit(op.C(), u_op)) return false;
                }
                // Track global memory base pointer registers so NVN2 root-table 64-bit GPU VAs
                // loaded from c[0x18..0x1f] (resolved to bank 17) are never misclassified as
                // RenderAreaLayout blit floats.
                switch (opc) {
                case 0x981: case 0x381: case 0x980: case 0x380:
                    if (op.Bit<91>()) {
                        const uint32_t ur = op.B() & 63u;
                        if (ur != 63u) {
                            ur_used_ptr |= (1ull << ur);
                            if (has_ur_ptr(ur)) return false;
                        }
                    }
                    if (op.A() != 255u) {
                        r_used_ptr[op.A() >> 6] |= (1ull << (op.A() & 63u));
                        if (has_r_ptr(op.A())) return false;
                    }
                    break;
                case 0x986: case 0x386: case 0x985: case 0x385:
                case 0x9a8: case 0x3a8: case 0x3a9: case 0x98e:
                case 0xf8c: case 0x98c: case 0x38c: case 0x38d:
                    if (op.Bit<91>()) {
                        const uint32_t ur = op.C() & 63u;
                        if (ur != 63u) {
                            ur_used_ptr |= (1ull << ur);
                            if (has_ur_ptr(ur)) return false;
                        }
                    }
                    if (op.A() != 255u) {
                        r_used_ptr[op.A() >> 6] |= (1ull << (op.A() & 63u));
                        if (has_r_ptr(op.A())) return false;
                    }
                    break;
                default:
                    break;
                }
                bool tracked_write = false;
                if (is_alu_cbuf_op(opc, alu, form)) {
                    const bool is_ldc = (opc == 0xabb || opc == 0xab9 || opc == 0xb82 || opc == 0x582);
                    if (is_ldc) {
                        const bool u_ldc = (opc == 0xab9 || opc == 0xabb);
                        const bool indirect_bank = op.Bit<91>() && opc != 0xabb;
                        if (indirect_bank) {
                            const uint32_t ur = op.A() & 63u;
                            if (ur != 63u) {
                                ur_used_ptr |= (1ull << ur);
                                if (has_ur_ptr(ur)) return false;
                            }
                            continue;
                        }
                        const uint32_t mode = u_ldc ? 0u : op.U<78,2>();
                        uint32_t b = op.Bank(), off = op.Offset();
                        if (mode == 2) {
                            if (b <= 17 || b >= 24) return false;
                            continue;
                        }
                        ResolveBank(b, off);
                        if (b == 17) {
                            const bool dynamic_idx = !(u_ldc && opc == 0xab9) && op.A() != (u_ldc ? 63u : 255u);
                            if (dynamic_idx) return false;
                            const uint32_t off4 = off & ~3u;
                            if (!in_blit_block(off4)) return false;
                            reads_nonzero |= is_nonzero_word(off4);
                            if (off4 < 0x40u && op.U<73,3>() < 4u) return false;
                            if (op.U<73,3>() == 5 || op.U<73,3>() == 4) {
                                const bool is_wide_ldc = (op.U<73,3>() == 5);
                                if (is_wide_ldc) {
                                    if (!in_blit_block(off4 + 4u)) return false;
                                    reads_nonzero |= is_nonzero_word(off4 + 4u);
                                }
                                if (off4 < 0x40u) {
                                    if (u_ldc) {
                                        set_ur_ptr(op.D());
                                        if (is_wide_ldc) set_ur_ptr(op.D() + 1u);
                                    } else {
                                        set_r_ptr(op.D());
                                        if (is_wide_ldc) set_r_ptr(op.D() + 1u);
                                    }
                                }
                            }
                            if (off4 < 0x40u) {
                                if (u_ldc) set_ur(op.D());
                                else set_r(op.D());
                                tracked_write = true;
                            }
                            if (op.U<73,3>() == 5 && off4 + 4u < 0x40u) {
                                if (u_ldc) set_ur(op.D() + 1u);
                                else set_r(op.D() + 1u);
                            }
                        }
                    } else if (!op.Bit<91>()) {
                        uint32_t b = op.Bank(), off = op.Offset();
                        ResolveBank(b, off);
                        if (b == 17) {
                            const uint32_t off4 = off & ~3u;
                            if (!in_blit_block(off4)) return false;
                            reads_nonzero |= is_nonzero_word(off4);
                            if (alu == 0x028 || alu == 0x029 || alu == 0x02b || alu == 0x110 ||
                                ((alu & 0x7f) == 0x25 && opc != 0)) {
                                if (!in_blit_block(off4 + 4u)) return false;
                                reads_nonzero |= is_nonzero_word(off4 + 4u);
                            }
                            if (off4 < 0x40u) {
                                if (alu == 0x002 || imad_mov) {
                                    if (u_op) {
                                        set_ur(op.D());
                                        set_ur_ptr(op.D());
                                    } else {
                                        set_r(op.D());
                                        set_r_ptr(op.D());
                                    }
                                    tracked_write = true;
                                } else if (is_int_alu(alu) && !sign_lop3) {
                                    const bool smaa_dither =
                                        Stage() == ProgramStage::Fragment &&
                                        (alu == 0x010 || alu == 0x090) &&
                                        (off4 == 0x10u || off4 == 0x14u || off4 == 0x18u);
                                    if (!smaa_dither) return false;
                                }
                            }
                        }
                    }
                }
                if (tracked_write) continue;
                // Propagate or clear tracked c[17][<0x40] float registers on non-c17 writes.
                const bool uncond = (op.Guard() == 7u);
                const bool is_reg_mov = (alu == 0x002 && (form == 1 || form == 6)) ||
                                        ((opc == 0x882 || opc == 0xc82) && (form == 1 || form == 6));
                const bool is_sel = (alu == 0x007 || alu == 0x087);
                const bool is_addr_alu =
                    alu == 0x010 || alu == 0x090 || alu == 0x011 || alu == 0x091 ||
                    alu == 0x024 || alu == 0x025 || alu == 0x0a4 || alu == 0x0a5 ||
                    alu == 0x019 || alu == 0x099;
                if (is_reg_mov) {
                    const bool src_hit = (form == 6) ? has_ur(op.U<32,6>())
                                       : (u_op ? has_ur(op.B()) : has_r(op.B()));
                    const bool src_ptr = (form == 6) ? has_ur_ptr(op.U<32,6>())
                                       : (u_op ? has_ur_ptr(op.B()) : has_r_ptr(op.B()));
                    if (src_hit) { if (u_op) set_ur(op.D()); else set_r(op.D()); }
                    else if (uncond) { if (u_op) clr_ur(op.D()); else clr_r(op.D()); }
                    if (src_ptr) { if (u_op) set_ur_ptr(op.D()); else set_r_ptr(op.D()); }
                    else if (uncond) { if (u_op) clr_ur_ptr(op.D()); else clr_r_ptr(op.D()); }
                } else if (is_sel) {
                    const bool a_hit = u_op ? has_ur(op.A()) : has_r(op.A());
                    const bool b_hit = (form == 6) ? has_ur(op.U<32,6>())
                                     : (form == 1) ? (u_op ? has_ur(op.B()) : has_r(op.B()))
                                     : false;
                    const bool a_ptr = u_op ? has_ur_ptr(op.A()) : has_r_ptr(op.A());
                    const bool b_ptr = (form == 6) ? has_ur_ptr(op.U<32,6>())
                                     : (form == 1) ? (u_op ? has_ur_ptr(op.B()) : has_r_ptr(op.B()))
                                     : false;
                    if (a_hit || b_hit) { if (u_op) set_ur(op.D()); else set_r(op.D()); }
                    else if (uncond) { if (u_op) clr_ur(op.D()); else clr_r(op.D()); }
                    if (a_ptr || b_ptr) { if (u_op) set_ur_ptr(op.D()); else set_r_ptr(op.D()); }
                    else if (uncond) { if (u_op) clr_ur_ptr(op.D()); else clr_r_ptr(op.D()); }
                } else if (imad_mov && form != 3 && form != 5) {
                    const bool c_hit = !op.Reversed() ? (u_op ? has_ur(op.C()) : has_r(op.C()))
                                     : (form == 7) ? has_ur(op.U<32,6>()) : false;
                    const bool c_ptr = !op.Reversed() ? (u_op ? has_ur_ptr(op.C()) : has_r_ptr(op.C()))
                                     : (form == 7) ? has_ur_ptr(op.U<32,6>()) : false;
                    if (c_hit) { if (u_op) set_ur(op.D()); else set_r(op.D()); }
                    else if (uncond) { if (u_op) clr_ur(op.D()); else clr_r(op.D()); }
                    if (c_ptr) { if (u_op) set_ur_ptr(op.D()); else set_r_ptr(op.D()); }
                    else if (uncond) { if (u_op) clr_ur_ptr(op.D()); else clr_r_ptr(op.D()); }
                } else if (is_addr_alu) {
                    const bool a_ptr = u_op ? has_ur_ptr(op.A()) : has_r_ptr(op.A());
                    const bool b_ptr = (form == 1) ? (u_op ? has_ur_ptr(op.B()) : has_r_ptr(op.B()))
                                     : (form == 6) ? has_ur_ptr(op.U<32,6>()) : false;
                    const bool c_ptr = (is_3arg_int(alu) && !op.Reversed())
                                           ? (u_op ? has_ur_ptr(op.C()) : has_r_ptr(op.C()))
                                           : (form == 7 ? has_ur_ptr(op.U<32,6>()) : false);
                    const bool wide_addr = (alu == 0x025 || alu == 0x0a5);
                    if (a_ptr || b_ptr || c_ptr) {
                        if (u_op) {
                            set_ur_ptr(op.D());
                            if (wide_addr) set_ur_ptr(op.D() + 1u);
                        } else {
                            set_r_ptr(op.D());
                            if (wide_addr) set_r_ptr(op.D() + 1u);
                        }
                    } else if (uncond) {
                        if (u_op) {
                            clr_ur_ptr(op.D());
                            if (wide_addr) clr_ur_ptr(op.D() + 1u);
                        } else {
                            clr_r_ptr(op.D());
                            if (wide_addr) clr_r_ptr(op.D() + 1u);
                        }
                    }
                    if (uncond) {
                        if (u_op) {
                            clr_ur(op.D());
                            if (wide_addr) clr_ur(op.D() + 1u);
                        } else {
                            clr_r(op.D());
                            if (wide_addr) clr_r(op.D() + 1u);
                        }
                    }
                } else if (uncond && !is_no_dst_op(opc, alu)) {
                    if (u_op) { clr_ur(op.D()); clr_ur_ptr(op.D()); }
                    else { clr_r(op.D()); clr_r_ptr(op.D()); }
                    const bool is_wide_dst = ((opc == 0xabb || opc == 0xab9 || opc == 0xb82 || opc == 0x582) &&
                                              op.U<73,3>() == 5u) ||
                                             ((opc == 0x981 || opc == 0x381 || opc == 0x980 || opc == 0x380) &&
                                              op.U<73,3>() >= 5u) ||
                                             alu == 0x025 || alu == 0x0a5;
                    if (is_wide_dst) {
                        if (u_op) { clr_ur(op.D() + 1u); clr_ur_ptr(op.D() + 1u); }
                        else { clr_r(op.D() + 1u); clr_r_ptr(op.D() + 1u); }
                    }
                }
            }
            if ((ur_c17_ptr & ur_used_ptr) != 0ull) return false;
            for (int ri = 0; ri < 4; ++ri) {
                if ((r_c17_ptr[ri] & r_used_ptr[ri]) != 0ull) return false;
            }
            return reads_nonzero;
        };
        if (is_blit_shader()) {
            const uint32_t eff = (relative ? (offset + m.Bits(relative)) & 65535u : offset) & ~3u;
            if (Stage() == ProgramStage::Fragment &&
                (ins.Alu() == 0x010 || ins.Alu() == 0x090) &&
                (eff == 0x10u || eff == 0x14u || eff == 0x18u)) {
                return {zero};
            }
            auto area_dim = [&](unsigned idx) {
                out.uses_render_area = true;
                return ToF(PushWord(idx));
            };
            switch (eff) {
            case 0x00u: case 0x10u: return {ToU(m.Binary(Op::OpFDiv,m.Real(1.0f),area_dim(0)))};
            case 0x04u: case 0x14u: return {ToU(m.Binary(Op::OpFDiv,m.Real(1.0f),area_dim(1)))};
            case 0x08u: out.uses_render_area = true; return {PushWord(0)};
            case 0x0cu: out.uses_render_area = true; return {PushWord(1)};
            case 0x18u: case 0x1cu: case 0x38u: case 0x3cu: return {K(0x3f800000u)};
            case 0x58u: return {m.Expr(m.U32,Op::OpConvertFToU,m.Binary(Op::OpFSub,area_dim(0),m.Real(1.0f)))};
            case 0x5cu: return {m.Expr(m.U32,Op::OpConvertFToU,m.Binary(Op::OpFSub,area_dim(1),m.Real(1.0f)))};
            default: return {zero};
            }
        }
    }
    if (bank >= uniforms.size() || offset >= 65536) {
        Reject("constant range");
        return {zero};
    }
    auto& var = uniforms[bank];
    if (!var) {
        var = m.Variable(Storage::Uniform,m.Buffer(m.Vector(m.U32,4),4096,16));
        Resource u{};
        u.var = var;
        u.spec.cbuf_index = bank;
        bindings.push_back(u);
    }
    const bool dynamic = relative && !m.Known(relative);
    if (!dynamic && relative) offset = (offset + m.Bits(relative)) & 65535;

    const unsigned key = (bank<<16) | (offset & ~3u);
    const size_t base_slot = ((key >> 2) ^ (bank * 37u)) & (uniform_words.size() - 1u);
    if (!dynamic) {
        for (size_t probe = 0; probe < 4u; ++probe) {
            const auto& c = uniform_words[(base_slot + probe) & (uniform_words.size() - 1u)];
            if (c.value && c.key == key && m.Dominates(c.label))
                return {c.value, key};
        }
    }
    Id vector = K(offset >> 4), lane = K((offset >> 2) & 3);
    if (dynamic) {
        const auto pos = And(Plus(K(offset),relative),K(65535));
        vector = Shr(pos,K(4));
        lane = And(Shr(pos,K(2)),K(3));
    }
    if (!dynamic && hoist && !m.InHelperFunction()) {
        const Id load = m.HoistUboLoad(var, zero, vector, lane);
        constant_ranges.push_back({load, bank, (offset & ~15u) + 16u, key});
        size_t dst = base_slot;
        for (size_t probe = 0; probe < 4u; ++probe) {
            const size_t idx = (base_slot + probe) & (uniform_words.size() - 1u);
            if (!uniform_words[idx].value || uniform_words[idx].label != m.Entry) {
                dst = idx;
                break;
            }
        }
        uniform_words[dst] = {m.Entry, load, key};
        return {load, key};
    }
    const Id ptr = m.Access(Storage::Uniform,m.U32,var,zero,vector,lane);
    const Id load = m.Expr(m.U32,Op::OpLoad,ptr);
    constant_ranges.push_back({load,bank,dynamic ? 65536u : (offset&~15u)+16u,
                               dynamic ? Value::None : key});
    if (dynamic) dyn_ubo_loads_.push_back({load, bank, offset, relative});
    if (!dynamic) uniform_words[base_slot] = {m.current,load,key};
    return {load,dynamic ? Value::None : key};
}

Value Translation::ConstantDescriptor(Value handle, unsigned offset, Id relative) {
    if (!handle.Tagged()) {
        Reject("unresolved constant descriptor (untagged)");
        return {zero};
    }
    if (handle.source & Choice) {
        std::function<Value(uint32_t, Id)> emit_choice = [&](uint32_t source, Id cond_guard) -> Value {
            if (source & Choice) {
                if (++path_count > 32) { Reject("descriptor selection depth"); return {zero}; }
                const auto choice = base_choices[source & ~Choice];
                const Id guard_yes = Combine(cond_guard, 0, choice.condition);
                const Id guard_no = Combine(cond_guard, 0, Inv(choice.condition));
                const bool yes_ok = !GuardImpossible(m, guard_yes);
                const bool no_ok = !GuardImpossible(m, guard_no);
                if (!yes_ok && !no_ok) return {zero};
                if (yes_ok && !no_ok) return emit_choice(choice.yes, guard_yes);
                if (!yes_ok && no_ok) return emit_choice(choice.no, guard_no);
                const Id yes_lbl = m.Fresh(), no_lbl = m.Fresh(), join = m.Fresh();
                m.DomPush(m.current);
                const size_t arm_mark = m.DomMark();
                m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
                m.Emit(Op::OpBranchConditional, choice.condition, yes_lbl, no_lbl);
                m.Emit(Op::OpLabel, yes_lbl);
                m.DomPush(yes_lbl);
                const Value yes_res = emit_choice(choice.yes, guard_yes);
                m.DomPop(arm_mark);
                if (Failed()) return {zero};
                const Id yes_tail = m.current;
                m.Emit(Op::OpBranch, join);
                m.Emit(Op::OpLabel, no_lbl);
                m.DomPush(no_lbl);
                const Value no_res = emit_choice(choice.no, guard_no);
                m.DomPop(arm_mark);
                if (Failed()) return {zero};
                const Id no_tail = m.current;
                m.Emit(Op::OpBranch, join);
                m.Emit(Op::OpLabel, join);
                m.DomPush(join);
                const Id yid = yes_res.id ? yes_res.id : zero;
                const Id nid = no_res.id ? no_res.id : zero;
                const Id merged = (yid == nid) ? yid : m.Expr(m.U32, Op::OpPhi, yid, yes_tail, nid, no_tail);
                return {merged, SelectBase(choice.condition, yes_res, no_res)};
            }
            if (source == Value::None) {
                Reject("unresolved constant descriptor (untagged)");
                return {zero};
            }
            if (source & (Indirect | FixedVa)) {
                Reject("unresolved constant descriptor (indirect)");
                return {zero};
            }
            const Id first = Shl(handle.id, K(4));
            const uint32_t skey = (source & CbufTablePtr) ? (source | Table) : (source | Packed);
            const Id ptr = StorageWord(skey, Plus(first, Plus(relative, K(offset))),
                                       false, int32_t(offset));
            if (Failed()) return {zero};
            return {m.Expr(m.U32, Op::OpLoad, ptr)};
        };
        return emit_choice(handle.source, guard);
    }
    if (handle.source & (Indirect | FixedVa)) {
        Reject("unresolved constant descriptor (indirect)");
        return {zero};
    }
    const Id first=Shl(handle.id,K(4));
    const uint32_t skey = (handle.source & CbufTablePtr) ? (handle.source | Table) : (handle.source | Packed);
    const Id ptr=StorageWord(skey,Plus(first,Plus(relative,K(offset))),
                             false,int32_t(offset));
    if (Failed()) return {zero};
    return {m.Expr(m.U32,Op::OpLoad,ptr)};
}

// LDC.IS uses two independent 16-bit fields. Carry out of the low
// address never changes the constant bank selected by the high half.
Value Translation::Segmented(unsigned bank,unsigned offset,Id index) {
    const Id slot=Plus(K(bank),Shr(index,K(16)));
    const Id pos=And(index,K(65535));
    if (m.Known(slot)) return Ubo(m.Bits(slot),offset,pos);

    // Use structured branches so a missing or out-of-range buffer in an
    // untaken case never causes a read. Stage 1 supplies 17 regular banks.
    const Id join=m.Fresh(), fallback=m.Fresh();
    Id cases[34]{}, pairs[36]{};
    for (unsigned i=0;i<17;++i) {
        cases[2*i]=i;
        cases[2*i+1]=m.Fresh();
    }
    m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
    m.Switch(slot,fallback,cases);
    for (unsigned i=0;i<17;++i) {
        pairs[2*i+1]=cases[2*i+1];
        m.Emit(Op::OpLabel,pairs[2*i+1]);
        pairs[2*i]=Ubo(i,offset,pos,false).id;
        m.Emit(Op::OpBranch,join);
    }
    m.Emit(Op::OpLabel,fallback);
    const Id table_base=Shl(And(slot,K(7)),K(8));
    const Id relative=And(Plus(K(offset),pos),K(255));
    const Id root=Ubo(17,0,Plus(table_base,relative),false).id;
    const Id valid=m.Compare(Op::OpULessThan,Minus(slot,K(24)),K(8));
    pairs[34]=m.Select(valid,root,zero);
    pairs[35]=fallback;
    m.Emit(Op::OpBranch,join);
    m.Emit(Op::OpLabel,join);
    return {m.Phi(m.U32,pairs)};
}

void Translation::LoadConstant() {
    const bool indirect_bank=ins.Bit<91>() && ins.Opcode()!=0xabb;
    const auto mode=uniform ? 0u : ins.U<78,2>();
    if (mode!=0 && mode!=2) { Reject("constant addressing mode"); return; }
    auto bank = ins.Bank(), offset = ins.Offset();
    if (!indirect_bank && !mode) ResolveBank(bank,offset);
    const auto kind = ins.U<73,3>();
    const Id index = uniform && ins.Opcode() == 0xab9 ? zero :
                     Read(indirect_bank ? ins.C() : ins.A(),uniform).id;
    const Value handle=indirect_bank ? Read(ins.A(),true) : Value{};
    if (kind > 5) { Reject("constant load type"); return; }
    const unsigned n = kind == 5 ? 2 : 1;
    for (unsigned j = 0; j < n; ++j) {
        Value v=indirect_bank ? ConstantDescriptor(handle,offset+j*4,index) :
                mode==2 ? Segmented(bank,offset+j*4,index) : Ubo(bank,offset+j*4,index);
        if (!indirect_bank && !mode && !j && (kind == 4 || kind == 5) && !m.Known(index))
            v.source = ConstantBase(index,bank,offset);
        if (kind < 4) {
            const Id pos = Shl(And(Plus(K(offset),index),K(kind >= 2 ? 2 : 3)),K(3));
            v = {m.Expr(m.U32,kind & 1 ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                        v.id,pos,K(kind >= 2 ? 16 : 8))};
        }
        Write(ins.D()+j,v,uniform);
    }
}

void Translation::FinishResources() {
    const auto fc = native_cache::GetHostFloatControls();
    m.Extension("SPV_KHR_float_controls");
    m.Require(Capability::SignedZeroInfNanPreserve);
    m.Execution(Mode::SignedZeroInfNanPreserve,32);
    if (hw_ftz_f32_) {
        m.Require(Capability::DenormFlushToZero);
        m.Execution(Mode::DenormFlushToZero,32);
    }
    if (uses_f16) {
        m.Require(Capability::DenormPreserve);
        m.Execution(Mode::DenormPreserve,16);
        m.Execution(Mode::SignedZeroInfNanPreserve,16);
        if (m.HasF64() && fc.fp16_shared_with_fp64) {
            m.Execution(Mode::DenormPreserve,64);
        }
    }
    if (bindings.size() > 256) { Reject("descriptor capacity"); return; }
    for (auto& res : bindings) {
        auto& b = res.spec;
        if (b.handle_program == UINT32_MAX) continue;
        uint32_t anchor = Value::None;
        const uint32_t hp = HandleProgram(b.handle_program,anchor);
        if (hp == UINT32_MAX) {
            if (b.type == 1 && b.indirect_offset == kHandleProgramSsboIndirectOffset &&
                res.fallback_indirect_offset != UINT32_MAX) {
                b.indirect_offset = res.fallback_indirect_offset;
                b.handle_program = UINT32_MAX;
                continue;
            }
            Reject(b.type == 1 ? "unresolved GPU address" : "nonuniform image address");
            return;
        }
        b.handle_program = hp;
        b.cbuf_index = anchor >> 16;
        b.cbuf_offset = anchor & 65535u;
    }
    m.Prune();
    for (auto x : constant_ranges) {
        if (!m.Live(x.load)) continue;
        auto& n = out.cbuf_used_sizes[x.bank];
        n = std::max(n,x.end);
    }
    std::erase_if(bindings,[&](Resource& res) {
        if (res.var && !m.Live(res.var)) { m.DropVariable(res.var); res.var = 0; }
        if (res.wide_alias && !m.Live(res.wide_alias)) { m.DropVariable(res.wide_alias); res.wide_alias = 0; }
        if (res.u16_alias && !m.Live(res.u16_alias)) { m.DropVariable(res.u16_alias); res.u16_alias = 0; }
        if (res.u8_alias && !m.Live(res.u8_alias)) { m.DropVariable(res.u8_alias); res.u8_alias = 0; }
        return !res.var && !res.wide_alias && !res.u16_alias && !res.u8_alias;
    });
    out.ssbo_count = 0;
    std::sort(bindings.begin(),bindings.end(),[](const auto& a, const auto& b) {
        constexpr unsigned priority[]{0,1,4,5,2,3};
        if (a.spec.type != b.spec.type) return priority[a.spec.type] < priority[b.spec.type];
        if (a.table_index != b.table_index) return a.table_index < b.table_index;
        if (a.spec.cbuf_index != b.spec.cbuf_index) return a.spec.cbuf_index < b.spec.cbuf_index;
        if (a.spec.cbuf_offset != b.spec.cbuf_offset) return a.spec.cbuf_offset < b.spec.cbuf_offset;
        return a.spec.indirect_offset < b.spec.indirect_offset;
    });
    out.bindings.reserve(bindings.size());
    for (auto& res : bindings) {
        auto& b = res.spec;
        b.binding = io.link.first_binding + Word(out.bindings.size());
        b.stage_mask = io.StageMask(Stage());
        if (res.var) m.Binding(res.var,io.link.set,b.binding);
        if (res.wide_alias) m.Binding(res.wide_alias,io.link.set,b.binding);
        if (res.u16_alias) m.Binding(res.u16_alias,io.link.set,b.binding);
        if (res.u8_alias) m.Binding(res.u8_alias,io.link.set,b.binding);
        if (b.type == 1) {
            const Id vars[4]{res.var,res.wide_alias,res.u16_alias,res.u8_alias};
            unsigned live_cnt = 0;
            for (Id v : vars) if (v) ++live_cnt;
            const bool need_coherent = has_device_barrier || res.is_coherent || res.is_atomic;
            for (unsigned vi = 0; vi < 4; ++vi) {
                const Id v = vars[vi];
                if (!v) continue;
                if (live_cnt >= 2u) m.Decorate(v,Decoration::Aliased);
                if (need_coherent && (has_device_barrier || res.is_coherent || vi < 2u)) {
                    m.Decorate(v,Decoration::Coherent);
                }
                if (!b.is_written && !need_coherent) {
                    m.Decorate(v,Decoration::NonWritable);
                }
            }
        } else if ((b.type == 3 || b.type == 5) && res.var) {
            // Defer storage-image Coherent so pure write-only (SUST) and read-only (SULD)
            // surfaces keep L0/L1 caching; preserve Coherent for read-write, atomic, or GPU/SYS barriers.
            if ((b.is_read && b.is_written) || res.is_atomic || has_device_barrier) {
                m.Decorate(res.var,Decoration::Coherent);
            }
        }
        if (!IsFixedGpuVaBinding(b) && !IsBdaSpanTableBinding(b)) out.cbuf_mask |= 1u << b.cbuf_index;
        if (b.handle_program != UINT32_MAX) {
            if (!descriptor::ScanPlan(out.handle_programs[b.handle_program],&out.cbuf_mask,
                          &out.cbuf_used_sizes[0],nullptr)) {
                Reject("corrupt descriptor recipe"); return;
            }
        } else if (b.type != 0 && !IsFixedGpuVaBinding(b) && !IsBdaSpanTableBinding(b)) {
            auto& n = out.cbuf_used_sizes[b.cbuf_index];
            if (IsBindlessCbufTableBinding(b) && b.cbuf_offset == kBindlessCbufSelfTableOffset)
                n = 65536u;
            else n = std::max(n,b.cbuf_offset+DescriptorBindingCbufSpanBytes(b));
        }
        if (b.has_secondary) {
            out.cbuf_mask |= 1u << b.sec_cbuf_index;
            auto& n = out.cbuf_used_sizes[b.sec_cbuf_index];
            n = std::max(n,b.sec_cbuf_offset+4u);
        }
        if (b.type == 2) ++out.texture_count;
        if (b.type == 3) ++out.image_count;
        if (b.type == 1) {
            ++out.ssbo_count;
            if (b.indirect_offset == UINT32_MAX && !IsFixedGpuVaBinding(b)) {
                out.mapped_ssbo_slots.push_back({uint16_t(b.cbuf_index),b.cbuf_offset,b.indirect_offset});
                out.mapped_ssbo_keys.push_back((uint64_t(b.cbuf_index) << 32) | b.cbuf_offset);
            }
        }
        out.bindings.push_back(b);
    }
    if (Stage() == ProgramStage::Vertex && ptr_list_fill_.word_mask != 0u) {
        const bool any_other_write = std::any_of(out.bindings.begin(),out.bindings.end(),[](const auto& b) {
            return (b.type == 1 || b.type == 3 || b.type == 5) && b.is_written;
        });
        if (!ptr_list_fill_.disqualified && !any_other_write &&
            ptr_list_fill_.source != Value::None &&
            ((ptr_list_fill_.word_mask + 1u) & ptr_list_fill_.word_mask) == 0u) {
            const uint32_t nwords = uint32_t(std::popcount(ptr_list_fill_.word_mask));
            out.ptr_list_fill.valid = true;
            out.ptr_list_fill.cbuf_index = ptr_list_fill_.source >> 16;
            out.ptr_list_fill.cbuf_offset = ptr_list_fill_.source & 65535u;
            out.ptr_list_fill.stride = 8u;
            out.ptr_list_fill.word_count = nwords;
            for (uint32_t w = 0; w < nwords; ++w) out.ptr_list_fill.words[w] = ptr_list_fill_.words[w];
            out.cbuf_mask |= 1u << out.ptr_list_fill.cbuf_index;
            auto& n = out.cbuf_used_sizes[out.ptr_list_fill.cbuf_index];
            n = std::max(n,out.ptr_list_fill.cbuf_offset + 16u);
        } else {
            Reject("unresolved GPU address");
            return;
        }
    }
    if (Stage() == ProgramStage::Compute) {
        DetectBatchTransfer();
        MarkBareComputeSsboBindings(out.bindings);
    }
}

namespace {

struct CodeView {
    const Module& m;
    std::span<const uint32_t> words;
    std::vector<uint32_t> def_at;

    Op OpOf(Id id) const {
        if (id >= def_at.size() || def_at[id] == UINT32_MAX) return Op::OpNop;
        return static_cast<Op>(words[def_at[id]] & 0xFFFFu);
    }
    std::span<const uint32_t> InOf(Id id) const {
        if (id >= def_at.size() || def_at[id] == UINT32_MAX) return {};
        const uint32_t pos = def_at[id];
        const uint32_t wc = words[pos] >> 16;
        if (wc <= 3u) return {};
        return words.subspan(pos + 3u, wc - 3u);
    }
    bool Known(Id id) const { return m.Known(id); }
    uint32_t Bits(Id id) const { return m.Bits(id); }
};

bool MatchWgOffset(const CodeView& cv, Id id, const std::vector<Id>& wg_x_ids,
                   uint32_t& out_stride, uint32_t& out_bias, bool& out_scaled, int depth = 0) {
    if (!id || depth > 8) return false;
    auto is_wg_x = [&](Id x) {
        return std::find(wg_x_ids.begin(), wg_x_ids.end(), x) != wg_x_ids.end();
    };
    if (is_wg_x(id)) {
        out_stride = 1u;
        out_bias = 0u;
        out_scaled = false;
        return true;
    }
    const Op op = cv.OpOf(id);
    const auto in = cv.InOf(id);
    if (op == Op::OpIAdd && in.size() == 2) {
        uint32_t s = 0, b = 0; bool sc = false;
        if (cv.Known(in[1]) && MatchWgOffset(cv, in[0], wg_x_ids, s, b, sc, depth + 1) && !sc) {
            out_stride = 1u;
            out_bias = b + (0u - cv.Bits(in[1]));
            out_scaled = false;
            return true;
        }
        if (cv.Known(in[0]) && MatchWgOffset(cv, in[1], wg_x_ids, s, b, sc, depth + 1) && !sc) {
            out_stride = 1u;
            out_bias = b + (0u - cv.Bits(in[0]));
            out_scaled = false;
            return true;
        }
        return false;
    }
    if (op == Op::OpISub && in.size() == 2) {
        uint32_t s = 0, b = 0; bool sc = false;
        if (cv.Known(in[1]) && MatchWgOffset(cv, in[0], wg_x_ids, s, b, sc, depth + 1) && !sc) {
            out_stride = 1u;
            out_bias = b + cv.Bits(in[1]);
            out_scaled = false;
            return true;
        }
        return false;
    }
    if (op == Op::OpIMul && in.size() == 2) {
        uint32_t s = 0, b = 0; bool sc = false;
        if (cv.Known(in[1]) && MatchWgOffset(cv, in[0], wg_x_ids, s, b, sc, depth + 1) && !sc) {
            out_stride = cv.Bits(in[1]);
            out_bias = b;
            out_scaled = true;
            return true;
        }
        if (cv.Known(in[0]) && MatchWgOffset(cv, in[1], wg_x_ids, s, b, sc, depth + 1) && !sc) {
            out_stride = cv.Bits(in[0]);
            out_bias = b;
            out_scaled = true;
            return true;
        }
        return false;
    }
    if (op == Op::OpShiftLeftLogical && in.size() == 2 && cv.Known(in[1]) && cv.Bits(in[1]) < 8u) {
        uint32_t s = 0, b = 0; bool sc = false;
        if (MatchWgOffset(cv, in[0], wg_x_ids, s, b, sc, depth + 1) && !sc) {
            out_stride = 1u << cv.Bits(in[1]);
            out_bias = b;
            out_scaled = true;
            return true;
        }
        return false;
    }
    if (op == Op::OpSelect && in.size() == 3) {
        uint32_t s1 = 0, b1 = 0, s2 = 0, b2 = 0;
        bool sc1 = false, sc2 = false;
        const bool m1 = MatchWgOffset(cv, in[1], wg_x_ids, s1, b1, sc1, depth + 1);
        const bool m2 = MatchWgOffset(cv, in[2], wg_x_ids, s2, b2, sc2, depth + 1);
        const bool z1 = cv.Known(in[1]) && cv.Bits(in[1]) == 0u;
        const bool z2 = cv.Known(in[2]) && cv.Bits(in[2]) == 0u;
        if (m1 && sc1 && (z2 || (m2 && !sc2))) {
            out_stride = s1; out_bias = b1; out_scaled = true; return true;
        }
        if (m2 && sc2 && (z1 || (m1 && !sc1))) {
            out_stride = s2; out_bias = b2; out_scaled = true; return true;
        }
        if (m1 && !sc1 && m2 && !sc2 && b1 != b2) {
            out_stride = 1u; out_bias = (b1 > b2) ? b1 : b2; out_scaled = false; return true;
        }
        if (m1 && !sc1 && z2) {
            out_stride = 1u; out_bias = b1; out_scaled = false; return true;
        }
        if (m2 && !sc2 && z1) {
            out_stride = 1u; out_bias = b2; out_scaled = false; return true;
        }
    }
    return false;
}

bool IsLidXDerived(const CodeView& cv, Id id, const std::vector<Id>& lid_x_ids, int depth = 0) {
    if (!id || depth > 4) return false;
    if (std::find(lid_x_ids.begin(), lid_x_ids.end(), id) != lid_x_ids.end()) return true;
    const Op op = cv.OpOf(id);
    const auto in = cv.InOf(id);
    if ((op == Op::OpIAdd || op == Op::OpISub) && in.size() == 2) {
        if (cv.Known(in[1])) return IsLidXDerived(cv, in[0], lid_x_ids, depth + 1);
        if (op == Op::OpIAdd && cv.Known(in[0])) return IsLidXDerived(cv, in[1], lid_x_ids, depth + 1);
    }
    return false;
}

} // namespace

void Translation::DetectBatchTransfer() {
    if (Stage() != ProgramStage::Compute || Failed() || dyn_ubo_loads_.empty()) return;
    constexpr uint32_t kDefaultWg[3]{64u, 1u, 1u};
    const uint32_t* wg = input_.env ? input_.env->workgroup_size : kDefaultWg;
    if (wg[0] == 0u || wg[1] != 1u || wg[2] != 1u) return;
    if (shared || local || has_device_barrier || out.uses_hmma || out.uses_bindless_tic_heap ||
        out.texture_count != 0u || out.image_count != 0u) return;
    const Id wg_var = builtins[Word(spv::BuiltIn::WorkgroupId)];
    const Id lid_var = builtins[Word(spv::BuiltIn::LocalInvocationId)];
    if (!wg_var || !lid_var) return;

    // Require 1..2 written/read bindless-table SSBOs (self-table offset) and only matching UBOs.
    std::vector<Id> table_ssbo_vars;
    std::vector<uint32_t> table_cbufs;
    bool any_written_ssbo = false;
    for (const auto& res : bindings) {
        const auto& b = res.spec;
        if (b.type == 1u) {
            if (!IsBindlessCbufTableBinding(b) || b.cbuf_offset != kBindlessCbufSelfTableOffset ||
                res.is_atomic || !res.var || res.wide_alias || res.u16_alias || res.u8_alias) return;
            if (b.cbuf_index >= 8u) return;
            table_ssbo_vars.push_back(res.var);
            table_cbufs.push_back(b.cbuf_index);
            if (b.is_written) any_written_ssbo = true;
        } else if (b.type != 0u) {
            return;
        }
    }
    if (table_ssbo_vars.empty() || table_ssbo_vars.size() > 2u || !any_written_ssbo) return;
    for (const auto& res : bindings) {
        if (res.spec.type == 0u &&
            std::find(table_cbufs.begin(), table_cbufs.end(), res.spec.cbuf_index) == table_cbufs.end()) {
            return;
        }
    }

    auto is_table_var = [&](Id v) {
        return std::find(table_ssbo_vars.begin(), table_ssbo_vars.end(), v) != table_ssbo_vars.end();
    };

    const size_t bound = m.IdBound();
    if (bound < 4u) return;
    std::vector<Id> wg_loads;
    std::vector<Id> lid_loads;
    if (Id wl = builtin_loads_[Word(spv::BuiltIn::WorkgroupId)]) wg_loads.push_back(wl);
    if (Id ll = builtin_loads_[Word(spv::BuiltIn::LocalInvocationId)]) lid_loads.push_back(ll);

    struct SsboAccess { Id ptr; Id val_or_load; };
    std::vector<SsboAccess> ssbo_stores;
    std::vector<SsboAccess> ssbo_loads;
    std::vector<Id> ssbo_load_ids;
    std::vector<Id> ptr_to_var(bound, 0u);
    std::vector<Id> block_cond(bound, 0u);
    std::vector<uint8_t> block_cond_val(bound, 0u); // 1=true, 0=false
    std::vector<uint8_t> block_is_branch_target(bound, 0u);
    struct OpRec { Op op; Id res; uint32_t woff; uint32_t wc; };
    std::vector<OpRec> phi_ops, select_ops, cmp_ops, and_ops;
    std::vector<Id> wg_x_ids, lid_x_ids;

    const auto words = m.CodeWords();
    CodeView cv{m, words, std::vector<uint32_t>(bound, UINT32_MAX)};
    auto reject_op = [](Op op) {
        switch (op) {
        case Op::OpFAdd: case Op::OpFSub: case Op::OpFMul: case Op::OpFDiv: case Op::OpFRem: case Op::OpFMod:
        case Op::OpFNegate: case Op::OpConvertFToU: case Op::OpConvertFToS:
        case Op::OpConvertSToF: case Op::OpConvertUToF:
        case Op::OpFOrdEqual: case Op::OpFUnordEqual: case Op::OpFOrdNotEqual: case Op::OpFUnordNotEqual:
        case Op::OpFOrdLessThan: case Op::OpFUnordLessThan: case Op::OpFOrdGreaterThan: case Op::OpFUnordGreaterThan:
        case Op::OpFOrdLessThanEqual: case Op::OpFUnordLessThanEqual:
        case Op::OpFOrdGreaterThanEqual: case Op::OpFUnordGreaterThanEqual:
        case Op::OpAtomicLoad: case Op::OpAtomicStore: case Op::OpAtomicExchange:
        case Op::OpAtomicCompareExchange: case Op::OpAtomicIIncrement: case Op::OpAtomicIDecrement:
        case Op::OpAtomicIAdd: case Op::OpAtomicISub: case Op::OpAtomicSMin: case Op::OpAtomicUMin:
        case Op::OpAtomicSMax: case Op::OpAtomicUMax: case Op::OpAtomicAnd: case Op::OpAtomicOr: case Op::OpAtomicXor:
        case Op::OpImageRead: case Op::OpImageWrite: case Op::OpImageFetch:
        case Op::OpImageSampleImplicitLod: case Op::OpImageSampleExplicitLod:
        case Op::OpControlBarrier: case Op::OpMemoryBarrier:
        case Op::OpSDiv: case Op::OpUDiv: case Op::OpSRem: case Op::OpUMod:
        case Op::OpExtInst:
            return true;
        default:
            return false;
        }
    };

    for (size_t i = 0; i < words.size(); ) {
        const uint32_t wc = words[i] >> 16;
        if (wc == 0u || i + wc > words.size()) return;
        const Op op = static_cast<Op>(words[i] & 0xFFFFu);
        if (reject_op(op)) return;
        if (wc >= 3u && op != Op::OpStore && op != Op::OpBranchConditional &&
            op != Op::OpSelectionMerge && op != Op::OpLoopMerge) {
            const Id res_id = words[i + 2];
            if (res_id < bound) cv.def_at[res_id] = static_cast<uint32_t>(i);
        }
        if (op == Op::OpLoad && wc >= 4u) {
            const Id res = words[i + 2], ptr = words[i + 3];
            if (ptr == wg_var) wg_loads.push_back(res);
            else if (ptr == lid_var) lid_loads.push_back(res);
            else if (ptr < bound && ptr_to_var[ptr] != 0u) {
                ssbo_loads.push_back({ptr, res});
                ssbo_load_ids.push_back(res);
            }
        } else if (op == Op::OpAccessChain && wc >= 4u) {
            const Id res = words[i + 2], base = words[i + 3];
            if (res < bound && is_table_var(base)) ptr_to_var[res] = base;
        } else if (op == Op::OpStore && wc >= 3u) {
            const Id ptr = words[i + 1], val = words[i + 2];
            if (ptr < bound && ptr_to_var[ptr] != 0u) ssbo_stores.push_back({ptr, val});
        } else if (op == Op::OpBranchConditional && wc >= 4u) {
            const Id cond = words[i + 1], t_lbl = words[i + 2], e_lbl = words[i + 3];
            if (t_lbl < bound && block_cond[t_lbl] == 0u) {
                block_cond[t_lbl] = cond; block_cond_val[t_lbl] = 1u;
            }
            if (e_lbl < bound && block_cond[e_lbl] == 0u) {
                block_cond[e_lbl] = cond; block_cond_val[e_lbl] = 0u;
            }
            if (e_lbl < bound) block_is_branch_target[e_lbl] = 1u;
            if (t_lbl < bound) block_is_branch_target[t_lbl] = 1u;
        } else if (op == Op::OpCompositeExtract && wc >= 5u) {
            const Id res = words[i + 2], comp = words[i + 3];
            const uint32_t idx = words[i + 4];
            if (std::find(wg_loads.begin(), wg_loads.end(), comp) != wg_loads.end()) {
                if (idx != 0u) return;
                wg_x_ids.push_back(res);
            } else if (std::find(lid_loads.begin(), lid_loads.end(), comp) != lid_loads.end()) {
                if (idx != 0u) return;
                lid_x_ids.push_back(res);
            }
        } else if (op == Op::OpPhi && wc >= 5u) {
            phi_ops.push_back({op, words[i + 2], uint32_t(i), wc});
        } else if (op == Op::OpSelect && wc >= 6u) {
            select_ops.push_back({op, words[i + 2], uint32_t(i), wc});
        } else if ((op == Op::OpULessThan || op == Op::OpUGreaterThan ||
                    op == Op::OpULessThanEqual || op == Op::OpUGreaterThanEqual) && wc >= 5u) {
            cmp_ops.push_back({op, words[i + 2], uint32_t(i), wc});
        } else if ((op == Op::OpBitwiseAnd || op == Op::OpBitFieldUExtract) && wc >= 5u) {
            and_ops.push_back({op, words[i + 2], uint32_t(i), wc});
        }
        i += wc;
    }
    if (wg_x_ids.empty() || lid_x_ids.empty() || ssbo_stores.empty()) return;

    // Step 3: Match all live dynamic UBO loads to workgroup-indexed descriptor table reads.
    uint32_t base_cbuf = 0xFFu, ovf_cbuf = 0xFFu, bt_stride = 0u, ovf_wg = 0u;
    std::vector<uint8_t> field_of(bound, 0xFFu);
    size_t matched_loads = 0u;
    for (const auto& d : dyn_ubo_loads_) {
        if (!d.load || d.load >= bound || !m.Live(d.load)) continue;
        uint32_t stride = 0u, bias = 0u;
        bool scaled = false;
        if (!MatchWgOffset(cv, d.relative, wg_x_ids, stride, bias, scaled) || !scaled) return;
        if (stride != 24u && stride != 32u && stride != 48u && stride != 64u) return;
        if (d.offset >= stride || (d.offset & 3u) != 0u || d.bank >= 8u) return;
        if (bias == 0u) {
            if (base_cbuf == 0xFFu) { base_cbuf = d.bank; bt_stride = stride; }
            else if (base_cbuf != d.bank || bt_stride != stride) return;
        } else {
            if (uint64_t(bias) * stride != 65536ull) return;
            if (ovf_cbuf == 0xFFu) { ovf_cbuf = d.bank; ovf_wg = bias; }
            else if (ovf_cbuf != d.bank || ovf_wg != bias) return;
            if (bt_stride == 0u) bt_stride = stride;
            else if (bt_stride != stride) return;
        }
        field_of[d.load] = static_cast<uint8_t>(d.offset);
        ++matched_loads;
    }
    if (matched_loads == 0u || base_cbuf == 0xFFu || bt_stride < 24u) return;
    if (ovf_cbuf != 0xFFu && ovf_cbuf == base_cbuf) return;

    // Propagate field_of across pure OpSelect/OpPhi combining same-field or zero fallback.
    bool changed = true;
    for (int iter = 0; iter < 8 && changed; ++iter) {
        changed = false;
        for (const auto& sr : select_ops) {
            if (sr.res >= bound || field_of[sr.res] != 0xFFu) continue;
            const Id y = words[sr.woff + 4], n = words[sr.woff + 5];
            const uint8_t fy = y < bound ? field_of[y] : 0xFFu;
            const uint8_t fn = n < bound ? field_of[n] : 0xFFu;
            const bool zy = m.Known(y) && m.Bits(y) == 0u;
            const bool zn = m.Known(n) && m.Bits(n) == 0u;
            uint8_t out_f = 0xFFu;
            if (fy != 0xFFu && (fn == fy || zn)) out_f = fy;
            else if (fn != 0xFFu && (fy == fn || zy)) out_f = fn;
            if (out_f != 0xFFu) { field_of[sr.res] = out_f; changed = true; }
        }
        for (const auto& pr : phi_ops) {
            if (pr.res >= bound || field_of[pr.res] != 0xFFu) continue;
            uint8_t common = 0xFFu;
            bool ok = true;
            for (uint32_t k = 3; k + 1 < pr.wc; k += 2) {
                const Id v = words[pr.woff + k];
                const uint8_t fv = v < bound ? field_of[v] : 0xFFu;
                if (fv != 0xFFu) {
                    if (common == 0xFFu) common = fv;
                    else if (common != fv) { ok = false; break; }
                } else if (!(m.Known(v) && m.Bits(v) == 0u)) {
                    ok = false; break;
                }
            }
            if (ok && common != 0xFFu) { field_of[pr.res] = common; changed = true; }
        }
    }

    // Step 4: Trace every Table SSBO load/store address back to {lo_field, hi_field} pairs.
    auto peel_64_addr = [&](Id byte_addr, uint8_t& out_field, uint32_t& out_word_delta,
                            uint32_t& out_elem_stride) -> bool {
        out_field = 0xFFu; out_word_delta = 0u; out_elem_stride = 0u;
        Id cur = byte_addr;
        for (int step = 0; step < 8; ++step) {
            const Op op = cv.OpOf(cur);
            const auto in = cv.InOf(cur);
            if (op == Op::OpIAdd && in.size() == 2) {
                if (cv.Known(in[1])) { out_word_delta += cv.Bits(in[1]); cur = in[0]; continue; }
                if (cv.Known(in[0])) { out_word_delta += cv.Bits(in[0]); cur = in[1]; continue; }
                break;
            }
            if (op == Op::OpSelect && in.size() == 3) {
                const bool z1 = cv.Known(in[1]) && cv.Bits(in[1]) == 0u;
                const bool z2 = cv.Known(in[2]) && cv.Bits(in[2]) == 0u;
                if (z2) { cur = in[1]; continue; }
                if (z1) { cur = in[2]; continue; }
                const uint8_t f1 = in[1] < bound ? field_of[in[1]] : 0xFFu;
                const uint8_t f2 = in[2] < bound ? field_of[in[2]] : 0xFFu;
                if (f1 != 0xFFu && f2 == 0xFFu) { cur = in[2]; continue; }
                if (f2 != 0xFFu && f1 == 0xFFu) { cur = in[1]; continue; }
                break;
            }
            break;
        }
        // Expect OpCompositeExtract(OpBitcast(sum64), 0)
        if (cv.OpOf(cur) != Op::OpCompositeExtract) return false;
        const auto ce_in = cv.InOf(cur);
        if (ce_in.size() != 2 || ce_in[1] != 0u) return false;
        Id v64 = ce_in[0];
        if (cv.OpOf(v64) == Op::OpBitcast && !cv.InOf(v64).empty()) v64 = cv.InOf(v64)[0];
        Id base64 = v64;
        if (cv.OpOf(v64) == Op::OpIAdd && cv.InOf(v64).size() == 2) {
            const auto add_in = cv.InOf(v64);
            const bool a_mul = (cv.OpOf(add_in[0]) == Op::OpIMul);
            const bool b_mul = (cv.OpOf(add_in[1]) == Op::OpIMul);
            Id off64 = 0u;
            if (a_mul && !b_mul) { off64 = add_in[0]; base64 = add_in[1]; }
            else if (b_mul && !a_mul) { off64 = add_in[1]; base64 = add_in[0]; }
            else return false;
            const auto mul_in = cv.InOf(off64);
            if (mul_in.size() == 2) {
                for (int k = 0; k < 2; ++k) {
                    Id term = mul_in[k];
                    if (cv.OpOf(term) == Op::OpUConvert && !cv.InOf(term).empty()) term = cv.InOf(term)[0];
                    if (cv.Known(term)) out_elem_stride = cv.Bits(term);
                }
            }
        }
        if (cv.OpOf(base64) == Op::OpBitcast && !cv.InOf(base64).empty()) base64 = cv.InOf(base64)[0];
        if (cv.OpOf(base64) != Op::OpCompositeConstruct || cv.InOf(base64).size() != 2) return false;
        const auto cc_in = cv.InOf(base64);
        const Id lo = cc_in[0], hi = cc_in[1];
        if (lo >= bound || hi >= bound) return false;
        if (field_of[lo] == 0xFFu || field_of[hi] != static_cast<uint8_t>(field_of[lo] + 4u)) return false;
        if (static_cast<uint32_t>(field_of[lo]) + 8u > bt_stride) return false;
        out_field = field_of[lo];
        return true;
    };

    auto trace_ssbo_ptr = [&](Id ptr_id, uint8_t& out_field, uint32_t& out_word_delta,
                              uint32_t& out_elem_stride) -> bool {
        if (cv.OpOf(ptr_id) != Op::OpAccessChain) return false;
        const auto ac_in = cv.InOf(ptr_id);
        if (ac_in.size() < 3) return false;
        const Id idx = ac_in[2];
        if (cv.OpOf(idx) != Op::OpShiftRightLogical) return false;
        const auto sr_in = cv.InOf(idx);
        if (sr_in.size() != 2 || !cv.Known(sr_in[1]) || cv.Bits(sr_in[1]) != 2u) return false;
        if (cv.OpOf(sr_in[0]) != Op::OpISub) return false;
        const auto sub_in = cv.InOf(sr_in[0]);
        if (sub_in.size() != 2) return false;
        return peel_64_addr(sub_in[0], out_field, out_word_delta, out_elem_stride);
    };

    uint8_t dst_off = 0xFFu, src_off = 0xFFu;
    bool has_vec16_store = false, has_u32_store = false;
    for (const auto& st : ssbo_stores) {
        uint8_t f = 0xFFu; uint32_t wd = 0u, es = 0u;
        if (!trace_ssbo_ptr(st.ptr, f, wd, es)) return;
        if (dst_off == 0xFFu) dst_off = f;
        else if (dst_off != f) return;
        if (es == 16u || wd == 12u) has_vec16_store = true;
        if (es == 4u) has_u32_store = true;
    }
    for (const auto& ld : ssbo_loads) {
        uint8_t f = 0xFFu; uint32_t wd = 0u, es = 0u;
        if (!trace_ssbo_ptr(ld.ptr, f, wd, es)) return;
        if (f == dst_off) return;
        if (src_off == 0xFFu) src_off = f;
        else if (src_off != f) return;
    }
    if (dst_off == 0xFFu || src_off == 0xFFu || !has_vec16_store || !has_u32_store) return;

    // Step 5: Locate count_offset via lid_x-derived unsigned comparison against descriptor field.
    uint8_t count_off = 0xFFu;
    for (const auto& cr : cmp_ops) {
        const Id a = words[cr.woff + 3], b = words[cr.woff + 4];
        const bool a_lid = IsLidXDerived(cv, a, lid_x_ids);
        const bool b_lid = IsLidXDerived(cv, b, lid_x_ids);
        const uint8_t fa = a < bound ? field_of[a] : 0xFFu;
        const uint8_t fb = b < bound ? field_of[b] : 0xFFu;
        if (a_lid && fb != 0xFFu && fb != dst_off && fb != src_off) {
            if (count_off == 0xFFu) count_off = fb;
            else if (count_off != fb) return;
        } else if (b_lid && fa != 0xFFu && fa != dst_off && fa != src_off) {
            if (count_off == 0xFFu) count_off = fa;
            else if (count_off != fa) return;
        }
    }
    if (count_off == 0xFFu) return;

    // Step 6: Locate op_offset and its exact bitfield masks (2 single-bit flags + optional tail mask).
    uint8_t op_off = 0xFFu;
    struct MaskInfo { uint32_t mask; Id and_id; };
    std::vector<MaskInfo> op_masks;
    for (const auto& ar : and_ops) {
        Id src = words[ar.woff + 3];
        uint32_t mask = 0u;
        if (ar.op == Op::OpBitwiseAnd && ar.wc >= 5u) {
            const Id b = words[ar.woff + 4];
            if (m.Known(b)) mask = m.Bits(b);
            else if (m.Known(src)) { mask = m.Bits(src); src = b; }
            else continue;
        } else if (ar.op == Op::OpBitFieldUExtract && ar.wc >= 6u) {
            const Id pos_id = words[ar.woff + 4], w_id = words[ar.woff + 5];
            if (!m.Known(pos_id) || !m.Known(w_id)) continue;
            const uint32_t pos = m.Bits(pos_id), w = m.Bits(w_id);
            if (w == 0u || pos + w > 32u) continue;
            mask = ((w == 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u)) << pos;
        } else {
            continue;
        }
        const uint8_t f = src < bound ? field_of[src] : 0xFFu;
        if (f == 0xFFu || f == dst_off || f == src_off || f == count_off) continue;
        if (op_off == 0xFFu) op_off = f;
        else if (op_off != f) return;
        if (mask != 0u) op_masks.push_back({mask, ar.res});
    }
    if (op_off == 0xFFu || op_masks.empty()) return;

    uint32_t bit_masks[2]{};
    Id bit_and_ids[2]{};
    uint32_t bit_cnt = 0u;
    uint32_t tail_mask = 0u;
    for (const auto& mi : op_masks) {
        if (std::has_single_bit(mi.mask)) {
            if (bit_cnt == 0u || bit_masks[0] != mi.mask) {
                if (bit_cnt >= 2u && bit_masks[1] != mi.mask) return;
                if (bit_cnt == 0u || (bit_cnt == 1u && bit_masks[0] != mi.mask)) {
                    bit_masks[bit_cnt] = mi.mask;
                    bit_and_ids[bit_cnt] = mi.and_id;
                    ++bit_cnt;
                }
            }
        } else {
            if (tail_mask == 0u) tail_mask = mi.mask;
            else if (tail_mask != mi.mask) return;
        }
    }
    if (bit_cnt != 2u) return;
    if (tail_mask != 0u) {
        if ((tail_mask & (bit_masks[0] | bit_masks[1])) != 0u) return;
        const uint32_t tsh = static_cast<uint32_t>(std::countr_zero(tail_mask));
        if (!std::has_single_bit((tail_mask >> tsh) + 1u)) return;
    }

    // Identify boolean predicate IDs testing bit_masks[0] / bit_masks[1] != 0.
    auto unwrap_not = [&](Id c, bool& neg) -> Id {
        neg = false;
        while (cv.OpOf(c) == Op::OpLogicalNot && !cv.InOf(c).empty()) {
            neg = !neg;
            c = cv.InOf(c)[0];
        }
        return c;
    };
    auto match_bit_pred = [&](Id c, int& out_idx, bool& out_is_nonzero) -> bool {
        bool neg = false;
        Id base = unwrap_not(c, neg);
        const Op op = cv.OpOf(base);
        const auto in = cv.InOf(base);
        if ((op == Op::OpINotEqual || op == Op::OpIEqual) && in.size() == 2) {
            Id lhs = in[0], rhs = in[1];
            if (cv.Known(lhs) && cv.Bits(lhs) == 0u) std::swap(lhs, rhs);
            if (!cv.Known(rhs) || cv.Bits(rhs) != 0u) return false;
            for (int k = 0; k < 2; ++k) {
                if (lhs == bit_and_ids[k]) {
                    out_idx = k;
                    out_is_nonzero = (op == Op::OpINotEqual) ? !neg : neg;
                    return true;
                }
            }
        }
        return false;
    };

    // Determine which single-bit predicate selects the fill word (field_of == src_off).
    uint32_t fill_hit_mask = 0u;
    for (const auto& sr : select_ops) {
        const Id cond = words[sr.woff + 3];
        const Id y = words[sr.woff + 4], n = words[sr.woff + 5];
        int bi = -1; bool is_nz = false;
        if (!match_bit_pred(cond, bi, is_nz)) continue;
        const Id fill_arm = is_nz ? y : n;
        if (fill_arm < bound && field_of[fill_arm] == src_off) {
            fill_hit_mask |= (1u << bi);
        }
    }
    if (fill_hit_mask != 1u && fill_hit_mask != 2u) return;
    const int fill_idx = (fill_hit_mask == 1u) ? 0 : 1;
    const int vec_idx = 1 - fill_idx;

    // Step 7: Payload purity check on every SSBO store value.
    std::sort(ssbo_load_ids.begin(), ssbo_load_ids.end());
    auto is_ssbo_load = [&](Id id) {
        return std::binary_search(ssbo_load_ids.begin(), ssbo_load_ids.end(), id);
    };
    struct CondAssump { Id base; bool val; };
    struct VisitKey { Id id; uint32_t c0; uint32_t c1; };
    auto push_cond = [&](CondAssump* arr, int& nn, Id raw_c, bool raw_v) {
        if (!raw_c || nn >= 4) return;
        bool neg = false;
        const Id cbase = unwrap_not(raw_c, neg);
        const bool cval = neg ? !raw_v : raw_v;
        for (int j = 0; j < nn; ++j) {
            if (arr[j].base == cbase) { arr[j].val = cval; return; }
        }
        arr[nn++] = {cbase, cval};
    };
    auto check_pure = [&](auto& self, Id val, CondAssump* conds, int ncond,
                          std::vector<VisitKey>& seen, int depth) -> bool {
        if (depth > 48 || !val || val >= bound) return false;
        if (is_ssbo_load(val)) return true;
        if (field_of[val] == src_off) return true;
        if (m.Known(val) && m.Bits(val) == 0u) return true;
        const uint32_t ck0 = ncond >= 1 ? (conds[0].base * 2u + (conds[0].val ? 1u : 0u)) : 0u;
        const uint32_t ck1 = ncond >= 2 ? (conds[1].base * 2u + (conds[1].val ? 1u : 0u)) : 0u;
        for (const auto& vk : seen) {
            if (vk.id == val && vk.c0 == ck0 && vk.c1 == ck1) return true;
        }
        if (seen.size() >= 1024u) return false;
        seen.push_back({val, ck0, ck1});
        const Op op = cv.OpOf(val);
        if (op == Op::OpSelect) {
            const auto in = cv.InOf(val);
            if (in.size() != 3) return false;
            bool neg = false;
            const Id cbase = unwrap_not(in[0], neg);
            for (int k = 0; k < ncond; ++k) {
                if (conds[k].base == cbase) {
                    const bool take_true = neg ? !conds[k].val : conds[k].val;
                    return self(self, take_true ? in[1] : in[2], conds, ncond, seen, depth + 1);
                }
            }
            // Also accept dead-arm fill selects where one arm is already pure and the other is guarded
            // inside an unreachable edge of the enclosing OpPhi.
            return self(self, in[1], conds, ncond, seen, depth + 1) &&
                   self(self, in[2], conds, ncond, seen, depth + 1);
        }
        if (op == Op::OpPhi) {
            const auto in = cv.InOf(val);
            if (in.size() < 2 || (in.size() & 1u) != 0u) return false;
            for (size_t k = 0; k < in.size(); k += 2) {
                const Id ev = in[k], blk = in[k + 1];
                CondAssump next[4]{};
                int nn = 0;
                for (int j = 0; j < ncond && nn < 4; ++j) next[nn++] = conds[j];
                if (blk < bound && block_cond[blk] != 0u) {
                    push_cond(next, nn, block_cond[blk], block_cond_val[blk] != 0u);
                }
                if (blk < bound && cv.OpOf(ev) == Op::OpSelect && cv.InOf(ev).size() == 3) {
                    const Id sc = cv.InOf(ev)[0];
                    bool sneg = false;
                    const Id sc_base = unwrap_not(sc, sneg);
                    // In lowered predicated loads, the skip-arm merge block carries Select(out_of_range, 0, val)
                    // while the taken arm already returned the loaded word.
                    if (cv.Known(cv.InOf(ev)[1]) && cv.Bits(cv.InOf(ev)[1]) == 0u &&
                        !block_is_branch_target[blk] && k == 2 && in.size() == 4 &&
                        !is_ssbo_load(in[0]) && cv.OpOf(in[0]) == Op::OpPhi) {
                        push_cond(next, nn, sc_base, !sneg);
                    }
                }
                if (!self(self, ev, next, nn, seen, depth + 1)) return false;
            }
            return true;
        }
        return false;
    };
    std::vector<VisitKey> seen;
    seen.reserve(64u);
    for (const auto& st : ssbo_stores) {
        seen.clear();
        CondAssump conds[4]{};
        if (!check_pure(check_pure, st.val_or_load, conds, 0, seen, 0)) return;
    }

    auto& bt = out.batch_transfer;
    bt.valid = true;
    bt.base_cbuf = static_cast<uint8_t>(base_cbuf);
    bt.overflow_cbuf = static_cast<uint8_t>(ovf_cbuf);
    bt.stride_bytes = static_cast<uint8_t>(bt_stride);
    bt.overflow_wg = static_cast<uint16_t>(ovf_wg);
    bt.dst_offset = dst_off;
    bt.src_offset = src_off;
    bt.count_offset = count_off;
    bt.op_offset = op_off;
    bt.vec_bit = static_cast<uint8_t>(std::countr_zero(bit_masks[vec_idx]));
    bt.fill_bit = static_cast<uint8_t>(std::countr_zero(bit_masks[fill_idx]));
    bt.tail_mask = tail_mask;
    bt.tail_shift = tail_mask ? static_cast<uint8_t>(std::countr_zero(tail_mask)) : 0u;
    out.cbuf_mask |= (1u << base_cbuf);
    out.cbuf_used_sizes[base_cbuf] = 65536u;
    if (ovf_cbuf != 0xFFu) {
        out.cbuf_mask |= (1u << ovf_cbuf);
        out.cbuf_used_sizes[ovf_cbuf] = 65536u;
    }
}

uint32_t Translation::FixedVaBase(uint64_t va) {
    va &= ~15ull;
    for (size_t i = 0; i < fixed_vas_.size(); ++i) {
        if (fixed_vas_[i] == va) return FixedVa | Word(i);
    }
    if (fixed_vas_.size() >= 256u) {
        Reject("fixed GPU address capacity");
        return Value::None;
    }
    const uint32_t tag = FixedVa | Word(fixed_vas_.size());
    fixed_vas_.push_back(va);
    return tag;
}

Id Translation::StorageWord(uint32_t key, Id address, bool written, int32_t relative, unsigned elem_bytes,
                            bool is_atomic, bool is_coherent) {
    if (key & (Choice | PtrList)) { Reject("ambiguous storage base"); return zero; }
    uint32_t bank = 0, location = 0, step = UINT32_MAX, fixed_va_lo = 0;
    bool table = false, packed = false, fixed_va = false;
    const Indirection* link = nullptr;
    uint32_t hp_id = UINT32_MAX;
    uint32_t fallback_ind = UINT32_MAX;
    if (key & FixedVa) {
        if (key & (Indirect | Table | Packed | CbufTablePtr)) { Reject("storage base"); return zero; }
        const size_t idx = key & ~FixedVa;
        if (idx >= fixed_vas_.size()) { Reject("storage base"); return zero; }
        const uint64_t base_va = fixed_vas_[idx];
        fixed_va = true;
        fixed_va_lo = static_cast<uint32_t>(base_va);
        bank = kFixedGpuVaCbufIndex;
        location = fixed_va_lo;
        step = static_cast<uint32_t>(base_va >> 32);
    } else {
        if ((key & CbufTablePtr) && !(key & Table)) { Reject("unresolved GPU address"); return zero; }
        link = (key & Indirect) && key != Value::None ? &indirect[key&~Indirect] : nullptr;
        if (link && (link->parent & FixedVa)) {
            const size_t idx = link->parent & ~FixedVa;
            if (idx >= fixed_vas_.size()) { Reject("storage base"); return zero; }
            const uint64_t ptr_va = fixed_vas_[idx] + uint64_t(link->offset);
            if (ptr_va < 0x100000ull || (ptr_va >> 32) >= 0x100u) { Reject("storage base"); return zero; }
            bank = kFixedGpuVaCbufIndex;
            location = static_cast<uint32_t>(ptr_va);
            step = kFixedGpuVaIndirectFlag | static_cast<uint32_t>(ptr_va >> 32);
        } else {
            table = !link && (key & Table);
            packed = !link && !table && (key & Packed);
            const bool hp_ind = link && link->addr_id != 0u;
            step = table ? kBindlessCbufTableIndirectOffset :
                   packed ? kBindlessCbufIndirectOffset :
                   hp_ind ? kHandleProgramSsboIndirectOffset :
                   link ? link->offset : UINT32_MAX;
            if (hp_ind) {
                hp_id = link->addr_id;
                fallback_ind = link->fallback_offset;
            }
            const Value tag{0,link ? link->parent : key & ~(Table|Packed|CbufTablePtr)};
            bank = tag.Bank();
            const uint32_t offset = tag.Offset();
            location = (table && !(key & CbufTablePtr)) ? kBindlessCbufSelfTableOffset : offset;
            if (bank >= uniforms.size() || offset > 65528 || (offset & 3)) {
                Reject("storage base"); return zero;
            }
        }
    }
    Resource* buf = nullptr;
    for (auto& res : bindings) {
        if (res.spec.type == 1 && res.spec.cbuf_index == bank && res.spec.cbuf_offset == location &&
            res.spec.indirect_offset == step && res.spec.handle_program == hp_id) {
            buf = &res;
            break;
        }
    }
    if (!buf) {
        const Id block = m.Buffer(m.U32,0,4);
        buf = &bindings.emplace_back();
        buf->spec.type = 1;
        buf->spec.cbuf_index = bank;
        buf->spec.cbuf_offset = location;
        if (table) {
            if (table_count >= 2) { Reject("storage table count"); return zero; }
            buf->table_index = table_count++;
        }
        buf->spec.indirect_offset = step;
        buf->spec.handle_program = hp_id;
        buf->fallback_indirect_offset = fallback_ind;
        buf->var = m.Variable(Storage::StorageBuffer,block);
        ++out.ssbo_count;

    }
    if (elem_bytes == 8u && !buf->wide_alias) {
        buf->wide_alias = m.Variable(Storage::StorageBuffer,m.Buffer(m.U64(),0,8));
    } else if (elem_bytes == 2u && !buf->u16_alias) {
        buf->u16_alias = m.Variable(Storage::StorageBuffer,m.Buffer(m.U16(),0,2));
    } else if (elem_bytes == 1u && !buf->u8_alias) {
        buf->u8_alias = m.Variable(Storage::StorageBuffer,m.Buffer(m.U8(),0,1));
    }
    const Id var = elem_bytes == 8u ? buf->wide_alias
                 : elem_bytes == 2u ? buf->u16_alias
                 : elem_bytes == 1u ? buf->u8_alias : buf->var;
    const Id elem_ty = elem_bytes == 8u ? m.U64()
                     : elem_bytes == 2u ? m.U16()
                     : elem_bytes == 1u ? m.U8() : m.U32;
    if (written) buf->spec.is_written = true;
    else buf->is_read = true;
    if (is_atomic) {
        buf->is_atomic = true;
        buf->spec.is_written = true;
    }
    if (is_coherent) buf->is_coherent = true;
    if (relative >= 0)
        buf->spec.sec_shift_left = std::max(buf->spec.sec_shift_left,
                                            uint32_t(relative)+(elem_bytes == 8u ? 8u : 4u));
    // The host binds the 16-byte aligned base. Low address bits remain live.
    Id base;
    if (fixed_va) {
        base = K(fixed_va_lo);
    } else if (table) {
        base = PushWord(8+2*(buf->table_index+io.link.table_offset));
    } else if (packed) base = Shl(Ubo(bank,location).id,K(4));
    else base = And(link ? link->value : Ubo(bank,location).id,K(~15u));
    const Id diff = Minus(address,base);
    const Id index = elem_bytes == 1u ? diff
                   : Shr(diff,K(elem_bytes == 2u ? 1u : (elem_bytes == 8u ? 3u : 2u)));
    return m.Access(Storage::StorageBuffer,elem_ty,var,zero,index);
}

Id Translation::Scratch(Storage space) {
    const bool work = space == Storage::Workgroup;
    auto& var = work ? shared : local;
    if (!var) {
        const auto* env = input_.env;
        const uint32_t bytes = work ? (env ? env->shared_mem_size : 0xc000) :
                                      (Stage() == ProgramStage::Compute ? (env ? env->local_mem_size : 0) :
                                       ((io.header[1]&0xffffffu) + (io.header[2]&0xffffffu)));
        if (!bytes || bytes > (work ? 102400u : 524288u)) { Reject("memory bounds"); return zero; }
        if (work && wide_shared) {
            m.Extension("SPV_KHR_workgroup_memory_explicit_layout");
            m.Require(Capability::WorkgroupMemoryExplicitLayoutKHR);
            var = m.Variable(space,m.Buffer(m.U32,(bytes+3)/4,4));
            shared64 = m.Variable(space,m.Buffer(m.U64(),(bytes+7)/8,8));
            m.Decorate(var,Decoration::Aliased);
            m.Decorate(shared64,Decoration::Aliased);
        } else {
            const uint32_t words = (bytes + 3u) / 4u;
            var = m.Variable(space, m.Array(m.U32, words));
            if (!work) local_bytes_ = words * 4u;
        }
    }
    return var;
}

// Rebase NVIDIA's 24-bit top-down local-memory stack window
// [0x01000000 - local_bytes_, 0x01000000) into [0, local_bytes_) and
// bounds-guard every Storage::Function access so unbounded RADV mubuf_scratch
// (NUM_RECORDS = 0xffffffff) can never fault on OOB local/stack accesses.
Id Translation::RebaseLocalByte(Id byte, Id& in_bounds) {
    constexpr uint32_t kLocalWindowTop = 0x01000000u;
    if (!local_bytes_) {
        in_bounds = m.False;
        return zero;
    }
    const uint32_t high_base = kLocalWindowTop - local_bytes_;
    if (m.Known(byte)) {
        uint32_t b = m.Bits(byte);
        if (b >= high_base && b < kLocalWindowTop) b -= high_base;
        if (b < local_bytes_) {
            in_bounds = m.True;
            return K(b);
        }
        in_bounds = m.False;
        return zero;
    }
    const Id ge_hi = m.Compare(Op::OpUGreaterThanEqual, byte, K(high_base));
    const Id lt_top = m.Compare(Op::OpULessThan, byte, K(kLocalWindowTop));
    const Id is_hi = m.Expr(m.Bool, Op::OpLogicalAnd, ge_hi, lt_top);
    const Id eff = m.Select(is_hi, Minus(byte, K(high_base)), byte);
    in_bounds = m.Compare(Op::OpULessThan, eff, K(local_bytes_));
    return m.Select(in_bounds, eff, zero);
}

Id Translation::ScratchWord(Storage space, Id var, Id byte, bool wide) {
    if (wide_shared && space == Storage::Workgroup)
        return m.Access(space,wide ? m.U64() : m.U32,wide ? shared64 : var,zero,Shr(byte,K(wide ? 3 : 2)));
    return m.Access(space,m.U32,var,Shr(byte,K(2)));
}

// Lower a global-to-shared copy synchronously. Only the source predicate
// zero-fills a disabled lane. Instruction predication suppresses the store.
void Translation::CopyShared() {
    const auto kind = ins.U<73,3>();
    if (kind < 4 || kind > 6 || !ins.Bit<76>() || ins.Opcode() != 0xfae) {
        Reject("shared transfer mode"); return;
    }
    const unsigned count = 1u << (kind-4);
    const auto input = A();
    if (!input.Tagged()) { Reject("shared transfer source"); return; }
    const auto space = Storage::Workgroup;
    const auto scratch = Scratch(space);
    if (Failed()) return;
    const auto dest = Plus(Read(ins.D()).id,K(static_cast<uint32_t>(ins.I<44,20>())));
    const auto read = Predicate(ins.U<87,4>());
    const auto exit = guard == m.True ? 0 : m.Fresh();
    if (exit) {
        const auto start = m.Fresh();
        m.Emit(Op::OpSelectionMerge,exit,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,guard,start,exit);
        m.Emit(Op::OpLabel,start);
    }
    const Id head = m.current;
    const Id choose = read == m.True ? 0 : m.Fresh();
    if (choose) {
        const auto start = m.Fresh();
        m.Emit(Op::OpSelectionMerge,choose,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,read,start,choose);
        m.Emit(Op::OpLabel,start);
    }
    Id values[4]{};
    for (unsigned i = 0; i < count; ++i) {
        const auto delta = ins.I<32,12>()+int32_t(4*i);
        const auto addr = Plus(input.id,K(uint32_t(delta)));
        const auto ptr = StorageWord(input.source,addr,false,delta);
        if (Failed()) return;
        values[i] = m.Expr(m.U32,Op::OpLoad,ptr);
    }
    if (choose) {
        const auto tail = m.current;
        m.Emit(Op::OpBranch,choose);
        m.Emit(Op::OpLabel,choose);
        for (unsigned i = 0; i < count; ++i)
            values[i] = m.Expr(m.U32,Op::OpPhi,values[i],tail,zero,head);
    }
    for (unsigned i = 0; i < count; ++i) {
        const auto ptr = ScratchWord(space,scratch,Plus(dest,K(i*4)));
        m.Emit(Op::OpStore,ptr,values[i]);
    }
    if (exit) {
        m.Emit(Op::OpBranch,exit);
        m.Emit(Op::OpLabel,exit);
    }
}

namespace {

bool IsDirectCbufValue(const Module& m, Id id, Id guard, uint32_t* out_delta = nullptr) {
    std::array<Id,32> seen{};
    unsigned seen_n = 0;
    auto check = [&](auto& self, Id cur, int depth, uint32_t* delta) -> bool {
        if (!cur || depth > 16) return false;
        cur = m.IfTrue(cur,guard);
        const Op op = m.Operation(cur);
        const auto in = m.Inputs(cur);
        switch (op) {
        case Op::OpLoad:
            if (delta) *delta = 0;
            return true;
        case Op::OpBitcast:
        case Op::OpCopyObject:
            return !in.empty() && self(self,in[0],depth+1,delta);
        case Op::OpGroupNonUniformBroadcastFirst:
        case Op::OpGroupNonUniformShuffle:
            return in.size() >= 2 && self(self,in[1],depth+1,delta);
        case Op::OpIAdd:
        case Op::OpISub: {
            if (in.size() != 2) return false;
            if (m.Known(in[1]) && self(self,in[0],depth+1,delta)) {
                if (delta) *delta += (op == Op::OpIAdd ? m.Bits(in[1]) : (0u - m.Bits(in[1])));
                return true;
            }
            if (op == Op::OpIAdd && m.Known(in[0]) && self(self,in[1],depth+1,delta)) {
                if (delta) *delta += m.Bits(in[0]);
                return true;
            }
            return false;
        }
        case Op::OpSelect: {
            if (in.size() != 3) return false;
            uint32_t d1 = 0, d2 = 0;
            const bool k1 = m.Known(in[1]), k2 = m.Known(in[2]);
            if (!k1 && !self(self,in[1],depth+1,&d1)) return false;
            if (!k2 && !self(self,in[2],depth+1,&d2)) return false;
            if (delta) *delta = !k1 ? d1 : d2;
            return k1 || k2 || d1 == d2;
        }
        case Op::OpPhi: {
            std::array<Id,32> work{cur};
            unsigned count = 1;
            bool any = false;
            uint32_t common_d = 0;
            for (unsigned j = 0; j < count; ++j) {
                const auto pairs = m.Inputs(work[j]);
                for (size_t i = 0; i < pairs.size(); i += 2) {
                    const Id edge = pairs[i];
                    if (m.Operation(edge) == Op::OpPhi) {
                        if (std::find(work.begin(),work.begin()+count,edge) == work.begin()+count) {
                            if (count >= work.size()) return false;
                            work[count++] = edge;
                        }
                        continue;
                    }
                    if (std::find(seen.begin(),seen.begin()+seen_n,edge) != seen.begin()+seen_n) continue;
                    if (seen_n < seen.size()) seen[seen_n++] = edge;
                    uint32_t d = 0;
                    if (!self(self,edge,depth+1,&d)) return false;
                    if (!any) common_d = d;
                    else if (common_d != d) return false;
                    any = true;
                }
            }
            if (delta) *delta = common_d;
            return any;
        }
        default:
            return false;
        }
    };
    return check(check,id,0,out_delta);
}

bool IsVertexIndexTerm(const Module& m, Id id, Id vidx_var, Id vidx_load, int depth = 0) {
    if (!id || (!vidx_var && !vidx_load) || depth > 8) return false;
    if (vidx_load && id == vidx_load) return true;
    const Op op = m.Operation(id);
    const auto in = m.Inputs(id);
    if (op == Op::OpLoad) return !in.empty() && in[0] == vidx_var;
    if (op == Op::OpBitcast || op == Op::OpCopyObject)
        return !in.empty() && IsVertexIndexTerm(m,in[0],vidx_var,vidx_load,depth+1);
    if (op == Op::OpIAdd || op == Op::OpISub) {
        if (in.size() != 2) return false;
        return (m.Known(in[1]) && IsVertexIndexTerm(m,in[0],vidx_var,vidx_load,depth+1)) ||
               (op == Op::OpIAdd && m.Known(in[0]) && IsVertexIndexTerm(m,in[1],vidx_var,vidx_load,depth+1));
    }
    return false;
}

bool IsStride8VertexIndex(const Module& m, Id id, Id vidx_var, Id vidx_load) {
    if (!id || (!vidx_var && !vidx_load)) return false;
    const Op op = m.Operation(id);
    const auto in = m.Inputs(id);
    if (op == Op::OpShiftLeftLogical && in.size() == 2)
        return m.Known(in[1]) && m.Bits(in[1]) == 3u && IsVertexIndexTerm(m,in[0],vidx_var,vidx_load);
    if (op == Op::OpIMul && in.size() == 2) {
        return (m.Known(in[1]) && m.Bits(in[1]) == 8u && IsVertexIndexTerm(m,in[0],vidx_var,vidx_load)) ||
               (m.Known(in[0]) && m.Bits(in[0]) == 8u && IsVertexIndexTerm(m,in[1],vidx_var,vidx_load));
    }
    return false;
}

bool ExtractConstOffset(const Module& m, Id addr, Id base_id, uint64_t* out_off, int depth = 0) {
    if (!addr || depth > 8) return false;
    if (addr == base_id) { *out_off = 0; return true; }
    if (m.Operation(addr) != Op::OpIAdd) return false;
    const auto in = m.Inputs(addr);
    if (in.size() != 2) return false;
    for (int k = 0; k < 2; ++k) {
        if (m.Known(in[k ^ 1])) {
            uint64_t sub = 0;
            if (ExtractConstOffset(m,in[k],base_id,&sub,depth+1)) {
                *out_off = sub + uint64_t(m.Bits(in[k ^ 1]));
                return true;
            }
        }
    }
    return false;
}

bool IsStride16Offset(const Module& m, Id id, Id cond_guard = 0, unsigned depth = 0) {
    if (!id || depth > 8) return false;
    const Op op = m.Operation(id);
    const auto in = m.Inputs(id);
    if (op == Op::OpShiftLeftLogical && in.size() == 2 && m.Known(in[1]) && m.Bits(in[1]) == 4u)
        return true;
    if (op == Op::OpIMul && in.size() == 2) {
        if ((m.Known(in[1]) && m.Bits(in[1]) == 16u) || (m.Known(in[0]) && m.Bits(in[0]) == 16u))
            return true;
    }
    if ((op == Op::OpBitcast || op == Op::OpCopyObject || op == Op::OpUConvert) && in.size() >= 1)
        return IsStride16Offset(m, in[0], cond_guard, depth + 1);
    if (op == Op::OpIAdd && in.size() == 2)
        return IsStride16Offset(m, in[0], cond_guard, depth + 1) ||
               IsStride16Offset(m, in[1], cond_guard, depth + 1);
    if (op == Op::OpSelect && in.size() == 3) {
        const bool yes_live = !cond_guard || !GuardImpossible(m, cond_guard, in[0], false);
        const bool no_live = !cond_guard || !GuardImpossible(m, cond_guard, in[0], true);
        if (yes_live && !no_live) return IsStride16Offset(m, in[1], cond_guard, depth + 1);
        if (!yes_live && no_live) return IsStride16Offset(m, in[2], cond_guard, depth + 1);
        const bool l_zero = (m.Known(in[1]) && m.Bits(in[1]) == 0u);
        const bool r_zero = (m.Known(in[2]) && m.Bits(in[2]) == 0u);
        if (l_zero && IsStride16Offset(m, in[2], cond_guard, depth + 1)) return true;
        if (r_zero && IsStride16Offset(m, in[1], cond_guard, depth + 1)) return true;
        return IsStride16Offset(m, in[1], cond_guard, depth + 1) &&
               IsStride16Offset(m, in[2], cond_guard, depth + 1);
    }
    return false;
}

} // namespace

uint32_t Translation::BdaTableParentOf(uint32_t source, Id cond_guard, unsigned depth) const {
    if (source == Value::None || depth > 12u) return Value::None;
    auto is_s16 = [&](uint32_t parent) {
        return std::find(stride16_table_parents_.begin(), stride16_table_parents_.end(), parent) !=
                   stride16_table_parents_.end() ||
               std::find(bda_table_parents_.begin(), bda_table_parents_.end(), parent) !=
                   bda_table_parents_.end();
    };
    if (!cond_guard) cond_guard = m.True;
    if (source & Choice) {
        const size_t idx = source & ~Choice;
        if (idx >= base_choices.size()) return Value::None;
        const auto& ch = base_choices[idx];
        const bool yes_live = !GuardImpossible(m, cond_guard, ch.condition);
        Id neg_cond = 0;
        if (m.Operation(ch.condition) == Op::OpLogicalNot && !m.Inputs(ch.condition).empty()) {
            neg_cond = m.Inputs(ch.condition)[0];
        }
        const bool no_live = !GuardImpossible(m, cond_guard, ch.condition, true);
        if (!yes_live && !no_live) return Value::None;
        const uint32_t py = yes_live ? BdaTableParentOf(ch.yes, ch.condition, depth + 1u) : Value::None;
        if (yes_live && py == Value::None) return Value::None;
        const uint32_t pn = no_live ? BdaTableParentOf(ch.no, neg_cond ? neg_cond : cond_guard, depth + 1u) : py;
        if (no_live && pn == Value::None) return Value::None;
        if (!yes_live) return pn;
        return (py == pn) ? py : Value::None;
    }
    if (source & CbufTablePtr) {
        const uint32_t p = source & ~CbufTablePtr;
        if (p & (Indirect | Table | Packed | FixedVa | PtrList | Choice)) return Value::None;
        return is_s16(p) ? p : Value::None;
    }
    if (source & Indirect) {
        const size_t idx = source & ~Indirect;
        if (idx >= indirect.size()) return Value::None;
        const auto& ind = indirect[idx];
        const bool zero_off = (ind.offset == 0u) ||
                              (ind.offset == kHandleProgramSsboIndirectOffset && ind.fallback_offset == 0u);
        if (!zero_off || ind.tentative || (ind.parent & (Indirect | Table | Packed | FixedVa | PtrList | Choice)))
            return Value::None;
        return is_s16(ind.parent) ? ind.parent : Value::None;
    }
    return Value::None;
}

bool Translation::TryEmitBdaTableLoad(uint32_t tbl_parent, Id lo_b, Id hi_b, Id offset32, int32_t imm24,
                                      unsigned kind, Id allowed) {
    const unsigned bank = tbl_parent >> 16;
    const uint32_t offset = tbl_parent & 65535u;
    if (bank >= uniforms.size() || offset > 65528u || (offset & 3u)) return false;
    Resource* tbl_res = nullptr;
    for (auto& res : bindings) {
        if (res.spec.type == 1u && res.spec.cbuf_index == bank && res.spec.cbuf_offset == offset &&
            (res.spec.indirect_offset == UINT32_MAX || res.spec.indirect_offset == kBdaBufferTableIndirectOffset)) {
            tbl_res = &res;
            break;
        }
    }
    if (!tbl_res) return false;
    tbl_res->spec.indirect_offset = kBdaBufferTableIndirectOffset;
    if (std::find(bda_table_parents_.begin(), bda_table_parents_.end(), tbl_parent) == bda_table_parents_.end()) {
        bda_table_parents_.push_back(tbl_parent);
    }

    m.EnablePhysicalStorageBuffer();
    const Id u64_ty = m.U64();
    const Id base_lo = m.Expr(u64_ty, Op::OpUConvert, ToU(lo_b));
    const Id base_hi = m.Expr(u64_ty, Op::OpUConvert, ToU(hi_b));
    const Id base64 = m.Expr(u64_ty, Op::OpBitwiseOr, base_lo,
                             m.Expr(u64_ty, Op::OpShiftLeftLogical, base_hi, m.Bits64Const(32ull)));
    Id addr64 = base64;
    if (offset32 && offset32 != zero) {
        addr64 = m.Expr(u64_ty, Op::OpIAdd, addr64, m.Expr(u64_ty, Op::OpUConvert, ToU(offset32)));
    }
    if (imm24 != 0) {
        addr64 = m.Expr(u64_ty, Op::OpIAdd, addr64, m.Bits64Const(uint64_t(int64_t(imm24))));
    }

    const unsigned count = kind > 4 ? 1u << (kind - 4) : 1u;
    const Id active = Combine(guard, 0, allowed);
    const Id valid_ptr = m.Compare(Op::OpUGreaterThanEqual, addr64, m.Bits64Const(0x1000000ull));
    const Id cond = (active == m.True) ? valid_ptr : m.Binary(Op::OpLogicalAnd, active, valid_ptr);
    const Id entry_guard = guard;
    const Id pre = m.current;
    Id fallback[4]{};
    for (unsigned i = 0; i < count; ++i) {
        const auto old = Read(ins.D() + i).id;
        fallback[i] = (entry_guard != m.True && allowed != m.True) ? m.Select(entry_guard, zero, old)
                    : (active == m.True) ? zero : old;
    }

    const Id take = m.Fresh(), join = m.Fresh();
    m.DomPush(pre);
    const size_t arm_mark = m.DomMark();
    m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, cond, take, join);
    m.Emit(Op::OpLabel, take);
    m.DomPush(take);
    const Id u32_ptr_ty = m.PhysicalBufferPtr(m.U32);
    Id loaded[4]{};
    for (unsigned i = 0; i < count; ++i) {
        const Id waddr = i ? m.Expr(u64_ty, Op::OpIAdd, addr64, m.Bits64Const(uint64_t(i) * 4ull)) : addr64;
        const Id aligned_addr = (kind < 4) ? m.Expr(u64_ty, Op::OpBitwiseAnd, waddr, m.Bits64Const(~3ull)) : waddr;
        const Id ptr = m.Expr(u32_ptr_ty, Op::OpConvertUToPtr, aligned_addr);
        Id v = m.PhysicalLoad(m.U32, ptr, 4u);
        if (kind < 4) {
            const Id byte_low = m.Expr(m.U32, Op::OpUConvert, waddr);
            const Id pos = Shl(And(byte_low, K(kind >= 2 ? 2u : 3u)), K(3u));
            v = m.Expr(m.U32, kind & 1 ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                       v, pos, K(kind >= 2 ? 16u : 8u));
        }
        loaded[i] = v;
    }
    m.DomPop(arm_mark);
    const Id tail = m.current;
    m.Emit(Op::OpBranch, join);
    m.Emit(Op::OpLabel, join);
    m.DomPush(join);
    guard = m.True;
    for (unsigned i = 0; i < count; ++i) {
        const Id merged = m.Expr(m.U32, Op::OpPhi, loaded[i], tail, fallback[i], pre);
        Write(ins.D() + i, {merged});
    }
    return true;
}

Id Translation::EnsureBdaSpanTableBinding() {
    if (bda_span_table_var_) return bda_span_table_var_;
    const Id block = m.Buffer(m.U64(), 0, 8);
    Resource& res = bindings.emplace_back();
    res.spec.type = 1u;
    res.spec.cbuf_index = 0u;
    res.spec.cbuf_offset = 0u;
    res.spec.indirect_offset = kBdaSpanTableIndirectOffset;
    res.spec.handle_program = UINT32_MAX;
    res.spec.is_written = false;
    res.is_read = true;
    res.var = m.Variable(Storage::StorageBuffer, block);
    ++out.ssbo_count;
    bda_span_table_var_ = res.var;
    return bda_span_table_var_;
}

Id Translation::EmitGvaToBda(Id addr64, uint32_t access_bytes) {
    m.EnablePhysicalStorageBuffer();
    const Id tbl = EnsureBdaSpanTableBinding();
    const Id u64_ty = m.U64();
    const Id z64 = m.Bits64Const(0ull);
    const Id gva = m.Expr(u64_ty, Op::OpBitwiseAnd, addr64, m.Bits64Const(0xFFFFFFFFFFull));
    const Id cnt64 = m.Expr(u64_ty, Op::OpLoad, m.Access(Storage::StorageBuffer, u64_ty, tbl, zero, zero));
    const Id cnt = m.Expr(m.U32, Op::OpUConvert, cnt64);
    const Id ok0 = m.Compare(Op::OpUGreaterThanEqual, gva, m.Bits64Const(0x100000ull));
    const Id init_hi = m.Select(ok0, cnt, zero);
    const Id gva_end = m.Expr(u64_ty, Op::OpIAdd, gva, m.Bits64Const(uint64_t(access_bytes)));

    const Id pre = m.current;
    const Id header = m.Fresh(), body = m.Fresh(), latch = m.Fresh(), done = m.Fresh();
    m.DomPush(pre);
    m.Emit(Op::OpBranch, header);
    m.Emit(Op::OpLabel, header);
    m.DomPush(header);
    const size_t loop_mark = m.DomMark();
    const Id lo = m.LoopPhi(m.U32, zero, pre, zero, latch);
    const Id hi = m.LoopPhi(m.U32, init_hi, pre, zero, latch);
    const Id found = m.LoopPhi(u64_ty, z64, pre, z64, latch);
    const Id keep = m.Binary(Op::OpLogicalAnd, m.Compare(Op::OpULessThan, lo, hi),
                             m.Compare(Op::OpIEqual, found, z64));
    m.Emit(Op::OpLoopMerge, done, latch, spv::LoopControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, keep, body, done);

    m.Emit(Op::OpLabel, body);
    m.DomPush(body);
    const Id mid = Shr(Plus(lo, hi), K(1u));
    const Id idx_base = Plus(K(2u), Shl(mid, K(2u)));
    const Id e_base = m.Expr(u64_ty, Op::OpLoad, m.Access(Storage::StorageBuffer, u64_ty, tbl, zero, idx_base));
    const Id e_end = m.Expr(u64_ty, Op::OpLoad, m.Access(Storage::StorageBuffer, u64_ty, tbl, zero, Plus(idx_base, one)));
    const Id e_bda = m.Expr(u64_ty, Op::OpLoad, m.Access(Storage::StorageBuffer, u64_ty, tbl, zero, Plus(idx_base, K(2u))));
    const Id lt_base = m.Compare(Op::OpULessThan, gva, e_base);
    const Id in_span = m.Binary(Op::OpLogicalAnd, Inv(lt_base), m.Compare(Op::OpULessThanEqual, gva_end, e_end));
    const Id hit_bda = m.Expr(u64_ty, Op::OpIAdd, e_bda, m.Expr(u64_ty, Op::OpISub, gva, e_base));
    const Id next_found = m.Expr(u64_ty, Op::OpSelect, in_span, hit_bda, z64);
    const Id next_hi = m.Select(lt_base, mid, hi);
    const Id next_lo = m.Select(lt_base, lo, Plus(mid, one));
    m.Emit(Op::OpBranch, latch);

    m.Emit(Op::OpLabel, latch);
    m.ClosePhi(lo, next_lo);
    m.ClosePhi(hi, next_hi);
    m.ClosePhi(found, next_found);
    m.Emit(Op::OpBranch, header);

    m.DomPop(loop_mark);
    m.Emit(Op::OpLabel, done);
    m.DomPush(done);
    return found;
}

bool Translation::TryEmitBdaSpanTableAccess(bool store, unsigned kind, Id allowed, bool descriptor_pair) {
    if (!ins.Bit<72>()) return false;
    const auto a = Read(ins.A());
    const auto b = ins.Bit<91>() ? Read((store ? ins.C() : ins.B()) & 63u, true) : Value{zero};
    if (std::find(bda_table_parents_.begin(), bda_table_parents_.end(), BdaTableParentOf(b.source)) !=
            bda_table_parents_.end() ||
        std::find(bda_table_parents_.begin(), bda_table_parents_.end(), BdaTableParentOf(a.source)) !=
            bda_table_parents_.end()) {
        return false;
    }
    const Id active = Combine(guard, 0, allowed);
    if (GuardImpossible(m, active)) return true;

    m.EnablePhysicalStorageBuffer();
    const Id u64_ty = m.U64();
    const Id z64 = m.Bits64Const(0ull);
    auto pair64 = [&](Id lo, Id hi) {
        return m.Expr(u64_ty, Op::OpBitwiseOr, m.Expr(u64_ty, Op::OpUConvert, ToU(lo)),
                      m.Expr(u64_ty, Op::OpShiftLeftLogical, m.Expr(u64_ty, Op::OpUConvert, ToU(hi)),
                             m.Bits64Const(32ull)));
    };
    Id r64 = z64;
    if (ins.A() != 255u) {
        if (ins.Bit<91>() && !ins.Bit<90>() && !descriptor_pair) {
            r64 = ins.Bit<76>() ? m.Cast(u64_ty, m.Expr(m.S64(), Op::OpSConvert, ToI(a.id)))
                                : m.Expr(u64_ty, Op::OpUConvert, ToU(a.id));
        } else {
            const Id a_hi = ins.A() < 254u ? Read(ins.A() + 1u).id : zero;
            r64 = pair64(a.id, a_hi);
        }
    }
    Id u64 = z64;
    if (ins.Bit<91>() && !descriptor_pair) {
        const unsigned ureg = (store ? ins.C() : ins.B()) & 63u;
        if (ureg < 62u) u64 = pair64(Read(ureg, true).id, Read(ureg + 1u, true).id);
    }
    Id addr64 = z64;
    bool has_term = false;
    auto add64 = [&](Id term) {
        addr64 = has_term ? m.Expr(u64_ty, Op::OpIAdd, addr64, term) : term;
        has_term = true;
    };
    if (r64 != z64) add64(r64);
    if (u64 != z64) add64(u64);
    const uint32_t opc = ins.Opcode();
    const bool generic_imm32 = !ins.Bit<91>() && (opc == 0x980u || opc == 0x380u || opc == 0x385u || opc == 0x985u);
    const int32_t mem_disp = generic_imm32 ? static_cast<int32_t>(ins.words[1]) : ins.I<40, 24>();
    const unsigned store_data_reg = (store && generic_imm32) ? ins.C() : ins.B();
    if (mem_disp != 0) add64(m.Bits64Const(uint64_t(int64_t(mem_disp))));
    if (!has_term) return false;

    const uint32_t access_bytes = (kind < 2u) ? 1u : (kind < 4u) ? 2u : (4u << (kind - 4u));
    const Id entry_guard = guard;
    Id fallback[4]{};
    const unsigned count = kind > 4u ? (1u << (kind - 4u)) : 1u;
    if (!store) {
        for (unsigned i = 0; i < count; ++i) {
            const auto old = Read(ins.D() + i).id;
            fallback[i] = (entry_guard != m.True && allowed != m.True) ? m.Select(entry_guard, zero, old)
                        : (active == m.True) ? zero : old;
        }
    }

    // SM86 global memory ordering bits [77:80]: .STRONG.CTA=5 is NVIDIA's default
    // non-coherent compute LDG/STG encoding (workgroup-local, ~97.5% of compute STGs);
    // only .STRONG.GPU=7 and .STRONG.SYS=10 require device-coherent atomic lowering.
    const unsigned mem_order = ins.U<77, 4>();
    const bool strong_dev = (mem_order == 7u || mem_order == 10u);
    if (strong_dev) has_device_barrier = true;
    const Id bda64 = EmitGvaToBda(addr64, access_bytes);
    if (store && bda_span_table_var_) {
        for (auto& res : bindings) {
            if (res.var == bda_span_table_var_) {
                res.spec.indirect_offset = kBdaSpanTableWriteIndirectOffset;
                break;
            }
        }
    }
    const Id valid_bda = m.Compare(Op::OpINotEqual, bda64, z64);
    const Id cond = (active == m.True) ? valid_bda : m.Binary(Op::OpLogicalAnd, active, valid_bda);
    const Id pre = m.current;
    const Id take = m.Fresh(), join = m.Fresh();
    m.DomPush(pre);
    const size_t arm_mark = m.DomMark();
    m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, cond, take, join);
    m.Emit(Op::OpLabel, take);
    m.DomPush(take);
    Id loaded[4]{};
    if (!store) {
        const Id u32_ptr_ty = m.PhysicalBufferPtr(m.U32, strong_dev);
        for (unsigned i = 0; i < count; ++i) {
            const Id waddr = i ? m.Expr(u64_ty, Op::OpIAdd, bda64, m.Bits64Const(uint64_t(i) * 4ull)) : bda64;
            const Id aligned_addr = (kind < 4u) ? m.Expr(u64_ty, Op::OpBitwiseAnd, waddr, m.Bits64Const(~3ull)) : waddr;
            const Id ptr = m.Expr(u32_ptr_ty, Op::OpConvertUToPtr, aligned_addr);
            Id v = strong_dev ? m.PhysicalAtomicLoad(ptr, K(1u), K(0x42u))
                              : m.PhysicalLoad(m.U32, ptr, 4u);
            if (kind < 4u) {
                const Id byte_low = m.Expr(m.U32, Op::OpUConvert, waddr);
                const Id pos = Shl(And(byte_low, K(kind >= 2u ? 2u : 3u)), K(3u));
                v = m.Expr(m.U32, kind & 1u ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                           v, pos, K(kind >= 2u ? 16u : 8u));
            }
            loaded[i] = v;
        }
    } else if (kind < 4u) {
        const Id elem_ty = (kind >= 2u) ? m.U16() : m.U8();
        const uint32_t align_bytes = (kind >= 2u) ? 2u : 1u;
        const Id ptr = m.Expr(m.PhysicalBufferPtr(elem_ty, strong_dev), Op::OpConvertUToPtr, bda64);
        if (strong_dev) m.Emit(Op::OpMemoryBarrier, K(1u), K(0x44u));
        m.PhysicalStore(elem_ty, ptr, m.Expr(elem_ty, Op::OpUConvert, ToU(Read(store_data_reg).id)), align_bytes);
        if (strong_dev) m.Emit(Op::OpMemoryBarrier, K(1u), K(0x44u));
    } else {
        const Id u32_ptr_ty = m.PhysicalBufferPtr(m.U32, strong_dev);
        for (unsigned i = 0; i < count; ++i) {
            const Id waddr = i ? m.Expr(u64_ty, Op::OpIAdd, bda64, m.Bits64Const(uint64_t(i) * 4ull)) : bda64;
            const Id ptr = m.Expr(u32_ptr_ty, Op::OpConvertUToPtr, waddr);
            const Id sval = Read(store_data_reg == 255u ? 255u : store_data_reg + i).id;
            if (strong_dev) m.PhysicalAtomicStore(ptr, sval, K(1u), K(0x44u));
            else m.PhysicalStore(m.U32, ptr, sval, 4u);
        }
    }
    m.DomPop(arm_mark);
    const Id tail = m.current;
    m.Emit(Op::OpBranch, join);
    m.Emit(Op::OpLabel, join);
    m.DomPush(join);
    if (!store) {
        guard = m.True;
        for (unsigned i = 0; i < count; ++i) {
            const Id merged = m.Expr(m.U32, Op::OpPhi, loaded[i], tail, fallback[i], pre);
            Write(ins.D() + i, {merged});
        }
    } else {
        guard = entry_guard;
    }
    return true;
}

bool Translation::HandlePtrListStore(uint32_t index, Id addr, unsigned kind) {
    if (Stage() != ProgramStage::Vertex || ptr_list_fill_.disqualified ||
        guard != m.True || kind != 4 || index >= ptr_lists_.size()) return false;
    const auto& cand = ptr_lists_[index];
    const uint32_t opc = ins.Opcode();
    const unsigned data_reg = (!ins.Bit<91>() && (opc == 0x385u || opc == 0x985u)) ? ins.C() : ins.B();
    const Id val = Read(data_reg).id;
    if (!m.Known(val)) return false;
    uint64_t off = 0;
    if (!ExtractConstOffset(m,addr,cand.loaded_id,&off) || off >= 64u || (off & 3u) != 0u)
        return false;
    if (ptr_list_fill_.source == Value::None) ptr_list_fill_.source = cand.source;
    else if (ptr_list_fill_.source != cand.source) return false;
    const uint32_t widx = uint32_t(off >> 2);
    ptr_list_fill_.word_mask |= (1u << widx);
    ptr_list_fill_.words[widx] = m.Bits(val);
    return true;
}

void Translation::Memory(bool store, Storage space) {
    const bool global = space == Storage::StorageBuffer;
    const bool work = space == Storage::Workgroup;
    const auto kind = ins.U<73,3>();
    if (kind > 6) { Reject("memory width"); return; }
    const uint32_t opc = ins.Opcode();
    const bool generic_imm32 = global && !ins.Bit<91>() &&
                               (opc == 0x980u || opc == 0x380u || opc == 0x385u || opc == 0x985u);
    const int32_t mem_disp = generic_imm32 ? static_cast<int32_t>(ins.words[1]) : ins.I<40,24>();
    const auto a = Read(ins.A());
    const auto b = ins.Bit<91>() ? Read((store ? ins.C() : ins.B()) & 63,true) : Value{zero};
    const Id allowed = !store && (opc == 0x981u || opc == 0x381u) ? Predicate(ins.U<64,4>() ^ 7u) : m.True;
    const bool a_tag = a.Tagged() && (!(a.source & CbufTablePtr) || (!store && (a.source & Table)));
    const bool b_tag = b.Tagged() && (!(b.source & CbufTablePtr) || (!store && (b.source & Table)));
    const bool descriptor_pair = global && ins.Bit<91>() && ins.Bit<90>() && ins.Bit<76>();
    const bool from_b = !descriptor_pair && ins.Bit<91>() && b_tag &&
                        (!a_tag || (ins.Bit<72>() && (!ins.Bit<90>() || PointerRank(b.source) >= PointerRank(a.source))));
    const uint32_t raw_source = from_b ? b.source : a.source;
    // Wave 24B: bounds-clamped stride-16 buffer pointer tables (CbufTablePtr / Choice with same table parent).
    if (global && !store && ins.Bit<72>() && !descriptor_pair) {
        auto try_bda_tbl = [&](uint32_t cand_src, Id lo_id, Id hi_id, Id off32) -> bool {
            const uint32_t tbl_parent = BdaTableParentOf(cand_src);
            if (tbl_parent == Value::None) return false;
            const bool only_table = (cand_src & CbufTablePtr) != 0u || (cand_src & Choice) != 0u ||
                                    std::find(bda_table_parents_.begin(), bda_table_parents_.end(), tbl_parent) !=
                                        bda_table_parents_.end();
            return only_table && TryEmitBdaTableLoad(tbl_parent, lo_id, hi_id, off32, mem_disp, kind, allowed);
        };
        if (ins.Bit<91>()) {
            const unsigned ureg = ins.B() & 63u;
            if (ureg < 62u &&
                (BdaTableParentOf(a.source) == Value::None || !a_tag || PointerRank(b.source) >= PointerRank(a.source))) {
                const Id offset32 = ins.Bit<90>() ? zero : a.id;
                if (try_bda_tbl(b.source, b.id, Read(ureg + 1u, true).id, offset32)) return;
            }
            if (ins.Bit<90>() && ins.A() < 254u) {
                if (try_bda_tbl(a.source, a.id, Read(ins.A() + 1u).id, b.id)) return;
            }
        } else if (ins.A() < 254u) {
            const uint32_t tbl_parent = BdaTableParentOf(a.source);
            const bool already_bda = tbl_parent != Value::None &&
                std::find(bda_table_parents_.begin(), bda_table_parents_.end(), tbl_parent) !=
                    bda_table_parents_.end();
            if (Stage() != ProgramStage::Compute || already_bda) {
                if (try_bda_tbl(a.source, a.id, Read(ins.A() + 1u).id, zero)) return;
            }
        }
    }
    uint32_t source = raw_source;
    auto has_bare_ctbl = [&](auto&& self, uint32_t s, unsigned d) -> bool {
        if (s == Value::None || d > 12u) return false;
        if (s & Choice) {
            const size_t idx = s & ~Choice;
            if (idx >= base_choices.size()) return false;
            return self(self, base_choices[idx].yes, d + 1u) || self(self, base_choices[idx].no, d + 1u);
        }
        return (s & CbufTablePtr) != 0u && (store || !(s & Table));
    };
    if (global && source != Value::None &&
        has_bare_ctbl(has_bare_ctbl, source, 0u))
        source = Value::None;
    auto has_unresolvable_hp = [&](auto&& self, uint32_t s, unsigned d) -> bool {
        if (s == Value::None || d > 12u) return false;
        if (s & Choice) {
            const size_t idx = s & ~Choice;
            if (idx >= base_choices.size()) return false;
            return self(self, base_choices[idx].yes, d + 1u) || self(self, base_choices[idx].no, d + 1u);
        }
        if (s & Indirect) {
            const size_t idx = s & ~Indirect;
            if (idx < indirect.size()) {
                const auto& ind = indirect[idx];
                if (ind.addr_id != 0u && ind.fallback_offset == UINT32_MAX) {
                    uint32_t anchor = Value::None;
                    const size_t prev_hp_cnt = out.handle_programs.size();
                    const uint32_t hp = HandleProgram(ind.addr_id, anchor);
                    if (out.handle_programs.size() > prev_hp_cnt) out.handle_programs.resize(prev_hp_cnt);
                    if (hp == UINT32_MAX) return true;
                }
            }
        }
        return false;
    };
    if (global && ins.Bit<72>() && source != Value::None &&
        has_unresolvable_hp(has_unresolvable_hp, source, 0u))
        source = Value::None;
    bool from_fixed_b = false;
    if (global && source == Value::None) {
        const unsigned ureg = (store ? ins.C() : ins.B()) & 63u;
        if (ins.Bit<91>() && ureg < 62u) {
            const Value u_lo = Read(ureg, true);
            const Value u_hi = Read(ureg + 1u, true);
            if (m.Known(u_lo.id) && m.Known(u_hi.id)) {
                const uint64_t va = uint64_t(m.Bits(u_lo.id)) | (uint64_t(m.Bits(u_hi.id)) << 32);
                if (va >= 0x100000ull && (va >> 32) < 0x100u) {
                    source = FixedVaBase(va);
                    from_fixed_b = true;
                }
            }
        }
        if (source == Value::None && ins.A() < 254u) {
            const Value g_hi = Read(ins.A() + 1u);
            if (m.Known(a.id) && m.Known(g_hi.id)) {
                const uint64_t va = uint64_t(m.Bits(a.id)) | (uint64_t(m.Bits(g_hi.id)) << 32);
                if (va >= 0x100000ull && (va >> 32) < 0x100u) source = FixedVaBase(va);
            }
        }
    }
    if (global && source == Value::None) {
        if (ins.Bit<72>() &&
            TryEmitBdaSpanTableAccess(store, kind, allowed, descriptor_pair)) {
            return;
        }
        Reject("unresolved GPU address");
        return;
    }
    const unsigned scale = work ? ins.U<78,2>() : 0;
    const Id reg = scale ? Shl(a.id,K(scale+1)) : a.id;
    const Id addend = descriptor_pair ? zero : b.id;
    const Id addr = Plus(Plus(reg,addend),K(uint32_t(mem_disp)));
    if (global && (source & PtrList)) {
        if (!store || !HandlePtrListStore(source & ~PtrList, addr, kind)) {
            ptr_list_fill_.disqualified = true;
            Reject("unresolved GPU address");
        }
        return;
    }
    if (global && store) ptr_list_fill_.disqualified = true;
    uint32_t direct_delta = 0;
    const bool has_direct_delta =
        (from_b && reg == zero && IsDirectCbufValue(m,b.id,guard,&direct_delta)) ||
        (!from_b && addend == zero && a_tag && IsDirectCbufValue(m,a.id,guard,&direct_delta));
    bool direct = (from_b && reg == zero) || (from_fixed_b && reg == zero) || (!from_b && addend == zero && a_tag);
    if (Stage() == ProgramStage::Vertex) direct = has_direct_delta;
    if (direct && has_direct_delta && direct_delta != 0) {
        const int64_t total_off = int64_t(mem_disp) + int64_t(int32_t(direct_delta));
        if (total_off < 0 || total_off > 65536) direct = false;
    } else if (direct && !has_direct_delta) {
        direct_delta = 0;
    }
    path_count = 0;
    MemoryPath(store,space,addr,allowed,source,direct,direct ? direct_delta : 0u,has_direct_delta);
}

namespace {

bool GuardImpossible(const Module& m, Id a, Id b, bool b_neg) {
    struct Lit {
        Id id;
        bool neg;
    };
    Lit lits[64]{};
    unsigned count = 0;
    auto push = [&](auto& self, Id id, bool neg, int depth) -> bool {
        if (!id || depth > 16) return true;
        while (m.Operation(id) == Op::OpLogicalNot) {
            const auto in = m.Inputs(id);
            if (in.empty()) break;
            neg = !neg;
            id = in[0];
        }
        if (id == m.True) return !neg;
        if (id == m.False) return neg;
        for (unsigned i = 0; i < count; ++i) {
            if (lits[i].id == id) {
                if (lits[i].neg != neg) return false;
                return true;
            }
        }
        if (count < 64) lits[count++] = {id, neg};
        const Op op = m.Operation(id);
        const auto in = m.Inputs(id);
        if (!neg && op == Op::OpLogicalAnd && in.size() == 2)
            return self(self, in[0], false, depth + 1) && self(self, in[1], false, depth + 1);
        if (neg && op == Op::OpLogicalOr && in.size() == 2)
            return self(self, in[0], true, depth + 1) && self(self, in[1], true, depth + 1);
        if (op == Op::OpSelect && in.size() == 3) {
            if (!neg && in[2] == m.False)
                return self(self, in[0], false, depth + 1) && self(self, in[1], false, depth + 1);
            if (!neg && in[1] == m.False)
                return self(self, in[0], true, depth + 1) && self(self, in[2], false, depth + 1);
            if (neg && in[1] == m.True)
                return self(self, in[0], true, depth + 1) && self(self, in[2], true, depth + 1);
            if (neg && in[2] == m.True)
                return self(self, in[0], false, depth + 1) && self(self, in[1], true, depth + 1);
        }
        return true;
    };
    return !push(push, a, false, 0) || (b && !push(push, b, b_neg, 0));
}

} // namespace

void Translation::EmitMemoryLeaf(bool store, Storage space, Id addr, uint32_t source, bool direct,
                                 uint32_t direct_delta, bool has_direct_delta, unsigned count,
                                 std::array<Value,4>& results) {
    const bool global = space == Storage::StorageBuffer;
    const auto kind = ins.U<73,3>();
    const uint32_t opc = ins.Opcode();
    const bool generic_imm32 = global && !ins.Bit<91>() &&
                               (opc == 0x980u || opc == 0x380u || opc == 0x385u || opc == 0x985u);
    const int32_t mem_disp = generic_imm32 ? static_cast<int32_t>(ins.words[1]) : ins.I<40,24>();
    const unsigned store_data_reg = (store && generic_imm32) ? ins.C() : ins.B();
    // SM86 global memory ordering bits [77:80]: .STRONG.CTA=5 is NVIDIA's default
    // non-coherent compute LDG/STG encoding (workgroup-local; BAR.SYNC/MEMBAR already
    // emit barriers). Lower only device-scoped .STRONG.GPU=7 and .STRONG.SYS=10 to
    // OpAtomicLoad/OpAtomicStore + Coherent so cross-WG polling cannot be LICM-hoisted
    // without forcing L0/L1 cache bypass (glc+dlc) and serialization on normal SSBO I/O.
    const unsigned mem_order = global ? ins.U<77, 4>() : 0u;
    const bool strong_dev = global && (mem_order == 7u || mem_order == 10u);
    if (strong_dev) has_device_barrier = true;
    const Id base = global ? 0 : Scratch(space);
    if (Failed()) return;
    for (unsigned i = 0; i < count; ++i) {
        const Id raw_byte = i ? Plus(addr,K(i*4)) : addr;
        Id in_bounds = m.True;
        const Id byte = (space == Storage::Function) ? RebaseLocalByte(raw_byte, in_bounds) : raw_byte;
        if (space == Storage::Function && in_bounds == m.False) {
            if (!store) results[i] = {zero};
            continue;
        }
        const unsigned elem_bytes = (global && store && kind < 4) ? (kind >= 2 ? 2u : 1u) : 4u;
        const Id ptr = global ? StorageWord(source,byte,store,mem_disp+int32_t(i*4),elem_bytes,
                                            false,strong_dev)
                              : ScratchWord(space,base,byte);
        if (Failed()) return;
        if (store) {
            const auto word = Read(store_data_reg == 255u ? 255u : store_data_reg+i).id;
            const bool guard_local = (space == Storage::Function && in_bounds != m.True);
            const Id take = guard_local ? m.Fresh() : 0;
            const Id skip = guard_local ? m.Fresh() : 0;
            size_t local_mark = 0;
            if (guard_local) {
                m.DomPush(m.current);
                local_mark = m.DomMark();
                m.Emit(Op::OpSelectionMerge, skip, spv::SelectionControlMask::MaskNone);
                m.Emit(Op::OpBranchConditional, in_bounds, take, skip);
                m.Emit(Op::OpLabel, take);
                m.DomPush(take);
            }
            if (kind < 4) {
                if (global) {
                    const Id narrow = m.Expr(elem_bytes == 2u ? m.U16() : m.U8(),Op::OpUConvert,ToU(word));
                    if (strong_dev) m.Emit(Op::OpMemoryBarrier, K(1u), K(0x44u));
                    m.Emit(Op::OpStore,ptr,narrow);
                    if (strong_dev) m.Emit(Op::OpMemoryBarrier, K(1u), K(0x44u));
                } else {
                    const Id pos = Shl(And(byte,K(kind >= 2 ? 2 : 3)),K(3)), width = K(kind >= 2 ? 16 : 8);
                    if (space == Storage::Function) {
                        const auto original = m.Expr(m.U32,Op::OpLoad,ptr);
                        m.Emit(Op::OpStore,ptr,m.Expr(m.U32,Op::OpBitFieldInsert,original,word,pos,width));
                    } else UpdateWord(ptr,space,word,0,pos,width);
                }
            } else if (strong_dev) {
                m.Emit(Op::OpAtomicStore, ptr, K(1u), K(0x44u), word);
            } else {
                m.Emit(Op::OpStore,ptr,word);
            }
            if (guard_local) {
                m.DomPop(local_mark);
                m.Emit(Op::OpBranch, skip);
                m.Emit(Op::OpLabel, skip);
                m.DomPush(skip);
            }
        } else {
            Id v = strong_dev ? m.Effect(m.U32, Op::OpAtomicLoad, ptr, K(1u), K(0x42u))
                              : m.Expr(m.U32, Op::OpLoad, ptr);
            if (kind < 4) {
                const Id pos = Shl(And(byte,K(kind >= 2 ? 2 : 3)),K(3));
                v = m.Expr(m.U32,kind & 1 ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                           v,pos,K(kind >= 2 ? 16 : 8));
            }
            if (space == Storage::Function && in_bounds != m.True) {
                v = m.Select(in_bounds, v, zero);
            }
            results[i] = {v};
        }
    }
    const int64_t total_off = int64_t(mem_disp) + int64_t(int32_t(direct_delta));
    if (global && !store && (count >= 2 || kind == 4) && !(source & (Indirect|Table|Packed|CbufTablePtr)) &&
        (total_off >= 0 || (direct && count >= 2 && ins.Bit<72>() && !(source & (Choice|PtrList|FixedVa))))) {
        bool matched_ptr_list = false;
        if (Stage() == ProgramStage::Vertex && count == 2 && !(source & (Choice|PtrList|FixedVa)) &&
            mem_disp == 0 && m.Operation(addr) == Op::OpIAdd) {
            const Id vidx_var = builtins[Word(spv::BuiltIn::VertexIndex)];
            const Id vidx_load = builtin_loads_[Word(spv::BuiltIn::VertexIndex)];
            const auto in = m.Inputs(addr);
            if ((vidx_var || vidx_load) && in.size() == 2) {
                auto is_base_ubo = [&](Id id) {
                    return std::any_of(constant_ranges.rbegin(),constant_ranges.rend(),[&](const auto& r) {
                        return r.load == id && r.key == source;
                    });
                };
                if ((is_base_ubo(in[0]) && IsStride8VertexIndex(m,in[1],vidx_var,vidx_load)) ||
                    (is_base_ubo(in[1]) && IsStride8VertexIndex(m,in[0],vidx_var,vidx_load))) {
                    results[0].source = PtrList | Word(ptr_lists_.size());
                    ptr_lists_.push_back({source,results[0].id});
                    matched_ptr_list = true;
                }
            }
        }
        if (!matched_ptr_list && direct) {
            const bool flat_ok = (total_off >= 0 && total_off <= 65536);
            const uint32_t base_off = uint32_t(mem_disp + int32_t(direct_delta));
            if (count >= 2) {
                const bool use_hp = ins.Bit<72>() && !(source & (Choice|PtrList|FixedVa)) &&
                                    (!has_direct_delta || !flat_ok);
                for (unsigned i = 0; i < count; i += 2) {
                    results[i].source = Indirect | Word(indirect.size());
                    if (use_hp) {
                        const uint32_t fb = (has_direct_delta && flat_ok) ? (base_off + i * 4) : UINT32_MAX;
                        indirect.push_back({source, kHandleProgramSsboIndirectOffset, results[i].id, false,
                                            results[i].id, fb});
                    } else if (flat_ok) {
                        indirect.push_back({source,base_off+i*4,results[i].id,false});
                    } else {
                        results[i].source = Value::None;
                    }
                }
            } else if (kind == 4 && flat_ok && !(source & (Choice|PtrList|FixedVa)) && (base_off & 3u) == 0u) {
                results[0].source = Indirect | Word(indirect.size());
                indirect.push_back({source,base_off,results[0].id,true});
            }
        } else if (!matched_ptr_list && !direct && total_off >= 0 && count == 2 && !(source & (Choice|PtrList|FixedVa))) {
            results[0].source = CbufTablePtr | source;
            if (mem_disp == 0 && IsStride16Offset(m, addr, guard)) {
                if (std::find(stride16_table_parents_.begin(), stride16_table_parents_.end(), source) ==
                    stride16_table_parents_.end()) {
                    stride16_table_parents_.push_back(source);
                }
            }
        }
    }
}

void Translation::EmitMemoryChoice(bool store, Storage space, Id addr, Id cond_guard, uint32_t source,
                                   bool direct, uint32_t direct_delta, bool has_direct_delta, unsigned count,
                                   std::array<Value,4>& results) {
    const bool global = space == Storage::StorageBuffer;
    if (global && (source & Choice)) {
        if (++path_count > 32) { Reject("descriptor selection depth"); return; }
        const auto choice = base_choices[source & ~Choice];
        const Id guard_yes = Combine(cond_guard,0,choice.condition);
        const Id guard_no = Combine(cond_guard,0,Inv(choice.condition));
        const bool yes_ok = !GuardImpossible(m, guard_yes);
        const bool no_ok = !GuardImpossible(m, guard_no);
        if (!yes_ok && !no_ok) {
            for (unsigned i = 0; i < count; ++i) results[i] = {zero};
            return;
        }
        if (yes_ok && !no_ok) {
            EmitMemoryChoice(store,space,addr,guard_yes,choice.yes,direct,direct_delta,has_direct_delta,count,results);
            return;
        }
        if (!yes_ok && no_ok) {
            EmitMemoryChoice(store,space,addr,guard_no,choice.no,direct,direct_delta,has_direct_delta,count,results);
            return;
        }
        const size_t ind_start = indirect.size();
        const Id yes_lbl = m.Fresh(), no_lbl = m.Fresh(), join = m.Fresh();
        m.DomPush(m.current);
        const size_t arm_mark = m.DomMark();
        m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,choice.condition,yes_lbl,no_lbl);
        std::array<Value,4> yes_res{}, no_res{};
        m.Emit(Op::OpLabel,yes_lbl);
        m.DomPush(yes_lbl);
        EmitMemoryChoice(store,space,addr,guard_yes,choice.yes,direct,direct_delta,has_direct_delta,count,yes_res);
        m.DomPop(arm_mark);
        if (Failed()) return;
        const Id yes_tail = m.current;
        m.Emit(Op::OpBranch,join);
        m.Emit(Op::OpLabel,no_lbl);
        m.DomPush(no_lbl);
        EmitMemoryChoice(store,space,addr,guard_no,choice.no,direct,direct_delta,has_direct_delta,count,no_res);
        m.DomPop(arm_mark);
        if (Failed()) return;
        const Id no_tail = m.current;
        m.Emit(Op::OpBranch,join);
        m.Emit(Op::OpLabel,join);
        m.DomPush(join);
        if (!store) {
            for (unsigned i = 0; i < count; ++i) {
                const Id yid = yes_res[i].id ? yes_res[i].id : zero;
                const Id nid = no_res[i].id ? no_res[i].id : zero;
                const Id merged = (yid == nid) ? yid : m.Expr(m.U32,Op::OpPhi,yid,yes_tail,nid,no_tail);
                for (size_t k = ind_start; k < indirect.size(); ++k) {
                    if (indirect[k].value == yid || indirect[k].value == nid) indirect[k].value = merged;
                    if (indirect[k].addr_id == yid || indirect[k].addr_id == nid) indirect[k].addr_id = merged;
                }
                results[i] = {merged, SelectBase(choice.condition, yes_res[i], no_res[i])};
            }
        }
        return;
    }
    EmitMemoryLeaf(store,space,addr,source,direct,direct_delta,has_direct_delta,count,results);
}

void Translation::MemoryPath(bool store, Storage space, Id addr, Id allowed, uint32_t source, bool direct,
                             uint32_t direct_delta, bool has_direct_delta) {
    const bool global = space == Storage::StorageBuffer;
    const Id active = Combine(guard,0,allowed);
    if (global && GuardImpossible(m, active)) return;
    const auto kind = ins.U<73,3>();
    const auto count = kind > 4 ? 1u << (kind-4) : 1u;
    const Id entry_guard = guard;
    const bool conditional = active != m.True;
    Id fallback[4]{};
    if (conditional && !store) for (unsigned i = 0; i < count; ++i) {
        const auto old = Read(ins.D()+i).id;
        fallback[i] = allowed == m.True ? old : m.Select(guard,zero,old);
    }
    const size_t ind_start = indirect.size();
    const size_t pl_start = ptr_lists_.size();
    const Id pre = m.current;
    const Id take = conditional ? m.Fresh() : 0;
    const Id join = conditional ? m.Fresh() : 0;
    size_t arm_mark = 0;
    if (conditional) {
        m.DomPush(pre);
        arm_mark = m.DomMark();
        m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,active,take,join);
        m.Emit(Op::OpLabel,take);
        m.DomPush(take);
    }
    std::array<Value,4> results{};
    EmitMemoryChoice(store,space,addr,active,source,direct,direct_delta,has_direct_delta,count,results);
    if (conditional) m.DomPop(arm_mark);
    if (Failed()) return;
    if (conditional) {
        const Id tail = m.current;
        m.Emit(Op::OpBranch,join);
        m.Emit(Op::OpLabel,join);
        m.DomPush(join);
        if (!store) for (unsigned i = 0; i < count; ++i) {
            const Id body_id = results[i].id ? results[i].id : zero;
            const Id merged = m.Expr(m.U32,Op::OpPhi,body_id,tail,fallback[i],pre);
            for (size_t k = ind_start; k < indirect.size(); ++k) {
                if (indirect[k].value == body_id) indirect[k].value = merged;
                if (indirect[k].addr_id == body_id) indirect[k].addr_id = merged;
            }
            for (size_t k = pl_start; k < ptr_lists_.size(); ++k) {
                if (ptr_lists_[k].loaded_id == body_id) ptr_lists_[k].loaded_id = merged;
            }
            results[i].id = merged;
        }
        guard = m.True;
    }
    if (global && !store && kind >= 4 && ins.Bit<72>()) {
        const bool has_reg_hi = !ins.Bit<91>() || ins.Bit<90>();
        const Id low = Read(ins.A()).id;
        const Id high = has_reg_hi ? Read(ins.A()+1).id : zero;
        const bool extra = ins.Bit<91>() && !(ins.Bit<90>() && ins.Bit<76>());
        const Id term = extra ? Read(ins.B()&63,true).id : zero;
        const Id upper = extra ? Read((ins.B()&63)+1,true).id : zero;
        const uint32_t opc = ins.Opcode();
        const int32_t mem_disp = (!ins.Bit<91>() && (opc == 0x980u || opc == 0x380u))
                                     ? static_cast<int32_t>(ins.words[1])
                                     : ins.I<40,24>();
        for (unsigned j=0; j<count; ++j) {
            descriptor_words.push_back({results[j].id,low,high,term,upper,uint32_t(mem_disp)+j*4});
        }
    }
    if (!store) for (unsigned i = 0; i < count; ++i) {
        auto& result = results[i];
        if (entry_guard != m.True) {
            const auto prior = Read(ins.D()+i);
            if (prior.Tagged() && result.Tagged())
                result.source = SelectBase(entry_guard,result,prior);
            else if (prior.Tagged() && !result.Tagged()) {
                result.source = prior.source;
                result.condition = guard_key ^ 0x80000000u;
            }
        }
        Write(ins.D()+i,result);
    }
}

} // namespace mariachii::shader::native
