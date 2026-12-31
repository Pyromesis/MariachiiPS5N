// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "cpu/a64_jit_internal.h"

namespace mariachii::cpu {
using namespace a64_jit_internal;

namespace a64_jit_internal {

void MariachiiSimdCrypto(CpuState* st, uint32_t insn) {
    auto rol32 = [](uint32_t v, unsigned s) -> uint32_t { return (v << s) | (v >> (32u - s)); };
    auto ror32 = [](uint32_t v, unsigned s) -> uint32_t { return (v >> s) | (v << (32u - s)); };
    const uint32_t rd = insn & 31u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rm = (insn >> 16) & 31u;

    // 3-register SHA-1 / SHA-256: 0101 1110 000 Rm 0 opcode(14:12) 00 Rn Rd
    if ((insn & 0xFFE08C00u) == 0x5E000000u) {
        const uint32_t opc = (insn >> 12) & 7u;
        uint32_t x[4], y[4], z[4];
        std::memcpy(x, &st->v[rd], 16);
        std::memcpy(y, &st->v[rn], 16);
        std::memcpy(z, &st->v[rm], 16);
        if (opc <= 2u) { // SHA1C (0), SHA1P (1), SHA1M (2)
            uint32_t e = y[0];
            for (int i = 0; i < 4; ++i) {
                uint32_t t = 0;
                if (opc == 0u) t = ((x[2] ^ x[3]) & x[1]) ^ x[3];
                else if (opc == 1u) t = x[1] ^ x[2] ^ x[3];
                else t = (x[1] & x[2]) | ((x[1] | x[2]) & x[3]);
                const uint32_t next_a = e + rol32(x[0], 5u) + t + z[i];
                const uint32_t rot_b = rol32(x[1], 30u);
                e = x[3];
                x[3] = x[2];
                x[2] = rot_b;
                x[1] = x[0];
                x[0] = next_a;
            }
            std::memcpy(&st->v[rd], x, 16);
            return;
        }
        if (opc == 3u) { // SHA1SU0
            uint32_t res[4];
            res[0] = x[2] ^ x[0] ^ z[0];
            res[1] = x[3] ^ x[1] ^ z[1];
            res[2] = y[0] ^ x[2] ^ z[2];
            res[3] = y[1] ^ x[3] ^ z[3];
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        if (opc == 4u || opc == 5u) { // SHA256H (4), SHA256H2 (5)
            uint32_t a[4], b[4];
            if (opc == 4u) {
                std::memcpy(a, x, 16);
                std::memcpy(b, y, 16);
            } else {
                std::memcpy(a, y, 16);
                std::memcpy(b, x, 16);
            }
            for (int i = 0; i < 4; ++i) {
                const uint32_t chs = ((b[1] ^ b[2]) & b[0]) ^ b[2];
                const uint32_t maj = (a[0] & a[1]) | ((a[0] | a[1]) & a[2]);
                const uint32_t s1 = ror32(b[0], 6u) ^ ror32(b[0], 11u) ^ ror32(b[0], 25u);
                const uint32_t s0 = ror32(a[0], 2u) ^ ror32(a[0], 13u) ^ ror32(a[0], 22u);
                const uint32_t t1 = b[3] + s1 + chs + z[i];
                const uint32_t t2 = s0 + maj;
                b[3] = b[2]; b[2] = b[1]; b[1] = b[0]; b[0] = a[3] + t1;
                a[3] = a[2]; a[2] = a[1]; a[1] = a[0]; a[0] = t1 + t2;
            }
            std::memcpy(&st->v[rd], (opc == 4u) ? a : b, 16);
            return;
        }
        if (opc == 6u) { // SHA256SU1
            auto sig1 = [&](uint32_t v) -> uint32_t {
                return ror32(v, 17u) ^ ror32(v, 19u) ^ (v >> 10u);
            };
            const uint32_t t0[4] = {y[1], y[2], y[3], z[0]};
            uint32_t res[4];
            res[0] = x[0] + t0[0] + sig1(z[2]);
            res[1] = x[1] + t0[1] + sig1(z[3]);
            res[2] = x[2] + t0[2] + sig1(res[0]);
            res[3] = x[3] + t0[3] + sig1(res[1]);
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        return;
    }

    // 2-register SHA-1 / SHA-256: 0101 1110 0010 1000 000 opcode(13:12) 10 Rn Rd
    if ((insn & 0xFFFFCC00u) == 0x5E280800u) {
        const uint32_t opc = (insn >> 12) & 3u;
        uint32_t x[4], y[4];
        std::memcpy(x, &st->v[rd], 16);
        std::memcpy(y, &st->v[rn], 16);
        if (opc == 0u) { // SHA1H
            const uint32_t res[4] = {rol32(y[0], 30u), 0u, 0u, 0u};
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        if (opc == 1u) { // SHA1SU1
            uint32_t res[4];
            res[0] = rol32(x[0] ^ y[1], 1u);
            res[1] = rol32(x[1] ^ y[2], 1u);
            res[2] = rol32(x[2] ^ y[3], 1u);
            res[3] = rol32(x[3] ^ res[0], 1u);
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        if (opc == 2u) { // SHA256SU0
            const uint32_t t[4] = {x[1], x[2], x[3], y[0]};
            uint32_t res[4];
            for (int i = 0; i < 4; ++i) {
                const uint32_t sig0 = ror32(t[i], 7u) ^ ror32(t[i], 18u) ^ (t[i] >> 3u);
                res[i] = x[i] + sig0;
            }
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        return;
    }

    // AES single-round / MixColumns: 0100 1110 0010 1000 01 opcode(13:12) 10 Rn Rd
    if ((insn & 0xFFFFCC00u) == 0x4E284800u) {
        static constexpr uint8_t kSbox[256] = {
            0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
            0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
            0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
            0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
            0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
            0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
            0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
            0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
            0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
            0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
            0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
            0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
            0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
            0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
            0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
            0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
        };
        static constexpr uint8_t kInvSbox[256] = {
            0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
            0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
            0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
            0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
            0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
            0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
            0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
            0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
            0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
            0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
            0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
            0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
            0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
            0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
            0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
            0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d,
        };
        static constexpr uint8_t kShiftRows[16] = {0,5,10,15, 4,9,14,3, 8,13,2,7, 12,1,6,11};
        static constexpr uint8_t kInvShiftRows[16] = {0,13,10,7, 4,1,14,11, 8,5,2,15, 12,9,6,3};
        auto xtime = [](uint8_t a) -> uint8_t {
            return static_cast<uint8_t>((a << 1) ^ ((a & 0x80u) ? 0x1Bu : 0u));
        };
        auto gf_mul = [&](uint8_t a, uint8_t b) -> uint8_t {
            uint8_t p = 0;
            for (int i = 0; i < 4; ++i) {
                if (b & 1u) p ^= a;
                a = xtime(a);
                b >>= 1;
            }
            return p;
        };
        const uint32_t opc = (insn >> 12) & 3u;
        uint8_t d[16], n[16], out[16];
        std::memcpy(d, &st->v[rd], 16);
        std::memcpy(n, &st->v[rn], 16);
        if (opc == 0u || opc == 1u) { // AESE / AESD
            uint8_t xored[16];
            for (int i = 0; i < 16; ++i) xored[i] = d[i] ^ n[i];
            if (opc == 0u) {
                for (int i = 0; i < 16; ++i) out[i] = kSbox[xored[kShiftRows[i]]];
            } else {
                for (int i = 0; i < 16; ++i) out[i] = kInvSbox[xored[kInvShiftRows[i]]];
            }
        } else if (opc == 2u) { // AESMC
            for (int c = 0; c < 4; ++c) {
                const uint8_t s0 = n[4 * c + 0], s1 = n[4 * c + 1], s2 = n[4 * c + 2], s3 = n[4 * c + 3];
                const uint8_t x0 = xtime(s0), x1 = xtime(s1), x2 = xtime(s2), x3 = xtime(s3);
                out[4 * c + 0] = x0 ^ x1 ^ s1 ^ s2 ^ s3;
                out[4 * c + 1] = s0 ^ x1 ^ x2 ^ s2 ^ s3;
                out[4 * c + 2] = s0 ^ s1 ^ x2 ^ x3 ^ s3;
                out[4 * c + 3] = x0 ^ s0 ^ s1 ^ s2 ^ x3;
            }
        } else { // AESIMC
            for (int c = 0; c < 4; ++c) {
                const uint8_t s0 = n[4 * c + 0], s1 = n[4 * c + 1], s2 = n[4 * c + 2], s3 = n[4 * c + 3];
                out[4 * c + 0] = gf_mul(s0, 14) ^ gf_mul(s1, 11) ^ gf_mul(s2, 13) ^ gf_mul(s3, 9);
                out[4 * c + 1] = gf_mul(s0, 9)  ^ gf_mul(s1, 14) ^ gf_mul(s2, 11) ^ gf_mul(s3, 13);
                out[4 * c + 2] = gf_mul(s0, 13) ^ gf_mul(s1, 9)  ^ gf_mul(s2, 14) ^ gf_mul(s3, 11);
                out[4 * c + 3] = gf_mul(s0, 11) ^ gf_mul(s1, 13) ^ gf_mul(s2, 9)  ^ gf_mul(s3, 14);
            }
        }
        std::memcpy(&st->v[rd], out, 16);
    }
}


void MariachiiSimdLdStMulti(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool post_idx = ((insn >> 23) & 1u) != 0;
    const bool is_load = ((insn >> 22) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t sz = (insn >> 10) & 3u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rt = insn & 31u;
    int nregs = 0, interleave = 1;
    switch (opc) {
    case 0x0u: nregs = 4; interleave = 4; break;
    case 0x2u: nregs = 4; interleave = 1; break;
    case 0x4u: nregs = 3; interleave = 3; break;
    case 0x6u: nregs = 3; interleave = 1; break;
    case 0x7u: nregs = 1; interleave = 1; break;
    case 0x8u: nregs = 2; interleave = 2; break;
    case 0xAu: nregs = 2; interleave = 1; break;
    default: return;
    }
    const int reg_bytes = is_q ? 16 : 8;
    const int esize = 1 << sz;
    const int elems = reg_bytes / esize;
    const uint64_t addr = (rn == 31u) ? st->sp : st->x[rn];
    uint8_t* mem = st->fastmem_base + addr;
    if (interleave == 1) {
        for (int r = 0; r < nregs; ++r) {
            const uint32_t v = (rt + r) & 31u;
            if (is_load) {
                uint8_t tmp[16]{};
                std::memcpy(tmp, mem + r * reg_bytes, static_cast<size_t>(reg_bytes));
                std::memcpy(&st->v[v], tmp, 16);
            } else {
                std::memcpy(mem + r * reg_bytes, &st->v[v], static_cast<size_t>(reg_bytes));
            }
        }
    } else {
        uint8_t regs[4][16]{};
        if (!is_load) {
            for (int r = 0; r < nregs; ++r) std::memcpy(regs[r], &st->v[(rt + r) & 31u], 16);
        }
        size_t off = 0;
        for (int e = 0; e < elems; ++e) {
            for (int r = 0; r < nregs; ++r) {
                if (is_load) std::memcpy(regs[r] + e * esize, mem + off, static_cast<size_t>(esize));
                else std::memcpy(mem + off, regs[r] + e * esize, static_cast<size_t>(esize));
                off += static_cast<size_t>(esize);
            }
        }
        if (is_load) {
            for (int r = 0; r < nregs; ++r) std::memcpy(&st->v[(rt + r) & 31u], regs[r], 16);
        }
    }
    if (is_load) {
        if (st->read_watch_table != nullptr && st->read_watch_fn != nullptr && rn != 31u) {
            const uint64_t bytes = static_cast<uint64_t>(nregs * reg_bytes);
            const uint64_t b0 = addr >> kReadWatchShift;
            const uint64_t b1 = (addr + (bytes > 0u ? bytes - 1ull : 0ull)) >> kReadWatchShift;
            for (uint64_t b = b0; b <= b1; ++b) {
                if (st->read_watch_table[b & kReadWatchMask] != 0u) {
                    st->read_watch_fn(addr, st->read_watch_ctx);
                    break;
                }
            }
        }
    } else {
        uint8_t* dp = (st->dirty_pages_ptr != nullptr) ? *st->dirty_pages_ptr : st->dirty_pages;
        if (dp != nullptr) {
            MarkGuestDirtyPages(dp, addr, static_cast<uint64_t>(nregs * reg_bytes));
        }
    }
    if (post_idx) {
        const uint64_t delta = (rm == 31u) ? static_cast<uint64_t>(nregs * reg_bytes) : st->x[rm];
        if (rn == 31u) st->sp += delta;
        else st->x[rn] += delta;
    }
}


} // namespace a64_jit_internal

InsnEmitStatus A64Jit::TryEmitSimdLdStFastInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28i. AdvSIMD Load/Store Single Structure: LD1/ST1/LD1R (and LD2..4/ST2..4 single)
        if ((insn & 0xBF9F0000u) == 0x0D000000u || (insn & 0xBF800000u) == 0x0D800000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool post_idx = ((insn >> 23) & 1u) != 0;
            const bool is_load = ((insn >> 22) & 1u) != 0;
            const uint32_t r_bit = (insn >> 21) & 1u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 13) & 7u;
            const uint32_t s_bit = (insn >> 12) & 1u;
            const uint32_t sz = (insn >> 10) & 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            const uint32_t regs = (((opc & 1u) << 1) | r_bit) + 1u; // 00->1, 01->2, 10->3, 11->4
            const uint32_t scale_grp = opc >> 1; // 0=B, 1=H, 2=S/D, 3=replicate(LD1R..LD4R)

            uint32_t ebytes = 0;
            uint32_t elem_idx = 0;
            bool is_rep = false;
            if (scale_grp == 0) {
                ebytes = 1;
                elem_idx = (static_cast<uint32_t>(is_q) << 3) | (s_bit << 2) | sz;
            } else if (scale_grp == 1 && (sz & 1u) == 0) {
                ebytes = 2;
                elem_idx = (static_cast<uint32_t>(is_q) << 2) | (s_bit << 1) | (sz >> 1);
            } else if (scale_grp == 2 && (sz & 1u) == 0) {
                ebytes = 4;
                elem_idx = (static_cast<uint32_t>(is_q) << 1) | s_bit;
            } else if (scale_grp == 2 && (sz & 1u) == 1 && s_bit == 0) {
                ebytes = 8;
                elem_idx = static_cast<uint32_t>(is_q);
            } else if (scale_grp == 3 && is_load) {
                is_rep = true;
                ebytes = 1u << sz;
            }

            if (ebytes != 0) {
                Reg base_r = RCX;
                if (post_idx) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                } else {
                    base_r = cx.ReadGuestRegRef(rn, RCX, true, true);
                }
                for (uint32_t r = 0; r < regs; ++r) {
                    const uint32_t vr = (rt + r) & 31u;
                    const int32_t disp = static_cast<int32_t>(r * ebytes);
                    if (is_rep) {
                        if (ebytes == 8) e.LoadIndexed64(RAX, R15, base_r, disp);
                        else if (ebytes == 4) {
                            e.LoadIndexed32(RAX, R15, base_r, disp);
                            e.Mov(RDX, RAX, false); e.ShlImm(RDX, 32, true); e.Or(RAX, RDX, true);
                        } else if (ebytes == 2) {
                            e.LoadIndexed16Zx(RAX, R15, base_r, disp);
                            e.MovImm64(RDX, 0x0001000100010001ull); e.Imul(RAX, RDX, true);
                        } else {
                            e.LoadIndexed8Zx(RAX, R15, base_r, disp);
                            e.MovImm64(RDX, 0x0101010101010101ull); e.Imul(RAX, RDX, true);
                        }
                        if (is_q) {
                            const Xmm xd = (cx.IsPinnedV(vr)) ? cx.PinnedV(vr) : XMM0;
                            e.MovGprToXmm(xd, RAX, true);
                            e.Punpcklqdq(xd, xd);
                            if (!cx.IsPinnedV(vr)) e.MovdquStore(R14, kOffVMem(vr), XMM0);
                        } else {
                            cx.EmitStoreGprToV64ZeroHi(vr, RAX);
                        }
                    } else if (ebytes == 4 || ebytes == 8) {
                        if (is_load) {
                            if (ebytes == 8) e.LoadIndexed64(RAX, R15, base_r, disp);
                            else e.LoadIndexed32(RAX, R15, base_r, disp);
                            const Xmm xd = (cx.IsPinnedV(vr)) ? cx.PinnedV(vr) : (e.MovdquLoad(XMM0, R14, kOffVMem(vr)), XMM0);
                            if (ebytes == 8) e.Pinsrq(xd, RAX, static_cast<uint8_t>(elem_idx));
                            else e.Pinsrd(xd, RAX, static_cast<uint8_t>(elem_idx));
                            if (!cx.IsPinnedV(vr)) e.MovdquStore(R14, kOffVMem(vr), XMM0);
                        } else {
                            const Xmm xs = cx.ReadVRef128(vr, XMM0);
                            if (ebytes == 8) {
                                e.Pextrq(RAX, xs, static_cast<uint8_t>(elem_idx));
                                e.StoreIndexed64(R15, base_r, disp, RAX);
                            } else {
                                e.Pextrd(RAX, xs, static_cast<uint8_t>(elem_idx));
                                e.StoreIndexed32(R15, base_r, disp, RAX);
                            }
                        }
                    } else {
                        const int32_t boff = static_cast<int32_t>(elem_idx * ebytes);
                        cx.EmitFlushOneV(vr);
                        if (is_load) {
                            if (ebytes == 2) e.LoadIndexed16Zx(RAX, R15, base_r, disp);
                            else e.LoadIndexed8Zx(RAX, R15, base_r, disp);
                            const int32_t qoff = boff & 8;
                            const uint8_t bsh = static_cast<uint8_t>((boff & 7) * 8);
                            const uint64_t mask = (ebytes == 1 ? 0xFFull : 0xFFFFull) << bsh;
                            if (bsh != 0) e.ShlImm(RAX, bsh, true);
                            e.Load64(RDX, R14, kOffVMem(vr) + qoff);
                            e.MovImm64(R8, ~mask);
                            e.And(RDX, R8, true);
                            e.Or(RDX, RAX, true);
                            e.Store64(R14, kOffVMem(vr) + qoff, RDX);
                            cx.EmitReloadOneV(vr);
                        } else {
                            const int32_t qoff = boff & 8;
                            const uint8_t bsh = static_cast<uint8_t>((boff & 7) * 8);
                            e.Load64(RAX, R14, kOffVMem(vr) + qoff);
                            if (bsh != 0) e.ShrImm(RAX, bsh, true);
                            if (ebytes == 2) e.StoreIndexed16(R15, base_r, disp, RAX);
                            else e.StoreIndexed8(R15, base_r, disp, RAX);
                        }
                    }
                }
                if (!is_load) {
                    EmitMarkDirtyPage(e, track_dirty, base_r, 0, regs * ebytes);
                }
                if (post_idx) {
                    if (rm == 31) e.AddImm32(RCX, static_cast<int32_t>(regs * ebytes), true);
                    else { cx.LoadGuestReg(RDX, rm, true); e.Add(RCX, RDX, true); }
                    cx.StoreGuestReg(rn, RCX, true, true);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28j. AdvSIMD Load/Store Multiple Structures: LD1 / ST1 (1..4 registers)
        if ((insn & 0xBF9F0000u) == 0x0C000000u || (insn & 0xBF800000u) == 0x0C800000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool post_idx = ((insn >> 23) & 1u) != 0;
            const bool is_load = ((insn >> 22) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            uint32_t regs = 0;
            if (opc == 7) regs = 1;
            else if (opc == 10) regs = 2;
            else if (opc == 6) regs = 3;
            else if (opc == 2) regs = 4;
            if (regs != 0) {
                const uint32_t stride = is_q ? 16u : 8u;
                cx.LoadGuestReg(RCX, rn, true, true);
                for (uint32_t r = 0; r < regs; ++r) {
                    const uint32_t vr = (rt + r) & 31u;
                    const int32_t disp = static_cast<int32_t>(r * stride);
                    if (is_q) {
                        if (is_load) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, disp);
                            cx.EmitStoreV128(vr, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM0, vr);
                            e.MovdquStoreIndexed(R15, RCX, disp, XMM0);
                        }
                    } else {
                        if (is_load) {
                            e.LoadIndexed64(RAX, R15, RCX, disp);
                            cx.EmitStoreGprToV64ZeroHi(vr, RAX);
                        } else {
                            cx.EmitLoadV64ToGpr(RAX, vr);
                            e.StoreIndexed64(R15, RCX, disp, RAX);
                        }
                    }
                }
                if (!is_load) {
                    EmitMarkDirtyPage(e, track_dirty, RCX, 0, regs * stride);
                }
                if (post_idx) {
                    if (rm == 31) e.AddImm32(RCX, static_cast<int32_t>(regs * stride), true);
                    else { cx.LoadGuestReg(RDX, rm, true); e.Add(RCX, RDX, true); }
                    cx.StoreGuestReg(rn, RCX, true, true);
                }
                return InsnEmitStatus::Continue;
            }
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdLdStMultiCryptoInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28r. AdvSIMD Load/Store Multiple Structures (LD1-4 / ST1-4, optional post-index)
        if ((insn & 0xBFBF0000u) == 0x0C000000u || (insn & 0xBFA00000u) == 0x0C800000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            if (opc == 0x0u || opc == 0x2u || opc == 0x4u || opc == 0x6u ||
                opc == 0x7u || opc == 0x8u || opc == 0xAu) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool post_idx = ((insn >> 23) & 1u) != 0;
                const bool is_load = ((insn >> 22) & 1u) != 0;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t sz = (insn >> 10) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rt = insn & 31u;
                const int reg_bytes = is_q ? 16 : 8;
                auto emit_post_idx = [&](int nregs) {
                    if (!post_idx) return;
                    if (rm == 31u) {
                        e.AddImm32(RCX, nregs * reg_bytes, true);
                    } else {
                        cx.LoadGuestReg(RAX, rm, true);
                        e.Add(RCX, RAX, true);
                    }
                    cx.StoreGuestReg(rn, RCX, true, true);
                };
                // Fast native LD1/ST1 (1..4 registers, interleave == 1)
                if (opc == 0x7u || opc == 0xAu || opc == 0x6u || opc == 0x2u) {
                    const int nregs = (opc == 0x7u) ? 1 : ((opc == 0xAu) ? 2 : ((opc == 0x6u) ? 3 : 4));
                    cx.LoadGuestReg(RCX, rn, true, true);
                    for (int r = 0; r < nregs; ++r) {
                        const uint32_t v = (rt + static_cast<uint32_t>(r)) & 31u;
                        const int32_t disp = r * reg_bytes;
                        if (is_load) {
                            if (is_q) cx.EmitFastLoadV128(v, R15, RCX, disp);
                            else cx.EmitFastLoadVd(v, R15, RCX, disp);
                        } else {
                            if (is_q) cx.EmitFastStoreV128(R15, RCX, disp, v, 0u);
                            else cx.EmitFastStoreVd(R15, RCX, disp, v, 0u);
                        }
                    }
                    if (!is_load && rn != 31u) {
                        EmitMarkDirtyPage(e, track_dirty, RCX, 0, static_cast<uint32_t>(nregs * reg_bytes));
                    }
                    emit_post_idx(nregs);
                    return InsnEmitStatus::Continue;
                }
                // Fast native LD4 / ST4 {Vt..Vt+3.2S / .4S} (4x4 32-bit transpose)
                if (opc == 0x0u && sz == 2u) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    if (is_load) {
                        if (!is_q) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);  // [a0,b0,c0,d0]
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16); // [a1,b1,c1,d1]
                            e.Movdqa(XMM2, XMM0); e.Punpckldq(XMM2, XMM1); // [a0,a1,b0,b1]
                            e.Movdqa(XMM3, XMM0); e.Punpckhdq(XMM3, XMM1); // [c0,c1,d0,d1]
                            e.MovqXmm(XMM0, XMM2); cx.EmitStoreV128((rt + 0u) & 31u, XMM0);
                            e.Psrldq(XMM2, 8);     cx.EmitStoreV128((rt + 1u) & 31u, XMM2);
                            e.MovqXmm(XMM0, XMM3); cx.EmitStoreV128((rt + 2u) & 31u, XMM0);
                            e.Psrldq(XMM3, 8);     cx.EmitStoreV128((rt + 3u) & 31u, XMM3);
                        } else {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16);
                            e.MovdquLoadIndexed(XMM2, R15, RCX, 32);
                            e.MovdquLoadIndexed(XMM3, R15, RCX, 48);
                            e.Movdqa(XMM4, XMM0); e.Punpckldq(XMM4, XMM1); // [a0,a1,b0,b1]
                            e.Movdqa(XMM5, XMM0); e.Punpckhdq(XMM5, XMM1); // [c0,c1,d0,d1]
                            e.Movdqa(XMM0, XMM2); e.Punpckldq(XMM0, XMM3); // [a2,a3,b2,b3]
                            e.Movdqa(XMM1, XMM2); e.Punpckhdq(XMM1, XMM3); // [c2,c3,d2,d3]
                            e.Movdqa(XMM2, XMM4); e.Punpcklqdq(XMM2, XMM0); cx.EmitStoreV128((rt + 0u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM4); e.Punpckhqdq(XMM2, XMM0); cx.EmitStoreV128((rt + 1u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM5); e.Punpcklqdq(XMM2, XMM1); cx.EmitStoreV128((rt + 2u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM5); e.Punpckhqdq(XMM2, XMM1); cx.EmitStoreV128((rt + 3u) & 31u, XMM2);
                        }
                        emit_post_idx(4);
                        return InsnEmitStatus::Continue;
                    } else if (is_q) {
                        cx.EmitLoadV128(XMM0, (rt + 0u) & 31u);
                        cx.EmitLoadV128(XMM1, (rt + 1u) & 31u);
                        cx.EmitLoadV128(XMM2, (rt + 2u) & 31u);
                        cx.EmitLoadV128(XMM3, (rt + 3u) & 31u);
                        e.Movdqa(XMM4, XMM0); e.Punpckldq(XMM4, XMM1);
                        e.Movdqa(XMM5, XMM0); e.Punpckhdq(XMM5, XMM1);
                        e.Movdqa(XMM0, XMM2); e.Punpckldq(XMM0, XMM3);
                        e.Movdqa(XMM1, XMM2); e.Punpckhdq(XMM1, XMM3);
                        e.Movdqa(XMM2, XMM4); e.Punpcklqdq(XMM2, XMM0); e.MovdquStoreIndexed(R15, RCX, 0, XMM2);
                        e.Movdqa(XMM2, XMM4); e.Punpckhqdq(XMM2, XMM0); e.MovdquStoreIndexed(R15, RCX, 16, XMM2);
                        e.Movdqa(XMM2, XMM5); e.Punpcklqdq(XMM2, XMM1); e.MovdquStoreIndexed(R15, RCX, 32, XMM2);
                        e.Movdqa(XMM2, XMM5); e.Punpckhqdq(XMM2, XMM1); e.MovdquStoreIndexed(R15, RCX, 48, XMM2);
                        EmitMarkDirtyPage(e, track_dirty, RCX, 0, 64u);
                        emit_post_idx(4);
                        return InsnEmitStatus::Continue;
                    }
                }
                // Fast native LD2 / ST2 {Vt..Vt+1.8B/.16B/.4H/.8H}
                if (opc == 0x8u && (sz == 0u || sz == 1u)) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    if (is_load) {
                        const uint64_t mlo = (sz == 0u) ? 0x0E0C0A0806040200ull : 0x0D0C090805040100ull;
                        const uint64_t mhi = (sz == 0u) ? 0x0F0D0B0907050301ull : 0x0F0E0B0A07060302ull;
                        EmitLoadConst128(e, XMM3, XMM4, mlo, mhi);
                        if (!is_q) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.Pshufb(XMM0, XMM3);
                            e.MovqXmm(XMM1, XMM0); cx.EmitStoreV128((rt + 0u) & 31u, XMM1);
                            e.Psrldq(XMM0, 8);     cx.EmitStoreV128((rt + 1u) & 31u, XMM0);
                        } else {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16);
                            e.Pshufb(XMM0, XMM3);
                            e.Pshufb(XMM1, XMM3);
                            e.Movdqa(XMM2, XMM0); e.Punpcklqdq(XMM2, XMM1); cx.EmitStoreV128((rt + 0u) & 31u, XMM2);
                            e.Punpckhqdq(XMM0, XMM1);                        cx.EmitStoreV128((rt + 1u) & 31u, XMM0);
                        }
                    } else {
                        cx.EmitLoadV128(XMM0, (rt + 0u) & 31u);
                        cx.EmitLoadV128(XMM1, (rt + 1u) & 31u);
                        e.Movdqa(XMM2, XMM0);
                        if (sz == 0u) e.Punpcklbw(XMM2, XMM1);
                        else e.Punpcklwd(XMM2, XMM1);
                        e.MovdquStoreIndexed(R15, RCX, 0, XMM2);
                        if (!is_q) {
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 16u);
                        } else {
                            e.Movdqa(XMM3, XMM0);
                            if (sz == 0u) e.Punpckhbw(XMM3, XMM1);
                            else e.Punpckhwd(XMM3, XMM1);
                            e.MovdquStoreIndexed(R15, RCX, 16, XMM3);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 32u);
                        }
                    }
                    emit_post_idx(2);
                    return InsnEmitStatus::Continue;
                }
                // Fast native LD2 / ST2 {Vt..Vt+1.2S / .4S}
                if (opc == 0x8u && sz == 2u) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    if (is_load) {
                        if (!is_q) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.Pshufd(XMM1, XMM0, 0x08); e.MovqXmm(XMM1, XMM1); cx.EmitStoreV128((rt + 0u) & 31u, XMM1);
                            e.Pshufd(XMM2, XMM0, 0x0D); e.MovqXmm(XMM2, XMM2); cx.EmitStoreV128((rt + 1u) & 31u, XMM2);
                        } else {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16);
                            e.Movdqa(XMM2, XMM0); e.Shufps(XMM2, XMM1, 0x88); cx.EmitStoreV128((rt + 0u) & 31u, XMM2);
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0xDD); cx.EmitStoreV128((rt + 1u) & 31u, XMM3);
                        }
                    } else {
                        cx.EmitLoadV128(XMM0, (rt + 0u) & 31u);
                        cx.EmitLoadV128(XMM1, (rt + 1u) & 31u);
                        if (!is_q) {
                            e.Movdqa(XMM2, XMM0); e.Punpckldq(XMM2, XMM1); // [a0,b0,a1,b1]
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM2);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 16u);
                        } else {
                            e.Movdqa(XMM2, XMM0); e.Punpckldq(XMM2, XMM1); // [a0,b0,a1,b1]
                            e.Movdqa(XMM3, XMM0); e.Punpckhdq(XMM3, XMM1); // [a2,b2,a3,b3]
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM2);
                            e.MovdquStoreIndexed(R15, RCX, 16, XMM3);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 32u);
                        }
                    }
                    emit_post_idx(2);
                    return InsnEmitStatus::Continue;
                }
                // Fast native LD3 / ST3 {Vt..Vt+2.2S / .4S} (3-component XYZ/RGB/normal de/interleave)
                if (opc == 0x4u && sz == 2u) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    if (is_load) {
                        if (!is_q) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);  // [a0,b0,c0,a1]
                            e.MovsdLoadIndexed(XMM1, R15, RCX, 16);  // [b1,c1,0,0]
                            e.Pshufd(XMM2, XMM0, 0x0C); e.MovqXmm(XMM2, XMM2); cx.EmitStoreV128((rt + 0u) & 31u, XMM2);
                            e.Pshufd(XMM2, XMM0, 0x55); e.Punpckldq(XMM2, XMM1); e.MovqXmm(XMM2, XMM2); cx.EmitStoreV128((rt + 1u) & 31u, XMM2);
                            e.Pshufd(XMM2, XMM0, 0xAA); e.Pshufd(XMM3, XMM1, 0x55); e.Punpckldq(XMM2, XMM3); e.MovqXmm(XMM2, XMM2); cx.EmitStoreV128((rt + 2u) & 31u, XMM2);
                        } else {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);  // [a0,b0,c0,a1]
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16); // [b1,c1,a2,b2]
                            e.MovdquLoadIndexed(XMM2, R15, RCX, 32); // [c2,a3,b3,c3]
                            // v0 = [a0,a1,a2,a3]
                            e.Pshufd(XMM3, XMM0, 0x0C);              // [a0,a1,a0,a0]
                            e.Movdqa(XMM4, XMM1); e.Shufps(XMM4, XMM2, 0x5A); // [a2,a2,a3,a3]
                            e.Shufps(XMM3, XMM4, 0x84); cx.EmitStoreV128((rt + 0u) & 31u, XMM3);
                            // v1 = [b0,b1,b2,b3]
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x01); // [b0,a0,b1,b1]
                            e.Movdqa(XMM4, XMM1); e.Shufps(XMM4, XMM2, 0xAF); // [b2,b2,b3,b3]
                            e.Shufps(XMM3, XMM4, 0x88); cx.EmitStoreV128((rt + 1u) & 31u, XMM3);
                            // v2 = [c0,c1,c2,c3]
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x5A); // [c0,c0,c1,c1]
                            e.Pshufd(XMM4, XMM2, 0xCC);                       // [c2,c3,c2,c3]
                            e.Shufps(XMM3, XMM4, 0x48); cx.EmitStoreV128((rt + 2u) & 31u, XMM3);
                        }
                    } else {
                        cx.EmitLoadV128(XMM0, (rt + 0u) & 31u);
                        cx.EmitLoadV128(XMM1, (rt + 1u) & 31u);
                        cx.EmitLoadV128(XMM2, (rt + 2u) & 31u);
                        if (!is_q) {
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x00); // [a0,a0,b0,b0]
                            e.Movdqa(XMM4, XMM2); e.Shufps(XMM4, XMM0, 0x50); // [c0,c0,a1,a1]
                            e.Shufps(XMM3, XMM4, 0x88);                       // [a0,b0,c0,a1]
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM3);
                            e.Movdqa(XMM3, XMM1); e.Shufps(XMM3, XMM2, 0x55); // [b1,b1,c1,c1]
                            e.Pshufd(XMM3, XMM3, 0x08);                       // [b1,c1,b1,b1]
                            e.MovsdStoreIndexed(R15, RCX, 16, XMM3);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 24u);
                        } else {
                            // Out0 = [a0,b0,c0,a1]
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x00);
                            e.Movdqa(XMM4, XMM2); e.Shufps(XMM4, XMM0, 0x50);
                            e.Shufps(XMM3, XMM4, 0x88);
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM3);
                            // Out1 = [b1,c1,a2,b2]
                            e.Movdqa(XMM3, XMM1); e.Shufps(XMM3, XMM2, 0x55);
                            e.Movdqa(XMM4, XMM0); e.Shufps(XMM4, XMM1, 0xAA);
                            e.Shufps(XMM3, XMM4, 0x88);
                            e.MovdquStoreIndexed(R15, RCX, 16, XMM3);
                            // Out2 = [c2,a3,b3,c3]
                            e.Movdqa(XMM3, XMM2); e.Shufps(XMM3, XMM0, 0xFA);
                            e.Movdqa(XMM4, XMM1); e.Shufps(XMM4, XMM2, 0xFF);
                            e.Shufps(XMM3, XMM4, 0x88);
                            e.MovdquStoreIndexed(R15, RCX, 32, XMM3);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 48u);
                        }
                    }
                    emit_post_idx(3);
                    return InsnEmitStatus::Continue;
                }
                // Fast native LD4 {Vt..Vt+3.4H / .8H} (4-way 16-bit de-interleave transpose)
                if (opc == 0x0u && is_load && sz == 1u) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                    e.MovdquLoadIndexed(XMM1, R15, RCX, 16);
                    e.Movdqa(XMM2, XMM0); e.Punpcklwd(XMM2, XMM1);
                    e.Movdqa(XMM3, XMM0); e.Punpckhwd(XMM3, XMM1);
                    e.Movdqa(XMM0, XMM2); e.Punpcklwd(XMM0, XMM3); // [a0..3 | b0..3]
                    e.Movdqa(XMM1, XMM2); e.Punpckhwd(XMM1, XMM3); // [c0..3 | d0..3]
                    if (!is_q) {
                        e.MovqXmm(XMM2, XMM0); cx.EmitStoreV128((rt + 0u) & 31u, XMM2);
                        e.Psrldq(XMM0, 8);     cx.EmitStoreV128((rt + 1u) & 31u, XMM0);
                        e.MovqXmm(XMM2, XMM1); cx.EmitStoreV128((rt + 2u) & 31u, XMM2);
                        e.Psrldq(XMM1, 8);     cx.EmitStoreV128((rt + 3u) & 31u, XMM1);
                    } else {
                        e.MovdquLoadIndexed(XMM4, R15, RCX, 32);
                        e.MovdquLoadIndexed(XMM5, R15, RCX, 48);
                        e.Movdqa(XMM2, XMM4); e.Punpcklwd(XMM2, XMM5);
                        e.Movdqa(XMM3, XMM4); e.Punpckhwd(XMM3, XMM5);
                        e.Movdqa(XMM4, XMM2); e.Punpcklwd(XMM4, XMM3); // [a4..7 | b4..7]
                        e.Movdqa(XMM5, XMM2); e.Punpckhwd(XMM5, XMM3); // [c4..7 | d4..7]
                        e.Movdqa(XMM2, XMM0); e.Punpcklqdq(XMM2, XMM4); cx.EmitStoreV128((rt + 0u) & 31u, XMM2);
                        e.Movdqa(XMM2, XMM0); e.Punpckhqdq(XMM2, XMM4); cx.EmitStoreV128((rt + 1u) & 31u, XMM2);
                        e.Movdqa(XMM2, XMM1); e.Punpcklqdq(XMM2, XMM5); cx.EmitStoreV128((rt + 2u) & 31u, XMM2);
                        e.Movdqa(XMM2, XMM1); e.Punpckhqdq(XMM2, XMM5); cx.EmitStoreV128((rt + 3u) & 31u, XMM2);
                    }
                    emit_post_idx(4);
                    return InsnEmitStatus::Continue;
                }
                // Fast native ST4 {Vt..Vt+3.4H / .8H} (4-way 16-bit interleave transpose)
                if (opc == 0x0u && !is_load && sz == 1u) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    cx.EmitLoadV128(XMM0, (rt + 0u) & 31u);
                    cx.EmitLoadV128(XMM1, (rt + 1u) & 31u);
                    cx.EmitLoadV128(XMM2, (rt + 2u) & 31u);
                    cx.EmitLoadV128(XMM3, (rt + 3u) & 31u);
                    if (!is_q) {
                        e.Punpcklwd(XMM0, XMM1);
                        e.Punpcklwd(XMM2, XMM3);
                        e.Movdqa(XMM4, XMM0); e.Punpckldq(XMM4, XMM2); e.MovdquStoreIndexed(R15, RCX, 0, XMM4);
                        e.Punpckhdq(XMM0, XMM2);                       e.MovdquStoreIndexed(R15, RCX, 16, XMM0);
                    } else {
                        e.Movdqa(XMM4, XMM0); e.Punpcklwd(XMM4, XMM1);
                        e.Movdqa(XMM5, XMM2); e.Punpcklwd(XMM5, XMM3);
                        e.Punpckhwd(XMM0, XMM1);
                        e.Punpckhwd(XMM2, XMM3);
                        e.Movdqa(XMM1, XMM4); e.Punpckldq(XMM1, XMM5); e.MovdquStoreIndexed(R15, RCX, 0, XMM1);
                        e.Punpckhdq(XMM4, XMM5);                       e.MovdquStoreIndexed(R15, RCX, 16, XMM4);
                        e.Movdqa(XMM1, XMM0); e.Punpckldq(XMM1, XMM2); e.MovdquStoreIndexed(R15, RCX, 32, XMM1);
                        e.Punpckhdq(XMM0, XMM2);                       e.MovdquStoreIndexed(R15, RCX, 48, XMM0);
                    }
                    if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, is_q ? 64u : 32u);
                    emit_post_idx(4);
                    return InsnEmitStatus::Continue;
                }
                // Fast native LD4 / ST4 {Vt..Vt+3.8B / .16B} (4-way 8-bit de/interleave transpose)
                if (opc == 0x0u && sz == 0u) {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    if (is_load) {
                        EmitLoadConst128(e, XMM4, XMM5, 0x0D0905010C080400ull, 0x0F0B07030E0A0602ull);
                        e.MovdquLoadIndexed(XMM0, R15, RCX, 0);  e.Pshufb(XMM0, XMM4);
                        e.MovdquLoadIndexed(XMM1, R15, RCX, 16); e.Pshufb(XMM1, XMM4);
                        if (!is_q) {
                            e.Movdqa(XMM2, XMM0); e.Punpckldq(XMM2, XMM1);
                            e.Movdqa(XMM3, XMM0); e.Punpckhdq(XMM3, XMM1);
                            e.MovqXmm(XMM0, XMM2); cx.EmitStoreV128((rt + 0u) & 31u, XMM0);
                            e.Psrldq(XMM2, 8);     cx.EmitStoreV128((rt + 1u) & 31u, XMM2);
                            e.MovqXmm(XMM0, XMM3); cx.EmitStoreV128((rt + 2u) & 31u, XMM0);
                            e.Psrldq(XMM3, 8);     cx.EmitStoreV128((rt + 3u) & 31u, XMM3);
                        } else {
                            e.MovdquLoadIndexed(XMM2, R15, RCX, 32); e.Pshufb(XMM2, XMM4);
                            e.MovdquLoadIndexed(XMM3, R15, RCX, 48); e.Pshufb(XMM3, XMM4);
                            e.Movdqa(XMM4, XMM0); e.Punpckldq(XMM4, XMM1);
                            e.Movdqa(XMM5, XMM0); e.Punpckhdq(XMM5, XMM1);
                            e.Movdqa(XMM0, XMM2); e.Punpckldq(XMM0, XMM3);
                            e.Movdqa(XMM1, XMM2); e.Punpckhdq(XMM1, XMM3);
                            e.Movdqa(XMM2, XMM4); e.Punpcklqdq(XMM2, XMM0); cx.EmitStoreV128((rt + 0u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM4); e.Punpckhqdq(XMM2, XMM0); cx.EmitStoreV128((rt + 1u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM5); e.Punpcklqdq(XMM2, XMM1); cx.EmitStoreV128((rt + 2u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM5); e.Punpckhqdq(XMM2, XMM1); cx.EmitStoreV128((rt + 3u) & 31u, XMM2);
                        }
                    } else {
                        cx.EmitLoadV128(XMM0, (rt + 0u) & 31u);
                        cx.EmitLoadV128(XMM1, (rt + 1u) & 31u);
                        cx.EmitLoadV128(XMM2, (rt + 2u) & 31u);
                        cx.EmitLoadV128(XMM3, (rt + 3u) & 31u);
                        if (!is_q) {
                            e.Punpcklbw(XMM0, XMM1);
                            e.Punpcklbw(XMM2, XMM3);
                            e.Movdqa(XMM4, XMM0); e.Punpcklwd(XMM4, XMM2); e.MovdquStoreIndexed(R15, RCX, 0, XMM4);
                            e.Punpckhwd(XMM0, XMM2);                       e.MovdquStoreIndexed(R15, RCX, 16, XMM0);
                        } else {
                            e.Movdqa(XMM4, XMM0); e.Punpcklbw(XMM4, XMM1);
                            e.Movdqa(XMM5, XMM2); e.Punpcklbw(XMM5, XMM3);
                            e.Punpckhbw(XMM0, XMM1);
                            e.Punpckhbw(XMM2, XMM3);
                            e.Movdqa(XMM1, XMM4); e.Punpcklwd(XMM1, XMM5); e.MovdquStoreIndexed(R15, RCX, 0, XMM1);
                            e.Punpckhwd(XMM4, XMM5);                       e.MovdquStoreIndexed(R15, RCX, 16, XMM4);
                            e.Movdqa(XMM1, XMM0); e.Punpcklwd(XMM1, XMM2); e.MovdquStoreIndexed(R15, RCX, 32, XMM1);
                            e.Punpckhwd(XMM0, XMM2);                       e.MovdquStoreIndexed(R15, RCX, 48, XMM0);
                        }
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, is_q ? 64u : 32u);
                    }
                    emit_post_idx(4);
                    return InsnEmitStatus::Continue;
                }
                // Sync pinned base/index registers into CpuState before calling helper
                cx.LoadGuestReg(RAX, rn, true, true);
                if (rn == 31u) e.Store64(R14, kOffSp, RAX);
                else e.Store64(R14, kOffX(rn), RAX);
                if (post_idx && rm != 31u) {
                    cx.LoadGuestReg(RAX, rm, true);
                    e.Store64(R14, kOffX(rm), RAX);
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdLdStMulti), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                if (post_idx) {
                    if (rn == 31u) { e.Load64(RAX, R14, kOffSp); cx.StoreGuestReg(31u, RAX, true, true); }
                    else { e.Load64(RAX, R14, kOffX(rn)); cx.StoreGuestReg(rn, RAX, true); }
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28r. ARMv8.0 Cryptographic Extension (SHA-1, SHA-256, AES)
        if (((insn & 0xFFE08C00u) == 0x5E000000u && (((insn >> 12) & 7u) <= 6u)) ||
            ((insn & 0xFFFFCC00u) == 0x5E280800u && (((insn >> 12) & 3u) <= 2u)) ||
            ((insn & 0xFFFFCC00u) == 0x4E284800u)) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdCrypto), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }
    return InsnEmitStatus::NotHandled;
}

} // namespace mariachii::cpu
