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

void MariachiiSimd3SameInt(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t a[16], b[16], d[16];
    std::memcpy(a, &st->v[rn], 16);
    std::memcpy(b, &st->v[rm], 16);
    std::memcpy(d, &st->v[rd], 16);
    const int esize = 1 << sz;
    const int nbytes = is_scalar ? esize : (is_q ? 16 : 8);
    const int lanes = is_scalar ? 1 : (nbytes / esize);
    const uint64_t emask = (esize == 8) ? ~0ull : ((1ull << (esize * 8)) - 1ull);
    const int bits = esize * 8;
    uint8_t out[16]{};
    bool saturated = false;
    if (!is_scalar && (opc == 0x14u || opc == 0x15u || (opc == 0x17u && !is_u))) {
        const int half = lanes / 2;
        for (int i = 0; i < lanes; ++i) {
            const uint8_t* src = (i < half) ? a : b;
            const int pair_idx = (i < half) ? (i * 2) : ((i - half) * 2);
            uint64_t ua = 0, ub = 0;
            std::memcpy(&ua, src + pair_idx * esize, static_cast<size_t>(esize));
            std::memcpy(&ub, src + (pair_idx + 1) * esize, static_cast<size_t>(esize));
            const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
            const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
            uint64_t r = 0;
            if (opc == 0x17u) r = ua + ub; // ADDP
            else if (opc == 0x14u) r = is_u ? (ua > ub ? ua : ub) : static_cast<uint64_t>(sa > sb ? sa : sb); // UMAXP/SMAXP
            else r = is_u ? (ua < ub ? ua : ub) : static_cast<uint64_t>(sa < sb ? sa : sb); // UMINP/SMINP
            r &= emask;
            std::memcpy(out + i * esize, &r, static_cast<size_t>(esize));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }
    for (int i = 0; i < lanes; ++i) {
        uint64_t ua = 0, ub = 0, ud = 0;
        std::memcpy(&ua, a + i * esize, static_cast<size_t>(esize));
        std::memcpy(&ub, b + i * esize, static_cast<size_t>(esize));
        std::memcpy(&ud, d + i * esize, static_cast<size_t>(esize));
        const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
        const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
        uint64_t r = 0;
        switch (opc) {
        case 0x00u: { // SHADD / UHADD
            if (is_u) r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + ub) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + sb) >> 1);
            break;
        }
        case 0x01u: { // SQADD / UQADD
            if (is_u) {
                const __uint128_t s = static_cast<__uint128_t>(ua) + ub;
                if (s > emask) { r = emask; saturated = true; }
                else r = static_cast<uint64_t>(s);
            } else {
                const __int128_t s = static_cast<__int128_t>(sa) + sb;
                const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                if (s > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else if (s < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else r = static_cast<uint64_t>(s);
            }
            break;
        }
        case 0x02u: { // SRHADD / URHADD
            if (is_u) r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + ub + 1) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + sb + 1) >> 1);
            break;
        }
        case 0x04u: { // SHSUB / UHSUB
            if (is_u) r = static_cast<uint64_t>((static_cast<__int128_t>(ua) - static_cast<__int128_t>(ub)) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) - sb) >> 1);
            break;
        }
        case 0x05u: { // SQSUB / UQSUB
            if (is_u) {
                if (ua < ub) { r = 0ull; saturated = true; }
                else r = ua - ub;
            } else {
                const __int128_t s = static_cast<__int128_t>(sa) - sb;
                const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                if (s > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else if (s < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else r = static_cast<uint64_t>(s);
            }
            break;
        }
        case 0x06u: r = (is_u ? (ua > ub) : (sa > sb)) ? emask : 0ull; break;   // CMGT / CMHI
        case 0x07u: r = (is_u ? (ua >= ub) : (sa >= sb)) ? emask : 0ull; break; // CMGE / CMHS
        case 0x0Eu: { // SABD / UABD
            if (is_u) r = (ua >= ub) ? (ua - ub) : (ub - ua);
            else {
                const __int128_t diff = static_cast<__int128_t>(sa) - sb;
                r = static_cast<uint64_t>(diff < 0 ? -diff : diff);
            }
            break;
        }
        case 0x0Fu: { // SABA / UABA
            uint64_t ad = 0;
            if (is_u) ad = (ua >= ub) ? (ua - ub) : (ub - ua);
            else {
                const __int128_t diff = static_cast<__int128_t>(sa) - sb;
                ad = static_cast<uint64_t>(diff < 0 ? -diff : diff);
            }
            r = ud + ad;
            break;
        }
        case 0x11u: r = (is_u ? (ua == ub) : ((ua & ub) != 0)) ? emask : 0ull; break; // CMEQ / CMTST
        case 0x0Cu: r = is_u ? (ua > ub ? ua : ub) : static_cast<uint64_t>(sa > sb ? sa : sb); break; // UMAX/SMAX
        case 0x0Du: r = is_u ? (ua < ub ? ua : ub) : static_cast<uint64_t>(sa < sb ? sa : sb); break; // UMIN/SMIN
        case 0x10u: r = is_u ? (ua - ub) : (ua + ub); break;                    // SUB / ADD
        case 0x13u: // MUL (U=0) / PMUL (U=1, sz=0: 8-bit GF(2) polynomial multiply)
            if (is_u) {
                uint64_t pr = 0;
                for (int bit = 0; bit < bits; ++bit) {
                    if ((ub >> bit) & 1ull) pr ^= (ua << bit);
                }
                r = pr;
            } else {
                r = ua * ub;
            }
            break;
        case 0x12u: r = is_u ? (ud - ua * ub) : (ud + ua * ub); break;          // MLS / MLA
        case 0x08u: // SSHL / USHL
        case 0x09u: // SQSHL / UQSHL
        case 0x0Au: // SRSHL / URSHL
        case 0x0Bu: { // SQRSHL / UQRSHL
            const int sh = static_cast<int8_t>(ub & 0xFFu);
            const bool rounding = (opc == 0x0Au || opc == 0x0Bu);
            const bool saturating = (opc == 0x09u || opc == 0x0Bu);
            if (sh >= 0) {
                if (!saturating) {
                    r = (sh >= bits) ? 0ull : (ua << sh);
                } else if (is_u) {
                    if (ua == 0ull) {
                        r = 0ull;
                    } else if (sh >= bits) {
                        r = emask;
                        saturated = true;
                    } else {
                        const __uint128_t val = static_cast<__uint128_t>(ua) << sh;
                        if (val > emask) { r = emask; saturated = true; }
                        else r = static_cast<uint64_t>(val);
                    }
                } else {
                    const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                    const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                    if (sa == 0) {
                        r = 0ull;
                    } else if (sh >= bits) {
                        r = static_cast<uint64_t>(sa > 0 ? smax : smin);
                        saturated = true;
                    } else {
                        const __int128_t val = static_cast<__int128_t>(
                            static_cast<__uint128_t>(static_cast<__int128_t>(sa)) << sh);
                        if (val > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                        else if (val < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                        else r = static_cast<uint64_t>(val);
                    }
                }
            } else {
                const int rsh = -sh;
                if (is_u) {
                    if (rsh < bits) {
                        const __uint128_t round = rounding ? (static_cast<__uint128_t>(1) << (rsh - 1)) : 0;
                        r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + round) >> rsh);
                    } else if (rsh == bits && rounding) {
                        r = (ua >> (bits - 1)) & 1ull;
                    } else {
                        r = 0ull;
                    }
                } else {
                    if (rsh < bits) {
                        const __int128_t round = rounding ? (static_cast<__int128_t>(1) << (rsh - 1)) : 0;
                        r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + round) >> rsh);
                    } else {
                        r = rounding ? 0ull : static_cast<uint64_t>(sa < 0 ? -1ll : 0ll);
                    }
                }
            }
            break;
        }
        case 0x16u: { // SQDMULH (U=0) / SQRDMULH (U=1), sz=1 (16-bit) or sz=2 (32-bit)
            const __int128_t round = is_u ? (static_cast<__int128_t>(1) << (bits - 1)) : 0;
            const __int128_t prod = (static_cast<__int128_t>(sa) * sb * 2 + round) >> bits;
            const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
            const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
            if (prod > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
            else if (prod < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
            else r = static_cast<uint64_t>(prod);
            break;
        }
        default: break;
        }
        r &= emask;
        std::memcpy(out + i * esize, &r, static_cast<size_t>(esize));
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}

void MariachiiSimdDotProd(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const bool by_elem = ((insn >> 24) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const uint32_t idx = (((insn >> 11) & 1u) << 1) | ((insn >> 21) & 1u);
    uint8_t src_n[16], src_m[16];
    uint32_t dst[4]{}, out[4]{};
    std::memcpy(src_n, &st->v[rn], 16);
    std::memcpy(src_m, &st->v[rm], 16);
    std::memcpy(dst, &st->v[rd], 16);
    const uint32_t lanes = q ? 4u : 2u;
    for (uint32_t i = 0; i < lanes; ++i) {
        uint32_t acc = dst[i];
        const uint32_t m_base = by_elem ? (idx * 4u) : (i * 4u);
        for (uint32_t k = 0; k < 4u; ++k) {
            if (is_u) {
                acc += static_cast<uint32_t>(src_n[i * 4u + k]) *
                       static_cast<uint32_t>(src_m[m_base + k]);
            } else {
                const int32_t a = static_cast<int8_t>(src_n[i * 4u + k]);
                const int32_t b = static_cast<int8_t>(src_m[m_base + k]);
                acc += static_cast<uint32_t>(a * b);
            }
        }
        out[i] = acc;
    }
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD 2-reg misc decode: FCVT{N,M,A,P,Z}{S,U} rounding mode, or -1.
inline int ArmSimdFcvtMode(uint32_t opc, bool sz_hi) {
    if (opc == 0x1Au) return sz_hi ? 1 : 0;
    if (opc == 0x1Bu) return sz_hi ? 3 : 2;
    if (opc == 0x1Cu && !sz_hi) return 4;
    return -1;
}
// FRINT{N(0),P(1),M(2),Z(3),A(4),I(5),X(6)} rounding mode, or -1.
inline int ArmSimdFrintMode(uint32_t opc, bool u, bool sz_hi) {
    if (opc == 0x18u && !u) return sz_hi ? 1 : 0;
    if (opc == 0x19u && !u) return sz_hi ? 3 : 2;
    if (opc == 0x18u && u && !sz_hi) return 4;
    if (opc == 0x19u && u) return sz_hi ? 5 : 6; // sz_hi=1: FRINTI, sz_hi=0: FRINTX
    return -1;
}

extern "C" uint32_t MariachiiReadFpsr(CpuState* st, A64Jit* jit) {
    // Only mark FPSR-exact observation when MRS FPSR executes under a non-default FPCR
    // (FZ/DN/RMode != 0). Standard C/C++ runtime fegetenv() reads FPSR once at boot with
    // FPCR==0 before setting FPCR.FZ=1; treating that boot read as an exact-FPSR inspection
    // would permanently disable native SSE/AVX + BorrowScope for the entire session.
    const uint32_t fpcr_nondef =
        st->fpcr & (fp_exact::kFpcrFz | fp_exact::kFpcrDn | fp_exact::kFpcrRModeMask);
    if (jit != nullptr && fpcr_nondef != 0u) {
        if (!jit->FpsrObserved()) {
            jit->NoteFpsrObserved();
            platform::Log("a64_jit: MRS FPSR first observed | fpcr=0x%x pc=0x%llx lr=0x%llx",
                          st->fpcr, static_cast<unsigned long long>(st->pc),
                          static_cast<unsigned long long>(st->x[30]));
        }
        if ((st->fpcr & (fp_exact::kFpcrFz | fp_exact::kFpcrDn)) != 0u && jit->EnableFpcrExactMode()) {
            platform::Log("a64_jit: EnableFpcrExactMode triggered on MRS FPSR | fpcr=0x%x pc=0x%llx lr=0x%llx",
                          st->fpcr, static_cast<unsigned long long>(st->pc),
                          static_cast<unsigned long long>(st->x[30]));
        }
    }
    fp_exact::FoldLiveMxcsrToState(st);
    _mm_setcsr(st->guest_mxcsr);
    return st->fpsr;
}

extern "C" void MariachiiWriteFpsr(CpuState* st, uint64_t val) {
    st->fpsr = static_cast<uint32_t>(val) & fp_exact::kFpsrWriteMask;
    _mm_setcsr(st->guest_mxcsr);
}

extern "C" uint32_t MariachiiWriteFpcr(CpuState* st, uint64_t val, A64Jit* jit) {
    fp_exact::FoldLiveMxcsrToState(st);
    const uint32_t nv = static_cast<uint32_t>(val) & fp_exact::kFpcrWriteMask;
    st->fpcr = nv;
    st->guest_mxcsr = fp_exact::FpcrToMxcsr(nv);
    _mm_setcsr(st->guest_mxcsr);
    if (jit != nullptr && (nv & (fp_exact::kFpcrFz | fp_exact::kFpcrDn)) != 0u) {
        if (jit->EnableFpcrExactMode()) {
            platform::Log("a64_jit: EnableFpcrExactMode triggered | fpcr=0x%x pc=0x%llx lr=0x%llx fpsr_obs=%d",
                          nv, static_cast<unsigned long long>(st->pc),
                          static_cast<unsigned long long>(st->x[30]),
                          jit->FpsrObserved() ? 1 : 0);
            return 1u;
        }
    }
    return 0u;
}

// UCVTF from a 64-bit register: CVTSI2SS/SD is signed only. Returns the result's bit pattern.
extern "C" [[maybe_unused]] uint64_t MariachiiU64ToFp(uint64_t x, uint32_t is_d) {
    uint64_t out = 0;
    if (is_d != 0u) {
        const double d = static_cast<double>(x);
        std::memcpy(&out, &d, 8);
    } else {
        const float f = static_cast<float>(x);
        std::memcpy(&out, &f, 4);
    }
    return out;
}

// Scalar FRINTA: exact ARMv8-A ties-away with FPCR/FPSR support.
extern "C" [[maybe_unused]] void MariachiiScalarFrinta(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t rn = (insn >> 5) & 31u, rd = insn & 31u;
    uint64_t out = 0;
    if (((insn >> 22) & 1u) != 0) {
        uint64_t d = 0;
        std::memcpy(&d, &st->v[rn][0], 8);
        out = fp_exact::FpRoundInt<uint64_t>(d, 4, st->fpcr, st->fpsr);
    } else {
        uint32_t f = 0;
        std::memcpy(&f, &st->v[rn][0], 4);
        out = fp_exact::FpRoundInt<uint32_t>(f, 4, st->fpcr, st->fpsr);
    }
    st->v[rd][0] = out;
    st->v[rd][1] = 0;
}

// AdvSIMD 3-Same FP catch-all (FADD/FSUB/FMUL/FMULX/FDIV/FMLA/FMLS/FADDP/FMAX/FMIN/FMAXP/FMINP/FMAXNMP/FMINNMP/FCM*/FABD for 2S/4S/2D + scalar)
extern "C" void MariachiiSimd3SameFp(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_d = ((insn >> 22) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;

    uint8_t out[16]{};
    if (!is_d) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        uint32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x1Au && !u && !sz_hi) r[i] = fp_exact::FpAdd<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && !u && sz_hi) r[i] = fp_exact::FpSub<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && u && !sz_hi) {
                const int p = i * 2;
                const uint32_t x = (p < n) ? a[p] : b[p - n];
                const uint32_t y = (p + 1 < n) ? a[p + 1] : b[p + 1 - n];
                r[i] = fp_exact::FpAdd<uint32_t>(x, y, fpcr, fpsr);
            } else if (opc == 0x1Bu && u && !sz_hi) r[i] = fp_exact::FpMul<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Bu && !u && !sz_hi) r[i] = fp_exact::FpMulX<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && u && !sz_hi) r[i] = fp_exact::FpDiv<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && !sz_hi) r[i] = fp_exact::FpRecps<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRsqrts<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && !sz_hi) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && sz_hi) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i] ^ 0x80000000u, b[i], fpcr, fpsr);
            else if (opc == 0x1Eu && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], true, false, fpcr, fpsr);
            else if (opc == 0x1Eu && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], false, false, fpcr, fpsr);
            else if (opc == 0x18u && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], true, true, fpcr, fpsr);
            else if (opc == 0x18u && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], false, true, fpcr, fpsr);
            else if (opc == 0x18u && u && !sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], true, true, fpcr, fpsr);
            } else if (opc == 0x18u && u && sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], false, true, fpcr, fpsr);
            } else if (opc == 0x1Eu && u && !sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], true, false, fpcr, fpsr);
            } else if (opc == 0x1Eu && u && sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], false, false, fpcr, fpsr);
            } else if (opc == 0x1Au && u && sz_hi) r[i] = fp_exact::FpAbd<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Cu && !u && !sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 0, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Cu && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 1, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Cu && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 2, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Du && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 3, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Du && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 4, fpcr, fpsr) ? ~0u : 0u;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (q || is_scalar) {
        const int n = is_scalar ? 1 : 2;
        uint64_t a[2]{}, b[2]{}, d[2]{}, r[2]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x1Au && !u && !sz_hi) r[i] = fp_exact::FpAdd<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && !u && sz_hi) r[i] = fp_exact::FpSub<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && u && !sz_hi) r[i] = (i == 0) ? fp_exact::FpAdd<uint64_t>(a[0], a[1], fpcr, fpsr) : fp_exact::FpAdd<uint64_t>(b[0], b[1], fpcr, fpsr);
            else if (opc == 0x1Bu && u && !sz_hi) r[i] = fp_exact::FpMul<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Bu && !u && !sz_hi) r[i] = fp_exact::FpMulX<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && u && !sz_hi) r[i] = fp_exact::FpDiv<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && !sz_hi) r[i] = fp_exact::FpRecps<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRsqrts<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && !sz_hi) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && sz_hi) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i] ^ 0x8000000000000000ull, b[i], fpcr, fpsr);
            else if (opc == 0x1Eu && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], true, false, fpcr, fpsr);
            else if (opc == 0x1Eu && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], false, false, fpcr, fpsr);
            else if (opc == 0x1Eu && u && !sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], true, false, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], true, false, fpcr, fpsr);
            else if (opc == 0x1Eu && u && sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], false, false, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], false, false, fpcr, fpsr);
            else if (opc == 0x18u && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], true, true, fpcr, fpsr);
            else if (opc == 0x18u && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], false, true, fpcr, fpsr);
            else if (opc == 0x18u && u && !sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], true, true, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], true, true, fpcr, fpsr);
            else if (opc == 0x18u && u && sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], false, true, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], false, true, fpcr, fpsr);
            else if (opc == 0x1Au && u && sz_hi) r[i] = fp_exact::FpAbd<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Cu && !u && !sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 0, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Cu && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 1, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Cu && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 2, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Du && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 3, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Du && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 4, fpcr, fpsr) ? ~0ull : 0ull;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    }
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD 2-Reg Misc FP catch-all (FABS/FNEG/FSQRT/FRECPE/FRSQRTE/FRECPX/SCVTF/UCVTF/FCVT*/FRINT*/FCM* #0)
extern "C" void MariachiiSimd2RegMiscFp(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const bool is_d = ((insn >> 22) & 1u) != 0;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;

    uint8_t out[16]{};
    if (!is_d) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        uint32_t a[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x0Fu && !u && sz_hi) r[i] = a[i] & 0x7FFFFFFFu;
            else if (opc == 0x0Fu && u && sz_hi) r[i] = a[i] ^ 0x80000000u;
            else if (opc == 0x1Fu && u && sz_hi) r[i] = fp_exact::FpSqrt<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRecpx<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !u && sz_hi) r[i] = fp_exact::FpRecpe<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && u && sz_hi) r[i] = fp_exact::FpRsqrte<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !sz_hi) r[i] = fp_exact::IntToFp<uint32_t>(a[i], 32, 0, u, fpcr, fpsr);
            else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) r[i] = static_cast<uint32_t>(fp_exact::FpToFixed<uint32_t>(a[i], ArmSimdFcvtMode(opc, sz_hi), 0, u, 32, fpcr, fpsr));
            else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) r[i] = fp_exact::FpRoundInt<uint32_t>(a[i], ArmSimdFrintMode(opc, u, sz_hi), fpcr, fpsr);
            else if (opc == 0x0Cu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 2, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Cu && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 1, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Du && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 0, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Du && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 5, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Eu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 6, fpcr, fpsr) ? ~0u : 0u;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (is_scalar || q) {
        const int n = is_scalar ? 1 : 2;
        uint64_t a[2]{}, r[2]{};
        std::memcpy(a, &st->v[rn], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x0Fu && !u && sz_hi) r[i] = a[i] & 0x7FFFFFFFFFFFFFFFull;
            else if (opc == 0x0Fu && u && sz_hi) r[i] = a[i] ^ 0x8000000000000000ull;
            else if (opc == 0x1Fu && u && sz_hi) r[i] = fp_exact::FpSqrt<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRecpx<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !u && sz_hi) r[i] = fp_exact::FpRecpe<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && u && sz_hi) r[i] = fp_exact::FpRsqrte<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !sz_hi) r[i] = fp_exact::IntToFp<uint64_t>(a[i], 64, 0, u, fpcr, fpsr);
            else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) r[i] = fp_exact::FpToFixed<uint64_t>(a[i], ArmSimdFcvtMode(opc, sz_hi), 0, u, 64, fpcr, fpsr);
            else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) r[i] = fp_exact::FpRoundInt<uint64_t>(a[i], ArmSimdFrintMode(opc, u, sz_hi), fpcr, fpsr);
            else if (opc == 0x0Cu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 2, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Cu && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 1, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Du && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 0, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Du && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 5, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Eu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 6, fpcr, fpsr) ? ~0ull : 0ull;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    }
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD Vector & Scalar x Indexed Element (FMUL/FMULX/FMLA/FMLS/MUL/MLA/MLS/SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL/SQDMULL/SQDMLAL/SQDMLSL/SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH)
extern "C" void MariachiiSimdByElem(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t size = (insn >> 22) & 3u;
    const uint32_t L = (insn >> 21) & 1u;
    const uint32_t M = (insn >> 20) & 1u;
    const uint32_t rm_low = (insn >> 16) & 0xFu;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t H = (insn >> 11) & 1u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    const bool is_fp = (opc == 0x1u || opc == 0x5u || opc == 0x9u);
    const bool is_widen = (opc == 0x2u || opc == 0x3u || opc == 0x6u || opc == 0x7u || opc == 0xAu || opc == 0xBu);
    const bool is_qdmulh = (opc == 0xCu || opc == 0xDu || opc == 0xFu);
    bool saturated = false;
    auto sat_s16 = [&](int64_t v) -> int16_t {
        if (v > 32767) { saturated = true; return 32767; }
        if (v < -32768) { saturated = true; return -32768; }
        return static_cast<int16_t>(v);
    };
    auto sat_s32 = [&](__int128 v) -> int32_t {
        if (v > INT32_MAX) { saturated = true; return INT32_MAX; }
        if (v < INT32_MIN) { saturated = true; return INT32_MIN; }
        return static_cast<int32_t>(v);
    };
    auto sat_s64 = [&](__int128 v) -> int64_t {
        if (v > INT64_MAX) { saturated = true; return INT64_MAX; }
        if (v < INT64_MIN) { saturated = true; return INT64_MIN; }
        return static_cast<int64_t>(v);
    };

    uint8_t out[16]{};
    if (is_fp) {
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        if (size == 0u) { // H / 4H / 8H (ARMv8.2-FP16)
            const uint32_t rm = rm_low;
            const uint32_t idx = (H << 2) | (L << 1) | M;
            const int n = is_scalar ? 1 : (q ? 8 : 4);
            uint16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
            std::memcpy(a, &st->v[rn], 16);
            std::memcpy(b, &st->v[rm], 16);
            std::memcpy(d, &st->v[rd], 16);
            const uint16_t s = b[idx & 7u];
            for (int i = 0; i < n; ++i) {
                if (opc == 0x9u && !u) r[i] = fp_exact::FpMul<uint16_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x9u && u) r[i] = fp_exact::FpMulX<uint16_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x1u && !u) r[i] = fp_exact::FpMulAdd<uint16_t>(d[i], a[i], s, fpcr, fpsr);
                else if (opc == 0x5u && !u) r[i] = fp_exact::FpMulAdd<uint16_t>(d[i], static_cast<uint16_t>(a[i] ^ 0x8000u), s, fpcr, fpsr);
            }
            std::memcpy(out, r, static_cast<size_t>(n * 2));
        } else if (size == 2u) { // S / 2S / 4S
            const uint32_t rm = (M << 4) | rm_low;
            const uint32_t idx = (H << 1) | L;
            const int n = is_scalar ? 1 : (q ? 4 : 2);
            uint32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
            std::memcpy(a, &st->v[rn], 16);
            std::memcpy(b, &st->v[rm], 16);
            std::memcpy(d, &st->v[rd], 16);
            const uint32_t s = b[idx & 3u];
            for (int i = 0; i < n; ++i) {
                if (opc == 0x9u && !u) r[i] = fp_exact::FpMul<uint32_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x9u && u) r[i] = fp_exact::FpMulX<uint32_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x1u && !u) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i], s, fpcr, fpsr);
                else if (opc == 0x5u && !u) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i] ^ 0x80000000u, s, fpcr, fpsr);
            }
            std::memcpy(out, r, static_cast<size_t>(n * 4));
        } else if (size == 3u && q) { // D / 2D
            const uint32_t rm = (M << 4) | rm_low;
            const uint32_t idx = H;
            const int n = is_scalar ? 1 : 2;
            uint64_t a[2]{}, b[2]{}, d[2]{}, r[2]{};
            std::memcpy(a, &st->v[rn], 16);
            std::memcpy(b, &st->v[rm], 16);
            std::memcpy(d, &st->v[rd], 16);
            const uint64_t s = b[idx & 1u];
            for (int i = 0; i < n; ++i) {
                if (opc == 0x9u && !u) r[i] = fp_exact::FpMul<uint64_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x9u && u) r[i] = fp_exact::FpMulX<uint64_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x1u && !u) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i], s, fpcr, fpsr);
                else if (opc == 0x5u && !u) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i] ^ 0x8000000000000000ull, s, fpcr, fpsr);
            }
            std::memcpy(out, r, static_cast<size_t>(n * 8));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }

    if (is_widen && size == 1u) { // 4H -> 4S (or scalar H -> S)
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = is_scalar ? 1 : 4;
        const uint8_t* src_n = reinterpret_cast<const uint8_t*>(&st->v[rn]) + ((!is_scalar && q) ? 8 : 0);
        uint16_t a[4]{}, b[8]{};
        uint32_t d[4]{}, r[4]{};
        std::memcpy(a, src_n, 8);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint16_t sb = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0xAu || opc == 0x2u || opc == 0x6u) {
                const uint32_t prod = u ? (static_cast<uint32_t>(a[i]) * static_cast<uint32_t>(sb))
                                        : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a[i])) *
                                                                static_cast<int32_t>(static_cast<int16_t>(sb)));
                if (opc == 0xAu) r[i] = prod;
                else if (opc == 0x2u) r[i] = d[i] + prod;
                else r[i] = d[i] - prod;
            } else { // SQDMULL / SQDMLAL / SQDMLSL (ARM two-step saturation: sat(2*a*b), then sat(acc +/- prod))
                const __int128 dp = static_cast<__int128>(2) *
                                    static_cast<int32_t>(static_cast<int16_t>(a[i])) *
                                    static_cast<int32_t>(static_cast<int16_t>(sb));
                const int32_t prod = sat_s32(dp);
                const __int128 acc = static_cast<int32_t>(d[i]);
                if (opc == 0xBu) r[i] = static_cast<uint32_t>(prod);
                else if (opc == 0x3u) r[i] = static_cast<uint32_t>(sat_s32(acc + prod));
                else r[i] = static_cast<uint32_t>(sat_s32(acc - prod));
            }
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (is_widen && size == 2u) { // 2S -> 2D (or scalar S -> D)
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = is_scalar ? 1 : 2;
        const uint8_t* src_n = reinterpret_cast<const uint8_t*>(&st->v[rn]) + ((!is_scalar && q) ? 8 : 0);
        uint32_t a[2]{}, b[4]{};
        uint64_t d[2]{}, r[2]{};
        std::memcpy(a, src_n, 8);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint32_t sb = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0xAu || opc == 0x2u || opc == 0x6u) {
                const uint64_t prod = u ? (static_cast<uint64_t>(a[i]) * static_cast<uint64_t>(sb))
                                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a[i])) *
                                                                static_cast<int64_t>(static_cast<int32_t>(sb)));
                if (opc == 0xAu) r[i] = prod;
                else if (opc == 0x2u) r[i] = d[i] + prod;
                else r[i] = d[i] - prod;
            } else {
                const __int128 dp = static_cast<__int128>(2) *
                                    static_cast<int64_t>(static_cast<int32_t>(a[i])) *
                                    static_cast<int64_t>(static_cast<int32_t>(sb));
                const int64_t prod = sat_s64(dp);
                const __int128 acc = static_cast<int64_t>(d[i]);
                if (opc == 0xBu) r[i] = static_cast<uint64_t>(prod);
                else if (opc == 0x3u) r[i] = static_cast<uint64_t>(sat_s64(acc + prod));
                else r[i] = static_cast<uint64_t>(sat_s64(acc - prod));
            }
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    } else if (is_qdmulh && size == 1u) { // H / 4H / 8H SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        int16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const int64_t sb = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            const int64_t prod = 2ll * static_cast<int64_t>(a[i]) * sb;
            if (opc == 0xCu && !u) r[i] = sat_s16(prod >> 16);
            else if (opc == 0xDu && !u) r[i] = sat_s16((prod + (1ll << 15)) >> 16);
            else if (opc == 0xDu && u) r[i] = sat_s16(((static_cast<int64_t>(d[i]) << 16) + prod + (1ll << 15)) >> 16);
            else if (opc == 0xFu && u) r[i] = sat_s16(((static_cast<int64_t>(d[i]) << 16) - prod + (1ll << 15)) >> 16);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    } else if (is_qdmulh && size == 2u) { // S / 2S / 4S SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        int32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const __int128 sb = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            const __int128 prod = static_cast<__int128>(2) * static_cast<__int128>(a[i]) * sb;
            if (opc == 0xCu && !u) r[i] = sat_s32(prod >> 32);
            else if (opc == 0xDu && !u) r[i] = sat_s32((prod + (static_cast<__int128>(1) << 31)) >> 32);
            else if (opc == 0xDu && u) r[i] = sat_s32(((static_cast<__int128>(d[i]) << 32) + prod + (static_cast<__int128>(1) << 31)) >> 32);
            else if (opc == 0xFu && u) r[i] = sat_s32(((static_cast<__int128>(d[i]) << 32) - prod + (static_cast<__int128>(1) << 31)) >> 32);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (!is_fp && size == 2u) { // 2S / 4S integer MUL/MLA/MLS
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = q ? 4 : 2;
        uint32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint32_t s = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x8u) r[i] = a[i] * s;
            else if (opc == 0x0u) r[i] = d[i] + a[i] * s;
            else if (opc == 0x4u) r[i] = d[i] - a[i] * s;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (!is_fp && size == 1u) { // 4H / 8H integer MUL/MLA/MLS
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = q ? 8 : 4;
        uint16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint16_t s = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x8u) r[i] = static_cast<uint16_t>(a[i] * s);
            else if (opc == 0x0u) r[i] = static_cast<uint16_t>(d[i] + a[i] * s);
            else if (opc == 0x4u) r[i] = static_cast<uint16_t>(d[i] - a[i] * s);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD Narrow/Widen 2-Reg Misc: XTN/XTN2 (0x12 U=0), SQXTUN (0x12 U=1), SQXTN/UQXTN (0x14), FCVTN/FCVTXN (0x16), FCVTL (0x17)
extern "C" void MariachiiSimdNarrowWiden(CpuState* st, uint32_t insn) {
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool q = !is_scalar && (((insn >> 30) & 1u) != 0);
    const bool u = ((insn >> 29) & 1u) != 0;
    const uint32_t size = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    uint8_t out[16]{};
    if (q) std::memcpy(out, &st->v[rd], 16); // *2 variants preserve lower 64 bits
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]);
    uint8_t* dst = out + (q ? 8 : 0);

    if (opc == 0x12u || opc == 0x14u) { // XTN / SQXTUN / SQXTN / UQXTN
        if (size > 2u) return;
        const int dst_bytes = 1 << size;
        const int src_bytes = dst_bytes * 2;
        const int lanes = is_scalar ? 1 : (8 / dst_bytes);
        const int src_bits = src_bytes * 8;
        const int dst_bits = dst_bytes * 8;
        bool saturated = false;
        for (int i = 0; i < lanes; ++i) {
            uint64_t uv = 0;
            std::memcpy(&uv, src + i * src_bytes, static_cast<size_t>(src_bytes));
            uint64_t r = uv;
            if (opc == 0x12u && u) { // SQXTUN: signed -> unsigned saturate
                const int64_t sv = static_cast<int64_t>(uv << (64 - src_bits)) >> (64 - src_bits);
                const uint64_t umax = (1ull << dst_bits) - 1ull;
                if (sv < 0) { r = 0ull; saturated = true; }
                else if (static_cast<uint64_t>(sv) > umax) { r = umax; saturated = true; }
                else r = static_cast<uint64_t>(sv);
            } else if (opc == 0x14u && !u) { // SQXTN: signed -> signed saturate
                const int64_t sv = static_cast<int64_t>(uv << (64 - src_bits)) >> (64 - src_bits);
                const int64_t smin = -(1ll << (dst_bits - 1));
                const int64_t smax = (1ll << (dst_bits - 1)) - 1ll;
                if (sv < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else if (sv > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else r = static_cast<uint64_t>(sv);
            } else if (opc == 0x14u && u) { // UQXTN: unsigned -> unsigned saturate
                const uint64_t umax = (1ull << dst_bits) - 1ull;
                if (uv > umax) { r = umax; saturated = true; }
                else r = uv;
            }
            std::memcpy(dst + i * dst_bytes, &r, static_cast<size_t>(dst_bytes));
        }
        if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    } else if (opc == 0x16u || opc == 0x17u) {
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        if (opc == 0x16u && !u && size == 0u) { // FCVTN / FCVTN2 (4S -> 4H)
            uint32_t a[4]{};
            std::memcpy(a, src, 16);
            uint16_t r[4] = {
                fp_exact::FpCvtSToH(a[0], fpcr, fpsr), fp_exact::FpCvtSToH(a[1], fpcr, fpsr),
                fp_exact::FpCvtSToH(a[2], fpcr, fpsr), fp_exact::FpCvtSToH(a[3], fpcr, fpsr)};
            std::memcpy(dst, r, 8);
        } else if (opc == 0x17u && !u && size == 0u) { // FCVTL / FCVTL2 (4H -> 4S)
            uint16_t a[4]{};
            std::memcpy(a, src + (q ? 8 : 0), 8);
            uint32_t r[4] = {
                fp_exact::FpCvtHToS(a[0], fpcr, fpsr), fp_exact::FpCvtHToS(a[1], fpcr, fpsr),
                fp_exact::FpCvtHToS(a[2], fpcr, fpsr), fp_exact::FpCvtHToS(a[3], fpcr, fpsr)};
            std::memcpy(out, r, 16);
        } else if (opc == 0x16u && !u && size == 1u) { // FCVTN / FCVTN2 (2D -> 2S)
            uint64_t a[2]{};
            std::memcpy(a, src, 16);
            uint32_t r[2] = {fp_exact::FpCvtDToS(a[0], fpcr, fpsr), fp_exact::FpCvtDToS(a[1], fpcr, fpsr)};
            std::memcpy(dst, r, 8);
        } else if (opc == 0x16u && u && size == 1u) { // FCVTXN / FCVTXN2 (2D -> 2S / D -> S, round-to-odd)
            if (is_scalar) {
                uint64_t a = 0;
                std::memcpy(&a, src, 8);
                const uint32_t r = fp_exact::FpCvtDToSRoundOdd(a, fpcr, fpsr);
                std::memcpy(out, &r, 4);
            } else {
                uint64_t a[2]{};
                std::memcpy(a, src, 16);
                uint32_t r[2] = {fp_exact::FpCvtDToSRoundOdd(a[0], fpcr, fpsr), fp_exact::FpCvtDToSRoundOdd(a[1], fpcr, fpsr)};
                std::memcpy(dst, r, 8);
            }
        } else if (opc == 0x17u && !u && size == 1u) { // FCVTL / FCVTL2 (2S -> 2D)
            uint32_t a[2]{};
            std::memcpy(a, src + (q ? 8 : 0), 8);
            uint64_t r[2] = {fp_exact::FpCvtSToD(a[0], fpcr, fpsr), fp_exact::FpCvtSToD(a[1], fpcr, fpsr)};
            std::memcpy(out, r, 16);
        }
    }
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD Scalar DUP (element): 0101 1110 000 imm5 000001 Rn Rd
extern "C" void MariachiiSimdScalarDup(CpuState* st, uint32_t insn) {
    const uint32_t imm5 = (insn >> 16) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    size_t esize = 0, idx = 0;
    if (imm5 & 1u) { esize = 1; idx = imm5 >> 1; }
    else if (imm5 & 2u) { esize = 2; idx = imm5 >> 2; }
    else if (imm5 & 4u) { esize = 4; idx = imm5 >> 3; }
    else if (imm5 & 8u) { esize = 8; idx = imm5 >> 4; }
    else return;
    uint8_t out[16]{};
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]);
    std::memcpy(out, src + idx * esize, esize);
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD EXT (extract vector from pair of vectors: 8B / 16B)
extern "C" void MariachiiSimdExt(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t imm4 = (insn >> 11) & 0xFu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const size_t nbytes = q ? 16u : 8u;
    const size_t pos = imm4 & (nbytes - 1u);
    uint8_t cat[32]{};
    std::memcpy(cat, &st->v[rn], nbytes);
    std::memcpy(cat + nbytes, &st->v[rm], nbytes);
    uint8_t out[16]{};
    std::memcpy(out, cat + pos, nbytes);
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD SSHLL / USHLL / SSHLL2 / USHLL2 (including SXTL / UXTL when shift == 0) + 2-reg misc SHLL/SHLL2
extern "C" void MariachiiSimdShll(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if ((insn & 0xBF3FFC00u) == 0x2E213800u) {
        const uint32_t sz = (insn >> 22) & 3u;
        if (sz > 2u) return;
        const int esize = 1 << sz;
        const int dsize = esize * 2;
        const int count = 8 / esize;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0);
        uint8_t out[16]{};
        for (int i = 0; i < count; ++i) {
            uint64_t v = 0;
            std::memcpy(&v, src + i * esize, static_cast<size_t>(esize));
            v <<= (esize * 8);
            std::memcpy(out + i * dsize, &v, static_cast<size_t>(dsize));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t immh = (insn >> 19) & 0xFu;
    const uint32_t immb = (insn >> 16) & 0x7u;
    int esize = 0;
    if (immh & 4u) esize = 4;
    else if (immh & 2u) esize = 2;
    else if (immh & 1u) esize = 1;
    else return;
    const int src_bits = esize * 8;
    const int dst_bytes = esize * 2;
    const int shift = static_cast<int>((immh << 3) | immb) - src_bits;
    const int lanes = 8 / esize;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0);
    uint8_t out[16]{};
    const uint64_t dmask = (dst_bytes == 8) ? ~0ull : ((1ull << (dst_bytes * 8)) - 1ull);
    for (int i = 0; i < lanes; ++i) {
        uint64_t u = 0;
        std::memcpy(&u, src + i * esize, static_cast<size_t>(esize));
        uint64_t res = 0;
        if (is_u) {
            res = (u << shift) & dmask;
        } else {
            const int64_t s = static_cast<int64_t>(u << (64 - src_bits)) >> (64 - src_bits);
            res = (static_cast<uint64_t>(s) << shift) & dmask;
        }
        std::memcpy(out + i * dst_bytes, &res, static_cast<size_t>(dst_bytes));
    }
    std::memcpy(&st->v[rd], out, 16);
}

void MariachiiSimdRev(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    uint8_t dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    const int n = is_q ? 16 : 8;
    if (opc == 0x05u && is_u) {
        for (int i = 0; i < n; ++i) {
            if (sz == 0) {
                dst[i] = static_cast<uint8_t>(~src[i]);
            } else {
                uint8_t b = src[i], r = 0;
                for (int k = 0; k < 8; ++k) r = static_cast<uint8_t>((r << 1) | ((b >> k) & 1u));
                dst[i] = r;
            }
        }
    } else {
        const int cont = (opc == 1u) ? 2 : (is_u ? 4 : 8);
        const int elem = 1 << sz;
        for (int c = 0; c < n; c += cont) {
            for (int e = 0; e < cont; e += elem) {
                const int rev_e = cont - elem - e;
                for (int b = 0; b < elem; ++b) {
                    dst[c + e + b] = src[c + rev_e + b];
                }
            }
        }
    }
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdCnt(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    uint8_t dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    const int n = is_q ? 16 : 8;
    for (int i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(__builtin_popcount(src[i]));
    }
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdScalarPairwise(CpuState* st, uint32_t insn) {
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    std::memcpy(src, &st->v[rn], 16);
    uint64_t out = 0;
    if (!is_u && sz == 3u && opc == 0x1Bu) { // ADDP Dd, Vn.2D
        uint64_t a = 0, b = 0;
        std::memcpy(&a, src, 8);
        std::memcpy(&b, src + 8, 8);
        out = a + b;
    } else if (is_u) {
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        const bool is_d = (sz & 1u) != 0;
        const bool is_min = (sz & 2u) != 0;
        if (!is_d) {
            uint32_t a = 0, b = 0, r = 0;
            std::memcpy(&a, src, 4);
            std::memcpy(&b, src + 4, 4);
            if (opc == 0x0Du) r = fp_exact::FpAdd<uint32_t>(a, b, fpcr, fpsr);
            else if (opc == 0x0Fu) r = fp_exact::FpMaxMin<uint32_t>(a, b, !is_min, false, fpcr, fpsr);
            else if (opc == 0x0Cu) r = fp_exact::FpMaxMin<uint32_t>(a, b, !is_min, true, fpcr, fpsr);
            out = r;
        } else {
            uint64_t a = 0, b = 0, r = 0;
            std::memcpy(&a, src, 8);
            std::memcpy(&b, src + 8, 8);
            if (opc == 0x0Du) r = fp_exact::FpAdd<uint64_t>(a, b, fpcr, fpsr);
            else if (opc == 0x0Fu) r = fp_exact::FpMaxMin<uint64_t>(a, b, !is_min, false, fpcr, fpsr);
            else if (opc == 0x0Cu) r = fp_exact::FpMaxMin<uint64_t>(a, b, !is_min, true, fpcr, fpsr);
            out = r;
        }
    }
    st->v[rd][0] = out;
    st->v[rd][1] = 0;
}

void MariachiiSimdAcrossLanes(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    std::memcpy(src, &st->v[rn], 16);
    const int bytes = is_q ? 16 : 8;
    const int esize = 1 << sz;
    const int lanes = bytes / esize;
    uint64_t acc = 0;
    if (opc == 0x03u || opc == 0x1Bu) {
        int64_t ssum = 0;
        uint64_t usum = 0;
        for (int i = 0; i < lanes; ++i) {
            if (sz == 0) {
                if (is_u) usum += src[i];
                else ssum += static_cast<int8_t>(src[i]);
            } else if (sz == 1) {
                uint16_t v = 0; std::memcpy(&v, src + i * 2, 2);
                if (is_u) usum += v;
                else ssum += static_cast<int16_t>(v);
            } else if (sz == 2) {
                uint32_t v = 0; std::memcpy(&v, src + i * 4, 4);
                if (is_u) usum += v;
                else ssum += static_cast<int32_t>(v);
            }
        }
        acc = is_u ? usum : static_cast<uint64_t>(ssum);
        if (opc == 0x1Bu) {
            if (sz == 0) acc &= 0xFFull;
            else if (sz == 1) acc &= 0xFFFFull;
            else if (sz == 2) acc &= 0xFFFFFFFFull;
        } else {
            if (sz == 0) acc &= 0xFFFFull;
            else if (sz == 1) acc &= 0xFFFFFFFFull;
        }
    } else if (opc == 0x0Au || opc == 0x1Au) {
        const bool is_min = (opc == 0x1Au);
        for (int i = 0; i < lanes; ++i) {
            uint64_t uv = 0;
            int64_t sv = 0;
            if (sz == 0) { uv = src[i]; sv = static_cast<int8_t>(src[i]); }
            else if (sz == 1) { uint16_t v = 0; std::memcpy(&v, src + i * 2, 2); uv = v; sv = static_cast<int16_t>(v); }
            else if (sz == 2) { uint32_t v = 0; std::memcpy(&v, src + i * 4, 4); uv = v; sv = static_cast<int32_t>(v); }
            if (i == 0) {
                acc = is_u ? uv : static_cast<uint64_t>(sv);
            } else if (is_u) {
                if (is_min ? (uv < acc) : (uv > acc)) acc = uv;
            } else {
                const int64_t cur = static_cast<int64_t>(acc);
                if (is_min ? (sv < cur) : (sv > cur)) acc = static_cast<uint64_t>(sv);
            }
        }
        if (sz == 0) acc &= 0xFFull;
        else if (sz == 1) acc &= 0xFFFFull;
        else if (sz == 2) acc &= 0xFFFFFFFFull;
    } else if (opc == 0x0Cu || opc == 0x0Fu) { // FMAXNMV/FMINNMV / FMAXV/FMINV
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        const bool is_min = (sz & 2u) != 0;
        const bool is_nm = (opc == 0x0Cu);
        if (is_u) {
            uint32_t f[4]{};
            std::memcpy(f, src, 16);
            const uint32_t l0 = fp_exact::FpMaxMin<uint32_t>(f[0], f[1], !is_min, is_nm, fpcr, fpsr);
            const uint32_t l1 = fp_exact::FpMaxMin<uint32_t>(f[2], f[3], !is_min, is_nm, fpcr, fpsr);
            acc = fp_exact::FpMaxMin<uint32_t>(l0, l1, !is_min, is_nm, fpcr, fpsr);
        } else {
            uint16_t h[8]{};
            std::memcpy(h, src, is_q ? 16 : 8);
            const uint16_t lo = fp_exact::FpMaxMin<uint16_t>(
                fp_exact::FpMaxMin<uint16_t>(h[0], h[1], !is_min, is_nm, fpcr, fpsr),
                fp_exact::FpMaxMin<uint16_t>(h[2], h[3], !is_min, is_nm, fpcr, fpsr),
                !is_min, is_nm, fpcr, fpsr);
            uint16_t res = lo;
            if (is_q) {
                const uint16_t hi = fp_exact::FpMaxMin<uint16_t>(
                    fp_exact::FpMaxMin<uint16_t>(h[4], h[5], !is_min, is_nm, fpcr, fpsr),
                    fp_exact::FpMaxMin<uint16_t>(h[6], h[7], !is_min, is_nm, fpcr, fpsr),
                    !is_min, is_nm, fpcr, fpsr);
                res = fp_exact::FpMaxMin<uint16_t>(lo, hi, !is_min, is_nm, fpcr, fpsr);
            }
            acc = static_cast<uint64_t>(res);
        }
    }
    uint64_t dst[2] = {acc, 0ull};
    std::memcpy(&st->v[rd], dst, 16);
}

[[maybe_unused]] void MariachiiSimdPermuteBH(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 7u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int esize = 1 << sz;
    const int total = is_q ? 16 : 8;
    const int lanes = total / esize;
    uint8_t a[16], b[16], out[16]{};
    std::memcpy(a, &st->v[rn], 16);
    std::memcpy(b, &st->v[rm], 16);
    auto copy_lane = [&](int d_idx, const uint8_t* src, int s_idx) {
        std::memcpy(out + d_idx * esize, src + s_idx * esize, static_cast<size_t>(esize));
    };
    const int half = lanes / 2;
    if (opc == 3u || opc == 7u) {
        const int base = (opc == 7u) ? half : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i * 2, a, base + i);
            copy_lane(i * 2 + 1, b, base + i);
        }
    } else if (opc == 1u || opc == 5u) {
        const int part = (opc == 5u) ? 1 : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i, a, i * 2 + part);
            copy_lane(half + i, b, i * 2 + part);
        }
    } else if (opc == 2u || opc == 6u) {
        const int part = (opc == 6u) ? 1 : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i * 2, a, i * 2 + part);
            copy_lane(i * 2 + 1, b, i * 2 + part);
        }
    }
    std::memcpy(&st->v[rd], out, 16);
}

extern "C" uint64_t MariachiiFpFixedToInt(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const bool is64 = (insn >> 31) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 16) & 7u;
    const uint32_t scale = (insn >> 10) & 63u;
    const uint32_t rn = (insn >> 5) & 31u;
    const int fbits = 64 - static_cast<int>(scale);
    const int bits_out = is64 ? 64 : 32;
    const bool is_u = (opc == 1u);
    if (ftype == 1u) {
        uint64_t d = 0; std::memcpy(&d, &st->v[rn], 8);
        return fp_exact::FpToFixed<uint64_t>(d, 3, fbits, is_u, bits_out, st->fpcr, st->fpsr);
    }
    if (ftype == 3u) {
        uint16_t h = 0; std::memcpy(&h, &st->v[rn], 2);
        return fp_exact::FpToFixed<uint16_t>(h, 3, fbits, is_u, bits_out, st->fpcr, st->fpsr);
    }
    uint32_t s = 0; std::memcpy(&s, &st->v[rn], 4);
    return fp_exact::FpToFixed<uint32_t>(s, 3, fbits, is_u, bits_out, st->fpcr, st->fpsr);
}

void MariachiiFpFixedCvt(CpuState* st, uint32_t insn) {
    const bool is64 = (insn >> 31) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rmode = (insn >> 19) & 3u;
    const uint32_t opc = (insn >> 16) & 7u;
    const uint32_t scale = (insn >> 10) & 63u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int fbits = 64 - static_cast<int>(scale);
    if (rmode == 3u && (opc == 0u || opc == 1u)) { // FCVTZS / FCVTZU
        const uint64_t res = MariachiiFpFixedToInt(st, insn);
        if (rd != 31u) st->x[rd] = res;
    } else if (rmode == 0u && (opc == 2u || opc == 3u)) { // SCVTF / UCVTF
        fp_exact::ScopedHostFpGuard guard(st);
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        const int bits_in = is64 ? 64 : 32;
        const bool is_u = (opc == 3u);
        uint64_t dst[2] = {0ull, 0ull};
        if (ftype == 1u) dst[0] = fp_exact::IntToFp<uint64_t>(raw, bits_in, fbits, is_u, st->fpcr, st->fpsr);
        else if (ftype == 3u) dst[0] = fp_exact::IntToFp<uint16_t>(raw, bits_in, fbits, is_u, st->fpcr, st->fpsr);
        else dst[0] = fp_exact::IntToFp<uint32_t>(raw, bits_in, fbits, is_u, st->fpcr, st->fpsr);
        std::memcpy(&st->v[rd], dst, 16);
    }
}

void MariachiiSimd3Diff(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if (sz == 3u && opc == 0xEu && !is_u) {
        uint64_t a = 0, b = 0;
        std::memcpy(&a, reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0), 8);
        std::memcpy(&b, reinterpret_cast<const uint8_t*>(&st->v[rm]) + (q ? 8 : 0), 8);
        unsigned __int128 acc = 0;
        const unsigned __int128 wa = a;
        for (int bit = 0; bit < 64; ++bit) {
            if ((b >> bit) & 1ull) acc ^= (wa << bit);
        }
        std::memcpy(&st->v[rd], &acc, 16);
        return;
    }
    if (sz > 2u) return;

    uint8_t s1[16], s2[16], d[16];
    std::memcpy(s1, &st->v[rn], 16);
    std::memcpy(s2, &st->v[rm], 16);
    std::memcpy(d, &st->v[rd], 16);

    const int esize = 1 << sz;
    const int dsize = esize * 2;
    const int lanes = 8 / esize;
    const int part_off = q ? 8 : 0;

    auto read_narrow = [&](const uint8_t* p, int idx) -> uint64_t {
        if (esize == 1) {
            return is_u ? static_cast<uint64_t>(p[part_off + idx])
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(p[part_off + idx])));
        } else if (esize == 2) {
            uint16_t v = 0; std::memcpy(&v, p + part_off + idx * 2, 2);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)));
        } else {
            uint32_t v = 0; std::memcpy(&v, p + part_off + idx * 4, 4);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
        }
    };
    auto read_wide = [&](const uint8_t* p, int idx) -> uint64_t {
        if (dsize == 2) {
            uint16_t v = 0; std::memcpy(&v, p + idx * 2, 2);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)));
        } else if (dsize == 4) {
            uint32_t v = 0; std::memcpy(&v, p + idx * 4, 4);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
        } else {
            uint64_t v = 0; std::memcpy(&v, p + idx * 8, 8);
            return v;
        }
    };
    auto write_wide = [&](uint8_t* p, int idx, uint64_t v) {
        if (dsize == 2) { uint16_t w = static_cast<uint16_t>(v); std::memcpy(p + idx * 2, &w, 2); }
        else if (dsize == 4) { uint32_t w = static_cast<uint32_t>(v); std::memcpy(p + idx * 4, &w, 4); }
        else { std::memcpy(p + idx * 8, &v, 8); }
    };

    if (opc == 0x4u || opc == 0x6u) {
        const bool is_sub = (opc == 0x6u);
        uint8_t out[16]{};
        if (q) std::memcpy(out, d, 8);
        const uint64_t rnd = is_u ? (1ull << (esize * 8 - 1)) : 0ull;
        for (int i = 0; i < lanes; ++i) {
            const uint64_t a = read_wide(s1, i);
            const uint64_t b = read_wide(s2, i);
            const uint64_t r = (is_sub ? (a - b) : (a + b)) + rnd;
            const uint64_t hi = r >> (esize * 8);
            if (esize == 1) out[part_off + i] = static_cast<uint8_t>(hi);
            else if (esize == 2) { uint16_t w = static_cast<uint16_t>(hi); std::memcpy(out + part_off + i * 2, &w, 2); }
            else { uint32_t w = static_cast<uint32_t>(hi); std::memcpy(out + part_off + i * 4, &w, 4); }
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }

    uint8_t out[16]{};
    bool saturated = false;
    for (int i = 0; i < lanes; ++i) {
        uint64_t r = 0;
        switch (opc) {
        case 0x0u: r = read_narrow(s1, i) + read_narrow(s2, i); break;
        case 0x1u: r = read_wide(s1, i) + read_narrow(s2, i); break;
        case 0x2u: r = read_narrow(s1, i) - read_narrow(s2, i); break;
        case 0x3u: r = read_wide(s1, i) - read_narrow(s2, i); break;
        case 0x5u: {
            const uint64_t a = read_narrow(s1, i), b = read_narrow(s2, i);
            const uint64_t diff = is_u ? (a >= b ? a - b : b - a)
                                       : static_cast<uint64_t>(static_cast<int64_t>(a) >= static_cast<int64_t>(b)
                                                                   ? (static_cast<int64_t>(a) - static_cast<int64_t>(b))
                                                                   : (static_cast<int64_t>(b) - static_cast<int64_t>(a)));
            r = read_wide(d, i) + diff;
            break;
        }
        case 0x7u: {
            const uint64_t a = read_narrow(s1, i), b = read_narrow(s2, i);
            r = is_u ? (a >= b ? a - b : b - a)
                     : static_cast<uint64_t>(static_cast<int64_t>(a) >= static_cast<int64_t>(b)
                                                 ? (static_cast<int64_t>(a) - static_cast<int64_t>(b))
                                                 : (static_cast<int64_t>(b) - static_cast<int64_t>(a)));
            break;
        }
        case 0x8u: r = read_wide(d, i) + read_narrow(s1, i) * read_narrow(s2, i); break;
        case 0x9u: case 0xBu: case 0xDu: { // SQDMLAL / SQDMLSL / SQDMULL
            const __int128 dp = static_cast<__int128>(2) *
                                static_cast<int64_t>(read_narrow(s1, i)) *
                                static_cast<int64_t>(read_narrow(s2, i));
            const __int128 acc = static_cast<int64_t>(read_wide(d, i));
            if (dsize == 4) {
                int32_t prod = 0;
                if (dp > INT32_MAX) { prod = INT32_MAX; saturated = true; }
                else if (dp < INT32_MIN) { prod = INT32_MIN; saturated = true; }
                else prod = static_cast<int32_t>(dp);
                const __int128 val = (opc == 0xDu) ? static_cast<__int128>(prod)
                                                   : ((opc == 0x9u) ? (acc + prod) : (acc - prod));
                int32_t cl = 0;
                if (val > INT32_MAX) { cl = INT32_MAX; saturated = true; }
                else if (val < INT32_MIN) { cl = INT32_MIN; saturated = true; }
                else cl = static_cast<int32_t>(val);
                r = static_cast<uint32_t>(cl);
            } else {
                int64_t prod = 0;
                if (dp > INT64_MAX) { prod = INT64_MAX; saturated = true; }
                else if (dp < INT64_MIN) { prod = INT64_MIN; saturated = true; }
                else prod = static_cast<int64_t>(dp);
                const __int128 val = (opc == 0xDu) ? static_cast<__int128>(prod)
                                                   : ((opc == 0x9u) ? (acc + prod) : (acc - prod));
                int64_t cl = 0;
                if (val > INT64_MAX) { cl = INT64_MAX; saturated = true; }
                else if (val < INT64_MIN) { cl = INT64_MIN; saturated = true; }
                else cl = static_cast<int64_t>(val);
                r = static_cast<uint64_t>(cl);
            }
            break;
        }
        case 0xAu: r = read_wide(d, i) - read_narrow(s1, i) * read_narrow(s2, i); break;
        case 0xCu: r = read_narrow(s1, i) * read_narrow(s2, i); break;
        case 0xEu: {
            const uint8_t a8 = s1[part_off + i];
            const uint8_t b8 = s2[part_off + i];
            uint16_t res = 0;
            for (int bit = 0; bit < 8; ++bit) {
                if ((b8 >> bit) & 1u) res ^= static_cast<uint16_t>(static_cast<uint16_t>(a8) << bit);
            }
            r = res;
            break;
        }
        default: r = 0; break;
        }
        write_wide(out, i, r);
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}

uint64_t MariachiiScalarFpToInt(CpuState* st, uint32_t insn) {
#ifdef MARIACHII_JIT_TEST_HOOKS
    test_fp_to_int_calls.fetch_add(1, std::memory_order_relaxed);
#endif
    fp_exact::ScopedHostFpGuard guard(st);
    const bool sf = ((insn >> 31) & 1u) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    int mode = 3;
    switch (rmode_op >> 1) {
    case 0x0u: mode = 0; break; // N
    case 0x2u: mode = 4; break; // A
    case 0x4u: mode = 1; break; // P
    case 0x8u: mode = 2; break; // M
    default:   mode = 3; break; // Z
    }
    const bool is_u = (rmode_op & 1u) != 0;
    const int bits_out = sf ? 64 : 32;
    if (ftype == 1u) {
        uint64_t d = 0; std::memcpy(&d, &st->v[rn], 8);
        return fp_exact::FpToFixed<uint64_t>(d, mode, 0, is_u, bits_out, st->fpcr, st->fpsr);
    }
    if (ftype == 3u) {
        uint16_t h = 0; std::memcpy(&h, &st->v[rn], 2);
        return fp_exact::FpToFixed<uint16_t>(h, mode, 0, is_u, bits_out, st->fpcr, st->fpsr);
    }
    uint32_t s = 0; std::memcpy(&s, &st->v[rn], 4);
    return fp_exact::FpToFixed<uint32_t>(s, mode, 0, is_u, bits_out, st->fpcr, st->fpsr);
}

static bool EvalA64CondHost(uint32_t nzcv, uint32_t cond) {
    const bool n = ((nzcv >> 31) & 1u) != 0;
    const bool z = ((nzcv >> 30) & 1u) != 0;
    const bool c = ((nzcv >> 29) & 1u) != 0;
    const bool v = ((nzcv >> 28) & 1u) != 0;
    bool res = false;
    switch (cond >> 1) {
    case 0: res = z; break;
    case 1: res = c; break;
    case 2: res = n; break;
    case 3: res = v; break;
    case 4: res = c && !z; break;
    case 5: res = (n == v); break;
    case 6: res = !z && (n == v); break;
    default: res = true; break;
    }
    return ((cond & 1u) != 0 && (cond >> 1) != 7u) ? !res : res;
}

// Exact ARMv8-A scalar S/D FP instruction dispatcher (used in exact_fp mode)
extern "C" void MariachiiExactScalarFp(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const uint32_t ftype = (insn >> 22) & 3u;
    const bool is_d = (ftype == 1u);
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    auto read_s = [&](uint32_t r) -> uint32_t { uint32_t v = 0; std::memcpy(&v, &st->v[r], 4); return v; };
    auto read_d = [&](uint32_t r) -> uint64_t { uint64_t v = 0; std::memcpy(&v, &st->v[r], 8); return v; };
    auto write_s = [&](uint32_t r, uint32_t v) { st->v[r][0] = v; st->v[r][1] = 0; };
    auto write_d = [&](uint32_t r, uint64_t v) { st->v[r][0] = v; st->v[r][1] = 0; };

    // 3-source FMA: FMADD/FMSUB/FNMADD/FNMSUB (0x1F000000..0x1F600000)
    if ((insn & 0xFF800000u) == 0x1F000000u) {
        const bool o1 = ((insn >> 21) & 1u) != 0;
        const bool o0 = ((insn >> 15) & 1u) != 0;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t ra = (insn >> 10) & 31u;
        if (is_d) {
            uint64_t a = read_d(ra), n = read_d(rn), m = read_d(rm);
            if (o1) a ^= 0x8000000000000000ull;
            if (o1 != o0) n ^= 0x8000000000000000ull;
            write_d(rd, fp_exact::FpMulAdd<uint64_t>(a, n, m, fpcr, fpsr));
        } else {
            uint32_t a = read_s(ra), n = read_s(rn), m = read_s(rm);
            if (o1) a ^= 0x80000000u;
            if (o1 != o0) n ^= 0x80000000u;
            write_s(rd, fp_exact::FpMulAdd<uint32_t>(a, n, m, fpcr, fpsr));
        }
        return;
    }

    // 2-source S/D: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL
    if ((insn & 0xFF200C00u) == 0x1E200800u && ftype <= 1u) {
        const uint32_t op = (insn >> 12) & 0xFu;
        const uint32_t rm = (insn >> 16) & 31u;
        if (is_d) {
            const uint64_t a = read_d(rn), b = read_d(rm);
            uint64_t r = 0;
            switch (op) {
            case 0u: r = fp_exact::FpMul<uint64_t>(a, b, fpcr, fpsr); break;
            case 1u: r = fp_exact::FpDiv<uint64_t>(a, b, fpcr, fpsr); break;
            case 2u: r = fp_exact::FpAdd<uint64_t>(a, b, fpcr, fpsr); break;
            case 3u: r = fp_exact::FpSub<uint64_t>(a, b, fpcr, fpsr); break;
            case 4u: r = fp_exact::FpMaxMin<uint64_t>(a, b, true, false, fpcr, fpsr); break;
            case 5u: r = fp_exact::FpMaxMin<uint64_t>(a, b, false, false, fpcr, fpsr); break;
            case 6u: r = fp_exact::FpMaxMin<uint64_t>(a, b, true, true, fpcr, fpsr); break;
            case 7u: r = fp_exact::FpMaxMin<uint64_t>(a, b, false, true, fpcr, fpsr); break;
            case 8u: { // FNMUL
                uint64_t af = fp_exact::FlushInput(a, fpcr, fpsr);
                uint64_t bf = fp_exact::FlushInput(b, fpcr, fpsr);
                if (!fp_exact::ProcessNaNs2(af, bf, fpcr, fpsr, r)) {
                    r = fp_exact::FpMul<uint64_t>(af ^ 0x8000000000000000ull, bf, fpcr, fpsr);
                }
                break;
            }
            default: break;
            }
            write_d(rd, r);
        } else {
            const uint32_t a = read_s(rn), b = read_s(rm);
            uint32_t r = 0;
            switch (op) {
            case 0u: r = fp_exact::FpMul<uint32_t>(a, b, fpcr, fpsr); break;
            case 1u: r = fp_exact::FpDiv<uint32_t>(a, b, fpcr, fpsr); break;
            case 2u: r = fp_exact::FpAdd<uint32_t>(a, b, fpcr, fpsr); break;
            case 3u: r = fp_exact::FpSub<uint32_t>(a, b, fpcr, fpsr); break;
            case 4u: r = fp_exact::FpMaxMin<uint32_t>(a, b, true, false, fpcr, fpsr); break;
            case 5u: r = fp_exact::FpMaxMin<uint32_t>(a, b, false, false, fpcr, fpsr); break;
            case 6u: r = fp_exact::FpMaxMin<uint32_t>(a, b, true, true, fpcr, fpsr); break;
            case 7u: r = fp_exact::FpMaxMin<uint32_t>(a, b, false, true, fpcr, fpsr); break;
            case 8u: {
                uint32_t af = fp_exact::FlushInput(a, fpcr, fpsr);
                uint32_t bf = fp_exact::FlushInput(b, fpcr, fpsr);
                if (!fp_exact::ProcessNaNs2(af, bf, fpcr, fpsr, r)) {
                    r = fp_exact::FpMul<uint32_t>(af ^ 0x80000000u, bf, fpcr, fpsr);
                }
                break;
            }
            default: break;
            }
            write_s(rd, r);
        }
        return;
    }

    // 1-source S/D: FSQRT(3), FCVT(4/5), FRINT*(8..15)
    if ((insn & 0xFF207C00u) == 0x1E204000u && ftype <= 1u) {
        const uint32_t opc = (insn >> 15) & 0x3Fu;
        if (opc == 3u) {
            if (is_d) write_d(rd, fp_exact::FpSqrt<uint64_t>(read_d(rn), fpcr, fpsr));
            else write_s(rd, fp_exact::FpSqrt<uint32_t>(read_s(rn), fpcr, fpsr));
        } else if (opc == 5u && !is_d) { // FCVT Dd, Sn
            write_d(rd, fp_exact::FpCvtSToD(read_s(rn), fpcr, fpsr));
        } else if (opc == 4u && is_d) { // FCVT Sd, Dn
            write_s(rd, fp_exact::FpCvtDToS(read_d(rn), fpcr, fpsr));
        } else if (opc >= 8u && opc <= 15u) {
            int mode = 0;
            switch (opc) {
            case 8u: mode = 0; break;  // N
            case 9u: mode = 1; break;  // P
            case 10u: mode = 2; break; // M
            case 11u: mode = 3; break; // Z
            case 12u: mode = 4; break; // A
            case 14u: mode = 6; break; // X (FPCR + IXC)
            case 15u: mode = 5; break; // I (FPCR)
            default: break;
            }
            if (is_d) write_d(rd, fp_exact::FpRoundInt<uint64_t>(read_d(rn), mode, fpcr, fpsr));
            else write_s(rd, fp_exact::FpRoundInt<uint32_t>(read_s(rn), mode, fpcr, fpsr));
        }
        return;
    }

    // FCMP / FCMPE / FCCMP / FCCMPE S/D
    if (((insn & 0xFF20FC07u) == 0x1E202000u || (insn & 0xFF200C00u) == 0x1E200400u) && ftype <= 1u) {
        const bool is_ccmp = (insn & 0xFF200C00u) == 0x1E200400u;
        const bool is_e = ((insn >> 4) & 1u) != 0;
        if (is_ccmp) {
            const uint32_t cond = (insn >> 12) & 15u;
            if (!EvalA64CondHost(GuestFlags(st->jit_flags), cond)) {
                st->jit_flags = PackJitFlags((insn & 15u) << 28);
                return;
            }
        }
        const bool cmp_zero = !is_ccmp && (((insn >> 3) & 1u) != 0);
        const uint32_t rm = (insn >> 16) & 31u;
        uint32_t nzcv = 0;
        if (is_d) nzcv = fp_exact::FpCompareNzcv<uint64_t>(read_d(rn), cmp_zero ? 0ull : read_d(rm), is_e, fpcr, fpsr);
        else nzcv = fp_exact::FpCompareNzcv<uint32_t>(read_s(rn), cmp_zero ? 0u : read_s(rm), is_e, fpcr, fpsr);
        st->jit_flags = PackJitFlags(nzcv);
        return;
    }

    // SCVTF / UCVTF Sd/Dd, Wn/Xn
    if ((insn & 0x7F20FC00u) == 0x1E200000u && ftype <= 1u) {
        const bool sf = ((insn >> 31) & 1u) != 0;
        const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        const bool is_u = (rmode_op == 0x03u);
        const int bits_in = sf ? 64 : 32;
        if (is_d) write_d(rd, fp_exact::IntToFp<uint64_t>(raw, bits_in, 0, is_u, fpcr, fpsr));
        else write_s(rd, fp_exact::IntToFp<uint32_t>(raw, bits_in, 0, is_u, fpcr, fpsr));
        return;
    }
}

// Scalar FP16 helper: FCVT (H<->S/D), 1-source H (FMOV/FABS/FNEG/FSQRT/FRINT*),
// 2-source H (FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL),
// 3-source H (FMADD/FMSUB/FNMADD/FNMSUB), FCMP/FCMPE/FCCMP/FCCMPE H, SCVTF/UCVTF H.
extern "C" void MariachiiScalarFp16(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    auto read_h = [&](uint32_t r) -> uint16_t { uint16_t h = 0; std::memcpy(&h, &st->v[r], 2); return h; };
    auto write_h = [&](uint32_t r, uint16_t h) { st->v[r][0] = static_cast<uint64_t>(h); st->v[r][1] = 0; };

    // 3-source FP16: FMADD / FMSUB / FNMADD / FNMSUB (0x1FC00000)
    if ((insn & 0xFFC00000u) == 0x1FC00000u) {
        const bool o1 = ((insn >> 21) & 1u) != 0;
        const bool o0 = ((insn >> 15) & 1u) != 0;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t ra = (insn >> 10) & 31u;
        uint16_t a = read_h(ra), n = read_h(rn), m = read_h(rm);
        if (o1) a ^= 0x8000u;
        if (o1 != o0) n ^= 0x8000u;
        write_h(rd, fp_exact::FpMulAdd<uint16_t>(a, n, m, fpcr, fpsr));
        return;
    }

    // 1-source FP: FCVT (H<->S/D) and H unary ops (0x1E204000)
    if ((insn & 0xFF207C00u) == 0x1E204000u) {
        const uint32_t opc = (insn >> 15) & 0x3Fu;
        if (opc == 7u && ftype == 0u) { // FCVT Hd, Sn
            uint32_t s = 0; std::memcpy(&s, &st->v[rn], 4);
            write_h(rd, fp_exact::FpCvtSToH(s, fpcr, fpsr));
            return;
        }
        if (opc == 7u && ftype == 1u) { // FCVT Hd, Dn
            uint64_t d = 0; std::memcpy(&d, &st->v[rn], 8);
            write_h(rd, fp_exact::FpCvtDToH(d, fpcr, fpsr));
            return;
        }
        if (opc == 4u && ftype == 3u) { // FCVT Sd, Hn
            st->v[rd][0] = fp_exact::FpCvtHToS(read_h(rn), fpcr, fpsr);
            st->v[rd][1] = 0;
            return;
        }
        if (opc == 5u && ftype == 3u) { // FCVT Dd, Hn
            st->v[rd][0] = fp_exact::FpCvtHToD(read_h(rn), fpcr, fpsr);
            st->v[rd][1] = 0;
            return;
        }
        if (ftype == 3u) {
            const uint16_t h = read_h(rn);
            if (opc == 0u) { write_h(rd, h); return; }
            if (opc == 1u) { write_h(rd, static_cast<uint16_t>(h & 0x7FFFu)); return; }
            if (opc == 2u) { write_h(rd, static_cast<uint16_t>(h ^ 0x8000u)); return; }
            if (opc == 3u) { write_h(rd, fp_exact::FpSqrt<uint16_t>(h, fpcr, fpsr)); return; }
            int mode = 0;
            switch (opc) {
            case 8u: mode = 0; break;
            case 9u: mode = 1; break;
            case 10u: mode = 2; break;
            case 11u: mode = 3; break;
            case 12u: mode = 4; break;
            case 14u: mode = 6; break; // FRINTX
            case 15u: mode = 5; break; // FRINTI
            default: write_h(rd, h); return;
            }
            write_h(rd, fp_exact::FpRoundInt<uint16_t>(h, mode, fpcr, fpsr));
            return;
        }
    }

    // 2-source FP16: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL (0x1EE00800)
    if ((insn & 0xFF200C00u) == 0x1E200800u && ftype == 3u) {
        const uint32_t op = (insn >> 12) & 0xFu;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint16_t a = read_h(rn), b = read_h(rm);
        uint16_t r = 0;
        switch (op) {
        case 0u: r = fp_exact::FpMul<uint16_t>(a, b, fpcr, fpsr); break;
        case 1u: r = fp_exact::FpDiv<uint16_t>(a, b, fpcr, fpsr); break;
        case 2u: r = fp_exact::FpAdd<uint16_t>(a, b, fpcr, fpsr); break;
        case 3u: r = fp_exact::FpSub<uint16_t>(a, b, fpcr, fpsr); break;
        case 4u: r = fp_exact::FpMaxMin<uint16_t>(a, b, true, false, fpcr, fpsr); break;
        case 5u: r = fp_exact::FpMaxMin<uint16_t>(a, b, false, false, fpcr, fpsr); break;
        case 6u: r = fp_exact::FpMaxMin<uint16_t>(a, b, true, true, fpcr, fpsr); break;
        case 7u: r = fp_exact::FpMaxMin<uint16_t>(a, b, false, true, fpcr, fpsr); break;
        case 8u: {
            uint16_t af = fp_exact::FlushInput(a, fpcr, fpsr);
            uint16_t bf = fp_exact::FlushInput(b, fpcr, fpsr);
            if (!fp_exact::ProcessNaNs2(af, bf, fpcr, fpsr, r)) {
                r = fp_exact::FpMul<uint16_t>(static_cast<uint16_t>(af ^ 0x8000u), bf, fpcr, fpsr);
            }
            break;
        }
        default: break;
        }
        write_h(rd, r);
        return;
    }

    // FCMP/FCMPE H (0x1EE02000) / FCCMP/FCCMPE H (0x1EE00400)
    if (((insn & 0xFF20FC07u) == 0x1E202000u || (insn & 0xFF200C00u) == 0x1E200400u) && ftype == 3u) {
        const bool is_ccmp = (insn & 0xFF200C00u) == 0x1E200400u;
        const bool is_e = ((insn >> 4) & 1u) != 0;
        if (is_ccmp) {
            const uint32_t cond = (insn >> 12) & 15u;
            if (!EvalA64CondHost(GuestFlags(st->jit_flags), cond)) {
                st->jit_flags = PackJitFlags((insn & 15u) << 28);
                return;
            }
        }
        const bool cmp_zero = !is_ccmp && (((insn >> 3) & 1u) != 0);
        const uint32_t rm = (insn >> 16) & 31u;
        const uint16_t a = read_h(rn);
        const uint16_t b = cmp_zero ? 0u : read_h(rm);
        st->jit_flags = PackJitFlags(fp_exact::FpCompareNzcv<uint16_t>(a, b, is_e, fpcr, fpsr));
        return;
    }

    // SCVTF / UCVTF Hd, Wn/Xn (0x1EE20000 / 0x1EE30000 / 0x9EE20000 / 0x9EE30000)
    if ((insn & 0x7F20FC00u) == 0x1E200000u && ftype == 3u) {
        const bool sf = ((insn >> 31) & 1u) != 0;
        const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        const bool is_u = (rmode_op == 0x03u);
        write_h(rd, fp_exact::IntToFp<uint16_t>(raw, sf ? 64 : 32, 0, is_u, fpcr, fpsr));
        return;
    }
}

// AdvSIMD 3-Same FP16 (4H / 8H vector + H scalar)
extern "C" void MariachiiSimd3SameFp16(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = ((insn >> 11) & 0x7u) + 0x18u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int n = is_scalar ? 1 : (q ? 8 : 4);
    uint16_t ha[8]{}, hb[8]{}, hd[8]{}, hr[8]{};
    std::memcpy(ha, &st->v[rn], 16);
    std::memcpy(hb, &st->v[rm], 16);
    std::memcpy(hd, &st->v[rd], 16);
    for (int i = 0; i < n; ++i) {
        if (opc == 0x1Au && !u && !sz_hi) hr[i] = fp_exact::FpAdd<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Au && !u && sz_hi) hr[i] = fp_exact::FpSub<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Au && u && !sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpAdd<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], fpcr, fpsr);
        } else if (opc == 0x1Bu && u && !sz_hi) hr[i] = fp_exact::FpMul<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Bu && !u && !sz_hi) hr[i] = fp_exact::FpMulX<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Fu && u && !sz_hi) hr[i] = fp_exact::FpDiv<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Fu && !u && !sz_hi) hr[i] = fp_exact::FpRecps<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Fu && !u && sz_hi) hr[i] = fp_exact::FpRsqrts<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x19u && !u && !sz_hi) hr[i] = fp_exact::FpMulAdd<uint16_t>(hd[i], ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x19u && !u && sz_hi) hr[i] = fp_exact::FpMulAdd<uint16_t>(hd[i], static_cast<uint16_t>(ha[i] ^ 0x8000u), hb[i], fpcr, fpsr);
        else if (opc == 0x1Eu && !u && !sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], true, false, fpcr, fpsr);
        else if (opc == 0x1Eu && !u && sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], false, false, fpcr, fpsr);
        else if (opc == 0x18u && !u && !sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], true, true, fpcr, fpsr);
        else if (opc == 0x18u && !u && sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], false, true, fpcr, fpsr);
        else if (opc == 0x18u && u && !sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], true, true, fpcr, fpsr);
        } else if (opc == 0x18u && u && sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], false, true, fpcr, fpsr);
        } else if (opc == 0x1Eu && u && !sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], true, false, fpcr, fpsr);
        } else if (opc == 0x1Eu && u && sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], false, false, fpcr, fpsr);
        } else if (opc == 0x1Au && u && sz_hi) hr[i] = fp_exact::FpAbd<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Cu && !u && !sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 0, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Cu && u && !sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 1, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Cu && u && sz_hi)   hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 2, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Du && u && !sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 3, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Du && u && sz_hi)   hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 4, fpcr, fpsr) ? 0xFFFFu : 0u;
    }
    uint8_t out[16]{};
    std::memcpy(out, hr, static_cast<size_t>(n * 2));
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD 2-Reg Misc FP16 (4H / 8H vector + H scalar)
extern "C" void MariachiiSimd2RegMiscFp16(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int n = is_scalar ? 1 : (q ? 8 : 4);
    uint16_t ha[8]{}, hr[8]{};
    std::memcpy(ha, &st->v[rn], 16);
    for (int i = 0; i < n; ++i) {
        if (opc == 0x0Fu && !u && sz_hi) hr[i] = static_cast<uint16_t>(ha[i] & 0x7FFFu);
        else if (opc == 0x0Fu && u && sz_hi) hr[i] = static_cast<uint16_t>(ha[i] ^ 0x8000u);
        else if (opc == 0x1Fu && u && sz_hi) hr[i] = fp_exact::FpSqrt<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Fu && !u && sz_hi) hr[i] = fp_exact::FpRecpx<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Du && !u && sz_hi) hr[i] = fp_exact::FpRecpe<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Du && u && sz_hi) hr[i] = fp_exact::FpRsqrte<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Du && !sz_hi) hr[i] = fp_exact::IntToFp<uint16_t>(ha[i], 16, 0, u, fpcr, fpsr);
        else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) hr[i] = static_cast<uint16_t>(fp_exact::FpToFixed<uint16_t>(ha[i], ArmSimdFcvtMode(opc, sz_hi), 0, u, 16, fpcr, fpsr));
        else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) hr[i] = fp_exact::FpRoundInt<uint16_t>(ha[i], ArmSimdFrintMode(opc, u, sz_hi), fpcr, fpsr);
        else if (opc == 0x0Cu && !u && sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 2, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Cu && u && sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 1, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Du && !u && sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 0, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Du && u && sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 5, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Eu && !u && sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 6, fpcr, fpsr) ? 0xFFFFu : 0u;
    }
    uint8_t out[16]{};
    std::memcpy(out, hr, static_cast<size_t>(n * 2));
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD 3-Same FEAT_RDM: SQRDMLAH (bit11=0) / SQRDMLSH (bit11=1), vector (4H/8H/2S/4S) + scalar (H/S)
extern "C" void MariachiiSimd3SameRdm(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const bool is_sub = ((insn >> 11) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t out[16]{};
    bool saturated = false;
    if (sz == 1u) {
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        int16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            const int64_t prod = 2ll * static_cast<int64_t>(a[i]) * static_cast<int64_t>(b[i]);
            const int64_t acc = (static_cast<int64_t>(d[i]) << 16) + (is_sub ? -prod : prod) + (1ll << 15);
            const int64_t v = acc >> 16;
            if (v > 32767) { r[i] = 32767; saturated = true; }
            else if (v < -32768) { r[i] = -32768; saturated = true; }
            else r[i] = static_cast<int16_t>(v);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    } else if (sz == 2u) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        int32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            const __int128 prod = static_cast<__int128>(2) * static_cast<__int128>(a[i]) * static_cast<__int128>(b[i]);
            const __int128 acc = (static_cast<__int128>(d[i]) << 32) + (is_sub ? -prod : prod) + (static_cast<__int128>(1) << 31);
            const __int128 v = acc >> 32;
            if (v > INT32_MAX) { r[i] = INT32_MAX; saturated = true; }
            else if (v < INT32_MIN) { r[i] = INT32_MIN; saturated = true; }
            else r[i] = static_cast<int32_t>(v);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}

void MariachiiSimd2RegMiscInt(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16], dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    if (opc == 0x06u) std::memcpy(dst, &st->v[rd], q ? 16u : 8u);

    const int esize = 1 << sz;
    const int total = q ? 16 : 8;
    const int lanes = total / esize;

    auto read_lane = [&](const uint8_t* p, int idx) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, p + idx * esize, static_cast<size_t>(esize));
        return v;
    };
    auto sign_ext = [&](uint64_t v) -> int64_t {
        if (esize == 1) return static_cast<int8_t>(v);
        if (esize == 2) return static_cast<int16_t>(v);
        if (esize == 4) return static_cast<int32_t>(v);
        return static_cast<int64_t>(v);
    };
    auto write_lane = [&](uint8_t* p, int idx, uint64_t v) {
        std::memcpy(p + idx * esize, &v, static_cast<size_t>(esize));
    };

    if ((opc == 0x02u || opc == 0x06u) && sz <= 2u) {
        const int dsize = esize * 2;
        const int dlanes = total / dsize;
        for (int i = 0; i < dlanes; ++i) {
            uint64_t a = read_lane(src, i * 2), b = read_lane(src, i * 2 + 1);
            uint64_t sum = is_u ? (a + b) : static_cast<uint64_t>(sign_ext(a) + sign_ext(b));
            if (opc == 0x06u) {
                uint64_t prev = 0;
                std::memcpy(&prev, dst + i * dsize, static_cast<size_t>(dsize));
                sum += prev;
            }
            std::memcpy(dst + i * dsize, &sum, static_cast<size_t>(dsize));
        }
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    bool saturated = false;
    for (int i = 0; i < lanes; ++i) {
        const uint64_t uv = read_lane(src, i);
        const int64_t sv = sign_ext(uv);
        uint64_t r = 0;
        if (opc == 0x08u) {
            r = (is_u ? (sv >= 0) : (sv > 0)) ? ~0ull : 0ull;
        } else if (opc == 0x09u) {
            r = (is_u ? (sv <= 0) : (sv == 0)) ? ~0ull : 0ull;
        } else if (opc == 0x0Au && !is_u) {
            r = (sv < 0) ? ~0ull : 0ull;
        } else if (opc == 0x0Bu) {
            r = is_u ? static_cast<uint64_t>(-sv) : static_cast<uint64_t>(sv < 0 ? -sv : sv);
        } else if (opc == 0x04u) {
            const int bits = esize * 8;
            if (is_u) {
                r = (uv == 0) ? static_cast<uint64_t>(bits)
                              : static_cast<uint64_t>(__builtin_clzll(uv) - (64 - bits));
            } else {
                const uint64_t sign_bit = (uv >> (bits - 1)) & 1ull;
                int cnt = 0;
                for (int b = bits - 2; b >= 0; --b) {
                    if (((uv >> b) & 1ull) == sign_bit) ++cnt;
                    else break;
                }
                r = static_cast<uint64_t>(cnt);
            }
        } else if (opc == 0x07u) { // SQABS (U=0) / SQNEG (U=1)
            const int bits = esize * 8;
            const int64_t smin = (bits == 64) ? INT64_MIN : -(1ll << (bits - 1));
            const int64_t smax = (bits == 64) ? INT64_MAX : ((1ll << (bits - 1)) - 1ll);
            if (sv == smin) { r = static_cast<uint64_t>(smax); saturated = true; }
            else if (!is_u) r = static_cast<uint64_t>(sv < 0 ? -sv : sv);
            else r = static_cast<uint64_t>(-sv);
        }
        write_lane(dst, i, r);
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdShiftImm(CpuState* st, uint32_t insn) {
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool q = !is_scalar && (((insn >> 30) & 1u) != 0);
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t immh = (insn >> 19) & 0xFu;
    const uint32_t immb = (insn >> 16) & 0x7u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if (immh == 0) return;

    int esize = 1;
    if (immh & 8u) esize = 8;
    else if (immh & 4u) esize = 4;
    else if (immh & 2u) esize = 2;
    else esize = 1;
    const int bits = esize * 8;
    const uint32_t immhb = (immh << 3) | immb;
    const int lshift = static_cast<int>(immhb) - bits;
    const int rshift = (bits * 2) - static_cast<int>(immhb);

    uint8_t src[16], dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    if (opc == 0x02u || opc == 0x06u || opc == 0x08u || (opc == 0x0Au && is_u)) {
        std::memcpy(dst, &st->v[rd], is_scalar ? static_cast<size_t>(esize) : 16u);
    }
    const int total = q ? 16 : 8;
    const int lanes = is_scalar ? 1 : (total / esize);
    const uint64_t emask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);

    auto read_lane = [&](const uint8_t* p, int idx) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, p + idx * esize, static_cast<size_t>(esize));
        return v;
    };
    auto sign_ext = [&](uint64_t v) -> int64_t {
        if (esize == 1) return static_cast<int8_t>(v);
        if (esize == 2) return static_cast<int16_t>(v);
        if (esize == 4) return static_cast<int32_t>(v);
        return static_cast<int64_t>(v);
    };
    auto write_lane = [&](uint8_t* p, int idx, uint64_t v) {
        std::memcpy(p + idx * esize, &v, static_cast<size_t>(esize));
    };

    if (opc >= 0x10u && opc <= 0x13u && esize <= 4) {
        const int dsize = esize * 2;
        const int dbits = dsize * 8;
        const int nbits = esize * 8;
        const int dlanes = is_scalar ? 1 : (8 / esize);
        const int part_off = q ? 8 : 0;
        if (q) std::memcpy(dst, &st->v[rd], 8);
        const bool is_round = (opc & 1u) != 0;
        const uint64_t rnd = (is_round && rshift > 0) ? (1ull << (rshift - 1)) : 0ull;
        const int64_t smin = -(1ll << (nbits - 1));
        const int64_t smax = (1ll << (nbits - 1)) - 1ll;
        const uint64_t umax = (1ull << nbits) - 1ull;
        bool saturated = false;
        for (int i = 0; i < dlanes; ++i) {
            uint64_t uv = 0;
            std::memcpy(&uv, src + i * dsize, static_cast<size_t>(dsize));
            const int64_t sv = (dbits == 64) ? static_cast<int64_t>(uv)
                                             : (static_cast<int64_t>(uv << (64 - dbits)) >> (64 - dbits));
            uint64_t r = 0;
            if (!is_u && (opc == 0x10u || opc == 0x11u)) {
                const unsigned __int128 sum = static_cast<unsigned __int128>(uv) + rnd;
                r = static_cast<uint64_t>(sum >> rshift);
            } else if (!is_u && (opc == 0x12u || opc == 0x13u)) { // SQSHRN / SQRSHRN
                const __int128 qv = (static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift;
                if (qv < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else if (qv > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else r = static_cast<uint64_t>(static_cast<int64_t>(qv));
            } else if (is_u && (opc == 0x10u || opc == 0x11u)) { // SQSHRUN / SQRSHRUN
                const __int128 qv = (static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift;
                if (qv < 0) { r = 0ull; saturated = true; }
                else if (qv > static_cast<__int128>(umax)) { r = umax; saturated = true; }
                else r = static_cast<uint64_t>(qv);
            } else { // UQSHRN / UQRSHRN
                const unsigned __int128 qv = (static_cast<unsigned __int128>(uv) + rnd) >> rshift;
                if (qv > umax) { r = umax; saturated = true; }
                else r = static_cast<uint64_t>(qv);
            }
            std::memcpy(dst + part_off + i * esize, &r, static_cast<size_t>(esize));
        }
        if (saturated) st->fpsr |= fp_exact::kFpsrQc;
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    if ((opc == 0x1Cu || opc == 0x1Fu) && (esize == 2 || esize == 4 || esize == 8)) { // SCVTF/UCVTF, FCVTZS/FCVTZU fixed
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        for (int i = 0; i < lanes; ++i) {
            if (opc == 0x1Cu) {
                const uint64_t uv = read_lane(src, i);
                if (esize == 2) { const uint16_t h = fp_exact::IntToFp<uint16_t>(uv, 16, rshift, is_u, fpcr, fpsr); std::memcpy(dst + i * 2, &h, 2); }
                else if (esize == 4) { const uint32_t s = fp_exact::IntToFp<uint32_t>(uv, 32, rshift, is_u, fpcr, fpsr); std::memcpy(dst + i * 4, &s, 4); }
                else { const uint64_t d = fp_exact::IntToFp<uint64_t>(uv, 64, rshift, is_u, fpcr, fpsr); std::memcpy(dst + i * 8, &d, 8); }
            } else {
                uint64_t r = 0;
                if (esize == 2) { uint16_t h = 0; std::memcpy(&h, src + i * 2, 2); r = fp_exact::FpToFixed<uint16_t>(h, 3, rshift, is_u, 16, fpcr, fpsr); }
                else if (esize == 4) { uint32_t s = 0; std::memcpy(&s, src + i * 4, 4); r = fp_exact::FpToFixed<uint32_t>(s, 3, rshift, is_u, 32, fpcr, fpsr); }
                else { uint64_t d = 0; std::memcpy(&d, src + i * 8, 8); r = fp_exact::FpToFixed<uint64_t>(d, 3, rshift, is_u, 64, fpcr, fpsr); }
                write_lane(dst, i, r);
            }
        }
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    bool saturated = false;
    for (int i = 0; i < lanes; ++i) {
        const uint64_t uv = read_lane(src, i);
        const int64_t sv = sign_ext(uv);
        uint64_t r = 0;
        switch (opc) {
        case 0x00u:
            r = is_u ? (rshift >= 64 ? 0ull : (uv >> rshift))
                     : static_cast<uint64_t>(rshift >= 64 ? (sv >> 63) : (sv >> rshift));
            break;
        case 0x02u:
            r = read_lane(dst, i) +
                (is_u ? (rshift >= 64 ? 0ull : (uv >> rshift))
                      : static_cast<uint64_t>(rshift >= 64 ? (sv >> 63) : (sv >> rshift)));
            break;
        case 0x04u: {
            const unsigned __int128 rnd = (rshift > 0 && rshift <= 64) ? (static_cast<unsigned __int128>(1) << (rshift - 1)) : 0;
            r = is_u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rshift)
                     : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift);
            break;
        }
        case 0x06u: {
            const unsigned __int128 rnd = (rshift > 0 && rshift <= 64) ? (static_cast<unsigned __int128>(1) << (rshift - 1)) : 0;
            const uint64_t sh = is_u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rshift)
                                     : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift);
            r = read_lane(dst, i) + sh;
            break;
        }
        case 0x08u: {
            const uint64_t mask = (rshift >= bits) ? 0ull : (emask >> rshift);
            r = (rshift >= bits) ? read_lane(dst, i) : ((read_lane(dst, i) & ~mask) | ((uv >> rshift) & mask));
            break;
        }
        case 0x0Au:
            if (!is_u) {
                r = (lshift >= 64) ? 0ull : ((uv << lshift) & emask);
            } else {
                const uint64_t mask = (lshift >= bits) ? 0ull : ((emask << lshift) & emask);
                r = (read_lane(dst, i) & ~mask) | ((uv << lshift) & mask);
            }
            break;
        case 0x0Cu: { // SQSHLU
            if (sv < 0) {
                r = 0ull;
                saturated = true;
            } else {
                const unsigned __int128 sh = static_cast<unsigned __int128>(static_cast<uint64_t>(sv)) << lshift;
                if (sh > emask) { r = emask; saturated = true; }
                else r = static_cast<uint64_t>(sh);
            }
            break;
        }
        case 0x0Eu: { // SQSHL / UQSHL
            if (is_u) {
                const unsigned __int128 sh = static_cast<unsigned __int128>(uv) << lshift;
                if (sh > emask) { r = emask; saturated = true; }
                else r = static_cast<uint64_t>(sh);
            } else {
                const __int128 sh = static_cast<__int128>(sv) << lshift;
                const int64_t smin = (bits == 64) ? INT64_MIN : -(1ll << (bits - 1));
                const int64_t smax = (bits == 64) ? INT64_MAX : ((1ll << (bits - 1)) - 1ll);
                if (sh < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else if (sh > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else r = static_cast<uint64_t>(static_cast<int64_t>(sh));
            }
            break;
        }
        default:
            r = (lshift >= 0 && lshift < 64) ? ((uv << lshift) & emask) : 0ull;
            break;
        }
        write_lane(dst, i, r);
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    if (is_scalar) std::memset(dst + esize, 0, static_cast<size_t>(16 - esize));
    else if (!q) std::memset(dst + 8, 0, 8);
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdTbl(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t len = ((insn >> 13) & 3u) + 1u; // 1..4 table registers
    const bool is_tbx = ((insn >> 12) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    uint8_t table[64];
    for (uint32_t r = 0; r < len; ++r) {
        std::memcpy(table + r * 16, &st->v[(rn + r) & 31u], 16);
    }
    uint8_t idx[16], dst[16]{};
    std::memcpy(idx, &st->v[rm], 16);
    if (is_tbx) std::memcpy(dst, &st->v[rd], 16);
    const int n = q ? 16 : 8;
    const uint32_t tlen = len * 16u;
    for (int i = 0; i < n; ++i) {
        if (idx[i] < tlen) dst[i] = table[idx[i]];
        else if (!is_tbx) dst[i] = 0;
    }
    if (!q) std::memset(dst + 8, 0, 8);
    std::memcpy(&st->v[rd], dst, 16);
}



void EmitNarrow(CodegenCtx& cx, uint32_t rd, uint32_t rn, unsigned size, bool high,
                unsigned shift, bool round) {
    auto& e = cx.e;
    const unsigned bytes = 1u << size;
    cx.EmitLoadV128(XMM0, rn);
    if (round) {
        // The discarded carry is beyond the retained bits even at the
        // largest legal shift, so a wrapping lane addition is exact.
        uint64_t value = 1ull << (shift - 1);
        if (size == 0) value |= value << 16;
        if (size <= 1) value |= value << 32;
        e.MovImm64(RAX, value);
        e.MovGprToXmm(XMM1, RAX);
        e.Punpcklqdq(XMM1, XMM1);
        if (size == 0) e.Paddw(XMM0, XMM1);
        if (size == 1) e.Paddd(XMM0, XMM1);
        if (size == 2) e.Paddq(XMM0, XMM1);
    }
    if (const auto bits = static_cast<uint8_t>(shift & 7u)) {
        if (size == 0) e.Psrlw(XMM0, bits);
        if (size == 1) e.Psrld(XMM0, bits);
        if (size == 2) e.Psrlq(XMM0, bits);
    }
    uint64_t mask = 0;
    for (unsigned i = 0; i < 8; ++i)
        mask |= static_cast<uint64_t>(i + (i / bytes) * bytes + (shift >> 3)) << (8 * i);
    EmitLoadConst128(e, XMM2, XMM3, mask, 0x8080808080808080ull);
    e.Pshufb(XMM0, XMM2);
    if (high) {
        cx.EmitLoadV128(XMM1, rd);
        e.Punpcklqdq(XMM1, XMM0);
        cx.EmitStoreV128(rd, XMM1);
    } else {
        cx.EmitStoreV128(rd, XMM0);
    }
}

// Inline SQXTUN/SQXTUN2 (signed -> unsigned saturate) and SQXTN/SQXTN2 (signed -> signed saturate)
// for 8H->8B/16B (size=0) and 4S->4H/8H (size=1) with exact FPSR.QC saturation detection.
void EmitSatNarrow(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t size,
                   bool is_unsigned_dst, bool high) {
    auto& e = cx.e;
    cx.EmitLoadV128(XMM0, rn);
    e.Movdqa(XMM2, XMM0);
    e.Pxor(XMM1, XMM1);
    if (is_unsigned_dst) {
        if (size == 0u) { e.Packuswb(XMM0, XMM1); e.Pmovzxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
        else { e.Packusdw(XMM0, XMM1); e.Pmovzxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
    } else {
        if (size == 0u) { e.Packsswb(XMM0, XMM1); e.Pmovsxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
        else { e.Packssdw(XMM0, XMM1); e.Pmovsxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
    }
    e.Pmovmskb(RAX, XMM3);
    e.CmpImm32(RAX, 0xFFFF, false);
    const size_t j_nosat = e.JccRel8Placeholder(CC_E);
    e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
    e.PatchRel8(j_nosat, e.Size());
    if (high) {
        if (cx.IsPinnedV(rd)) {
            e.Punpcklqdq(cx.PinnedV(rd), XMM0);
        } else {
            cx.EmitLoadV128(XMM1, rd);
            e.Punpcklqdq(XMM1, XMM0);
            cx.EmitStoreV128(rd, XMM1);
        }
    } else {
        cx.EmitStoreV128(rd, XMM0);
    }
}

// Each adjacent input pair occupies one output lane. Extend the halves
// independently to avoid saturation or cross-lane carry.
void EmitPairwiseLong(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t sz,
                      bool is_u, bool accumulate, bool q) {
    auto& e = cx.e;
    cx.EmitLoadV128(XMM0, rn);
    if (sz == 2) {
        e.Pshufd(XMM1, XMM0, 0xdd);
        e.Pshufd(XMM0, XMM0, 0x88);
        if (is_u) { e.Pmovzxdq(XMM0, XMM0); e.Pmovzxdq(XMM1, XMM1); }
        else { e.Pmovsxdq(XMM0, XMM0); e.Pmovsxdq(XMM1, XMM1); }
    } else {
        e.Movdqa(XMM1, XMM0);
        if (!sz) {
            e.Psllw(XMM0, 8);
            if (is_u) { e.Psrlw(XMM0, 8); e.Psrlw(XMM1, 8); }
            else { e.Psraw(XMM0, 8); e.Psraw(XMM1, 8); }
        } else {
            e.Pslld(XMM0, 16);
            if (is_u) { e.Psrld(XMM0, 16); e.Psrld(XMM1, 16); }
            else { e.Psrad(XMM0, 16); e.Psrad(XMM1, 16); }
        }
    }
    auto add = [&] {
        if (!sz) e.Paddw(XMM0, XMM1);
        else if (sz == 1) e.Paddd(XMM0, XMM1);
        else e.Paddq(XMM0, XMM1);
    };
    add();
    if (accumulate) {
        cx.EmitLoadV128(XMM1, rd);
        add();
    }
    cx.EmitStoreV128(rd, XMM0);
    if (!q) cx.EmitZeroVHi64(rd);
}

void EmitTableLookup(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t rm,
                     uint32_t len, bool keep, bool q) {
    auto& e = cx.e;
    auto splat = [&](Xmm dst, uint32_t byte) {
        e.MovImm32(RAX, byte * 0x01010101u);
        e.MovGprToXmm(dst, RAX, false);
        e.Pshufd(dst, dst, 0);
    };
    cx.EmitLoadV128(XMM1, rm);
    splat(XMM2, 0x70u);
    if (keep) {
        // Preserve only out-of-range destination bytes for TBX.
        splat(XMM0, len * 16);
        e.Pmaxub(XMM0, XMM1);
        e.Pcmpeqb(XMM0, XMM1);
        cx.EmitLoadV128(XMM3, rd);
        e.Pand(XMM0, XMM3);
    }
    if (len > 1) splat(XMM5, 16);
    for (uint32_t i = 0; i < len; ++i) {
        // Wrap previous indices high. The saturating addition then maps
        // only indices in this 16-byte table to nonzero PSHUFB lanes.
        if (i) e.Psubb(XMM1, XMM5);
        const Xmm table = i || keep ? XMM3 : XMM0;
        cx.EmitLoadV128(table, (rn + i) & 31u);
        e.Movdqa(XMM4, XMM1);
        e.Paddusb(XMM4, XMM2);
        e.Pshufb(table, XMM4);
        if (table != XMM0) e.Por(XMM0, table);
    }
    cx.EmitStoreV128(rd, XMM0);
    if (!q) cx.EmitZeroVHi64(rd);
}

// Inline 16-bit SQDMULH / SQRDMULH (XMM0 = a, XMM1 = b) with exact FPSR.QC saturation.
static void EmitQdMulH16(CodegenCtx& cx, bool is_round, bool is_q, uint32_t rd) {
    auto& e = cx.e;
    if (is_round) {
        // PMULHRSW(a, b) == 0x8000 iff a == -32768 && b == -32768.
        e.Pmulhrsw(XMM0, XMM1);
        e.Pcmpeqw(XMM2, XMM2);
        e.Psllw(XMM2, 15);
        e.Pcmpeqw(XMM2, XMM0);
        e.Paddw(XMM0, XMM2); // wraps 0x8000 -> 0x7FFF only on saturated lanes
        e.Pmovmskb(RAX, XMM2);
        if (!is_q) e.AndImm32(RAX, 0xFF, false);
        e.Test(RAX, RAX, false);
        const size_t j_nosat = e.JccRel8Placeholder(CC_E);
        e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
        e.PatchRel8(j_nosat, e.Size());
        cx.EmitStoreV128(rd, XMM0);
    } else {
        e.Pcmpeqw(XMM5, XMM5);
        e.Psllw(XMM5, 15);
        e.Movdqa(XMM2, XMM0);
        e.Pcmpeqw(XMM2, XMM5);
        e.Movdqa(XMM3, XMM1);
        e.Pcmpeqw(XMM3, XMM5);
        e.Pand(XMM2, XMM3);
        e.Pmovsxwd(XMM3, XMM0);
        e.Pmovsxwd(XMM4, XMM1);
        e.Pmulld(XMM3, XMM4);
        e.Psrad(XMM3, 15);
        if (is_q) {
            e.Pshufd(XMM0, XMM0, 0xEE);
            e.Pshufd(XMM1, XMM1, 0xEE);
            e.Pmovsxwd(XMM0, XMM0);
            e.Pmovsxwd(XMM1, XMM1);
            e.Pmulld(XMM0, XMM1);
            e.Psrad(XMM0, 15);
        } else {
            e.Pxor(XMM0, XMM0);
        }
        e.Packssdw(XMM3, XMM0);
        e.Pmovmskb(RAX, XMM2);
        if (!is_q) e.AndImm32(RAX, 0xFF, false);
        e.Test(RAX, RAX, false);
        const size_t j_nosat = e.JccRel8Placeholder(CC_E);
        e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
        e.PatchRel8(j_nosat, e.Size());
        cx.EmitStoreV128(rd, XMM3);
    }
    if (!is_q) cx.EmitZeroVHi64(rd);
}



} // namespace a64_jit_internal

InsnEmitStatus A64Jit::TryEmitFpSimdInsn(InsnEmitCtx& ictx) {
    auto& cx = ictx.cx;
    auto& e = ictx.e;
    auto& slice = ictx.slice;
    const auto* guest_code = ictx.guest_code;
    const size_t count = ictx.count;
    size_t& idx = ictx.idx;
    const uint64_t entry_pc = ictx.entry_pc;
    const uint64_t pc = ictx.pc;
    const uint32_t insn = ictx.insn;
    const bool is_tier2 = ictx.is_tier2;
    const bool exact_fp = ictx.exact_fp;
    const bool region_reads_fpsr_after_fpcr = ictx.region_reads_fpsr_after_fpcr;
    int32_t& active_scope_idx = ictx.active_scope_idx;
    bool& terminal = ictx.terminal;
    const uint8_t track_dirty = ictx.track_dirty;
    const uint8_t* is_branch_target = ictx.is_branch_target;
    auto& cold_stubs = ictx.cold_stubs;
    auto& fixups = ictx.fixups;
    auto& local_patches = ictx.local_patches;
    auto* tier1_sites_ptr = ictx.tier1_sites_ptr;
    auto& branch_gpr = ictx.branch_gpr;
    auto& has_branch_gpr = ictx.has_branch_gpr;
    const bool use_leaves = ictx.use_leaves;
    size_t& leaf_length = ictx.leaf_length;
    unsigned& spliced = ictx.spliced;
    auto emit_dirty_for_insn = [&](size_t ii, Reg addr_r, int32_t disp, uint32_t span, uint32_t rn_reg) {
        ictx.emit_dirty_fn(ictx.lambda_env, ii, addr_r, disp, span, rn_reg);
    };
    auto emit_read_watch = [&](Reg addr_r, int32_t disp, uint32_t rn_reg) {
        ictx.emit_rw_fn(ictx.lambda_env, addr_r, disp, rn_reg);
    };
    auto are_flags_dead_at_target = [&](int64_t tidx, uint64_t target_pc) -> bool {
        return ictx.flags_dead_fn(ictx.lambda_env, tidx, target_pc);
    };
    auto emit_cond_branch = [&](Cc cc, int64_t rel_insns, int64_t tidx, uint64_t target_pc) {
        ictx.cond_br_fn(ictx.lambda_env, cc, rel_insns, tidx, target_pc);
    };
    auto emit_safepoint_reg = [&]() { ictx.safepoint_reg_fn(ictx.lambda_env); };
    auto emit_branch_target = [&](size_t cur_idx, int64_t rel_insns, uint64_t target_pc, bool is_call = false) {
        ictx.branch_tgt_fn(ictx.lambda_env, cur_idx, rel_insns, target_pc, is_call);
    };
    (void)cx; (void)e; (void)slice; (void)guest_code; (void)count; (void)idx;
    (void)entry_pc; (void)pc; (void)insn; (void)is_tier2; (void)exact_fp;
    (void)region_reads_fpsr_after_fpcr; (void)active_scope_idx; (void)terminal;
    (void)track_dirty; (void)is_branch_target; (void)cold_stubs; (void)fixups;
    (void)local_patches; (void)tier1_sites_ptr; (void)branch_gpr; (void)has_branch_gpr;
    (void)use_leaves; (void)leaf_length; (void)spliced; (void)emit_dirty_for_insn;
    (void)emit_read_watch; (void)are_flags_dead_at_target; (void)emit_cond_branch;
    (void)emit_safepoint_reg; (void)emit_branch_target;
        // 28-T2. Tier-2 256-bit AVX2/FMA3 paired AdvSIMD execution + legacy SSE barrier
        if (is_tier2 && !exact_fp && HOT_PARAM(jit_vector_fast) != 0u) {
            if (TryEmitPairedVectorOp(cx, guest_code, idx, count, is_branch_target, exact_fp)) {
                ++idx;
                return InsnEmitStatus::Continue;
            }
        }
        if (cx.HasLiveYmm() && (((insn >> 25) & 7u) == 7u || ((insn >> 25) & 7u) == 6u ||
                                ((insn >> 24) & 0xFu) == 0xFu || ((insn >> 24) & 0xFu) == 0xEu)) {
            cx.FlushAllYmmAndZeroUpper();
        }

        // 28a. Scalar FP S/D/H: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL (0x1E200800 / 0x1E600800 / 0x1EE00800)
        if ((insn & 0xFF200C00u) == 0x1E200800u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t op = (insn >> 12) & 0xFu;
            if (ftype == 3u && op <= 8u) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (ftype <= 1u && op <= 8) { // 0=FMUL,1=FDIV,2=FADD,3=FSUB,4=FMAX,5=FMIN,6=FMAXNM,7=FMINNM,8=FNMUL
                if (exact_fp) {
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                if (op <= 3) {
                    if (is_d) {
                        const Xmm xn = cx.ReadVdRef(rn, XMM0);
                        const Xmm xm = cx.ReadVdRef(rm, XMM1);
                        if (op == 0) e.Vmulsd(XMM0, xn, xm);
                        else if (op == 1) e.Vdivsd(XMM0, xn, xm);
                        else if (op == 2) e.Vaddsd(XMM0, xn, xm);
                        else e.Vsubsd(XMM0, xn, xm);
                        if (cx.IsPinnedV(rd)) {
                            e.MovqXmm(cx.PinnedV(rd), XMM0);
                        } else {
                            e.MovqXmm(XMM0, XMM0);
                            e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        }
                    } else {
                        const Xmm xn = cx.ReadVsRef(rn, XMM0);
                        const Xmm xm = cx.ReadVsRef(rm, XMM1);
                        if (op == 0) e.Vmulss(XMM0, xn, xm);
                        else if (op == 1) e.Vdivss(XMM0, xn, xm);
                        else if (op == 2) e.Vaddss(XMM0, xn, xm);
                        else e.Vsubss(XMM0, xn, xm);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                        e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                if (is_d) {
                    if (op == 8) {
                        const Xmm xn = cx.ReadVdRef(rn, XMM0);
                        const Xmm xm = cx.ReadVdRef(rm, XMM1);
                        e.Vmulsd(XMM0, xn, xm);
                    } else {
                        cx.EmitLoadVd(XMM0, rn);
                        cx.EmitLoadVd(XMM1, rm);
                        EmitScalarFpMinMax(e, true, op == 4 || op == 6, op >= 6);
                    }
                } else {
                    if (op == 8) {
                        const Xmm xn = cx.ReadVsRef(rn, XMM0);
                        const Xmm xm = cx.ReadVsRef(rm, XMM1);
                        e.Vmulss(XMM0, xn, xm);
                    } else {
                        cx.EmitLoadVs(XMM0, rn);
                        cx.EmitLoadVs(XMM1, rm);
                        EmitScalarFpMinMax(e, false, op == 4 || op == 6, op >= 6);
                    }
                }
                if (op == 8) {
                    e.MovXmmToGpr(RAX, XMM0, is_d);
                    e.MovImm64(RCX, is_d ? 0x8000000000000000ull : 0x80000000ull);
                    e.Xor(RAX, RCX, is_d);
                    cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                } else {
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28a2. Scalar FP 3-source: FMADD / FMSUB / FNMADD / FNMSUB (S/D: 0x1F000000..0x1F600000, H: 0x1FC00000)
        if ((insn & 0xFFC00000u) == 0x1FC00000u) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                EmitStateArg(e); e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0xFF800000u) == 0x1F000000u) {
            if (exact_fp) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = ((insn >> 22) & 1u) != 0;
            const bool o1 = ((insn >> 21) & 1u) != 0;
            const bool o0 = ((insn >> 15) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t ra = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const bool direct_d = (cx.IsPinnedV(rd) && rd != rn && rd != rm);
            const Xmm xa = direct_d ? cx.PinnedV(rd) : XMM2;
            if (is_d) {
                const Xmm xn = cx.ReadVdRef(rn, XMM0);
                const Xmm xm = cx.ReadVdRef(rm, XMM1);
                cx.EmitLoadVd(xa, ra);
                if (!o1 && !o0) e.Vfmadd231sd(xa, xn, xm);
                else if (!o1 && o0) e.Vfnmadd231sd(xa, xn, xm);
                else if (o1 && !o0) e.Vfnmsub231sd(xa, xn, xm);
                else e.Vfmsub231sd(xa, xn, xm);
            } else {
                const Xmm xn = cx.ReadVsRef(rn, XMM0);
                const Xmm xm = cx.ReadVsRef(rm, XMM1);
                cx.EmitLoadVs(xa, ra);
                if (!o1 && !o0) e.Vfmadd231ss(xa, xn, xm);
                else if (!o1 && o0) e.Vfnmadd231ss(xa, xn, xm);
                else if (o1 && !o0) e.Vfnmsub231ss(xa, xn, xm);
                else e.Vfmsub231ss(xa, xn, xm);
            }
            if (!direct_d) cx.EmitStoreV128(rd, XMM2);
            return InsnEmitStatus::Continue;
        }

        // 28b. Scalar FP: SCVTF/UCVTF (GPR -> S/D/H), FCVT* (S/D/H -> GPR), FMOV (GPR <-> S/D/H/D[1])
        if ((insn & 0x7F20FC00u) == 0x1E200000u) {
            const bool sf = ((insn >> 31) & 1u) != 0;
            const uint32_t ftype = (insn >> 22) & 3u;
            const bool is_d = (ftype == 1u);
            const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (ftype == 2u && sf && (rmode_op == 0x0Eu || rmode_op == 0x0Fu)) {
                // FMOV Xd, Vn.D[1] (0x0E) / FMOV Vd.D[1], Xn (0x0F)
                if (rmode_op == 0x0Eu) {
                    if (rd != 31u) {
                        const Xmm xs = cx.ReadVRef128(rn, XMM0);
                        e.Pextrq(RAX, xs, 1);
                        cx.StoreGuestReg(rd, RAX, true);
                    }
                } else {
                    cx.LoadGuestReg(RAX, rn, true);
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                    e.Pinsrq(xd, RAX, 1);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (ftype == 3u) {
                if (rmode_op == 0x07u) { // FMOV Hd, Wn/Xn
                    cx.LoadGuestReg(RAX, rn, sf);
                    e.Movzx16To32(RAX, RAX);
                    cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                    return InsnEmitStatus::Continue;
                }
                if (rmode_op == 0x06u) { // FMOV Wd/Xd, Hn
                    if (rd != 31u) {
                        cx.EmitLoadV32ToGpr(RAX, rn);
                        e.Movzx16To32(RAX, RAX);
                        cx.StoreGuestReg(rd, RAX, sf);
                    }
                    return InsnEmitStatus::Continue;
                }
                if (rmode_op == 0x02u || rmode_op == 0x03u) { // SCVTF / UCVTF Hd, Wn/Xn
                    if (rn != 31u) {
                        cx.LoadGuestReg(RAX, rn, true);
                        e.Store64(R14, kOffX(rn), RAX);
                    }
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                if (rmode_op == 0x00u || rmode_op == 0x01u || rmode_op == 0x04u || rmode_op == 0x05u ||
                    rmode_op == 0x08u || rmode_op == 0x09u || rmode_op == 0x10u || rmode_op == 0x11u ||
                    rmode_op == 0x18u || rmode_op == 0x19u) {
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    cx.StoreGuestReg(rd, RAX, sf);
                    return InsnEmitStatus::Continue;
                }
            }
            if (ftype <= 1u && (rmode_op == 0x02 || rmode_op == 0x03)) { // SCVTF (2) / UCVTF (3)
                if (exact_fp) {
                    if (rn != 31u) {
                        cx.LoadGuestReg(RAX, rn, true);
                        e.Store64(R14, kOffX(rn), RAX);
                    }
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                cx.LoadGuestReg(RAX, rn, sf);
                if (rmode_op == 0x03 && sf) { // Exact IEEE-754 UCVTF S/D, Xn (bit-exact sticky rounding for >= 2^63)
                    e.Xorps(XMM0, XMM0);
                    e.Test(RAX, RAX, true);
                    const size_t j_big = e.JccRel32Placeholder(CC_S);
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, true);
                    else e.Cvtsi2ss(XMM0, RAX, true);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_big, e.Size());
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RAX, 1, true);
                    e.AndImm32(RCX, 1, false);
                    e.Or(RAX, RCX, true);
                    if (is_d) { e.Cvtsi2sd(XMM0, RAX, true); e.Addsd(XMM0, XMM0); }
                    else { e.Cvtsi2ss(XMM0, RAX, true); e.Addss(XMM0, XMM0); }
                    e.PatchRel32(j_done, e.Size());
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                e.Xorps(XMM0, XMM0);
                if (rmode_op == 0x03 && !sf) {
                    // 32-bit unsigned -> zero-extended in RAX, convert as 64-bit signed!
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, true);
                    else e.Cvtsi2ss(XMM0, RAX, true);
                } else {
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, sf);
                    else e.Cvtsi2ss(XMM0, RAX, sf);
                }
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && ftype <= 1u && (rmode_op == 0x00 || rmode_op == 0x04 || rmode_op == 0x08 || rmode_op == 0x10 || rmode_op == 0x18 ||
                (!sf && (rmode_op == 0x01 || rmode_op == 0x05 || rmode_op == 0x09 || rmode_op == 0x11 || rmode_op == 0x19)))) {
                // Fast native FCVT{N,A,P,M,Z}{S,U} (S/D -> W/X signed, or S/D -> W unsigned) with exact overflow/NaN fallback
                if (is_d) cx.EmitLoadVd(XMM0, rn);
                else cx.EmitLoadVs(XMM0, rn);
                const uint32_t rmode = rmode_op >> 1;
                if (rmode == 0x0u) { // N (ties to even)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0x8); else e.Roundss(XMM0, XMM0, 0x8);
                } else if (rmode == 0x4u) { // P (+inf / ceil)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0xA); else e.Roundss(XMM0, XMM0, 0xA);
                } else if (rmode == 0x8u) { // M (-inf / floor)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0x9); else e.Roundss(XMM0, XMM0, 0x9);
                } else if (rmode == 0x2u) { // A (ties away from zero: trunc(x + copysign(nextafter(0.5, 0), x)))
                    if (is_d) {
                        e.MovImm64(RAX, 0x8000000000000000ull);
                        e.MovGprToXmm(XMM1, RAX, true);
                        e.Pand(XMM1, XMM0);
                        e.MovImm64(RAX, 0x3FDFFFFFFFFFFFFFull);
                        e.MovGprToXmm(XMM2, RAX, true);
                        e.Por(XMM1, XMM2);
                        e.Addsd(XMM0, XMM1);
                        e.Roundsd(XMM0, XMM0, 0xB);
                    } else {
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Pand(XMM1, XMM0);
                        e.MovImm32(RAX, 0x3EFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Por(XMM1, XMM2);
                        e.Addss(XMM0, XMM1);
                        e.Roundss(XMM0, XMM0, 0xB);
                    }
                }
                if ((rmode_op & 1u) == 0u) { // Signed W/X
                    if (is_d) e.Cvttsd2si(RAX, XMM0, sf);
                    else e.Cvttss2si(RAX, XMM0, sf);
                    if (sf) {
                        e.MovImm64(RCX, 0x8000000000000000ull);
                        e.Cmp(RAX, RCX, true);
                    } else {
                        e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                    }
                    const size_t j_ok = e.JccRel32Placeholder(CC_NE);
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    e.PatchRel32(j_ok, e.Size());
                    cx.StoreGuestReg(rd, RAX, sf);
                    return InsnEmitStatus::Continue;
                } else { // Unsigned W
                    if (is_d) e.Cvttsd2si(RAX, XMM0, true);
                    else e.Cvttss2si(RAX, XMM0, true);
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RCX, 32, true);
                    e.Test(RCX, RCX, true);
                    const size_t j_ok = e.JccRel32Placeholder(CC_E);
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    e.PatchRel32(j_ok, e.Size());
                    cx.StoreGuestReg(rd, RAX, false);
                    return InsnEmitStatus::Continue;
                }
            }
            if (ftype <= 1u && (rmode_op == 0x00 || rmode_op == 0x01 || rmode_op == 0x04 || rmode_op == 0x05 ||
                rmode_op == 0x08 || rmode_op == 0x09 || rmode_op == 0x10 || rmode_op == 0x11 ||
                rmode_op == 0x18 || rmode_op == 0x19)) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                cx.StoreGuestReg(rd, RAX, sf);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u && rmode_op == 0x07) { // FMOV S/D, W/X
                const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, is_d);
                if (cx.IsPinnedV(rd)) {
                    e.MovGprToXmm(cx.PinnedV(rd), rsrc, is_d); // MOVD/MOVQ zeroes upper 96/64 bits!
                } else {
                    if (!is_d && rsrc != RAX) {
                        e.Mov(RAX, rsrc, false);
                        e.Store64(R14, kOffVMem(rd), RAX);
                    } else {
                        e.Store64(R14, kOffVMem(rd), rsrc);
                    }
                    e.StoreImm32(R14, kOffVMem(rd) + 8, 0);
                    e.StoreImm32(R14, kOffVMem(rd) + 12, 0);
                }
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u && rmode_op == 0x06) { // FMOV W/X, S/D
                if (rd == 31u) return InsnEmitStatus::Continue;
                Reg pinned_d{};
                if (cx.IsPinnedV(rn) && cx.GetPinnedReg(rd, false, &pinned_d)) {
                    e.MovXmmToGpr(pinned_d, cx.PinnedV(rn), is_d);
                } else {
                    if (is_d) cx.EmitLoadV64ToGpr(RAX, rn);
                    else cx.EmitLoadV32ToGpr(RAX, rn);
                    cx.StoreGuestReg(rd, RAX, is_d);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28c. Scalar FP: FCMP S/D/H (reg & zero) -> sets ARMv8 NZCV
        if ((insn & 0xFF20FC07u) == 0x1E202000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            if (ftype == 3u) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u) {
            if (exact_fp) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            const bool is_e = ((insn >> 4) & 1u) != 0;
            const bool cmp_zero = ((insn >> 3) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            if (is_d) {
                const Xmm lhs = cx.ReadVdRef(rn, XMM0);
                if (cmp_zero) { e.Xorps(XMM1, XMM1); if (is_e) e.Comisd(lhs, XMM1); else e.Ucomisd(lhs, XMM1); }
                else { const Xmm rhs = cx.ReadVdRef(rm, XMM1); if (is_e) e.Comisd(lhs, rhs); else e.Ucomisd(lhs, rhs); }
            } else {
                const Xmm lhs = cx.ReadVsRef(rn, XMM0);
                if (cmp_zero) { e.Xorps(XMM1, XMM1); if (is_e) e.Comiss(lhs, XMM1); else e.Ucomiss(lhs, XMM1); }
                else { const Xmm rhs = cx.ReadVsRef(rm, XMM1); if (is_e) e.Comiss(lhs, rhs); else e.Ucomiss(lhs, rhs); }
            }
            // Map x86 UCOMIS flags (ZF, CF, PF) -> ARMv8 NZCV:
            //   Equal (ZF=1, PF=0):       Z=1, C=1 (0x60000000)
            //   Less  (CF=1, ZF=0, PF=0): N=1      (0x80000000)
            //   Greater (CF=0, ZF=0):     C=1      (0x20000000)
            //   Unordered (PF=1):         C=1, V=1 (0x30000000)
            e.MovImm32(RAX, PackJitFlags(0x20000000u)); // default: Greater (C=1)
            e.MovImm32(R8, PackJitFlags(0x80000000u));  // Less (N=1)
            e.Cmovcc(CC_B, RAX, R8, false);
            e.MovImm32(RCX, PackJitFlags(0x60000000u));  // Equal (Z=1, C=1)
            e.Cmovcc(CC_E, RAX, RCX, false);
            e.MovImm32(R10, PackJitFlags(0x30000000u)); // Unordered (C=1, V=1)
            e.Cmovcc(CC_P, RAX, R10, false);
            e.Store32(R14, kOffJitFlags, RAX);
            return InsnEmitStatus::Continue;
            }
        }

        // 28c2. Scalar FP: FCCMP / FCCMPE S/D/H (0x1E200400 / 0x1E600400 / 0x1EE00400)
        if ((insn & 0xFF200C00u) == 0x1E200400u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            if (ftype == 3u) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u) {
            if (exact_fp) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            const bool is_e = ((insn >> 4) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t nzcv_imm = insn & 15u;
            const auto cc = EmitCondition(e, cond);
            const size_t use_imm = e.JccRel32Placeholder(static_cast<Cc>(cc ^ 1u));
            if (is_d) {
                cx.EmitLoadVd(XMM0, rn);
                cx.EmitLoadVd(XMM1, rm);
                if (is_e) e.Comisd(XMM0, XMM1); else e.Ucomisd(XMM0, XMM1);
            } else {
                cx.EmitLoadVs(XMM0, rn);
                cx.EmitLoadVs(XMM1, rm);
                if (is_e) e.Comiss(XMM0, XMM1); else e.Ucomiss(XMM0, XMM1);
            }
            e.MovImm32(RAX, PackJitFlags(0x20000000u));
            e.MovImm32(R8, PackJitFlags(0x80000000u));
            e.Cmovcc(CC_B, RAX, R8, false);
            e.MovImm32(RCX, PackJitFlags(0x60000000u));
            e.Cmovcc(CC_E, RAX, RCX, false);
            e.MovImm32(R10, PackJitFlags(0x30000000u));
            e.Cmovcc(CC_P, RAX, R10, false);
            e.Store32(R14, kOffJitFlags, RAX);
            const size_t done = e.JmpRel32Placeholder();
            e.PatchRel32(use_imm, e.Size());
            e.StoreImm32(R14, kOffJitFlags, PackJitFlags(nzcv_imm << 28));
            e.PatchRel32(done, e.Size());
            return InsnEmitStatus::Continue;
            }
        }

        // 28. NEON 2S/4S/2D FP: FADD / FSUB / FMUL / FDIV / FMLA / FMLS / FMAX / FMIN / FMAXNM / FMINNM / FADDP(4S) / FCMEQ / FCMGE / FCMGT
        if (!exact_fp && (insn & 0x9F200400u) == 0x0E200400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t op_key = insn & 0xBFE0FC00u;

            bool handled = true;
            if ((op_key == 0x0E20CC00u || op_key == 0x0EA0CC00u) && is_q) {
                const Xmm xn = cx.ReadVRef128(rn, XMM0);
                const Xmm xm = cx.ReadVRef128(rm, XMM1);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                if (op_key == 0x0E20CC00u) e.Vfmadd231ps(xd, xn, xm);
                else e.Vfnmadd231ps(xd, xn, xm);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                return InsnEmitStatus::Continue;
            }
            if ((op_key == 0x0E20D400u || op_key == 0x0EA0D400u ||
                 op_key == 0x2E20DC00u || op_key == 0x2E20FC00u) && is_q) {
                const Xmm xn = cx.ReadVRef128(rn, XMM0);
                const Xmm xm = cx.ReadVRef128(rm, XMM1);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (op_key == 0x0E20D400u) e.Vaddps(xd, xn, xm);
                else if (op_key == 0x0EA0D400u) e.Vsubps(xd, xn, xm);
                else if (op_key == 0x2E20DC00u) e.Vmulps(xd, xn, xm);
                else e.Vdivps(xd, xn, xm);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                return InsnEmitStatus::Continue;
            }
            if (op_key == 0x0E20D400u || op_key == 0x0EA0D400u || op_key == 0x2E20DC00u ||
                op_key == 0x2E20FC00u || op_key == 0x0E20CC00u || op_key == 0x0EA0CC00u ||
                op_key == 0x0E20F400u || op_key == 0x0EA0F400u || op_key == 0x0E20C400u ||
                op_key == 0x0EA0C400u || op_key == 0x2E20D400u ||
                op_key == 0x0E20E400u || op_key == 0x2E20E400u || op_key == 0x2EA0E400u ||
                op_key == 0x0E20FC00u || op_key == 0x0EA0FC00u || op_key == 0x2EA0D400u) {
                cx.EmitLoadV128(XMM0, rn);
                cx.EmitLoadV128(XMM1, rm);
                if (op_key == 0x0E20D400u) { e.Addps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x0EA0D400u) { e.Subps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x2E20DC00u) { e.Mulps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x2E20FC00u) { e.Divps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x0E20CC00u) {
                    cx.EmitLoadV128(XMM2, rd);
                    e.Vfmadd231ps(XMM2, XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM2);
                } else if (op_key == 0x0EA0CC00u) {
                    cx.EmitLoadV128(XMM2, rd);
                    e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM2);
                } else if (op_key == 0x0E20F400u || op_key == 0x0E20C400u) { // FMAX / FMAXNM
                    EmitVectorFpMinMax4S(e, true, op_key == 0x0E20C400u); cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x0EA0F400u || op_key == 0x0EA0C400u) { // FMIN / FMINNM
                    EmitVectorFpMinMax4S(e, false, op_key == 0x0EA0C400u); cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x2E20D400u) { // FADDP 4S/2S
                    e.Haddps(XMM0, XMM1);
                    if (!is_q) e.Shufps(XMM0, XMM0, 0x08);
                    cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x0E20E400u) { // FCMEQ
                    e.Cmpps(XMM0, XMM1, 0); cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x2E20E400u) { // FCMGE (rm <= rn)
                    e.Cmpps(XMM1, XMM0, 2); cx.EmitStoreV128(rd, XMM1);
                } else if (op_key == 0x2EA0E400u) { // FCMGT (rm < rn)
                    e.Cmpps(XMM1, XMM0, 1); cx.EmitStoreV128(rd, XMM1);
                } else if (op_key == 0x0E20FC00u || op_key == 0x0EA0FC00u) { // FRECPS / FRSQRTS
                    if (op_key == 0x0E20FC00u) { // FRECPS: 2.0f - a * b
                        e.MovImm32(RAX, 0x40000000u);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                    } else { // FRSQRTS: (3.0f - a * b) * 0.5f
                        e.MovImm32(RAX, 0x40400000u);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                        e.MovImm32(RAX, 0x3F000000u);
                        e.MovGprToXmm(XMM3, RAX, false);
                        e.Shufps(XMM3, XMM3, 0x00);
                        e.Mulps(XMM2, XMM3);
                    }
                    // Guard 0*inf / inf*0 and FRSQRTS intermediate overflow (x - x is NaN for both NaN and +/-inf).
                    e.Movdqa(XMM3, XMM2);
                    e.Subps(XMM3, XMM2);
                    e.Cmpps(XMM3, XMM3, 3); // UNORD: all-1s in any NaN or +/-inf lane
                    e.Movmskps(RAX, XMM3);
                    if (!is_q) e.AndImm32(RAX, 3, false);
                    e.Test(RAX, RAX, false);
                    const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                    cx.EmitStoreV128(rd, XMM2);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_slow, e.Size());
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    e.PatchRel32(j_done, e.Size());
                } else { // FABD: |a - b|
                    e.Subps(XMM0, XMM1);
                    e.MovImm32(RAX, 0x7FFFFFFFu);
                    e.MovGprToXmm(XMM2, RAX, false);
                    e.Shufps(XMM2, XMM2, 0x00);
                    e.Andps(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                }
                if (!is_q) {
                    cx.EmitZeroVHi64(rd);
                }
            } else if (is_q && (op_key == 0x0E60D400u || op_key == 0x0EE0D400u ||
                                op_key == 0x2E60DC00u || op_key == 0x2E60FC00u ||
                                op_key == 0x0E60CC00u || op_key == 0x0EE0CC00u)) {
                const Xmm xn = cx.ReadVRef128(rn, XMM0);
                const Xmm xm = cx.ReadVRef128(rm, XMM1);
                if (op_key == 0x0E60CC00u || op_key == 0x0EE0CC00u) {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                    if (op_key == 0x0E60CC00u) e.Vfmadd231pd(xd, xn, xm);
                    else e.Vfnmadd231pd(xd, xn, xm);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                } else {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    if (op_key == 0x0E60D400u) e.Vaddpd(xd, xn, xm);
                    else if (op_key == 0x0EE0D400u) e.Vsubpd(xd, xn, xm);
                    else if (op_key == 0x2E60DC00u) e.Vmulpd(xd, xn, xm);
                    else e.Vdivpd(xd, xn, xm);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                }
            } else {
                handled = false;
            }
            if (handled) return InsnEmitStatus::Continue;
        }

        // 28d. Scalar FP Immediate: FMOV Sd/Dd/Hd, #imm (0x1E201000 / 0x1E601000 / 0x1EE01000)
        if ((insn & 0xFF201FE0u) == 0x1E201000u && ((insn >> 22) & 3u) != 2u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t imm8 = (insn >> 13) & 0xFFu;
            const uint32_t rd = insn & 31u;
            const uint64_t val = (ftype == 1u) ? VfpExpandImm64(imm8)
                                               : (ftype == 3u ? static_cast<uint64_t>(VfpExpandImm16(imm8))
                                                              : static_cast<uint64_t>(VfpExpandImm32(imm8)));
            e.MovImm64(RAX, val);
            cx.EmitStoreGprToV64ZeroHi(rd, RAX);
            return InsnEmitStatus::Continue;
        }

        // 28e. Scalar FP 1-source: FMOV (reg), FABS, FNEG, FSQRT, FCVT (S<->D<->H), FRINT* (0x1E204000) & FCSEL (0x1E200C00)
        if ((insn & 0xFF207C00u) == 0x1E204000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 15) & 0x3Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if ((ftype <= 1u && opc == 7u) ||
                (ftype == 3u && (opc <= 5u || (opc >= 8u && opc <= 15u)))) {
                // FCVT H<->S/D and all scalar FP16 1-source ops (FMOV/FABS/FNEG/FSQRT/FRINT*)
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            if (ftype <= 1u && (opc == 3 || (opc == 5 && !is_d) || (opc == 4 && is_d) || (opc >= 8 && opc <= 15))) {
                if (exact_fp) {
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 3) { // FSQRT
                    if (is_d) { cx.EmitLoadVd(XMM0, rn); e.Sqrtsd(XMM0, XMM0); }
                    else { cx.EmitLoadVs(XMM0, rn); e.Sqrtss(XMM0, XMM0); }
                } else if (opc == 5 && !is_d) { // FCVT Dd, Sn
                    e.Xorps(XMM0, XMM0);
                    cx.EmitLoadVs(XMM1, rn);
                    e.Cvtss2sd(XMM0, XMM1);
                } else if (opc == 4 && is_d) { // FCVT Sd, Dn
                    e.Xorps(XMM0, XMM0);
                    cx.EmitLoadVd(XMM1, rn);
                    e.Cvtsd2ss(XMM0, XMM1);
                } else if (opc == 12) { // FRINTA (ties away): trunc(x + copysign(nextafter(0.5, 0), x))
                    if (is_d) {
                        cx.EmitLoadVd(XMM0, rn);
                        e.MovImm64(RAX, 0x8000000000000000ull);
                        e.MovGprToXmm(XMM1, RAX, true);
                        e.Pand(XMM1, XMM0);
                        e.MovImm64(RAX, 0x3FDFFFFFFFFFFFFFull);
                        e.MovGprToXmm(XMM2, RAX, true);
                        e.Por(XMM1, XMM2);
                        e.Addsd(XMM0, XMM1);
                        e.Roundsd(XMM0, XMM0, 0x0B);
                    } else {
                        cx.EmitLoadVs(XMM0, rn);
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Andps(XMM1, XMM0);
                        e.MovImm32(RAX, 0x3EFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Por(XMM1, XMM2);
                        e.Addss(XMM0, XMM1);
                        e.Roundss(XMM0, XMM0, 0x0B);
                    }
                } else { // FRINTN(8)/P(9)/M(10)/Z(11)/X(14)/I(15)
                    uint8_t mode = 0x08;
                    if (opc == 9) mode = 0x0A;
                    else if (opc == 10) mode = 0x09;
                    else if (opc == 11) mode = 0x0B;
                    else if (opc == 14) mode = 0x04; // FRINTX: current MXCSR rounding + raise PE
                    else if (opc == 15) mode = 0x0C; // FRINTI: current MXCSR rounding, suppress PE
                    if (is_d) { cx.EmitLoadVd(XMM0, rn); e.Roundsd(XMM0, XMM0, mode); }
                    else { cx.EmitLoadVs(XMM0, rn); e.Roundss(XMM0, XMM0, mode); }
                }
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u && opc <= 2) {
                if (opc == 0) {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    if (is_d) cx.EmitLoadVd(xd, rn);
                    else cx.EmitLoadVs(xd, rn);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    return InsnEmitStatus::Continue;
                }
                const Xmm xn = is_d ? cx.ReadVdRef(rn, XMM1) : cx.ReadVsRef(rn, XMM1);
                e.Pcmpeqd(XMM2, XMM2);
                if (opc == 1) {
                    if (is_d) e.Psrlq(XMM2, 1);
                    else e.Psrld(XMM2, 1);
                    e.Vpand(XMM0, xn, XMM2);
                } else {
                    if (is_d) e.Psllq(XMM2, 63);
                    else e.Pslld(XMM2, 31);
                    e.Vpxor(XMM0, xn, XMM2);
                }
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (is_d) e.MovqXmm(xd, XMM0);
                else e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
        }
        if ((insn & 0xFF200C00u) == 0x1E200C00u && ((insn >> 22) & 3u) != 2u) { // FCSEL Sd/Dd/Hd, Sn/Dn/Hn, Sm/Dm/Hm, cond
            const uint32_t ftype = (insn >> 22) & 3u;
            const bool is_d = (ftype == 1u);
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_d) { cx.EmitLoadV64ToGpr(R8, rn); cx.EmitLoadV64ToGpr(R10, rm); }
            else {
                cx.EmitLoadV32ToGpr(R8, rn);
                cx.EmitLoadV32ToGpr(R10, rm);
                if (ftype == 3u) { e.Movzx16To32(R8, R8); e.Movzx16To32(R10, R10); }
            }
            e.Cmovcc(EmitCondition(e, cond), R10, R8, is_d);
            cx.EmitStoreGprToV64ZeroHi(rd, R10);
            return InsnEmitStatus::Continue;
        }

        // 28f. AdvSIMD Modified Immediate: MOVI / MVNI / ORR / BIC / FMOV (imm)
        // [31]=0, [30]=Q, [29]=op, [28:19]=0111100000, [11:10]=01
        if ((insn & 0x9FF80C00u) == 0x0F000400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t op = (insn >> 29) & 1u;
            const uint32_t abc = (insn >> 16) & 7u;
            const uint32_t cmode = (insn >> 12) & 0xFu;
            const uint32_t defgh = (insn >> 5) & 0x1Fu;
            const uint32_t rd = insn & 31u;
            const uint32_t imm8 = (abc << 5) | defgh;
            const uint64_t imm64 = AdvSimdExpandImm(op, cmode, imm8);

            const bool is_orr = (op == 0 && (cmode == 1 || cmode == 3 || cmode == 5 || cmode == 7 || cmode == 9 || cmode == 11));
            const bool is_bic = (op == 1 && (cmode == 1 || cmode == 3 || cmode == 5 || cmode == 7 || cmode == 9 || cmode == 11));
            const bool is_mvni = (op == 1 && !is_bic && cmode < 14);
            const uint64_t val = is_mvni ? ~imm64 : imm64;

            if (is_orr || is_bic) {
                const Xmm xd_in = cx.ReadVRef128(rd, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.MovImm64(RAX, val);
                e.MovGprToXmm(XMM2, RAX, true);
                if (is_q) e.Punpcklqdq(XMM2, XMM2);
                if (is_orr) e.Vpor(xd_out, xd_in, XMM2);
                else e.Vpandn(xd_out, XMM2, xd_in);
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
            } else if (val == 0ull) {
                if (cx.IsPinnedV(rd)) {
                    e.Pxor(cx.PinnedV(rd), cx.PinnedV(rd));
                } else {
                    e.Pxor(XMM0, XMM0);
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
            } else if (is_q) {
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                e.MovImm64(RAX, val);
                e.MovGprToXmm(xd, RAX, true);
                e.Punpcklqdq(xd, xd);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
            } else {
                e.MovImm64(RAX, val);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
            }
            return InsnEmitStatus::Continue;
        }

        // 28g. AdvSIMD Bitwise 3-Same: AND/BIC/ORR(MOV)/ORN/EOR/BSL/BIT/BIF (0x0E201C00)
        if ((insn & 0x9F20FC00u) == 0x0E201C00u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t op = (u_bit << 2) | sz; // 0=AND,1=BIC,2=ORR,3=ORN,4=EOR,5=BSL,6=BIT,7=BIF
            if (op == 2 && rn == rm) { // MOV Vd.16B/8B, Vn.16B/8B
                if (is_q) {
                    if (cx.IsPinnedV(rd) && cx.IsPinnedV(rn)) {
                        e.Movdqa(cx.PinnedV(rd), cx.PinnedV(rn));
                    } else if (cx.IsPinnedV(rd)) {
                        e.MovdquLoad(cx.PinnedV(rd), R14, kOffVMem(rn));
                    } else if (cx.IsPinnedV(rn)) {
                        e.MovdquStore(R14, kOffVMem(rd), cx.PinnedV(rn));
                    } else {
                        e.MovdquLoad(XMM0, R14, kOffVMem(rn));
                        e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    }
                } else {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    cx.EmitLoadVd(xd, rn);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            const Xmm xn = cx.ReadVRef128(rn, XMM1);
            const Xmm xm = cx.ReadVRef128(rm, XMM2);
            const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
            switch (op) {
            case 0: e.Vpand(xd_out, xn, xm); break;             // AND: Rn & Rm
            case 1: e.Vpandn(xd_out, xm, xn); break;            // BIC: (~Rm) & Rn
            case 2: e.Vpor(xd_out, xn, xm); break;              // ORR: Rn | Rm
            case 3:                                             // ORN: Rn | ~Rm
                e.Pcmpeqd(XMM0, XMM0);
                e.Vpandn(XMM0, xm, XMM0);
                e.Vpor(xd_out, xn, XMM0);
                break;
            case 4: e.Vpxor(xd_out, xn, xm); break;             // EOR: Rn ^ Rm
            case 5: {                                           // BSL: Rm ^ (Rd & (Rn ^ Rm))
                const Xmm xd_in = cx.ReadVRef128(rd, XMM3);
                e.Vpxor(XMM0, xn, xm);
                e.Vpand(XMM0, XMM0, xd_in);
                e.Vpxor(xd_out, XMM0, xm);
                break;
            }
            case 6: {                                           // BIT: Rd ^ (Rm & (Rn ^ Rd))
                const Xmm xd_in = cx.ReadVRef128(rd, XMM3);
                e.Vpxor(XMM0, xn, xd_in);
                e.Vpand(XMM0, XMM0, xm);
                e.Vpxor(xd_out, XMM0, xd_in);
                break;
            }
            case 7: {                                           // BIF: Rd ^ ((~Rm) & (Rn ^ Rd))
                const Xmm xd_in = cx.ReadVRef128(rd, XMM3);
                e.Vpxor(XMM0, xn, xd_in);
                e.Vpandn(XMM0, xm, XMM0);
                e.Vpxor(xd_out, XMM0, xd_in);
                break;
            }
            default: break;
            }
            if (!is_q) {
                if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
            } else if (!cx.IsPinnedV(rd)) {
                e.MovdquStore(R14, kOffVMem(rd), XMM0);
            }
            return InsnEmitStatus::Continue;
        }

        // 28h. AdvSIMD Copy: DUP (general), INS (general), UMOV, SMOV, DUP (element)
        // [31]=0, [30]=Q, [29]=op, [28:21]=01110000, [15]=0, [10]=1
        if ((insn & 0x9FE08400u) == 0x0E000400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t op = (insn >> 29) & 1u;
            const uint32_t imm5 = (insn >> 16) & 0x1Fu;
            const uint32_t imm4 = (insn >> 11) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imm5 != 0) {
                const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(imm5)); // 0=B, 1=H, 2=S, 3=D
                const uint32_t idx = imm5 >> (tz + 1);
                const int32_t byte_off = static_cast<int32_t>(idx << tz);
                if (op == 0 && imm4 == 1) { // DUP Vd.T, Rn (general)
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    if (tz == 2) {
                        const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, false);
                        e.MovGprToXmm(xd, rsrc, false);
                        if (is_q) {
                            e.Pshufd(xd, xd, 0x00);
                        } else {
                            e.Pshufd(XMM0, xd, 0x00);
                            e.MovqXmm(xd, XMM0);
                        }
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    if (tz == 3) {
                        const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, true);
                        e.MovGprToXmm(xd, rsrc, true);
                        if (is_q) e.Punpcklqdq(xd, xd);
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.LoadGuestReg(RAX, rn, false);
                    if (tz == 0) { e.Movzx8To32(RAX, RAX); e.MovImm64(RCX, 0x0101010101010101ull); e.Imul(RAX, RCX, true); }
                    else { e.Movzx16To32(RAX, RAX); e.MovImm64(RCX, 0x0001000100010001ull); e.Imul(RAX, RCX, true); }
                    e.MovGprToXmm(xd, RAX, true);
                    if (is_q) e.Punpcklqdq(xd, xd);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (op == 0 && imm4 == 3) { // INS Vd.T[idx], Rn (general)
                    if (tz == 2 || tz == 3) {
                        const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, tz == 3);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                        if (tz == 2) e.Pinsrd(xd, rsrc, static_cast<uint8_t>(idx));
                        else e.Pinsrq(xd, rsrc, static_cast<uint8_t>(idx));
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rd);
                    cx.LoadGuestReg(RAX, rn, false);
                    const int32_t qoff = (byte_off & 8);
                    const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    const uint64_t mask = (tz == 0 ? 0xFFull : 0xFFFFull) << bit_shift;
                    if (tz == 0) e.Movzx8To32(RAX, RAX); else e.Movzx16To32(RAX, RAX);
                    if (bit_shift != 0) e.ShlImm(RAX, bit_shift, true);
                    e.Load64(RCX, R14, kOffVMem(rd) + qoff);
                    e.MovImm64(RDX, ~mask);
                    e.And(RCX, RDX, true);
                    e.Or(RCX, RAX, true);
                    e.Store64(R14, kOffVMem(rd) + qoff, RCX);
                    cx.EmitReloadOneV(rd);
                    return InsnEmitStatus::Continue;
                }
                if (op == 0 && (imm4 == 7 || imm4 == 5)) { // UMOV (7) / SMOV (5)
                    const bool is_signed = (imm4 == 5);
                    const bool is64_dst = is_q;
                    if (rd == 31u) return InsnEmitStatus::Continue;
                    if (!is_signed && (tz == 2 || tz == 3)) {
                        const Xmm xn = cx.ReadVRef128(rn, XMM0);
                        Reg pinned_d{};
                        if (cx.GetPinnedReg(rd, false, &pinned_d)) {
                            if (tz == 2) e.Pextrd(pinned_d, xn, static_cast<uint8_t>(idx));
                            else e.Pextrq(pinned_d, xn, static_cast<uint8_t>(idx));
                        } else {
                            if (tz == 2) e.Pextrd(RAX, xn, static_cast<uint8_t>(idx));
                            else e.Pextrq(RAX, xn, static_cast<uint8_t>(idx));
                            e.Store64(R14, kOffX(rd), RAX);
                        }
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rn);
                    if (tz == 3) {
                        e.Load64(RAX, R14, kOffVMem(rn) + byte_off);
                    } else if (tz == 2) {
                        e.Load32(RAX, R14, kOffVMem(rn) + byte_off);
                        if (is_signed && is64_dst) e.Movsx32To64(RAX, RAX);
                    } else {
                        const int32_t qoff = (byte_off & 8);
                        const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                        e.Load64(RAX, R14, kOffVMem(rn) + qoff);
                        if (bit_shift != 0) e.ShrImm(RAX, bit_shift, true);
                        if (tz == 0) { if (is_signed) e.Movsx8To64(RAX, RAX); else e.Movzx8To32(RAX, RAX); }
                        else { if (is_signed) e.Movsx16To64(RAX, RAX); else e.Movzx16To32(RAX, RAX); }
                    }
                    cx.StoreGuestReg(rd, RAX, is64_dst);
                    return InsnEmitStatus::Continue;
                }
                if (op == 0 && imm4 == 0) { // DUP Vd.T, Vn.T[idx] (element)
                    if (tz == 2 || tz == 3) {
                        const Xmm xn = cx.ReadVRef128(rn, XMM1);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                        const uint8_t shuf = (tz == 2)
                                                 ? static_cast<uint8_t>((idx & 3u) * 0x55u)
                                                 : ((idx & 1u) ? 0xEEu : 0x44u);
                        if (is_q) {
                            e.Pshufd(xd, xn, shuf);
                        } else {
                            e.Pshufd(XMM0, xn, shuf);
                            e.MovqXmm(xd, XMM0);
                        }
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rn);
                    const int32_t qoff = (byte_off & 8);
                    const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    e.Load64(RAX, R14, kOffVMem(rn) + qoff);
                    if (bit_shift != 0) e.ShrImm(RAX, bit_shift, true);
                    if (tz == 0) { e.Movzx8To32(RAX, RAX); e.MovImm64(RCX, 0x0101010101010101ull); e.Imul(RAX, RCX, true); }
                    else { e.Movzx16To32(RAX, RAX); e.MovImm64(RCX, 0x0001000100010001ull); e.Imul(RAX, RCX, true); }
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    e.MovGprToXmm(xd, RAX, true);
                    if (is_q) e.Punpcklqdq(xd, xd);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (op == 1 && is_q) { // INS Vd.T[dst_idx], Vn.T[src_idx]
                    const uint32_t src_idx = imm4 >> tz;
                    if (tz == 2 || tz == 3) {
                        const Xmm xn = cx.ReadVRef128(rn, XMM1);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                        if (tz == 2) {
                            e.Vinsertps(xd, xd, xn, static_cast<uint8_t>(((src_idx & 3u) << 6) | ((idx & 3u) << 4)));
                        } else if ((idx & 1u) == 0u) {
                            e.Vshufps(xd, xn, xd, (src_idx & 1u) ? 0xEEu : 0xE4u);
                        } else if ((src_idx & 1u) == 0u) {
                            e.Vpunpcklqdq(xd, xd, xn);
                        } else {
                            e.Vshufps(xd, xd, xn, 0xE4u);
                        }
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rn);
                    if (rd != rn) cx.EmitFlushOneV(rd);
                    const int32_t src_byte_off = static_cast<int32_t>(src_idx << tz);
                    const int32_t src_qoff = (src_byte_off & 8);
                    const uint8_t src_shift = static_cast<uint8_t>((src_byte_off & 7) * 8);
                    e.Load64(RAX, R14, kOffVMem(rn) + src_qoff);
                    if (src_shift != 0) e.ShrImm(RAX, src_shift, true);
                    const int32_t dst_qoff = (byte_off & 8);
                    const uint8_t dst_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    const uint64_t mask = (tz == 0 ? 0xFFull : 0xFFFFull) << dst_shift;
                    if (tz == 0) e.Movzx8To32(RAX, RAX); else e.Movzx16To32(RAX, RAX);
                    if (dst_shift != 0) e.ShlImm(RAX, dst_shift, true);
                    e.Load64(RCX, R14, kOffVMem(rd) + dst_qoff);
                    e.MovImm64(RDX, ~mask);
                    e.And(RCX, RDX, true);
                    e.Or(RCX, RAX, true);
                    e.Store64(R14, kOffVMem(rd) + dst_qoff, RCX);
                    cx.EmitReloadOneV(rd);
                    return InsnEmitStatus::Continue;
                }
            }
        }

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

        // 28k. AdvSIMD 2-reg misc: FNEG, FABS, NOT(MVN), NEG (S/D), SCVTF/FCVTZS (S/D)
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0x0F && (sz & 2u) != 0) { // FABS (U=0) / FNEG (U=1), sz=2(S) or 3(D)
                const bool is_d = (sz == 3);
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.Pcmpeqd(XMM2, XMM2);
                if (u_bit == 1) {
                    if (is_d) e.Psllq(XMM2, 63);
                    else e.Pslld(XMM2, 31);
                    e.Vpxor(xd_out, xn, XMM2);
                } else {
                    if (is_d) e.Psrlq(XMM2, 1);
                    else e.Psrld(XMM2, 1);
                    e.Vpand(xd_out, xn, XMM2);
                }
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x05 && u_bit == 1 && sz == 0) { // NOT / MVN
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.Pcmpeqd(XMM2, XMM2);
                e.Vpxor(xd_out, xn, XMM2);
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x0B && u_bit == 1 && sz >= 2) { // NEG (2S/4S/2D)
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.Pxor(XMM2, XMM2);
                if (sz == 3) e.Vpsubq(xd_out, XMM2, xn);
                else e.Vpsubd(xd_out, XMM2, xn);
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && opc == 0x1F && u_bit == 1 && (sz == 2 || (sz == 3 && is_q))) { // FSQRT (2S/4S/2D)
                cx.EmitLoadV128(XMM0, rn);
                if (sz == 3) e.Sqrtpd(XMM0, XMM0);
                else e.Sqrtps(XMM0, XMM0);
                cx.EmitStoreV128(rd, XMM0);
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && ((opc == 0x1D && (sz & 2u) == 0 && u_bit == 0) ||
                (opc == 0x1B && (sz & 2u) != 0 && u_bit == 0 && (sz & 1u) == 0))) { // SCVTF (2S/4S/2D) / FCVTZS (2S/4S)
                const bool is_d = (sz & 1u) != 0;
                if (!is_d) {
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x1D) {
                        e.Cvtdq2ps(XMM0, XMM0);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) { cx.EmitZeroVHi64(rd); }
                    } else {
                        // FCVTZS 2S/4S: x86 CVTTPS2DQ produces 0x80000000 on NaN/overflow; fall back for exact ARM saturation.
                        e.Cvttps2dq(XMM0, XMM0);
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Shufps(XMM1, XMM1, 0x00);
                        e.Pcmpeqd(XMM1, XMM0);
                        e.Movmskps(RAX, XMM1);
                        if (!is_q) e.AndImm32(RAX, 3, false);
                        e.Test(RAX, RAX, false);
                        const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) { cx.EmitZeroVHi64(rd); }
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_done, e.Size());
                    }
                    return InsnEmitStatus::Continue;
                }
                // SCVTF 2D (FCVTZS 2D falls through to Section 28v for exact saturating 64-bit conversion)
                cx.EmitFlushOneV(rn);
                const int lanes = is_q ? 2 : 1;
                for (int l = 0; l < lanes; ++l) {
                    const int32_t off = l * 8;
                    e.Load64(RAX, R14, kOffVMem(rn) + off);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    e.MovXmmToGpr(RAX, XMM0, true);
                    e.Store64(R14, kOffVMem(rd) + off, RAX);
                }
                if (!is_q) { e.StoreImm32(R14, kOffVMem(rd) + 8, 0); e.StoreImm32(R14, kOffVMem(rd) + 12, 0); }
                cx.EmitReloadOneV(rd);
                return InsnEmitStatus::Continue;
            }
        }


        // 28l. AdvSIMD 3-Same Integer ADD / SUB (8B/16B/4H/8H/2S/4S/2D) via native SSE2
        if ((insn & 0x9F20FC00u) == 0x0E208400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_sub = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_q || sz < 3u) {
                cx.EmitLoadV128(XMM0, rn);
                cx.EmitLoadV128(XMM1, rm);
                if (sz == 0) { if (is_sub) e.Psubb(XMM0, XMM1); else e.Paddb(XMM0, XMM1); }
                else if (sz == 1) { if (is_sub) e.Psubw(XMM0, XMM1); else e.Paddw(XMM0, XMM1); }
                else if (sz == 2) { if (is_sub) e.Psubd(XMM0, XMM1); else e.Paddd(XMM0, XMM1); }
                else { if (is_sub) e.Psubq(XMM0, XMM1); else e.Paddq(XMM0, XMM1); }
                cx.EmitStoreV128(rd, XMM0);
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
        }


        // 28m. AdvSIMD Permute: ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 (bit 29 == 0; EXT has bit 29 == 1)
        if ((insn & 0xBF208C00u) == 0x0E000800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 7u; // 1=UZP1, 2=TRN1, 3=ZIP1, 5=UZP2, 6=TRN2, 7=ZIP2
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (sz == 3 && is_q && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xm = cx.ReadVRef128(rm, XMM2);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (opc < 5) e.Vpunpcklqdq(xd, xn, xm);
                else e.Vpunpckhqdq(xd, xn, xm);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            if (sz == 2 && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xm = cx.ReadVRef128(rm, XMM2);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (!is_q) {
                    e.Vpunpckldq(XMM0, xn, xm);
                    if (opc >= 5) e.Pshufd(XMM0, XMM0, 0xEE);
                    e.MovqXmm(xd, XMM0);
                } else if (opc == 3) { // ZIP1 4S: [rn0, rm0, rn1, rm1]
                    e.Vpunpckldq(xd, xn, xm);
                } else if (opc == 7) { // ZIP2 4S: [rn2, rm2, rn3, rm3]
                    e.Vpunpckhdq(xd, xn, xm);
                } else if (opc == 1) { // UZP1 4S: [rn0, rn2, rm0, rm2]
                    e.Vshufps(xd, xn, xm, 0x88);
                } else if (opc == 5) { // UZP2 4S: [rn1, rn3, rm1, rm3]
                    e.Vshufps(xd, xn, xm, 0xDD);
                } else if (opc == 2) { // TRN1 4S: [rn0, rm0, rn2, rm2]
                    e.Vshufps(XMM0, xn, xm, 0x88);
                    e.Pshufd(xd, XMM0, 0xD8);
                } else { // TRN2 4S: [rn1, rm1, rn3, rm3]
                    e.Vshufps(XMM0, xn, xm, 0xDD);
                    e.Pshufd(xd, XMM0, 0xD8);
                }
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            if (sz < 2 && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                cx.EmitLoadV128(XMM0, rn);
                cx.EmitLoadV128(XMM1, rm);
                if (opc == 3u) { // ZIP1
                    if (sz == 0u) e.Punpcklbw(XMM0, XMM1);
                    else e.Punpcklwd(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else if (opc == 7u) { // ZIP2
                    if (is_q) {
                        if (sz == 0u) e.Punpckhbw(XMM0, XMM1);
                        else e.Punpckhwd(XMM0, XMM1);
                    } else {
                        e.Psrldq(XMM0, 4);
                        e.Psrldq(XMM1, 4);
                        if (sz == 0u) e.Punpcklbw(XMM0, XMM1);
                        else e.Punpcklwd(XMM0, XMM1);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else { // UZP1(1) / UZP2(5) / TRN1(2) / TRN2(6)
                    uint8_t ma[16], mb[16];
                    std::memset(ma, 0x80, 16);
                    std::memset(mb, 0x80, 16);
                    const int esize = 1 << sz;
                    const int total = is_q ? 16 : 8;
                    const int half = (total / esize) / 2;
                    if (opc == 1u || opc == 5u) {
                        const int part = (opc == 5u) ? 1 : 0;
                        for (int i = 0; i < half; ++i) {
                            for (int b = 0; b < esize; ++b) {
                                ma[i * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                                mb[(half + i) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                            }
                        }
                    } else {
                        const int part = (opc == 6u) ? 1 : 0;
                        for (int i = 0; i < half; ++i) {
                            for (int b = 0; b < esize; ++b) {
                                ma[(i * 2) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                                mb[(i * 2 + 1) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                            }
                        }
                    }
                    uint64_t alo = 0, ahi = 0, blo = 0, bhi = 0;
                    std::memcpy(&alo, ma, 8); std::memcpy(&ahi, ma + 8, 8);
                    std::memcpy(&blo, mb, 8); std::memcpy(&bhi, mb + 8, 8);
                    EmitLoadConst128(e, XMM2, XMM4, alo, ahi);
                    EmitLoadConst128(e, XMM3, XMM4, blo, bhi);
                    e.Pshufb(XMM0, XMM2);
                    e.Pshufb(XMM1, XMM3);
                    e.Por(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28n. AdvSIMD Scalar 2-reg misc: SCVTF / UCVTF / FCVTZS / FCVTZU / NEG (0x5E200800 / 0x7E200800)
        if ((insn & 0xDF3E0C00u) == 0x5E200800u) {
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (!exact_fp && opc == 0x1D && (sz & 2u) == 0) {
                // SCVTF (U=0, opc=0x1D), UCVTF (U=1, opc=0x1D)
                const bool is_d = (sz & 1u) != 0;
                if (is_d) cx.EmitLoadV64ToGpr(RAX, rn);
                else cx.EmitLoadV32ToGpr(RAX, rn);
                e.Xorps(XMM0, XMM0);
                if (is_d && u_bit == 1u) { // Exact IEEE-754 UCVTF Dd, Dn (sticky rounding for >= 2^63)
                    e.Test(RAX, RAX, true);
                    const size_t j_big = e.JccRel32Placeholder(CC_S);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_big, e.Size());
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RAX, 1, true);
                    e.AndImm32(RCX, 1, false);
                    e.Or(RAX, RCX, true);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    e.Addsd(XMM0, XMM0);
                    e.PatchRel32(j_done, e.Size());
                } else {
                    const bool use64 = is_d || (u_bit == 1u);
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, use64);
                    else e.Cvtsi2ss(XMM0, RAX, use64);
                }
                e.MovXmmToGpr(RAX, XMM0, is_d);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && opc == 0x1B && (sz & 2u) != 0 && !(u_bit == 1u && (sz & 1u) != 0)) {
                // Fast FCVTZS (Sd/Dd) and FCVTZU (Sd) with exact saturation/NaN fallback; FCVTZU Dd falls through below.
                const bool is_d = (sz & 1u) != 0;
                if (is_d) cx.EmitLoadVd(XMM0, rn);
                else cx.EmitLoadVs(XMM0, rn);
                size_t j_slow = 0;
                if (u_bit == 0u) {
                    if (is_d) {
                        e.Cvttsd2si(RAX, XMM0, true);
                        e.MovImm64(RCX, 0x8000000000000000ull);
                        e.Cmp(RAX, RCX, true);
                    } else {
                        e.Cvttss2si(RAX, XMM0, false);
                        e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                    }
                    j_slow = e.JccRel32Placeholder(CC_E);
                } else {
                    e.Cvttss2si(RAX, XMM0, true);
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RCX, 32, true);
                    e.Test(RCX, RCX, true);
                    j_slow = e.JccRel32Placeholder(CC_NE);
                }
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                const size_t j_done = e.JmpRel32Placeholder();
                e.PatchRel32(j_slow, e.Size());
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                e.PatchRel32(j_done, e.Size());
                return InsnEmitStatus::Continue;
            }
            if ((opc == 0x16u && u_bit == 1u && sz == 1u) ||
                (((opc == 0x12u && u_bit == 1u) || opc == 0x14u) && sz <= 2u)) {
                // Scalar FCVTXN (Sd, Dn) and scalar saturating narrow (SQXTUN / SQXTN / UQXTN)
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdNarrowWiden), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x0B && u_bit == 1 && sz == 3) { // NEG Dd, Dn
                cx.EmitLoadV64ToGpr(RAX, rn);
                e.Neg(RAX, true);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            const bool sz_hi = (sz & 2u) != 0;
            if (ArmSimdFcvtMode(opc, sz_hi) >= 0 ||
                (!sz_hi && opc == 0x1Du) ||
                (sz_hi && (opc == 0x0Cu || opc == 0x0Du || (opc == 0x0Eu && !u_bit) ||
                           opc == 0x1Du || (opc == 0x1Fu && !u_bit)))) {
                // Scalar FCVT{N,M,A,P,Z}{S,U}, FRECPE, FRSQRTE, FRECPX, FCM{GT,GE,EQ,LE,LT} #0
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28n2. AdvSIMD Scalar Pairwise: ADDP / FADDP / FMAXP / FMINP / FMAXNMP / FMINNMP (0x5E300800 / 0x7E300800)
        if ((insn & 0xDF3E0C00u) == 0x5E300800u) {
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (!u_bit && sz == 3u && opc == 0x1Bu) { // ADDP Dd, Vn.2D
                cx.EmitLoadV128(XMM0, rn);
                e.Movdqa(XMM1, XMM0);
                e.Psrldq(XMM1, 8);
                e.Paddq(XMM0, XMM1);
                e.MovqXmm(XMM0, XMM0);
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            if (u_bit && (opc == 0x0Du || opc == 0x0Fu || opc == 0x0Cu)) {
                const bool is_d = (sz & 1u) != 0;
                const bool is_min = (sz & 2u) != 0;
                if (!exact_fp && !is_d) {
                    cx.EmitLoadV128(XMM0, rn);
                    e.Movdqa(XMM1, XMM0);
                    e.Shufps(XMM1, XMM1, 0x55);
                    if (opc == 0x0Du) {
                        e.Addss(XMM0, XMM1);
                    } else {
                        EmitVectorFpMinMax4S(e, !is_min, opc == 0x0Cu);
                    }
                    e.MovXmmToGpr(RAX, XMM0, false);
                    cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && opc == 0x0Du) { // FADDP Dd, Vn.2D
                    cx.EmitLoadV128(XMM0, rn);
                    e.Movdqa(XMM1, XMM0);
                    e.Psrldq(XMM1, 8);
                    e.Addsd(XMM0, XMM1);
                    e.MovqXmm(XMM0, XMM0);
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdScalarPairwise), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28o. AdvSIMD CNT (8B/16B), REV64/REV32/REV16/NOT/RBIT, and Across-Lanes
        if ((insn & 0xBFFFFC00u) == 0x0E205800u ||
            ((insn & 0x9F3E0C00u) == 0x0E200800u &&
             ((((insn >> 12) & 0x1Fu) == 0x00u) ||
              (((insn >> 12) & 0x1Fu) == 0x01u && ((insn >> 29) & 1u) == 0u) ||
              (((insn >> 12) & 0x1Fu) == 0x05u && ((insn >> 29) & 1u) == 1u && ((insn >> 22) & 3u) <= 1u))) ||
            ((insn & 0x9F3E0C00u) == 0x0E300800u &&
             (((insn >> 12) & 0x1Fu) == 0x03u || ((insn >> 12) & 0x1Fu) == 0x1Bu ||
              ((insn >> 12) & 0x1Fu) == 0x0Au || ((insn >> 12) & 0x1Fu) == 0x1Au ||
              ((insn >> 12) & 0x1Fu) == 0x0Cu || ((insn >> 12) & 0x1Fu) == 0x0Fu))) {
            const bool is_cnt = (insn & 0xBFFFFC00u) == 0x0E205800u;
            const bool is_rev_not = !is_cnt && ((insn & 0x9F3E0C00u) == 0x0E200800u);
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_rev_not && !(opc == 0x05u && is_u && sz == 1u)) {
                cx.EmitLoadV128(XMM0, rn);
                if (opc == 0x05u && is_u && sz == 0u) { // NOT
                    e.Pcmpeqd(XMM1, XMM1);
                    e.Pxor(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else if (opc == 0x00u && !is_u && sz == 2u) { // REV64 .4S / .2S
                    e.Pshufd(XMM0, XMM0, 0xB1);
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else {
                    uint8_t m[16];
                    std::memset(m, 0x80, 16);
                    const int n = is_q ? 16 : 8;
                    const int cont = (opc == 1u) ? 2 : (is_u ? 4 : 8);
                    const int elem = 1 << sz;
                    for (int c = 0; c < n; c += cont) {
                        for (int ei = 0; ei < cont; ei += elem) {
                            const int rev_e = cont - elem - ei;
                            for (int b = 0; b < elem; ++b) {
                                m[c + ei + b] = static_cast<uint8_t>(c + rev_e + b);
                            }
                        }
                    }
                    uint64_t mlo = 0, mhi = 0;
                    std::memcpy(&mlo, m, 8); std::memcpy(&mhi, m + 8, 8);
                    EmitLoadConst128(e, XMM1, XMM2, mlo, mhi);
                    e.Pshufb(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (!is_cnt && !is_rev_not && is_q && sz == 2u && !is_u && opc == 0x1Bu) { // ADDV Sd, Vn.4S
                cx.EmitLoadV128(XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0x4E);
                e.Paddd(XMM0, XMM1);
                e.Pshufd(XMM1, XMM0, 0xB1);
                e.Paddd(XMM0, XMM1);
                e.MovXmmToGpr(RAX, XMM0, false);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (!is_cnt && !is_rev_not && is_q && sz == 2u && (opc == 0x0Au || opc == 0x1Au)) { // SMAXV/UMAXV/SMINV/UMINV 4S
                cx.EmitLoadV128(XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0x4E);
                if (opc == 0x0Au) { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                e.Pshufd(XMM1, XMM0, 0xB1);
                if (opc == 0x0Au) { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                e.MovXmmToGpr(RAX, XMM0, false);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && !is_cnt && !is_rev_not && is_q && is_u && (opc == 0x0Cu || opc == 0x0Fu)) { // FMAXV/FMINV/FMAXNMV/FMINNMV 4S (U=1; U=0 is FP16 4H/8H)
                const bool is_min = (sz & 2u) != 0;
                const bool is_nm = (opc == 0x0Cu);
                cx.EmitLoadV128(XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0xB1); // [e1, e0, e3, e2] -> lane0=op(e0,e1), lane2=op(e2,e3)
                EmitVectorFpMinMax4S(e, !is_min, is_nm);
                e.Pshufd(XMM1, XMM0, 0x4E); // lane0=op(e2,e3)
                EmitVectorFpMinMax4S(e, !is_min, is_nm);
                e.MovXmmToGpr(RAX, XMM0, false);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (is_cnt) { // CNT Vd.8B / Vd.16B (nibble popcount LUT via pshufb)
                cx.EmitLoadV128(XMM0, rn);
                if (!is_q) e.MovqXmm(XMM0, XMM0); // zero upper 64 bits so upper popcounts stay 0
                EmitLoadConst128(e, XMM1, XMM4, 0x0302020102010100ull, 0x0403030203020201ull);
                EmitLoadConst128(e, XMM2, XMM4, 0x0F0F0F0F0F0F0F0Full, 0x0F0F0F0F0F0F0F0Full);
                e.Movdqa(XMM3, XMM0);
                e.Pand(XMM3, XMM2);   // low nibbles
                e.Psrlw(XMM0, 4);
                e.Pand(XMM0, XMM2);   // high nibbles
                e.Movdqa(XMM4, XMM1);
                e.Pshufb(XMM4, XMM3);
                e.Pshufb(XMM1, XMM0);
                e.Paddb(XMM4, XMM1);
                cx.EmitStoreV128(rd, XMM4);
                return InsnEmitStatus::Continue;
            }
            const uint64_t fn = is_cnt
                                    ? reinterpret_cast<uint64_t>(&MariachiiSimdCnt)
                                    : (is_rev_not
                                           ? reinterpret_cast<uint64_t>(&MariachiiSimdRev)
                                           : reinterpret_cast<uint64_t>(&MariachiiSimdAcrossLanes));
            cx.EmitFlushPinnedV();
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, fn);
            e.CallReg(RAX);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            cx.EmitReloadPinnedV();
            return InsnEmitStatus::Continue;
        }

        // 28p. FP <-> Fixed-Point Convert: SCVTF / UCVTF / FCVTZS / FCVTZU (fixed-point)
        if ((insn & 0x5F200000u) == 0x1E000000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t rmode = (insn >> 19) & 3u;
            const uint32_t opc = (insn >> 16) & 7u;
            const uint32_t scale = (insn >> 10) & 63u;
            const bool is64 = (insn >> 31) != 0;
            if ((ftype == 0u || ftype == 1u || ftype == 3u) && (is64 || scale >= 32u) &&
                ((rmode == 3u && (opc == 0u || opc == 1u)) || (rmode == 0u && (opc == 2u || opc == 3u)))) {
                const bool is_d = (ftype == 1u);
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                const int fbits = 64 - static_cast<int>(scale);
                const double mult = std::ldexp(1.0, fbits);
                if (!exact_fp && ftype <= 1u && rmode == 0u && (opc == 2u || (opc == 3u && !is64))) { // SCVTF (32/64) or UCVTF (32)
                    cx.LoadGuestReg(RAX, rn, is64);
                    e.Xorps(XMM0, XMM0);
                    e.Cvtsi2sd(XMM0, RAX, is64 || opc == 3u);
                    const double inv = std::ldexp(1.0, -fbits);
                    uint64_t inv_bits = 0;
                    std::memcpy(&inv_bits, &inv, 8);
                    e.MovImm64(RAX, inv_bits);
                    e.MovGprToXmm(XMM1, RAX, true);
                    e.Mulsd(XMM0, XMM1);
                    if (!is_d) {
                        e.Xorps(XMM1, XMM1);
                        e.Cvtsd2ss(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && ftype <= 1u && rmode == 3u && (opc == 0u || (opc == 1u && !is64))) { // FCVTZS (32/64) or FCVTZU (32)
                    if (is_d) {
                        cx.EmitLoadVd(XMM0, rn);
                    } else {
                        e.Xorps(XMM0, XMM0);
                        cx.EmitLoadVs(XMM1, rn);
                        e.Cvtss2sd(XMM0, XMM1);
                    }
                    uint64_t mult_bits = 0;
                    std::memcpy(&mult_bits, &mult, 8);
                    e.MovImm64(RAX, mult_bits);
                    e.MovGprToXmm(XMM1, RAX, true);
                    e.Mulsd(XMM0, XMM1);
                    if (opc == 0u) {
                        e.Cvttsd2si(RAX, XMM0, is64);
                        if (is64) {
                            e.MovImm64(RCX, 0x8000000000000000ull);
                            e.Cmp(RAX, RCX, true);
                        } else {
                            e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                        }
                        const size_t j_ok = e.JccRel32Placeholder(CC_NE);
                        cx.EmitFlushPinnedV();
                        e.Push(RDI); e.Push(RSI); e.Push(R11);
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiFpFixedToInt));
                        e.CallReg(RAX);
                        e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                        cx.EmitReloadPinnedV();
                        e.PatchRel32(j_ok, e.Size());
                        cx.StoreGuestReg(rd, RAX, is64);
                    } else {
                        e.Cvttsd2si(RAX, XMM0, true);
                        e.Mov(RCX, RAX, true);
                        e.ShrImm(RCX, 32, true);
                        e.Test(RCX, RCX, true);
                        const size_t j_ok = e.JccRel32Placeholder(CC_E);
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiFpFixedToInt), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_ok, e.Size());
                        cx.StoreGuestReg(rd, RAX, false);
                    }
                    return InsnEmitStatus::Continue;
                }
                // Sync pinned GPRs if read/written by helper (64-bit unsigned fixed-point)
                if (rmode == 0u && rn != 31u) {
                    cx.LoadGuestReg(RAX, rn, true);
                    e.Store64(R14, kOffX(rn), RAX);
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiFpFixedCvt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                if (rmode == 3u && rd != 31u) {
                    e.Load64(RAX, R14, kOffX(rd));
                    cx.StoreGuestReg(rd, RAX, is64);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28t. AdvSIMD EXT (0 Q 101110 00 0 Rm 0 imm4 0 Rn Rd) -> native SSSE3 PALIGNR (16B) or GPR shift/or (8B)
        if ((insn & 0xBFE08400u) == 0x2E000000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t imm4 = (insn >> 11) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_q) {
                cx.EmitLoadV128(XMM0, rm);
                cx.EmitLoadV128(XMM1, rn);
                e.Palignr(XMM0, XMM1, static_cast<uint8_t>(imm4));
                cx.EmitStoreV128(rd, XMM0);
            } else {
                const uint32_t pos = imm4 & 7u;
                cx.EmitLoadV64ToGpr(RAX, rn);
                if (pos != 0) {
                    cx.EmitLoadV64ToGpr(RCX, rm);
                    e.ShrImm(RAX, static_cast<uint8_t>(pos * 8u), true);
                    e.ShlImm(RCX, static_cast<uint8_t>((8u - pos) * 8u), true);
                    e.Or(RAX, RCX, true);
                }
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
            }
            return InsnEmitStatus::Continue;
        }

        // 28s. AdvSIMD SSHLL / USHLL / SSHLL2 / USHLL2 (SXTL / UXTL) + 2-reg misc SHLL/SHLL2
        if (((insn & 0x9F80FC00u) == 0x0F00A400u && ((insn >> 19) & 0x7u) != 0) ||
            (insn & 0xBF3FFC00u) == 0x2E213800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            bool is_u = true;
            int esize = 0;
            uint8_t shift = 0;
            if ((insn & 0xBF3FFC00u) == 0x2E213800u) {
                const uint32_t sz = (insn >> 22) & 3u;
                if (sz <= 2u) {
                    esize = 1 << sz;
                    shift = static_cast<uint8_t>(esize * 8);
                }
            } else {
                is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t immh = (insn >> 19) & 0xFu;
                const uint32_t immb = (insn >> 16) & 0x7u;
                if (immh & 4u) esize = 4;
                else if (immh & 2u) esize = 2;
                else if (immh & 1u) esize = 1;
                if (esize > 0) {
                    shift = static_cast<uint8_t>(((immh << 3) | immb) - static_cast<uint32_t>(esize * 8));
                }
            }
            if (esize > 0) {
                cx.EmitLoadV128(XMM0, rn);
                if (is_q) e.Psrldq(XMM0, 8);
                if (esize == 1) {
                    if (is_u) e.Pmovzxbw(XMM0, XMM0);
                    else e.Pmovsxbw(XMM0, XMM0);
                    if (shift != 0u) e.Psllw(XMM0, shift);
                } else if (esize == 2) {
                    if (is_u) e.Pmovzxwd(XMM0, XMM0);
                    else e.Pmovsxwd(XMM0, XMM0);
                    if (shift != 0u) e.Pslld(XMM0, shift);
                } else {
                    if (is_u) e.Pmovzxdq(XMM0, XMM0);
                    else e.Pmovsxdq(XMM0, XMM0);
                    if (shift != 0u) e.Psllq(XMM0, shift);
                }
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdShll), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28s2. AdvSIMD Vector & Scalar Shift by Immediate (SHL/SSHR/USHR/SRSHR/URSHR/SSRA/USRA/SLI/SRI/SHRN/fixed-CVT)
        if (((insn & 0x9F800400u) == 0x0F000400u || (insn & 0xDF800400u) == 0x5F000400u) &&
            ((insn >> 19) & 0xFu) != 0) {
            const bool is_scalar = ((insn >> 28) & 1u) != 0;
            const bool is_q = !is_scalar && (((insn >> 30) & 1u) != 0);
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t immh = (insn >> 19) & 0xFu;
            const uint32_t immb = (insn >> 16) & 0x7u;
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t immhb = (immh << 3) | immb;
            if (!is_scalar && !is_u && immh < 8u && (opc == 0x10u || opc == 0x11u) &&
                HOT_PARAM(jit_vector_fast)) {
                const unsigned sz = immh >= 4 ? 2 : immh >= 2 ? 1 : 0;
                EmitNarrow(cx, rd, rn, sz, is_q, (16u << sz) - immhb, opc == 0x11u);
                return InsnEmitStatus::Continue;
            }
            if (!is_scalar && immh >= 1u && immh <= 3u &&
                ((opc == 0x12u || opc == 0x13u) || (is_u && (opc == 0x10u || opc == 0x11u)))) {
                // SQSHRN/SQRSHRN (!U, 0x12/0x13), SQSHRUN/SQRSHRUN (U, 0x10/0x11), UQSHRN/UQRSHRN (U, 0x12/0x13)
                const uint32_t sz = (immh >= 2u) ? 1u : 0u; // 0: 8H->8B/16B, 1: 4S->4H/8H
                const uint8_t rsh = static_cast<uint8_t>((16u << sz) - immhb);
                const bool is_round = (opc & 1u) != 0u;
                const bool src_unsigned = is_u && (opc >= 0x12u);
                const bool dst_unsigned = is_u;
                cx.EmitLoadV128(XMM0, rn);
                if (is_round) {
                    e.Movdqa(XMM1, XMM0);
                    if (rsh > 1u) {
                        if (sz == 0u) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else e.Psrld(XMM1, static_cast<uint8_t>(rsh - 1u));
                    }
                    e.MovImm32(RAX, sz == 0u ? 0x00010001u : 0x00000001u);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    e.Pand(XMM1, XMM3);
                }
                if (sz == 0u) {
                    if (src_unsigned) e.Psrlw(XMM0, rsh);
                    else e.Psraw(XMM0, rsh);
                    if (is_round) e.Paddw(XMM0, XMM1);
                } else {
                    if (src_unsigned) e.Psrld(XMM0, rsh);
                    else e.Psrad(XMM0, rsh);
                    if (is_round) e.Paddd(XMM0, XMM1);
                }
                e.Movdqa(XMM2, XMM0);
                if (src_unsigned) {
                    e.MovImm32(RAX, sz == 0u ? 0x00FF00FFu : 0x0000FFFFu);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    if (sz == 0u) { e.Pminuw(XMM0, XMM3); e.Pcmpeqw(XMM2, XMM0); }
                    else { e.Pminud(XMM0, XMM3); e.Pcmpeqd(XMM2, XMM0); }
                    e.Pxor(XMM1, XMM1);
                    if (sz == 0u) e.Packuswb(XMM0, XMM1);
                    else e.Packusdw(XMM0, XMM1);
                    e.Pmovmskb(RAX, XMM2);
                } else {
                    e.Pxor(XMM1, XMM1);
                    if (dst_unsigned) {
                        if (sz == 0u) { e.Packuswb(XMM0, XMM1); e.Pmovzxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
                        else { e.Packusdw(XMM0, XMM1); e.Pmovzxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
                    } else {
                        if (sz == 0u) { e.Packsswb(XMM0, XMM1); e.Pmovsxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
                        else { e.Packssdw(XMM0, XMM1); e.Pmovsxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
                    }
                    e.Pmovmskb(RAX, XMM3);
                }
                e.CmpImm32(RAX, 0xFFFF, false);
                const size_t j_nosat = e.JccRel8Placeholder(CC_E);
                e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
                e.PatchRel8(j_nosat, e.Size());
                if (is_q) {
                    cx.EmitLoadV128(XMM1, rd);
                    e.Punpcklqdq(XMM1, XMM0);
                    cx.EmitStoreV128(rd, XMM1);
                } else {
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            // Native SSE2 fast-path for SHL (!is_u, opc=0x0A), USHR (is_u, opc=0x00), SSHR (!is_u, opc=0x00) on H/S/D,
            // plus 8-bit SHL/USHR, USRA/SSRA (opc=0x02, B/H/S), and URSHR/SRSHR (opc=0x04, B/H/S).
            int esize = 0;
            if (immh & 8u) esize = 8;
            else if (immh & 4u) esize = 4;
            else if (immh & 2u) esize = 2;
            else if (immh & 1u) esize = 1;
            if ((!is_scalar || esize == 8) && esize >= 2 &&
                ((opc == 0x0Au && !is_u) || (opc == 0x00u && (is_u || esize <= 4)))) {
                const uint8_t lsh = static_cast<uint8_t>(immhb - static_cast<uint32_t>(esize * 8));
                const uint8_t rsh = static_cast<uint8_t>(static_cast<uint32_t>(esize * 16) - immhb);
                cx.EmitLoadV128(XMM0, rn);
                if (opc == 0x0Au) { // SHL
                    if (esize == 2) e.Psllw(XMM0, lsh);
                    else if (esize == 4) e.Pslld(XMM0, lsh);
                    else e.Psllq(XMM0, lsh);
                } else if (is_u) { // USHR
                    if (esize == 2) e.Psrlw(XMM0, rsh);
                    else if (esize == 4) e.Psrld(XMM0, rsh);
                    else e.Psrlq(XMM0, rsh);
                } else { // SSHR (H/S)
                    if (esize == 2) e.Psraw(XMM0, rsh);
                    else e.Psrad(XMM0, rsh);
                }
                cx.EmitStoreV128(rd, XMM0);
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
            if (!is_scalar && esize >= 1 && esize <= 4 &&
                ((esize == 1 && ((opc == 0x0Au && !is_u) || opc == 0x00u)) ||
                 opc == 0x02u || opc == 0x04u || opc == 0x06u)) {
                const uint8_t lsh = static_cast<uint8_t>(immhb - static_cast<uint32_t>(esize * 8));
                const uint8_t rsh = static_cast<uint8_t>(static_cast<uint32_t>(esize * 16) - immhb);
                auto splat_byte = [&](Xmm dst, uint8_t b) {
                    e.MovImm32(RAX, static_cast<uint32_t>(b) * 0x01010101u);
                    e.MovGprToXmm(dst, RAX, false);
                    e.Pshufd(dst, dst, 0);
                };
                auto emit_shr_vec = [&](Xmm dst, int esz, uint8_t sh, bool is_unsigned) {
                    if (esz == 1) {
                        if (is_unsigned) {
                            if (sh >= 8u) e.Pxor(dst, dst);
                            else {
                                e.Psrlw(dst, sh);
                                splat_byte(XMM3, static_cast<uint8_t>(0xFFu >> sh));
                                e.Pand(dst, XMM3);
                            }
                        } else {
                            // Arithmetic right shift of packed int8 via int16 shifts (clamps count >= 8 to 7).
                            const uint8_t eff = (sh >= 8u) ? 7u : sh;
                            e.Movdqa(XMM2, dst);
                            e.Psllw(XMM2, 8);
                            e.Psraw(XMM2, static_cast<uint8_t>(8u + eff));
                            e.MovImm32(RAX, 0x00FF00FFu);
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Pshufd(XMM3, XMM3, 0);
                            e.Pand(XMM2, XMM3);
                            e.Psraw(dst, static_cast<uint8_t>(8u + eff));
                            e.Psllw(dst, 8);
                            e.Por(dst, XMM2);
                        }
                    } else if (esz == 2) {
                        if (is_unsigned) {
                            if (sh >= 16u) e.Pxor(dst, dst);
                            else e.Psrlw(dst, sh);
                        } else {
                            e.Psraw(dst, sh);
                        }
                    } else {
                        if (is_unsigned) {
                            if (sh >= 32u) e.Pxor(dst, dst);
                            else e.Psrld(dst, sh);
                        } else {
                            e.Psrad(dst, sh);
                        }
                    }
                };
                cx.EmitLoadV128(XMM0, rn);
                if (opc == 0x0Au) { // 8-bit SHL
                    if (lsh > 0u) {
                        e.Psllw(XMM0, lsh);
                        splat_byte(XMM1, static_cast<uint8_t>(0xFFu << lsh));
                        e.Pand(XMM0, XMM1);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                } else if (opc == 0x00u) { // 8-bit USHR / SSHR
                    emit_shr_vec(XMM0, 1, rsh, is_u);
                    cx.EmitStoreV128(rd, XMM0);
                } else if (opc == 0x02u) { // USRA / SSRA (B/H/S)
                    emit_shr_vec(XMM0, esize, rsh, is_u);
                    cx.EmitLoadV128(XMM1, rd);
                    if (esize == 1) e.Paddb(XMM1, XMM0);
                    else if (esize == 2) e.Paddw(XMM1, XMM0);
                    else e.Paddd(XMM1, XMM0);
                    cx.EmitStoreV128(rd, XMM1);
                } else { // URSHR / SRSHR (0x04) & URSRA / SRSRA (0x06) (B/H/S)
                    e.Movdqa(XMM1, XMM0);
                    if (rsh > 1u) {
                        if (esize == 1) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else if (esize == 2) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else e.Psrld(XMM1, static_cast<uint8_t>(rsh - 1u));
                    }
                    const uint32_t one_pat = (esize == 1) ? 0x01010101u : (esize == 2 ? 0x00010001u : 0x00000001u);
                    e.MovImm32(RAX, one_pat);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    e.Pand(XMM1, XMM3);
                    emit_shr_vec(XMM0, esize, rsh, is_u);
                    if (esize == 1) e.Paddb(XMM0, XMM1);
                    else if (esize == 2) e.Paddw(XMM0, XMM1);
                    else e.Paddd(XMM0, XMM1);
                    if (opc == 0x06u) {
                        cx.EmitLoadV128(XMM2, rd);
                        if (esize == 1) e.Paddb(XMM0, XMM2);
                        else if (esize == 2) e.Paddw(XMM0, XMM2);
                        else e.Paddd(XMM0, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                }
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
            if (!is_scalar && esize >= 1 && is_u && (opc == 0x0Au || opc == 0x08u)) { // SLI (0x0A) / SRI (0x08) B/H/S/D
                const uint32_t bits = static_cast<uint32_t>(esize * 8);
                const uint8_t lsh = static_cast<uint8_t>(immhb - bits);
                const uint8_t rsh = static_cast<uint8_t>(bits * 2u - immhb);
                auto splat_u32 = [&](Xmm dst, uint32_t pat) {
                    e.MovImm32(RAX, pat);
                    e.MovGprToXmm(dst, RAX, false);
                    e.Pshufd(dst, dst, 0);
                };
                if (opc == 0x0Au) { // SLI
                    cx.EmitLoadV128(XMM0, rn);
                    if (lsh > 0u) {
                        if (esize == 1) {
                            e.Psllw(XMM0, lsh);
                            splat_u32(XMM1, static_cast<uint32_t>(static_cast<uint8_t>(0xFFu << lsh)) * 0x01010101u);
                            e.Pand(XMM0, XMM1);
                        } else if (esize == 2) {
                            e.Psllw(XMM0, lsh);
                        } else if (esize == 4) {
                            e.Pslld(XMM0, lsh);
                        } else {
                            e.Psllq(XMM0, lsh);
                        }
                        cx.EmitLoadV128(XMM2, rd);
                        if (esize == 1) {
                            splat_u32(XMM1, ((1u << lsh) - 1u) * 0x01010101u);
                        } else if (esize == 2) {
                            splat_u32(XMM1, ((1u << lsh) - 1u) * 0x00010001u);
                        } else if (esize == 4) {
                            splat_u32(XMM1, (1u << lsh) - 1u);
                        } else {
                            const uint64_t km = (1ull << lsh) - 1ull;
                            EmitLoadConst128(e, XMM1, XMM3, km, km);
                        }
                        e.Pand(XMM2, XMM1);
                        e.Por(XMM0, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                } else { // SRI
                    if (rsh >= bits) {
                        if (!is_q) cx.EmitZeroVHi64(rd);
                    } else {
                        cx.EmitLoadV128(XMM0, rn);
                        if (esize == 1) {
                            e.Psrlw(XMM0, rsh);
                            splat_u32(XMM1, (0xFFu >> rsh) * 0x01010101u);
                            e.Pand(XMM0, XMM1);
                            splat_u32(XMM1, (~(0xFFu >> rsh) & 0xFFu) * 0x01010101u);
                        } else if (esize == 2) {
                            e.Psrlw(XMM0, rsh);
                            splat_u32(XMM1, (~(0xFFFFu >> rsh) & 0xFFFFu) * 0x00010001u);
                        } else if (esize == 4) {
                            e.Psrld(XMM0, rsh);
                            splat_u32(XMM1, ~(0xFFFFFFFFu >> rsh));
                        } else {
                            e.Psrlq(XMM0, rsh);
                            const uint64_t km = ~(~0ull >> rsh);
                            EmitLoadConst128(e, XMM1, XMM3, km, km);
                        }
                        cx.EmitLoadV128(XMM2, rd);
                        e.Pand(XMM2, XMM1);
                        e.Por(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                    }
                }
                if (!is_q) cx.EmitZeroVHi64(rd);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdShiftImm), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28s3. AdvSIMD Table Lookup (TBL / TBX): 0 Q 001110 000 Rm 0 len op 00 Rn Rd
        if ((insn & 0xBFE08C00u) == 0x0E000000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t len = ((insn >> 13) & 3u) + 1u;
            const bool is_tbx = ((insn >> 12) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (((len == 1u || len == 2u) && !is_tbx) || HOT_PARAM(jit_vector_fast)) {
                EmitTableLookup(cx, rd, rn, rm, len, is_tbx, is_q);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdTbl), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28y. AdvSIMD Narrow/Widen 2-Reg Misc: XTN/XTN2, SQXTUN, SQXTN/UQXTN, FCVTN, FCVTL
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            if (opc == 0x12u || opc == 0x14u || opc == 0x16u || opc == 0x17u) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t size = (insn >> 22) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (opc == 0x12u && !is_u && size <= 2u) { // XTN / XTN2
                    EmitNarrow(cx, rd, rn, size, is_q);
                    return InsnEmitStatus::Continue;
                }
                if (((opc == 0x12u && is_u) || (opc == 0x14u && !is_u)) && size <= 1u) { // SQXTUN / SQXTN (8H/4S)
                    EmitSatNarrow(cx, rd, rn, size, is_u, is_q);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 0x14u && is_u && size <= 1u) { // UQXTN / UQXTN2 (8H->8B/16B, 4S->4H/8H)
                    cx.EmitLoadV128(XMM0, rn);
                    e.Movdqa(XMM2, XMM0);
                    e.MovImm32(RAX, size == 0u ? 0x00FF00FFu : 0x0000FFFFu);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    if (size == 0u) { e.Pminuw(XMM0, XMM3); e.Pcmpeqw(XMM2, XMM0); }
                    else { e.Pminud(XMM0, XMM3); e.Pcmpeqd(XMM2, XMM0); }
                    e.Pxor(XMM1, XMM1);
                    if (size == 0u) e.Packuswb(XMM0, XMM1);
                    else e.Packusdw(XMM0, XMM1);
                    e.Pmovmskb(RAX, XMM2);
                    e.CmpImm32(RAX, 0xFFFF, false);
                    const size_t j_nosat = e.JccRel8Placeholder(CC_E);
                    e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
                    e.PatchRel8(j_nosat, e.Size());
                    if (is_q) {
                        cx.EmitLoadV128(XMM1, rd);
                        e.Punpcklqdq(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdNarrowWiden), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28z. AdvSIMD Three Different (SADDL/UADDL/SADDW/UADDW/SSUBL/USUBL/SSUBW/USUBW/SMULL/UMULL/SMLAL/UMLAL/SQDMULL/SQDMLAL/SQDMLSL/PMULL/ADDHN)
        if ((insn & 0x9F200C00u) == 0x0E200000u &&
            (((insn >> 22) & 3u) != 3u ||
             ((((insn >> 12) & 0xFu) == 0xEu) && (((insn >> 29) & 1u) == 0u)))) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u; // 0=B->H, 1=H->S, 2=S->D
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0x0u || opc == 0x1u || opc == 0x2u || opc == 0x3u ||
                opc == 0x4u || opc == 0x6u ||
                ((opc == 0x5u || opc == 0x7u) && sz <= 1u) ||
                opc == 0x8u || opc == 0xAu || opc == 0xCu) {
                auto emit_widen = [&](Xmm dst, uint32_t vreg) {
                    cx.EmitLoadV128(dst, vreg);
                    if (is_q) e.Psrldq(dst, 8);
                    if (sz == 0u) { if (is_u) e.Pmovzxbw(dst, dst); else e.Pmovsxbw(dst, dst); }
                    else if (sz == 1u) { if (is_u) e.Pmovzxwd(dst, dst); else e.Pmovsxwd(dst, dst); }
                    else { if (is_u) e.Pmovzxdq(dst, dst); else e.Pmovsxdq(dst, dst); }
                };
                auto emit_add_wide = [&](Xmm d, Xmm s) {
                    if (sz == 0u) e.Paddw(d, s);
                    else if (sz == 1u) e.Paddd(d, s);
                    else e.Paddq(d, s);
                };
                auto emit_sub_wide = [&](Xmm d, Xmm s) {
                    if (sz == 0u) e.Psubw(d, s);
                    else if (sz == 1u) e.Psubd(d, s);
                    else e.Psubq(d, s);
                };
                if (opc == 0x0u || opc == 0x2u) { // ADDL / SUBL
                    emit_widen(XMM0, rn);
                    emit_widen(XMM1, rm);
                    if (opc == 0x0u) emit_add_wide(XMM0, XMM1); else emit_sub_wide(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 0x1u || opc == 0x3u) { // ADDW / SUBW
                    cx.EmitLoadV128(XMM0, rn);
                    emit_widen(XMM1, rm);
                    if (opc == 0x1u) emit_add_wide(XMM0, XMM1); else emit_sub_wide(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 0x4u || opc == 0x6u) { // ADDHN/RADDHN (0x4), SUBHN/RSUBHN (0x6)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (opc == 0x4u) emit_add_wide(XMM0, XMM1);
                    else emit_sub_wide(XMM0, XMM1);
                    if (is_u) {
                        if (sz == 0u) {
                            e.MovImm32(RAX, 0x00800080u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Pshufd(XMM2, XMM2, 0);
                            e.Paddw(XMM0, XMM2);
                        } else if (sz == 1u) {
                            e.MovImm32(RAX, 0x00008000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Pshufd(XMM2, XMM2, 0);
                            e.Paddd(XMM0, XMM2);
                        } else {
                            EmitLoadConst128(e, XMM2, XMM3, 0x0000000080000000ull, 0x0000000080000000ull);
                            e.Paddq(XMM0, XMM2);
                        }
                    }
                    if (sz == 0u) {
                        e.Psrlw(XMM0, 8);
                        EmitLoadConst128(e, XMM2, XMM3, 0x0E0C0A0806040200ull, 0x8080808080808080ull);
                        e.Pshufb(XMM0, XMM2);
                    } else if (sz == 1u) {
                        e.Psrld(XMM0, 16);
                        EmitLoadConst128(e, XMM2, XMM3, 0x0D0C090805040100ull, 0x8080808080808080ull);
                        e.Pshufb(XMM0, XMM2);
                    } else {
                        e.Psrlq(XMM0, 32);
                        e.Pshufd(XMM0, XMM0, 0x08);
                        e.MovqXmm(XMM0, XMM0);
                    }
                    if (is_q) {
                        cx.EmitLoadV128(XMM1, rd);
                        e.Punpcklqdq(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                if ((opc == 0x5u || opc == 0x7u) && sz <= 1u) { // SABAL/UABAL (0x5), SABDL/UABDL (0x7)
                    emit_widen(XMM0, rn);
                    emit_widen(XMM1, rm);
                    emit_sub_wide(XMM0, XMM1);
                    if (sz == 0u) e.Pabsw(XMM0, XMM0);
                    else e.Pabsd(XMM0, XMM0);
                    if (opc == 0x5u) {
                        cx.EmitLoadV128(XMM2, rd);
                        emit_add_wide(XMM2, XMM0);
                        cx.EmitStoreV128(rd, XMM2);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                // MULL (0xC) / MLAL (0x8) / MLSL (0xA)
                emit_widen(XMM0, rn);
                emit_widen(XMM1, rm);
                if (sz == 0u) e.Pmullw(XMM0, XMM1);
                else if (sz == 1u) e.Pmulld(XMM0, XMM1);
                else { if (is_u) e.Pmuludq(XMM0, XMM1); else e.Pmuldq(XMM0, XMM1); }
                if (opc == 0x8u) {
                    cx.EmitLoadV128(XMM2, rd);
                    emit_add_wide(XMM2, XMM0);
                    cx.EmitStoreV128(rd, XMM2);
                } else if (opc == 0xAu) {
                    cx.EmitLoadV128(XMM2, rd);
                    emit_sub_wide(XMM2, XMM0);
                    cx.EmitStoreV128(rd, XMM2);
                } else {
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3Diff), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28x. AdvSIMD Scalar DUP (element): 0101 1110 000 imm5 000001 Rn Rd
        if ((insn & 0xFFE0FC00u) == 0x5E000400u) {
            const uint32_t imm5 = (insn >> 16) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imm5 & 4u) { // Sd = Vn.S[idx]
                const uint32_t lane = (imm5 >> 3) & 3u;
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (cx.IsPinnedV(rn)) {
                    e.Vinsertps(xd, cx.PinnedV(rn), cx.PinnedV(rn), static_cast<uint8_t>((lane << 6) | 0x0Eu));
                } else {
                    e.MovssLoad(xd, R14, kOffVMem(rn) + static_cast<int32_t>(lane * 4u));
                }
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            if (imm5 & 8u) { // Dd = Vn.D[idx]
                const uint32_t idx = (imm5 >> 4) & 1u;
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (cx.IsPinnedV(rn)) {
                    if (idx == 0u) {
                        e.MovqXmm(xd, cx.PinnedV(rn));
                    } else {
                        e.Pshufd(XMM0, cx.PinnedV(rn), 0xEE);
                        e.MovqXmm(xd, XMM0);
                    }
                } else {
                    e.MovsdLoad(xd, R14, kOffVMem(rn) + static_cast<int32_t>(idx * 8u));
                }
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdScalarDup), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28w. AdvSIMD Vector & Scalar x Indexed Element (FMUL/FMLA/FMLS/MUL/MLA/MLS/SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL/SQDMULL/SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH)
        if ((insn & 0x9F000400u) == 0x0F000000u || (insn & 0xDF000400u) == 0x5F000000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            if (opc != 0xEu) {
                const bool q = ((insn >> 30) & 1u) != 0;
                const bool u = ((insn >> 29) & 1u) != 0;
                const bool is_scalar = ((insn >> 28) & 1u) != 0;
                const uint32_t size = (insn >> 22) & 3u;
                const uint32_t L = (insn >> 21) & 1u;
                const uint32_t M = (insn >> 20) & 1u;
                const uint32_t rm_low = (insn >> 16) & 0xFu;
                const uint32_t H = (insn >> 11) & 1u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                const bool is_fp = (opc == 0x1u || opc == 0x5u || opc == 0x9u);

                if (!exact_fp && is_fp && !u && size == 2u && (opc == 0x9u || opc == 0x1u || opc == 0x5u)) {
                    const uint32_t rm = (M << 4) | rm_low;
                    const uint32_t eidx = (H << 1) | L;
                    if (is_scalar) {
                        const Xmm xn = cx.ReadVsRef(rn, XMM0);
                        Xmm xm = XMM1;
                        if (cx.IsPinnedV(rm)) {
                            if (eidx == 0u) xm = cx.PinnedV(rm);
                            else e.Pshufd(XMM1, cx.PinnedV(rm), static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.MovssLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(eidx * 4u));
                        }
                        if (opc == 0x9u) {
                            e.Vmulss(XMM0, xn, xm);
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                            e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const bool direct_d = (cx.IsPinnedV(rd) && rd != rn && (xm != cx.PinnedV(rd)));
                            const Xmm xd = direct_d ? cx.PinnedV(rd) : XMM2;
                            cx.EmitLoadVs(xd, rd);
                            if (opc == 0x1u) e.Vfmadd231ss(xd, xn, xm);
                            else e.Vfnmadd231ss(xd, xn, xm);
                            if (!direct_d) cx.EmitStoreV128(rd, XMM2);
                        }
                    } else {
                        const Xmm xn = cx.ReadVRef128(rn, XMM0);
                        if (cx.IsPinnedV(rm)) {
                            e.Pshufd(XMM1, cx.PinnedV(rm), static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.VbroadcastssLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(eidx * 4u));
                        }
                        if (q) {
                            if (opc == 0x9u) {
                                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                                e.Vmulps(xd, xn, XMM1);
                                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                            } else {
                                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                                if (opc == 0x1u) e.Vfmadd231ps(xd, xn, XMM1);
                                else e.Vfnmadd231ps(xd, xn, XMM1);
                                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                            }
                        } else {
                            Xmm res = XMM0;
                            if (opc == 0x9u) {
                                e.Vmulps(XMM0, xn, XMM1);
                            } else {
                                cx.EmitLoadV128(XMM2, rd);
                                if (opc == 0x1u) e.Vfmadd231ps(XMM2, xn, XMM1);
                                else e.Vfnmadd231ps(XMM2, xn, XMM1);
                                res = XMM2;
                            }
                            if (cx.IsPinnedV(rd)) {
                                e.MovqXmm(cx.PinnedV(rd), res);
                            } else {
                                e.MovqXmm(XMM0, res);
                                e.MovdquStore(R14, kOffVMem(rd), XMM0);
                            }
                        }
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && is_fp && !u && size == 3u && q && (opc == 0x9u || opc == 0x1u || opc == 0x5u)) {
                    const uint32_t rm = (M << 4) | rm_low;
                    if (is_scalar) {
                        const Xmm xn = cx.ReadVdRef(rn, XMM0);
                        Xmm xm = XMM1;
                        if (cx.IsPinnedV(rm)) {
                            if (H == 0u) xm = cx.PinnedV(rm);
                            else e.Pshufd(XMM1, cx.PinnedV(rm), 0xEE);
                        } else {
                            e.MovsdLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(H * 8u));
                        }
                        if (opc == 0x9u) {
                            e.Vmulsd(XMM0, xn, xm);
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                            e.MovqXmm(xd, XMM0);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const bool direct_d = (cx.IsPinnedV(rd) && rd != rn && (xm != cx.PinnedV(rd)));
                            const Xmm xd = direct_d ? cx.PinnedV(rd) : XMM2;
                            cx.EmitLoadVd(xd, rd);
                            if (opc == 0x1u) e.Vfmadd231sd(xd, xn, xm);
                            else e.Vfnmadd231sd(xd, xn, xm);
                            if (!direct_d) cx.EmitStoreV128(rd, XMM2);
                        }
                    } else {
                        const Xmm xn = cx.ReadVRef128(rn, XMM0);
                        if (cx.IsPinnedV(rm)) {
                            e.Pshufd(XMM1, cx.PinnedV(rm), H ? 0xEEu : 0x44u);
                        } else {
                            e.MovddupLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(H * 8u));
                        }
                        if (opc == 0x9u) {
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                            e.Vmulpd(xd, xn, XMM1);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                            if (opc == 0x1u) e.Vfmadd231pd(xd, xn, XMM1);
                            else e.Vfnmadd231pd(xd, xn, XMM1);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM2);
                        }
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!is_fp && !is_scalar && !u && (size == 1u || size == 2u) &&
                    (opc == 0x8u || opc == 0x0u || opc == 0x4u)) { // Integer MUL / MLA / MLS by element (4H/8H/2S/4S)
                    if (size == 1u) {
                        const uint32_t rm = rm_low;
                        const uint32_t eidx = (H << 2) | (L << 1) | M;
                        cx.EmitLoadV128(XMM1, rm);
                        if (eidx < 4u) {
                            e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0x00u);
                        } else {
                            e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0xAAu);
                        }
                        cx.EmitLoadV128(XMM0, rn);
                        e.Pmullw(XMM0, XMM1);
                        if (opc == 0x8u) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x0u) e.Paddw(XMM2, XMM0);
                            else e.Psubw(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    } else {
                        const uint32_t rm = (M << 4) | rm_low;
                        const uint32_t eidx = (H << 1) | L;
                        cx.EmitLoadV128(XMM1, rm);
                        e.Pshufd(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        cx.EmitLoadV128(XMM0, rn);
                        e.Pmulld(XMM0, XMM1);
                        if (opc == 0x8u) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x0u) e.Paddd(XMM2, XMM0);
                            else e.Psubd(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    }
                    if (!q) cx.EmitZeroVHi64(rd);
                    return InsnEmitStatus::Continue;
                }
                if (!is_fp && !is_scalar && (size == 1u || size == 2u) &&
                    (opc == 0xAu || opc == 0x2u || opc == 0x6u)) { // Widening SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL by element
                    if (size == 1u) { // 4H -> 4S (Q=1 selects high 64 bits of Rn)
                        const uint32_t rm = rm_low;
                        const uint32_t eidx = (H << 2) | (L << 1) | M;
                        cx.EmitLoadV128(XMM0, rn);
                        if (q) e.Pshufd(XMM0, XMM0, 0xEEu);
                        if (u) e.Pmovzxwd(XMM0, XMM0);
                        else e.Pmovsxwd(XMM0, XMM0);
                        cx.EmitLoadV128(XMM1, rm);
                        if (eidx < 4u) {
                            e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0xAAu);
                        }
                        if (u) e.Pmovzxwd(XMM1, XMM1);
                        else e.Pmovsxwd(XMM1, XMM1);
                        e.Pmulld(XMM0, XMM1);
                        if (opc == 0xAu) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x2u) e.Paddd(XMM2, XMM0);
                            else e.Psubd(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    } else { // 2S -> 2D (Q=1 selects high 64 bits of Rn)
                        const uint32_t rm = (M << 4) | rm_low;
                        const uint32_t eidx = (H << 1) | L;
                        cx.EmitLoadV128(XMM0, rn);
                        if (q) e.Pshufd(XMM0, XMM0, 0xEEu);
                        e.Pshufd(XMM0, XMM0, 0x50u); // [a0, a0, a1, a1]
                        cx.EmitLoadV128(XMM1, rm);
                        e.Pshufd(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        if (u) e.Pmuludq(XMM0, XMM1);
                        else e.Pmuldq(XMM0, XMM1);
                        if (opc == 0xAu) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x2u) e.Paddq(XMM2, XMM0);
                            else e.Psubq(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!is_fp && !is_scalar && !u && size == 1u && (opc == 0xCu || opc == 0xDu)) { // SQDMULH / SQRDMULH by element (4H/8H)
                    const uint32_t rm = rm_low;
                    const uint32_t eidx = (H << 2) | (L << 1) | M;
                    cx.EmitLoadV128(XMM1, rm);
                    if (eidx < 4u) {
                        e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        e.Pshufd(XMM1, XMM1, 0x00u);
                    } else {
                        e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                        e.Pshufd(XMM1, XMM1, 0xAAu);
                    }
                    cx.EmitLoadV128(XMM0, rn);
                    EmitQdMulH16(cx, opc == 0xDu, q, rd);
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdByElem), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28v. AdvSIMD 2-Reg Misc FP catch-all (FABS/FNEG/FSQRT/FRECPE/FRSQRTE/SCVTF/UCVTF/FCVT*/FRINT*/FCM* #0)
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            if ((opc >= 0x0Cu && opc <= 0x0Fu) || (opc >= 0x18u && opc <= 0x1Fu)) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const bool sz_hi = ((insn >> 23) & 1u) != 0;
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (!exact_fp && !is_d && !sz_hi && opc == 0x1Du) { // SCVTF (!u) / UCVTF (u) 4S / 2S
                    cx.EmitLoadV128(XMM0, rn);
                    if (!is_u) {
                        e.Cvtdq2ps(XMM0, XMM0);
                    } else {
                        // Exact IEEE-754 u32->f32: lo16 + 65536.0f * hi16 (both halves exact in f32, single rounding)
                        e.Movdqa(XMM1, XMM0);
                        e.Psrld(XMM1, 16);
                        e.Pslld(XMM0, 16);
                        e.Psrld(XMM0, 16);
                        e.Cvtdq2ps(XMM0, XMM0);
                        e.Cvtdq2ps(XMM1, XMM1);
                        e.MovImm32(RAX, 0x47800000u); // 65536.0f
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfmadd231ps(XMM0, XMM1, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                if (sz_hi && (opc == 0x0Fu || (!exact_fp && opc == 0x1Fu && is_u)) && (!is_d || is_q)) { // FABS / FNEG / FSQRT 4S/2S/2D
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x1Fu) {
                        if (is_d) e.Sqrtpd(XMM0, XMM0);
                        else e.Sqrtps(XMM0, XMM0);
                    } else if (!is_d) {
                        e.MovImm32(RAX, is_u ? 0x80000000u : 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Shufps(XMM1, XMM1, 0x00);
                        if (is_u) e.Xorps(XMM0, XMM1);
                        else e.Andps(XMM0, XMM1);
                    } else {
                        const uint64_t m64 = is_u ? 0x8000000000000000ull : 0x7FFFFFFFFFFFFFFFull;
                        EmitLoadConst128(e, XMM1, XMM2, m64, m64);
                        if (is_u) e.Pxor(XMM0, XMM1);
                        else e.Pand(XMM0, XMM1);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && !is_d && sz_hi &&
                    (opc == 0x0Cu || opc == 0x0Du || (opc == 0x0Eu && !is_u))) {
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x0Cu && !is_u) { // FCMGT #0 (0 < a)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM1, XMM0, 1); cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x0Cu && is_u) { // FCMGE #0 (0 <= a)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM1, XMM0, 2); cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x0Du && !is_u) { // FCMEQ #0 (a == 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 0); cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x0Du && is_u) { // FCMLE #0 (a <= 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 2); cx.EmitStoreV128(rd, XMM0);
                    } else { // FCMLT #0 (a < 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 1); cx.EmitStoreV128(rd, XMM0);
                    }
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp) {
                    const int rmode = ArmSimdFrintMode(opc, is_u, sz_hi);
                    if (rmode >= 0 && rmode != 4 && (!is_d || is_q)) {
                        static constexpr uint8_t kSseRmode[7] = {0x08, 0x0A, 0x09, 0x0B, 0x08, 0x0C, 0x04};
                        cx.EmitLoadV128(XMM0, rn);
                        if (is_d) e.Roundpd(XMM0, XMM0, kSseRmode[rmode]);
                        else e.Roundps(XMM0, XMM0, kSseRmode[rmode]);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) { cx.EmitZeroVHi64(rd); }
                        return InsnEmitStatus::Continue;
                    }
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x02u || opc == 0x04u || opc == 0x06u || opc == 0x07u ||
                opc == 0x08u || opc == 0x09u || opc == 0x0Au || opc == 0x0Bu) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t sz = (insn >> 22) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (sz <= 2u && (opc == 0x02u || opc == 0x06u) && HOT_PARAM(jit_vector_fast)) {
                    EmitPairwiseLong(cx, rd, rn, sz, is_u, opc == 0x06u, is_q);
                    return InsnEmitStatus::Continue;
                }
                if (sz <= 2u && (opc == 0x08u || opc == 0x09u || (opc == 0x0Au && !is_u) || opc == 0x0Bu)) {
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x0Bu && !is_u) { // ABS
                        if (sz == 0) e.Pabsb(XMM0, XMM0);
                        else if (sz == 1) e.Pabsw(XMM0, XMM0);
                        else e.Pabsd(XMM0, XMM0);
                        cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x0Bu && is_u) { // NEG
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Psubb(XMM1, XMM0);
                        else if (sz == 1) e.Psubw(XMM1, XMM0);
                        else e.Psubd(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x08u && !is_u) { // CMGT #0
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                        else e.Pcmpgtd(XMM0, XMM1);
                        cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x08u && is_u) { // CMGE #0 (a >= 0 == !(0 > a))
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM1, XMM0);
                        else if (sz == 1) e.Pcmpgtw(XMM1, XMM0);
                        else e.Pcmpgtd(XMM1, XMM0);
                        e.Pcmpeqd(XMM2, XMM2);
                        e.Pxor(XMM1, XMM2);
                        cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x09u && !is_u) { // CMEQ #0
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                        else e.Pcmpeqd(XMM0, XMM1);
                        cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x09u && is_u) { // CMLE #0 (a <= 0 == !(a > 0))
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                        else e.Pcmpgtd(XMM0, XMM1);
                        e.Pcmpeqd(XMM2, XMM2);
                        e.Pxor(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                    } else { // CMLT #0 (0 > a)
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM1, XMM0);
                        else if (sz == 1) e.Pcmpgtw(XMM1, XMM0);
                        else e.Pcmpgtd(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    }
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscInt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28u. AdvSIMD 3-Same FP catch-all (vector + scalar: FADDP/FMAX/FMIN/FMLS/FCM*/FABD/2D)
        if ((insn & 0x9F200400u) == 0x0E200400u || (insn & 0xDF200400u) == 0x5E200400u) {
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            if (opc >= 0x18u && opc <= 0x1Fu) {
                const bool is_scalar = ((insn >> 28) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const bool sz_hi = ((insn >> 23) & 1u) != 0;
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (!exact_fp && !is_scalar && !is_d) {
                    const bool is_q = ((insn >> 30) & 1u) != 0;
                    if (opc == 0x1Au && is_u && !sz_hi) { // FADDP 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (is_q) {
                            e.Haddps(XMM0, XMM1);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Haddps(XMM0, XMM0);
                        }
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if ((opc == 0x1Eu || opc == 0x18u) && !is_u) { // FMAX / FMIN / FMAXNM / FMINNM 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        EmitVectorFpMinMax4S(e, !sz_hi, opc == 0x18u);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Eu && is_u) { // FMAXP / FMINP 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (is_q) {
                            e.Movdqa(XMM2, XMM0);
                            e.Shufps(XMM2, XMM1, 0x88); // [a0, a2, b0, b2]
                            e.Shufps(XMM0, XMM1, 0xDD); // [a1, a3, b1, b3]
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1); // [a0, a1, b0, b1]
                            e.Movdqa(XMM1, XMM0);
                            e.Shufps(XMM0, XMM0, 0x88); // [a0, b0, ...]
                            e.Shufps(XMM1, XMM1, 0xDD); // [a1, b1, ...]
                        }
                        EmitVectorFpMinMax4S(e, !sz_hi, false);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Au && is_u && sz_hi) { // FABD 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        e.Subps(XMM0, XMM1);
                        e.MovImm32(RAX, 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Andps(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Fu && !is_u) { // vector FRECPS (!sz_hi) / FRSQRTS (sz_hi) 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (!is_q) {
                            e.MovqXmm(XMM0, XMM0);
                            e.MovqXmm(XMM1, XMM1);
                        }
                        if (!sz_hi) {
                            e.MovImm32(RAX, 0x40000000u); // 2.0f
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Shufps(XMM2, XMM2, 0x00);
                            e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                        } else {
                            e.MovImm32(RAX, 0x40400000u); // 3.0f
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Shufps(XMM2, XMM2, 0x00);
                            e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                            e.MovImm32(RAX, 0x3F000000u); // 0.5f
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Shufps(XMM3, XMM3, 0x00);
                            e.Mulps(XMM2, XMM3);
                        }
                        e.Movdqa(XMM3, XMM2);
                        e.Subps(XMM3, XMM2);
                        e.Cmpps(XMM3, XMM3, 3); // UNORD (NaN or +/-inf lanes -> 0xFFFFFFFF)
                        e.Movmskps(RAX, XMM3);
                        e.Test(RAX, RAX, false);
                        const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                        if (!is_q) e.MovqXmm(XMM2, XMM2);
                        cx.EmitStoreV128(rd, XMM2);
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_done, e.Size());
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Cu && (!is_u ? !sz_hi : true)) { // FCMEQ / FCMGE / FCMGT 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (!is_u) { e.Cmpps(XMM0, XMM1, 0); cx.EmitStoreV128(rd, XMM0); }
                        else if (!sz_hi) { e.Cmpps(XMM1, XMM0, 2); cx.EmitStoreV128(rd, XMM1); }
                        else { e.Cmpps(XMM1, XMM0, 1); cx.EmitStoreV128(rd, XMM1); }
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                }
                if (!exact_fp && is_scalar && !is_d &&
                    ((opc == 0x1Fu && !is_u) || (opc == 0x1Au && is_u && sz_hi) ||
                     (opc == 0x1Cu && (!is_u ? !sz_hi : true)))) {
                    cx.EmitLoadVs(XMM0, rn);
                    cx.EmitLoadVs(XMM1, rm);
                    if (opc == 0x1Fu) { // scalar FRECPS (!sz_hi) / FRSQRTS (sz_hi)
                        if (!sz_hi) {
                            e.MovImm32(RAX, 0x40000000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Vfnmadd231ss(XMM2, XMM0, XMM1);
                        } else {
                            e.MovImm32(RAX, 0x40400000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Vfnmadd231ss(XMM2, XMM0, XMM1);
                            e.MovImm32(RAX, 0x3F000000u);
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Mulss(XMM2, XMM3);
                        }
                        e.Movdqa(XMM3, XMM2);
                        e.Subss(XMM3, XMM2);
                        e.Ucomiss(XMM3, XMM3); // PF=1 for both NaN and +/-inf
                        const size_t j_slow = e.JccRel32Placeholder(CC_P);
                        cx.EmitStoreV128(rd, XMM2);
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_done, e.Size());
                    } else if (opc == 0x1Au) { // scalar FABD
                        e.Subss(XMM0, XMM1);
                        e.MovImm32(RAX, 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Andps(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                    } else { // scalar FCMEQ / FCMGE / FCMGT
                        if (!is_u) { e.Cmpps(XMM0, XMM1, 0); e.MovXmmToGpr(RAX, XMM0, false); }
                        else if (!sz_hi) { e.Cmpps(XMM1, XMM0, 2); e.MovXmmToGpr(RAX, XMM1, false); }
                        else { e.Cmpps(XMM1, XMM0, 1); e.MovXmmToGpr(RAX, XMM1, false); }
                        cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                    }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28q. AdvSIMD 3-Same Integer catch-all (vector + scalar: CMGT/CMHI/CMGE/CMHS/CMEQ/CMTST/SMAX/UMAX/SMIN/UMIN/MUL/MLA/MLS/SSHL/USHL/SQSHL/UQSHL/SRSHL/URSHL/SQRSHL/UQRSHL/SQDMULH/SQRDMULH/ADD/SUB/ADDP/SMAXP/UMAXP/SMINP/UMINP)
        if ((insn & 0x9F200400u) == 0x0E200400u || (insn & 0xDF200400u) == 0x5E200400u) {
            const bool is_scalar = ((insn >> 28) & 1u) != 0;
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            const bool is_u_3s = ((insn >> 29) & 1u) != 0;
            const uint32_t sz_3s = (insn >> 22) & 3u;
            const bool is_pairwise = !is_scalar &&
                (((opc == 0x14u || opc == 0x15u) && sz_3s <= 2u) || (opc == 0x17u && !is_u_3s));
            const bool is_qdmulh = (opc == 0x16u && (sz_3s == 1u || sz_3s == 2u));
            if (opc == 0x00u || opc == 0x01u || opc == 0x02u || opc == 0x04u || opc == 0x05u ||
                opc == 0x06u || opc == 0x07u || opc == 0x08u || opc == 0x09u || opc == 0x0Au ||
                opc == 0x0Bu || opc == 0x0Cu || opc == 0x0Du || opc == 0x0Eu || opc == 0x0Fu ||
                opc == 0x10u || opc == 0x11u || opc == 0x12u || opc == 0x13u ||
                is_pairwise || is_qdmulh) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t sz = (insn >> 22) & 3u;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                bool handled = false;
                if (is_scalar) {
                    // Fall through directly to MariachiiSimd3SameInt (exact scalar lane + upper-bit zeroing)
                } else if (opc == 0x11u && is_u && (sz <= 2u || is_q)) { // CMEQ
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                    else if (sz == 2) e.Pcmpeqd(XMM0, XMM1);
                    else e.Pcmpeqq(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x11u && !is_u && (sz <= 2u || is_q)) { // CMTST ((a & b) != 0)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Pand(XMM0, XMM1);
                    e.Pxor(XMM1, XMM1);
                    if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                    else if (sz == 2) e.Pcmpeqd(XMM0, XMM1);
                    else e.Pcmpeqq(XMM0, XMM1);
                    e.Pcmpeqd(XMM2, XMM2);
                    e.Pxor(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x06u && !is_u && sz <= 2u) { // CMGT signed
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                    else e.Pcmpgtd(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x06u && is_u && sz <= 2u) { // CMHI unsigned (a > b == max_u(a,b) != b)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0) { e.Pmaxub(XMM0, XMM1); e.Pcmpeqb(XMM0, XMM1); }
                    else if (sz == 1) { e.Pmaxuw(XMM0, XMM1); e.Pcmpeqw(XMM0, XMM1); }
                    else { e.Pmaxud(XMM0, XMM1); e.Pcmpeqd(XMM0, XMM1); }
                    e.Pcmpeqd(XMM2, XMM2);
                    e.Pxor(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x07u && !is_u && sz <= 2u) { // CMGE signed
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    cx.EmitLoadV128(XMM2, rn);
                    if (sz == 0) { e.Pcmpgtb(XMM0, XMM1); e.Pcmpeqb(XMM2, XMM1); }
                    else if (sz == 1) { e.Pcmpgtw(XMM0, XMM1); e.Pcmpeqw(XMM2, XMM1); }
                    else { e.Pcmpgtd(XMM0, XMM1); e.Pcmpeqd(XMM2, XMM1); }
                    e.Por(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x07u && is_u && sz <= 2u) { // CMHS unsigned (a >= b == max_u(a,b) == a)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    cx.EmitLoadV128(XMM2, rn);
                    if (sz == 0) { e.Pmaxub(XMM0, XMM1); e.Pcmpeqb(XMM0, XMM2); }
                    else if (sz == 1) { e.Pmaxuw(XMM0, XMM1); e.Pcmpeqw(XMM0, XMM2); }
                    else { e.Pmaxud(XMM0, XMM1); e.Pcmpeqd(XMM0, XMM2); }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x13u && !is_u && (sz == 1u || sz == 2u)) { // MUL H/S
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 1u) e.Pmullw(XMM0, XMM1); else e.Pmulld(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x12u && (sz == 1u || sz == 2u)) { // MLA/MLS H/S
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    cx.EmitLoadV128(XMM2, rd);
                    if (sz == 1u) {
                        e.Pmullw(XMM0, XMM1);
                        if (is_u) e.Psubw(XMM2, XMM0); else e.Paddw(XMM2, XMM0);
                    } else {
                        e.Pmulld(XMM0, XMM1);
                        if (is_u) e.Psubd(XMM2, XMM0); else e.Paddd(XMM2, XMM0);
                    }
                    cx.EmitStoreV128(rd, XMM2);
                    handled = true;
                } else if (opc == 0x08u && sz == 2u) { // USHL / SSHL 4S / 2S via AVX2 variable shifts
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Pslld(XMM1, 24);
                    e.Psrad(XMM1, 24); // sign-extend low byte of each 32-bit lane -> [-128, 127]
                    e.Vpsllvd(XMM2, XMM0, XMM1); // valid for s >= 0; auto-zero for s < 0 (uint32(s) >= 32)
                    e.Pxor(XMM3, XMM3);
                    e.Psubd(XMM3, XMM1); // -s
                    if (is_u) {
                        e.Vpsrlvd(XMM4, XMM0, XMM3); // valid for s <= 0; auto-zero for s > 0
                        e.Por(XMM2, XMM4);
                    } else {
                        e.Vpsravd(XMM4, XMM0, XMM3); // arithmetic right shift for s < 0
                        e.Psrad(XMM1, 31);           // mask = 0xFFFFFFFF where s < 0, else 0
                        e.Pxor(XMM4, XMM2);
                        e.Pand(XMM4, XMM1);
                        e.Pxor(XMM2, XMM4);
                    }
                    cx.EmitStoreV128(rd, XMM2);
                    handled = true;
                } else if ((opc == 0x00u || opc == 0x02u || opc == 0x04u) && sz <= 2u) {
                    // SHADD/UHADD (0x00), SRHADD/URHADD (0x02), SHSUB/UHSUB (0x04) for B/H/S.
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    auto splat32 = [&](Xmm dst, uint32_t v) {
                        e.MovImm32(RAX, v);
                        e.MovGprToXmm(dst, RAX, false);
                        e.Pshufd(dst, dst, 0);
                    };
                    if (sz <= 1u) {
                        if (opc == 0x02u && is_u) { // URHADD
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                        } else if (opc == 0x00u && is_u) { // UHADD: ~PAVG(~a, ~b)
                            e.Pcmpeqd(XMM2, XMM2);
                            e.Pxor(XMM0, XMM2);
                            e.Pxor(XMM1, XMM2);
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                            e.Pxor(XMM0, XMM2);
                        } else if (opc == 0x00u && !is_u) { // SHADD
                            if (sz == 1u) { // (a & b) + ((a ^ b) >>_s 1)
                                e.Movdqa(XMM2, XMM0);
                                e.Pand(XMM0, XMM1);
                                e.Pxor(XMM2, XMM1);
                                e.Psraw(XMM2, 1);
                                e.Paddw(XMM0, XMM2);
                            } else { // PAVGB(a ^ 0x7F, b ^ 0x7F) ^ 0x7F
                                splat32(XMM2, 0x7F7F7F7Fu);
                                e.Pxor(XMM0, XMM2);
                                e.Pxor(XMM1, XMM2);
                                e.Pavgb(XMM0, XMM1);
                                e.Pxor(XMM0, XMM2);
                            }
                        } else if (opc == 0x02u && !is_u) { // SRHADD: PAVG(a ^ SIGN, b ^ SIGN) ^ SIGN
                            if (sz == 0u) splat32(XMM2, 0x80808080u);
                            else { e.Pcmpeqd(XMM2, XMM2); e.Psllw(XMM2, 15); }
                            e.Pxor(XMM0, XMM2);
                            e.Pxor(XMM1, XMM2);
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                            e.Pxor(XMM0, XMM2);
                        } else if (opc == 0x04u && is_u) { // UHSUB: PAVG(a, ~b) ^ SIGN
                            e.Pcmpeqd(XMM2, XMM2);
                            e.Pxor(XMM1, XMM2);
                            if (sz == 0u) {
                                e.Pavgb(XMM0, XMM1);
                                splat32(XMM2, 0x80808080u);
                            } else {
                                e.Pavgw(XMM0, XMM1);
                                e.Psllw(XMM2, 15);
                            }
                            e.Pxor(XMM0, XMM2);
                        } else { // SHSUB: PAVG(a ^ SIGN, b ^ (SIGN-1)) ^ SIGN
                            if (sz == 0u) {
                                splat32(XMM2, 0x80808080u);
                                splat32(XMM3, 0x7F7F7F7Fu);
                            } else {
                                e.Pcmpeqd(XMM2, XMM2); e.Psllw(XMM2, 15);
                                e.Pcmpeqd(XMM3, XMM3); e.Psrlw(XMM3, 1);
                            }
                            e.Pxor(XMM0, XMM2);
                            e.Pxor(XMM1, XMM3);
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                            e.Pxor(XMM0, XMM2);
                        }
                    } else { // sz == 2 (2S/4S)
                        if (opc == 0x04u) {
                            e.Pcmpeqd(XMM3, XMM3);
                            e.Pxor(XMM1, XMM3);
                        }
                        e.Movdqa(XMM2, XMM0);
                        if (opc == 0x00u) e.Pand(XMM0, XMM1);
                        else e.Por(XMM0, XMM1);
                        e.Pxor(XMM2, XMM1);
                        if (is_u) e.Psrld(XMM2, 1);
                        else e.Psrad(XMM2, 1);
                        if (opc == 0x00u) e.Paddd(XMM0, XMM2);
                        else e.Psubd(XMM0, XMM2);
                        if (opc == 0x04u && is_u) {
                            e.Pcmpeqd(XMM3, XMM3);
                            e.Pslld(XMM3, 31);
                            e.Pxor(XMM0, XMM3);
                        }
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x01u || opc == 0x05u) && (sz == 0u || sz == 1u)) { // UQADD/SQADD/UQSUB/SQSUB B/H (+ exact FPSR.QC)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Movdqa(XMM2, XMM0);
                    if (opc == 0x01u) {
                        if (sz == 0u) {
                            if (is_u) e.Paddusb(XMM0, XMM1); else e.Paddsb(XMM0, XMM1);
                            e.Paddb(XMM2, XMM1);
                            e.Pcmpeqb(XMM2, XMM0);
                        } else {
                            if (is_u) e.Paddusw(XMM0, XMM1); else e.Paddsw(XMM0, XMM1);
                            e.Paddw(XMM2, XMM1);
                            e.Pcmpeqw(XMM2, XMM0);
                        }
                    } else {
                        if (sz == 0u) {
                            if (is_u) e.Psubusb(XMM0, XMM1); else e.Psubsb(XMM0, XMM1);
                            e.Psubb(XMM2, XMM1);
                            e.Pcmpeqb(XMM2, XMM0);
                        } else {
                            if (is_u) e.Psubusw(XMM0, XMM1); else e.Psubsw(XMM0, XMM1);
                            e.Psubw(XMM2, XMM1);
                            e.Pcmpeqw(XMM2, XMM0);
                        }
                    }
                    e.Pmovmskb(RAX, XMM2);
                    if (!is_q) {
                        e.AndImm32(RAX, 0xFF, false);
                        e.CmpImm32(RAX, 0xFF, false);
                    } else {
                        e.CmpImm32(RAX, 0xFFFF, false);
                    }
                    const size_t j_nosat = e.JccRel8Placeholder(CC_E);
                    e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
                    e.PatchRel8(j_nosat, e.Size());
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x0Eu || opc == 0x0Fu) && sz <= 2u) { // UABD/SABD/UABA/SABA B/H/S: max - min avoids signed overflow
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Movdqa(XMM2, XMM0);
                    if (sz == 0u) {
                        if (is_u) { e.Pmaxub(XMM0, XMM1); e.Pminub(XMM2, XMM1); }
                        else { e.Pmaxsb(XMM0, XMM1); e.Pminsb(XMM2, XMM1); }
                        e.Psubb(XMM0, XMM2);
                    } else if (sz == 1u) {
                        if (is_u) { e.Pmaxuw(XMM0, XMM1); e.Pminuw(XMM2, XMM1); }
                        else { e.Pmaxsw(XMM0, XMM1); e.Pminsw(XMM2, XMM1); }
                        e.Psubw(XMM0, XMM2);
                    } else {
                        if (is_u) { e.Pmaxud(XMM0, XMM1); e.Pminud(XMM2, XMM1); }
                        else { e.Pmaxsd(XMM0, XMM1); e.Pminsd(XMM2, XMM1); }
                        e.Psubd(XMM0, XMM2);
                    }
                    if (opc == 0x0Fu) {
                        cx.EmitLoadV128(XMM3, rd);
                        if (sz == 0u) e.Paddb(XMM0, XMM3);
                        else if (sz == 1u) e.Paddw(XMM0, XMM3);
                        else e.Paddd(XMM0, XMM3);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x0Cu || opc == 0x0Du) && sz <= 2u) { // SMAX/UMAX/SMIN/UMIN
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (opc == 0x0Cu) {
                        if (sz == 0) { if (is_u) e.Pmaxub(XMM0, XMM1); else e.Pmaxsb(XMM0, XMM1); }
                        else if (sz == 1) { if (is_u) e.Pmaxuw(XMM0, XMM1); else e.Pmaxsw(XMM0, XMM1); }
                        else { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                    } else {
                        if (sz == 0) { if (is_u) e.Pminub(XMM0, XMM1); else e.Pminsb(XMM0, XMM1); }
                        else if (sz == 1) { if (is_u) e.Pminuw(XMM0, XMM1); else e.Pminsw(XMM0, XMM1); }
                        else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x16u && sz == 1u) { // SQDMULH / SQRDMULH 4H/8H
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    EmitQdMulH16(cx, is_u, is_q, rd);
                    return InsnEmitStatus::Continue;
                } else if (opc == 0x17u && !is_u && (sz <= 2u || is_q)) { // ADDP B/H/S/D
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0u) {
                        if (is_q) {
                            EmitLoadConst128(e, XMM4, XMM5, 0x0E0C0A0806040200ull, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, 0x0F0D0B0907050301ull, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Movdqa(XMM3, XMM1); e.Pshufb(XMM3, XMM4);
                            e.Punpcklqdq(XMM2, XMM3);
                            e.Pshufb(XMM0, XMM5);
                            e.Pshufb(XMM1, XMM5);
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Paddb(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            EmitLoadConst128(e, XMM4, XMM5, 0x0E0C0A0806040200ull, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, 0x0F0D0B0907050301ull, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Pshufb(XMM0, XMM5);
                            e.Paddb(XMM0, XMM2);
                        }
                    } else if (sz == 1u) {
                        if (is_q) e.Phaddw(XMM0, XMM1);
                        else { e.Punpcklqdq(XMM0, XMM1); e.Phaddw(XMM0, XMM0); }
                    } else if (sz == 2u) {
                        if (is_q) e.Phaddd(XMM0, XMM1);
                        else { e.Punpcklqdq(XMM0, XMM1); e.Phaddd(XMM0, XMM0); }
                    } else {
                        e.Movdqa(XMM2, XMM0);
                        e.Punpcklqdq(XMM0, XMM1);
                        e.Punpckhqdq(XMM2, XMM1);
                        e.Paddq(XMM0, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x14u || opc == 0x15u) && sz <= 2u) { // SMAXP/UMAXP/SMINP/UMINP B/H/S
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz <= 1u) {
                        const uint64_t ev = (sz == 0u) ? 0x0E0C0A0806040200ull : 0x0D0C090805040100ull;
                        const uint64_t od = (sz == 0u) ? 0x0F0D0B0907050301ull : 0x0F0E0B0A07060302ull;
                        if (is_q) {
                            EmitLoadConst128(e, XMM4, XMM5, ev, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, od, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Movdqa(XMM3, XMM1); e.Pshufb(XMM3, XMM4);
                            e.Punpcklqdq(XMM2, XMM3);
                            e.Pshufb(XMM0, XMM5);
                            e.Pshufb(XMM1, XMM5);
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            EmitLoadConst128(e, XMM4, XMM5, ev, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, od, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Pshufb(XMM0, XMM5);
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        }
                    } else {
                        if (is_q) {
                            e.Movdqa(XMM2, XMM0); e.Shufps(XMM2, XMM1, 0x88);
                            e.Shufps(XMM0, XMM1, 0xDD);
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Pshufd(XMM1, XMM0, 0x0D);
                            e.Pshufd(XMM0, XMM0, 0x08);
                        }
                    }
                    if (opc == 0x14u) {
                        if (sz == 0u) { if (is_u) e.Pmaxub(XMM0, XMM1); else e.Pmaxsb(XMM0, XMM1); }
                        else if (sz == 1u) { if (is_u) e.Pmaxuw(XMM0, XMM1); else e.Pmaxsw(XMM0, XMM1); }
                        else { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                    } else {
                        if (sz == 0u) { if (is_u) e.Pminub(XMM0, XMM1); else e.Pminsb(XMM0, XMM1); }
                        else if (sz == 1u) { if (is_u) e.Pminuw(XMM0, XMM1); else e.Pminsw(XMM0, XMM1); }
                        else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                }
                if (handled) {
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameInt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28q2. AdvSIMD Dot Product: SDOT / UDOT (vector 0x0E809400 and by-element 0x0F80E000)
        if ((insn & 0x9FE0FC00u) == 0x0E809400u || (insn & 0x9FC0F400u) == 0x0F80E000u) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdDotProd), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28q3. AdvSIMD 3-Same FP16 (4H/8H vector + H scalar, FEAT_FP16)
        if (((insn & 0x9F600400u) == 0x0E400400u || (insn & 0xDF600400u) == 0x5E400400u) &&
            (((insn >> 11) & 0x1Fu) <= 0x07u)) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp16), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28q4. AdvSIMD 2-Reg Misc FP16 (4H/8H vector + H scalar, FEAT_FP16 including FRECPX H)
        if ((insn & 0x9F7E0C00u) == 0x0E780800u || (insn & 0xDF7E0C00u) == 0x5E780800u) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp16), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28q5. AdvSIMD 3-Same FEAT_RDM: SQRDMLAH / SQRDMLSH (4H/8H/2S/4S vector + H/S scalar)
        if (((insn & 0xBF20F400u) == 0x2E008400u || (insn & 0xFF20F400u) == 0x7E008400u) &&
            ((((insn >> 22) & 3u) == 1u) || (((insn >> 22) & 3u) == 2u))) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameRdm), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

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
