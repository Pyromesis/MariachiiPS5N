// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// Synthetic unit test verifying Oberon 10C float operand modifier lowering:
// - Fragment stage emits OpFNegate / GLSL.std.450 FAbs (free RDNA modifiers).
// - Vertex stage preserves bit-exact bitwise AND/XOR sign manipulation.

#include "shader/native/maxwell.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kOpExtInst = 12u;
constexpr uint32_t kOpFNegate = 127u;
constexpr uint32_t kOpBitwiseXor = 198u;
constexpr uint32_t kOpBitwiseAnd = 199u;
constexpr uint32_t kGlslFAbs = 4u;

struct SpvScan {
    uint32_t fneg = 0;
    uint32_t fabs = 0;
    uint32_t bit_and_sign = 0;
    uint32_t bit_xor_sign = 0;
};

SpvScan ScanSpirv(const std::vector<uint32_t>& words) {
    SpvScan out{};
    if (words.size() < 5 || words[0] != 0x07230203u) return out;
    uint32_t u32_ty = 0;
    uint32_t c_abs_mask = 0;
    uint32_t c_neg_mask = 0;
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size()) break;
        const uint32_t* w = &words[i];
        if (op == 21u && wc >= 4 && w[2] == 32u && w[3] == 0u) {
            u32_ty = w[1];
        } else if (op == 43u && wc == 4 && w[1] == u32_ty) {
            if (w[3] == 0x7fffffffu) c_abs_mask = w[2];
            if (w[3] == 0x80000000u) c_neg_mask = w[2];
        } else if (op == kOpFNegate) {
            ++out.fneg;
        } else if (op == kOpExtInst && wc >= 6 && w[4] == kGlslFAbs) {
            ++out.fabs;
        } else if (op == kOpBitwiseAnd && wc == 5) {
            if (c_abs_mask && (w[3] == c_abs_mask || w[4] == c_abs_mask)) ++out.bit_and_sign;
        } else if (op == kOpBitwiseXor && wc == 5) {
            if (c_neg_mask && (w[3] == c_neg_mask || w[4] == c_neg_mask)) ++out.bit_xor_sign;
        }
        i += wc;
    }
    return out;
}

std::vector<uint8_t> BuildMaxwellTestProgram(bool is_fragment) {
    // 80-byte minimal Maxwell SPH + two 32-byte control/instruction packets (8 x uint64).
    std::vector<uint8_t> bytes(80 + 64, 0);
    auto* sph = reinterpret_cast<uint32_t*>(bytes.data());
    // Shader type: 1 = Vertex, 5 = Fragment in SPH word 0 bits [13:10].
    sph[0] = ((is_fragment ? 5u : 1u) << 10) | 0x00000021u;
    if (is_fragment) {
        // Mark omap target 0 RGBA channels enabled (word 18 bits [3:0] = 0xf).
        sph[18] = 0x0000000fu;
    } else {
        // Mark position output X/Y/Z/W enabled (word 12 bits [15:12] = 0xf).
        sph[12] = 0x0000f000u;
    }
    auto* q = reinterpret_cast<uint64_t*>(bytes.data() + 80);
    q[0] = 0x001f8000fc0007e0ull; // scheduling word
    // LDC R0, c[0x0][0x0] (pred PT = 7 in [19:16], rd = 0 in [7:0], ra = RZ=255 in [15:8])
    q[1] = 0xef9000000007ff00ull;
    // FADD R0, -|R0|, -|c[0x0][0x4]| (abs_a=bit46, neg_a=bit48, abs_b=bit49, neg_b=bit45, offset=1 -> 4B)
    q[2] = 0x4c58000000170000ull | (1ull << 46) | (1ull << 48) | (1ull << 49) | (1ull << 45);
    // For VS, store R0 to attribute 0x70 (gl_Position.x) via AST so R0 is live.
    q[3] = is_fragment ? 0xe30000000007000full
                       : (0xeff000000007ff00ull | (0x70ull << 20) | (255ull << 39));
    q[4] = 0x001f8000fc0007e0ull; // scheduling word
    q[5] = 0xe30000000007000full; // EXIT (always, PT=7, cc=0xf)
    q[6] = 0x50b0000000070f00ull; // NOP
    q[7] = 0x50b0000000070f00ull; // NOP
    return bytes;
}

bool CompileAndScan(mariachii::shader::ProgramStage stage, SpvScan* out_scan) {
    const bool is_fs = (stage == mariachii::shader::ProgramStage::Fragment);
    const std::vector<uint8_t> code = BuildMaxwellTestProgram(is_fs);
    mariachii::shader::CompileInput in{};
    in.program.bytes = code.data();
    in.program.size = code.size();
    in.program.isa = mariachii::shader::ProgramIsa::Maxwell;
    in.program.stage = stage;
    const auto res = mariachii::shader::native::CompileMaxwellStage(in);
    if (!res.ok || res.spirv.empty()) {
        std::fprintf(stderr, "shader_sign_mod_test: compile failed (stage=%d): %s\n",
                     static_cast<int>(stage), res.error);
        return false;
    }
    *out_scan = ScanSpirv(res.spirv);
    std::printf("shader_sign_mod_test: stage=%s words=%zu fneg=%u fabs=%u bit_and_sign=%u bit_xor_sign=%u\n",
                is_fs ? "FS" : "VS", res.spirv.size(),
                out_scan->fneg, out_scan->fabs, out_scan->bit_and_sign, out_scan->bit_xor_sign);
    return true;
}

} // namespace

int main() {
    SpvScan fs{}, vs{};
    if (!CompileAndScan(mariachii::shader::ProgramStage::Fragment, &fs)) return 1;
    if (!CompileAndScan(mariachii::shader::ProgramStage::Vertex, &vs)) return 1;
    if (fs.fneg < 2 || fs.fabs < 2 || fs.bit_and_sign != 0 || fs.bit_xor_sign != 0) {
        std::fprintf(stderr, "shader_sign_mod_test: FAIL FS expected fneg>=2 fabs>=2 bit_and=0 bit_xor=0\n");
        return 1;
    }
    if (vs.bit_and_sign < 2 || vs.bit_xor_sign < 2 || vs.fneg != 0 || vs.fabs != 0) {
        std::fprintf(stderr, "shader_sign_mod_test: FAIL VS expected bit-exact AND/XOR lowering\n");
        return 1;
    }
    std::printf("shader_sign_mod_test: PASS\n");
    return 0;
}
