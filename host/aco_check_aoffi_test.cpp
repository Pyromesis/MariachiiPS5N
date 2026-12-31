// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Layer 6C self-test covering runtime dynamic AOFFI texture offsets on both
// Maxwell SM53 and Ampere SM86 shaders.

#include "shader/compiler_interface.h"
#include "shader/native/graphics.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace mariachii;

using VerifyFsSpirvFn = bool (*)(const char* label, const std::vector<uint32_t>& spirv, void* user);

bool RunDynamicAoffiAcoSelfTest(VerifyFsSpirvFn verify_fs, void* user) {
    auto check_fs = [&](const char* label, const std::vector<uint8_t>& blob,
                        shader::ProgramIsa isa) -> bool {
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = (isa == shader::ProgramIsa::Maxwell);
        env.tex_cb_slot = 0u;
        env.has_tex_cb_slot = true;
        shader::CompileInput ci{};
        ci.program = {blob.data(), blob.size(), 0x400000ull, isa, shader::ProgramStage::Fragment};
        ci.abi = env.abi;
        ci.env = &env;
        const auto out = shader::native::CompileStage(ci);
        if (!out.ok || out.spirv.size() < 5u) {
            std::fprintf(stderr, "FAIL %s: compile failed: %s\n", label, out.error);
            return false;
        }
        return verify_fs(label, out.spirv, user);
    };

    auto pack_mx_fs = [](const std::vector<uint64_t>& insns) {
        std::vector<uint8_t> blob(80u, 0u);
        const uint32_t rt0_mask = 0xFu;
        std::memcpy(blob.data() + 18u * 4u, &rt0_mask, 4u);
        const uint64_t exit_op = (0xE300ull << 48) | (7ull << 16) | 15ull;
        std::vector<uint64_t> all = insns;
        all.push_back(exit_op);
        for (size_t i = 0; i < all.size(); i += 3u) {
            uint64_t bundle[4]{0ull, exit_op, exit_op, exit_op};
            for (size_t j = 0; j < 3u && i + j < all.size(); ++j) bundle[1u + j] = all[i + j];
            const size_t off = blob.size();
            blob.resize(off + sizeof(bundle));
            std::memcpy(blob.data() + off, bundle, sizeof(bundle));
        }
        return blob;
    };

    // LDC.U32 R4, c[0x0][0x0] (dynamic runtime offset); LDC.U32 R5, c[0x0][0x4]
    const uint64_t mx_ldc_r4 = (0xEF94ull << 48) | (7ull << 16) | (255ull << 8) | 4ull;
    const uint64_t mx_ldc_r5 = (0xEF94ull << 48) | (4ull << 20) | (7ull << 16) | (255ull << 8) | 5ull;
    const uint64_t mx_tex_imp = (0xC000ull << 48) | (1ull << 54) | (7ull << 51) |
                                (0xFull << 31) | (2ull << 28) | (4ull << 20) | (7ull << 16);
    const uint64_t mx_tex_dc  = mx_tex_imp | (1ull << 50);
    const uint64_t mx_tex_ll  = (0xC000ull << 48) | (3ull << 55) | (1ull << 54) | (7ull << 51) |
                                (0xFull << 31) | (2ull << 28) | (4ull << 20) | (7ull << 16);
    const uint64_t mx_tld     = (0xDC00ull << 48) | (7ull << 51) | (1ull << 35) |
                                (0xFull << 31) | (2ull << 28) | (4ull << 20) | (7ull << 16);
    const uint64_t mx_tlds    = (0xDA00ull << 48) | (4ull << 53) | (4ull << 50) |
                                (2ull << 28) | (4ull << 20) | (7ull << 16);
    const uint64_t mx_tld4    = (0xC800ull << 48) | (1ull << 54) | (7ull << 51) |
                                (0xFull << 31) | (2ull << 28) | (4ull << 20) | (7ull << 16);
    const uint64_t mx_tld4s   = (0xDF00ull << 48) | (1ull << 51) |
                                (2ull << 28) | (4ull << 20) | (7ull << 16);
    const uint64_t mx_txd     = (0xDE00ull << 48) | (7ull << 51) | (1ull << 35) |
                                (0xFull << 31) | (2ull << 28) | (0ull << 20) | (7ull << 16) | (2ull << 8);
    if (!check_fs("Maxwell TEX implicit AOFFI", pack_mx_fs({mx_ldc_r4, mx_tex_imp}), shader::ProgramIsa::Maxwell)) return false;
    if (!check_fs("Maxwell TEX.DC AOFFI",       pack_mx_fs({mx_ldc_r4, mx_ldc_r5, mx_tex_dc}), shader::ProgramIsa::Maxwell)) return false;
    if (!check_fs("Maxwell TEX.LL AOFFI",       pack_mx_fs({mx_ldc_r4, mx_ldc_r5, mx_tex_ll}), shader::ProgramIsa::Maxwell)) return false;
    if (!check_fs("Maxwell TLD AOFFI",          pack_mx_fs({mx_ldc_r4, mx_tld}), shader::ProgramIsa::Maxwell)) return false;
    if (!check_fs("Maxwell TLDS AOFFI",         pack_mx_fs({mx_ldc_r4, mx_tlds}), shader::ProgramIsa::Maxwell)) return false;
    if (!check_fs("Maxwell TLD4 AOFFI",         pack_mx_fs({mx_ldc_r4, mx_tld4}), shader::ProgramIsa::Maxwell)) return false;
    if (!check_fs("Maxwell TLD4S AOFFI",        pack_mx_fs({mx_ldc_r4, mx_tld4s}), shader::ProgramIsa::Maxwell)) return false;
    if (!check_fs("Maxwell TXD AOFFI",          pack_mx_fs({mx_ldc_r4, mx_txd}), shader::ProgramIsa::Maxwell)) return false;

    auto pack_sm86_fs = [](const std::vector<std::array<uint64_t, 2>>& insns) {
        std::vector<uint8_t> blob(128u, 0u);
        const uint32_t rt0_mask = 0xFu;
        std::memcpy(blob.data() + 18u * 4u, &rt0_mask, 4u);
        const std::array<uint64_t, 2> exit_op{0x94Dull | (7ull << 12), 7ull << 23};
        auto append = [&](const std::array<uint64_t, 2>& w) {
            const size_t off = blob.size();
            blob.resize(off + 16u);
            std::memcpy(blob.data() + off, w.data(), 16u);
        };
        for (const auto& w : insns) append(w);
        append(exit_op);
        return blob;
    };
    const std::array<uint64_t, 2> sm86_ldc_r4{
        0xB82ull | (7ull << 12) | (4ull << 16) | (255ull << 24),
        (4ull << 9)
    };
    const std::array<uint64_t, 2> sm86_ldc_r5{
        0xB82ull | (7ull << 12) | (5ull << 16) | (255ull << 24) | (4ull << 38),
        (4ull << 9)
    };
    // Form 5 (0xB60 TEX, 0xB63 TLD4, 0xB6C TXD): shape=1(2D) at bit 61, mask=0xF at bit 72,
    // aoffi=1 at bit 76, sparse=7 at bit 81.
    const std::array<uint64_t, 2> sm86_tex{
        0xB60ull | (7ull << 12) | (0ull << 16) | (0ull << 24) | (4ull << 32) | (1ull << 61),
        2ull | (0xFull << 8) | (1ull << 12) | (7ull << 17)
    };
    const std::array<uint64_t, 2> sm86_tex_dc{
        sm86_tex[0], sm86_tex[1] | (1ull << 14)
    };
    const std::array<uint64_t, 2> sm86_tld4{
        0xB63ull | (7ull << 12) | (0ull << 16) | (0ull << 24) | (4ull << 32) | (1ull << 61),
        2ull | (0xFull << 8) | (1ull << 12) | (7ull << 17)
    };
    const std::array<uint64_t, 2> sm86_txd{
        0xB6Cull | (7ull << 12) | (0ull << 16) | (2ull << 24) | (0ull << 32) | (1ull << 61),
        2ull | (0xFull << 8) | (1ull << 12) | (7ull << 17)
    };
    if (!check_fs("SM86 TEX implicit AOFFI", pack_sm86_fs({sm86_ldc_r4, sm86_tex}), shader::ProgramIsa::Sm86)) return false;
    if (!check_fs("SM86 TEX.DC AOFFI",       pack_sm86_fs({sm86_ldc_r4, sm86_ldc_r5, sm86_tex_dc}), shader::ProgramIsa::Sm86)) return false;
    if (!check_fs("SM86 TLD4 AOFFI",         pack_sm86_fs({sm86_ldc_r4, sm86_tld4}), shader::ProgramIsa::Sm86)) return false;
    if (!check_fs("SM86 TXD AOFFI",          pack_sm86_fs({sm86_ldc_r4, sm86_txd}), shader::ProgramIsa::Sm86)) return false;
    return true;
}
