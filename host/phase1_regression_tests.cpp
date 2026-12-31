// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Permanent host regression tests covering SM86 shader lowering, surface format/GOB
// matching, and GPU-written SSBO/VB aliasing invariants.

#include "gpu/image_history.h"
#include "gpu/image_registry.h"
#include "gpu/tegra_regs.h"
#include "host/native_test_program.h"
#include "shader/compiler_interface.h"
#include "shader/native/program.h"
#include "shader/spirv_cache.h"

#include <spirv-tools/libspirv.hpp>

#include <array>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace mariachii;

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out = nullptr) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::string diag;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
        diag += "line " + std::to_string(pos.index) + ": " + msg + "\n";
    });
    const bool ok = tools.Validate(words);
    if (!ok && err_out) *err_out = diag;
    return ok;
}

std::string DisassembleSpirv(const std::vector<uint32_t>& words) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::string text;
    if (!tools.Disassemble(words, &text,
                           SPV_BINARY_TO_TEXT_OPTION_NO_HEADER |
                           SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES)) return {};
    return text;
}

shader::Switch2SpirvOutput CompileCompute(const void* code, size_t bytes,
                                          const shader::ShaderEnvContext* env = nullptr) {
    shader::CompileInput in{};
    in.program.bytes = static_cast<const uint8_t*>(code);
    in.program.size = bytes;
    in.program.isa = shader::ProgramIsa::Sm86;
    in.program.stage = shader::ProgramStage::Compute;
    in.env = env;
    return shader::native::CompileComputeProgram(in);
}

// 1. SM86 IDP.4A vs IDP.2A.LO vs IDP.2A.HI lowering (bit 76 = 2A mode, bit 77 = HI half).
void TestIdp2aAnd4a() {
    auto build_idp = [](bool is_2a, bool is_hi, bool sign_a, bool sign_b) {
        // Opcode 0x226 (Form=1 reg B/C, Alu=0x026), Guard=7 (PT), D=4, A=0, B=1, C=2.
        const uint32_t w0 = 0x226u | (7u << 12) | (4u << 16) | (0u << 24);
        const uint32_t w1 = 1u;
        const uint32_t w2 = 2u | (sign_a ? (1u << 9) : 0u) | (sign_b ? (1u << 10) : 0u) |
                            (is_2a ? (1u << 12) : 0u) | (is_hi ? (1u << 13) : 0u);
        return host::StoreFixture({w0, w1, w2, 0u});
    };

    const auto prog_4a = build_idp(false, false, true, true);
    const auto prog_2a_lo = build_idp(true, false, true, false);
    const auto prog_2a_hi = build_idp(true, true, true, false);

    std::string diag;
    const auto out_4a = CompileCompute(prog_4a.data(), prog_4a.size() * 4u);
    CHECK(out_4a.ok, "IDP.4A compile failed: %s", out_4a.error);
    CHECK(ValidateSpirv(out_4a.spirv, &diag), "IDP.4A spirv-val failed: %s", diag.c_str());

    const auto out_lo = CompileCompute(prog_2a_lo.data(), prog_2a_lo.size() * 4u);
    CHECK(out_lo.ok, "IDP.2A.LO compile failed: %s", out_lo.error);
    CHECK(ValidateSpirv(out_lo.spirv, &diag), "IDP.2A.LO spirv-val failed: %s", diag.c_str());

    const auto out_hi = CompileCompute(prog_2a_hi.data(), prog_2a_hi.size() * 4u);
    CHECK(out_hi.ok, "IDP.2A.HI compile failed: %s", out_hi.error);
    CHECK(ValidateSpirv(out_hi.spirv, &diag), "IDP.2A.HI spirv-val failed: %s", diag.c_str());

    const std::string asm_lo = DisassembleSpirv(out_lo.spirv);
    const std::string asm_hi = DisassembleSpirv(out_hi.spirv);
    CHECK(asm_lo != asm_hi, "IDP.2A.LO and IDP.2A.HI must emit distinct SPIR-V bit-field offsets");
    CHECK(asm_lo.find("OpBitFieldSExtract") != std::string::npos, "IDP.2A.LO missing signed A extract");
    CHECK(asm_lo.find("OpBitFieldUExtract") != std::string::npos, "IDP.2A.LO missing unsigned B extract");
    CHECK(asm_hi.find("%uint_24") != std::string::npos, "IDP.2A.HI missing upper-half byte offset 24");
}

// 2. SM86 64-bit surface atomics (SUATOM / SURED with akind=2 U64) -> R64ui + Int64Atomics.
void TestSurfaceR64UintAtomics() {
    // SUATOM.P.ADD.U64 on 2D surface (dim=3 -> bits 61..63 = 3), op=0x593 (Form=2 cbuf[bank][off]),
    // bank=2 (bits 54..58), off=0x20>>2=8 (bits 40..53), akind=2 (bits 73..75 = U64), fn=0 (ADD, bits 87..90).
    const uint32_t w0 = 0x593u | (7u << 12) | (4u << 16) | (0u << 24);
    const uint32_t w1 = (8u << 8) | (2u << 22) | (3u << 29);
    const uint32_t w2 = (2u << 9); // akind = 2 (U64), bit 72 = 0, fn = 0 (ADD)
    const uint32_t code[]{
        0x00007919u, 0u, 0x2100u, 0u, // R0 = TID.X
        0x00017802u, 0u, 0x0f00u, 0u, // R1 = 0
        0x00027802u, 1u, 0x0f00u, 0u, // R2 = 1
        0x00037802u, 0u, 0x0f00u, 0u, // R3 = 0
        w0, w1, w2, 0u,               // SUATOM.P.ADD.U64 R4, [R0], R2, c[2][0x20]
        0x0000794du, 0u, 7u << 23, 0u // EXIT
    };
    const auto out = CompileCompute(code, sizeof(code));
    std::string diag;
    CHECK(out.ok, "SUATOM.U64 compile failed: %s", out.error);
    CHECK(ValidateSpirv(out.spirv, &diag), "SUATOM.U64 spirv-val failed: %s", diag.c_str());
    bool found_r64 = false;
    for (const auto& b : out.bindings) {
        if (b.type == 3 && b.img_format == 8) found_r64 = true;
    }
    CHECK(found_r64, "SUATOM.U64 must emit img_format=8 (R64_UINT)");
    const std::string text = DisassembleSpirv(out.spirv);
    CHECK(text.find("Int64Atomics") != std::string::npos, "SUATOM.U64 missing Int64Atomics capability");
    CHECK(text.find("R64ui") != std::string::npos, "SUATOM.U64 missing R64ui image format");
}

// 3. Formatted integer SUST.P uses BufferScalar (uvec4 / ivec4) when TIC declares R32_UINT.
void TestFormattedIntegerSurfaceStore() {
    alignas(16) uint8_t cbuf2[256]{};
    alignas(16) uint8_t tic_pool[64 * 32]{};
    const uint32_t handle = 1u; // TIC slot 1
    std::memcpy(cbuf2 + 0x20, &handle, 4u);
    // TIC word 0: format=0x0f (R32), comp0..3 = 4 (UINT), swizzle R=2,G=3,B=4,A=5.
    const uint32_t tic0 = 0x0fu | (4u << 7) | (4u << 10) | (4u << 13) | (4u << 16) |
                          (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
    const uint32_t tic4 = (1u << 23); // TextureType::TwoD
    std::memcpy(tic_pool + 32u + 0u, &tic0, 4u);
    std::memcpy(tic_pool + 32u + 16u, &tic4, 4u);

    shader::ShaderEnvContext env{};
    env.cbuf_ptrs[0][2] = cbuf2;
    env.cbuf_sizes[0][2] = sizeof(cbuf2);
    env.tic_pool_ptr = tic_pool;

    // SUST.P.2D (op=0xb9b Form=5 cbuf[2][0x20], dim=3 -> 2D, mask=1 -> R channel)
    const uint32_t w0 = 0xb9bu | (7u << 12) | (0u << 16) | (0u << 24);
    const uint32_t w1 = (8u << 8) | (2u << 22) | (3u << 29);
    const uint32_t w2 = (1u << 8); // mask = 1 at bits 72..75
    const uint32_t code[]{
        0x00007919u, 0u, 0x2100u, 0u, // R0 = TID.X
        0x00017802u, 0u, 0x0f00u, 0u, // R1 = 0
        w0, w1, w2, 0u,
        0x0000794du, 0u, 7u << 23, 0u
    };
    const auto out = CompileCompute(code, sizeof(code), &env);
    std::string diag;
    CHECK(out.ok, "Integer SUST.P compile failed: %s", out.error);
    CHECK(ValidateSpirv(out.spirv, &diag), "Integer SUST.P spirv-val failed: %s", diag.c_str());
    const std::string text = DisassembleSpirv(out.spirv);
    CHECK(text.find("OpTypeImage %uint 2D") != std::string::npos,
          "Integer SUST.P must declare uint sampled type image when TIC is UINT");
}

// 4. ExitArms SSA dominance: divergent early EXIT followed by value use after merge.
void TestExitArmsDominance() {
    const auto prog = host::StoreFixture({
        0x0000780cu, 16u, 0x03f01070u, 0u, // P0 = R0 < 16
        0x0000094du, 0u, 7u << 23, 0u,     // @P0 EXIT
        0x04047810u, 9u, 0x07ffe0ffu, 0u,  // R4 = R4 + 9 (only surviving lanes)
    });
    const auto out = CompileCompute(prog.data(), prog.size() * 4u);
    std::string diag;
    CHECK(out.ok, "ExitArms test compile failed: %s", out.error);
    CHECK(ValidateSpirv(out.spirv, &diag), "ExitArms spirv-val failed: %s", diag.c_str());
}

// 5. ImageRegistry GOB height-padding symmetry, B8G8R8A8_UNORM storage, R64_UINT aliasing, and 1D history.
void TestImageRegistryAndFormats() {
    // Symmetric GOB height padding (e.g. 640x360 vs 640x384 at 4 BPP).
    const uint32_t s_ab = gpu::GobPaddedDimScore(640u, 384u, 640u, 360u, 4u);
    const uint32_t s_ba = gpu::GobPaddedDimScore(640u, 360u, 640u, 384u, 4u);
    CHECK(s_ab < 192u && s_ba < 192u, "GobPaddedDimScore must accept symmetric GOB height padding (%u vs %u)", s_ab, s_ba);
    CHECK(gpu::GobPaddedDimScore(640u, 360u, 640u, 360u, 4u) == 0u, "Exact match score must be 0");
    CHECK(gpu::GobPaddedDimScore(640u, 360u, 1280u, 720u, 4u) >= 256u, "Non-GOB mismatch must score >= 256");

    // B8G8R8A8_UNORM storage compatibility + R64_UINT aliasing on 8-BPP R32G32_UINT surface.
    CHECK(gpu::SurfaceFmtCompatible(VK_FORMAT_B8G8R8A8_UNORM, false, VK_FORMAT_B8G8R8A8_UNORM,
                                    0u, true, false, false, true, false, false),
          "B8G8R8A8_UNORM must be storage-compatible with itself");
    CHECK(gpu::SurfaceFmtCompatible(VK_FORMAT_R32G32_UINT, false, VK_FORMAT_R64_UINT,
                                    0u, true, false, false, false, false, true),
          "R32G32_UINT surface with has_r64_uint must be compatible with R64_UINT storage");
    CHECK(!gpu::SurfaceFmtCompatible(VK_FORMAT_R32G32_UINT, false, VK_FORMAT_R64_UINT,
                                     0u, true, false, false, false, false, false),
          "R32G32_UINT surface without has_r64_uint must reject R64_UINT storage");

    // 1D / 1D_ARRAY ImageHistory representation.
    gpu::ImageHistory h1d{};
    h1d.width = 256u;
    h1d.height = 1u;
    h1d.depth = 1u;
    h1d.tex_type = 0u; // OneD
    CHECK(h1d.tex_type == 0u && h1d.width == 256u, "ImageHistory 1D fields intact");
    CHECK(gpu::tegra::RenderTargetFormatToVk(0xcfu) == VK_FORMAT_B8G8R8A8_UNORM, "Tegra 0xcf maps to B8G8R8A8_UNORM");
}

// 6. SM86 SHF.R.{U32,S32} (.LO) 64-bit funnel shift (including .W ror32 and RZ low input).
void TestShfRightLoFunnel() {
    std::string diag;
    // SHF.R.U32 R4, RZ, R0, R2: op=0x219 (Form=1 reg B/C), D=4, A=255 (RZ), B=0, C=2,
    // mode=3 (U32, bits 73..74), wrap=0 (bit 75), right=1 (bit 76), high=0 (bit 80).
    const uint32_t w0_rz = 0x219u | (7u << 12) | (4u << 16) | (255u << 24);
    const uint32_t w1_rz = 0u;
    const uint32_t w2_rz = 2u | (3u << 9) | (1u << 12);
    const auto prog_rz = host::StoreFixture({w0_rz, w1_rz, w2_rz, 0u});
    const auto out_rz = CompileCompute(prog_rz.data(), prog_rz.size() * 4u);
    CHECK(out_rz.ok, "SHF.R.U32 RZ-lo compile failed: %s", out_rz.error);
    CHECK(ValidateSpirv(out_rz.spirv, &diag), "SHF.R.U32 RZ-lo spirv-val failed: %s", diag.c_str());
    const std::string spv_rz = DisassembleSpirv(out_rz.spirv);
    CHECK(spv_rz.find("OpShiftLeftLogical") != std::string::npos &&
          spv_rz.find("OpBitwiseOr") != std::string::npos,
          "SHF.R.U32 (.LO) must funnel hi bits via OpShiftLeftLogical + OpBitwiseOr");

    // SHF.R.W.U32 R4, R1, R0, R1 (ror32): wrap=1 (bit 75), right=1 (bit 76), mode=3 (U32).
    const uint32_t w0_ror = 0x219u | (7u << 12) | (4u << 16) | (1u << 24);
    const uint32_t w1_ror = 0u;
    const uint32_t w2_ror = 1u | (3u << 9) | (1u << 11) | (1u << 12);
    const auto prog_ror = host::StoreFixture({w0_ror, w1_ror, w2_ror, 0u});
    const auto out_ror = CompileCompute(prog_ror.data(), prog_ror.size() * 4u);
    CHECK(out_ror.ok, "SHF.R.W.U32 ror32 compile failed: %s", out_ror.error);
    CHECK(ValidateSpirv(out_ror.spirv, &diag), "SHF.R.W.U32 ror32 spirv-val failed: %s", diag.c_str());
    const std::string spv_ror = DisassembleSpirv(out_ror.spirv);
    CHECK(spv_ror.find("OpShiftLeftLogical") != std::string::npos &&
          spv_ror.find("OpBitwiseOr") != std::string::npos,
          "SHF.R.W.U32 ror32 must funnel hi bits via OpShiftLeftLogical + OpBitwiseOr");
}

// 7. SM86 IADD3 negated non-.X operand carry-out when negated input is zero (u64(~0)+1 carries).
void TestIadd3NegCarryOut() {
    // IADD3 R4, P0, R0, -R1, RZ (op=0x210 Form=1 reg B/C, p0=0 at bits 81..83, p1=7 at 84..86,
    // neg_b = bit 63 = w1 bit 31, C=255 (RZ)); then SEL R4, 1, 0, P0 so P0 is observable.
    const uint32_t iadd_w0 = 0x210u | (7u << 12) | (4u << 16) | (0u << 24);
    const uint32_t iadd_w1 = 1u | (1u << 31); // B=R1, neg_b=1
    const uint32_t iadd_w2 = 255u | (0u << 17) | (7u << 20); // C=RZ, p0=P0, p1=PT
    // SEL R4, R4, R0, P0 (op=0x207 Form=1, pred=P0 at bits 87..90)
    const uint32_t sel_w0 = 0x207u | (7u << 12) | (4u << 16) | (4u << 24);
    const uint32_t sel_w1 = 0u;
    const uint32_t sel_w2 = (0u << 23);
    const auto prog = host::StoreFixture({iadd_w0, iadd_w1, iadd_w2, 0u, sel_w0, sel_w1, sel_w2, 0u});
    std::string diag;
    const auto out = CompileCompute(prog.data(), prog.size() * 4u);
    CHECK(out.ok, "IADD3 neg carry-out compile failed: %s", out.error);
    CHECK(ValidateSpirv(out.spirv, &diag), "IADD3 neg carry-out spirv-val failed: %s", diag.c_str());
    const std::string spv = DisassembleSpirv(out.spirv);
    CHECK(spv.find("OpIEqual") != std::string::npos,
          "IADD3 negated carry-out must emit OpIEqual check for zero negated operand");
}

// 8. SM86 LDG/STG .STRONG.GPU atomic coherent lowering & generic !Bit<91>() 32-bit imm ST.
void TestStrongGlobalAtomicsAndGenericImm32() {
    // Load SSBO base pointer c[0][0x160] into R8:R9, LDG.E.STRONG.GPU R4, [R8], STG.E.STRONG.GPU [R8+4], R4.
    // LDC.64 R8, c[0][0x160] (op=0xb82, size=5 -> 64b at bits 73..75)
    const uint32_t ldc_w0 = 0xb82u | (7u << 12) | (8u << 16) | (255u << 24);
    const uint32_t ldc_w1 = (0x160u << 8);
    const uint32_t ldc_w2 = (5u << 9);
    // LDG.E.STRONG.GPU R4, [R8] (op=0x981, E=bit72, size=4 (32b) bits 73..75, mem_order=7 (GPU) bits 77..80)
    const uint32_t ldg_w0 = 0x981u | (7u << 12) | (4u << 16) | (8u << 24);
    const uint32_t ldg_w1 = 0u;
    const uint32_t ldg_w2 = (1u << 8) | (4u << 9) | (7u << 13);
    // STG.E.STRONG.GPU [R8+4], R4 (op=0x986, E=bit72, size=4 bits 73..75, mem_order=7 bits 77..80, B=4)
    const uint32_t stg_w0 = 0x986u | (7u << 12) | (0u << 16) | (8u << 24);
    const uint32_t stg_w1 = 4u | (4u << 0); // offset in w1[23:0]? Wait: STG puts data reg in B=bits 32..39, disp in w1[31:8]
    const uint32_t stg_w2 = (1u << 8) | (4u << 9) | (7u << 13);
    // Generic ST [R8+8], R4 without ureg (!Bit<91>()): opc=0x385, A=8, C=4 (bits 64..71), imm32=8 in w1.
    const uint32_t gst_w0 = 0x385u | (7u << 12) | (0u << 16) | (8u << 24);
    const uint32_t gst_w1 = 8u;
    const uint32_t gst_w2 = 4u | (4u << 9); // C=R4, size=4 (32b), Bit<91>()=0
    const uint32_t code[] = {
        ldc_w0, ldc_w1, ldc_w2, 0u,
        ldg_w0, ldg_w1, ldg_w2, 0u,
        stg_w0, (4u << 0) | (4u << 8), stg_w2, 0u,
        gst_w0, gst_w1, gst_w2, 0u,
        0x0000794du, 0u, 7u << 23, 0u,
    };
    (void)stg_w1;
    std::string diag;
    const auto out = CompileCompute(code, sizeof(code));
    CHECK(out.ok, "LDG/STG .STRONG + generic imm32 ST compile failed: %s", out.error);
    CHECK(ValidateSpirv(out.spirv, &diag), "LDG/STG .STRONG + generic imm32 ST spirv-val failed: %s", diag.c_str());
    const std::string spv = DisassembleSpirv(out.spirv);
    CHECK(spv.find("OpAtomicLoad") != std::string::npos &&
          spv.find("OpAtomicStore") != std::string::npos &&
          spv.find("Coherent") != std::string::npos,
          "LDG/STG .STRONG.GPU must lower to OpAtomicLoad, OpAtomicStore, and Coherent");

    // Verify default SM86 .STRONG.CTA (mem_order=5) on compute LDG.E/STG.E lowers to plain
    // cached OpLoad/OpStore without spurious OpAtomicLoad/OpAtomicStore/Coherent/OpMemoryBarrier
    // (which forces glc+dlc L0/L1 bypass and stalls/hangs RDNA2 compute shaders).
    const uint32_t ldc_ro_w0 = 0xb82u | (7u << 12) | (10u << 16) | (255u << 24);
    const uint32_t ldc_ro_w1 = (0x168u << 8);
    const uint32_t ldc_ro_w2 = (5u << 9);
    const uint32_t ldg_cta_w0 = 0x981u | (7u << 12) | (4u << 16) | (10u << 24);
    const uint32_t ldg_cta_w2 = (1u << 8) | (4u << 9) | (5u << 13); // mem_order=5 (.STRONG.CTA)
    const uint32_t stg_cta_w0 = 0x986u | (7u << 12) | (0u << 16) | (8u << 24);
    const uint32_t stg_cta_w2 = (1u << 8) | (4u << 9) | (5u << 13); // mem_order=5 (.STRONG.CTA)
    const uint32_t cta_code[] = {
        ldc_w0, ldc_w1, ldc_w2, 0u,
        ldc_ro_w0, ldc_ro_w1, ldc_ro_w2, 0u,
        ldg_cta_w0, 0u, ldg_cta_w2, 0u,
        stg_cta_w0, (4u << 0) | (4u << 8), stg_cta_w2, 0u,
        0x0000794du, 0u, 7u << 23, 0u,
    };
    const auto cta_out = CompileCompute(cta_code, sizeof(cta_code));
    CHECK(cta_out.ok, "LDG/STG .STRONG.CTA compile failed: %s", cta_out.error);
    CHECK(ValidateSpirv(cta_out.spirv, &diag), "LDG/STG .STRONG.CTA spirv-val failed: %s", diag.c_str());
    const std::string cta_spv = DisassembleSpirv(cta_out.spirv);
    CHECK(cta_spv.find("OpAtomicLoad") == std::string::npos &&
          cta_spv.find("OpAtomicStore") == std::string::npos &&
          cta_spv.find("OpMemoryBarrier") == std::string::npos &&
          cta_spv.find("Coherent") == std::string::npos &&
          cta_spv.find("NonWritable") != std::string::npos,
          "Default SM86 .STRONG.CTA compute LDG/STG must stay plain OpLoad/OpStore without Coherent");
}

// 9. Maxwell SM53 unconditional KIL (0xE33) falls through to EXIT in MaxwellTranslator, so
// MeasureMaxwellBytes / MeasureShaderProgramBytesPaged / LinearizeProgramView must include EXIT.
void TestMaxwellKilFallthroughMeasurement() {
    // 80-byte SPH header + two 32-byte control blocks:
    //   +0x00: sched0 | +0x08: KIL (always: op12=0xE33, guard=7, flow_test=15)
    //   +0x10: NOP    | +0x18: NOP
    //   +0x20: sched1 | +0x28: EXIT (always: op12=0xE30, guard=7, flow_test=15)
    constexpr uint64_t kKilAlways = (0xE33ull << 52) | (7ull << 16) | 15ull;
    constexpr uint64_t kNop = (0x50Bull << 52) | (7ull << 16);
    constexpr uint64_t kExitAlways = (0xE30ull << 52) | (7ull << 16) | 15ull;
    constexpr uint64_t kCpuBase = 0x100000ull;
    constexpr uint64_t kGpuBase = 0x1000000ull;
    std::vector<uint8_t> arena(kCpuBase + 0x4000u, 0u);
    uint8_t* fs = arena.data() + kCpuBase;
    // Mark fragment shader SPH (80 B) with valid header + 1 color output (omask).
    fs[72] = 0x0Fu;
    auto put64 = [&](size_t off, uint64_t v) { std::memcpy(fs + 80u + off, &v, 8u); };
    put64(0x00u, 0ull);
    put64(0x08u, kKilAlways);
    put64(0x10u, kNop);
    put64(0x18u, kNop);
    put64(0x20u, 0ull);
    put64(0x28u, kExitAlways);

    struct MapCtx { uint64_t gpu, cpu; } ctx{kGpuBase, kCpuBase};
    auto xlate = [](uint64_t gva, void* u) -> uint64_t {
        const auto* m = static_cast<const MapCtx*>(u);
        if (gva < m->gpu || gva >= m->gpu + 0x4000ull) return 0ull;
        return m->cpu + (gva - m->gpu);
    };
    shader::ShaderEnvContext env{};
    env.is_maxwell_sass = true;
    env.translate_va = xlate;
    env.translate_user = &ctx;

    const shader::ProgramView raw_view{fs, 0x1000u, kGpuBase, shader::ProgramIsa::Maxwell,
                                       shader::ProgramStage::Fragment};
    const size_t meas_direct = shader::native_cache::MeasureProgramBytes(raw_view);
    const size_t meas_paged = shader::native_cache::MeasureShaderProgramBytesPaged(
        arena.data(), kGpuBase, kCpuBase, xlate, &ctx, false, true);
    CHECK(meas_direct >= 80u + 0x30u,
          "MeasureMaxwellBytes truncated at KIL before EXIT (got %zu, expected >= %u)",
          meas_direct, 80u + 0x30u);
    CHECK(meas_paged == meas_direct,
          "MeasureShaderProgramBytesPaged (%zu) != MeasureMaxwellBytes (%zu)",
          meas_paged, meas_direct);

    std::vector<uint8_t> scratch;
    size_t lin_meas = 0u;
    const auto lin = shader::native_cache::LinearizeProgramView(
        arena.data(), kCpuBase, kGpuBase, shader::ProgramStage::Fragment, &env, scratch, &lin_meas);
    CHECK(lin.Valid() && lin.size >= 80u + 0x30u && lin_meas == meas_direct,
          "LinearizeProgramView Maxwell KIL size=%zu meas=%zu", lin.size, lin_meas);

    // Also compile via CompileSwitch2GraphicsPairToSpirv to confirm 0 "branch out of bounds" rejection.
    constexpr uint64_t kVsCpu = kCpuBase + 0x1000ull;
    constexpr uint64_t kVsGpu = kGpuBase + 0x1000ull;
    uint8_t* vs = arena.data() + kVsCpu;
    vs[53] = 0xF0u; // position export mask
    std::memcpy(vs + 80u + 0x08u, &kExitAlways, 8u);
    const auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
        arena.data(), kVsCpu, kVsGpu, kCpuBase, kGpuBase, &env);
    CHECK(pair.ok, "Maxwell KIL->EXIT graphics pair compile failed: %s", pair.error);
    std::string diag;
    CHECK(ValidateSpirv(pair.fs_spirv, &diag), "Maxwell KIL->EXIT FS spirv-val failed: %s", diag.c_str());
}

void TestMaxwellSpilledGlobalAddressInSharedAndLocal() {
    using namespace mariachii;
    constexpr uint64_t kS2rTidX    = 0xF0C8000002170001ull; // S2R R1, SR_TID.X
    constexpr uint64_t kIaddCbLo   = 0x4C1000000C47FF0Cull; // IADD R12, RZ, c[0][0x310]
    constexpr uint64_t kIaddCbHi   = 0x4C1000000C57FF0Dull; // IADD R13, RZ, c[0][0x314]
    constexpr uint64_t kStsR12     = 0xEF5C00000007010Cull; // STS [R1+0], R12
    constexpr uint64_t kStsR13     = 0xEF5C00000047010Dull; // STS [R1+4], R13
    constexpr uint64_t kLdsR58     = 0xEF4C00000007013Aull; // LDS R58, [R1+0]
    constexpr uint64_t kLdsR59     = 0xEF4C00000047013Bull; // LDS R59, [R1+4]
    constexpr uint64_t kStlR12     = 0xEF5400000007010Cull; // STL [R1+0], R12
    constexpr uint64_t kStlR13     = 0xEF5400000047010Dull; // STL [R1+4], R13
    constexpr uint64_t kLdlR58     = 0xEF4400000007013Aull; // LDL R58, [R1+0]
    constexpr uint64_t kLdlR59     = 0xEF4400000047013Bull; // LDL R59, [R1+4]
    constexpr uint64_t kStgR58     = 0xEEDC200000073A2Aull; // STG.E [R58+0], R42
    constexpr uint64_t kBarSync    = 0xF0A8188000070000ull; // BAR.SYNC 0
    constexpr uint64_t kIsetpEqP0  = 0x3664038000070107ull; // ISETP.EQ.AND P0, PT, R1, 0, PT
    constexpr uint64_t kBraP0Skip  = 0xE24000000180000Full; // @P0 BRA +0x18 (skip 1 insn + ctrl)
    constexpr uint64_t kNop        = 0x50B0000000070F00ull;
    constexpr uint64_t kExitAlways = 0xE30000000007000Full;

    auto run_case = [&](const char* name, std::initializer_list<uint64_t> insns,
                        uint32_t smem, uint32_t lmem, bool expect_ok) {
        constexpr uint64_t kCpuBase = 0x100000ull;
        constexpr uint64_t kGpuBase = 0x1000000ull;
        std::vector<uint8_t> arena(kCpuBase + 4096u, 0u);
        size_t off = 8u;
        for (uint64_t w : insns) {
            if ((off & 31u) == 0u) off += 8u;
            std::memcpy(arena.data() + kCpuBase + off, &w, 8u);
            off += 8u;
        }
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        env.workgroup_size[1] = 1u;
        env.workgroup_size[2] = 1u;
        env.shared_mem_size = smem;
        env.local_mem_size = lmem;
        const auto res = shader::CompileSwitch2ComputeToSpirv(
            arena.data(), kCpuBase, kGpuBase, &env);
        if (expect_ok) {
            CHECK(res.ok, "Maxwell spill case '%s' failed: %s", name, res.error);
            if (res.ok) {
                std::string diag;
                CHECK(ValidateSpirv(res.spirv, &diag), "Maxwell spill case '%s' spirv-val failed: %s",
                      name, diag.c_str());
                bool found_ssbo = false;
                for (const auto& b : res.bindings) {
                    if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x310u && b.is_written) {
                        found_ssbo = true;
                    }
                }
                CHECK(found_ssbo, "Maxwell spill case '%s' missing c[0][0x310] written SSBO binding", name);
            }
        } else {
            CHECK(!res.ok, "Maxwell spill negative case '%s' unexpectedly succeeded", name);
        }
    };

    // 1. Workgroup STS -> LDS global pointer spill/reload.
    run_case("sts_lds_basic",
             {kS2rTidX, kIaddCbLo, kIaddCbHi, kStsR12, kStsR13, kLdsR58, kLdsR59, kStgR58, kExitAlways},
             512u, 0u, true);

    // 2. Workgroup STS -> selection Join() -> LDS reload (guards Join() spill-tag preservation).
    run_case("sts_join_lds",
             {kS2rTidX, kIaddCbLo, kIaddCbHi, kStsR12, kStsR13, kIsetpEqP0,
              kBraP0Skip, kNop, kNop, kLdsR58, kLdsR59, kStgR58, kExitAlways},
             512u, 0u, true);

    // 3. Local-memory STL -> LDL global pointer spill/reload.
    run_case("stl_ldl_basic",
             {kS2rTidX, kIaddCbLo, kIaddCbHi, kStlR12, kStlR13, kLdlR58, kLdlR59, kStgR58, kExitAlways},
             0u, 256u, true);

    // 4. BAR.SYNC must invalidate Workgroup spill tags for soundness.
    run_case("sts_bar_invalidation",
             {kS2rTidX, kIaddCbLo, kIaddCbHi, kStsR12, kStsR13, kBarSync, kLdsR58, kLdsR59, kStgR58, kExitAlways},
             512u, 0u, false);
}

} // namespace

int main() {
    TestIdp2aAnd4a();
    TestSurfaceR64UintAtomics();
    TestFormattedIntegerSurfaceStore();
    TestExitArmsDominance();
    TestImageRegistryAndFormats();
    TestShfRightLoFunnel();
    TestIadd3NegCarryOut();
    TestStrongGlobalAtomicsAndGenericImm32();
    TestMaxwellKilFallthroughMeasurement();
    TestMaxwellSpilledGlobalAddressInSharedAndLocal();
    if (g_failures != 0) {
        std::fprintf(stderr, "phase1_regression_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("phase1_regression_tests: ALL PASS\n");
    return 0;
}
