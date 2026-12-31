// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "replay_internal.h"

namespace mariachii::replay_detail {

void RunVkSelfTestPart3(VkSelfTestCtx& ctx) {
    MARIACHII_UNPACK_VK_SELF_TEST_CTX(ctx);
    // Frame N1: Cubemap pyramid on reusable scratch VA + in-place cubemap mip-feedback
    // Part 1: Render 64x64x6 -> 32x32x6 -> 16x16x6 -> 8x8x6 (1-mip packed strides 0x4000/0x1000/0x400/0x200)
    //         all reusing the SAME scratch VA A (sampling the prior size at A), copy all 4 mips into a 4-mip
    //         destination cubemap B (64x64x6, stride 0x6000), sample B at Lod=3.0, and assert exact RGB.
    // Part 2: In-place cubemap mip-feedback on B (downsample mip 0 -> mip 1 and mip 2 -> mip 3 while sampling B
    //         via samplerCube + textureLod), asserting exact RGB and 0 Khronos VUID errors.
    {
        static constexpr uint32_t kN1VertSpv[284] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000021u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u,
            0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
            0x0000001fu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000001fu, 0x00000000u,
            0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001fu, 0x00000001u, 0x505f6c67u, 0x746e696fu,
            0x657a6953u, 0x00000000u, 0x00070006u, 0x0000001fu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u,
            0x0065636eu, 0x00070006u, 0x0000001fu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
            0x00030005u, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000002au, 0x00030047u,
            0x0000001fu, 0x00000002u, 0x00050048u, 0x0000001fu, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u,
            0x0000001fu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000001fu, 0x00000002u, 0x0000000bu,
            0x00000003u, 0x00050048u, 0x0000001fu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00020013u, 0x00000002u,
            0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
            0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040015u, 0x0000000au,
            0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu,
            0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000001u, 0x0004002bu, 0x0000000au,
            0x00000010u, 0x00000004u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000002u, 0x00040017u, 0x0000001bu,
            0x00000006u, 0x00000004u, 0x00040015u, 0x0000001cu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001cu,
            0x0000001du, 0x00000001u, 0x0004001cu, 0x0000001eu, 0x00000006u, 0x0000001du, 0x0006001eu, 0x0000001fu,
            0x0000001bu, 0x00000006u, 0x0000001eu, 0x0000001eu, 0x00040020u, 0x00000020u, 0x00000003u, 0x0000001fu,
            0x0004003bu, 0x00000020u, 0x00000021u, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000022u, 0x00000000u,
            0x0004002bu, 0x00000006u, 0x00000024u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000025u, 0x3f800000u,
            0x00040020u, 0x00000029u, 0x00000003u, 0x0000001bu, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du,
            0x0000000au, 0x0000000du, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x0000000fu, 0x0000000du, 0x0000000eu,
            0x00050084u, 0x0000000au, 0x00000011u, 0x0000000fu, 0x00000010u, 0x00050082u, 0x0000000au, 0x00000012u,
            0x00000011u, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000013u, 0x00000012u, 0x0004003du, 0x0000000au,
            0x00000014u, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x00000016u, 0x00000014u, 0x00000015u, 0x00050084u,
            0x0000000au, 0x00000017u, 0x00000016u, 0x00000015u, 0x00050082u, 0x0000000au, 0x00000018u, 0x00000017u,
            0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000019u, 0x00000018u, 0x00050050u, 0x00000007u, 0x0000001au,
            0x00000013u, 0x00000019u, 0x0003003eu, 0x00000009u, 0x0000001au, 0x0004003du, 0x00000007u, 0x00000023u,
            0x00000009u, 0x00050051u, 0x00000006u, 0x00000026u, 0x00000023u, 0x00000000u, 0x00050051u, 0x00000006u,
            0x00000027u, 0x00000023u, 0x00000001u, 0x00070050u, 0x0000001bu, 0x00000028u, 0x00000026u, 0x00000027u,
            0x00000024u, 0x00000025u, 0x00050041u, 0x00000029u, 0x0000002au, 0x00000021u, 0x00000022u, 0x0003003eu,
            0x0000002au, 0x00000028u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kN1CubeFragSpv[317] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000014u, 0x00000022u,
            0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x00000063u, 0x00040005u, 0x0000000du, 0x75635f75u,
            0x00006562u, 0x00050005u, 0x00000012u, 0x65627543u, 0x61726150u, 0x0000736du, 0x00050006u, 0x00000012u,
            0x00000000u, 0x5f726964u, 0x00646f6cu, 0x00060006u, 0x00000012u, 0x00000001u, 0x6c616373u, 0x69625f65u,
            0x00007361u, 0x00050006u, 0x00000012u, 0x00000002u, 0x646e6168u, 0x0073656cu, 0x00030005u, 0x00000014u,
            0x00000075u, 0x00040005u, 0x00000022u, 0x6f635f6fu, 0x00726f6cu, 0x00040047u, 0x0000000du, 0x00000021u,
            0x00000001u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u, 0x00030047u, 0x00000012u, 0x00000002u,
            0x00050048u, 0x00000012u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000012u, 0x00000001u,
            0x00000023u, 0x00000010u, 0x00050048u, 0x00000012u, 0x00000002u, 0x00000023u, 0x00000020u, 0x00040047u,
            0x00000014u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000014u, 0x00000022u, 0x00000000u, 0x00040047u,
            0x00000022u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
            0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000003u, 0x00040020u,
            0x00000008u, 0x00000007u, 0x00000007u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000003u, 0x00000000u,
            0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u,
            0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u,
            0x0000000fu, 0x00000006u, 0x00000004u, 0x00040015u, 0x00000010u, 0x00000020u, 0x00000000u, 0x00040017u,
            0x00000011u, 0x00000010u, 0x00000004u, 0x0005001eu, 0x00000012u, 0x0000000fu, 0x0000000fu, 0x00000011u,
            0x00040020u, 0x00000013u, 0x00000002u, 0x00000012u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x00000002u,
            0x00040015u, 0x00000015u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000015u, 0x00000016u, 0x00000000u,
            0x00040020u, 0x00000017u, 0x00000002u, 0x0000000fu, 0x0004002bu, 0x00000010u, 0x0000001bu, 0x00000003u,
            0x00040020u, 0x0000001cu, 0x00000002u, 0x00000006u, 0x00040020u, 0x00000021u, 0x00000003u, 0x0000000fu,
            0x0004003bu, 0x00000021u, 0x00000022u, 0x00000003u, 0x0004002bu, 0x00000015u, 0x00000024u, 0x00000001u,
            0x0004002bu, 0x00000006u, 0x00000029u, 0x3f800000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du,
            0x0000000bu, 0x0000000eu, 0x0000000du, 0x00050041u, 0x00000017u, 0x00000018u, 0x00000014u, 0x00000016u,
            0x0004003du, 0x0000000fu, 0x00000019u, 0x00000018u, 0x0008004fu, 0x00000007u, 0x0000001au, 0x00000019u,
            0x00000019u, 0x00000000u, 0x00000001u, 0x00000002u, 0x00060041u, 0x0000001cu, 0x0000001du, 0x00000014u,
            0x00000016u, 0x0000001bu, 0x0004003du, 0x00000006u, 0x0000001eu, 0x0000001du, 0x00070058u, 0x0000000fu,
            0x0000001fu, 0x0000000eu, 0x0000001au, 0x00000002u, 0x0000001eu, 0x0008004fu, 0x00000007u, 0x00000020u,
            0x0000001fu, 0x0000001fu, 0x00000000u, 0x00000001u, 0x00000002u, 0x0003003eu, 0x00000009u, 0x00000020u,
            0x0004003du, 0x00000007u, 0x00000023u, 0x00000009u, 0x00050041u, 0x00000017u, 0x00000025u, 0x00000014u,
            0x00000024u, 0x0004003du, 0x0000000fu, 0x00000026u, 0x00000025u, 0x0008004fu, 0x00000007u, 0x00000027u,
            0x00000026u, 0x00000026u, 0x00000000u, 0x00000001u, 0x00000002u, 0x00050085u, 0x00000007u, 0x00000028u,
            0x00000023u, 0x00000027u, 0x00050051u, 0x00000006u, 0x0000002au, 0x00000028u, 0x00000000u, 0x00050051u,
            0x00000006u, 0x0000002bu, 0x00000028u, 0x00000001u, 0x00050051u, 0x00000006u, 0x0000002cu, 0x00000028u,
            0x00000002u, 0x00070050u, 0x0000000fu, 0x0000002du, 0x0000002au, 0x0000002bu, 0x0000002cu, 0x00000029u,
            0x0003003eu, 0x00000022u, 0x0000002du, 0x000100fdu, 0x00010038u,
        };

        auto compile_n1_pipe = [&](uint64_t vs_va, uint64_t fs_va, VkFormat color_fmt) -> uint32_t {
            shader::Switch2GraphicsSpirvPair npair{};
            npair.ok = true;
            npair.frag_color_mask = 0xFu;
            npair.fs_cbuf_mask = 1u;
            npair.fs_cbuf_sizes[0] = 256u;
            npair.vs_spirv.assign(std::begin(kN1VertSpv), std::end(kN1VertSpv));
            npair.fs_spirv.assign(std::begin(kN1CubeFragSpv), std::end(kN1CubeFragSpv));
            shader::DescriptorBindingSpec ubo{};
            ubo.binding = 0u;
            ubo.type = 0u;
            ubo.stage_mask = 2u; // FS
            ubo.cbuf_index = 0u;
            ubo.count = 1u;
            npair.bindings.push_back(ubo);
            shader::DescriptorBindingSpec samp{};
            samp.binding = 1u;
            samp.type = 2u; // SampledImage
            samp.stage_mask = 2u; // FS
            samp.cbuf_index = 0u;
            samp.cbuf_offset = 0x20u;
            samp.count = 1u;
            samp.tex_type = 4u; // Cube
            npair.bindings.push_back(samp);
            shader::PipelineCache::PendingAcoJob njob{};
            shader::CompiledPipeline nmeta{};
            if (!rec.TestPipelineCache().ReflectSwitch2Pipeline(
                    vs_va, fs_va, std::move(npair), nullptr, nullptr,
                    4u, 0u, color_fmt, 1u, 0u, 0xFFFFFFFFu, &color_fmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, false, &nmeta, &njob, 0ull, 0ull, 0u, 0u, 1u)) {
                return 0u;
            }
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(
                std::move(nmeta), vs_va, 0u, fs_va, false, &fresh);
            if (cp == nullptr) return 0u;
            njob.pipeline_id = cp->pipeline_id;
            rec.TestPipelineCache().EnqueuePendingAco(std::move(njob));
            rec.FinalizePendingPipelines();
            const auto* built = rec.FindPipelineById(cp->pipeline_id);
            return (built != nullptr && built->pipeline != VK_NULL_HANDLE) ? cp->pipeline_id : 0u;
        };

        constexpr uint64_t kN1VsCube  = 0x49000ull;
        constexpr uint64_t kN1FsCube  = 0x49100ull;
        constexpr uint64_t kN1VsOut   = 0x49200ull;
        constexpr uint64_t kN1FsOut   = 0x49300ull;
        constexpr uint64_t kN1TicPool = 0x4F00000ull;
        constexpr uint64_t kN1TscPool = 0x4F01000ull;
        constexpr uint64_t kN1UboPool = 0x4F02000ull;
        constexpr uint64_t kN1Scratch = 0x4F10000ull; // 64x64x6 (0x18000), reused by 32/16/8
        constexpr uint64_t kN1DestB   = 0x4F30000ull; // 64x64x6 4-mip (stride 0x6000, total 0x24000)
        constexpr uint64_t kN1Out1Va  = 0x4F60000ull;
        constexpr uint64_t kN1Rb1Va   = 0x4F61000ull;
        constexpr uint64_t kN1Out2Va  = 0x4F62000ull;
        constexpr uint64_t kN1Rb2Va   = 0x4F63000ull;
        constexpr uint32_t kN1OutDim  = 16u;

        const uint32_t n1_cube_pid = compile_n1_pipe(kN1VsCube, kN1FsCube, VK_FORMAT_B10G11R11_UFLOAT_PACK32);
        const uint32_t n1_out_pid  = compile_n1_pipe(kN1VsOut,  kN1FsOut,  VK_FORMAT_R8G8B8A8_UNORM);
        if (n1_cube_pid == 0u || n1_out_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame N1 pipeline creation failed (cube=%u out=%u)\n",
                         n1_cube_pid, n1_out_pid);
            ++errs;
        } else {
            std::memset(fastmem + kN1TicPool, 0, 4096u);
            std::memset(fastmem + kN1TscPool, 0, 4096u);
            std::memset(fastmem + kN1UboPool, 0, 16384u);

            auto write_cube_tic = [&](uint32_t tic_idx, uint64_t gva, uint32_t dim, uint32_t nmips, uint32_t bh_log2) {
                uint32_t tic[8]{};
                // tic_fmt=0x21 (B10G11R11_UFLOAT), comp_type=7 (FLOAT), default swizzle R/G/B/A = 2/3/4/5
                tic[0] = 0x21u | (7u << 7) | (7u << 10) | (7u << 13) | (7u << 16) |
                         (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
                tic[1] = static_cast<uint32_t>(gva & 0xFFFFFFFFull);
                tic[2] = static_cast<uint32_t>((gva >> 32) & 0xFFFFu) | (3u << 21); // hdr_ver=3 (BlockLinear)
                tic[3] = ((bh_log2 & 7u) << 3) | (((nmips - 1u) & 0xFu) << 28);
                tic[4] = (dim - 1u) | (3u << 23); // tex_type=3 (Cube)
                tic[5] = (dim - 1u);              // depth=1
                tic[6] = 0u;
                tic[7] = ((nmips - 1u) & 0xFu) << 4; // min_mip=0, res_max_mip=nmips-1
                std::memcpy(fastmem + kN1TicPool + static_cast<uint64_t>(tic_idx) * 32ull, tic, sizeof(tic));
            };
            // TIC 1..4: 1-mip packed scratch cubemaps sharing VA kN1Scratch; TIC 5: 4-mip destination cubemap B
            write_cube_tic(1u, kN1Scratch, 64u, 1u, 3u); // bh=8, stride=0x4000
            write_cube_tic(2u, kN1Scratch, 32u, 1u, 2u); // bh=4, stride=0x1000
            write_cube_tic(3u, kN1Scratch, 16u, 1u, 1u); // bh=2, stride=0x400
            write_cube_tic(4u, kN1Scratch,  8u, 1u, 0u); // bh=1, stride=0x200
            write_cube_tic(5u, kN1DestB,   64u, 4u, 3u); // bh=8, 4-mip, stride=0x6000

            // TSC 1: CLAMP_TO_EDGE, LINEAR mag/min, NEAREST mipmap, maxLod=8.0
            uint32_t tsc1[8]{};
            tsc1[0] = 2u | (2u << 3) | (2u << 6);
            tsc1[1] = 2u | (2u << 4) | (2u << 6);
            tsc1[2] = (8u * 256u) << 12;
            std::memcpy(fastmem + kN1TscPool + 32ull, tsc1, sizeof(tsc1));

            struct alignas(64) FsUboBlock {
                uint8_t mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
                gpu::DrawCbufBlock* Init(uint64_t gva, uint32_t owner_draw) {
                    std::memset(mem, 0, sizeof(mem));
                    auto* b = reinterpret_cast<gpu::DrawCbufBlock*>(mem);
                    b->guest_mask[1] = 1u;
                    b->present_mask[1] = 1u;
                    b->owner_draw = owner_draw;
                    b->stage_off[0] = 0u;
                    b->stage_off[1] = 0u;
                    b->stage_off[2] = 1u;
                    b->count = 1u;
                    b->Entry(1u, 0u) = {gva, 0ull, 256u, 1u, 0u, 0u, 0u};
                    return b;
                }
            };
            struct N1UboData {
                float dir[3];
                float lod;
                float scale[4];
                uint32_t handles[4];
            };
            static constexpr float kFaceDirs[6][3] = {
                { 1.0f,  0.0f,  0.0f}, // +X
                {-1.0f,  0.0f,  0.0f}, // -X
                { 0.0f,  1.0f,  0.0f}, // +Y
                { 0.0f, -1.0f,  0.0f}, // -Y
                { 0.0f,  0.0f,  1.0f}, // +Z
                { 0.0f,  0.0f, -1.0f}, // -Z
            };
            static constexpr float kFaceSeed[6][4] = {
                {0.80f, 0.40f, 0.20f, 1.0f},
                {0.20f, 0.80f, 0.40f, 1.0f},
                {0.20f, 0.20f, 0.80f, 1.0f},
                {0.80f, 0.80f, 0.20f, 1.0f},
                {0.80f, 0.20f, 0.80f, 1.0f},
                {0.20f, 0.80f, 0.80f, 1.0f},
            };
            auto make_state = [](uint32_t vx, uint32_t vy, uint32_t vw, uint32_t vh) {
                gpu::DrawRenderState st{};
                st.vp_x = static_cast<float>(vx);
                st.vp_y = static_cast<float>(vy);
                st.vp_w = static_cast<float>(vw);
                st.vp_h = static_cast<float>(vh);
                st.vp_max_z = 1.0f;
                st.has_viewport = true;
                st.sc_x = vx;
                st.sc_y = vy;
                st.sc_w = vw;
                st.sc_h = vh;
                st.has_scissor = true;
                st.color_mask_packed = 0xFFFFFFFFu;
                return st;
            };
            const gpu::DrawRenderState st_32 = make_state(0u, 0u, 32u, 32u);
            const gpu::DrawRenderState st_16 = make_state(0u, 0u, 16u, 16u);
            const gpu::DrawRenderState st_8  = make_state(0u, 0u,  8u,  8u);
            const gpu::DrawRenderState st_q0 = make_state(0u, 0u,  8u,  8u);
            const gpu::DrawRenderState st_q1 = make_state(8u, 0u,  8u,  8u);
            const gpu::DrawRenderState st_q2 = make_state(0u, 8u,  8u,  8u);
            const gpu::DrawRenderState st_q3 = make_state(8u, 8u,  8u,  8u);

            // ---- Part 1: Reusable scratch VA cubemap pyramid 64->32->16->8 copied into 4-mip dest B ----
            {
                std::memset(fastmem + kN1Rb1Va, 0xCC, kN1OutDim * kN1OutDim * 4u);
                rec.BeginFrameSlot(0u);
                std::vector<gpu::PassBatch> p1_passes(25);
                std::vector<gpu::DrawPacket> p1_draws;
                std::vector<gpu::DrawResources> p1_res;
                std::vector<FsUboBlock> p1_ubos(32);
                uint32_t ubo_alloc = 0u;
                auto add_p1_draw = [&](uint32_t pass_idx, uint32_t pid, uint64_t vs_va, uint64_t fs_va,
                                       const gpu::DrawRenderState* st, uint32_t tic_idx,
                                       const float dir[3], float lod, float sr, float sg, float sb) {
                    const uint32_t di = static_cast<uint32_t>(p1_draws.size());
                    const uint64_t uva = kN1UboPool + static_cast<uint64_t>(ubo_alloc) * 256ull;
                    N1UboData ud{{dir[0], dir[1], dir[2]}, lod, {sr, sg, sb, 1.0f}, {(1u << 20) | tic_idx, 0u, 0u, 0u}};
                    std::memcpy(fastmem + uva, &ud, sizeof(ud));
                    auto* cb = p1_ubos[ubo_alloc++].Init(uva, di);
                    gpu::DrawPacket dp{};
                    dp.pass_index = pass_idx;
                    dp.pipeline_id = pid;
                    dp.vertex_count = 3u;
                    dp.instance_count = 1u;
                    dp.topology = 4u;
                    dp.vs_gpu_va = vs_va;
                    dp.fs_gpu_va = fs_va;
                    gpu::DrawResources dr{};
                    std::memset(static_cast<void*>(&dr), 0, sizeof(dr));
                    dr.state = st;
                    dr.cbufs = cb;
                    dr.tic_pool_va = kN1TicPool;
                    dr.tsc_pool_va = kN1TscPool;
                    p1_draws.push_back(dp);
                    p1_res.push_back(dr);
                };

                // Passes 0..5: 64x64x6 at kN1Scratch (stride 0x4000) cleared to 6 distinct colors
                for (uint32_t f = 0u; f < 6u; ++f) {
                    auto& pb = p1_passes[f];
                    pb.rt_va = kN1Scratch + static_cast<uint64_t>(f) * 0x4000ull;
                    pb.rt_vas[0] = pb.rt_va;
                    pb.rt_count = 1u;
                    pb.width = 64u; pb.height = 64u;
                    pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    std::memcpy(pb.clear_color, kFaceSeed[f], 16u);
                    std::memcpy(pb.rt_clear_colors[0], kFaceSeed[f], 16u);
                    pb.first_draw = 0u; pb.draw_count = 0u;
                }
                // Passes 6..11 (32x32 stride 0x1000), 12..17 (16x16 stride 0x400), 18..23 (8x8 stride 0x200)
                struct MipPassCfg {
                    uint32_t base_pass, dim, src_tic;
                    uint64_t stride;
                    const gpu::DrawRenderState* st;
                    float sr, sg, sb;
                };
                const MipPassCfg mcfgs[3] = {
                    { 6u, 32u, 1u, 0x1000ull, &st_32, 0.5f, 1.0f, 1.0f}, // R halved
                    {12u, 16u, 2u, 0x0400ull, &st_16, 1.0f, 0.5f, 1.0f}, // G halved
                    {18u,  8u, 3u, 0x0200ull, &st_8,  1.0f, 1.0f, 2.0f}, // B doubled
                };
                for (const auto& mc : mcfgs) {
                    for (uint32_t f = 0u; f < 6u; ++f) {
                        const uint32_t pi = mc.base_pass + f;
                        auto& pb = p1_passes[pi];
                        pb.rt_va = kN1Scratch + static_cast<uint64_t>(f) * mc.stride;
                        pb.rt_vas[0] = pb.rt_va;
                        pb.rt_count = 1u;
                        pb.width = mc.dim; pb.height = mc.dim;
                        pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                        pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                        pb.first_draw = static_cast<uint32_t>(p1_draws.size());
                        pb.draw_count = 1u;
                        add_p1_draw(pi, n1_cube_pid, kN1VsCube, kN1FsCube, mc.st, mc.src_tic,
                                    kFaceDirs[f], 0.0f, mc.sr, mc.sg, mc.sb);
                    }
                }
                // Pass 24: sample destination 4-mip cubemap B at Lod=3.0 (left=+X, right=-X)
                {
                    auto& pb = p1_passes[24];
                    pb.rt_va = kN1Out1Va; pb.rt_vas[0] = kN1Out1Va;
                    pb.rt_count = 1u;
                    pb.width = kN1OutDim; pb.height = kN1OutDim;
                    pb.rt0_fmt = 0xD5u; pb.rt_fmts[0] = 0xD5u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p1_draws.size());
                    pb.draw_count = 2u;
                    add_p1_draw(24u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q0, 5u, kFaceDirs[0], 3.0f, 1.0f, 1.0f, 1.0f);
                    add_p1_draw(24u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q1, 5u, kFaceDirs[1], 3.0f, 1.0f, 1.0f, 1.0f);
                }

                // 24 Fermi2D copies (6 faces x 4 mips) from scratch A -> 4-mip destination B + 1 readback
                std::vector<gpu::GpuCopyPacket> p1_copies;
                static constexpr uint32_t kMipDims[4]     = {64u, 32u, 16u, 8u};
                static constexpr uint64_t kSrcStrides[4]  = {0x4000ull, 0x1000ull, 0x0400ull, 0x0200ull};
                static constexpr uint64_t kDstMipOffs[4]  = {0x0000ull, 0x4000ull, 0x5000ull, 0x5400ull};
                static constexpr uint32_t kBeforePass[4]  = {6u, 12u, 18u, 24u};
                for (uint32_t m = 0u; m < 4u; ++m) {
                    for (uint32_t f = 0u; f < 6u; ++f) {
                        gpu::GpuCopyPacket gp{};
                        gp.kind = gpu::GpuCopyKind::Fermi2DBlit;
                        gp.before_pass_index = kBeforePass[m];
                        gp.src_rt_fmt = 0xE0u;
                        gp.dst_rt_fmt = 0xE0u;
                        gp.src_va = kN1Scratch + static_cast<uint64_t>(f) * kSrcStrides[m];
                        gp.dst_va = kN1DestB + static_cast<uint64_t>(f) * 0x6000ull + kDstMipOffs[m];
                        gp.src_w = kMipDims[m]; gp.src_h = kMipDims[m];
                        gp.dst_w = kMipDims[m]; gp.dst_h = kMipDims[m];
                        gp.sx1 = static_cast<int32_t>(kMipDims[m]); gp.sy1 = static_cast<int32_t>(kMipDims[m]);
                        gp.dx1 = static_cast<int32_t>(kMipDims[m]); gp.dy1 = static_cast<int32_t>(kMipDims[m]);
                        gp.bpp = 4u;
                        p1_copies.push_back(gp);
                    }
                }
                {
                    gpu::GpuCopyPacket rb{};
                    rb.kind = gpu::GpuCopyKind::DmaImageToBuffer;
                    rb.before_pass_index = 25u;
                    rb.dst_linear = 1u;
                    rb.src_rt_fmt = 0xD5u;
                    rb.src_va = kN1Out1Va;
                    rb.dst_va = kN1Rb1Va;
                    rb.src_w = kN1OutDim; rb.src_h = kN1OutDim;
                    rb.dst_w = kN1OutDim; rb.dst_h = kN1OutDim;
                    rb.sx1 = static_cast<int32_t>(kN1OutDim); rb.sy1 = static_cast<int32_t>(kN1OutDim);
                    rb.dx1 = static_cast<int32_t>(kN1OutDim); rb.dy1 = static_cast<int32_t>(kN1OutDim);
                    rb.dst_pitch = kN1OutDim * 4u;
                    rb.bpp = 4u;
                    p1_copies.push_back(rb);
                }

                rec.ResolveDrawTextures(fastmem, p1_passes, p1_draws, p1_res, translate_va, nullptr,
                                        nullptr, translate_span, translate_span_ts, nullptr, &p1_copies);
                const auto ft_n1a = rec.RenderFrameParallel(p1_passes, p1_draws, 4u, nullptr, false,
                                                            &p1_res, nullptr, &p1_copies, nullptr, nullptr);
                rec.CompleteSlotFence(0u);
                rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                       translate_span_ts, false, 0.0, 0ull, false);
                uint32_t px_pos_x = 0u, px_neg_x = 0u;
                std::memcpy(&px_pos_x, fastmem + kN1Rb1Va + (4u * kN1OutDim + 4u) * 4u, 4u);
                std::memcpy(&px_neg_x, fastmem + kN1Rb1Va + (4u * kN1OutDim + 12u) * 4u, 4u);
                uint8_t r0, g0, b0, r1, g1, b1;
                unpack_rgb(px_pos_x, r0, g0, b0);
                unpack_rgb(px_neg_x, r1, g1, b1);
                // Expected mip 3: +X = (0.40, 0.20, 0.40) -> (102, 51, 102); -X = (0.10, 0.40, 0.80) -> (26, 102, 204)
                auto near = [](uint8_t v, int target) { return std::abs(static_cast<int>(v) - target) <= 6; };
                if (!ft_n1a.ok || !near(r0, 102) || !near(g0, 51) || !near(b0, 102) ||
                    !near(r1, 26) || !near(g1, 102) || !near(b1, 204)) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame N1 Part 1 scratch-VA cubemap pyramid ok=%d "
                                 "+X=(%u,%u,%u want ~102,51,102) -X=(%u,%u,%u want ~26,102,204)\n",
                                 ft_n1a.ok ? 1 : 0, r0, g0, b0, r1, g1, b1);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame N1 Part 1 reusable scratch-VA 64->32->16->8 cubemap pyramid "
                                "(+X=%u,%u,%u -X=%u,%u,%u) PASS\n", r0, g0, b0, r1, g1, b1);
                }
            }

            // ---- Part 2: In-place cubemap mip-feedback on 4-mip B (mip 0->1 and mip 2->3) ----
            {
                std::memset(fastmem + kN1Rb2Va, 0xCC, kN1OutDim * kN1OutDim * 4u);
                rec.BeginFrameSlot(1u);
                std::vector<gpu::PassBatch> p2_passes(13);
                std::vector<gpu::DrawPacket> p2_draws;
                std::vector<gpu::DrawResources> p2_res;
                std::vector<FsUboBlock> p2_ubos(24);
                uint32_t ubo_alloc = 0u;
                auto add_p2_draw = [&](uint32_t pass_idx, uint32_t pid, uint64_t vs_va, uint64_t fs_va,
                                       const gpu::DrawRenderState* st, uint32_t tic_idx,
                                       const float dir[3], float lod, float sr, float sg, float sb) {
                    const uint32_t di = static_cast<uint32_t>(p2_draws.size());
                    const uint64_t uva = kN1UboPool + 8192ull + static_cast<uint64_t>(ubo_alloc) * 256ull;
                    N1UboData ud{{dir[0], dir[1], dir[2]}, lod, {sr, sg, sb, 1.0f}, {(1u << 20) | tic_idx, 0u, 0u, 0u}};
                    std::memcpy(fastmem + uva, &ud, sizeof(ud));
                    auto* cb = p2_ubos[ubo_alloc++].Init(uva, di);
                    gpu::DrawPacket dp{};
                    dp.pass_index = pass_idx;
                    dp.pipeline_id = pid;
                    dp.vertex_count = 3u;
                    dp.instance_count = 1u;
                    dp.topology = 4u;
                    dp.vs_gpu_va = vs_va;
                    dp.fs_gpu_va = fs_va;
                    gpu::DrawResources dr{};
                    std::memset(static_cast<void*>(&dr), 0, sizeof(dr));
                    dr.state = st;
                    dr.cbufs = cb;
                    dr.tic_pool_va = kN1TicPool;
                    dr.tsc_pool_va = kN1TscPool;
                    p2_draws.push_back(dp);
                    p2_res.push_back(dr);
                };

                // Passes 0..5: render B mip 1 (32x32) in-place while sampling B at Lod=0.0 * (0.25, 0.50, 2.0)
                for (uint32_t f = 0u; f < 6u; ++f) {
                    auto& pb = p2_passes[f];
                    pb.rt_va = kN1DestB + static_cast<uint64_t>(f) * 0x6000ull + 0x4000ull;
                    pb.rt_vas[0] = pb.rt_va;
                    pb.rt_count = 1u;
                    pb.width = 32u; pb.height = 32u;
                    pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p2_draws.size());
                    pb.draw_count = 1u;
                    add_p2_draw(f, n1_cube_pid, kN1VsCube, kN1FsCube, &st_32, 5u,
                                kFaceDirs[f], 0.0f, 0.25f, 0.50f, 2.0f);
                }
                // Passes 6..11: render B mip 3 (8x8) in-place while sampling B at Lod=2.0 * (0.50, 2.0, 0.50)
                for (uint32_t f = 0u; f < 6u; ++f) {
                    const uint32_t pi = 6u + f;
                    auto& pb = p2_passes[pi];
                    pb.rt_va = kN1DestB + static_cast<uint64_t>(f) * 0x6000ull + 0x5400ull;
                    pb.rt_vas[0] = pb.rt_va;
                    pb.rt_count = 1u;
                    pb.width = 8u; pb.height = 8u;
                    pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p2_draws.size());
                    pb.draw_count = 1u;
                    add_p2_draw(pi, n1_cube_pid, kN1VsCube, kN1FsCube, &st_8, 5u,
                                kFaceDirs[f], 2.0f, 0.50f, 2.0f, 0.50f);
                }
                // Pass 12: sample B mip 1 (top row: Q0=+X, Q1=-X) and mip 3 (bottom row: Q2=+X, Q3=-X)
                {
                    auto& pb = p2_passes[12];
                    pb.rt_va = kN1Out2Va; pb.rt_vas[0] = kN1Out2Va;
                    pb.rt_count = 1u;
                    pb.width = kN1OutDim; pb.height = kN1OutDim;
                    pb.rt0_fmt = 0xD5u; pb.rt_fmts[0] = 0xD5u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p2_draws.size());
                    pb.draw_count = 4u;
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q0, 5u, kFaceDirs[0], 1.0f, 1.0f, 1.0f, 1.0f);
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q1, 5u, kFaceDirs[1], 1.0f, 1.0f, 1.0f, 1.0f);
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q2, 5u, kFaceDirs[0], 3.0f, 1.0f, 1.0f, 1.0f);
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q3, 5u, kFaceDirs[1], 3.0f, 1.0f, 1.0f, 1.0f);
                }

                std::vector<gpu::GpuCopyPacket> p2_copies(1);
                p2_copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
                p2_copies[0].before_pass_index = 13u;
                p2_copies[0].dst_linear = 1u;
                p2_copies[0].src_rt_fmt = 0xD5u;
                p2_copies[0].src_va = kN1Out2Va;
                p2_copies[0].dst_va = kN1Rb2Va;
                p2_copies[0].src_w = kN1OutDim; p2_copies[0].src_h = kN1OutDim;
                p2_copies[0].dst_w = kN1OutDim; p2_copies[0].dst_h = kN1OutDim;
                p2_copies[0].sx1 = static_cast<int32_t>(kN1OutDim); p2_copies[0].sy1 = static_cast<int32_t>(kN1OutDim);
                p2_copies[0].dx1 = static_cast<int32_t>(kN1OutDim); p2_copies[0].dy1 = static_cast<int32_t>(kN1OutDim);
                p2_copies[0].dst_pitch = kN1OutDim * 4u;
                p2_copies[0].bpp = 4u;

                rec.ResolveDrawTextures(fastmem, p2_passes, p2_draws, p2_res, translate_va, nullptr,
                                        nullptr, translate_span, translate_span_ts, nullptr, &p2_copies);
                const auto ft_n1b = rec.RenderFrameParallel(p2_passes, p2_draws, 4u, nullptr, false,
                                                            &p2_res, nullptr, &p2_copies, nullptr, nullptr);
                rec.CompleteSlotFence(1u);
                rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                       translate_span_ts, false, 0.0, 0ull, false);
                uint32_t px_m1p = 0u, px_m1n = 0u, px_m3p = 0u, px_m3n = 0u;
                std::memcpy(&px_m1p, fastmem + kN1Rb2Va + ( 4u * kN1OutDim +  4u) * 4u, 4u);
                std::memcpy(&px_m1n, fastmem + kN1Rb2Va + ( 4u * kN1OutDim + 12u) * 4u, 4u);
                std::memcpy(&px_m3p, fastmem + kN1Rb2Va + (12u * kN1OutDim +  4u) * 4u, 4u);
                std::memcpy(&px_m3n, fastmem + kN1Rb2Va + (12u * kN1OutDim + 12u) * 4u, 4u);
                uint8_t r1p, g1p, b1p, r1n, g1n, b1n, r3p, g3p, b3p, r3n, g3n, b3n;
                unpack_rgb(px_m1p, r1p, g1p, b1p);
                unpack_rgb(px_m1n, r1n, g1n, b1n);
                unpack_rgb(px_m3p, r3p, g3p, b3p);
                unpack_rgb(px_m3n, r3n, g3n, b3n);
                auto near = [](uint8_t v, int target) { return std::abs(static_cast<int>(v) - target) <= 6; };
                // Expected:
                //   mip 1 +X: (0.80,0.40,0.20)*(0.25,0.50,2.0) = (0.20,0.20,0.40) -> (51, 51, 102)
                //   mip 1 -X: (0.20,0.80,0.40)*(0.25,0.50,2.0) = (0.05,0.40,0.80) -> (13, 102, 204)
                //   mip 3 +X: (0.40,0.20,0.20)*(0.50,2.0,0.50) = (0.20,0.40,0.10) -> (51, 102, 26)
                //   mip 3 -X: (0.10,0.40,0.40)*(0.50,2.0,0.50) = (0.05,0.80,0.20) -> (13, 204, 51)
                if (!ft_n1b.ok ||
                    !near(r1p, 51) || !near(g1p, 51) || !near(b1p, 102) ||
                    !near(r1n, 13) || !near(g1n, 102) || !near(b1n, 204) ||
                    !near(r3p, 51) || !near(g3p, 102) || !near(b3p, 26) ||
                    !near(r3n, 13) || !near(g3n, 204) || !near(b3n, 51)) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame N1 Part 2 in-place cubemap mip-feedback ok=%d "
                                 "m1+X=(%u,%u,%u) m1-X=(%u,%u,%u) m3+X=(%u,%u,%u) m3-X=(%u,%u,%u)\n",
                                 ft_n1b.ok ? 1 : 0, r1p, g1p, b1p, r1n, g1n, b1n, r3p, g3p, b3p, r3n, g3n, b3n);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame N1 Part 2 in-place cubemap mip-feedback "
                                "(m1+X=%u,%u,%u m1-X=%u,%u,%u m3+X=%u,%u,%u m3-X=%u,%u,%u) PASS\n",
                                r1p, g1p, b1p, r1n, g1n, b1n, r3p, g3p, b3p, r3n, g3n, b3n);
                }
            }
        }
    }

    // Frame O1 & Frame O2:
    // - Frame O1: 4 consecutive live frames (no ResetReplayState) with a GOB-padded 496x274
    //   (viewport 484x274) RT A rendered in PASS[0], Fermi2DBlit (before_pass_index=1, 496x274,
    //   rect 0,0..484,274) copying A -> B, and PASS[1] sampling B, swapping A <-> B each frame.
    //   Verifies same-frame fresh RT recognition, GOB-unpadded destination allocation, zero canary
    //   fallback, and zero rt_pool_ growth/churn on frames 2..3.
    // - Frame O2: Switch 1 Maxwell SM53 GOB sector order (tic[2] bit 24 == 0, is_maxwell_sass = true)
    //   in both SyncBindlessTicTscHeap (including false -> true mode-flip invalidation) and
    //   parallel RunWorkerResolveTextures (n = 64 draws, used_parallel_tex = true) with a poisoned
    //   bit 52 = 0 entry in tex_cache_.
    {
        static constexpr uint32_t kO1VertSpv[284] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000021u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u,
            0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
            0x0000001fu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000001fu, 0x00000000u,
            0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001fu, 0x00000001u, 0x505f6c67u, 0x746e696fu,
            0x657a6953u, 0x00000000u, 0x00070006u, 0x0000001fu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u,
            0x0065636eu, 0x00070006u, 0x0000001fu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
            0x00030005u, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000002au, 0x00030047u,
            0x0000001fu, 0x00000002u, 0x00050048u, 0x0000001fu, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u,
            0x0000001fu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000001fu, 0x00000002u, 0x0000000bu,
            0x00000003u, 0x00050048u, 0x0000001fu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00020013u, 0x00000002u,
            0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
            0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040015u, 0x0000000au,
            0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu,
            0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000001u, 0x0004002bu, 0x0000000au,
            0x00000010u, 0x00000004u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000002u, 0x00040017u, 0x0000001bu,
            0x00000006u, 0x00000004u, 0x00040015u, 0x0000001cu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001cu,
            0x0000001du, 0x00000001u, 0x0004001cu, 0x0000001eu, 0x00000006u, 0x0000001du, 0x0006001eu, 0x0000001fu,
            0x0000001bu, 0x00000006u, 0x0000001eu, 0x0000001eu, 0x00040020u, 0x00000020u, 0x00000003u, 0x0000001fu,
            0x0004003bu, 0x00000020u, 0x00000021u, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000022u, 0x00000000u,
            0x0004002bu, 0x00000006u, 0x00000024u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000025u, 0x3f800000u,
            0x00040020u, 0x00000029u, 0x00000003u, 0x0000001bu, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du,
            0x0000000au, 0x0000000du, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x0000000fu, 0x0000000du, 0x0000000eu,
            0x00050084u, 0x0000000au, 0x00000011u, 0x0000000fu, 0x00000010u, 0x00050082u, 0x0000000au, 0x00000012u,
            0x00000011u, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000013u, 0x00000012u, 0x0004003du, 0x0000000au,
            0x00000014u, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x00000016u, 0x00000014u, 0x00000015u, 0x00050084u,
            0x0000000au, 0x00000017u, 0x00000016u, 0x00000015u, 0x00050082u, 0x0000000au, 0x00000018u, 0x00000017u,
            0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000019u, 0x00000018u, 0x00050050u, 0x00000007u, 0x0000001au,
            0x00000013u, 0x00000019u, 0x0003003eu, 0x00000009u, 0x0000001au, 0x0004003du, 0x00000007u, 0x00000023u,
            0x00000009u, 0x00050051u, 0x00000006u, 0x00000026u, 0x00000023u, 0x00000000u, 0x00050051u, 0x00000006u,
            0x00000027u, 0x00000023u, 0x00000001u, 0x00070050u, 0x0000001bu, 0x00000028u, 0x00000026u, 0x00000027u,
            0x00000024u, 0x00000025u, 0x00050041u, 0x00000029u, 0x0000002au, 0x00000021u, 0x00000022u, 0x0003003eu,
            0x0000002au, 0x00000028u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kO1SolidFragSpv[149] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000eu, 0x00030010u,
            0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
            0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00030005u, 0x0000000cu, 0x006f6255u,
            0x00040006u, 0x0000000cu, 0x00000000u, 0x006c6f63u, 0x00040006u, 0x0000000cu, 0x00000001u, 0x00000068u,
            0x00030005u, 0x0000000eu, 0x00000075u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00030047u,
            0x0000000cu, 0x00000002u, 0x00050048u, 0x0000000cu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u,
            0x0000000cu, 0x00000001u, 0x00000023u, 0x00000010u, 0x00040047u, 0x0000000eu, 0x00000021u, 0x00000000u,
            0x00040047u, 0x0000000eu, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
            0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
            0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
            0x00040015u, 0x0000000au, 0x00000020u, 0x00000000u, 0x00040017u, 0x0000000bu, 0x0000000au, 0x00000004u,
            0x0004001eu, 0x0000000cu, 0x00000007u, 0x0000000bu, 0x00040020u, 0x0000000du, 0x00000002u, 0x0000000cu,
            0x0004003bu, 0x0000000du, 0x0000000eu, 0x00000002u, 0x00040015u, 0x0000000fu, 0x00000020u, 0x00000001u,
            0x0004002bu, 0x0000000fu, 0x00000010u, 0x00000000u, 0x00040020u, 0x00000011u, 0x00000002u, 0x00000007u,
            0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u,
            0x00000011u, 0x00000012u, 0x0000000eu, 0x00000010u, 0x0004003du, 0x00000007u, 0x00000013u, 0x00000012u,
            0x0003003eu, 0x00000009u, 0x00000013u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kO1SampleFragSpv[209] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000001du, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000du, 0x00000013u,
            0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00040005u, 0x0000000du,
            0x65745f75u, 0x00000078u, 0x00030005u, 0x00000011u, 0x006f6255u, 0x00050006u, 0x00000011u, 0x00000000u,
            0x705f7675u, 0x00006461u, 0x00040006u, 0x00000011u, 0x00000001u, 0x00000068u, 0x00030005u, 0x00000013u,
            0x00000075u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u,
            0x00000001u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u, 0x00030047u, 0x00000011u, 0x00000002u,
            0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000011u, 0x00000001u,
            0x00000023u, 0x00000010u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000013u,
            0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
            0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
            0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au,
            0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu,
            0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
            0x0000000du, 0x00000000u, 0x00040015u, 0x0000000fu, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000010u,
            0x0000000fu, 0x00000004u, 0x0004001eu, 0x00000011u, 0x00000007u, 0x00000010u, 0x00040020u, 0x00000012u,
            0x00000002u, 0x00000011u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x00000002u, 0x00040015u, 0x00000014u,
            0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u, 0x00000015u, 0x00000000u, 0x00040017u, 0x00000016u,
            0x00000006u, 0x00000002u, 0x00040020u, 0x00000017u, 0x00000002u, 0x00000007u, 0x0004002bu, 0x00000006u,
            0x0000001bu, 0x00000000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
            0x00000005u, 0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du, 0x00050041u, 0x00000017u, 0x00000018u,
            0x00000013u, 0x00000015u, 0x0004003du, 0x00000007u, 0x00000019u, 0x00000018u, 0x0007004fu, 0x00000016u,
            0x0000001au, 0x00000019u, 0x00000019u, 0x00000000u, 0x00000001u, 0x00070058u, 0x00000007u, 0x0000001cu,
            0x0000000eu, 0x0000001au, 0x00000002u, 0x0000001bu, 0x0003003eu, 0x00000009u, 0x0000001cu, 0x000100fdu,
            0x00010038u,
        };
        auto compile_o_pipe = [&](uint64_t vs_va, uint64_t fs_va, bool has_sampler) -> uint32_t {
            shader::Switch2GraphicsSpirvPair opair{};
            opair.ok = true;
            opair.frag_color_mask = 0xFu;
            opair.fs_cbuf_mask = 1u;
            opair.fs_cbuf_sizes[0] = 256u;
            opair.vs_spirv.assign(std::begin(kO1VertSpv), std::end(kO1VertSpv));
            if (has_sampler) {
                opair.fs_spirv.assign(std::begin(kO1SampleFragSpv), std::end(kO1SampleFragSpv));
            } else {
                opair.fs_spirv.assign(std::begin(kO1SolidFragSpv), std::end(kO1SolidFragSpv));
            }
            shader::DescriptorBindingSpec ubo{};
            ubo.binding = 0u;
            ubo.type = 0u;
            ubo.stage_mask = 2u; // FS
            ubo.cbuf_index = 0u;
            ubo.count = 1u;
            opair.bindings.push_back(ubo);
            if (has_sampler) {
                shader::DescriptorBindingSpec samp{};
                samp.binding = 1u;
                samp.type = 2u; // SampledImage
                samp.stage_mask = 2u; // FS
                samp.cbuf_index = 0u;
                samp.cbuf_offset = 0x10u;
                samp.count = 1u;
                samp.tex_type = 0u; // 2D
                opair.bindings.push_back(samp);
            }
            const VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
            shader::PipelineCache::PendingAcoJob ojob{};
            shader::CompiledPipeline ometa{};
            if (!rec.TestPipelineCache().ReflectSwitch2Pipeline(
                    vs_va, fs_va, std::move(opair), nullptr, nullptr,
                    4u, 0u, cfmt, 1u, 0u, 0xFFFFFFFFu, &cfmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, false, &ometa, &ojob, 0ull, 0ull, 0u, 0u, 1u)) {
                return 0u;
            }
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(
                std::move(ometa), vs_va, 0u, fs_va, false, &fresh);
            if (cp == nullptr) return 0u;
            ojob.pipeline_id = cp->pipeline_id;
            rec.TestPipelineCache().EnqueuePendingAco(std::move(ojob));
            rec.FinalizePendingPipelines();
            const auto* built = rec.FindPipelineById(cp->pipeline_id);
            return (built != nullptr && built->pipeline != VK_NULL_HANDLE) ? cp->pipeline_id : 0u;
        };

        struct alignas(64) OFsUboBlock {
            uint8_t mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
            gpu::DrawCbufBlock* Init(uint64_t gva, uint32_t owner_draw) {
                std::memset(mem, 0, sizeof(mem));
                auto* b = reinterpret_cast<gpu::DrawCbufBlock*>(mem);
                b->guest_mask[1] = 1u;
                b->present_mask[1] = 1u;
                b->owner_draw = owner_draw;
                b->stage_off[0] = 0u;
                b->stage_off[1] = 0u;
                b->stage_off[2] = 1u;
                b->count = 1u;
                b->Entry(1u, 0u) = {gva, 0ull, 256u, 1u, 0u, 0u, 0u};
                return b;
            }
        };
        struct OUboData {
            float v[4];
            uint32_t h[4];
        };
        auto make_o_state = [](uint32_t vx, uint32_t vy, uint32_t vw, uint32_t vh) {
            gpu::DrawRenderState st{};
            st.vp_x = static_cast<float>(vx);
            st.vp_y = static_cast<float>(vy);
            st.vp_w = static_cast<float>(vw);
            st.vp_h = static_cast<float>(vh);
            st.vp_max_z = 1.0f;
            st.has_viewport = true;
            st.sc_x = vx;
            st.sc_y = vy;
            st.sc_w = vw;
            st.sc_h = vh;
            st.has_scissor = true;
            st.color_mask_packed = 0xFFFFFFFFu;
            return st;
        };
        auto write_rgba8_2d_tic = [&](uint64_t pool_va, uint32_t tic_idx, uint64_t gva,
                                      uint32_t w, uint32_t h, uint32_t bh_log2) {
            uint32_t tic[8]{};
            // tic_fmt=0x08 (RGBA8), comp_type=2 (UNORM), swizzle R/G/B/A = 2/3/4/5
            tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
                     (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
            tic[1] = static_cast<uint32_t>(gva & 0xFFFFFFFFull);
            // hdr_ver=3 (BlockLinear), bit 24 intentionally 0!
            tic[2] = static_cast<uint32_t>((gva >> 32) & 0xFFFFu) | (3u << 21);
            tic[3] = (bh_log2 & 7u) << 3;
            tic[4] = (w - 1u) | (1u << 23); // tex_type=1 (2D)
            tic[5] = (h - 1u);
            tic[6] = 0u;
            tic[7] = 0u;
            std::memcpy(fastmem + pool_va + static_cast<uint64_t>(tic_idx) * 32ull, tic, sizeof(tic));
        };
        auto write_nearest_tsc = [&](uint64_t pool_va, uint32_t tsc_idx) {
            uint32_t tsc[8]{};
            tsc[0] = (2u << 0) | (2u << 3) | (2u << 6); // CLAMP_TO_EDGE
            tsc[1] = (1u << 0) | (1u << 4);             // NEAREST mag/min
            std::memcpy(fastmem + pool_va + static_cast<uint64_t>(tsc_idx) * 32ull, tsc, sizeof(tsc));
        };

        constexpr uint64_t kO1VsSolid  = 0x4A000ull;
        constexpr uint64_t kO1FsSolid  = 0x4A100ull;
        constexpr uint64_t kO1VsSample = 0x4A200ull;
        constexpr uint64_t kO1FsSample = 0x4A300ull;
        const uint32_t o1_solid_pid  = compile_o_pipe(kO1VsSolid,  kO1FsSolid,  false);
        const uint32_t o1_sample_pid = compile_o_pipe(kO1VsSample, kO1FsSample, true);
        if (o1_solid_pid == 0u || o1_sample_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame O1/O2 pipeline creation failed (solid=%u sample=%u)\n",
                         o1_solid_pid, o1_sample_pid);
            ++errs;
        } else {
            // ---- Frame O1: Same-frame fresh RT Fermi2DBlit + GOB-unpadded ping-pong ----
            {
                constexpr uint64_t kO1RtA     = 0x4A00000ull; // 496x274 RGBA8 (~544 KiB)
                constexpr uint64_t kO1RtB     = 0x4AA0000ull; // 496x274 RGBA8 (~544 KiB)
                constexpr uint64_t kO1TicPool = 0x4B40000ull;
                constexpr uint64_t kO1TscPool = 0x4B41000ull;
                constexpr uint64_t kO1UboPool = 0x4B42000ull;
                constexpr uint64_t kO1OutVa   = 0x4B50000ull;
                constexpr uint64_t kO1RbVa    = 0x4B51000ull;
                constexpr uint32_t kO1OutDim  = 16u;

                // Fill guest RAM at A and B with distinct canary colors (magenta / cyan).
                auto fill_canary = [&](uint64_t va, uint32_t rgba) {
                    const size_t n_px = 496u * 274u;
                    auto* dst = reinterpret_cast<uint32_t*>(fastmem + va);
                    for (size_t i = 0; i < n_px; ++i) dst[i] = rgba;
                };
                fill_canary(kO1RtA, 0xFFFF00FFu); // magenta canary
                fill_canary(kO1RtB, 0xFFFFFF00u); // cyan canary
                std::memset(fastmem + kO1TicPool, 0, 4096u);
                std::memset(fastmem + kO1TscPool, 0, 4096u);
                std::memset(fastmem + kO1UboPool, 0, 16384u);
                write_rgba8_2d_tic(kO1TicPool, 1u, kO1RtA, 484u, 274u, 4u);
                write_rgba8_2d_tic(kO1TicPool, 2u, kO1RtB, 484u, 274u, 4u);
                write_nearest_tsc(kO1TscPool, 1u);

                static constexpr uint8_t kO1Expect[4][3] = {
                    {220u,  40u,  40u}, // Frame 0: Red
                    { 40u, 220u,  40u}, // Frame 1: Green
                    { 40u,  80u, 220u}, // Frame 2: Blue
                    {230u, 210u,  30u}, // Frame 3: Yellow
                };
                const gpu::DrawRenderState st_484 = make_o_state(0u, 0u, 484u, 274u);
                const gpu::DrawRenderState st_16  = make_o_state(0u, 0u, kO1OutDim, kO1OutDim);

                bool o1_ok = true;
                uint32_t rt_active_f1 = 0u;
                uint32_t o1_fail_f = 0u;
                uint8_t got_r = 0u, got_g = 0u, got_b = 0u;
                uint32_t live_a = 0u, live_b = 0u, cur_act = 0u;
                for (uint32_t fi = 0u; fi < 4u; ++fi) {
                    const uint32_t slot = fi & 1u;
                    const uint64_t src_va = (fi % 2u == 0u) ? kO1RtA : kO1RtB;
                    const uint64_t dst_va = (fi % 2u == 0u) ? kO1RtB : kO1RtA;
                    const uint32_t dst_tic = (fi % 2u == 0u) ? 2u : 1u;
                    std::memset(fastmem + kO1RbVa, 0xCC, kO1OutDim * kO1OutDim * 4u);

                    rec.BeginFrameSlot(slot);
                    std::vector<gpu::PassBatch> passes(2);
                    passes[0].pass_index = 0u;
                    passes[0].rt_va = src_va;
                    passes[0].rt_vas[0] = src_va;
                    passes[0].rt_count = 1u;
                    passes[0].width = 496u;  // GOB-padded width
                    passes[0].height = 274u;
                    passes[0].rt0_fmt = 0xD5u;
                    passes[0].rt_fmts[0] = 0xD5u;
                    passes[0].clear_on_load = true;
                    passes[0].rt_clear_mask = 1u;
                    passes[0].first_draw = 0u;
                    passes[0].draw_count = 1u;

                    passes[1].pass_index = 1u;
                    passes[1].rt_va = kO1OutVa;
                    passes[1].rt_vas[0] = kO1OutVa;
                    passes[1].rt_count = 1u;
                    passes[1].width = kO1OutDim;
                    passes[1].height = kO1OutDim;
                    passes[1].rt0_fmt = 0xD5u;
                    passes[1].rt_fmts[0] = 0xD5u;
                    passes[1].clear_on_load = true;
                    passes[1].rt_clear_mask = 1u;
                    passes[1].first_draw = 1u;
                    passes[1].draw_count = 1u;

                    const uint64_t ubo0_va = kO1UboPool + static_cast<uint64_t>(fi * 2u) * 256ull;
                    const uint64_t ubo1_va = kO1UboPool + static_cast<uint64_t>(fi * 2u + 1u) * 256ull;
                    OUboData ud0{{kO1Expect[fi][0] / 255.0f, kO1Expect[fi][1] / 255.0f,
                                  kO1Expect[fi][2] / 255.0f, 1.0f},
                                 {0u, 0u, 0u, 0u}};
                    OUboData ud1{{0.5f, 0.5f, 0.0f, 0.0f}, {(1u << 20) | dst_tic, 0u, 0u, 0u}};
                    std::memcpy(fastmem + ubo0_va, &ud0, sizeof(ud0));
                    std::memcpy(fastmem + ubo1_va, &ud1, sizeof(ud1));
                    OFsUboBlock ub0{}, ub1{};
                    auto* cb0 = ub0.Init(ubo0_va, 0u);
                    auto* cb1 = ub1.Init(ubo1_va, 1u);

                    std::vector<gpu::DrawPacket> draws(2);
                    draws[0].pass_index = 0u;
                    draws[0].pipeline_id = o1_solid_pid;
                    draws[0].vertex_count = 3u;
                    draws[0].instance_count = 1u;
                    draws[0].topology = 4u;
                    draws[0].vs_gpu_va = kO1VsSolid;
                    draws[0].fs_gpu_va = kO1FsSolid;

                    draws[1].pass_index = 1u;
                    draws[1].pipeline_id = o1_sample_pid;
                    draws[1].vertex_count = 3u;
                    draws[1].instance_count = 1u;
                    draws[1].topology = 4u;
                    draws[1].vs_gpu_va = kO1VsSample;
                    draws[1].fs_gpu_va = kO1FsSample;

                    std::vector<gpu::DrawResources> dres(2);
                    std::memset(static_cast<void*>(dres.data()), 0, dres.size() * sizeof(gpu::DrawResources));
                    dres[0].state = &st_484;
                    dres[0].cbufs = cb0;
                    dres[0].tic_pool_va = kO1TicPool;
                    dres[0].tsc_pool_va = kO1TscPool;
                    dres[1].state = &st_16;
                    dres[1].cbufs = cb1;
                    dres[1].tic_pool_va = kO1TicPool;
                    dres[1].tsc_pool_va = kO1TscPool;

                    std::vector<gpu::GpuCopyPacket> copies(2);
                    copies[0].kind = gpu::GpuCopyKind::Fermi2DBlit;
                    copies[0].before_pass_index = 1u;
                    copies[0].dst_linear = 0u;
                    copies[0].src_rt_fmt = 0xD5u;
                    copies[0].dst_rt_fmt = 0xD5u;
                    copies[0].src_va = src_va;
                    copies[0].dst_va = dst_va;
                    copies[0].src_w = 496u; copies[0].src_h = 274u;
                    copies[0].dst_w = 496u; copies[0].dst_h = 274u;
                    copies[0].sx0 = 0; copies[0].sy0 = 0; copies[0].sx1 = 484; copies[0].sy1 = 274;
                    copies[0].dx0 = 0; copies[0].dy0 = 0; copies[0].dx1 = 484; copies[0].dy1 = 274;
                    copies[0].bpp = 4u;

                    copies[1].kind = gpu::GpuCopyKind::DmaImageToBuffer;
                    copies[1].before_pass_index = 2u;
                    copies[1].dst_linear = 1u;
                    copies[1].src_rt_fmt = 0xD5u;
                    copies[1].src_va = kO1OutVa;
                    copies[1].dst_va = kO1RbVa;
                    copies[1].src_w = kO1OutDim; copies[1].src_h = kO1OutDim;
                    copies[1].dst_w = kO1OutDim; copies[1].dst_h = kO1OutDim;
                    copies[1].sx1 = static_cast<int32_t>(kO1OutDim); copies[1].sy1 = static_cast<int32_t>(kO1OutDim);
                    copies[1].dx1 = static_cast<int32_t>(kO1OutDim); copies[1].dy1 = static_cast<int32_t>(kO1OutDim);
                    copies[1].dst_pitch = kO1OutDim * 4u;
                    copies[1].bpp = 4u;

                    rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                            nullptr, translate_span, translate_span_ts, nullptr, &copies);
                    const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                            &dres, nullptr, &copies, nullptr, nullptr);
                    rec.CompleteSlotFence(slot);
                    rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                           translate_span_ts, false, 0.0, 0ull, false);
                    uint32_t px = 0u;
                    std::memcpy(&px, fastmem + kO1RbVa + (8u * kO1OutDim + 8u) * 4u, 4u);
                    got_r = static_cast<uint8_t>(px & 0xFFu);
                    got_g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                    got_b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                    live_a = rec.TestCountLiveRtSlotsForVa(kO1RtA);
                    live_b = rec.TestCountLiveRtSlotsForVa(kO1RtB);
                    cur_act = rec.TestRtPoolActive();
                    if (fi == 1u) rt_active_f1 = cur_act;
                    auto near = [](uint8_t v, uint8_t target) {
                        return std::abs(static_cast<int>(v) - static_cast<int>(target)) <= 2;
                    };
                    const bool col_ok = ft.ok && near(got_r, kO1Expect[fi][0]) &&
                                        near(got_g, kO1Expect[fi][1]) && near(got_b, kO1Expect[fi][2]);
                    const bool pool_ok = (live_a == 1u && live_b == 1u) &&
                                         (fi < 2u || cur_act == rt_active_f1);
                    if (!col_ok || !pool_ok) {
                        o1_ok = false;
                        o1_fail_f = fi;
                        break;
                    }
                }
                if (!o1_ok) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame O1 frame=%u got=(%u,%u,%u) "
                                 "want=(%u,%u,%u) live_a=%u live_b=%u active=%u (f1=%u)\n",
                                 o1_fail_f, got_r, got_g, got_b,
                                 kO1Expect[o1_fail_f][0], kO1Expect[o1_fail_f][1], kO1Expect[o1_fail_f][2],
                                 live_a, live_b, cur_act, rt_active_f1);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame O1: 4-frame fresh-RT Fermi2DBlit + "
                                "GOB-unpadded ping-pong (active=%u stable, liveA=1 liveB=1) PASS\n",
                                rt_active_f1);
                }

                // Frame O1b: Pre-existing GOB-padded dst RT (128x64) + unpadded Fermi2DBlit (122x64)
                // followed by next-frame copy from that dst VA. Guards against dst_rt/src_rt split-brain
                // between stale GOB-padded history slots and fresh GOB-unpadded slots.
                {
                    constexpr uint64_t kO1bSrcVa  = 0x4BB0000ull; // 128x64 RGBA8 (32 KiB)
                    constexpr uint64_t kO1bDstVa  = 0x4BC0000ull; // 128x64 RGBA8 (32 KiB)
                    constexpr uint64_t kO1bDst2Va = 0x4BD0000ull; // 128x64 RGBA8 (32 KiB)
                    write_rgba8_2d_tic(kO1TicPool, 3u, kO1bDstVa,  122u, 64u, 4u);
                    write_rgba8_2d_tic(kO1TicPool, 4u, kO1bDst2Va, 122u, 64u, 4u);
                    const gpu::DrawRenderState st_128 = make_o_state(0u, 0u, 128u, 64u);
                    const gpu::DrawRenderState st_122 = make_o_state(0u, 0u, 122u, 64u);

                    // Frame 0: seed stale GOB-padded 128x64 RT at kO1bDstVa (dark blue).
                    {
                        rec.BeginFrameSlot(0u);
                        std::vector<gpu::PassBatch> passes(1);
                        passes[0].pass_index = 0u;
                        passes[0].rt_va = kO1bDstVa; passes[0].rt_vas[0] = kO1bDstVa;
                        passes[0].rt_count = 1u; passes[0].width = 128u; passes[0].height = 64u;
                        passes[0].rt0_fmt = 0xD5u; passes[0].rt_fmts[0] = 0xD5u;
                        passes[0].clear_on_load = true; passes[0].rt_clear_mask = 1u;
                        passes[0].first_draw = 0u; passes[0].draw_count = 1u;
                        const uint64_t ubo_va = kO1UboPool + 0x1000ull;
                        OUboData ud{{10.0f / 255.0f, 20.0f / 255.0f, 220.0f / 255.0f, 1.0f}, {0u, 0u, 0u, 0u}};
                        std::memcpy(fastmem + ubo_va, &ud, sizeof(ud));
                        OFsUboBlock ub{}; auto* cb = ub.Init(ubo_va, 0u);
                        std::vector<gpu::DrawPacket> draws(1);
                        draws[0].pass_index = 0u; draws[0].pipeline_id = o1_solid_pid;
                        draws[0].vertex_count = 3u; draws[0].instance_count = 1u; draws[0].topology = 4u;
                        draws[0].vs_gpu_va = kO1VsSolid; draws[0].fs_gpu_va = kO1FsSolid;
                        std::vector<gpu::DrawResources> dres(1);
                        std::memset(static_cast<void*>(dres.data()), 0, sizeof(gpu::DrawResources));
                        dres[0].state = &st_128; dres[0].cbufs = cb;
                        dres[0].tic_pool_va = kO1TicPool; dres[0].tsc_pool_va = kO1TscPool;
                        rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                                nullptr, translate_span, translate_span_ts, nullptr, nullptr);
                        (void)rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                      &dres, nullptr, nullptr, nullptr, nullptr);
                        rec.CompleteSlotFence(0u);
                    }

                    // Frame 1: render orange (220,140,30) into 122x64 kO1bSrcVa, Fermi2DBlit 128x64
                    // (rect 0..122,0..64) -> kO1bDstVa, and sample kO1bDstVa as 122x64.
                    uint8_t f1_r = 0u, f1_g = 0u, f1_b = 0u;
                    bool f1_ok = false;
                    {
                        std::memset(fastmem + kO1RbVa, 0xCC, kO1OutDim * kO1OutDim * 4u);
                        rec.BeginFrameSlot(1u);
                        std::vector<gpu::PassBatch> passes(2);
                        passes[0].pass_index = 0u;
                        passes[0].rt_va = kO1bSrcVa; passes[0].rt_vas[0] = kO1bSrcVa;
                        passes[0].rt_count = 1u; passes[0].width = 128u; passes[0].height = 64u;
                        passes[0].rt0_fmt = 0xD5u; passes[0].rt_fmts[0] = 0xD5u;
                        passes[0].clear_on_load = true; passes[0].rt_clear_mask = 1u;
                        passes[0].first_draw = 0u; passes[0].draw_count = 1u;
                        passes[1].pass_index = 1u;
                        passes[1].rt_va = kO1OutVa; passes[1].rt_vas[0] = kO1OutVa;
                        passes[1].rt_count = 1u; passes[1].width = kO1OutDim; passes[1].height = kO1OutDim;
                        passes[1].rt0_fmt = 0xD5u; passes[1].rt_fmts[0] = 0xD5u;
                        passes[1].clear_on_load = true; passes[1].rt_clear_mask = 1u;
                        passes[1].first_draw = 1u; passes[1].draw_count = 1u;
                        const uint64_t u0_va = kO1UboPool + 0x1100ull;
                        const uint64_t u1_va = kO1UboPool + 0x1200ull;
                        OUboData ud0{{220.0f / 255.0f, 140.0f / 255.0f, 30.0f / 255.0f, 1.0f}, {0u, 0u, 0u, 0u}};
                        OUboData ud1{{0.5f, 0.5f, 0.0f, 0.0f}, {(1u << 20) | 3u, 0u, 0u, 0u}};
                        std::memcpy(fastmem + u0_va, &ud0, sizeof(ud0));
                        std::memcpy(fastmem + u1_va, &ud1, sizeof(ud1));
                        OFsUboBlock ub0{}, ub1{};
                        auto* cb0 = ub0.Init(u0_va, 0u); auto* cb1 = ub1.Init(u1_va, 1u);
                        std::vector<gpu::DrawPacket> draws(2);
                        draws[0].pass_index = 0u; draws[0].pipeline_id = o1_solid_pid;
                        draws[0].vertex_count = 3u; draws[0].instance_count = 1u; draws[0].topology = 4u;
                        draws[0].vs_gpu_va = kO1VsSolid; draws[0].fs_gpu_va = kO1FsSolid;
                        draws[1].pass_index = 1u; draws[1].pipeline_id = o1_sample_pid;
                        draws[1].vertex_count = 3u; draws[1].instance_count = 1u; draws[1].topology = 4u;
                        draws[1].vs_gpu_va = kO1VsSample; draws[1].fs_gpu_va = kO1FsSample;
                        std::vector<gpu::DrawResources> dres(2);
                        std::memset(static_cast<void*>(dres.data()), 0, dres.size() * sizeof(gpu::DrawResources));
                        dres[0].state = &st_122; dres[0].cbufs = cb0;
                        dres[0].tic_pool_va = kO1TicPool; dres[0].tsc_pool_va = kO1TscPool;
                        dres[1].state = &st_16; dres[1].cbufs = cb1;
                        dres[1].tic_pool_va = kO1TicPool; dres[1].tsc_pool_va = kO1TscPool;
                        std::vector<gpu::GpuCopyPacket> copies(2);
                        copies[0].kind = gpu::GpuCopyKind::Fermi2DBlit; copies[0].before_pass_index = 1u;
                        copies[0].src_rt_fmt = 0xD5u; copies[0].dst_rt_fmt = 0xD5u;
                        copies[0].src_va = kO1bSrcVa; copies[0].dst_va = kO1bDstVa;
                        copies[0].src_w = 128u; copies[0].src_h = 64u;
                        copies[0].dst_w = 128u; copies[0].dst_h = 64u;
                        copies[0].sx1 = 122; copies[0].sy1 = 64; copies[0].dx1 = 122; copies[0].dy1 = 64;
                        copies[0].bpp = 4u;
                        copies[1].kind = gpu::GpuCopyKind::DmaImageToBuffer; copies[1].before_pass_index = 2u;
                        copies[1].dst_linear = 1u; copies[1].src_rt_fmt = 0xD5u;
                        copies[1].src_va = kO1OutVa; copies[1].dst_va = kO1RbVa;
                        copies[1].src_w = kO1OutDim; copies[1].src_h = kO1OutDim;
                        copies[1].dst_w = kO1OutDim; copies[1].dst_h = kO1OutDim;
                        copies[1].sx1 = static_cast<int32_t>(kO1OutDim); copies[1].sy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dx1 = static_cast<int32_t>(kO1OutDim); copies[1].dy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dst_pitch = kO1OutDim * 4u; copies[1].bpp = 4u;
                        rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                                nullptr, translate_span, translate_span_ts, nullptr, &copies);
                        const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                                &dres, nullptr, &copies, nullptr, nullptr);
                        rec.CompleteSlotFence(1u);
                        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull, false);
                        uint32_t px = 0u;
                        std::memcpy(&px, fastmem + kO1RbVa + (8u * kO1OutDim + 8u) * 4u, 4u);
                        f1_r = static_cast<uint8_t>(px & 0xFFu);
                        f1_g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                        f1_b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                        f1_ok = ft.ok && std::abs(static_cast<int>(f1_r) - 220) <= 2 &&
                                std::abs(static_cast<int>(f1_g) - 140) <= 2 &&
                                std::abs(static_cast<int>(f1_b) - 30) <= 2;
                    }

                    // Frame 2: copy kO1bDstVa (GOB-padded 128x64 header) -> kO1bDst2Va and verify
                    // copy-source selection picks the fresh 122x64 slot over the stale Frame-0 128x64 slot.
                    uint8_t f2_r = 0u, f2_g = 0u, f2_b = 0u;
                    bool f2_ok = false;
                    {
                        std::memset(fastmem + kO1RbVa, 0xCC, kO1OutDim * kO1OutDim * 4u);
                        rec.BeginFrameSlot(0u);
                        std::vector<gpu::PassBatch> passes(1);
                        passes[0].pass_index = 0u;
                        passes[0].rt_va = kO1OutVa; passes[0].rt_vas[0] = kO1OutVa;
                        passes[0].rt_count = 1u; passes[0].width = kO1OutDim; passes[0].height = kO1OutDim;
                        passes[0].rt0_fmt = 0xD5u; passes[0].rt_fmts[0] = 0xD5u;
                        passes[0].clear_on_load = true; passes[0].rt_clear_mask = 1u;
                        passes[0].first_draw = 0u; passes[0].draw_count = 1u;
                        const uint64_t u2_va = kO1UboPool + 0x1300ull;
                        OUboData ud2{{0.5f, 0.5f, 0.0f, 0.0f}, {(1u << 20) | 4u, 0u, 0u, 0u}};
                        std::memcpy(fastmem + u2_va, &ud2, sizeof(ud2));
                        OFsUboBlock ub2{}; auto* cb2 = ub2.Init(u2_va, 1u);
                        std::vector<gpu::DrawPacket> draws(1);
                        draws[0].pass_index = 0u; draws[0].pipeline_id = o1_sample_pid;
                        draws[0].vertex_count = 3u; draws[0].instance_count = 1u; draws[0].topology = 4u;
                        draws[0].vs_gpu_va = kO1VsSample; draws[0].fs_gpu_va = kO1FsSample;
                        std::vector<gpu::DrawResources> dres(1);
                        std::memset(static_cast<void*>(dres.data()), 0, sizeof(gpu::DrawResources));
                        dres[0].state = &st_16; dres[0].cbufs = cb2;
                        dres[0].tic_pool_va = kO1TicPool; dres[0].tsc_pool_va = kO1TscPool;
                        std::vector<gpu::GpuCopyPacket> copies(2);
                        copies[0].kind = gpu::GpuCopyKind::Fermi2DBlit; copies[0].before_pass_index = 0u;
                        copies[0].src_rt_fmt = 0xD5u; copies[0].dst_rt_fmt = 0xD5u;
                        copies[0].src_va = kO1bDstVa; copies[0].dst_va = kO1bDst2Va;
                        copies[0].src_w = 128u; copies[0].src_h = 64u;
                        copies[0].dst_w = 128u; copies[0].dst_h = 64u;
                        copies[0].sx1 = 122; copies[0].sy1 = 64; copies[0].dx1 = 122; copies[0].dy1 = 64;
                        copies[0].bpp = 4u;
                        copies[1].kind = gpu::GpuCopyKind::DmaImageToBuffer; copies[1].before_pass_index = 1u;
                        copies[1].dst_linear = 1u; copies[1].src_rt_fmt = 0xD5u;
                        copies[1].src_va = kO1OutVa; copies[1].dst_va = kO1RbVa;
                        copies[1].src_w = kO1OutDim; copies[1].src_h = kO1OutDim;
                        copies[1].dst_w = kO1OutDim; copies[1].dst_h = kO1OutDim;
                        copies[1].sx1 = static_cast<int32_t>(kO1OutDim); copies[1].sy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dx1 = static_cast<int32_t>(kO1OutDim); copies[1].dy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dst_pitch = kO1OutDim * 4u; copies[1].bpp = 4u;
                        rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                                nullptr, translate_span, translate_span_ts, nullptr, &copies);
                        const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                                &dres, nullptr, &copies, nullptr, nullptr);
                        rec.CompleteSlotFence(0u);
                        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull, false);
                        uint32_t px = 0u;
                        std::memcpy(&px, fastmem + kO1RbVa + (8u * kO1OutDim + 8u) * 4u, 4u);
                        f2_r = static_cast<uint8_t>(px & 0xFFu);
                        f2_g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                        f2_b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                        f2_ok = ft.ok && std::abs(static_cast<int>(f2_r) - 220) <= 2 &&
                                std::abs(static_cast<int>(f2_g) - 140) <= 2 &&
                                std::abs(static_cast<int>(f2_b) - 30) <= 2;
                    }
                    if (!f1_ok || !f2_ok) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame O1b pre-existing GOB-padded dst split-brain "
                                     "f1=(%u,%u,%u) f2=(%u,%u,%u) want=(220,140,30)\n",
                                     f1_r, f1_g, f1_b, f2_r, f2_g, f2_b);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame O1b: pre-existing GOB-padded dst + "
                                    "next-frame src recency (f1=%u,%u,%u f2=%u,%u,%u) PASS\n",
                                    f1_r, f1_g, f1_b, f2_r, f2_g, f2_b);
                    }
                }
            }

            // ---- Frame O2: Maxwell SM53 GOB (bit 24 == 0, is_maxwell_sass == true) ----
            {
                constexpr uint64_t kO2TicPool = 0x4B60000ull;
                constexpr uint64_t kO2TscPool = 0x4B61000ull;
                constexpr uint64_t kO2UboPool = 0x4B70000ull;
                constexpr uint64_t kO2BlTex1  = 0x4B80000ull;
                constexpr uint64_t kO2BlTex2  = 0x4B88000ull;
                constexpr uint64_t kO2ParTex  = 0x4B90000ull;
                constexpr uint64_t kO2OutVa   = 0x4BA0000ull;
                constexpr uint64_t kO2RbVa    = 0x4BA4000ull;
                constexpr uint32_t kO2TexW    = 32u;
                constexpr uint32_t kO2TexH    = 16u;
                constexpr uint32_t kO2BhGobs  = 2u; // bh_log2 = 1

                std::memset(fastmem + kO2TicPool, 0, 4096u);
                std::memset(fastmem + kO2TscPool, 0, 4096u);
                std::memset(fastmem + kO2UboPool, 0, 32768u);

                // Linear pattern where Maxwell vs Ampere GOB sector swap turns pixel (5,0) from
                // GREEN (0,240,0) into RED (240,0,0) if deswizzled with wrong GOB sector order.
                std::vector<uint8_t> lin_mw(kO2TexW * kO2TexH * 4u, 0u);
                for (uint32_t y = 0u; y < kO2TexH; ++y) {
                    for (uint32_t x = 0u; x < kO2TexW; ++x) {
                        uint8_t* px = &lin_mw[(y * kO2TexW + x) * 4u];
                        if ((x & 4u) != 0u && (y & 2u) == 0u) {
                            px[0] = 0u; px[1] = 240u; px[2] = 0u; px[3] = 255u;   // GREEN
                        } else if ((x & 4u) == 0u && (y & 2u) != 0u) {
                            px[0] = 240u; px[1] = 0u; px[2] = 0u; px[3] = 255u;   // RED
                        } else {
                            px[0] = 20u; px[1] = 40u; px[2] = 220u; px[3] = 255u; // BLUE
                        }
                    }
                }
                const size_t swiz_sz = gpu::BlockLinearSize(kO2TexW, kO2TexH, 4u, kO2BhGobs);
                std::vector<uint8_t> swiz_mw(swiz_sz, 0u);
                gpu::SwizzleBlockLinear(swiz_mw.data(), lin_mw.data(), kO2TexW, kO2TexH, 4u,
                                        kO2BhGobs, /*maxwell_gob=*/true);
                std::memcpy(fastmem + kO2BlTex1, swiz_mw.data(), swiz_sz);
                std::memcpy(fastmem + kO2BlTex2, swiz_mw.data(), swiz_sz);
                std::memcpy(fastmem + kO2ParTex, swiz_mw.data(), swiz_sz);

                write_rgba8_2d_tic(kO2TicPool, 41u, kO2BlTex1, kO2TexW, kO2TexH, 1u);
                write_rgba8_2d_tic(kO2TicPool, 42u, kO2BlTex2, kO2TexW, kO2TexH, 1u);
                write_rgba8_2d_tic(kO2TicPool,  5u, kO2ParTex, kO2TexW, kO2TexH, 1u);
                write_nearest_tsc(kO2TscPool, 1u);

                const uint32_t swiz_rgba = (2u << 0) | (3u << 3) | (4u << 6) | (5u << 9);
                const uint64_t vkey_amp =
                    (static_cast<uint64_t>(0x08u) & 0x7Full) |
                    ((static_cast<uint64_t>(2u) & 7ull) << 7) |
                    (0ull << 10) |
                    ((static_cast<uint64_t>(1u) & 0xFull) << 11) |
                    ((static_cast<uint64_t>(swiz_rgba) & 0xFFFull) << 16) |
                    ((static_cast<uint64_t>(1u) & 0xFFFFull) << 28);
                const uint64_t vkey_mw = vkey_amp | (1ull << 52);

                // Part 1: Bindless TIC/TSC heap with is_maxwell_gob=true + false->true mode flip.
                struct O2BlUploadCtx {
                    gpu::VkContext* vk = nullptr;
                    VkCommandPool pool = VK_NULL_HANDLE;
                    VkCommandBuffer cb = VK_NULL_HANDLE;
                    VkFence fence = VK_NULL_HANDLE;
                    bool open = false;
                } o2_up{&vk};
                {
                    VkCommandPoolCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                    cpci.queueFamilyIndex = vk.graphics_queue_family;
                    vk.CreateCommandPool(vk.device, &cpci, nullptr, &o2_up.pool);
                    VkCommandBufferAllocateInfo cbai{};
                    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                    cbai.commandPool = o2_up.pool;
                    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                    cbai.commandBufferCount = 1u;
                    vk.AllocateCommandBuffers(vk.device, &cbai, &o2_up.cb);
                    VkFenceCreateInfo fci{};
                    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                    vk.CreateFence(vk.device, &fci, nullptr, &o2_up.fence);
                }
                auto o2_ensure_cb = [](void* u) -> VkCommandBuffer {
                    auto* c = static_cast<O2BlUploadCtx*>(u);
                    if (!c->open) {
                        c->vk->BeginOneShot(c->pool, c->cb);
                        c->open = true;
                    }
                    return c->cb;
                };
                auto o2_flush_cb = [](void* u) {
                    auto* c = static_cast<O2BlUploadCtx*>(u);
                    if (!c->open) return;
                    c->vk->EndCommandBuffer(c->cb);
                    c->vk->ResetFence(c->fence);
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1u;
                    si.pCommandBuffers = &c->cb;
                    c->vk->QueueSubmit(c->vk->graphics_queue, 1u, &si, c->fence);
                    c->vk->WaitFence(c->fence);
                    c->open = false;
                };
                gpu::BindlessDemand d_p1{};
                d_p1.Begin();
                const uint32_t h41 = 41u | (1u << 20);
                d_p1.Include(reinterpret_cast<const uint8_t*>(&h41), sizeof(h41));
                rec.TestSyncBindlessTicTscHeap(kO2TicPool, kO2TscPool, fastmem, translate_span, translate_va,
                                               nullptr, o2_ensure_cb, o2_flush_cb, &o2_up, 1u, &d_p1,
                                               /*is_maxwell_gob=*/true);
                o2_flush_cb(&o2_up);
                const bool p1_act41 = rec.TestBindlessTicActive(41u);
                const bool p1_hit_mw = (rec.TestTexCache().Find(kO2BlTex1, kO2TexW, kO2TexH, vkey_mw) != nullptr);
                const bool p1_miss_amp = (rec.TestTexCache().Find(kO2BlTex1, kO2TexW, kO2TexH, vkey_amp) == nullptr);

                // Mode-flip test (false -> true on same TIC pool) + poison kO2ParTex under bit 52 = 0 for Part 2.
                gpu::BindlessDemand d_poison{};
                d_poison.Begin();
                const uint32_t h_poison[2] = {42u | (1u << 20), 5u | (1u << 20)};
                d_poison.Include(reinterpret_cast<const uint8_t*>(h_poison), sizeof(h_poison));
                rec.TestSyncBindlessTicTscHeap(kO2TicPool, kO2TscPool, fastmem, translate_span, translate_va,
                                               nullptr, o2_ensure_cb, o2_flush_cb, &o2_up, 2u, &d_poison,
                                               /*is_maxwell_gob=*/false);
                o2_flush_cb(&o2_up);
                const bool p1_poison_ok =
                    (rec.TestTexCache().Find(kO2BlTex2, kO2TexW, kO2TexH, vkey_amp) != nullptr) &&
                    (rec.TestTexCache().Find(kO2BlTex2, kO2TexW, kO2TexH, vkey_mw) == nullptr) &&
                    (rec.TestTexCache().Find(kO2ParTex, kO2TexW, kO2TexH, vkey_amp) != nullptr) &&
                    (rec.TestTexCache().Find(kO2ParTex, kO2TexW, kO2TexH, vkey_mw) == nullptr);

                gpu::BindlessDemand d_flip{};
                d_flip.Begin();
                const uint32_t h42 = 42u | (1u << 20);
                d_flip.Include(reinterpret_cast<const uint8_t*>(&h42), sizeof(h42));
                rec.TestSyncBindlessTicTscHeap(kO2TicPool, kO2TscPool, fastmem, translate_span, translate_va,
                                               nullptr, o2_ensure_cb, o2_flush_cb, &o2_up, 3u, &d_flip,
                                               /*is_maxwell_gob=*/true);
                o2_flush_cb(&o2_up);
                const bool p1_flip_ok =
                    rec.TestBindlessTicActive(42u) &&
                    (rec.TestTexCache().Find(kO2BlTex2, kO2TexW, kO2TexH, vkey_mw) != nullptr);

                vk.DestroyFence(vk.device, o2_up.fence, nullptr);
                vk.DestroyCommandPool(vk.device, o2_up.pool, nullptr);

                // Part 2: Parallel RunWorkerResolveTextures (n = 64 draws, used_parallel_tex = true)
                // with dr.is_maxwell_sass = true, tic[2] bit 24 = 0, and poisoned bit 52 = 0 entry in tex_cache_.
                constexpr uint32_t kO2Draws = 64u;
                constexpr uint32_t kO2OutW  = kO2Draws;
                constexpr uint32_t kO2OutH  = 16u;
                std::vector<gpu::DrawRenderState> o2_states(kO2Draws);
                std::vector<OFsUboBlock> o2_ubos(kO2Draws);
                for (uint32_t di = 0u; di < kO2Draws; ++di) {
                    o2_states[di] = make_o_state(di, 0u, 1u, kO2OutH);
                    const uint64_t uva = kO2UboPool + static_cast<uint64_t>(di) * 256ull;
                    OUboData ud{{5.5f / static_cast<float>(kO2TexW), 0.5f / static_cast<float>(kO2TexH), 0.0f, 0.0f},
                                {(1u << 20) | 5u, 0u, 0u, 0u}};
                    std::memcpy(fastmem + uva, &ud, sizeof(ud));
                    o2_ubos[di].Init(uva, di);
                }

                bool p2_ok = true;
                uint32_t p2_f2_serial = UINT32_MAX;
                uint32_t p2_bad_px = 0u;
                uint8_t p2_sample_r = 0u, p2_sample_g = 0u, p2_sample_b = 0u;
                {
                    std::memset(fastmem + kO2RbVa, 0xCC, kO2OutW * kO2OutH * 4u);
                    rec.BeginFrameSlot(0u);
                    std::vector<gpu::PassBatch> passes(1);
                    passes[0].pass_index = 0u;
                    passes[0].rt_va = kO2OutVa;
                    passes[0].rt_vas[0] = kO2OutVa;
                    passes[0].rt_count = 1u;
                    passes[0].width = kO2OutW;
                    passes[0].height = kO2OutH;
                    passes[0].rt0_fmt = 0xD5u;
                    passes[0].rt_fmts[0] = 0xD5u;
                    passes[0].clear_on_load = true;
                    passes[0].rt_clear_mask = 1u;
                    passes[0].first_draw = 0u;
                    passes[0].draw_count = kO2Draws;

                    std::vector<gpu::DrawPacket> draws(kO2Draws);
                    std::vector<gpu::DrawResources> dres(kO2Draws);
                    std::memset(static_cast<void*>(dres.data()), 0, dres.size() * sizeof(gpu::DrawResources));
                    for (uint32_t di = 0u; di < kO2Draws; ++di) {
                        draws[di].pass_index = 0u;
                        draws[di].pipeline_id = o1_sample_pid;
                        draws[di].vertex_count = 3u;
                        draws[di].instance_count = 1u;
                        draws[di].topology = 4u;
                        draws[di].vs_gpu_va = kO1VsSample;
                        draws[di].fs_gpu_va = kO1FsSample;
                        dres[di].state = &o2_states[di];
                        dres[di].cbufs = reinterpret_cast<gpu::DrawCbufBlock*>(o2_ubos[di].mem);
                        dres[di].tic_pool_va = kO2TicPool;
                        dres[di].tsc_pool_va = kO2TscPool;
                        dres[di].is_maxwell_sass = true;
                    }

                    std::vector<gpu::GpuCopyPacket> copies(1);
                    copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
                    copies[0].before_pass_index = 1u;
                    copies[0].dst_linear = 1u;
                    copies[0].src_rt_fmt = 0xD5u;
                    copies[0].src_va = kO2OutVa;
                    copies[0].dst_va = kO2RbVa;
                    copies[0].src_w = kO2OutW; copies[0].src_h = kO2OutH;
                    copies[0].dst_w = kO2OutW; copies[0].dst_h = kO2OutH;
                    copies[0].sx1 = static_cast<int32_t>(kO2OutW); copies[0].sy1 = static_cast<int32_t>(kO2OutH);
                    copies[0].dx1 = static_cast<int32_t>(kO2OutW); copies[0].dy1 = static_cast<int32_t>(kO2OutH);
                    copies[0].dst_pitch = kO2OutW * 4u;
                    copies[0].bpp = 4u;

                    // Resolve #1: only poisoned bit 52 = 0 exists -> parallel worker MUST miss it
                    // and fall back to serial, which uploads Maxwell GOB bit 52 = 1 at cur_tex_f.
                    rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                            nullptr, translate_span, translate_span_ts, nullptr, &copies);
                    const bool uploaded_mw =
                        (rec.TestTexCache().Find(kO2ParTex, kO2TexW, kO2TexH, vkey_mw) != nullptr);
                    // Resolve #2 (same gpu_submit_seq_ -> created_frame == cur_tex_f): BOTH bit 52 = 0
                    // (poisoned RED) and bit 52 = 1 (Maxwell GREEN) live in tex_cache_; parallel worker
                    // MUST hit bit 52 = 1 directly with serial_draws == 0 and render GREEN on all 64 draws!
                    rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                            nullptr, translate_span, translate_span_ts, nullptr, &copies);
                    p2_f2_serial = rec.LastResolveTiming().serial_draws;
                    const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                            &dres, nullptr, &copies, nullptr, nullptr);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                           translate_span_ts, false, 0.0, 0ull, false);
                    uint32_t bad_cnt = 0u;
                    for (uint32_t x = 0u; x < kO2Draws; ++x) {
                        uint32_t px = 0u;
                        std::memcpy(&px, fastmem + kO2RbVa + (8u * kO2OutW + x) * 4u, 4u);
                        const uint8_t r = static_cast<uint8_t>(px & 0xFFu);
                        const uint8_t g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                        const uint8_t b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                        if (x == 0u) { p2_sample_r = r; p2_sample_g = g; p2_sample_b = b; }
                        if (r > 4u || std::abs(static_cast<int>(g) - 240) > 4 || b > 4u) ++bad_cnt;
                    }
                    if (!ft.ok || !uploaded_mw || bad_cnt != 0u || p2_f2_serial != 0u) {
                        p2_ok = false;
                        p2_bad_px = bad_cnt;
                    }
                }
                const bool o2_ok = p1_act41 && p1_hit_mw && p1_miss_amp && p1_poison_ok && p1_flip_ok && p2_ok;
                if (!o2_ok) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame O2 p1=(act=%d hit_mw=%d miss_amp=%d poison=%d flip=%d) "
                                 "p2=(ok=%d bad_px=%u f2_serial=%u px0=%u,%u,%u)\n",
                                 p1_act41 ? 1 : 0, p1_hit_mw ? 1 : 0, p1_miss_amp ? 1 : 0,
                                 p1_poison_ok ? 1 : 0, p1_flip_ok ? 1 : 0,
                                 p2_ok ? 1 : 0, p2_bad_px, p2_f2_serial,
                                 p2_sample_r, p2_sample_g, p2_sample_b);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame O2: Maxwell SM53 GOB bindless + mode-flip + "
                                "64-draw parallel resolve (f2_serial=%u px=%u,%u,%u) PASS\n",
                                p2_f2_serial, p2_sample_r, p2_sample_g, p2_sample_b);
                }
            }
    // - Frame O3: Switch 2 native-order R8 texture with hinted TIC (tic[2] bit 24 == 1)
    //   samples exact bytes when marked via MarkNativeOrderRanges, and a Maxwell-GOB-swizzled
    //   texture at the same VA samples exact bytes after ClearNativeOrderRanges.
    if (o1_sample_pid != 0u) {
        constexpr uint64_t kO3TexVa  = 0x20B0000ull;
        constexpr uint64_t kO3TicVa  = 0x20B8000ull;
        constexpr uint64_t kO3TscVa  = 0x20B9000ull;
        constexpr uint64_t kO3UboVa  = 0x20BA000ull;
        constexpr uint64_t kO3OutVa  = 0x20BC000ull;
        constexpr uint64_t kO3RbVa   = 0x20C0000ull;
        constexpr uint32_t kO3W = 64u, kO3H = 8u;
        constexpr uint32_t kO3Bytes = kO3W * kO3H; // 512 bytes (1 GOB, bh=1)

        std::vector<uint8_t> lin_o3(kO3Bytes, 0u);
        for (uint32_t y = 0u; y < kO3H; ++y) {
            for (uint32_t x = 0u; x < kO3W; ++x) {
                lin_o3[y * kO3W + x] = static_cast<uint8_t>((x * 3u + y * 29u + 17u) & 0xFFu);
            }
        }
        std::vector<uint8_t> swiz_sw2(kO3Bytes, 0u);
        std::vector<uint8_t> swiz_mw(kO3Bytes, 0u);
        gpu::SwizzleBlockLinear(swiz_sw2.data(), lin_o3.data(), kO3W, kO3H, 1u, 1u, /*maxwell_gob=*/false);
        gpu::SwizzleBlockLinear(swiz_mw.data(),  lin_o3.data(), kO3W, kO3H, 1u, 1u, /*maxwell_gob=*/true);

        // Write hinted R8 2D TIC (tic_fmt=0x1D R8, comp_type=2 UNORM, swizzle R=2,G=2,B=2,A=1, bit 24 = 1).
        uint32_t tic_o3[8]{};
        tic_o3[0] = 0x1Du | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
                    (2u << 19) | (2u << 22) | (2u << 25) | (1u << 28);
        tic_o3[1] = static_cast<uint32_t>(kO3TexVa & 0xFFFFFFFFull);
        tic_o3[2] = static_cast<uint32_t>((kO3TexVa >> 32) & 0xFFFFu) | (3u << 21) | (1u << 24);
        tic_o3[3] = 0u; // bh_log2 = 0 -> bh = 1
        tic_o3[4] = (kO3W - 1u) | (1u << 23);
        tic_o3[5] = (kO3H - 1u);
        std::memset(fastmem + kO3TicVa, 0, 256u);
        std::memcpy(fastmem + kO3TicVa + 7u * 32u, tic_o3, sizeof(tic_o3));

        uint32_t tsc_o3[8]{};
        tsc_o3[0] = (2u << 0) | (2u << 3) | (2u << 6);
        tsc_o3[1] = (1u << 0) | (1u << 4);
        std::memset(fastmem + kO3TscVa, 0, 256u);
        std::memcpy(fastmem + kO3TscVa + 1u * 32u, tsc_o3, sizeof(tsc_o3));

        auto sample_o3_px = [&](uint32_t px_x, uint32_t px_y, uint8_t* out_r) -> bool {
            struct O3Ubo { float uv[4]; uint32_t h[4]; } ud{
                {(static_cast<float>(px_x) + 0.5f) / static_cast<float>(kO3W),
                 (static_cast<float>(px_y) + 0.5f) / static_cast<float>(kO3H), 0.0f, 0.0f},
                {(1u << 20) | 7u, 0u, 0u, 0u}
            };
            std::memcpy(fastmem + kO3UboVa, &ud, sizeof(ud));
            OFsUboBlock ublk{};
            ublk.Init(kO3UboVa, 0u);
            gpu::DrawRenderState st = make_o_state(0u, 0u, 16u, 16u);
            std::memset(fastmem + kO3RbVa, 0, 16u * 16u * 4u);
            rec.BeginFrameSlot(0u);
            std::vector<gpu::PassBatch> passes(1);
            passes[0].pass_index = 0u;
            passes[0].rt_va = kO3OutVa;
            passes[0].rt_vas[0] = kO3OutVa;
            passes[0].rt_count = 1u;
            passes[0].width = 16u;
            passes[0].height = 16u;
            passes[0].rt0_fmt = 0xD5u;
            passes[0].rt_fmts[0] = 0xD5u;
            passes[0].clear_on_load = true;
            passes[0].rt_clear_mask = 1u;
            passes[0].first_draw = 0u;
            passes[0].draw_count = 1u;
            std::vector<gpu::DrawPacket> draws(1);
            draws[0].pass_index = 0u;
            draws[0].pipeline_id = o1_sample_pid;
            draws[0].vertex_count = 3u;
            draws[0].instance_count = 1u;
            draws[0].topology = 4u;
            draws[0].vs_gpu_va = kO1VsSample;
            draws[0].fs_gpu_va = kO1FsSample;
            std::vector<gpu::DrawResources> dres(1);
            std::memset(static_cast<void*>(dres.data()), 0, sizeof(gpu::DrawResources));
            dres[0].state = &st;
            dres[0].cbufs = reinterpret_cast<gpu::DrawCbufBlock*>(ublk.mem);
            dres[0].tic_pool_va = kO3TicVa;
            dres[0].tsc_pool_va = kO3TscVa;
            dres[0].is_maxwell_sass = false;
            std::vector<gpu::GpuCopyPacket> copies(1);
            copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
            copies[0].before_pass_index = 1u;
            copies[0].dst_linear = 1u;
            copies[0].src_rt_fmt = 0xD5u;
            copies[0].src_va = kO3OutVa;
            copies[0].dst_va = kO3RbVa;
            copies[0].src_w = 16u; copies[0].src_h = 16u;
            copies[0].dst_w = 16u; copies[0].dst_h = 16u;
            copies[0].sx1 = 16; copies[0].sy1 = 16;
            copies[0].dx1 = 16; copies[0].dy1 = 16;
            copies[0].dst_pitch = 16u * 4u;
            copies[0].bpp = 4u;
            rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                    nullptr, translate_span, translate_span_ts, nullptr, &copies);
            const auto ft = rec.RenderFrameParallel(passes, draws, 1u, nullptr, false,
                                                    &dres, nullptr, &copies, nullptr, nullptr);
            rec.CompleteSlotFence(0u);
            rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 0ull, false);
            if (!ft.ok) return false;
            *out_r = fastmem[kO3RbVa + (8u * 16u + 8u) * 4u];
            return true;
        };

        // Pick a coordinate whose intra-GOB offset differs between Maxwell and Switch 2 (bits 5 != 6).
        // For x=16, y=0: Maxwell off = (16<<1)=32 (0x20, bit5=1,bit6=0); Switch 2 off = 64 (0x40).
        constexpr uint32_t kTestX = 16u, kTestY = 0u;
        const uint8_t exp_val = lin_o3[kTestY * kO3W + kTestX];
        const std::pair<uint64_t, uint64_t> o3_range[1] = {{kO3TexVa, kO3Bytes}};
        uint8_t got_sw2 = 0u, got_mw = 0u;

        // Pass 1: Switch 2 native-order bytes + hinted TIC (bit 24 = 1) + MarkNativeOrderRanges.
        std::memcpy(fastmem + kO3TexVa, swiz_sw2.data(), kO3Bytes);
        rec.InvalidateTextureRanges(o3_range, 1u);
        rec.MarkNativeOrderRanges(o3_range, 1u);
        const bool o3_p1 = sample_o3_px(kTestX, kTestY, &got_sw2);

        // Pass 2: InvalidateTextureRanges clears native-order -> Maxwell-GOB bytes + hinted TIC.
        std::memcpy(fastmem + kO3TexVa, swiz_mw.data(), kO3Bytes);
        rec.InvalidateTextureRanges(o3_range, 1u);
        const bool o3_p2 = sample_o3_px(kTestX, kTestY, &got_mw);

        const bool o3_ok = o3_p1 && o3_p2 &&
                           std::abs(static_cast<int>(got_sw2) - static_cast<int>(exp_val)) <= 2 &&
                           std::abs(static_cast<int>(got_mw)  - static_cast<int>(exp_val)) <= 2;
        if (!o3_ok) {
            std::fprintf(stderr,
                         "vk-self-test FAIL: Frame O3 hinted-TIC native-order R8 "
                         "(p1=%d p2=%d exp=%u got_sw2=%u got_mw=%u)\n",
                         o3_p1 ? 1 : 0, o3_p2 ? 1 : 0, exp_val, got_sw2, got_mw);
            ++errs;
        } else {
            std::printf("vk-self-test: Frame O3: hinted-TIC (bit24=1) native-order R8 + "
                        "Maxwell-GOB fallback (exp=%u sw2=%u mw=%u) PASS\n",
                        exp_val, got_sw2, got_mw);
        }
    }

        }
    }

    // Sub-test 10: Incompatible-format RT alias prior-submit grace + multi-frame replay CPU SSBO patches.
    {
        // 10a: Incompatible-format RT slot rendered on submit N must survive cache hit on submit N+1
        // and be unlinked on submit N+2.
        constexpr uint64_t kAliasVa = 0x8199000000ull;
        auto run_rt_pass = [&](uint32_t slot_idx, uint32_t w, uint32_t h, uint8_t rt_fmt) {
            rec.BeginFrameSlot(slot_idx);
            gpu::PassBatch p{};
            p.rt_va = kAliasVa;
            p.rt_vas[0] = kAliasVa;
            p.width = w;
            p.height = h;
            p.rt_count = 1u;
            p.rt_depth = 1u;
            p.rt0_fmt = rt_fmt;
            p.rt_fmts[0] = rt_fmt;
            p.clear_on_load = true;
            p.rt_clear_mask = 1u;
            std::vector<gpu::PassBatch> passes{p};
            std::vector<gpu::DrawPacket> draws{};
            std::vector<gpu::DrawResources> dres{};
            rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr, nullptr, translate_span);
            rec.RenderFrameParallel(passes, draws, 0u, nullptr, false, &dres, nullptr, nullptr, nullptr, nullptr);
        };
        run_rt_pass(0u, 480u, 270u, 0xE0u); // creates B10G11R11_UFLOAT slot A
        run_rt_pass(1u, 960u, 540u, 0xF3u); // creates R8_UNORM slot B (last_render_frame = submit N)
        const uint32_t cnt_after_create = rec.TestCountLiveRtSlotsForVa(kAliasVa);
        run_rt_pass(0u, 480u, 270u, 0xE0u); // submit N+1: cache hit on slot A -> slot B MUST survive
        const uint32_t cnt_prev_submit = rec.TestCountLiveRtSlotsForVa(kAliasVa);
        run_rt_pass(1u, 480u, 270u, 0xE0u); // submit N+2: cache hit on slot A -> slot B MUST unlink
        const uint32_t cnt_after_grace = rec.TestCountLiveRtSlotsForVa(kAliasVa);

        // 10b: Multi-frame kStorageCpuPatch reset updates both ssbo_pool_ and shadow/gpu/flags.
        constexpr uint64_t kPatchVa = 0x3500000ull;
        constexpr uint32_t kPatchSz = 256u;
        const uint64_t patch_hva = rec.TestEnsureGwSsbo(fastmem, kPatchVa, kPatchSz,
                                                        translate_va, nullptr, translate_span);
        bool patch_ok = false;
        if (patch_hva != 0ull) {
            rec.TestSeedGwSsboGpuWord(kPatchVa, 4u, 0x3F800000u);
            rec.TestSeedGwSsboGpuWord(kPatchVa, 5u, 0x40000000u);
            gpu::MframeData pmf{};
            auto add_zero_patch = [&](uint64_t gva, uint64_t info_off) {
                gpu::MframeData::SsboPatch sp{};
                sp.gpu_va = gva;
                sp.info.offset = info_off;
                sp.flags = gpu::kStorageCpuPatch;
                sp.data.assign(4u, 0u);
                pmf.ssbo_patches.push_back(std::move(sp));
            };
            // Word 4 uses VA fallback (info.offset = 0); word 5 uses explicit offset match.
            const size_t patch_off = rec.TestGetSsboHostOff(kPatchVa);
            add_zero_patch(kPatchVa + 16u, 0ull);
            add_zero_patch(kPatchVa + 20u, (patch_off != SIZE_MAX) ? (patch_off + 20u) : 0ull);
            const uint32_t applied = rec.ApplyReplayCpuSsboPatches(pmf);
            uint32_t sh4 = 1u, gw4 = 1u, sh5 = 1u, gw5 = 1u;
            uint8_t fl4 = 0xFFu, fl5 = 0xFFu;
            const bool got4 = rec.TestGetSsboWordShadow(kPatchVa, 4u, &sh4, &gw4, &fl4);
            const bool got5 = rec.TestGetSsboWordShadow(kPatchVa, 5u, &sh5, &gw5, &fl5);
            patch_ok = (applied == 2u) && got4 && got5 &&
                       rec.TestReadSsboPoolU32(patch_hva + 16u) == 0u &&
                       rec.TestReadSsboPoolU32(patch_hva + 20u) == 0u &&
                       sh4 == 0u && gw4 == 0u && fl4 == 0u &&
                       sh5 == 0u && gw5 == 0u && fl5 == 0u;
        }
        // 10c: Large (>512 KiB, UsesLargeShadow()) gpu_written SSBO Page 0 created during
        // PreSync/SyncGpuWrittenEntry and Page 1 materialized on frame F then pre-synced on F+1
        // must record created_frame, mark live GPU words kSsboWordGpuWrote, and MUST NOT
        // zero-clobber GPU-written words when guest RAM is zero and dirty-page tracking is unavailable.
        constexpr uint64_t kLargePage0Va = 0x3600000ull;
        constexpr uint32_t kLargePage0Sz = 600u * 1024u;
        constexpr uint32_t kSeedWord = 16u;
        constexpr uint32_t kSeedPage1Word = 1024u + 16u;
        constexpr uint32_t kSeedVal = 0x12345678u;
        std::memset(fastmem + kLargePage0Va, 0, kLargePage0Sz);
        const uint64_t large_p0_hva = rec.TestEnsureGwSsbo(fastmem, kLargePage0Va, kLargePage0Sz,
                                                           translate_va, nullptr, translate_span, true);
        bool large_p0_ok = false;
        bool large_p1_cross_ok = false;
        if (large_p0_hva != 0ull) {
            rec.TestSeedGwSsboGpuWord(kLargePage0Va, kSeedWord, kSeedVal);
            rec.TestSeedGwSsboGpuWord(kLargePage0Va, kSeedPage1Word, kSeedVal ^ 0x55AAu);
            uint32_t pool_par = 0u, cf_par = 0u, pool_ser = 0u, cf_ser = 0u;
            bool zpatch_par = true, zpatch_ser = true;
            const bool ran_par = rec.TestPreSyncGuardedLargePage0(
                kLargePage0Va, kSeedWord, fastmem, translate_va, nullptr, translate_span,
                translate_span_ts, &pool_par, &zpatch_par, &cf_par);
            const bool ran_ser = rec.TestPreSyncGuardedLargePage0(
                kLargePage0Va, kSeedWord, fastmem, translate_va, nullptr, translate_span,
                nullptr, &pool_ser, &zpatch_ser, &cf_ser);
            large_p0_ok = ran_par && ran_ser &&
                          cf_par != 0u && cf_ser != 0u &&
                          !zpatch_par && !zpatch_ser &&
                          pool_par == kSeedVal && pool_ser == kSeedVal;
            uint32_t pool_p1 = 0u;
            bool zpatch_p1 = true;
            uint8_t sflag_p1 = 0u;
            const bool ran_p1 = rec.TestPreSyncGuardedLargeCrossFramePage(
                kLargePage0Va, kSeedPage1Word, fastmem, translate_va, nullptr, translate_span,
                translate_span_ts, &pool_p1, &zpatch_p1, &sflag_p1);
            large_p1_cross_ok = ran_p1 && !zpatch_p1 &&
                                pool_p1 == (kSeedVal ^ 0x55AAu) &&
                                (sflag_p1 & 1u) != 0u;
        }
        const bool alias_ok = (cnt_after_create == 2u) && (cnt_prev_submit == 2u) && (cnt_after_grace == 1u);
        if (!alias_ok || !patch_ok || !large_p0_ok || !large_p1_cross_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: rt_alias(%u,%u,%u) ok=%d patch_ok=%d large_p0_ok=%d large_p1_cross_ok=%d\n",
                         cnt_after_create, cnt_prev_submit, cnt_after_grace,
                         alias_ok ? 1 : 0, patch_ok ? 1 : 0, large_p0_ok ? 1 : 0, large_p1_cross_ok ? 1 : 0);
            ++errs;
        } else {
            std::printf("vk-self-test: RT alias prior-submit grace + replay CPU SSBO patch reset + large Page0/Page1 cross-frame guard PASS\n");
        }
    }

    // Sub-test 11: gpu_only_ sparse DeviceBumpBuffer fragmented-DM radv_reserve guard & ResidentPrefixBytes.
    {
        gpu::DeviceBumpBuffer mesh_test_arena;
        const bool init_ok = mesh_test_arena.Init(
            &vk, 32ull << 20,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            /*demand_sparse=*/true, /*gpu_only=*/true);
        if (!init_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: mesh_test_arena.Init failed\n");
            ++errs;
        } else if (mesh_test_arena.IsSparse()) {
            uint64_t old_free = 0, old_largest = 0;
            const bool had_old = platform::GetCachedDmStats(&old_free, &old_largest);
            // Case A: fragmented DM (largest = 10 MiB < 16 MiB) with ample free (445 MiB) MUST allow commit.
            platform::UpdateCachedDmStats(13120ull << 20, 445ull << 20, 10ull << 20);
            const bool frag_ok = mesh_test_arena.EnsureRangeCommitted(0u, 8ull << 20) &&
                                 mesh_test_arena.ResidentPrefixBytes() >= (8ull << 20);
            // Case B: free below 224 MiB reserve floor MUST roll back and preserve resident prefix.
            platform::UpdateCachedDmStats(13120ull << 20, 180ull << 20, 64ull << 20);
            const bool low_free_blocked = !mesh_test_arena.EnsureRangeCommitted(8ull << 20, 4ull << 20) &&
                                          mesh_test_arena.ResidentPrefixBytes() == (8ull << 20);
            // Case C: contiguous free below 4 MiB critical floor MUST roll back.
            platform::UpdateCachedDmStats(13120ull << 20, 445ull << 20, 2ull << 20);
            const bool crit_frag_blocked = !mesh_test_arena.EnsureRangeCommitted(8ull << 20, 4ull << 20) &&
                                           mesh_test_arena.ResidentPrefixBytes() == (8ull << 20);
            if (had_old) {
                platform::UpdateCachedDmStats(13120ull << 20, old_free, old_largest);
            } else {
                platform::UpdateCachedDmStats(12ull << 30, 12ull << 30, 12ull << 30);
            }
            if (!frag_ok || !low_free_blocked || !crit_frag_blocked) {
                std::fprintf(stderr, "vk-self-test FAIL: sparse mesh radv_reserve frag=%d low_free=%d crit_frag=%d\n",
                             frag_ok ? 1 : 0, low_free_blocked ? 1 : 0, crit_frag_blocked ? 1 : 0);
                ++errs;
            } else {
                std::printf("vk-self-test: gpu_only sparse fragmented-DM reserve guard + ResidentPrefixBytes PASS\n");
            }
        } else {
            std::printf("vk-self-test: gpu_only sparse test skipped (non-sparse device)\n");
        }
        mesh_test_arena.Shutdown();
    }

    // Sub-test 12: GPU-written SSBO capture/restore (small, >512 KiB large, cpu_no_access)
    // preserves live GPU exposure/history buffers across 6 consecutive frames without
    // clobbering from non-zero guest CPU RAM, while still syncing genuine CPU writes.
    {
        constexpr uint64_t kSmallVa = 0x3800000ull;
        constexpr uint32_t kSmallSz = 4096u;
        constexpr uint64_t kLargeVa = 0x3900000ull;
        constexpr uint32_t kLargeSz = 600u * 1024u;
        constexpr uint64_t kNoAccVa = 0x3B00000ull;
        constexpr uint32_t kNoAccSz = 4096u;
        constexpr uint32_t kSmallCpuInit = 0x3F800000u; // 1.0f
        constexpr uint32_t kSmallGpuVal = 0x3E4CCCCDu;  // 0.2f exposure
        constexpr uint32_t kSmallCpuNew = 0x3F000000u;  // 0.5f
        constexpr uint32_t kLargeCpuInit = 0xDEAD0001u;
        constexpr uint32_t kLargeGpuVal0 = 0xCAFEBABEu;
        constexpr uint32_t kLargeGpuVal1 = 0xCAFE1234u;
        constexpr uint32_t kLargeCpuNew = 0xBEEF0002u;
        constexpr uint32_t kNoAccCpuInit = 0x11112222u;
        constexpr uint32_t kNoAccGpuVal = 0x13579BDFu;
        constexpr uint32_t kNoAccCpuNew = 0x99998888u;
        auto fill_u32 = [&](uint64_t gva, uint32_t bytes, uint32_t val) {
            for (uint32_t o = 0u; o < bytes; o += 4u) std::memcpy(fastmem + gva + o, &val, 4u);
        };
        fill_u32(kSmallVa, kSmallSz, kSmallCpuInit);
        fill_u32(kLargeVa, kLargeSz, kLargeCpuInit);
        fill_u32(kNoAccVa, kNoAccSz, kNoAccCpuInit);

        rec.ResetReplayState(fastmem, translate_va, nullptr);
        const uint64_t s_hva = rec.TestEnsureGwSsbo(fastmem, kSmallVa, kSmallSz, translate_va, nullptr, translate_span, true);
        const uint64_t l_hva = rec.TestEnsureGwSsbo(fastmem, kLargeVa, kLargeSz, translate_va, nullptr, translate_span, true);
        const uint64_t n_hva = rec.TestEnsureGwSsbo(fastmem, kNoAccVa, kNoAccSz, translate_va, nullptr, translate_span, true);
        bool ok12 = (s_hva != 0ull && l_hva != 0ull && n_hva != 0ull);
        if (ok12) {
            rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, kSmallGpuVal);
            rec.TestSeedGwSsboGpuWord(kLargeVa, 0u, kLargeGpuVal0);
            rec.TestSeedGwSsboGpuWord(kLargeVa, 1024u + 4u, kLargeGpuVal1);
            rec.TestSeedGwSsboGpuWord(kNoAccVa, 0u, kNoAccGpuVal);
            rec.TestSetSsboCpuNoAccess(kNoAccVa, true);

            std::vector<gpu::PassBatch> empty_passes;
            std::vector<gpu::DrawPacket> empty_draws;
            std::vector<gpu::DrawResources> empty_dres;
            gpu::MframeCaptureInput cap_in{};
            cap_in.extended = true;
            cap_in.had_midframe_flush = true;
            cap_in.frame_num = 42u;
            cap_in.fastmem_base = fastmem;
            cap_in.passes = &empty_passes;
            cap_in.draws = &empty_draws;
            cap_in.draw_res = &empty_dres;
            cap_in.translate_span = translate_span;
            cap_in.translate_user = nullptr;
            rec.CollectCaptureInputs(cap_in);

            gpu::MframeStream stream;
            ok12 = stream.Begin(cap_in) && stream.SaveCore(cap_in) && stream.Finish();
            gpu::MframeData loaded{};
            if (ok12) {
                std::vector<uint8_t> blob;
                for (const auto& ch : stream.TakeChunks()) blob.insert(blob.end(), ch.begin(), ch.end());
                ok12 = gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &loaded) &&
                       loaded.had_midframe_flush && loaded.hdr.flags == 0u;
            }
            if (ok12) {
                rec.ResetReplayState(fastmem, translate_va, nullptr);
                ok12 = rec.RestoreStorage(loaded, fastmem, translate_span_ts, nullptr) &&
                       rec.TestIsSsboCpuNoAccess(kNoAccVa);
            }
            const size_t s_off = rec.TestGetSsboHostOff(kSmallVa);
            const size_t l_off = rec.TestGetSsboHostOff(kLargeVa);
            const size_t n_off = rec.TestGetSsboHostOff(kNoAccVa);
            ok12 = ok12 && (s_off != SIZE_MAX) && (l_off != SIZE_MAX) && (n_off != SIZE_MAX);
            if (ok12) {
                const uint64_t pool_base = rec.TestReadSsboPoolU32(s_hva) == kSmallGpuVal ? (s_hva - s_off) : 0ull;
                const uint64_t r_s_hva = pool_base + s_off;
                const uint64_t r_l_hva = pool_base + l_off;
                const uint64_t r_n_hva = pool_base + n_off;
                ok12 = (pool_base != 0ull) &&
                       rec.TestReadSsboPoolU32(r_s_hva) == kSmallGpuVal &&
                       rec.TestReadSsboPoolU32(r_l_hva) == kLargeGpuVal0 &&
                       rec.TestReadSsboPoolU32(r_l_hva + (1024u + 4u) * 4u) == kLargeGpuVal1 &&
                       rec.TestReadSsboPoolU32(r_n_hva) == kNoAccGpuVal;
                std::vector<gpu::ParallelRecorder::TestPreSyncPatch> patches;
                for (uint32_t fi = 0u; fi < 6u && ok12; ++fi) {
                    if (fi == 3u) {
                        std::memcpy(fastmem + kSmallVa + 8u, &kSmallCpuNew, 4u);
                        std::memcpy(fastmem + kLargeVa + 8u, &kLargeCpuNew, 4u);
                        std::memcpy(fastmem + kNoAccVa + 8u, &kNoAccCpuNew, 4u);
                    }
                    rec.TestRunPreSyncFrame(fastmem, translate_va, nullptr, translate_span, translate_span_ts, &patches);
                    if (fi == 3u) {
                        bool got_s = false, got_l = false, bad = false;
                        for (const auto& pt : patches) {
                            if (pt.guest_va == kSmallVa && pt.word_idx == 2u && pt.value == kSmallCpuNew) got_s = true;
                            else if (pt.guest_va == kLargeVa && pt.word_idx == 2u && pt.value == kLargeCpuNew) got_l = true;
                            else bad = true;
                        }
                        ok12 = got_s && got_l && !bad;
                    } else {
                        ok12 = patches.empty();
                    }
                    ok12 = ok12 &&
                           rec.TestReadSsboPoolU32(r_s_hva) == kSmallGpuVal &&
                           rec.TestReadSsboPoolU32(r_l_hva) == kLargeGpuVal0 &&
                           rec.TestReadSsboPoolU32(r_l_hva + (1024u + 4u) * 4u) == kLargeGpuVal1 &&
                           rec.TestReadSsboPoolU32(r_n_hva) == kNoAccGpuVal &&
                           rec.TestReadSsboPoolU32(r_n_hva + 8u) == kNoAccCpuInit;
                }

                // The final frame of an arbitrary capture is not the predecessor of
                // its first frame. Only the wrap should import that initial input.
                const uint32_t tail = 0x12345678u;
                rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                rec.TestSeedGwSsboGpuWord(kLargeVa, 1028u, tail);
                rec.TestSeedGwSsboGpuWord(kNoAccVa, 0u, tail);
                rec.TestSetSsboDrainCount(kSmallVa, 7u);
                ApplySequenceInputs(rec, loaded, 1u, fastmem, translate_span_ts, nullptr);
                ok12 = ok12 && rec.TestReadSsboPoolU32(r_s_hva) == tail;
                ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                uint32_t cpu_word = 0u, gpu_word = 0u;
                uint8_t flags = 0u;
                const bool loop_ok = rec.TestGetSsboWordShadow(kSmallVa, 0u, &cpu_word, &gpu_word, &flags) &&
                    cpu_word == kSmallCpuInit && gpu_word == kSmallGpuVal && flags != 0u &&
                    rec.TestReadSsboPoolU32(r_s_hva) == kSmallGpuVal &&
                    rec.TestReadSsboPoolU32(r_l_hva + 1028u * 4u) == kLargeGpuVal1 &&
                    rec.TestReadSsboPoolU32(r_n_hva) == kNoAccGpuVal &&
                    rec.TestGetSsboDrainCount(kSmallVa) == 7u && rec.TestGetSsboHostOff(kSmallVa) == s_off;
                if (!loop_ok) {
                    std::fprintf(stderr, "vk-self-test FAIL: sequence wrap CPU=%x GPU=%x pool=%x\n",
                                 cpu_word, gpu_word, rec.TestReadSsboPoolU32(r_s_hva));
                    ok12 = false;
                }
                // Growth can relocate an allocation. The recorded prefix must
                // follow the live owner without clobbering its new tail.
                const uint64_t larger = rec.TestEnsureGwSsbo(fastmem, kSmallVa, kSmallSz * 2u,
                                                             translate_va, nullptr, translate_span, true);
                if (larger) {
                    rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                    rec.TestSeedGwSsboGpuWord(kSmallVa, kSmallSz / 4u, tail);
                    ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                    ok12 = ok12 && rec.TestReadSsboPoolU32(larger) == kSmallGpuVal &&
                           rec.TestReadSsboPoolU32(larger + kSmallSz) == tail;
                    // Shrunk capacity still names the same owner, up to its new end.
                    constexpr uint32_t limit = kSmallSz / 2u;
                    rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                    rec.TestSeedGwSsboGpuWord(kSmallVa, limit / 4u, tail);
                    const bool shrink = rec.TestShrinkReplaySsbo(kSmallVa, limit);
                    ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                    if (!shrink || rec.TestReadSsboPoolU32(larger) != kSmallGpuVal ||
                        rec.TestReadSsboPoolU32(larger + limit) != tail) {
                        std::fprintf(stderr, "vk-self-test FAIL: sequence wrap lost a resized input or crossed its end\n");
                        ok12 = false;
                    }
                    // A fresh allocation at the same address must keep its own bytes.
                    rec.ResetReplayState(fastmem, translate_va, nullptr);
                    const uint64_t other = rec.TestEnsureGwSsbo(fastmem, kSmallVa, kSmallSz * 2u,
                                                                translate_va, nullptr, translate_span, true);
                    rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                    ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                    if (!other || rec.TestReadSsboPoolU32(other) != tail) {
                        std::fprintf(stderr, "vk-self-test FAIL: sequence wrap overwrote a replacement\n");
                        ok12 = false;
                    }
                } else ok12 = false;
            }
        }
        if (!ok12) {
            std::fprintf(stderr, "vk-self-test FAIL: GPU-written SSBO mseq capture/restore shadow isolation\n");
            ++errs;
        } else {
            std::printf("vk-self-test: GPU-written SSBO capture/restore + 6-frame shadow isolation + midframe flag PASS\n");
        }
    }

    // Sub-test 12b: Guest-VA alignment phase preservation for 4/8-byte aligned SSBO owners
    // (live allocation + legacy 256-aligned RestoreStorage capture with adjacent slice & kStorageCpuPatch).
    {
        rec.ResetReplayState(fastmem, translate_va, nullptr);
        constexpr uint64_t kUnalignedGva = 0x3750538ull; // % 16 == 8
        constexpr uint64_t kSubAlignedOff = 0x0c8ull;    // kUnalignedGva + 0x0c8 == 0x3750600 (% 16 == 0)
        constexpr uint32_t kUnalignedSz = 512u;
        constexpr uint32_t kValSub = 0x13572468u;
        constexpr uint32_t kValPatch = 0xCAFEBABEu;
        std::memset(fastmem + (kUnalignedGva & ~0xFFFull), 0, 4096u);
        std::memcpy(fastmem + kUnalignedGva + kSubAlignedOff, &kValSub, 4u);
        const uint64_t align = std::max<uint64_t>(vk.props.limits.minStorageBufferOffsetAlignment, 16ull);
        const uint64_t live_hva = rec.TestEnsureGwSsbo(fastmem, kUnalignedGva, kUnalignedSz,
                                                       translate_va, nullptr, translate_span, true);
        bool ok12b = (live_hva != 0ull) &&
                     ((live_hva & (align - 1ull)) == (kUnalignedGva & (align - 1ull))) &&
                     (((live_hva + kSubAlignedOff) & (align - 1ull)) == 0ull) &&
                     rec.TestReadSsboPoolU32(live_hva + kSubAlignedOff) == kValSub;
        if (ok12b) {
            gpu::MframeData mf{};
            gpu::MframeData::SsboPatch p0{};
            p0.gpu_va = kUnalignedGva;
            p0.flags = gpu::kStorageWritten;
            p0.data.assign(256u, 0x33u);
            std::memcpy(p0.data.data() + 0x0c8u, &kValSub, 4u);
            p0.info.offset = 0x1000u; // legacy 256-aligned offset (captured_phase == 0 != 8)
            p0.info.checksum = gpu::MframeChecksum(p0.data.data(), p0.data.size());
            gpu::MframeData::SsboPatch p1{};
            p1.gpu_va = 0x3760000ull; // % 16 == 0, immediately adjacent at 0x1100
            p1.flags = gpu::kStorageWritten;
            p1.data.assign(256u, 0x55u);
            p1.info.offset = 0x1100u;
            p1.info.checksum = gpu::MframeChecksum(p1.data.data(), p1.data.size());
            gpu::MframeData::SsboPatch cp{};
            cp.gpu_va = kUnalignedGva + 8u;
            cp.flags = gpu::kStorageCpuPatch;
            cp.info.offset = p0.info.offset + 8u;
            cp.data.resize(4u);
            std::memcpy(cp.data.data(), &kValPatch, 4u);
            mf.ssbo_patches.push_back(std::move(p0));
            mf.ssbo_patches.push_back(std::move(p1));
            mf.ssbo_patches.push_back(std::move(cp));

            rec.ResetReplayState(fastmem, translate_va, nullptr);
            ok12b = rec.RestoreStorage(mf, fastmem, translate_span_ts, nullptr);
            const size_t off0 = rec.TestGetSsboHostOff(kUnalignedGva);
            const size_t off1 = rec.TestGetSsboHostOff(0x3760000ull);
            ok12b = ok12b && (off0 != SIZE_MAX) && (off1 == 0x1100u) &&
                    ((off0 & (align - 1ull)) == (kUnalignedGva & (align - 1ull))) &&
                    (((off0 + kSubAlignedOff) & (align - 1ull)) == 0ull);
            if (ok12b) {
                const uint64_t r0_hva = rec.TestEnsureGwSsbo(fastmem, kUnalignedGva, 256u,
                                                             translate_va, nullptr, translate_span, true);
                ok12b = (r0_hva != 0ull) &&
                        (((r0_hva + kSubAlignedOff) & (align - 1ull)) == 0ull) &&
                        rec.TestReadSsboPoolU32(r0_hva + kSubAlignedOff) == kValSub &&
                        rec.TestReadSsboPoolU32(r0_hva + 8u) == kValPatch;
            }
        }
        if (!ok12b) {
            std::fprintf(stderr, "vk-self-test FAIL: SSBO guest-VA alignment phase preservation\n");
            ++errs;
        } else {
            std::printf("vk-self-test: SSBO guest-VA alignment phase preservation (live + legacy RestoreStorage) PASS\n");
        }
    }

    // Sub-test 13: Parallel compute pre-resolve (par_cs_run) w_ssbo cache hit + same-dispatch GW creation
    // + ephemeral copied_sz coherency (guards against ubo_ring_ vs ssbo_pool_ split-brain).
    {
        constexpr uint64_t kParCsVa  = 0x3800000ull;
        constexpr uint64_t kWarmRo   = 0x3810000ull;
        constexpr uint64_t kWarmWr   = 0x3820000ull;
        constexpr uint64_t kTarget1  = 0x3840000ull;
        constexpr uint64_t kTarget2  = 0x3860000ull;
        constexpr uint64_t kSmallGva = 0x3880000ull;
        constexpr uint64_t kCbBase   = 0x38A0000ull;
        // SM86 compute shader:
        //   LDC.64 R8,  c[0][0x160]  (RO SSBO descriptor {gva, sz})
        //   LDC.64 R10, c[0][0x170]  (WR SSBO descriptor {gva, sz})
        //   LDG.E  R4,  [R8]
        //   STG.E  [R10+4], R4
        //   EXIT
        const uint32_t cs_code[5][4] = {
            {0xb82u | (7u << 12) | (8u  << 16) | (255u << 24), (0x160u << 6), (5u << 9), 0u},
            {0xb82u | (7u << 12) | (10u << 16) | (255u << 24), (0x170u << 6), (5u << 9), 0u},
            {0x981u | (7u << 12) | (4u  << 16) | (8u   << 24), 0u, (1u << 8) | (4u << 9) | (5u << 13), 0u},
            {0x986u | (7u << 12) | (0u  << 16) | (10u  << 24), (4u << 0) | (4u << 8), (1u << 8) | (4u << 9) | (5u << 13), 0u},
            {0x0000794du, 0u, (7u << 23), 0u},
        };
        std::memcpy(fastmem + kParCsVa, cs_code, sizeof(cs_code));
        std::memset(fastmem + kWarmRo,  0x11, 65536u);
        std::memset(fastmem + kWarmWr,  0x22, 65536u);
        std::memset(fastmem + kTarget1, 0xFF, 65536u);
        std::memset(fastmem + kTarget2, 0xEE, 65536u);
        std::memset(fastmem + kSmallGva, 0xA5, 4096u);

        auto make_pkt = [&](uint32_t slot_idx, uint64_t ro_gva, uint32_t ro_sz,
                            uint64_t wr_gva, uint32_t wr_sz) -> gpu::ComputeDispatchPacket {
            const uint64_t cb_gva = kCbBase + static_cast<uint64_t>(slot_idx) * 512ull;
            std::memset(fastmem + cb_gva, 0, 512u);
            uint64_t desc[4] = {ro_gva, static_cast<uint64_t>(ro_sz), wr_gva, static_cast<uint64_t>(wr_sz)};
            std::memcpy(fastmem + cb_gva + 0x160u, desc, sizeof(desc));
            gpu::ComputeDispatchPacket c{};
            c.code_va = kParCsVa;
            c.grid[0] = 1u; c.grid[1] = 1u; c.grid[2] = 1u;
            c.block[0] = 64u; c.block[1] = 1u; c.block[2] = 1u;
            c.cbuf_mask = 1u;
            c.guest_cbuf_va[0] = cb_gva;
            c.cbuf_size[0] = 512u;
            c.qmd_major = 3u;
            return c;
        };

        bool cb_open13 = false;
        // Frame 0: warm sw2_compute_pipe_hash_ so par_cs_run activates on frames 1..3.
        std::vector<gpu::ComputeDispatchPacket> warm_cs{make_pkt(0u, kWarmRo, 65536u, kWarmWr, 65536u)};
        rec.ResolveComputeDispatches(fastmem, warm_cs, translate_va, nullptr, &cb_open13,
                                     translate_span, /*defer_gw_sync=*/true, translate_span_ts);
        // Locate exact RO and WR binding indices from the warmed packet.
        int ro_bi = -1, wr_bi = -1;
        for (int bi = 0; bi < 8; ++bi) {
            if (warm_cs[0].bound_ssbo_va[bi] != 0ull) {
                if (ro_bi < 0) ro_bi = bi;
                else if (wr_bi < 0) wr_bi = bi;
            }
        }
        bool ok13 = (warm_cs[0].pipeline_id != 0u && ro_bi >= 0 && wr_bi >= 0);
        if (ok13) {
            // The serial worker cutoff is 16. Measure warm disjoint readers
            // and writers below it, with packet preparation outside the timer.
            // A timing budget is opt-in and calibrated on the same host.
            if (serial_ns_limit) {
                bool valid = true;
                for (const uint32_t width : {1u, 4u, 8u, 15u}) {
                    std::vector<gpu::ComputeDispatchPacket> source;
                    for (uint32_t i = 0; i < width; ++i)
                        source.push_back(make_pkt(i, kWarmRo, 256u, kWarmWr, 256u));
                    auto trial = source;
                    constexpr uint32_t samples = 31, loops = 64;
                    double elapsed[samples]{};
                    for (uint32_t group = 0; group < samples + 3; ++group) {
                        uint64_t total = 0;
                        for (uint32_t n = 0; n < loops; ++n) {
                            trial = source;
                            const uint64_t start = platform::NowNs();
                            rec.ResolveComputeDispatches(fastmem, trial, translate_va, nullptr, &cb_open13,
                                                         translate_span, true, translate_span_ts);
                            total += platform::NowNs() - start;
                            for (const auto& p : trial) {
                                if (!p.pipeline_id || !p.bound_ssbo_va[ro_bi] || !p.bound_ssbo_va[wr_bi] ||
                                    p.bound_ssbo_va[ro_bi] == p.bound_ssbo_va[wr_bi] ||
                                    p.bound_ssbo_sz[ro_bi] < 256u || p.bound_ssbo_sz[wr_bi] < 256u) valid = false;
                            }
                        }
                        if (group >= 3) elapsed[group - 3] = double(total) / (loops * width);
                    }
                    std::sort(elapsed, elapsed + samples);
                    const double median = elapsed[samples / 2];
                    std::printf("vk-self-test: serial width=%u median_ns=%.4f\n", width, median);
                    if (width == 15 && median > serial_ns_limit) {
                        std::fprintf(stderr, "vk-self-test FAIL: serial median %.4f ns exceeded %u ns\n",
                                     median, serial_ns_limit);
                        ++errs;
                    }
                }
                if (!valid) {
                    std::fprintf(stderr, "vk-self-test FAIL: disjoint serial bindings lost\n");
                    ++errs;
                }
            }
            // Confirm which binding corresponds to kWarmWr (in ssbo_pool_).
            const size_t warm_wr_off = rec.TestGetSsboHostOff(kWarmWr);
            const size_t warm_ro_off = rec.TestGetSsboHostOff(kWarmRo);
            if (warm_wr_off != SIZE_MAX && warm_ro_off == SIZE_MAX) {
                // Warm RO went to ubo_ring_ (lower VA) or ssbo_pool_; determine WR binding unambiguously
                // by testing which binding changes when we swap ro_gva vs wr_gva in Frame 1.
                std::vector<gpu::ComputeDispatchPacket> probe_cs{make_pkt(0u, kWarmRo, 65536u, kWarmWr, 65536u)};
                // Ensure both kWarmRo and kWarmWr were resolved; determine wr_bi via distinct sizes.
                probe_cs[0] = make_pkt(0u, kWarmRo, 4096u, kWarmWr, 65536u);
                rec.ResolveComputeDispatches(fastmem, probe_cs, translate_va, nullptr, &cb_open13,
                                             translate_span, /*defer_gw_sync=*/true, translate_span_ts);
                if (probe_cs[0].bound_ssbo_sz[ro_bi] == 65536u && probe_cs[0].bound_ssbo_sz[wr_bi] == 4096u) {
                    std::swap(ro_bi, wr_bi);
                }
            }

            // Frame 1 (24 dispatches -> par_cs_run = true):
            //   Worker 3 owns [18..24):
            //     ci=18 reads kTarget1 (65536) -> w_alloc_ephem + caches in w_ssbo
            //     ci=19 writes kTarget1 (65536) -> serial creates new GW entry (first_serial_gw_add_ci = 19)
            //     ci=20 reads kTarget1 (65536) -> hits w_ssbo from ci=18; MUST be re-bound to ci=19's GW VA!
            std::vector<gpu::ComputeDispatchPacket> f1;
            f1.reserve(24u);
            for (uint32_t i = 0u; i < 24u; ++i) {
                if (i == 18u)      f1.push_back(make_pkt(i, kTarget1, 65536u, kWarmWr,  65536u));
                else if (i == 19u) f1.push_back(make_pkt(i, kWarmRo,  65536u, kTarget1, 65536u));
                else if (i == 20u) f1.push_back(make_pkt(i, kTarget1, 65536u, kWarmWr,  65536u));
                else               f1.push_back(make_pkt(i, kWarmRo,  65536u, kWarmWr,  65536u));
            }
            rec.ResolveComputeDispatches(fastmem, f1, translate_va, nullptr, &cb_open13,
                                         translate_span, /*defer_gw_sync=*/true, translate_span_ts);
            const bool c1_ok = (f1[19].bound_ssbo_va[wr_bi] != 0ull) &&
                               (f1[20].bound_ssbo_va[ro_bi] == f1[19].bound_ssbo_va[wr_bi]);

            // Frame 2 (24 dispatches -> par_cs_run = true):
            //   ci=20 reads AND writes brand-new kTarget2 (ec.ci == first_serial_gw_add_ci).
            //   Both bindings MUST resolve to the same ssbo_pool_ GW VA.
            std::vector<gpu::ComputeDispatchPacket> f2;
            f2.reserve(24u);
            for (uint32_t i = 0u; i < 24u; ++i) {
                if (i == 20u) f2.push_back(make_pkt(i, kTarget2, 65536u, kTarget2, 65536u));
                else          f2.push_back(make_pkt(i, kWarmRo,  65536u, kWarmWr,  65536u));
            }
            rec.ResolveComputeDispatches(fastmem, f2, translate_va, nullptr, &cb_open13,
                                         translate_span, /*defer_gw_sync=*/true, translate_span_ts);
            const bool c2_ok = (f2[20].bound_ssbo_va[wr_bi] != 0ull) &&
                               (f2[20].bound_ssbo_va[ro_bi] == f2[20].bound_ssbo_va[wr_bi]);

            // Frame 3 (24 dispatches -> par_cs_run = true):
            //   ci=18 reads kSmallGva with explicit_sz=16 (alloc_sz=256, zero-padded [16..256)),
            //   ci=19 reads kSmallGva with explicit_sz=128 -> MUST NOT alias ci=18's 16-byte copy!
            std::vector<gpu::ComputeDispatchPacket> f3;
            f3.reserve(24u);
            for (uint32_t i = 0u; i < 24u; ++i) {
                if (i == 18u)      f3.push_back(make_pkt(i, kSmallGva, 16u,  kWarmWr, 65536u));
                else if (i == 19u) f3.push_back(make_pkt(i, kSmallGva, 128u, kWarmWr, 65536u));
                else               f3.push_back(make_pkt(i, kWarmRo,   65536u, kWarmWr, 65536u));
            }
            rec.ResolveComputeDispatches(fastmem, f3, translate_va, nullptr, &cb_open13,
                                         translate_span, /*defer_gw_sync=*/true, translate_span_ts);
            const bool c3_ok = (f3[18].bound_ssbo_va[ro_bi] != 0ull) &&
                               (f3[19].bound_ssbo_va[ro_bi] != 0ull) &&
                               (f3[19].bound_ssbo_va[ro_bi] != f3[18].bound_ssbo_va[ro_bi]);

            // One invocation reads a guard through the RO descriptor, writes a marker through
            // WR, executes MEMBAR and reads RO again. Only intersecting views see the marker.
            constexpr uint32_t kMarker = 0x13579BDFu;
            constexpr uint32_t kBefore = 0x7B7B7B7Bu;
            struct AliasCase {
                uint32_t read_base, write_base, read_offset, write_offset, size;
                bool pooled = false;
            };
            constexpr AliasCase cases[] = {
                {0, 0, 0, 0, 16}, {0, 0, 0, 0, 256},
                {32, 0, 0, 32, 256}, {0, 32, 32, 0, 256},
                {0, 256, 0, 0, 256},
                // A writer inside the view or immediately past its end.
                {0, 32, 32, 0, 256, true}, {0, 256, 0, 0, 256, true},
            };
            constexpr uint64_t kParent = 0x1800000ull;
            constexpr uint32_t kParentSize = 4u << 20;
            bool seeded_parent = false;
            gpu::CaptureReads reads;
            uint32_t runs = 0, failures = 0;
            for (const auto& tc : cases) {
                const uint64_t code = kParCsVa + 0x1000u + tc.read_offset * 256u + tc.write_offset * 16u;
                const uint32_t ld = tc.read_offset << 8;
                const uint32_t st = tc.write_offset << 8;
                const uint32_t shader[][4] = {
                    {0xff087b82u, 0x160u << 6, 5u << 9, 0u}, // LDC.64 R8, c[0][0x160]
                    {0xff0a7b82u, 0x170u << 6, 5u << 9, 0u}, // LDC.64 R10, c[0][0x170]
                    {0x08047981u, ld, 0xa900u, 0u},          // LDG R4, [R8+ld]
                    {0x0a007986u, st + 0x804u, 0xa900u, 0u}, // STG [R10+st+8], R4
                    {0x00047802u, kMarker, 0xf00u, 0u},      // MOV R4, marker
                    {0x0a007986u, st + 4u, 0xa900u, 0u},     // STG [R10+st], R4
                    {0x00007992u, 0u, 0u, 0u},               // MEMBAR
                    {0x08047981u, ld, 0xa900u, 0u},          // LDG R4, [R8+ld]
                    {0x0a007986u, st + 0x404u, 0xa900u, 0u}, // STG [R10+st+4], R4
                    {0x0000794du, 0u, 7u << 23, 0u},         // EXIT
                };
                std::memcpy(fastmem + code, shader, sizeof(shader));
                for (const bool capture : {false, true}) {
                    for (const bool workers : {true, false}) {
                        for (const uint32_t count : {1u, 2u, 3u, 15u, 16u, 24u, 33u, 34u, 4u, 36u}) {
                            const bool widen = count == 4u || count == 36u;
                            if (widen && !tc.pooled) continue;
                            const bool separate_output = count == 3u;
                            const bool prior_writer = separate_output || count == 34u;
                            const uint32_t slot = runs & 1u;
                            const bool reuse = count == 2u; // previous frame's writer remains live
                            const uint64_t base = (tc.pooled ? kParent : 0x38B0000ull) +
                                                  (runs - (reuse ? 1u : 0u)) * 0x800u;
                            ++runs;
                            if (!reuse) std::memset(fastmem + base, 0x7B, separate_output ? 1536u : 512u);
                            const uint64_t ro = base + tc.read_base, wr = base + tc.write_base;
                            const bool alias = ro + tc.read_offset == wr + tc.write_offset;
                            rec.BeginFrameSlot(slot);
                            // Seed once. Rebinding the entire parent after the first write
                            // would absorb that writer and hide the subview fallback.
                            if (tc.pooled && !seeded_parent) {
                                std::memset(fastmem + kParent, 0x7B, kParentSize);
                                seeded_parent = rec.TestEnsureRoSsbo(fastmem, kParent, kParentSize,
                                                                     translate_va, nullptr, translate_span, true) != 0;
                                if (!seeded_parent) ++failures;
                            }
                            // The narrow read misses a resident writer. A wider read from
                            // the same address must recheck it without an epoch change.
                            if (widen && !rec.TestEnsureGwSsbo(fastmem, wr, tc.size, translate_va, nullptr,
                                                                translate_span, true)) ++failures;
                            const uint32_t warm_size = widen ? 16u : tc.size;
                            if ((count == 24u || prior_writer || (tc.pooled && !reuse)) &&
                                !rec.TestEnsureRoSsbo(fastmem, ro, warm_size, translate_va, nullptr, translate_span, true)) {
                                ++failures;
                            }
                            std::vector<gpu::ComputeDispatchPacket> batch;
                            for (uint32_t i = 0; i < count; ++i) {
                                // The penultimate dispatch either warms the RO binding or
                                // writes the marker through a new alias of the cached RO.
                                const bool prev = i + 2u == count, last = i + 1u == count;
                                const auto dest = last && separate_output ? base + 1024u :
                                                  (last || (prev && prior_writer)) ? wr : kWarmWr;
                                auto packet = make_pkt(i, last || (prev && !prior_writer) ? ro : kWarmRo,
                                                       prev ? warm_size : tc.size, dest, tc.size);
                                packet.code_va = prev && widen ? kParCsVa : code;
                                packet.block[0] = 1u;
                                batch.push_back(packet);
                            }
                            std::vector<gpu::PassBatch> passes;
                            std::vector<gpu::DrawResources> resources;
                            rec.SetCaptureReads(capture ? &reads : nullptr);
                            rec.ResolveDrawTextures(fastmem, passes, {}, resources, translate_va, nullptr,
                                                    &batch, translate_span, workers ? +translate_span_ts : nullptr);
                            rec.SetCaptureReads(nullptr);
                            const auto& last = batch.back();
                            uint64_t rd = 0, dst = 0;
                            if (const auto* pipe = rec.FindPipelineById(last.pipeline_id)) {
                                for (const uint8_t bi : pipe->resolve_binding_indices) {
                                    const auto& binding = pipe->bindings[bi];
                                    if (binding.type != 1u) continue;
                                    if (binding.is_written) dst = last.bound_ssbo_va[bi] + tc.write_offset;
                                    else rd = last.bound_ssbo_va[bi] + tc.read_offset;
                                }
                            }
                            rec.RenderFrameParallel(passes, {}, 4u, nullptr, false, &resources, &batch);
                            rec.CompleteSlotFence(slot);
                            const uint32_t written = rec.TestReadSsboPoolU32(dst);
                            const uint32_t seen = rec.TestReadSsboPoolU32(dst + 4u);
                            const uint32_t before = rec.TestReadSsboPoolU32(dst + 8u);
                            const bool expect_marker = alias && (reuse || prior_writer);
                            if (!rd || !dst || (rd == dst) != (alias && !separate_output) ||
                                (tc.pooled && !alias && rec.TestCountGwSsbosCovering(ro) != 0u) ||
                                before != (expect_marker ? kMarker : kBefore) ||
                                written != kMarker ||
                                seen != (alias ? kMarker : kBefore) || rec.TestReadSsboPoolU32(dst + 12u) != kBefore) {
                                std::fprintf(stderr, "vk-self-test FAIL: SSBO alias count=%u capture=%d workers=%d "
                                             "ro=%u wr=%u size=%u pooled=%d same=%d before=%08x written=%08x seen=%08x\n",
                                             count, capture, workers, tc.read_base, tc.write_base, tc.size, tc.pooled,
                                             rd == dst, before, written, seen);
                                ++failures;
                            }
                        }
                    }
                }
            }
            if (failures) ++errs;
            else std::printf("vk-self-test: compute SSBO alias and disjoint GPU reads (%u cases) PASS\n", runs);

            // A real 64 KiB descriptor must keep its last word when only its head
            // aliases a writer. An unsized probe with the same default may stop there.
            constexpr uint64_t kTailCode = kParCsVa + 0x4000u;
            constexpr uint32_t kReadBytes = 65536u, kTail = kReadBytes - 4u;
            uint32_t tail_code[5][4];
            std::memcpy(tail_code, cs_code, sizeof(tail_code));
            tail_code[2][1] = kTail << 8; // LDG R4, [R8 + 65532]
            std::memcpy(fastmem + kTailCode, tail_code, sizeof(tail_code));
            for (uint32_t mode = 0; mode < 4u; ++mode) {
                const bool workers = mode & 1u, resident = mode & 2u;
                const uint64_t wr = 0x3D00000ull + mode * 0x20000u, ro = wr + 32u;
                const uint32_t sentinel = kMarker + mode;
                std::memset(fastmem + wr, 0, kReadBytes + 32u);
                std::memcpy(fastmem + ro + kTail, &sentinel, 4u);
                rec.BeginFrameSlot(mode & 1u);
                if (resident) {
                    const auto owner = rec.TestEnsureGwSsbo(fastmem, wr, 512u, translate_va, nullptr, translate_span, true);
                    const auto probe = rec.TestEnsureRoSsbo(fastmem, ro, kReadBytes, translate_va, nullptr, translate_span);
                    if (!owner || probe != owner + 32u || rec.TestCountGwSsbosCovering(wr + 512u)) {
                        std::fprintf(stderr, "vk-self-test FAIL: unsized SSBO probe grew its owner\n");
                        ++errs;
                    }
                }
                std::vector<gpu::ComputeDispatchPacket> batch;
                const uint32_t count = workers ? 33u : 1u;
                for (uint32_t i = 0; i < count; ++i) {
                    const bool last = i + 1u == count;
                    auto packet = make_pkt(i, last ? ro : kWarmRo, kReadBytes, last ? wr : kWarmWr, 512u);
                    packet.code_va = kTailCode;
                    packet.block[0] = 1u;
                    batch.push_back(packet);
                }
                std::vector<gpu::PassBatch> passes;
                std::vector<gpu::DrawResources> resources;
                rec.ResolveDrawTextures(fastmem, passes, {}, resources, translate_va, nullptr, &batch,
                                        translate_span, workers ? +translate_span_ts : nullptr);
                const auto& last = batch.back();
                const uint64_t dst = last.bound_ssbo_va[wr_bi];
                const uint32_t bytes = last.bound_ssbo_sz[ro_bi];
                rec.RenderFrameParallel(passes, {}, 4u, nullptr, false, &resources, &batch);
                rec.CompleteSlotFence(mode & 1u);
                const uint32_t value = rec.TestReadSsboPoolU32(dst + 4u);
                if (!dst || last.bound_ssbo_va[ro_bi] != dst + 32u || bytes < kReadBytes || value != sentinel) {
                    std::fprintf(stderr, "vk-self-test FAIL: explicit SSBO tail workers=%d resident=%d bytes=%u value=%08x\n",
                                 workers, resident, bytes, value);
                    ++errs;
                }
            }

            // The two descriptors may straddle a virtual page boundary. The
            // following CPU page has plausible but unrelated bytes. Check both
            // a disjoint mapping and a hole, including a missing size word.
            constexpr uint64_t kEdge = 0x4401000ull;
            constexpr uint64_t kPageRo = 0x4800000ull;
            constexpr uint64_t kPageWr = 0x4820000ull;
            std::memset(fastmem + kPageRo, 0x11, 65536u);
            std::memset(fastmem + kPageWr, 0x22, 65536u);
            struct Pages {
                bool mapped;
                static uint64_t span(uint64_t va, uint64_t* n, void* user) {
                    if (n) *n = 0u;
                    if (va < kGuestLo || va >= kGuestLo + kGuestSize) return 0u;
                    const bool second = va >= kEdge && va < kEdge + 4096u;
                    if (second && !static_cast<const Pages*>(user)->mapped) return 0u;
                    if (n) *n = 4096u - (va & 4095u);
                    return second ? va + 8192u : va;
                }
                static uint64_t addr(uint64_t va, void* u) { return span(va, nullptr, u); }
                static uint64_t worker(uint64_t va, uint64_t* n, uint32_t, void* u) { return span(va, n, u); }
            };
            uint32_t splits = 0, bad_splits = 0;
            const auto check_pages = [&](uint32_t n, bool capture, uint32_t path, uint32_t prefix, bool mapped) {
                Pages pages{mapped};
                auto pkt = make_pkt(1u, kPageRo, 4096u, kPageWr, 65536u);
                const uint8_t* desc = fastmem + pkt.guest_cbuf_va[0] + 0x160u;
                std::memcpy(fastmem + kEdge - prefix, desc, 32u);
                std::memcpy(fastmem + kEdge + 8192u, desc + prefix, 32u - prefix);
                if (prefix == 4u) fastmem[kEdge] = 1u; // poison address high word
                if (prefix == 8u) fastmem[kEdge + 1u] = 0x20u; // plausible wrong length
                pkt.guest_cbuf_va[0] = kEdge - prefix - 0x160u;
                std::vector<gpu::ComputeDispatchPacket> batch(n, pkt);
                rec.SetCaptureReads(capture ? &reads : nullptr);
                rec.ResolveComputeDispatches(fastmem, batch, Pages::addr, &pages,
                                             &cb_open13, path ? Pages::span : nullptr, true,
                                             path == 2u ? Pages::worker : nullptr);
                rec.SetCaptureReads(nullptr);
                const bool want_ro = mapped || prefix >= 16u;
                const bool want_wr = mapped || prefix >= 32u;
                for (const auto& p : batch) {
                    ++splits;
                    if (!p.pipeline_id || (p.bound_ssbo_va[ro_bi] != 0u) != want_ro ||
                        (p.bound_ssbo_va[wr_bi] != 0u) != want_wr ||
                        (want_ro && p.bound_ssbo_sz[ro_bi] != 4096u)) {
                        if (++bad_splits < 6u)
                            std::fprintf(stderr, "vk-self-test FAIL: descriptor n=%u capture=%d path=%u prefix=%u mapped=%d ro=%u wr=%u\n",
                                         n, capture, path, prefix, mapped, p.bound_ssbo_sz[ro_bi], p.bound_ssbo_sz[wr_bi]);
                    }
                }
            };
            for (const uint32_t n : {1u, 4u, 15u, 16u, 24u})
                for (const bool capture : {false, true})
                    for (const uint32_t path : {0u, 1u, 2u})
                        for (const uint32_t prefix : {4u, 8u, 12u, 16u, 32u})
                            for (const bool mapped : {false, true})
                                check_pages(n, capture, path, prefix, mapped);
            if (bad_splits) ++errs;
            std::fprintf(stderr, "vk-self-test: split descriptors %u/%u correct\n", splits - bad_splits, splits);

            ok13 = c1_ok && c2_ok && c3_ok;
            if (!ok13) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: par_cs_run SSBO coherency c1=%d(wr=0x%llx ro=0x%llx) c2=%d(wr=0x%llx ro=0x%llx) c3=%d(s16=0x%llx s128=0x%llx) ro_bi=%d wr_bi=%d\n",
                             c1_ok ? 1 : 0,
                             static_cast<unsigned long long>(f1[19].bound_ssbo_va[wr_bi]),
                             static_cast<unsigned long long>(f1[20].bound_ssbo_va[ro_bi]),
                             c2_ok ? 1 : 0,
                             static_cast<unsigned long long>(f2[20].bound_ssbo_va[wr_bi]),
                             static_cast<unsigned long long>(f2[20].bound_ssbo_va[ro_bi]),
                             c3_ok ? 1 : 0,
                             static_cast<unsigned long long>(f3[18].bound_ssbo_va[ro_bi]),
                             static_cast<unsigned long long>(f3[19].bound_ssbo_va[ro_bi]),
                             ro_bi, wr_bi);
                ++errs;
            } else {
                std::printf("vk-self-test: par_cs_run w_ssbo GW coherency + same-dispatch GW + ephemeral copied_sz PASS\n");
            }
        } else {
            std::fprintf(stderr, "vk-self-test FAIL: par_cs_run warm-up shader compile failed (pid=%u ro_bi=%d wr_bi=%d)\n",
                         warm_cs[0].pipeline_id, ro_bi, wr_bi);
            ++errs;
        }
    }

    // Sub-test 14: Cbuf-free Switch 1 Maxwell graphics draws (dr->cbufs == nullptr && dr->is_maxwell_sass).
    // Regression guard: synchronous ResolveSwitch2Pipeline must propagate is_maxwell_sass even when no
    // constant buffers are bound, instead of routing SM53 binaries through the SM86 translator.
    {
        constexpr uint64_t kMwNoCbVs = 0x4900000ull;
        constexpr uint64_t kMwNoCbFs = 0x4901000ull;
        constexpr uint64_t kMwExitAlways = 0xE30000000007000Full;
        std::memset(fastmem + kMwNoCbVs, 0, 256u);
        std::memset(fastmem + kMwNoCbFs, 0, 256u);
        fastmem[kMwNoCbVs + 53u] = 0xF0u; // VS position export mask
        std::memcpy(fastmem + kMwNoCbVs + 80u + 8u, &kMwExitAlways, 8u);
        fastmem[kMwNoCbFs + 72u] = 0x0Fu; // FS color output 0 mask
        std::memcpy(fastmem + kMwNoCbFs + 80u + 8u, &kMwExitAlways, 8u);

        gpu::DrawResources dr_nocb{};
        std::memset(static_cast<void*>(&dr_nocb), 0, sizeof(dr_nocb));
        dr_nocb.cbufs = nullptr;
        dr_nocb.is_maxwell_sass = true;
        dr_nocb.tex_cb_slot = 2u;

        const VkFormat att_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        const uint32_t mw_pid = rec.ResolveSwitch2Pipeline(
            fastmem, kMwNoCbVs, kMwNoCbFs, translate_va, nullptr,
            nullptr, nullptr, 4u, 0u, false, &dr_nocb,
            1u, att_fmt, &att_fmt, VK_FORMAT_UNDEFINED, false, nullptr, 1u, false);
        if (mw_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: cbuf-free Maxwell graphics draw failed to compile (pid=0)\n");
            ++errs;
        } else {
            std::printf("vk-self-test: cbuf-free Maxwell graphics ResolveSwitch2Pipeline PASS (pid=%u)\n", mw_pid);
        }
    }

}

} // namespace mariachii::replay_detail
